use std::collections::{BTreeSet, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::time::Duration;

use serde_json::{Value, json};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, LogicalSize};
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, ModifiersState};
use winit::window::{CursorGrabMode, Window, WindowId};

use super::protocol::{self, MAX_HEADER, Op, PROTOCOL, Refusal};
use super::render::{Renderer, Target};
use crate::context::GpuContext;
use crate::error::GarasuError;

pub type SceneId = u64;
const ANSWER_WAIT: Duration = Duration::from_secs(30);

pub struct Call {
    scene: Option<SceneId>,
    op: Op,
    answer: SyncSender<Value>,
}

struct Shown {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    renderer: Renderer,
    target: Target,
}

#[derive(Default)]
struct Input {
    events: Vec<Value>,
    cursor: (f64, f64),
    moved: Option<(f64, f64)>,
    buttons: BTreeSet<&'static str>,
    mods: ModifiersState,
    look: Option<(f64, f64)>,
    grabbed: bool,
}

struct Scene {
    shown: Option<Shown>,
    input: Input,
}

struct App {
    gpu: Option<GpuContext>,
    scenes: HashMap<SceneId, Scene>,
    windows: HashMap<WindowId, SceneId>,
    ids: AtomicU64,
}

fn button(b: MouseButton) -> &'static str {
    match b {
        MouseButton::Left => "left",
        MouseButton::Right => "right",
        MouseButton::Middle => "middle",
        MouseButton::Back => "back",
        MouseButton::Forward => "forward",
        MouseButton::Other(_) => "other",
    }
}

fn mods(m: ModifiersState) -> Value {
    json!({"shift": m.shift_key(), "ctrl": m.control_key(), "alt": m.alt_key(), "cmd": m.super_key()})
}

fn refused(name: &'static str, why: impl Into<String>) -> Value {
    Refusal::new(name, why).reply()
}

impl App {
    fn open(
        &mut self,
        event_loop: &ActiveEventLoop,
        (width, height): (u32, u32),
        title: &str,
        visible: bool,
    ) -> Value {
        let attributes = Window::default_attributes()
            .with_title(title)
            .with_inner_size(LogicalSize::new(width, height))
            .with_visible(visible);
        let window = match event_loop.create_window(attributes) {
            Ok(w) => Arc::new(w),
            Err(e) => return refused("unavailable", e.to_string()),
        };
        let surface = if let Some(gpu) = &self.gpu {
            gpu.instance.create_surface(Arc::clone(&window))
        } else {
            let instance = GpuContext::instance();
            let surface = instance.create_surface(Arc::clone(&window));
            if let Ok(s) = &surface {
                match pollster::block_on(GpuContext::new_for_surface(
                    instance,
                    s,
                    wgpu::PowerPreference::HighPerformance,
                )) {
                    Ok(gpu) => self.gpu = Some(gpu),
                    Err(e) => return refused("unavailable", e.to_string()),
                }
            }
            surface
        };
        let surface = match surface {
            Ok(s) => s,
            Err(e) => return refused("unavailable", e.to_string()),
        };
        let Some(gpu) = &self.gpu else {
            return refused("unavailable", "no GPU");
        };
        let size = window.inner_size();
        let format = gpu.configure_surface(&surface, size.width.max(1), size.height.max(1));
        let renderer = Renderer::new(&gpu.device, format);
        let target = renderer.target(&gpu.device, (size.width, size.height));
        let id = self.ids.fetch_add(1, Ordering::SeqCst);
        self.windows.insert(window.id(), id);
        window.request_redraw();
        let scale = window.scale_factor();
        let monitor = window.current_monitor().map_or(Value::Null, |m| {
            let size = m.size().to_logical::<f64>(m.scale_factor());
            let at = m.position().to_logical::<f64>(m.scale_factor());
            json!({"x": at.x, "y": at.y, "width": size.width, "height": size.height, "scale": m.scale_factor()})
        });
        self.scenes.insert(
            id,
            Scene {
                shown: Some(Shown {
                    window,
                    surface,
                    renderer,
                    target,
                }),
                input: Input::default(),
            },
        );
        json!({"ok": true, "scene": id, "width": size.width, "height": size.height, "scale": scale, "monitor": monitor})
    }

    fn call(&mut self, event_loop: &ActiveEventLoop, scene: Option<SceneId>, op: Op) -> Value {
        if let Op::Open { width, height, title, visible } = &op {
            return self.open(event_loop, (*width, *height), title, *visible);
        }
        let Some(id) = scene else {
            return refused("not_open", "open a scene first");
        };
        if matches!(op, Op::Close) {
            if let Some(s) = self.scenes.remove(&id)
                && let Some(shown) = s.shown
            {
                self.windows.remove(&shown.window.id());
            }
            return json!({"ok": true});
        }
        let Some(scene) = self.scenes.get_mut(&id) else {
            return refused("not_open", "no such scene");
        };
        if let Op::Poll = op {
            let input = &mut scene.input;
            if let Some((dx, dy)) = input.moved.take() {
                input.events.push(json!({"t": "move", "x": input.cursor.0, "y": input.cursor.1, "dx": dx, "dy": dy}));
            }
            if let Some((dx, dy)) = input.look.take() {
                input.events.push(json!({"t": "look", "dx": dx, "dy": dy}));
            }
            let events = std::mem::take(&mut input.events);
            let (w, h, scale) = scene.shown.as_ref().map_or((0, 0, 1.0), |s| {
                let size = s.window.inner_size();
                (size.width, size.height, s.window.scale_factor())
            });
            return json!({
                "ok": true,
                "events": events,
                "width": w,
                "height": h,
                "scale": scale,
                "cursor": [input.cursor.0, input.cursor.1],
                "buttons": input.buttons.iter().collect::<Vec<_>>(),
                "mods": mods(input.mods),
                "open": scene.shown.is_some(),
            });
        }
        let (Some(gpu), Some(shown)) = (&self.gpu, scene.shown.as_mut()) else {
            return refused("window_closed", "the window was closed");
        };
        let answer = match op {
            Op::Mesh { id, mesh } => {
                shown.renderer.set_mesh(&gpu.device, id, &mesh);
                json!({"ok": true})
            }
            Op::Pose { id, transform } => {
                if shown.renderer.pose(&gpu.queue, &id, &transform) {
                    shown.window.request_redraw();
                    json!({"ok": true})
                } else {
                    refused("unknown_mesh", &format!("no mesh is named {id}"))
                }
            }
            Op::Scene(sc) => {
                let refused = shown.renderer.set_scene(&gpu.device, sc);
                let (shapes, materials, instances) = shown.renderer.instances.counts();
                shown.window.request_redraw();
                json!({
                    "ok": true,
                    "shapes": shapes,
                    "materials": materials,
                    "instances": instances,
                    "refused": super::protocol::refused_entries(&refused),
                })
            }
            Op::Remove { id } => {
                shown.renderer.remove(&id);
                json!({"ok": true})
            }
            Op::Clear => {
                shown.renderer.clear();
                json!({"ok": true})
            }
            Op::Look(look) => {
                let loaded = if look.path_sky == "map" {
                    shown.renderer.load_sky(&gpu.device, &look.path_sky_map)
                } else {
                    Ok(())
                };
                match loaded {
                    Ok(()) => {
                        shown.renderer.set_look(look);
                        json!({"ok": true})
                    }
                    Err(why) => refused("bad_sky", &why),
                }
            }
            Op::Camera(camera) => {
                shown.renderer.camera = camera;
                json!({"ok": true})
            }
            Op::Pick { x, y } => {
                let size = (shown.target.width, shown.target.height);
                let at = (x.max(0.0) as u32, y.max(0.0) as u32);
                match shown.renderer.pick(&gpu.device, &gpu.queue, size, at) {
                    Some((depth, point)) => json!({"ok": true, "hit": true, "depth": depth, "point": point}),
                    None => json!({"ok": true, "hit": false}),
                }
            }
            Op::Capture { path, width, height } => {
                match shown.renderer.capture(&gpu.device, &gpu.queue, (width, height)) {
                    Some(rgb) => match std::fs::write(&path, super::png::encode(width, height, &rgb)) {
                        Ok(()) => json!({"ok": true, "path": path, "width": width, "height": height}),
                        Err(e) => refused("write_failed", e.to_string()),
                    },
                    None => refused("unavailable", "the GPU did not return the frame"),
                }
            }
            Op::Cursor { grab } => {
                let w = &shown.window;
                let grabbed = grab
                    && (w.set_cursor_grab(CursorGrabMode::Locked).is_ok()
                        || w.set_cursor_grab(CursorGrabMode::Confined).is_ok());
                if !grabbed {
                    let _ = w.set_cursor_grab(CursorGrabMode::None);
                }
                w.set_cursor_visible(!grabbed);
                scene.input.grabbed = grabbed;
                json!({"ok": true, "grabbed": grabbed})
            }
            Op::Place { x, y, width, height } => {
                shown.window.set_outer_position(LogicalPosition::new(x, y));
                let _ = shown.window.request_inner_size(LogicalSize::new(width, height));
                shown.window.focus_window();
                json!({"ok": true})
            }
            Op::Open { .. } | Op::Close | Op::Poll => json!({"ok": true}),
        };
        shown.window.request_redraw();
        answer
    }

    fn draw(&mut self, window: WindowId) {
        let Some(id) = self.windows.get(&window) else { return };
        let (Some(gpu), Some(Scene { shown: Some(shown), .. })) = (&self.gpu, self.scenes.get_mut(id)) else {
            return;
        };
        let frame = match shown.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                let size = shown.window.inner_size();
                gpu.configure_surface(&shown.surface, size.width.max(1), size.height.max(1));
                shown.window.request_redraw();
                return;
            }
            Err(e) => {
                tracing::warn!(target: "garasu::scene", error = %e, "no surface texture");
                return;
            }
        };
        let out = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let size = frame.texture.size();
        if (size.width, size.height) != (shown.target.width, shown.target.height) {
            shown.target = shown.renderer.target(&gpu.device, (size.width, size.height));
        }
        shown.renderer.render(&gpu.device, &gpu.queue, &shown.target, &out);
        shown.window.pre_present_notify();
        frame.present();
        if shown.renderer.animating() {
            shown.window.request_redraw();
        }
    }
}

impl ApplicationHandler<Call> for App {
    fn resumed(&mut self, _event_loop: &ActiveEventLoop) {}

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _device: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            for scene in self.scenes.values_mut().filter(|s| s.input.grabbed) {
                let (ax, ay) = scene.input.look.unwrap_or((0.0, 0.0));
                scene.input.look = Some((ax + delta.0, ay + delta.1));
            }
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, call: Call) {
        let answer = self.call(event_loop, call.scene, call.op);
        let _ = call.answer.send(answer);
    }

    fn window_event(&mut self, _event_loop: &ActiveEventLoop, window: WindowId, event: WindowEvent) {
        let Some(&id) = self.windows.get(&window) else { return };
        if let WindowEvent::RedrawRequested = event {
            self.draw(window);
            return;
        }
        let Some(scene) = self.scenes.get_mut(&id) else { return };
        let input = &mut scene.input;
        match event {
            WindowEvent::Focused(false) if input.grabbed => {
                input.events.push(json!({"t": "blur"}));
            }
            WindowEvent::CloseRequested => {
                input.events.push(json!({"t": "close"}));
                scene.shown = None;
                self.windows.remove(&window);
            }
            WindowEvent::Resized(size) => {
                if let (Some(gpu), Some(shown)) = (&self.gpu, &scene.shown) {
                    gpu.configure_surface(&shown.surface, size.width.max(1), size.height.max(1));
                    shown.window.request_redraw();
                }
                input.events.push(json!({"t": "resize", "w": size.width, "h": size.height}));
            }
            WindowEvent::ModifiersChanged(m) => input.mods = m.state(),
            WindowEvent::CursorMoved { position, .. } => {
                let (dx, dy) = (position.x - input.cursor.0, position.y - input.cursor.1);
                input.cursor = (position.x, position.y);
                let (ax, ay) = input.moved.unwrap_or((0.0, 0.0));
                input.moved = Some((ax + dx, ay + dy));
            }
            WindowEvent::MouseInput { state, button: b, .. } => {
                let name = button(b);
                let down = state == ElementState::Pressed;
                if down {
                    input.buttons.insert(name);
                } else {
                    input.buttons.remove(name);
                }
                if let Some((dx, dy)) = input.moved.take() {
                    input.events.push(json!({"t": "move", "x": input.cursor.0, "y": input.cursor.1, "dx": dx, "dy": dy}));
                }
                input.events.push(json!({
                    "t": if down { "down" } else { "up" },
                    "button": name,
                    "x": input.cursor.0,
                    "y": input.cursor.1,
                    "mods": mods(input.mods),
                }));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (dx, dy, pixels) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => (f64::from(x), f64::from(y), false),
                    MouseScrollDelta::PixelDelta(p) => (p.x, p.y, true),
                };
                input.events.push(json!({
                    "t": "scroll", "dx": dx, "dy": dy, "pixels": pixels,
                    "x": input.cursor.0, "y": input.cursor.1, "mods": mods(input.mods),
                }));
            }
            WindowEvent::PinchGesture { delta, .. } => {
                input.events.push(json!({"t": "pinch", "delta": delta, "x": input.cursor.0, "y": input.cursor.1}));
            }
            WindowEvent::RotationGesture { delta, .. } => {
                input.events.push(json!({"t": "rotate", "delta": delta, "x": input.cursor.0, "y": input.cursor.1}));
            }
            WindowEvent::DoubleTapGesture { .. } => {
                input.events.push(json!({"t": "double_tap", "x": input.cursor.0, "y": input.cursor.1}));
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let key = match &event.logical_key {
                    Key::Character(c) => c.to_string(),
                    Key::Named(n) => format!("{n:?}"),
                    other => format!("{other:?}"),
                };
                input.events.push(json!({
                    "t": "key", "key": key, "down": event.state == ElementState::Pressed,
                    "repeat": event.repeat, "mods": mods(input.mods),
                }));
            }
            _ => {}
        }
    }
}

fn send(proxy: &EventLoopProxy<Call>, scene: Option<SceneId>, op: Op) -> Value {
    let (answer, answered) = sync_channel(1);
    if proxy.send_event(Call { scene, op, answer }).is_err() {
        return refused("unavailable", "the display loop has stopped");
    }
    answered
        .recv_timeout(ANSWER_WAIT)
        .unwrap_or_else(|_| refused("unavailable", "the display did not answer in time"))
}

fn serve_connection(stream: TcpStream, proxy: &EventLoopProxy<Call>) {
    let _ = stream.set_nodelay(true);
    let Ok(read) = stream.try_clone() else { return };
    let mut reader = BufReader::new(read);
    let mut writer = stream;
    let mut scene = None;
    loop {
        let mut line = Vec::new();
        let limit = u64::try_from(MAX_HEADER).unwrap_or(u64::MAX) + 1;
        match reader.by_ref().take(limit).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if line.last() != Some(&b'\n') {
            let _ = writeln!(writer, "{}", refused("header_too_long", "a header is one line"));
            break;
        }
        line.pop();
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let answer = match protocol::header(&line) {
            Err(r) => r.reply(),
            Ok(head) => {
                let mut payload = vec![0u8; usize::try_from(head.bytes).unwrap_or(0)];
                if reader.read_exact(&mut payload).is_err() {
                    break;
                }
                match protocol::op(&head, &payload) {
                    Err(r) => r.reply(),
                    Ok(op) => {
                        let closing = matches!(op, Op::Close);
                        let answer = send(proxy, scene, op);
                        if let Some(id) = answer.get("scene").and_then(Value::as_u64) {
                            scene = Some(id);
                        }
                        if closing {
                            scene = None;
                        }
                        answer
                    }
                }
            }
        };
        if writeln!(writer, "{answer}").and_then(|()| writer.flush()).is_err() {
            break;
        }
    }
    if scene.is_some() {
        let _ = send(proxy, scene, Op::Close);
    }
}

/// Serve `garasu-scene/1` on `addr` and show each scene in a window.
/// Blocks on the display loop.
pub fn run(addr: &str) -> Result<(), GarasuError> {
    let event_loop = EventLoop::<Call>::with_user_event()
        .build()
        .map_err(|e| GarasuError::Window(e.to_string()))?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let listener = TcpListener::bind(addr)?;
    println!("{}", json!({"event": "listen", "protocol": PROTOCOL, "addr": listener.local_addr()?.to_string()}));
    let proxy = event_loop.create_proxy();
    std::thread::Builder::new()
        .name("garasu-scene-accept".into())
        .spawn(move || {
            for stream in listener.incoming().flatten() {
                let proxy = proxy.clone();
                let _ = std::thread::Builder::new()
                    .name("garasu-scene-connection".into())
                    .spawn(move || serve_connection(stream, &proxy));
            }
        })?;
    let mut app = App {
        gpu: None,
        scenes: HashMap::new(),
        windows: HashMap::new(),
        ids: AtomicU64::new(1),
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| GarasuError::Window(e.to_string()))
}
