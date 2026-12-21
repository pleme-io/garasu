use garasu::GpuContext;
use garasu::scene::math::{self, Vec3};
use garasu::scene::protocol::{Camera, Look, MeshData};
use garasu::scene::render::Renderer;
use garasu::scene::shadow::{Cascade, SHADOW_SIDE};

const SIDE: u32 = 513;
const HEIGHT: f32 = 3.0;
const FOV: f32 = 20.0;
const BOX_LO: Vec3 = [-0.5, 0.0, -0.5];
const BOX_HI: Vec3 = [0.5, 1.0, 0.5];
const CENTRE: [f32; 2] = [-1.1, -0.25];

fn gpu() -> Option<GpuContext> {
    match pollster::block_on(GpuContext::new()) {
        Ok(gpu) => {
            eprintln!("scene_shadows: adapter {:?}", gpu.adapter.get_info().name);
            Some(gpu)
        }
        Err(e) => {
            assert!(
                std::env::var_os("GARASU_REQUIRE_GPU").is_none(),
                "GARASU_REQUIRE_GPU is set and there is no adapter: {e}"
            );
            eprintln!("scene_shadows: no adapter, skipped: {e}");
            None
        }
    }
}

fn sun() -> Vec3 {
    math::normalize([0.6, 1.0, 0.25])
}

fn vertex(out: &mut Vec<f32>, p: Vec3, n: Vec3) {
    out.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], 0.7, 0.7, 0.7, 0.0, 1.0]);
}

fn quad(out: &mut Vec<f32>, corners: [Vec3; 4], n: Vec3) {
    for i in [0, 1, 2, 0, 2, 3] {
        vertex(out, corners[i], n);
    }
}

fn ground(half: f32, casts: bool) -> MeshData {
    let mut v = Vec::new();
    quad(&mut v, [[-half, 0.0, -half], [-half, 0.0, half], [half, 0.0, half], [half, 0.0, -half]], [0.0, 1.0, 0.0]);
    MeshData { vertices: v, lines: Vec::new(), casts, glass: false, surface: Vec::new() }
}

fn cuboid(lo: Vec3, hi: Vec3, casts: bool) -> MeshData {
    let mut v = Vec::new();
    let c = |x: usize, y: usize, z: usize| [[lo, hi][x][0], [lo, hi][y][1], [lo, hi][z][2]];
    quad(&mut v, [c(0, 1, 0), c(0, 1, 1), c(1, 1, 1), c(1, 1, 0)], [0.0, 1.0, 0.0]);
    quad(&mut v, [c(0, 0, 0), c(1, 0, 0), c(1, 0, 1), c(0, 0, 1)], [0.0, -1.0, 0.0]);
    quad(&mut v, [c(0, 0, 0), c(0, 0, 1), c(0, 1, 1), c(0, 1, 0)], [-1.0, 0.0, 0.0]);
    quad(&mut v, [c(1, 0, 0), c(1, 1, 0), c(1, 1, 1), c(1, 0, 1)], [1.0, 0.0, 0.0]);
    quad(&mut v, [c(0, 0, 0), c(0, 1, 0), c(1, 1, 0), c(1, 0, 0)], [0.0, 0.0, -1.0]);
    quad(&mut v, [c(0, 0, 1), c(1, 0, 1), c(1, 1, 1), c(0, 1, 1)], [0.0, 0.0, 1.0]);
    MeshData { vertices: v, lines: Vec::new(), casts, glass: false, surface: Vec::new() }
}

fn look(fit: &str, snap: bool) -> Look {
    Look {
        sun_dir: sun(),
        edge_alpha: 0.0,
        output: "shadow".into(),
        shadow_fit: fit.into(),
        shadow_snap: snap,
        ..Look::default()
    }
}

fn top_down(x: f32, z: f32) -> Camera {
    Camera {
        eye: [x, HEIGHT, z],
        target: [x, 0.0, z],
        up: [0.0, 0.0, -1.0],
        fov: FOV,
        near: 0.05,
    }
}

fn footprint() -> f32 {
    2.0 * HEIGHT * (FOV.to_radians() / 2.0).tan() / SIDE as f32
}

fn scene(gpu: &GpuContext, plane_casts: bool, box_casts: bool, look: Look) -> Renderer {
    scene_on(gpu, 250.0, plane_casts, box_casts, look)
}

fn scene_on(gpu: &GpuContext, half: f32, plane_casts: bool, box_casts: bool, look: Look) -> Renderer {
    let mut r = Renderer::new(&gpu.device, wgpu::TextureFormat::Rgba8Unorm);
    r.set_mesh(&gpu.device, "ground".into(), &ground(half, plane_casts));
    r.set_mesh(&gpu.device, "box".into(), &cuboid(BOX_LO, BOX_HI, box_casts));
    r.set_look(look);
    r
}

fn frame(gpu: &GpuContext, r: &mut Renderer, camera: Camera) -> Vec<u8> {
    r.camera = camera;
    r.capture(&gpu.device, &gpu.queue, (SIDE, SIDE)).expect("a frame")
}

fn term(rgb: &[u8], x: usize, y: usize) -> u8 {
    rgb[(y * SIDE as usize + x) * 3]
}

fn ground_at(camera: &Camera, x: f32, y: f32) -> [f32; 2] {
    let t = (FOV.to_radians() / 2.0).tan() * HEIGHT;
    let ndc_x = 2.0 * (x + 0.5) / SIDE as f32 - 1.0;
    let ndc_y = 1.0 - 2.0 * (y + 0.5) / SIDE as f32;
    [camera.eye[0] + ndc_x * t, camera.eye[2] - ndc_y * t]
}

fn hits_box(origin: Vec3, dir: Vec3) -> bool {
    let (mut near, mut far) = (1e-5_f32, f32::MAX);
    for k in 0..3 {
        if dir[k].abs() < 1e-12 {
            if origin[k] < BOX_LO[k] || origin[k] > BOX_HI[k] {
                return false;
            }
            continue;
        }
        let a = (BOX_LO[k] - origin[k]) / dir[k];
        let b = (BOX_HI[k] - origin[k]) / dir[k];
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    near <= far
}

fn in_shadow(p: [f32; 2]) -> bool {
    hits_box([p[0], 0.0, p[1]], sun())
}

fn sees_box(camera: &Camera, x: usize, y: usize) -> bool {
    let p = ground_at(camera, x as f32, y as f32);
    let dir = math::normalize(math::sub([p[0], 0.0, p[1]], camera.eye));
    hits_box(camera.eye, dir)
}

fn mask(camera: &Camera) -> Vec<bool> {
    let n = SIDE as usize;
    let hit: Vec<bool> = (0..n * n).map(|i| sees_box(camera, i % n, i / n)).collect();
    (0..n * n)
        .map(|i| {
            let (x, y) = (i % n, i / n);
            (0..9).any(|k| {
                let (ox, oy) = ((x + k % 3).saturating_sub(1).min(n - 1), (y + k / 3).saturating_sub(1).min(n - 1));
                hit[oy * n + ox]
            })
        })
        .collect()
}

fn covering(cascades: &[Cascade], p: Vec3) -> &Cascade {
    let margin = 5.0 / SHADOW_SIDE as f32;
    cascades
        .iter()
        .find(|c| {
            let q = math::transform(&c.light_vp, [p[0], p[1], p[2], 1.0]);
            let uv = [q[0] * 0.5 + 0.5, 0.5 - q[1] * 0.5];
            uv.iter().all(|u| *u > margin && *u < 1.0 - margin) && (0.0..=1.0).contains(&q[2])
        })
        .expect("a cascade covers the point")
}

struct Flicker {
    changed: usize,
    flips: usize,
}

fn flicker(gpu: &GpuContext, half: f32, fit: &str, snap: bool, steps: usize) -> Flicker {
    let mut r = scene_on(gpu, half, true, true, look(fit, snap));
    let d = footprint();
    let mut at = CENTRE;
    let cam = top_down(at[0], at[1]);
    let mut prev = frame(gpu, &mut r, cam.clone());
    let mut prev_mask = mask(&cam);
    let mut f = Flicker { changed: 0, flips: 0 };
    let n = SIDE as usize;
    for step in 0..steps {
        let (dx, dz) = if step % 2 == 0 { (1usize, 0usize) } else { (0, 1) };
        at = [at[0] + dx as f32 * d, at[1] + dz as f32 * d];
        let next_cam = top_down(at[0], at[1]);
        let next = frame(gpu, &mut r, next_cam.clone());
        let next_mask = mask(&next_cam);
        for y in 3..n - 3 {
            for x in 3..n - 3 {
                let (px, py) = (x - dx, y - dz);
                if prev_mask[y * n + x] || next_mask[py * n + px] {
                    continue;
                }
                let (a, b) = (term(&prev, x, y), term(&next, px, py));
                f.changed += usize::from(a.abs_diff(b) > 2);
                f.flips += usize::from((a.max(b) >= 140) && (a.min(b) <= 115));
            }
        }
        prev = next;
        prev_mask = next_mask;
    }
    f
}

#[test]
fn a_scene_without_a_caster_draws_no_shadow() {
    let Some(gpu) = gpu() else { return };
    let mut none = scene(&gpu, false, false, look("view", true));
    let rgb = frame(&gpu, &mut none, top_down(CENTRE[0], CENTRE[1]));
    let dark = rgb.chunks_exact(3).filter(|p| p[0] < 255).count();
    assert_eq!(dark, 0, "{dark} pixels shadowed with no caster");
    let mut alone = Renderer::new(&gpu.device, wgpu::TextureFormat::Rgba8Unorm);
    alone.set_mesh(&gpu.device, "ground".into(), &ground(250.0, true));
    alone.set_look(Look { sun_dir: math::normalize([0.9, 0.35, 0.2]), ..look("view", true) });
    for cam in [top_down(0.0, 0.0), Camera { fov: 50.0, ..Camera::default() }] {
        let rgb = frame(&gpu, &mut alone, cam);
        let acne = rgb.chunks_exact(3).filter(|p| p[0] < 255).count();
        assert_eq!(acne, 0, "{acne} pixels of a lone ground shadow themselves");
    }
}

#[test]
fn a_still_camera_gives_byte_identical_frames() {
    let Some(gpu) = gpu() else { return };
    let oblique = Camera { eye: [2.5, 2.0, 3.0], target: [-0.5, 0.3, 0.0], ..Camera::default() };
    let colour = Look { output: "color".into(), ..look("view", true) };
    let mut r = scene(&gpu, true, true, colour.clone());
    let first = frame(&gpu, &mut r, oblique.clone());
    let again = frame(&gpu, &mut r, oblique.clone());
    let mut fresh = scene(&gpu, true, true, colour);
    let other = frame(&gpu, &mut fresh, oblique);
    assert!(first == again, "the same renderer drew two different frames");
    assert!(first == other, "a fresh renderer drew a different frame");
}

#[test]
fn the_shadow_edge_agrees_with_a_ray_cast_to_the_sun() {
    let Some(gpu) = gpu() else { return };
    let mut r = scene(&gpu, true, true, look("view", true));
    let cam = top_down(CENTRE[0], CENTRE[1]);
    let rgb = frame(&gpu, &mut r, cam.clone());
    let mid = SIDE as usize / 2;
    let z = ground_at(&cam, 0.0, mid as f32)[1];
    let (mut lit, mut dark) = (-3.0_f32, -0.5_f32);
    assert!(!in_shadow([lit, z]) && in_shadow([dark, z]));
    for _ in 0..60 {
        let m = (lit + dark) / 2.0;
        if in_shadow([m, z]) { dark = m } else { lit = m }
    }
    let ray = (lit + dark) / 2.0;
    let x = (1..SIDE as usize).find(|&x| term(&rgb, x, mid) < 128).expect("an edge in the row");
    let (a, b) = (f32::from(term(&rgb, x - 1, mid)), f32::from(term(&rgb, x, mid)));
    let px = (x - 1) as f32 + (a - 127.5) / (a - b);
    let edge = ground_at(&cam, px, mid as f32)[0];
    let texel = covering(r.cascades(), [ray, 0.0, z]).texel;
    let err = (edge - ray).abs();
    assert!(err <= texel, "the edge is {err} m off the ray cast at {ray} m; one texel is {texel} m");
}

fn shifted(gpu: &GpuContext, snap: bool) -> (usize, f32, f32) {
    let mut r = scene(gpu, true, true, look("view", snap));
    let cam = top_down(CENTRE[0], CENTRE[1]);
    let first = frame(gpu, &mut r, cam.clone());
    let texel = covering(r.cascades(), [CENTRE[0], 0.0, CENTRE[1]]).texel;
    let d = footprint();
    let next = top_down(CENTRE[0] + d, CENTRE[1]);
    let moved = frame(gpu, &mut r, next.clone());
    let n = SIDE as usize;
    let (before, after) = (mask(&cam), mask(&next));
    let mut moved_pixels = 0;
    for y in 0..n {
        for x in 1..n {
            if !before[y * n + x] && !after[y * n + x - 1] {
                moved_pixels += usize::from(term(&first, x, y).abs_diff(term(&moved, x - 1, y)) > 2);
            }
        }
    }
    (moved_pixels, d, texel)
}

#[test]
fn a_sub_texel_camera_move_does_not_move_the_shadow_edge() {
    let Some(gpu) = gpu() else { return };
    let (moved, d, texel) = shifted(&gpu, true);
    assert!(d < texel, "a one-pixel move ({d} m) is under one texel ({texel} m)");
    assert_eq!(moved, 0, "{moved} shadow pixels moved with a {d} m camera move");
    let (crawled, _, _) = shifted(&gpu, false);
    assert!(crawled > 0, "without snapping the same move crawls the edge");
}

#[test]
fn a_slow_camera_translation_does_not_flicker_the_shadow() {
    let Some(gpu) = gpu() else { return };
    let steps = 16;
    let loose = flicker(&gpu, 250.0, "view", false, steps);
    let snapped = flicker(&gpu, 250.0, "view", true, steps);
    assert!(loose.flips > 0 && loose.changed > 0, "the count sees an unsnapped crawl");
    assert_eq!((snapped.flips, snapped.changed), (0, 0), "{} pixels flipped, {} changed over {steps} steps", snapped.flips, snapped.changed);
}
