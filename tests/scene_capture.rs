mod common;

use common::stages::{bytes, cuboid, quad, renderer, surface};
use garasu::GpuContext;
use garasu::scene::protocol::{Camera, Look};
use garasu::scene::render::Renderer;

const SIZE: (u32, u32) = (80, 60);
const WINDOW: (u32, u32) = (64, 40);

fn gpu() -> Option<GpuContext> {
    common::gpu("scene_capture")
}

fn stage(gpu: &GpuContext, spp: u32, chunk: u32) -> Renderer {
    let mut r = renderer(gpu);
    let mut v = Vec::new();
    quad(&mut v, [[-6.0, 0.0, -6.0], [-6.0, 0.0, 6.0], [6.0, 0.0, 6.0], [6.0, 0.0, -6.0]], [0.0, 1.0, 0.0], [0.6; 3], 0.0, 0.8);
    r.set_mesh(&gpu.device, "ground".into(), &surface(v, false));
    r.set_mesh(&gpu.device, "block".into(), &cuboid([-0.5, 0.0, -0.5], [0.5, 1.2, 0.5], [0.7, 0.3, 0.2], 0.0, 0.4, false));
    r.set_look(Look { view: "path".into(), path_spp: spp, path_chunk: chunk, path_seed: 7, ..Look::default() });
    r.camera = Camera { eye: [2.5, 1.8, 3.5], target: [0.0, 0.5, 0.0], ..Camera::default() };
    r
}

#[test]
fn a_capture_in_small_chunks_equals_one_submission() {
    let Some(gpu) = gpu() else { return };
    let run = |chunk: u32| {
        let mut r = stage(&gpu, 256, chunk);
        let frame = r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
        assert_eq!(r.path_samples(), 256, "chunk {chunk}");
        (frame, bytes(&r.accumulation(&gpu.device, &gpu.queue).expect("an accumulation")))
    };
    let (one, small) = (run(0), run(4));
    let differ = one.1.iter().zip(&small.1).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{differ} bytes of the accumulation differ between one submission and chunks of 4");
    assert!(one.0 == small.0, "the captured frame differs between one submission and chunks of 4");
}

#[test]
fn repeated_captures_beside_a_window_go_on_adding_until_the_camera_moves() {
    let Some(gpu) = gpu() else { return };
    let mut r = stage(&gpu, 16, 16);
    let mut frame = Vec::new();
    for _ in 0..16 {
        frame = r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
        r.capture(&gpu.device, &gpu.queue, WINDOW).expect("a window frame");
    }
    r.capture(&gpu.device, &gpu.queue, WINDOW).expect("a window frame");
    assert_eq!(r.path_samples(), 17 * 16, "the window's frames stopped adding");
    let mut once = stage(&gpu, 256, 0);
    let whole = once.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
    assert!(frame == whole, "16 captures of 16 spp beside a window are not one capture of 256 spp");
    r.camera.eye = [2.6, 1.8, 3.5];
    r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
    assert_eq!(r.path_samples(), 16, "a moved camera kept adding to the old picture");
}
