mod common;

use common::stages::{bytes, cuboid, quad, renderer, surface, until};
use garasu::GpuContext;
use garasu::scene::path::PATH_WGSL;
use garasu::scene::protocol::{Camera, Look, MeshData};
use garasu::scene::render::Renderer;

const SIZE: (u32, u32) = (96, 64);
const EDGE: (u32, u32) = (256, 128);
const FOV: f32 = 30.0;

fn gpu() -> Option<GpuContext> {
    common::gpu("scene_camera")
}

fn look(spp: u32, seed: u32) -> Look {
    Look { view: "path".into(), path_spp: spp, path_seed: seed, path_max_samples: 0, ..Look::default() }
}

fn stage(gpu: &GpuContext, camera: Camera, look: Look) -> Renderer {
    let mut r = renderer(gpu);
    let mut v = Vec::new();
    quad(&mut v, [[-20.0, 0.0, -20.0], [-20.0, 0.0, 20.0], [20.0, 0.0, 20.0], [20.0, 0.0, -20.0]], [0.0, 1.0, 0.0], [0.5; 3], 0.0, 1.0);
    r.set_mesh(&gpu.device, "ground".into(), &surface(v, false));
    r.set_mesh(&gpu.device, "near".into(), &cuboid([-1.2, 0.0, 0.5], [-0.6, 0.8, 1.1], [0.7, 0.3, 0.2], 0.0, 0.6, false));
    r.set_mesh(&gpu.device, "far".into(), &cuboid([0.6, 0.0, -3.0], [1.4, 1.6, -2.2], [0.2, 0.4, 0.7], 0.0, 0.4, false));
    r.set_look(look);
    r.camera = camera;
    r
}

fn eye() -> Camera {
    Camera { eye: [0.0, 1.2, 4.0], target: [0.0, 0.6, 0.0], ..Camera::default() }
}

/// An emitter filling the half of the view right of the axis, `d` metres
/// out, under a black sky: its edge blurred by the lens is the profile.
fn edge(gpu: &GpuContext, camera: Camera, d: f32, spp: u32) -> Renderer {
    let mut r = renderer(gpu);
    let mut v = Vec::new();
    let z = -d;
    quad(&mut v, [[0.0, -50.0, z], [50.0, -50.0, z], [50.0, 50.0, z], [0.0, 50.0, z]], [0.0, 0.0, 1.0], [1.0; 3], 0.0, 1.0);
    let n = v.len() / 11;
    r.set_mesh(&gpu.device, "glow".into(), &MeshData { surface: [6.0, 1.0].repeat(n), ..surface(v, false) });
    r.set_look(Look {
        path_sky: "uniform".into(),
        sky_rgb: [0.0; 3],
        sun_rgb: [0.0; 3],
        path_bsdf: "lambert".into(),
        path_bounces: 1,
        ..look(spp, 9)
    });
    r.camera = camera;
    r
}

fn lens(fstop: f32, focus: f32) -> Camera {
    Camera { eye: [0.0; 3], target: [0.0, 0.0, -1.0], fov: FOV, fstop, focus, ..Camera::default() }
}

/// The blur's diameter in pixels from the edge profile: the line spread
/// of a disc of diameter c has a variance of c^2/16, the pixel adds 1/12.
fn blur(acc: &[[f32; 4]]) -> (f64, f64) {
    let (w, h) = (EDGE.0 as usize, EDGE.1 as usize);
    let column: Vec<f64> = (0..w)
        .map(|x| (0..h).map(|y| f64::from(acc[y * w + x][0]) / f64::from(acc[y * w + x][3])).sum::<f64>() / h as f64)
        .collect();
    let spread: Vec<(f64, f64)> = column.windows(2).enumerate().map(|(i, p)| (i as f64 + 1.0, p[1] - p[0])).collect();
    let mass: f64 = spread.iter().map(|s| s.1).sum();
    let mean = spread.iter().map(|s| s.0 * s.1).sum::<f64>() / mass;
    let var = spread.iter().map(|s| (s.0 - mean).powi(2) * s.1).sum::<f64>() / mass;
    (4.0 * (var - 1.0 / 12.0).max(0.0).sqrt(), var)
}

/// The kernel with the pinhole camera it had before the lens: one ray
/// from the eye through the jittered pixel.
fn todays_kernel() -> String {
    let (from, to) = ("let ndc = vec4<f32>(2.0 * x - 1.0, 1.0 - 2.0 * y, 0.5, 1.0);\n", "        var l = radiance(");
    let start = PATH_WGSL.find(from).expect("the camera ray's NDC") + from.len();
    let end = start + PATH_WGSL[start..].find(to).expect("the first radiance call");
    let pinhole = "        let wp = p.inv_view_proj * ndc;\n        let dir = normalize(wp.xyz / wp.w - p.eye.xyz);\n        let eye = p.eye.xyz;\n";
    format!("{}{pinhole}{}", &PATH_WGSL[..start], &PATH_WGSL[end..])
}

#[test]
fn a_pinhole_camera_reproduces_todays_frame() {
    let Some(gpu) = gpu() else { return };
    let mut before = stage(&gpu, eye(), look(8, 1));
    before.set_path_source(Some(todays_kernel()));
    let today = bytes(&until(&gpu, &mut before, SIZE, 64));
    let inert = Camera { fstop: 0.0, focus: 2.5, sensor: 36.0, shutter: 0.0, ..eye() };
    let pinhole = bytes(&until(&gpu, &mut stage(&gpu, inert, look(8, 1)), SIZE, 64));
    let differ = today.iter().zip(&pinhole).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{differ} bytes of a pinhole camera differ from today's frame");
    let open = bytes(&until(&gpu, &mut stage(&gpu, Camera { fstop: 2.0, focus: 1.0, ..eye() }, look(8, 1)), SIZE, 64));
    assert!(open != today, "an open lens draws today's frame");
}

#[test]
fn one_lens_shutter_and_seed_give_the_same_frame() {
    let Some(gpu) = gpu() else { return };
    let moving = Camera { fstop: 1.4, focus: 2.0, shutter: 0.5, eye_end: Some([0.4, 1.2, 4.0]), target_end: Some([0.3, 0.6, 0.0]), ..eye() };
    let run = |seed: u32| bytes(&until(&gpu, &mut stage(&gpu, moving.clone(), look(8, seed)), SIZE, 64));
    let (a, b, other) = (run(3), run(3), run(4));
    let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!(differ, 0, "{differ} bytes differ between two runs of one lens, shutter and seed");
    assert!(a != other, "another seed gives the same frame");
    let still = bytes(&until(&gpu, &mut stage(&gpu, Camera { shutter: 0.0, ..moving.clone() }, look(8, 3)), SIZE, 64));
    assert!(still != a, "an open shutter over a moving camera draws the still frame");
}

#[test]
fn the_blur_circle_matches_the_thin_lens() {
    let Some(gpu) = gpu() else { return };
    let (d, s) = (10.0f64, 0.5f64);
    let mut rows = Vec::new();
    let mut worst = 0.0f64;
    for fstop in [1.4f32, 2.8] {
        let camera = lens(fstop, s as f32);
        let focal = f64::from(camera.sensor) / 2.0 / (f64::from(FOV).to_radians() / 2.0).tan() / 1000.0;
        let aperture = focal / f64::from(fstop);
        let want = aperture * focal * (d - s).abs() / (d * (s - focal)) / (f64::from(camera.sensor) / 1000.0 * s / (s - focal)) * f64::from(EDGE.1);
        let acc = until(&gpu, &mut edge(&gpu, camera, d as f32, 64), EDGE, 4096);
        let (got, var) = blur(&acc);
        assert!(var.is_finite(), "the edge at f/{fstop} has no finite spread");
        let gap = (got - want).abs() / want;
        worst = worst.max(gap);
        rows.push(format!("f/{fstop}: {got:.3} px against {want:.3} px ({:.2}%, line variance {var:.3})", gap * 100.0));
    }
    let (sharp, var) = blur(&until(&gpu, &mut edge(&gpu, lens(0.0, s as f32), d as f32, 64), EDGE, 1024));
    assert!(var.is_finite(), "the pinhole's edge has no finite spread");
    eprintln!("scene_camera: edge {d} m out, focus {s} m, {}x{}: {}; pinhole {sharp:.3} px (line variance {var:.4}, a pixel's 1/12 = 0.0833)", EDGE.0, EDGE.1, rows.join("; "));
    assert!(worst < 0.02, "the blur circle is {:.2}% from the thin-lens formula", worst * 100.0);
    assert!(sharp < 0.5, "a pinhole blurs the edge over {sharp:.3} px");
}

#[test]
fn aperture_zero_is_a_pinhole_and_nothing_divides_by_zero() {
    let Some(gpu) = gpu() else { return };
    let pinhole = bytes(&until(&gpu, &mut stage(&gpu, eye(), look(8, 2)), SIZE, 32));
    let zero = Camera { fstop: 0.0, focus: 0.0, ..eye() };
    assert_eq!(zero.lens_radius(), 0.0);
    let zeroed = bytes(&until(&gpu, &mut stage(&gpu, zero, look(8, 2)), SIZE, 32));
    assert!(zeroed == pinhole, "an f-number of zero is not the pinhole");
    let at_target = Camera { fstop: 2.0, focus: 0.0, ..eye() };
    let acc = until(&gpu, &mut stage(&gpu, at_target, look(8, 2)), SIZE, 32);
    assert!(acc.iter().flatten().all(|f| f.is_finite()), "focus zero gives a value that is not finite");
    let lit = acc.iter().filter(|p| p[0] > 0.0).count();
    assert!(lit > acc.len() / 2, "focus zero on an open lens draws {lit} lit pixels of {}", acc.len());
    for bad in [Camera { fstop: 0.01, ..eye() }, Camera { fstop: -2.0, ..eye() }, Camera { shutter: 1.5, ..eye() }, Camera { sensor: 0.0, ..eye() }] {
        assert!(bad.check().is_err(), "{bad:?} stands");
    }
}
