mod common;

use common::stages::{bytes, casa, cuboid, quad, renderer, surface, until};
use garasu::GpuContext;
use garasu::scene::denoise::Denoised;
use garasu::scene::path::PATH_WGSL;
use garasu::scene::protocol::{Camera, Look};
use garasu::scene::render::Renderer;

const SIZE: (u32, u32) = (96, 64);
const NOWHERE: &str = "/nonexistent/libOpenImageDenoise.dylib";

fn gpu() -> Option<GpuContext> {
    common::gpu("scene_denoise")
}

fn todays_kernel() -> String {
    let start = PATH_WGSL.find("struct Shading {").expect("the path kernel after its prelude");
    format!("{}{}", &PATH_WGSL[..start], include_str!("fixtures/path_b3408b4.wgsl"))
}

fn look(spp: u32, seed: u32, denoise: bool) -> Look {
    Look {
        view: "path".into(),
        tonemap: "agx".into(),
        path_spp: spp,
        path_max_samples: spp,
        path_seed: seed,
        path_denoise: denoise,
        ..Look::default()
    }
}

fn room(gpu: &GpuContext, look: Look) -> Renderer {
    let mut r = renderer(gpu);
    let mut v = Vec::new();
    quad(&mut v, [[-6.0, 0.0, -6.0], [-6.0, 0.0, 6.0], [6.0, 0.0, 6.0], [6.0, 0.0, -6.0]], [0.0, 1.0, 0.0], [0.6; 3], 0.0, 0.8);
    r.set_mesh(&gpu.device, "ground".into(), &surface(v, false));
    r.set_mesh(&gpu.device, "block".into(), &cuboid([-0.5, 0.0, -0.5], [0.5, 1.2, 0.5], [0.7, 0.3, 0.2], 0.0, 0.4, false));
    r.set_mesh(&gpu.device, "pane".into(), &cuboid([0.8, 0.0, -0.2], [1.6, 1.0, -0.1], [0.9; 3], 0.0, 0.05, true));
    r.set_look(look);
    r.camera = Camera { eye: [2.5, 1.8, 3.5], target: [0.0, 0.5, 0.0], ..Camera::default() };
    r
}

fn view(r: &mut Renderer) {
    r.camera = Camera { eye: [24.0, 9.0, -22.0], target: [9.0, 2.0, 4.0], up: [0.0, 1.0, 0.0], fov: 50.0, near: 0.05, ..Camera::default() };
}

fn rmse(a: &[[f32; 4]], reference: &[[f32; 4]]) -> f64 {
    let mean = |p: &[f32; 4]| [0, 1, 2].map(|k| f64::from(p[k]) / f64::from(p[3].max(1.0)));
    let sq: f64 = a
        .iter()
        .zip(reference)
        .map(|(x, y)| {
            let (x, y) = (mean(x), mean(y));
            (0..3).map(|k| (x[k] - y[k]).powi(2)).sum::<f64>()
        })
        .sum();
    (sq / (a.len() * 3) as f64).sqrt()
}

struct Errors {
    raw: f64,
    denoised: f64,
    raw_more: f64,
    millis: f64,
}

fn errors(gpu: &GpuContext, size: (u32, u32), reference_spp: u32, spp: u32, more: u32) -> Errors {
    let mut r = casa(gpu);
    view(&mut r);
    r.set_look(Look { path_spp: 16, path_max_samples: reference_spp, ..look(16, 1, false) });
    let reference = until(gpu, &mut r, size, reference_spp);
    let mut r = casa(gpu);
    view(&mut r);
    r.set_look(look(spp, 2, true));
    let raw = until(gpu, &mut r, size, spp);
    let denoised = r.denoised_film(&gpu.device, &gpu.queue).expect("a denoised film");
    let Denoised::Applied { samples, millis } = r.denoised().clone() else {
        panic!("the denoiser did not apply: {:?}", r.denoised());
    };
    assert_eq!(samples, spp);
    r.set_look(look(more, 2, false));
    let raw_more = until(gpu, &mut r, size, more);
    Errors { raw: rmse(&raw, &reference), denoised: rmse(&denoised, &reference), raw_more: rmse(&raw_more, &reference), millis }
}

#[test]
fn with_the_denoiser_off_the_frame_is_todays_byte_for_byte() {
    let Some(gpu) = gpu() else { return };
    let mut before = room(&gpu, look(32, 3, false));
    before.set_path_source(Some(todays_kernel()));
    let today = before.capture(&gpu.device, &gpu.queue, SIZE).expect("today's frame");
    let today_acc = bytes(&before.accumulation(&gpu.device, &gpu.queue).expect("today's accumulation"));
    let mut now = room(&gpu, look(32, 3, false));
    let frame = now.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
    let acc = bytes(&now.accumulation(&gpu.device, &gpu.queue).expect("an accumulation"));
    let differ = today_acc.iter().zip(&acc).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{differ} bytes of the accumulation differ from today's kernel");
    assert!(today == frame, "the frame with the denoiser off differs from today's");
    assert_eq!(now.denoised(), &Denoised::Off);
    assert!(now.denoised_film(&gpu.device, &gpu.queue).is_none());
}

#[test]
fn a_black_frame_stays_black() {
    let Some(gpu) = gpu() else { return };
    let dark = Look { sun_rgb: [0.0; 3], sky_rgb: [0.0; 3], ground_rgb: [0.0; 3], path_sky: "uniform".into(), ..look(8, 1, true) };
    let mut r = room(&gpu, dark.clone());
    let frame = r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
    let film = r.denoised_film(&gpu.device, &gpu.queue).expect("a denoised film");
    assert!(matches!(r.denoised(), Denoised::Applied { samples: 8, .. }), "{:?}", r.denoised());
    let lit: Vec<f32> = film.iter().flat_map(|p| p[..3].to_vec()).filter(|v| *v != 0.0).collect();
    assert!(
        lit.is_empty(),
        "the denoiser lit a black frame: {} values, from {:e} to {:e}",
        lit.len(),
        lit.iter().copied().fold(f32::INFINITY, f32::min),
        lit.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    );
    let (albedo, normal) = r.guides(&gpu.device, &gpu.queue).expect("guides");
    assert!(albedo.iter().any(|p| p[0] > 0.0) && normal.iter().any(|p| p[1] > 0.0), "the guides are empty");
    let mut off = room(&gpu, Look { path_denoise: false, ..dark });
    assert!(frame == off.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame"), "the denoised black frame differs from the raw one");
}

#[test]
fn one_input_gives_the_same_denoised_bytes() {
    let Some(gpu) = gpu() else { return };
    let film = |seed: u32| {
        let mut r = room(&gpu, look(16, seed, true));
        let frame = r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
        let film = bytes(&r.denoised_film(&gpu.device, &gpu.queue).expect("a denoised film"));
        (frame, film)
    };
    let (a, b, other) = (film(5), film(5), film(6));
    let differ = a.1.iter().zip(&b.1).filter(|(x, y)| x != y).count();
    assert_eq!(differ, 0, "{differ} bytes of one input's denoised film differ");
    assert!(a.0 == b.0, "one input's denoised frame differs");
    assert!(a.1 != other.1, "another seed denoises to the same film");
    let mut raw = room(&gpu, look(16, 5, false));
    assert!(raw.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame") != a.0, "the denoised frame is the raw one");
}

#[test]
fn denoised_16_spp_is_nearer_the_4096_spp_frame_than_raw_16_and_64() {
    let Some(gpu) = gpu() else { return };
    let e = errors(&gpu, (320, 200), 4096, 16, 64);
    eprintln!(
        "scene_denoise: casa-praia scale at 320x200 against 4096 spp: raw 16 spp rmse {:.5}, denoised 16 spp {:.5}, raw 64 spp {:.5}; denoise {:.1} ms",
        e.raw, e.denoised, e.raw_more, e.millis
    );
    assert!(e.denoised < e.raw, "denoised 16 spp {} is not nearer than raw 16 spp {}", e.denoised, e.raw);
    assert!(e.denoised < e.raw_more, "denoised 16 spp {} is not nearer than raw 64 spp {}", e.denoised, e.raw_more);
}

#[test]
fn a_missing_library_is_a_typed_absence_and_the_frame_is_raw() {
    let Some(gpu) = gpu() else { return };
    let mut raw = room(&gpu, look(16, 4, false));
    let today = raw.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
    let mut r = room(&gpu, Look { path_denoise_library: NOWHERE.into(), ..look(16, 4, true) });
    let frame = r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
    assert_eq!(
        r.denoised(),
        &Denoised::Absent { library: NOWHERE.into(), why: format!("{NOWHERE} does not load as Open Image Denoise") }
    );
    assert!(frame == today, "a missing denoiser changed the frame");
    assert!(r.denoised_film(&gpu.device, &gpu.queue).is_none(), "a missing denoiser gave a film");
    r.set_look(Look { path_denoise_library: String::new(), ..r.look.clone() });
    r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
    assert!(matches!(r.denoised(), Denoised::Applied { samples: 16, .. }), "the found library did not apply: {:?}", r.denoised());
}

#[test]
fn a_casa_praia_scale_frame_denoises_at_960_by_600() {
    let Some(gpu) = gpu() else { return };
    let e = errors(&gpu, (960, 600), 1024, 16, 64);
    eprintln!(
        "scene_denoise: casa-praia scale at 960x600 against 1024 spp: raw 16 spp rmse {:.5}, denoised 16 spp {:.5}, raw 64 spp {:.5}; denoise {:.1} ms",
        e.raw, e.denoised, e.raw_more, e.millis
    );
    assert!(e.denoised < e.raw, "denoised 16 spp {} is not nearer than raw 16 spp {}", e.denoised, e.raw);
}
