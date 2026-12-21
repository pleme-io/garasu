mod common;

use std::time::Instant;

use common::cpu::{D3, Tri, camera_ray, d3, image, lambert_radiance_nee, means, quadrants, tris_of};
use common::stages::{bytes, cuboid, quad, renderer, sphere, until};
use garasu::GpuContext;
use garasu::scene::math::Vec3;
use garasu::scene::path::PATH_WGSL;
use garasu::scene::protocol::{Camera, Look, MeshData};
use garasu::scene::render::Renderer;

const FURNACE: (u32, u32) = (64, 64);
const CORNELL: (u32, u32) = (48, 48);
const WHITE: Vec3 = [0.725, 0.71, 0.68];
const RED: Vec3 = [0.63, 0.065, 0.05];
const GREEN: Vec3 = [0.14, 0.45, 0.091];
const LIGHT_RGB: Vec3 = [1.0, 12.0 / 17.0, 4.0 / 17.0];
const LIGHT_SCALE: f32 = 17.0;
const CORNELL_BOUNCES: u32 = 16;
const WHOLE_BAR: f64 = 0.01;
const QUADRANT_BAR: f64 = 0.015;

fn gpu() -> Option<GpuContext> {
    common::gpu("scene_light")
}

fn furnace_look(sky: f32, bsdf: &str, seed: u32) -> Look {
    Look {
        view: "path".into(),
        path_sky: "uniform".into(),
        path_bsdf: bsdf.into(),
        sky_rgb: [sky; 3],
        sun_rgb: [0.0; 3],
        path_bounces: 64,
        path_spp: 64,
        path_seed: seed,
        path_max_samples: 0,
        ..Look::default()
    }
}

fn furnace_camera() -> Camera {
    Camera { eye: [0.0, 0.6, 4.5], target: [0.0, 0.0, 0.0], up: [0.0, 1.0, 0.0], fov: 40.0, near: 0.05, ..Camera::default() }
}

fn furnace(gpu: &GpuContext, albedo: f32, crevice: bool, look: Look) -> Renderer {
    let mut r = renderer(gpu);
    r.set_mesh(&gpu.device, "ball".into(), &sphere([0.0; 3], 1.0, 48, 96, [albedo; 3], None));
    if crevice {
        r.set_mesh(&gpu.device, "block".into(), &cuboid([1.05, -1.0, -0.8], [1.9, 0.6, 0.8], [albedo; 3], 0.0, 1.0, false));
    }
    r.set_look(look);
    r.camera = furnace_camera();
    r
}

fn luminance(p: &[f32; 4]) -> f64 {
    let n = f64::from(p[3].max(1.0));
    (0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])) / n
}

/// The furnace's worst error: the largest relative gap between a pixel's
/// mean and what it should read.
fn furnace_error(acc: &[[f32; 4]], expect: impl Fn(usize) -> Option<f64>) -> (f64, f64) {
    let (mut worst, mut sum, mut n) = (0.0f64, 0.0, 0.0);
    for (i, p) in acc.iter().enumerate() {
        if let Some(e) = expect(i) {
            let gap = (luminance(p) - e) / e;
            worst = worst.max(gap.abs());
            sum += gap;
            n += 1.0;
        }
    }
    (worst, sum / n)
}

/// Whether every corner of a pixel's footprint meets a sphere of radius
/// `r` at the origin, or none does.
fn covered(i: usize, r: f64) -> (bool, bool) {
    let camera = furnace_camera();
    let (x, y) = ((i as u32 % FURNACE.0) as f64, (i as u32 / FURNACE.0) as f64);
    let hits: Vec<bool> = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        .iter()
        .map(|(dx, dy)| {
            let (o, d) = camera_ray(&camera, FURNACE, x + dx, y + dy);
            let b = o[0] * d[0] + o[1] * d[1] + o[2] * d[2];
            let c = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - r * r;
            b * b - c >= 0.0
        })
        .collect();
    (hits.iter().all(|h| *h), hits.iter().all(|h| !*h))
}

fn cornell_quad(out: &mut Vec<f32>, mm: [[f32; 3]; 4], rgb: Vec3) {
    let c = mm.map(|p| p.map(|f| f / 1000.0));
    let n = garasu::scene::math::normalize(garasu::scene::math::cross(
        garasu::scene::math::sub(c[1], c[0]),
        garasu::scene::math::sub(c[2], c[0]),
    ));
    quad(out, c, n, rgb, 0.0, 1.0);
}

fn block(out: &mut Vec<f32>, faces: &[[[f32; 3]; 4]]) {
    for f in faces {
        cornell_quad(out, *f, WHITE);
    }
}

/// The Cornell box as measured by the Cornell Program of Computer
/// Graphics, in metres: walls, the two blocks and the ceiling light.
fn cornell_meshes(light: f32) -> Vec<(&'static str, MeshData, D3)> {
    let mut white = Vec::new();
    cornell_quad(&mut white, [[552.8, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 559.2], [549.6, 0.0, 559.2]], WHITE);
    cornell_quad(&mut white, [[556.0, 548.8, 0.0], [556.0, 548.8, 559.2], [0.0, 548.8, 559.2], [0.0, 548.8, 0.0]], WHITE);
    cornell_quad(&mut white, [[549.6, 0.0, 559.2], [0.0, 0.0, 559.2], [0.0, 548.8, 559.2], [556.0, 548.8, 559.2]], WHITE);
    block(&mut white, &[
        [[130.0, 165.0, 65.0], [82.0, 165.0, 225.0], [240.0, 165.0, 272.0], [290.0, 165.0, 114.0]],
        [[290.0, 0.0, 114.0], [290.0, 165.0, 114.0], [240.0, 165.0, 272.0], [240.0, 0.0, 272.0]],
        [[130.0, 0.0, 65.0], [130.0, 165.0, 65.0], [290.0, 165.0, 114.0], [290.0, 0.0, 114.0]],
        [[82.0, 0.0, 225.0], [82.0, 165.0, 225.0], [130.0, 165.0, 65.0], [130.0, 0.0, 65.0]],
        [[240.0, 0.0, 272.0], [240.0, 165.0, 272.0], [82.0, 165.0, 225.0], [82.0, 0.0, 225.0]],
    ]);
    block(&mut white, &[
        [[423.0, 330.0, 247.0], [265.0, 330.0, 296.0], [314.0, 330.0, 456.0], [472.0, 330.0, 406.0]],
        [[423.0, 0.0, 247.0], [423.0, 330.0, 247.0], [472.0, 330.0, 406.0], [472.0, 0.0, 406.0]],
        [[472.0, 0.0, 406.0], [472.0, 330.0, 406.0], [314.0, 330.0, 456.0], [314.0, 0.0, 456.0]],
        [[314.0, 0.0, 456.0], [314.0, 330.0, 456.0], [265.0, 330.0, 296.0], [265.0, 0.0, 296.0]],
        [[265.0, 0.0, 296.0], [265.0, 330.0, 296.0], [423.0, 330.0, 247.0], [423.0, 0.0, 247.0]],
    ]);
    let mut red = Vec::new();
    cornell_quad(&mut red, [[552.8, 0.0, 0.0], [549.6, 0.0, 559.2], [556.0, 548.8, 559.2], [556.0, 548.8, 0.0]], RED);
    let mut green = Vec::new();
    cornell_quad(&mut green, [[0.0, 0.0, 559.2], [0.0, 0.0, 0.0], [0.0, 548.8, 0.0], [0.0, 548.8, 559.2]], GREEN);
    let mut lamp = Vec::new();
    cornell_quad(&mut lamp, [[343.0, 548.7, 227.0], [343.0, 548.7, 332.0], [213.0, 548.7, 332.0], [213.0, 548.7, 227.0]], LIGHT_RGB);
    let surface = |m: Vec<f32>, s: Option<[f32; 2]>| {
        let n = m.len() / 11;
        MeshData { surface: s.map(|s| s.repeat(n)).unwrap_or_default(), ..common::stages::surface(m, false) }
    };
    let emit = d3(LIGHT_RGB).map(|c| c * f64::from(light));
    vec![
        ("white", surface(white, None), [0.0; 3]),
        ("red", surface(red, None), [0.0; 3]),
        ("green", surface(green, None), [0.0; 3]),
        ("light", surface(lamp, Some([6.0, light])), emit),
    ]
}

fn cornell_camera() -> Camera {
    Camera { eye: [0.278, 0.273, -0.8], target: [0.278, 0.273, 0.0], up: [0.0, 1.0, 0.0], fov: 39.3077, near: 0.01, ..Camera::default() }
}

fn cornell_look(spp: u32, seed: u32) -> Look {
    Look {
        view: "path".into(),
        path_sky: "uniform".into(),
        path_bsdf: "lambert".into(),
        sky_rgb: [0.0; 3],
        sun_rgb: [0.0; 3],
        path_bounces: CORNELL_BOUNCES,
        path_spp: spp,
        path_seed: seed,
        path_max_samples: 0,
        ..Look::default()
    }
}

fn cornell(gpu: &GpuContext, light: f32, look: Look) -> Renderer {
    let mut r = renderer(gpu);
    for (id, mesh, _) in cornell_meshes(light) {
        r.set_mesh(&gpu.device, id.into(), &mesh);
    }
    r.set_look(look);
    r.camera = cornell_camera();
    r
}

#[test]
fn no_light_gives_a_black_frame() {
    let Some(gpu) = gpu() else { return };
    let mut dark_box = cornell(&gpu, 0.0, cornell_look(16, 1));
    let acc = until(&gpu, &mut dark_box, CORNELL, 256);
    assert!(dark_box.path_samples() >= 256);
    let lit = acc.iter().filter(|p| p[0] != 0.0 || p[1] != 0.0 || p[2] != 0.0).count();
    assert_eq!(lit, 0, "{lit} pixels of an unlit Cornell box hold light");
    let mut dark_sky = furnace(&gpu, 0.8, true, furnace_look(0.0, "lambert", 1));
    let acc = until(&gpu, &mut dark_sky, FURNACE, 64);
    assert!(acc.iter().all(|p| p[..3].iter().all(|c| *c == 0.0)), "a furnace under a black sky holds light");
    let rgb = dark_sky.capture(&gpu.device, &gpu.queue, FURNACE).expect("a frame");
    assert!(rgb.iter().all(|b| *b == 0), "a furnace under a black sky draws light");
}

#[test]
fn the_furnace_frames_are_identical_over_two_runs() {
    let Some(gpu) = gpu() else { return };
    let run = |seed: u32| {
        let mut r = furnace(&gpu, 0.8, true, furnace_look(1.0, "coat", seed));
        bytes(&until(&gpu, &mut r, FURNACE, 64))
    };
    let (a, b, other) = (run(4), run(4), run(5));
    let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!(differ, 0, "{differ} bytes differ between two furnace runs of one seed");
    assert!(a != other, "another seed gives the same furnace frame");
}

#[test]
fn a_white_furnace_vanishes_and_energy_is_never_created() {
    let Some(gpu) = gpu() else { return };
    let mut white = furnace(&gpu, 1.0, true, furnace_look(1.0, "lambert", 2));
    let acc = until(&gpu, &mut white, FURNACE, 4096);
    let mut lost: Vec<(usize, usize, f64)> = acc.iter().enumerate().map(|(i, p)| (i % 64, i / 64, luminance(p))).collect();
    lost.sort_by(|a, b| a.2.total_cmp(&b.2));
    lost.truncate(6);
    eprintln!("scene_light: the white furnace's darkest pixels {lost:.4?}");
    let (worst, mean) = furnace_error(&acc, |_| Some(1.0));
    let mut grey = furnace(&gpu, 0.5, false, furnace_look(1.0, "lambert", 2));
    let acc = until(&gpu, &mut grey, FURNACE, 4096);
    let (grey_worst, grey_mean) = furnace_error(&acc, |i| match covered(i, 0.97) {
        (true, _) => Some(0.5),
        (false, true) if covered(i, 1.01).1 => Some(1.0),
        _ => None,
    });
    let mut coat = furnace(&gpu, 1.0, true, furnace_look(1.0, "coat", 2));
    let acc = until(&gpu, &mut coat, FURNACE, 1024);
    let ball: Vec<f64> = acc.iter().enumerate().filter(|(i, _)| covered(*i, 0.97).0).map(|(_, p)| luminance(p)).collect();
    let coat_mean = ball.iter().sum::<f64>() / ball.len() as f64;
    let coat_max = ball.iter().copied().fold(0.0f64, f64::max);
    eprintln!(
        "scene_light: white furnace (lambert, albedo 1, crevice) worst {:.4}% mean {:+.4}%; grey ball (albedo 0.5) worst {:.4}% mean {:+.4}% over {} pixels; coat albedo 1 on the ball: mean {coat_mean:.4}, brightest pixel {coat_max:.4}",
        worst * 100.0,
        mean * 100.0,
        grey_worst * 100.0,
        grey_mean * 100.0,
        acc.len()
    );
    assert!(worst < 0.005, "the white furnace is {:.3}% from the sky", worst * 100.0);
    assert!(grey_worst < 0.01, "the grey ball is {:.3}% from its albedo times the sky", grey_worst * 100.0);
    assert!(coat_mean <= 1.0, "the coat creates energy: the ball reads {coat_mean} under a sky of 1");
    assert!(coat_max <= 1.01, "a coat pixel reads {coat_max} under a sky of 1");
}

#[test]
fn albedo_above_one_is_refused_and_a_broken_bsdf_fails_the_furnace() {
    let refused = garasu::scene::protocol::Material {
        base: [1.05, 0.5, 0.5],
        metallic: 0.0,
        roughness: 0.5,
        pattern: 0.0,
        scale: 1.0,
        glass: false,
        casts: true,
    }
    .check();
    assert!(refused.is_err_and(|why| why.contains("albedo")), "a material with albedo 1.05 stands");
    let Some(gpu) = gpu() else { return };
    let honest = "return l.albedo / PI;";
    assert_eq!(PATH_WGSL.matches(honest).count(), 1, "the Lambert term is not where the control expects it");
    let mut r = furnace(&gpu, 1.0, true, furnace_look(1.0, "lambert", 3));
    r.set_path_source(Some(PATH_WGSL.replace(honest, "return l.albedo * 1.03 / PI;")));
    let acc = until(&gpu, &mut r, FURNACE, 64);
    let (worst, mean) = furnace_error(&acc, |_| Some(1.0));
    eprintln!("scene_light: a Lambert term 3% too bright reads worst {:.3}% mean {:+.3}% in the furnace", worst * 100.0, mean * 100.0);
    assert!(worst >= 0.01, "a BSDF that creates 3% energy passes the furnace: worst {:.4}%", worst * 100.0);
    r.set_path_source(None);
    let acc = until(&gpu, &mut r, FURNACE, 4096);
    assert!(furnace_error(&acc, |_| Some(1.0)).0 < 0.01, "the shipped kernel fails the furnace after the broken one");
}

#[test]
fn the_cornell_box_matches_a_long_f64_reference() {
    let Some(gpu) = gpu() else { return };
    let tris: Vec<Tri> = cornell_meshes(LIGHT_SCALE).iter().flat_map(|(_, m, emit)| tris_of(&m.vertices, *emit)).collect();
    let camera = cornell_camera();
    let cpu_spp = 2048;
    let started = Instant::now();
    let cpu = image(CORNELL, cpu_spp, 0x5eed, |x, y, draw| {
        let (o, d) = camera_ray(&camera, CORNELL, x, y);
        lambert_radiance_nee(&tris, CORNELL_BOUNCES, o, d, draw)
    });
    let cpu_time = started.elapsed();
    let cpu_q = quadrants(CORNELL, &cpu);
    let mut r = cornell(&gpu, LIGHT_SCALE, cornell_look(256, 7));
    let started = Instant::now();
    let acc = until(&gpu, &mut r, CORNELL, 65536);
    let gpu_time = started.elapsed();
    let gpu_px = means(&acc);
    let gpu_q = quadrants(CORNELL, &gpu_px);
    let mut worst = (0.0f64, 0.0f64);
    let mut rows = Vec::new();
    for q in 0..5 {
        for c in 0..3 {
            let (want, var) = (cpu_q[q].0[c], cpu_q[q].1[c]);
            let gap = (gpu_q[q].0[c] - want).abs() / want;
            let sigma = var.sqrt() / want;
            if gap > worst.0 {
                worst = (gap, sigma);
            }
            rows.push(format!("q{q}c{c} {want:.5}/{:.5} gap {:.3}% sigma {:.3}%", gpu_q[q].0[c], gap * 100.0, sigma * 100.0));
        }
    }
    let widest = (0..5).flat_map(|q| (0..3).map(move |c| (q, c))).map(|(q, c)| cpu_q[q].1[c].sqrt() / cpu_q[q].0[c]).fold(0.0f64, f64::max);
    eprintln!(
        "scene_light: cornell {}x{} cpu {cpu_spp} spp in {:.1} s, gpu {} spp in {:.2} s; whole {:.5?} vs {:.5?}; worst gap {:.3}% (cpu sigma there {:.3}%, widest sigma {:.3}%); {}",
        CORNELL.0,
        CORNELL.1,
        cpu_time.as_secs_f64(),
        r.path_samples(),
        gpu_time.as_secs_f64(),
        gpu_q[4].0,
        cpu_q[4].0,
        worst.0 * 100.0,
        worst.1 * 100.0,
        widest * 100.0,
        rows.join("; ")
    );
    let whole = (0..3).map(|c| (gpu_q[4].0[c] - cpu_q[4].0[c]).abs() / cpu_q[4].0[c]).fold(0.0f64, f64::max);
    let whole_sigma = (0..3).map(|c| cpu_q[4].1[c].sqrt() / cpu_q[4].0[c]).fold(0.0f64, f64::max);
    assert!(4.0 * whole_sigma < WHOLE_BAR, "the reference is too noisy for a {WHOLE_BAR} bar on the whole: sigma {whole_sigma}");
    assert!(5.0 * widest < QUADRANT_BAR, "the reference is too noisy for a {QUADRANT_BAR} bar on a quadrant: sigma {widest}");
    assert!(whole < WHOLE_BAR, "the Cornell box's mean is {:.3}% from the f64 reference", whole * 100.0);
    assert!(worst.0 < QUADRANT_BAR, "a Cornell quadrant is {:.3}% from the f64 reference", worst.0 * 100.0);
}
