mod common;

use std::f64::consts::PI;

use common::stages::{bytes, cuboid, quad, renderer, surface, until};
use garasu::GpuContext;
use garasu::scene::protocol::{Camera, Look};
use garasu::scene::render::Renderer;
use garasu::scene::sky::{EnvMap, read_hdr, write_hdr};

const SIZE: (u32, u32) = (96, 96);
const SKY_VARIABLE: &str = "GARASU_SKY_HDR";

fn gpu() -> Option<GpuContext> {
    common::gpu("scene_sky")
}

fn sky_path() -> String {
    std::env::var(SKY_VARIABLE).unwrap_or_else(|_| panic!("the nix check declares {SKY_VARIABLE}, the Poly Haven sky by hash"))
}

fn look(map: &str, rotation: f32, seed: u32) -> Look {
    Look {
        view: "path".into(),
        path_sky: "map".into(),
        path_sky_map: map.into(),
        path_sky_rotation: rotation,
        path_bsdf: "lambert".into(),
        sun_rgb: [0.0; 3],
        path_spp: 32,
        path_seed: seed,
        path_max_samples: 0,
        ..Look::default()
    }
}

fn top_down() -> Camera {
    Camera { eye: [0.0, 3.0, 0.0], target: [0.0, 0.0, 0.0], up: [0.0, 0.0, -1.0], fov: 60.0, near: 0.05, ..Camera::default() }
}

fn plate(gpu: &GpuContext, pole: bool, look: Look) -> Renderer {
    let mut r = renderer(gpu);
    let mut v = Vec::new();
    let h = 20.0;
    quad(&mut v, [[-h, 0.0, -h], [-h, 0.0, h], [h, 0.0, h], [h, 0.0, -h]], [0.0, 1.0, 0.0], [1.0; 3], 0.0, 1.0);
    r.set_mesh(&gpu.device, "plate".into(), &surface(v, false));
    if pole {
        r.set_mesh(&gpu.device, "pole".into(), &cuboid([-0.04, 0.0, -0.04], [0.04, 1.0, 0.04], [1.0; 3], 0.0, 1.0, false));
    }
    r.load_sky(&gpu.device, &look.path_sky_map).expect("the sky reads");
    r.set_look(look);
    r.camera = top_down();
    r
}

fn mean(acc: &[[f32; 4]]) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for p in acc {
        for k in 0..3 {
            sum[k] += f64::from(p[k]) / f64::from(p[3]);
        }
    }
    sum.map(|s| s / acc.len() as f64)
}

/// The world point on the plate a pixel's centre looks down at.
fn ground(i: usize) -> (f64, f64) {
    let (x, y) = ((i as u32 % SIZE.0) as f64 + 0.5, (i as u32 / SIZE.0) as f64 + 0.5);
    let half = 3.0 * (30f64).to_radians().tan();
    (half * (2.0 * x / f64::from(SIZE.0) - 1.0), half * (2.0 * y / f64::from(SIZE.1) - 1.0))
}

/// The direction of the pole's shadow on the plate, as an angle in the
/// plate's `atan2(z, x)`: the darkness-weighted centroid of the plate
/// around the pole, against the plate's brightness far from it.
fn shadow_angle(acc: &[[f32; 4]]) -> f64 {
    let lum = |p: &[f32; 4]| (0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])) / f64::from(p[3]);
    let far: Vec<f64> = acc.iter().enumerate().filter(|(i, _)| {
        let (x, z) = ground(*i);
        x.hypot(z) > 1.6
    }).map(|(_, p)| lum(p)).collect();
    let bright = far.iter().sum::<f64>() / far.len() as f64;
    let (mut sx, mut sz) = (0.0, 0.0);
    for (i, p) in acc.iter().enumerate() {
        let (x, z) = ground(i);
        let r = x.hypot(z);
        if r < 0.15 || r > 1.6 {
            continue;
        }
        let dark = ((bright - lum(p)) / bright).max(0.0);
        sx += dark * x;
        sz += dark * z;
    }
    sz.atan2(sx)
}

fn turn(a: f64) -> f64 {
    (a + PI).rem_euclid(2.0 * PI) - PI
}

#[test]
fn no_sky_lights_nothing() {
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().expect("a scratch dir");
    let black = dir.path().join("black.hdr");
    std::fs::write(&black, write_hdr(&EnvMap { width: 64, height: 32, rgb: vec![[0.0; 3]; 64 * 32] })).expect("a black sky");
    let mut r = plate(&gpu, true, look(black.to_str().expect("a path"), 0.0, 1));
    let acc = until(&gpu, &mut r, SIZE, 128);
    let lit = acc.iter().filter(|p| p[..3].iter().any(|c| *c != 0.0)).count();
    assert_eq!(lit, 0, "{lit} pixels hold light under a black sky");
    let rgb = r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
    assert!(rgb.iter().all(|b| *b == 0), "a black sky draws light");
}

#[test]
fn the_same_sky_and_seed_give_the_same_frame() {
    let Some(gpu) = gpu() else { return };
    let sky = sky_path();
    let run = |seed: u32| {
        let mut r = plate(&gpu, true, look(&sky, 30.0, seed));
        bytes(&until(&gpu, &mut r, SIZE, 64))
    };
    let (a, b, other) = (run(2), run(2), run(3));
    let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!(differ, 0, "{differ} bytes differ between two runs of one sky and seed");
    assert!(a != other, "another seed gives the same frame");
}

#[test]
fn the_maps_integral_equals_the_irradiance_on_a_white_plate() {
    let Some(gpu) = gpu() else { return };
    let sky = sky_path();
    let map = read_hdr(&std::fs::read(&sky).expect("the sky file")).expect("the sky reads");
    let (weights, total) = map.weights();
    let (brightest, share) = weights.iter().enumerate().fold((0, 0.0f64), |b, (i, w)| if *w > b.1 { (i, *w) } else { b });
    let sun = map.direction((brightest % map.width as usize) as f64, (brightest / map.width as usize) as f64, 0.0);
    let e = map.irradiance_up();
    let want = e.map(|c| c / PI);
    let mut r = plate(&gpu, false, look(&sky, 0.0, 4));
    let mut rows = Vec::new();
    let mut worst = 0.0f64;
    for spp in [64, 1024] {
        let got = mean(&until(&gpu, &mut r, SIZE, spp));
        worst = (0..3).map(|k| (got[k] - want[k]).abs() / want[k]).fold(0.0, f64::max);
        rows.push(format!("{spp} spp {got:.5?} worst {:.3}%", worst * 100.0));
    }
    eprintln!(
        "scene_sky: {}x{} map, brightest texel {:.2}% of the power at elevation {:.1} deg; irradiance on an upward plate {e:.4?}, radiance of a white plate {want:.5?}; frame {}",
        map.width,
        map.height,
        share / total * 100.0,
        sun[1].asin().to_degrees(),
        rows.join(", ")
    );
    assert!(worst < 0.01, "the white plate is {:.3}% from the map's integral", worst * 100.0);
}

#[test]
fn a_rotated_sky_turns_the_shadow_by_the_same_angle() {
    let Some(gpu) = gpu() else { return };
    let sky = sky_path();
    let map = read_hdr(&std::fs::read(&sky).expect("the sky file")).expect("the sky reads");
    let (weights, _) = map.weights();
    let brightest = weights.iter().enumerate().fold((0, 0.0f64), |b, (i, w)| if *w > b.1 { (i, *w) } else { b }).0;
    let mut angles = Vec::new();
    for degrees in [0.0f32, 90.0, 215.0] {
        let mut r = plate(&gpu, true, look(&sky, degrees, 5));
        let acc = until(&gpu, &mut r, SIZE, 512);
        let sun = map.direction((brightest % map.width as usize) as f64, (brightest / map.width as usize) as f64, f64::from(degrees).to_radians());
        angles.push((degrees, shadow_angle(&acc), turn(sun[2].atan2(sun[0]) + PI)));
    }
    eprintln!(
        "scene_sky: shadow azimuth by sky rotation (degrees, measured, the sun's opposite): {}",
        angles.iter().map(|(d, m, s)| format!("{d}: {:.2} / {:.2}", m.to_degrees(), s.to_degrees())).collect::<Vec<_>>().join(", ")
    );
    let base = angles[0].1;
    for (degrees, measured, _) in &angles[1..] {
        let turned = turn(measured - base).to_degrees();
        let want = turn(f64::from(*degrees).to_radians()).to_degrees();
        assert!((turned - want).abs() < 2.0, "a sky turned {degrees} deg turned the shadow {turned:.2} deg");
    }
}
