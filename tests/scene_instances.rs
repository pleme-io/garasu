mod common;

use std::time::Instant;

use common::stages::{Rng, bytes, instance, material, mesh, placed, renderer, until};
use garasu::GpuContext;
use garasu::scene::protocol::{Camera, Look, SceneData};
use garasu::scene::render::Renderer;
use garasu::scene::tess::Shape;

const SIZE: (u32, u32) = (96, 64);

fn gpu() -> Option<GpuContext> {
    common::gpu("scene_instances")
}

fn look(instancing: &str, seed: u32) -> Look {
    Look {
        view: "path".into(),
        path_spp: 16,
        path_max_samples: 0,
        path_seed: seed,
        path_instancing: instancing.into(),
        ..Look::default()
    }
}

fn shapes() -> Vec<(String, Shape)> {
    vec![
        ("tuft".into(), Shape::Tuft { lo: [-0.3, 0.0, -0.3], hi: [0.3, 0.6, 0.3], blades: 7 }),
        ("stone".into(), Shape::RoundBox { lo: [-0.2, 0.0, -0.15], hi: [0.2, 0.2, 0.15], r: 0.06, segments: 2 }),
    ]
}

/// A meadow: a ground mesh and `n` tufts and stones at seeded places,
/// turns and sizes, every fifth a stone.
fn meadow(gpu: &GpuContext, n: usize, side: f32, look: Look) -> (Renderer, SceneData) {
    let mut rng = Rng(11);
    let instances = (0..n)
        .map(|i| {
            let at = [rng.range(-side, side), 0.0, rng.range(-side, side)];
            let s = rng.range(0.6, 1.6);
            let shape = if i % 5 == 0 { "stone" } else { "tuft" };
            let m = if i % 5 == 0 { "rock" } else { "grass" };
            (format!("i{i:06}"), instance(shape, m, placed(at, rng.range(0.0, 6.28), [s, s * rng.range(0.7, 1.3), s])))
        })
        .collect();
    let scene = SceneData {
        shapes: shapes(),
        materials: vec![("grass".into(), material([0.25, 0.5, 0.12], false)), ("rock".into(), material([0.45, 0.43, 0.4], false))],
        instances,
        refused: Vec::new(),
    };
    let mut r = renderer(gpu);
    let g = side + 50.0;
    r.set_mesh(&gpu.device, "ground".into(), &mesh(&[[[-g, 0.0, -g], [-g, 0.0, g], [g, 0.0, g]], [[-g, 0.0, -g], [g, 0.0, g], [g, 0.0, -g]]]));
    let refused = r.set_scene(&gpu.device, scene.clone());
    assert!(refused.is_empty(), "{refused:?}");
    r.set_look(look);
    r.camera = Camera { eye: [0.0, 1.6, side + 2.0], target: [0.0, 0.3, side - 4.0], fov: 50.0, ..Camera::default() };
    (r, scene)
}

fn rmse(a: &[[f32; 4]], b: &[[f32; 4]]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| (0..3).map(|c| (f64::from(p[c] / p[3]) - f64::from(q[c] / q[3])).powi(2)).sum::<f64>())
        .sum();
    (sum / (a.len() * 3) as f64).sqrt()
}

fn mean(a: &[[f32; 4]]) -> f64 {
    a.iter().map(|p| (0..3).map(|c| f64::from(p[c] / p[3])).sum::<f64>()).sum::<f64>() / (a.len() * 3) as f64
}

#[test]
fn zero_instances_draw_nothing() {
    let Some(gpu) = gpu() else { return };
    let sky = |instancing: &str| {
        let mut r = renderer(&gpu);
        let scene = SceneData { shapes: shapes(), materials: vec![("grass".into(), material([0.3; 3], false))], ..SceneData::default() };
        assert!(r.set_scene(&gpu.device, scene).is_empty());
        r.set_look(Look { path_sky: "uniform".into(), sky_rgb: [0.7, 0.8, 0.9], sun_rgb: [0.0; 3], ..look(instancing, 4) });
        until(&gpu, &mut r, SIZE, 32)
    };
    let (top, flat) = (sky("tlas"), sky("flat"));
    let differ = bytes(&top).iter().zip(bytes(&flat)).filter(|(a, b)| **a != *b).count();
    assert_eq!(differ, 0, "{differ} bytes of an empty instanced stage differ from the empty flat stage");
    let off = top.iter().filter(|p| (0..3).any(|c| (p[c] / p[3] - [0.7, 0.8, 0.9][c]).abs() > 1e-5)).count();
    assert_eq!(off, 0, "{off} pixels of a stage with no instances are not the sky");
}

#[test]
fn one_meadow_and_seed_give_the_same_frame() {
    let Some(gpu) = gpu() else { return };
    let run = |seed: u32| bytes(&until(&gpu, &mut meadow(&gpu, 400, 6.0, look("tlas", seed)).0, SIZE, 32));
    let (a, b, other) = (run(2), run(2), run(3));
    let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!(differ, 0, "{differ} bytes differ between two runs of one meadow and seed");
    assert!(a != other, "another seed gives the same frame");
}

#[test]
fn instanced_and_flattened_give_the_same_frame() {
    let Some(gpu) = gpu() else { return };
    let spp = 1024;
    let frame = |instancing: &str, seed: u32| until(&gpu, &mut meadow(&gpu, 400, 6.0, look(instancing, seed)).0, SIZE, spp);
    let (top, flat, again) = (frame("tlas", 1), frame("flat", 1), frame("flat", 2));
    let gap = rmse(&top, &flat);
    let noise = rmse(&flat, &again);
    let shift = (mean(&top) / mean(&flat) - 1.0).abs();
    eprintln!(
        "scene_instances: 400 instances at {spp} spp: instanced against flattened rmse {gap:.5} (one seed), flattened against itself {noise:.5} (two seeds); means {:.5} and {:.5} ({:.4}%)",
        mean(&top),
        mean(&flat),
        shift * 100.0
    );
    assert!(gap < noise, "the instanced frame is {gap:.5} from the flattened one, past the noise of two seeds ({noise:.5})");
    assert!(shift < 0.002, "the instanced frame's mean is {:.4}% from the flattened one", shift * 100.0);
}

#[test]
fn a_transform_of_zero_scale_is_refused_and_its_siblings_stand() {
    let Some(gpu) = gpu() else { return };
    let (mut r, mut scene) = meadow(&gpu, 4, 2.0, look("tlas", 1));
    scene.instances = vec![
        ("flat".into(), instance("tuft", "grass", placed([0.0; 3], 0.0, [1.0, 0.0, 1.0]))),
        ("void".into(), instance("tuft", "grass", placed([0.0; 3], 0.0, [0.0; 3]))),
        ("kept".into(), instance("tuft", "grass", placed([0.5, 0.0, 0.5], 0.0, [1.0; 3]))),
    ];
    let refused = r.set_scene(&gpu.device, scene);
    let names: Vec<&str> = refused.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(names, ["flat", "void"], "{refused:?}");
    assert!(refused.iter().all(|(_, why)| why.contains("flattens")), "{refused:?}");
    assert_eq!(r.instances.counts().2, 5, "the refused instances took their siblings down");
    let acc = until(&gpu, &mut r, SIZE, 8);
    assert!(acc.iter().flatten().all(|f| f.is_finite()), "a stage beside refused instances draws a value that is not finite");
}

#[test]
fn a_hundred_thousand_tufts_trace_at_interactive_rates() {
    let Some(gpu) = gpu() else { return };
    let n = 100_000;
    let size = (960, 600);
    let made = Instant::now();
    let (mut r, _) = meadow(&gpu, n, 150.0, look("tlas", 1));
    let placed = made.elapsed();
    r.set_look(Look { path_spp: 1, ..look("tlas", 1) });
    let built = Instant::now();
    r.accumulate(&gpu.device, &gpu.queue, size);
    r.accumulation(&gpu.device, &gpu.queue).expect("a first frame");
    let first = built.elapsed();
    let frames = 32;
    let timed = Instant::now();
    for _ in 0..frames {
        r.accumulate(&gpu.device, &gpu.queue, size);
    }
    let acc = r.accumulation(&gpu.device, &gpu.queue).expect("an accumulation");
    let per = timed.elapsed().as_secs_f64() / f64::from(frames);
    let lit = acc.iter().filter(|p| p[0] > 0.0).count();
    let triangles = 35 * (n - n / 5);
    eprintln!(
        "scene_instances: {n} instances ({} tufts of 35 triangles, {} stones) placed in {:.2} s; stage and first sample in {:.2} s; {:.1} ms a sample per pixel at {}x{} ({:.1} spp/s, {:.1} M paths/s); {lit} of {} pixels lit; the tufts alone flattened would be {triangles} triangles",
        n - n / 5,
        n / 5,
        placed.as_secs_f64(),
        first.as_secs_f64(),
        per * 1000.0,
        size.0,
        size.1,
        1.0 / per,
        f64::from(size.0 * size.1) / per / 1e6,
        acc.len()
    );
    assert!(lit > acc.len() / 2, "only {lit} pixels are lit");
    assert!(per < 0.2, "a sample per pixel takes {:.0} ms", per * 1000.0);
}
