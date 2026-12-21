mod common;

use std::time::Instant;

use garasu::GpuContext;
use garasu::scene::bvh::{Bvh, Soup};
use garasu::scene::math::{self, Mat4, Vec3};
use garasu::scene::protocol::{Instance, Material, MeshData, SceneData};
use garasu::scene::render::Renderer;
use garasu::scene::tess::Shape;
use garasu::scene::trace::{Hit, Query, Ray};

const RAYS: usize = 10_000;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }

    fn point(&mut self, lo: f32, hi: f32) -> Vec3 {
        [self.range(lo, hi), self.range(lo, hi), self.range(lo, hi)]
    }

    fn unit(&mut self) -> Vec3 {
        loop {
            let p = self.point(-1.0, 1.0);
            let l = math::dot(p, p);
            if l > 1e-4 && l <= 1.0 {
                return math::normalize(p);
            }
        }
    }
}

fn renderer(gpu: &GpuContext) -> Renderer {
    Renderer::new(&gpu.device, wgpu::TextureFormat::Rgba8Unorm)
}

fn mesh(tris: &[[Vec3; 3]]) -> MeshData {
    let mut vertices = Vec::new();
    for t in tris {
        let n = math::normalize(math::cross(math::sub(t[1], t[0]), math::sub(t[2], t[0])));
        for p in t {
            vertices.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], 0.7, 0.6, 0.5, 0.0, 0.5]);
        }
    }
    MeshData { vertices, lines: Vec::new(), casts: true, glass: false, surface: Vec::new() }
}

fn material(base: Vec3, glass: bool) -> Material {
    Material { base, metallic: 0.0, roughness: 0.5, pattern: 0.0, scale: 1.0, glass, casts: true }
}

fn placed(at: Vec3, turn: f32, scale: Vec3) -> Mat4 {
    let (s, c) = turn.sin_cos();
    [
        c * scale[0], 0.0, -s * scale[0], 0.0,
        0.0, scale[1], 0.0, 0.0,
        s * scale[2], 0.0, c * scale[2], 0.0,
        at[0], at[1], at[2], 1.0,
    ]
}

fn records(instances: Vec<(String, Instance)>) -> SceneData {
    SceneData {
        shapes: vec![
            ("block".into(), Shape::Box { lo: [-0.5, 0.0, -0.5], hi: [0.5, 1.0, 0.5] }),
            ("chair".into(), Shape::RoundBox { lo: [-0.4, 0.0, -0.4], hi: [0.4, 0.8, 0.4], r: 0.08, segments: 3 }),
            ("pillow".into(), Shape::Cushion { lo: [-0.3, 0.0, -0.3], hi: [0.3, 0.2, 0.3], r: 0.06, puff: 0.04, segments: 2 }),
        ],
        materials: vec![
            ("wood".into(), material([0.5, 0.35, 0.2], false)),
            ("pane".into(), material([0.6, 0.7, 0.7], true)),
        ],
        instances,
        refused: Vec::new(),
    }
}

fn instance(shape: &str, material: &str, transform: Mat4) -> Instance {
    Instance { shape: shape.into(), material: material.into(), transform }
}

fn mixed(gpu: &GpuContext, seed: u64, reversed: bool) -> Renderer {
    let mut rng = Rng(seed);
    let tris: Vec<[Vec3; 3]> = (0..1500)
        .map(|_| {
            let c = rng.point(-12.0, 12.0);
            let s = rng.range(0.2, 1.5);
            [0, 1, 2].map(|_| {
                let d = rng.point(-s, s);
                [c[0] + d[0], c[1] + d[1], c[2] + d[2]]
            })
        })
        .collect();
    let shapes = ["block", "chair", "pillow"];
    let mut instances: Vec<(String, Instance)> = (0..18)
        .map(|i| {
            let at = rng.point(-10.0, 10.0);
            let scale = [rng.range(0.5, 2.0), rng.range(0.5, 2.0), rng.range(0.5, 2.0)];
            let t = placed(at, rng.range(0.0, 6.28), scale);
            let m = if i % 7 == 0 { "pane" } else { "wood" };
            (format!("i{i:02}"), instance(shapes[i % 3], m, t))
        })
        .collect();
    if reversed {
        instances.reverse();
    }
    let mut r = renderer(gpu);
    r.set_mesh(&gpu.device, "soup".into(), &mesh(&tris));
    r.set_mesh(&gpu.device, "slab".into(), &mesh(&[[[-14.0, -13.0, -14.0], [-14.0, -13.0, 14.0], [14.0, -13.0, 14.0]]]));
    r.pose(&gpu.queue, "slab", &placed([0.0, 0.5, 0.0], 0.3, [1.0, 1.0, 1.0]));
    let refused = r.set_scene(&gpu.device, records(instances));
    assert!(refused.is_empty(), "{refused:?}");
    r
}

struct Brute {
    t: f64,
    id: u32,
    margin: f64,
    cos: f64,
}

fn hit_f64(o: Vec3, d: Vec3, p: &[Vec3; 3]) -> Option<(f64, f64, f64)> {
    let f = |v: Vec3| v.map(f64::from);
    let (o, d, a, b, c) = (f(o), f(d), f(p[0]), f(p[1]), f(p[2]));
    let sub = |x: [f64; 3], y: [f64; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
    let cross = |x: [f64; 3], y: [f64; 3]| [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    let (e1, e2) = (sub(b, a), sub(c, a));
    let pv = cross(d, e2);
    let det = dot(e1, pv);
    if det.abs() < 1e-300 {
        return None;
    }
    let tv = sub(o, a);
    let u = dot(tv, pv) / det;
    let qv = cross(tv, e1);
    let v = dot(d, qv) / det;
    let t = dot(e2, qv) / det;
    let margin = u.min(v).min(1.0 - u - v);
    let n = cross(e1, e2);
    let cos = dot(d, n).abs() / (dot(n, n) * dot(d, d)).sqrt();
    (margin >= 0.0 && t > 0.0).then_some((t, margin, cos))
}

fn brute(soup: &Soup, ray: &Ray) -> Option<Brute> {
    let mut best: Option<Brute> = None;
    for (id, p) in soup.positions.iter().enumerate() {
        if let Some((t, margin, cos)) = hit_f64(ray.origin, ray.dir, p)
            && t < f64::from(ray.tmax)
            && best.as_ref().is_none_or(|b| t < b.t)
        {
            best = Some(Brute { t, id: id as u32, margin, cos });
        }
    }
    best
}

fn rays(soup: &Soup, rng: &mut Rng, count: usize) -> Vec<Ray> {
    (0..count)
        .map(|i| {
            let origin = rng.point(-16.0, 16.0);
            let dir = if i % 2 == 0 && !soup.positions.is_empty() {
                let p = soup.positions[(rng.next() * soup.len() as f32) as usize % soup.len()];
                let (a, b) = (rng.next(), rng.next());
                let (a, b) = if a + b > 1.0 { (1.0 - a, 1.0 - b) } else { (a, b) };
                let q: Vec3 = std::array::from_fn(|k| p[0][k] + a * (p[1][k] - p[0][k]) + b * (p[2][k] - p[0][k]));
                math::normalize(math::sub(q, origin))
            } else {
                rng.unit()
            };
            Ray { origin, tmin: 0.0, dir, tmax: f32::MAX }
        })
        .collect()
}

#[test]
fn an_empty_stage_builds_an_empty_bvh_and_misses_every_ray() {
    let Some(gpu) = common::gpu("scene_trace") else { return };
    let mut r = renderer(&gpu);
    let mut rng = Rng(7);
    let probe = rays(&Soup::default(), &mut rng, 256);
    for round in 0..2 {
        let stage = r.stage(&gpu.device);
        assert!(stage.bvh.is_empty(), "round {round}: {} nodes", stage.bvh.nodes.len());
        assert!(stage.bvh.triangles.is_empty() && stage.bvh.materials.is_empty());
        assert_eq!(stage.bvh.dropped, 0);
        for query in [Query::Closest, Query::Any] {
            let hits = r.trace(&gpu.device, &gpu.queue, &probe, query);
            assert_eq!(hits.len(), probe.len());
            let struck = hits.iter().filter(|h| !h.missed()).count();
            assert_eq!(struck, 0, "round {round}: {struck} rays struck an empty stage");
        }
        r.set_mesh(&gpu.device, "gone".into(), &mesh(&[[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]));
        assert_eq!(r.stage(&gpu.device).bvh.triangles.len(), 1);
        r.clear();
    }
    assert_eq!(r.stage_builds(), 4);
}

#[test]
fn the_same_stage_gives_byte_identical_buffers() {
    let Some(gpu) = common::gpu("scene_trace") else { return };
    let mut a = mixed(&gpu, 11, false);
    let mut b = mixed(&gpu, 11, true);
    let (sa, sb) = (a.stage(&gpu.device), b.stage(&gpu.device));
    assert!(!sa.bvh.is_empty());
    for (k, (x, y)) in sa.bvh.bytes().iter().zip(sb.bvh.bytes()).enumerate() {
        assert!(!x.is_empty(), "buffer {k} is empty");
        assert!(*x == y, "buffer {k} differs between two builds of one stage");
    }
    let again = Bvh::build(&a.soup());
    assert!(again.bytes() == a.stage(&gpu.device).bvh.bytes(), "a rebuild differs");
    assert_eq!(a.stage_builds(), 1);
}

#[test]
fn the_bvh_answers_as_a_brute_force_cast_over_every_triangle() {
    let Some(gpu) = common::gpu("scene_trace") else { return };
    let mut r = mixed(&gpu, 23, false);
    let soup = r.soup();
    let stage = r.stage(&gpu.device);
    eprintln!(
        "scene_trace: {} triangles, {} nodes, depth {}, {} materials",
        stage.bvh.triangles.len(),
        stage.bvh.nodes.len(),
        stage.bvh.depth,
        stage.bvh.materials.len()
    );
    let mut rng = Rng(5);
    let cast = rays(&soup, &mut rng, RAYS);
    let truth: Vec<Option<Brute>> = cast.iter().map(|ray| brute(&soup, ray)).collect();
    let closest = r.trace(&gpu.device, &gpu.queue, &cast, Query::Closest);
    assert_eq!(closest.len(), RAYS);
    let near = |t: f32, b: &Brute| (f64::from(t) - b.t).abs() <= 1e-5 * b.t.max(1.0) / b.cos.max(1e-3);
    let on_edge = |i: usize, id: u32| {
        hit_f64(cast[i].origin, cast[i].dir, &soup.positions[id as usize]).is_none_or(|(_, m, _)| m < 1e-4)
    };
    let (mut struck, mut edge, mut wrong) = (0, vec![false; RAYS], Vec::new());
    for (i, (gpu_hit, truth)) in closest.iter().zip(&truth).enumerate() {
        struck += usize::from(truth.is_some());
        let agree = match truth {
            None => gpu_hit.missed(),
            Some(b) => gpu_hit.id == b.id && near(gpu_hit.t, b),
        };
        if agree {
            continue;
        }
        edge[i] = match truth {
            Some(b) if !gpu_hit.missed() && near(gpu_hit.t, b) => true,
            Some(b) => b.margin < 1e-4 && (gpu_hit.missed() || on_edge(i, gpu_hit.id)),
            None => on_edge(i, gpu_hit.id),
        };
        if !edge[i] {
            wrong.push((i, *gpu_hit, truth.as_ref().map(|b| (b.id, b.t))));
        }
    }
    let marginal = edge.iter().filter(|e| **e).count();
    eprintln!("scene_trace: {struck} of {RAYS} rays strike; {marginal} meet a shared edge");
    assert!(struck > RAYS / 3, "only {struck} rays strike");
    assert!(marginal <= RAYS / 1000, "{marginal} rays meet a shared edge");
    assert!(wrong.is_empty(), "{} rays disagree, first {:?}", wrong.len(), &wrong[..wrong.len().min(5)]);
    let bounded: Vec<Ray> = cast
        .iter()
        .zip(&truth)
        .enumerate()
        .map(|(i, (ray, truth))| {
            let tmax = truth.as_ref().map_or(f32::MAX, |b| (b.t * if i % 2 == 0 { 0.5 } else { 1.5 }) as f32);
            Ray { tmax, ..*ray }
        })
        .collect();
    let any: Vec<Hit> = r.trace(&gpu.device, &gpu.queue, &bounded, Query::Any);
    let disagree = any
        .iter()
        .zip(&truth)
        .enumerate()
        .filter(|(i, (h, truth))| !edge[*i] && h.missed() == (truth.is_some() && i % 2 == 1))
        .count();
    assert_eq!(disagree, 0, "{disagree} any-hit queries disagree with the brute force");
}

#[test]
fn a_degenerate_triangle_is_dropped_and_counted() {
    let Some(gpu) = common::gpu("scene_trace") else { return };
    let mut r = renderer(&gpu);
    let good = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let line = [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]];
    let point = [[5.0, 0.5, 0.0]; 3];
    let broken = [[6.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [6.0, 1.0, 0.0]];
    r.set_mesh(&gpu.device, "m".into(), &mesh(&[line, good, point, broken]));
    let soup = r.soup();
    assert_eq!((soup.len(), soup.dropped), (1, 3));
    assert_eq!(soup.positions[0], good);
    let stage = r.stage(&gpu.device);
    assert_eq!((stage.bvh.triangles.len(), stage.bvh.dropped), (1, 3));
    let toward = |x: f32, y: f32| Ray { origin: [x, y, -5.0], tmin: 0.0, dir: [0.0, 0.0, 1.0], tmax: f32::MAX };
    let hits = r.trace(&gpu.device, &gpu.queue, &[toward(0.25, 0.25), toward(3.0, 0.0), toward(5.0, 0.5)], Query::Closest);
    assert_eq!(hits[0].id, 0);
    assert!((hits[0].t - 5.0).abs() < 1e-5);
    assert!(hits[1].missed() && hits[2].missed());
}

fn casa(gpu: &GpuContext) -> Renderer {
    let mut rng = Rng(3);
    let mut instances = Vec::new();
    for i in 0..285 {
        let at = [rng.range(0.0, 18.0), rng.range(0.0, 7.0), rng.range(-8.0, 11.0)];
        let size = [rng.range(0.05, 6.0), rng.range(0.05, 3.0), rng.range(0.05, 1.0)];
        let m = if i % 9 == 0 { "pane" } else { "wood" };
        instances.push((format!("b{i:03}"), instance("block", m, placed(at, if i % 2 == 0 { 0.0 } else { 1.5708 }, size))));
    }
    for i in 0..40 {
        let at = [rng.range(1.0, 17.0), if i < 20 { 0.28 } else { 3.6 }, rng.range(1.0, 11.0)];
        instances.push((format!("f{i:02}"), instance("chair", "wood", placed(at, rng.range(0.0, 6.28), [1.0, 1.0, 1.0]))));
    }
    for i in 0..12 {
        let at = [rng.range(1.0, 17.0), 0.7, rng.range(1.0, 11.0)];
        instances.push((format!("p{i:02}"), instance("pillow", "wood", placed(at, rng.range(0.0, 6.28), [1.0, 1.0, 1.0]))));
    }
    let mut r = renderer(gpu);
    let ground = [[-250.0, 0.0, -250.0], [-250.0, 0.0, 250.0], [250.0, 0.0, 250.0]];
    let ground2 = [[-250.0, 0.0, -250.0], [250.0, 0.0, 250.0], [250.0, 0.0, -250.0]];
    r.set_mesh(&gpu.device, "sand".into(), &mesh(&[ground, ground2]));
    let refused = r.set_scene(&gpu.device, records(instances));
    assert!(refused.is_empty(), "{refused:?}");
    r
}

#[test]
fn a_casa_praia_scale_stage_builds_in_a_second_and_answers_a_million_rays_in_50_ms() {
    let Some(gpu) = common::gpu("scene_trace") else { return };
    let mut r = casa(&gpu);
    let soup = r.soup();
    let started = Instant::now();
    let bvh = Bvh::build(&soup);
    let build = started.elapsed();
    let started = Instant::now();
    let stage_tris = r.stage(&gpu.device).bvh.triangles.len();
    let staged = started.elapsed();
    assert_eq!(stage_tris, bvh.triangles.len());
    let side = 1000usize;
    let eye = [24.0, 9.0, -22.0];
    let forward = math::normalize(math::sub([9.0, 2.0, 4.0], eye));
    let right = math::normalize(math::cross(forward, [0.0, 1.0, 0.0]));
    let up = math::cross(right, forward);
    let half = (50.0f32.to_radians() / 2.0).tan();
    let primary: Vec<Ray> = (0..side * side)
        .map(|i| {
            let x = (2.0 * ((i % side) as f32 + 0.5) / side as f32 - 1.0) * half;
            let y = (1.0 - 2.0 * ((i / side) as f32 + 0.5) / side as f32) * half;
            let dir = math::normalize(std::array::from_fn(|k| forward[k] + x * right[k] + y * up[k]));
            Ray { origin: eye, tmin: 0.0, dir, tmax: f32::MAX }
        })
        .collect();
    let stage = r.stage(&gpu.device);
    let tracer = garasu::scene::trace::Tracer::new(&gpu.device);
    let mut timings = Vec::new();
    for query in [Query::Closest, Query::Any] {
        let batch = tracer.batch(&gpu.device, stage, &primary, query);
        tracer.dispatch(&gpu.device, &gpu.queue, &batch);
        let best = (0..3)
            .map(|_| {
                let started = Instant::now();
                tracer.dispatch(&gpu.device, &gpu.queue, &batch);
                started.elapsed()
            })
            .min()
            .expect("three runs");
        let hits = tracer.hits(&gpu.device, &gpu.queue, &batch);
        let struck = hits.iter().filter(|h| !h.missed()).count();
        assert!(struck > primary.len() / 2, "{query:?}: {struck} of {} rays strike", primary.len());
        timings.push((query, best, struck));
    }
    eprintln!(
        "scene_trace: casa-praia scale: {} triangles ({} dropped), {} nodes, depth {}; build {:.1} ms, staged {:.1} ms; {:?}",
        bvh.triangles.len(),
        bvh.dropped,
        bvh.nodes.len(),
        bvh.depth,
        build.as_secs_f64() * 1e3,
        staged.as_secs_f64() * 1e3,
        timings.iter().map(|(q, t, s)| format!("{q:?} {:.2} ms, {s} struck", t.as_secs_f64() * 1e3)).collect::<Vec<_>>()
    );
    assert!(bvh.triangles.len() > 20_000, "{} triangles is not casa-praia scale", bvh.triangles.len());
    assert!(staged.as_secs_f64() < 1.0, "the stage built in {staged:?}");
    for (query, best, _) in timings {
        assert!(best.as_secs_f64() < 0.050, "{query:?}: a million rays took {best:?}");
    }
}
