mod common;

use std::time::Instant;

use common::stages::{casa, renderer};
use garasu::GpuContext;
use garasu::scene::math::Vec3;
use garasu::scene::protocol::{Camera, Look, MeshData};
use garasu::scene::render::Renderer;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 40;
const HALF: f32 = 250.0;
const BOX_LO: Vec3 = [-0.5, 0.0, -0.5];
const BOX_HI: Vec3 = [0.5, 1.0, 0.5];
const GROUND_RGB: Vec3 = [0.5, 0.5, 0.5];
const BOX_RGB: Vec3 = [0.7, 0.3, 0.2];
const ROUGH: f32 = 1.0;

fn gpu() -> Option<GpuContext> {
    common::gpu("scene_path")
}

fn vertex(out: &mut Vec<f32>, p: Vec3, n: Vec3, rgb: Vec3, metallic: f32, rough: f32) {
    out.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], rgb[0], rgb[1], rgb[2], metallic, rough]);
}

fn quad(out: &mut Vec<f32>, corners: [Vec3; 4], n: Vec3, rgb: Vec3, metallic: f32, rough: f32) {
    for i in [0, 1, 2, 0, 2, 3] {
        vertex(out, corners[i], n, rgb, metallic, rough);
    }
}

fn surface(vertices: Vec<f32>, glass: bool) -> MeshData {
    MeshData { vertices, lines: Vec::new(), casts: true, glass, surface: Vec::new() }
}

fn ground() -> MeshData {
    let mut v = Vec::new();
    let h = HALF;
    quad(&mut v, [[-h, 0.0, -h], [-h, 0.0, h], [h, 0.0, h], [h, 0.0, -h]], [0.0, 1.0, 0.0], GROUND_RGB, 0.0, ROUGH);
    surface(v, false)
}

fn cuboid(lo: Vec3, hi: Vec3, rgb: Vec3, metallic: f32, rough: f32, glass: bool) -> MeshData {
    let mut v = Vec::new();
    let c = |x: usize, y: usize, z: usize| [[lo, hi][x][0], [lo, hi][y][1], [lo, hi][z][2]];
    let mut face = |corners, n| quad(&mut v, corners, n, rgb, metallic, rough);
    face([c(0, 1, 0), c(0, 1, 1), c(1, 1, 1), c(1, 1, 0)], [0.0, 1.0, 0.0]);
    face([c(0, 0, 0), c(1, 0, 0), c(1, 0, 1), c(0, 0, 1)], [0.0, -1.0, 0.0]);
    face([c(0, 0, 0), c(0, 0, 1), c(0, 1, 1), c(0, 1, 0)], [-1.0, 0.0, 0.0]);
    face([c(1, 0, 0), c(1, 1, 0), c(1, 1, 1), c(1, 0, 1)], [1.0, 0.0, 0.0]);
    face([c(0, 0, 0), c(0, 1, 0), c(1, 1, 0), c(1, 0, 0)], [0.0, 0.0, -1.0]);
    face([c(0, 0, 1), c(1, 0, 1), c(1, 1, 1), c(0, 1, 1)], [0.0, 0.0, 1.0]);
    surface(v, glass)
}

fn look(spp: u32, seed: u32) -> Look {
    Look { view: "path".into(), tonemap: "agx".into(), path_spp: spp, path_seed: seed, path_max_samples: 0, ..Look::default() }
}

fn camera() -> Camera {
    Camera { eye: [3.0, 2.2, 4.0], target: [0.0, 0.4, 0.0], up: [0.0, 1.0, 0.0], fov: 40.0, near: 0.05 }
}

fn diffuse_box(gpu: &GpuContext, look: Look) -> Renderer {
    let mut r = renderer(gpu);
    r.set_mesh(&gpu.device, "ground".into(), &ground());
    r.set_mesh(&gpu.device, "box".into(), &cuboid(BOX_LO, BOX_HI, BOX_RGB, 0.0, ROUGH, false));
    r.set_look(look);
    r.camera = camera();
    r
}

fn every_material(gpu: &GpuContext, look: Look) -> Renderer {
    let mut r = diffuse_box(gpu, look);
    r.set_mesh(&gpu.device, "metal".into(), &cuboid([0.8, 0.0, -0.4], [1.4, 0.6, 0.2], [0.9, 0.8, 0.6], 1.0, 0.2, false));
    r.set_mesh(&gpu.device, "coat".into(), &cuboid([-1.6, 0.0, 0.3], [-0.9, 0.5, 1.0], [0.2, 0.4, 0.8], 0.0, 0.3, false));
    r.set_mesh(&gpu.device, "pane".into(), &cuboid([-0.4, 0.0, 1.0], [0.6, 1.2, 1.08], [0.6, 0.7, 0.7], 0.0, 0.05, true));
    r
}

fn frames(gpu: &GpuContext, r: &mut Renderer, n: u32) -> Vec<[f32; 4]> {
    for _ in 0..n {
        r.accumulate(&gpu.device, &gpu.queue, (WIDTH, HEIGHT));
    }
    r.accumulation(&gpu.device, &gpu.queue).expect("an accumulation")
}

fn bytes(acc: &[[f32; 4]]) -> Vec<u8> {
    acc.iter().flatten().flat_map(|f| f.to_le_bytes()).collect()
}

#[test]
fn zero_samples_is_black() {
    let Some(gpu) = gpu() else { return };
    let mut r = every_material(&gpu, look(0, 0));
    assert_eq!(r.path_samples(), 0);
    assert!(r.accumulation(&gpu.device, &gpu.queue).is_none(), "an accumulation before any frame");
    for round in 0..3 {
        let rgb = r.capture(&gpu.device, &gpu.queue, (WIDTH, HEIGHT)).expect("a frame");
        assert_eq!(r.path_samples(), 0, "round {round}");
        let lit = rgb.iter().filter(|b| **b != 0).count();
        assert_eq!(lit, 0, "round {round}: {lit} bytes of a zero-sample frame are not black");
        let acc = r.accumulation(&gpu.device, &gpu.queue).expect("an accumulation");
        assert!(acc.iter().flatten().all(|f| *f == 0.0), "round {round}: a zero-sample accumulation holds light");
    }
    r.set_look(look(1, 0));
    let rgb = r.capture(&gpu.device, &gpu.queue, (WIDTH, HEIGHT)).expect("a frame");
    assert_eq!(r.path_samples(), 1);
    assert!(rgb.iter().filter(|b| **b > 8).count() > rgb.len() / 2, "one sample is still dark");
}

#[test]
fn a_still_camera_and_seed_accumulate_byte_identically() {
    let Some(gpu) = gpu() else { return };
    let run = |seed: u32| {
        let mut r = every_material(&gpu, look(2, seed));
        let acc = frames(&gpu, &mut r, 8);
        assert_eq!(r.path_samples(), 16);
        assert!(acc.iter().all(|p| p[3] == 16.0), "a pixel's count is not 16");
        bytes(&acc)
    };
    let (a, b, other) = (run(7), run(7), run(8));
    let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!(differ, 0, "{differ} bytes differ between two runs of one camera and seed");
    assert!(a != other, "another seed gives the same accumulation");
}

type D3 = [f64; 3];

fn d3(v: Vec3) -> D3 {
    v.map(f64::from)
}

fn add(a: D3, b: D3) -> D3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: D3, b: D3) -> D3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn mul(a: D3, b: D3) -> D3 {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

fn scale(a: D3, s: f64) -> D3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: D3, b: D3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: D3, b: D3) -> D3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: D3) -> D3 {
    scale(a, 1.0 / dot(a, a).sqrt())
}

fn mix(a: D3, b: D3, t: f64) -> D3 {
    add(scale(a, 1.0 - t), scale(b, t))
}

struct Draw(u64);

impl Draw {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn frame(n: D3) -> (D3, D3) {
    let t = unit(cross(if n[0].abs() > 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }, n));
    (t, cross(n, t))
}

fn around(n: D3, local: D3) -> D3 {
    let (t, b) = frame(n);
    add(add(scale(t, local[0]), scale(b, local[1])), scale(n, local[2]))
}

struct Reference {
    look: Look,
    sun: D3,
    cos_max: f64,
}

impl Reference {
    fn new(look: Look) -> Reference {
        let sun = unit(d3(look.sun_dir));
        let cos_max = f64::from(look.path_sun_radius).to_radians().cos();
        Reference { look, sun, cos_max }
    }

    fn hit(o: D3, d: D3) -> Option<(f64, D3, D3)> {
        let mut best: Option<(f64, D3, D3)> = None;
        if d[1] < 0.0 && o[1] > 0.0 {
            let t = -o[1] / d[1];
            let p = add(o, scale(d, t));
            if p[0].abs() <= f64::from(HALF) && p[2].abs() <= f64::from(HALF) {
                best = Some((t, [0.0, 1.0, 0.0], d3(GROUND_RGB)));
            }
        }
        let (lo, hi) = (d3(BOX_LO), d3(BOX_HI));
        let (mut near, mut far, mut axis) = (f64::MIN, f64::MAX, 0);
        for k in 0..3 {
            if d[k].abs() < 1e-300 {
                if o[k] < lo[k] || o[k] > hi[k] {
                    return best;
                }
                continue;
            }
            let (a, b) = ((lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]);
            if a.min(b) > near {
                near = a.min(b);
                axis = k;
            }
            far = far.min(a.max(b));
        }
        if near <= far && near > 1e-9 && best.is_none_or(|b| near < b.0) {
            let mut n = [0.0; 3];
            n[axis] = -d[axis].signum();
            best = Some((near, n, d3(BOX_RGB)));
        }
        best
    }

    fn sky(&self, d: D3) -> D3 {
        let k = &self.look;
        let (sky, ground) = (d3(k.sky_rgb), d3(k.ground_rgb));
        let t = (d[1] * 0.5 + 0.5).clamp(0.0, 1.0);
        let s = ((t - 0.42) / 0.16).clamp(0.0, 1.0);
        let base = mix(ground, sky, s * s * (3.0 - 2.0 * s));
        let haze = (-d[1].abs() * 6.0).exp() * 0.25;
        let sun = dot(d, self.sun).max(0.0).powi(64) * 0.6;
        add(add(base, scale(add(sky, [0.25; 3]), haze)), scale(d3(k.sun_rgb), sun * 0.15))
    }

    fn bsdf(albedo: D3, n: D3, wo: D3, wi: D3) -> D3 {
        let (nl, nv) = (dot(n, wi), dot(n, wo));
        if nl <= 0.0 || nv <= 0.0 {
            return [0.0; 3];
        }
        let a = f64::from(ROUGH * ROUGH).max(1e-3);
        let a2 = a * a;
        let h = unit(add(wo, wi));
        let nh = dot(n, h);
        let dd = nh * nh * (a2 - 1.0) + 1.0;
        let d = a2 / (std::f64::consts::PI * dd * dd);
        let g1 = |x: f64| 2.0 * x / (x + (a2 + (1.0 - a2) * x * x).sqrt());
        let f = 0.04 + 0.96 * (1.0 - dot(wo, h)).clamp(0.0, 1.0).powi(5);
        let spec = d * g1(nv) * g1(nl) * f / (4.0 * nv * nl);
        add(scale(albedo, (1.0 - f) / std::f64::consts::PI), [spec; 3])
    }

    fn radiance(&self, mut o: D3, mut d: D3, draw: &mut Draw) -> D3 {
        let (mut through, mut sum) = ([1.0; 3], [0.0; 3]);
        for _ in 0..self.look.path_bounces {
            let Some((t, normal, albedo)) = Self::hit(o, d) else {
                return add(sum, mul(through, self.sky(d)));
            };
            let p = add(o, scale(d, t));
            let wo = scale(d, -1.0);
            let n = if dot(normal, wo) < 0.0 { scale(normal, -1.0) } else { normal };
            o = add(p, scale(n, 1e-7));
            let ct = 1.0 - draw.next() * (1.0 - self.cos_max);
            let st = (1.0 - ct * ct).max(0.0).sqrt();
            let phi = 2.0 * std::f64::consts::PI * draw.next();
            let wi = around(self.sun, [st * phi.cos(), st * phi.sin(), ct]);
            let nl = dot(n, wi);
            if nl > 0.0 && Self::hit(o, wi).is_none() {
                let lit = scale(mul(Self::bsdf(albedo, n, wo, wi), d3(self.look.sun_rgb)), nl);
                sum = add(sum, mul(through, lit));
            }
            let (u1, u2) = (draw.next(), draw.next());
            let r = u1.sqrt();
            let phi = 2.0 * std::f64::consts::PI * u2;
            let wi = around(n, [r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt()]);
            through = mul(through, scale(Self::bsdf(albedo, n, wo, wi), std::f64::consts::PI));
            d = wi;
        }
        sum
    }

    fn image(&self, camera: &Camera, spp: u32) -> Vec<D3> {
        let (eye, target) = (d3(camera.eye), d3(camera.target));
        let f = unit(sub(target, eye));
        let s = unit(cross(f, d3(camera.up)));
        let u = cross(s, f);
        let half = (f64::from(camera.fov).to_radians() / 2.0).tan();
        let aspect = f64::from(WIDTH) / f64::from(HEIGHT);
        let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
        (0..HEIGHT * WIDTH)
            .map(|i| {
                let (x, y) = (f64::from(i % WIDTH), f64::from(i / WIDTH));
                let mut sum = [0.0; 3];
                for _ in 0..spp {
                    let nx = 2.0 * (x + draw.next()) / f64::from(WIDTH) - 1.0;
                    let ny = 1.0 - 2.0 * (y + draw.next()) / f64::from(HEIGHT);
                    let d = unit(add(f, add(scale(s, nx * half * aspect), scale(u, ny * half))));
                    sum = add(sum, self.radiance(eye, d, &mut draw));
                }
                scale(sum, 1.0 / f64::from(spp))
            })
            .collect()
    }
}

fn quadrant_means(pixels: impl Iterator<Item = D3>) -> [D3; 5] {
    let mut sums = [[0.0; 3]; 5];
    let mut counts = [0.0; 5];
    for (i, p) in pixels.enumerate() {
        let (x, y) = (i as u32 % WIDTH, i as u32 / WIDTH);
        let q = usize::from(x >= WIDTH / 2) + 2 * usize::from(y >= HEIGHT / 2);
        for k in [q, 4] {
            sums[k] = add(sums[k], p);
            counts[k] += 1.0;
        }
    }
    std::array::from_fn(|k| scale(sums[k], 1.0 / counts[k]))
}

#[test]
fn the_mean_converges_to_an_f64_cpu_path_tracer_within_one_percent() {
    let Some(gpu) = gpu() else { return };
    let look = look(64, 3);
    let reference = Reference::new(look.clone());
    let started = Instant::now();
    let cpu = quadrant_means(reference.image(&camera(), 512).into_iter());
    let cpu_time = started.elapsed();
    let mut r = diffuse_box(&gpu, look);
    let mut errors = Vec::new();
    for (frames_to, spp) in [(1, 64), (4, 256), (32, 2048)] {
        while r.path_samples() < spp {
            r.accumulate(&gpu.device, &gpu.queue, (WIDTH, HEIGHT));
        }
        assert_eq!(r.path_samples(), spp, "after {frames_to} frames");
        let acc = r.accumulation(&gpu.device, &gpu.queue).expect("an accumulation");
        let means = quadrant_means(acc.iter().map(|p| scale(d3([p[0], p[1], p[2]]), 1.0 / f64::from(p[3]))));
        let worst = (0..5)
            .flat_map(|q| (0..3).map(move |k| (q, k)))
            .map(|(q, k)| (means[q][k] - cpu[q][k]).abs() / cpu[q][k])
            .fold(0.0f64, f64::max);
        errors.push((spp, worst, means[4]));
    }
    eprintln!(
        "scene_path: cpu reference {:?} in {:.1} s; gpu {}",
        cpu[4],
        cpu_time.as_secs_f64(),
        errors.iter().map(|(s, e, m)| format!("{s} spp worst {:.3}% mean {m:.4?}", e * 100.0)).collect::<Vec<_>>().join("; ")
    );
    let (_, last, _) = errors[errors.len() - 1];
    assert!(last < 0.01, "the mean is {:.3}% from the cpu reference", last * 100.0);}

#[test]
fn a_moved_camera_or_a_changed_scene_starts_the_accumulation_again() {
    let Some(gpu) = gpu() else { return };
    let mut r = every_material(&gpu, look(1, 5));
    for n in 1..=4 {
        r.accumulate(&gpu.device, &gpu.queue, (WIDTH, HEIGHT));
        assert_eq!(r.path_samples(), n, "a still camera adds a sample a frame");
    }
    let still = r.accumulation(&gpu.device, &gpu.queue).expect("an accumulation");
    r.set_look(Look { exposure: 2.0, ..r.look.clone() });
    r.accumulate(&gpu.device, &gpu.queue, (WIDTH, HEIGHT));
    assert_eq!(r.path_samples(), 5, "a display change started the accumulation again");
    let moved = Camera { eye: [3.1, 2.2, 4.0], ..camera() };
    r.camera = moved.clone();
    let after_move = frames(&gpu, &mut r, 1);
    assert_eq!(r.path_samples(), 1, "a moved camera kept its samples");
    let mut fresh = every_material(&gpu, look(1, 5));
    fresh.camera = moved;
    assert!(bytes(&after_move) == bytes(&frames(&gpu, &mut fresh, 1)), "a moved camera's frame holds old samples");
    assert!(bytes(&after_move) != bytes(&still), "a moved camera shows the same image");
    frames(&gpu, &mut r, 3);
    assert_eq!(r.path_samples(), 4);
    let lamp = cuboid([-0.3, 1.0, -0.3], [0.3, 1.4, 0.3], [0.9, 0.9, 0.9], 0.0, 0.5, false);
    r.set_mesh(&gpu.device, "top".into(), &lamp);
    let after_scene = frames(&gpu, &mut r, 1);
    assert_eq!(r.path_samples(), 1, "a changed scene kept its samples");
    fresh.set_mesh(&gpu.device, "top".into(), &lamp);
    assert!(bytes(&after_scene) == bytes(&frames(&gpu, &mut fresh, 1)), "a changed scene's frame holds old samples");
    frames(&gpu, &mut r, 2);
    r.set_look(Look { sun_dir: [0.2, 0.9, -0.3], ..r.look.clone() });
    frames(&gpu, &mut r, 1);
    assert_eq!(r.path_samples(), 1, "a moved sun kept its samples");
    r.set_look(Look { path_max_samples: 3, ..r.look.clone() });
    frames(&gpu, &mut r, 5);
    assert_eq!(r.path_samples(), 3, "the accumulation grew past its cap");
    assert!(!r.animating(), "a capped accumulation still asks for frames");
}

fn rmse(a: &[[f32; 4]], reference: &[[f32; 4]]) -> (f64, f64) {
    let mean = |p: &[f32; 4]| [0, 1, 2].map(|k| f64::from(p[k]) / f64::from(p[3].max(1.0)));
    let (mut sq, mut level) = (0.0, 0.0);
    for (x, y) in a.iter().zip(reference) {
        let (x, y) = (mean(x), mean(y));
        sq += (0..3).map(|k| (x[k] - y[k]).powi(2)).sum::<f64>();
        level += y.iter().sum::<f64>();
    }
    let n = (a.len() * 3) as f64;
    ((sq / n).sqrt(), level / n)
}

#[test]
fn a_casa_praia_scale_stage_path_traces_headless_at_960_by_600() {
    let Some(gpu) = gpu() else { return };
    let size = (960, 600);
    let mut r = casa(&gpu);
    r.camera = Camera { eye: [24.0, 9.0, -22.0], target: [9.0, 2.0, 4.0], up: [0.0, 1.0, 0.0], fov: 50.0, near: 0.05 };
    let reference_spp = 1024;
    r.set_look(Look { path_spp: 4, ..look(4, 1) });
    while r.path_samples() < reference_spp {
        r.accumulate(&gpu.device, &gpu.queue, size);
    }
    let reference = r.accumulation(&gpu.device, &gpu.queue).expect("a reference");
    r.set_look(look(1, 0));
    r.accumulate(&gpu.device, &gpu.queue, size);
    let _ = gpu.device.poll(wgpu::PollType::Wait);
    let timed = 32;
    let started = Instant::now();
    for _ in 0..timed {
        r.accumulate(&gpu.device, &gpu.queue, size);
    }
    let _ = gpu.device.poll(wgpu::PollType::Wait);
    let per_frame = started.elapsed().as_secs_f64() / f64::from(timed);
    let mut curve = Vec::new();
    r.set_look(look(1, 2));
    r.accumulate(&gpu.device, &gpu.queue, size);
    assert_eq!(r.path_samples(), 1, "a new seed kept its samples");
    for spp in [1, 16, 256] {
        while r.path_samples() < spp {
            r.accumulate(&gpu.device, &gpu.queue, size);
        }
        let acc = r.accumulation(&gpu.device, &gpu.queue).expect("an accumulation");
        curve.push((spp, rmse(&acc, &reference)));
    }
    let rgb = r.capture(&gpu.device, &gpu.queue, size).expect("a frame");
    assert_eq!(r.path_samples(), 257);
    assert!(rgb.iter().filter(|b| **b > 8).count() > rgb.len() / 2, "the casa frame is dark");
    eprintln!(
        "scene_path: casa-praia scale at 960x600: {:.1} ms a sample per pixel, {:.1} spp/s, {:.1} M paths/s; rmse vs {reference_spp} spp: {}",
        per_frame * 1e3,
        1.0 / per_frame,
        f64::from(size.0 * size.1) / per_frame / 1e6,
        curve.iter().map(|(s, (e, l))| format!("{s} spp {e:.4} ({:.1}% of mean {l:.3})", e / l * 100.0)).collect::<Vec<_>>().join(", ")
    );
    let errors: Vec<f64> = curve.iter().map(|(_, (e, _))| *e).collect();
    assert!(errors.windows(2).all(|w| w[1] < w[0]), "the error does not fall with samples: {errors:?}");
    assert!(errors[0] / errors[2] > 4.0, "256 spp is not four times nearer than 1: {errors:?}");}
