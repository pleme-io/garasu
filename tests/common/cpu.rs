use garasu::scene::math::Vec3;
use garasu::scene::protocol::Camera;

pub type D3 = [f64; 3];

pub fn d3(v: Vec3) -> D3 {
    v.map(f64::from)
}

pub fn add(a: D3, b: D3) -> D3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: D3, b: D3) -> D3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn mul(a: D3, b: D3) -> D3 {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

pub fn scale(a: D3, s: f64) -> D3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: D3, b: D3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: D3, b: D3) -> D3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn unit(a: D3) -> D3 {
    scale(a, 1.0 / dot(a, a).sqrt())
}

pub fn mix(a: D3, b: D3, t: f64) -> D3 {
    add(scale(a, 1.0 - t), scale(b, t))
}

pub struct Draw(pub u64);

impl Draw {
    pub fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub fn frame(n: D3) -> (D3, D3) {
    let t = unit(cross(if n[0].abs() > 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }, n));
    (t, cross(n, t))
}

pub fn around(n: D3, local: D3) -> D3 {
    let (t, b) = frame(n);
    add(add(scale(t, local[0]), scale(b, local[1])), scale(n, local[2]))
}

pub fn lum(c: D3) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// A camera ray through a pixel, jittered inside it.
pub fn camera_ray(camera: &Camera, size: (u32, u32), x: f64, y: f64) -> (D3, D3) {
    let (eye, target) = (d3(camera.eye), d3(camera.target));
    let f = unit(sub(target, eye));
    let s = unit(cross(f, d3(camera.up)));
    let u = cross(s, f);
    let half = (f64::from(camera.fov).to_radians() / 2.0).tan();
    let aspect = f64::from(size.0) / f64::from(size.1);
    let nx = 2.0 * x / f64::from(size.0) - 1.0;
    let ny = 1.0 - 2.0 * y / f64::from(size.1);
    (eye, unit(add(f, add(scale(s, nx * half * aspect), scale(u, ny * half)))))
}

/// A triangle the CPU reference traces: corners, the albedo of a Lambert
/// surface and the radiance it emits from either side.
#[derive(Clone, Copy, Debug)]
pub struct Tri {
    pub p: [D3; 3],
    pub albedo: D3,
    pub emit: D3,
}

pub fn tris_of(vertices: &[f32], emit: D3) -> Vec<Tri> {
    vertices
        .chunks_exact(33)
        .map(|t| {
            let at = |k: usize| d3([t[k * 11], t[k * 11 + 1], t[k * 11 + 2]]);
            Tri { p: [at(0), at(1), at(2)], albedo: d3([t[6], t[7], t[8]]), emit }
        })
        .collect()
}

/// The nearest triangle a ray meets past `1e-9`, by Moller-Trumbore in f64.
pub fn nearest(tris: &[Tri], o: D3, d: D3) -> Option<(f64, usize)> {
    let mut best: Option<(f64, usize)> = None;
    for (i, tri) in tris.iter().enumerate() {
        let e1 = sub(tri.p[1], tri.p[0]);
        let e2 = sub(tri.p[2], tri.p[0]);
        let pv = cross(d, e2);
        let det = dot(e1, pv);
        if det.abs() < 1e-30 {
            continue;
        }
        let inv = 1.0 / det;
        let tv = sub(o, tri.p[0]);
        let u = dot(tv, pv) * inv;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let qv = cross(tv, e1);
        let v = dot(d, qv) * inv;
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = dot(e2, qv) * inv;
        if t > 1e-9 && best.is_none_or(|b| t < b.0) {
            best = Some((t, i));
        }
    }
    best
}

/// Radiance along a ray through Lambert triangles under a black sky, at
/// most `bounces` surfaces: the emitters sampled by area at every surface
/// (next-event estimation) and counted on a bounce only where the camera
/// sees them, a cosine-sampled bounce between.
pub fn lambert_radiance_nee(tris: &[Tri], bounces: u32, mut o: D3, mut d: D3, draw: &mut Draw) -> D3 {
    let lights: Vec<usize> = (0..tris.len()).filter(|i| tris[*i].emit.iter().any(|c| *c > 0.0)).collect();
    let area = |t: &Tri| 0.5 * dot(cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0])), cross(sub(t.p[1], t.p[0]), sub(t.p[2], t.p[0]))).sqrt();
    let total: f64 = lights.iter().map(|i| area(&tris[*i])).sum();
    let (mut through, mut sum) = ([1.0; 3], [0.0; 3]);
    for depth in 0..bounces {
        let Some((t, i)) = nearest(tris, o, d) else {
            return sum;
        };
        let tri = &tris[i];
        if depth == 0 {
            sum = add(sum, tri.emit);
        }
        let g = unit(cross(sub(tri.p[1], tri.p[0]), sub(tri.p[2], tri.p[0])));
        let n = if dot(g, d) > 0.0 { scale(g, -1.0) } else { g };
        o = add(add(o, scale(d, t)), scale(n, 1e-9));
        if total > 0.0 && depth + 1 < bounces {
            let mut pick = draw.next() * total;
            let mut light = &tris[lights[lights.len() - 1]];
            for k in &lights {
                let a = area(&tris[*k]);
                if pick < a {
                    light = &tris[*k];
                    break;
                }
                pick -= a;
            }
            let (mut u, mut v) = (draw.next(), draw.next());
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let q = add(light.p[0], add(scale(sub(light.p[1], light.p[0]), u), scale(sub(light.p[2], light.p[0]), v)));
            let to = sub(q, o);
            let d2 = dot(to, to);
            let wi = scale(to, 1.0 / d2.sqrt());
            let ln = unit(cross(sub(light.p[1], light.p[0]), sub(light.p[2], light.p[0])));
            let (cx, cl) = (dot(n, wi), dot(ln, wi).abs());
            if cx > 0.0 && cl > 0.0 && nearest(tris, o, wi).is_none_or(|(th, j)| std::ptr::eq(&tris[j], light) || th * th >= d2 * (1.0 - 1e-9)) {
                let g = cx * cl / d2 * total / std::f64::consts::PI;
                sum = add(sum, mul(mul(through, tri.albedo), scale(light.emit, g)));
            }
        }
        let (u1, u2) = (draw.next(), draw.next());
        let r = u1.sqrt();
        let phi = 2.0 * std::f64::consts::PI * u2;
        d = around(n, [r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt()]);
        through = mul(through, tri.albedo);
    }
    sum
}

/// Per pixel from the top row, the mean of `spp` samples of `radiance`
/// and the variance of that mean, rows shared out over threads.
pub fn image(
    size: (u32, u32),
    spp: u32,
    seed: u64,
    radiance: impl Fn(f64, f64, &mut Draw) -> D3 + Sync,
) -> Vec<(D3, D3)> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16) as u32;
    let rows: Vec<Vec<(D3, D3)>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|k| {
                let radiance = &radiance;
                scope.spawn(move || {
                    let mut out = Vec::new();
                    for y in (k..size.1).step_by(threads as usize) {
                        let mut draw = Draw(seed ^ (u64::from(y) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                        let row: Vec<(D3, D3)> = (0..size.0)
                            .map(|x| {
                                let (mut sum, mut sq) = ([0.0; 3], [0.0; 3]);
                                for _ in 0..spp {
                                    let (jx, jy) = (draw.next(), draw.next());
                                    let l = radiance(f64::from(x) + jx, f64::from(y) + jy, &mut draw);
                                    sum = add(sum, l);
                                    sq = add(sq, mul(l, l));
                                }
                                let n = f64::from(spp);
                                let mean = scale(sum, 1.0 / n);
                                let var = std::array::from_fn(|c| (sq[c] / n - mean[c] * mean[c]).max(0.0) / (n - 1.0).max(1.0));
                                (mean, var)
                            })
                            .collect();
                        out.push((y, row));
                    }
                    out
                })
            })
            .collect();
        let mut all: Vec<(u32, Vec<(D3, D3)>)> = workers.into_iter().flat_map(|w| w.join().expect("a worker")).collect();
        all.sort_by_key(|(y, _)| *y);
        all.into_iter().map(|(_, r)| r).collect()
    });
    rows.into_iter().flatten().collect()
}

/// The mean of each quadrant and of the whole image, from the top left,
/// with the variance of each mean.
pub fn quadrants(size: (u32, u32), pixels: &[(D3, D3)]) -> [(D3, D3); 5] {
    let (w, h) = size;
    let mut sums = [([0.0; 3], [0.0; 3]); 5];
    let mut counts = [0.0; 5];
    for (i, (m, v)) in pixels.iter().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        let q = usize::from(x >= w / 2) + 2 * usize::from(y >= h / 2);
        for k in [q, 4] {
            sums[k] = (add(sums[k].0, *m), add(sums[k].1, *v));
            counts[k] += 1.0;
        }
    }
    std::array::from_fn(|k| (scale(sums[k].0, 1.0 / counts[k]), scale(sums[k].1, 1.0 / (counts[k] * counts[k]))))
}

pub fn means(acc: &[[f32; 4]]) -> Vec<(D3, D3)> {
    acc.iter().map(|p| (scale(d3([p[0], p[1], p[2]]), 1.0 / f64::from(p[3].max(1.0))), [0.0; 3])).collect()
}

pub fn d3v(v: D3) -> Vec3 {
    v.map(|f| f as f32)
}
