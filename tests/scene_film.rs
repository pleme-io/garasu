mod common;

use common::stages::{bytes, quad, renderer, surface};
use garasu::GpuContext;
use garasu::scene::bloom::BloomParams;
use garasu::scene::protocol::{Camera, FILMS, Look, MeshData};
use garasu::scene::render::Renderer;

const SIZE: (u32, u32) = (160, 120);
const STRENGTH: f32 = 0.25;
const THRESHOLD: f32 = 1.0;
const RADIUS: f32 = 0.03;

fn gpu() -> Option<GpuContext> {
    common::gpu("scene_film")
}

fn look(bloom: f32) -> Look {
    Look {
        view: "path".into(),
        path_sky: "uniform".into(),
        sky_rgb: [0.0; 3],
        sun_rgb: [0.0; 3],
        path_bsdf: "lambert".into(),
        path_bounces: 1,
        path_spp: 16,
        path_max_samples: 0,
        path_seed: 5,
        bloom,
        bloom_threshold: THRESHOLD,
        bloom_radius: RADIUS,
        ..Look::default()
    }
}

fn glowing(id: &str, lo: [f32; 2], hi: [f32; 2], z: f32, rgb: [f32; 3], emit: f32) -> (String, MeshData) {
    let mut v = Vec::new();
    quad(&mut v, [[lo[0], lo[1], z], [hi[0], lo[1], z], [hi[0], hi[1], z], [lo[0], hi[1], z]], [0.0, 0.0, 1.0], rgb, 0.0, 1.0);
    let n = v.len() / 11;
    (id.into(), MeshData { surface: [6.0, emit].repeat(n), ..surface(v, false) })
}

/// A dim orange wall that fills the frame and, when `bright`, two small lamps
/// on it far past the threshold.
fn stage(gpu: &GpuContext, bright: bool, look: Look) -> Renderer {
    let mut r = renderer(gpu);
    let mut parts = vec![glowing("wall", [-10.0, -10.0], [10.0, 10.0], -5.0, [0.9, 0.5, 0.3], 0.6)];
    if bright {
        parts.push(glowing("lamp", [-0.25, -0.2], [0.15, 0.2], -4.9, [1.0, 0.85, 0.6], 40.0));
        parts.push(glowing("spark", [0.7, 0.5], [0.8, 0.6], -4.9, [1.0; 3], 400.0));
    }
    for (id, mesh) in parts {
        r.set_mesh(&gpu.device, id, &mesh);
    }
    r.set_look(look);
    r.camera = Camera { eye: [0.0; 3], target: [0.0, 0.0, -1.0], fov: 40.0, ..Camera::default() };
    r
}

fn film(gpu: &GpuContext, r: &mut Renderer, spp: u32) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let acc = common::stages::until(gpu, r, SIZE, spp);
    let film = r.film(&gpu.device, &gpu.queue).expect("a film");
    (acc, film)
}

fn mean(p: &[f32; 4]) -> [f64; 3] {
    std::array::from_fn(|c| f64::from(p[c]) / f64::from(p[3]))
}

/// The film an f64 reference makes of a mean: the excess past the
/// threshold scaled by the strength, blurred by the same cut Gaussian.
fn reference(acc: &[[f32; 4]]) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let (w, h) = (SIZE.0 as usize, SIZE.1 as usize);
    let p = BloomParams::new(SIZE, STRENGTH, THRESHOLD, RADIUS);
    let (r, sigma) = (p.size[2] as i64, f64::from(p.glow[2]));
    let taps: Vec<f64> = (-r..=r).map(|t| (-(t * t) as f64 / (2.0 * sigma * sigma)).exp()).collect();
    let norm: f64 = taps.iter().sum();
    let excess: Vec<[f64; 3]> = acc
        .iter()
        .map(|p| {
            let c = mean(p);
            let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            let t = f64::from(THRESHOLD);
            if y > t { c.map(|v| v * (y - t) / y * f64::from(STRENGTH)) } else { [0.0; 3] }
        })
        .collect();
    let blur = |src: &[[f64; 3]], dx: i64, dy: i64| -> Vec<[f64; 3]> {
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as i64, (i / w) as i64);
                let mut s = [0.0; 3];
                for (k, wt) in taps.iter().enumerate() {
                    let t = k as i64 - r;
                    let (sx, sy) = (x + t * dx, y + t * dy);
                    if sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h {
                        let v = src[sy as usize * w + sx as usize];
                        for c in 0..3 {
                            s[c] += v[c] * wt / norm;
                        }
                    }
                }
                s
            })
            .collect()
    };
    let glow = blur(&blur(&excess, 1, 0), 0, 1);
    let film = acc.iter().zip(&excess).zip(&glow).map(|((p, e), g)| std::array::from_fn(|c| mean(p)[c] - e[c] + g[c])).collect();
    (excess, film)
}

#[test]
fn no_bright_pixel_makes_no_glow() {
    let Some(gpu) = gpu() else { return };
    let mut r = stage(&gpu, false, look(STRENGTH));
    let (acc, film) = film(&gpu, &mut r, 64);
    let off: Vec<[f32; 4]> = acc.iter().map(|p| [p[0] / p[3], p[1] / p[3], p[2] / p[3], 1.0]).collect();
    let differ = bytes(&off).iter().zip(bytes(&film)).filter(|(a, b)| **a != *b).count();
    assert_eq!(differ, 0, "{differ} bytes of the film differ from the mean with no pixel past the threshold");
    let glowing = r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
    let mut plain = stage(&gpu, false, look(0.0));
    common::stages::until(&gpu, &mut plain, SIZE, 64);
    let plain = plain.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame");
    let differ = glowing.iter().zip(&plain).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "{differ} bytes of the frame change with bloom on and nothing bright");
}

#[test]
fn one_frame_and_glow_give_the_same_film() {
    let Some(gpu) = gpu() else { return };
    let run = || film(&gpu, &mut stage(&gpu, true, look(STRENGTH)), 64).1;
    let (a, b) = (bytes(&run()), bytes(&run()));
    let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert_eq!(differ, 0, "{differ} bytes differ between two films of one frame and glow");
}

#[test]
fn the_glow_carries_exactly_what_left_the_bright_pixels() {
    let Some(gpu) = gpu() else { return };
    let mut r = stage(&gpu, true, look(STRENGTH));
    let (acc, film) = film(&gpu, &mut r, 256);
    let (excess, want) = reference(&acc);
    let left: f64 = excess.iter().map(|e| e.iter().sum::<f64>()).sum();
    let before: f64 = acc.iter().map(|p| mean(p).iter().sum::<f64>()).sum();
    let after: f64 = film.iter().map(|p| p[..3].iter().map(|c| f64::from(*c)).sum::<f64>()).sum();
    let brought: f64 = acc
        .iter()
        .zip(&film)
        .zip(&excess)
        .map(|((p, f), e)| (0..3).map(|c| f64::from(f[c]) - mean(p)[c] + e[c]).sum::<f64>())
        .sum();
    let bright = excess.iter().filter(|e| e.iter().any(|c| *c > 0.0)).count();
    let peak = want.iter().flatten().fold(0.0f64, |m, v| m.max(*v));
    let worst = film.iter().zip(&want).flat_map(|(f, w)| (0..3).map(move |c| (f64::from(f[c]) - w[c]).abs())).fold(0.0f64, f64::max);
    let w = SIZE.0 as usize;
    let lamp_row = SIZE.1 as usize / 2;
    let halo = (0..w).filter(|x| {
        let i = lamp_row * w + x;
        excess[i][0] == 0.0 && f64::from(film[i][0]) > mean(&acc[i])[0] * 1.01
    }).count();
    eprintln!(
        "scene_film: {} bright pixels of {}; left them {left:.4}, glow brought {brought:.4} ({:+.4}%); frame {before:.4} -> {after:.4} ({:+.4}%); worst gap to the f64 film {worst:.3e} of a peak {peak:.3}; {halo} pixels of the lamp's row lit by its glow",
        bright,
        acc.len(),
        (brought / left - 1.0) * 100.0,
        (after / before - 1.0) * 100.0,
    );
    assert!(bright > 0 && left > 0.0, "nothing passed the threshold");
    assert!((brought / left - 1.0).abs() < 0.01, "the glow brought {brought:.4} of the {left:.4} that left the bright pixels");
    assert!((after / before - 1.0).abs() < 0.01, "the frame went from {before:.4} to {after:.4}");
    assert!(worst < 1e-4 * peak.max(1.0), "the film is {worst:.3e} from the f64 reference");
    assert!(halo > 4, "the glow lit only {halo} pixels beside the lamp");
}

#[test]
fn a_film_look_outside_the_table_is_refused() {
    let Some(gpu) = gpu() else { return };
    for (bad, why) in [
        (Look { film: "kodachrome".into(), tonemap: "agx".into(), ..Look::default() }, "a film look no table row holds"),
        (Look { film: "punchy".into(), ..Look::default() }, "a film look over the ACES curve"),
        (Look { bloom: 1.5, ..Look::default() }, "a bloom over one"),
        (Look { bloom: -0.1, ..Look::default() }, "a negative bloom"),
        (Look { bloom_threshold: -1.0, ..Look::default() }, "a negative threshold"),
        (Look { bloom_radius: 0.0, ..Look::default() }, "a zero radius"),
        (Look { bloom_radius: f32::NAN, ..Look::default() }, "a radius that is not a number"),
    ] {
        assert!(bad.check().is_err(), "{why} stands");
    }
    let agx = |film: &str| {
        let mut r = stage(&gpu, true, Look { tonemap: "agx".into(), film: film.into(), ..look(0.0) });
        common::stages::until(&gpu, &mut r, SIZE, 16);
        r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame")
    };
    let plain = {
        let mut r = stage(&gpu, true, Look { tonemap: "agx".into(), ..look(0.0) });
        common::stages::until(&gpu, &mut r, SIZE, 16);
        r.capture(&gpu.device, &gpu.queue, SIZE).expect("a frame")
    };
    let mut rows = Vec::new();
    for name in FILMS {
        assert!(Look { film: name.into(), tonemap: "agx".into(), ..Look::default() }.check().is_ok(), "{name} is refused");
        let frame = agx(name);
        let differ = frame.iter().zip(&plain).filter(|(a, b)| a != b).count();
        rows.push(format!("{name} {differ}"));
        assert_eq!(differ == 0, name == "none", "the {name} look changes {differ} bytes of the AgX frame");
    }
    eprintln!("scene_film: bytes each film look changes in the AgX frame: {}", rows.join(", "));
}
