use super::math::{self, Mat4, Vec3};
use super::protocol::{Camera, Look};

pub const CASCADES: usize = 4;
pub const SHADOW_SIDE: u32 = 2048;
const RADIUS_STEP: f64 = 1.0 / 256.0;
const DEPTH_STEP: f64 = 4.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cascade {
    pub light_vp: Mat4,
    pub near: f32,
    pub far: f32,
    pub radius: f32,
    pub texel: f32,
    pub depth: f32,
}

#[must_use]
pub fn light_view(sun_dir: Vec3) -> Mat4 {
    let l = math::normalize(sun_dir);
    let up = if l[1].abs() > 0.99 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
    math::look_at([0.0, 0.0, 0.0], [-l[0], -l[1], -l[2]], up)
}

fn apply(m: &Mat4, p: [f64; 3]) -> [f64; 3] {
    let e = |i: usize| f64::from(m[i]);
    std::array::from_fn(|row| e(row) * p[0] + e(4 + row) * p[1] + e(8 + row) * p[2] + e(12 + row))
}

#[must_use]
pub fn splits(near: f32, far: f32, count: usize, lambda: f32) -> Vec<f32> {
    let (n, f, lambda) = (f64::from(near), f64::from(far.max(near * 1.01)), f64::from(lambda.clamp(0.0, 1.0)));
    (0..=count)
        .map(|i| {
            let t = i as f64 / count as f64;
            let log = n * (f / n).powf(t);
            let uni = n + (f - n) * t;
            (lambda * log + (1.0 - lambda) * uni) as f32
        })
        .collect()
}

fn slice_sphere(a: f64, b: f64, k2: f64) -> (f64, f64) {
    let z = (a + b) * (1.0 + k2) / 2.0;
    let (z, r) = if z >= b {
        (b, (b * b * k2).sqrt())
    } else {
        (z, ((z - a) * (z - a) + a * a * k2).sqrt())
    };
    (z, (r / RADIUS_STEP).ceil() * RADIUS_STEP)
}

fn ortho_snapped(view: &Mat4, centre: [f64; 3], radius: f64, depth: (f64, f64), snap: bool) -> Mat4 {
    let c = apply(view, centre);
    let side = f64::from(SHADOW_SIDE);
    let texel = 2.0 * radius / side;
    let offset = |v: f64| {
        if snap {
            (v / texel).floor() * 2.0 / side
        } else {
            v / radius
        }
    };
    let (n, f) = depth;
    let ortho: Mat4 = [
        (1.0 / radius) as f32, 0.0, 0.0, 0.0,
        0.0, (1.0 / radius) as f32, 0.0, 0.0,
        0.0, 0.0, (-1.0 / (f - n)) as f32, 0.0,
        -offset(c[0]) as f32, -offset(c[1]) as f32, (-n / (f - n)) as f32, 1.0,
    ];
    math::mul(&ortho, view)
}

fn depth_range(view: &Mat4, centre: [f64; 3], radius: f64, casters: Option<(Vec3, Vec3)>) -> (f64, f64) {
    let c = apply(view, centre);
    let mut top = c[2] + radius;
    if let Some((lo, hi)) = casters {
        for k in 0..8 {
            let p = [
                f64::from(if k & 1 == 0 { lo[0] } else { hi[0] }),
                f64::from(if k & 2 == 0 { lo[1] } else { hi[1] }),
                f64::from(if k & 4 == 0 { lo[2] } else { hi[2] }),
            ];
            top = top.max(apply(view, p)[2]);
        }
    }
    let near = (-top / DEPTH_STEP).floor() * DEPTH_STEP - DEPTH_STEP;
    let far = (-(c[2] - radius) / DEPTH_STEP).ceil() * DEPTH_STEP + DEPTH_STEP;
    (near, far)
}

fn cascade(view: &Mat4, centre: [f64; 3], radius: f64, span: (f32, f32), casters: Option<(Vec3, Vec3)>, snap: bool) -> Cascade {
    let depth = depth_range(view, centre, radius, casters);
    Cascade {
        light_vp: ortho_snapped(view, centre, radius, depth, snap),
        near: span.0,
        far: span.1,
        radius: radius as f32,
        texel: (2.0 * radius / f64::from(SHADOW_SIDE)) as f32,
        depth: (depth.1 - depth.0) as f32,
    }
}

#[must_use]
pub fn fit(camera: &Camera, look: &Look, aspect: f32, casters: Option<(Vec3, Vec3)>) -> Vec<Cascade> {
    let view = light_view(look.sun_dir);
    if look.shadow_fit == "scene" {
        let Some((lo, hi)) = casters else { return Vec::new() };
        let centre: [f64; 3] = std::array::from_fn(|k| (f64::from(lo[k]) + f64::from(hi[k])) / 2.0);
        let d = math::sub(hi, lo);
        let radius = f64::from(math::dot(d, d)).sqrt() / 2.0 + 0.01;
        return vec![cascade(&view, centre, radius, (0.0, f32::INFINITY), casters, look.shadow_snap)];
    }
    let count = (look.shadow_cascades as usize).clamp(1, CASCADES);
    let near = camera.near.max(1e-3);
    let d = splits(near, look.shadow_distance.max(near * 2.0), count, look.shadow_split);
    let ty = (f64::from(camera.fov.clamp(1.0, 170.0)).to_radians() / 2.0).tan();
    let k2 = ty * ty * (1.0 + f64::from(aspect) * f64::from(aspect));
    let eye: [f64; 3] = camera.eye.map(f64::from);
    let fwd = math::normalize(math::sub(camera.target, camera.eye)).map(f64::from);
    d.windows(2)
        .map(|w| {
            let (z, radius) = slice_sphere(f64::from(w[0]), f64::from(w[1]), k2);
            let centre = std::array::from_fn(|k| eye[k] + fwd[k] * z);
            cascade(&view, centre, radius, (w[0], w[1]), casters, look.shadow_snap)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ground() -> Option<(Vec3, Vec3)> {
        Some(([-250.0, -0.01, -250.0], [250.0, 1.0, 250.0]))
    }

    fn uv(c: &Cascade, p: Vec3) -> [f32; 2] {
        let q = math::transform(&c.light_vp, [p[0], p[1], p[2], 1.0]);
        [q[0] * 0.5 + 0.5, 0.5 - q[1] * 0.5]
    }

    #[test]
    fn the_ground_plane_no_longer_widens_the_texel() {
        let camera = Camera::default();
        let look = Look::default();
        let scene = fit(&camera, &Look { shadow_fit: "scene".into(), ..look.clone() }, 1.6, ground());
        let view = fit(&camera, &look, 1.6, ground());
        assert_eq!(view.len(), CASCADES);
        let whole = scene[0].texel;
        for (i, c) in view.iter().enumerate() {
            eprintln!("cascade {i}: {:.3}..{:.3} m, texel {:.5} m (whole-scene fit {:.5} m)", c.near, c.far, c.texel, whole);
        }
        assert!(whole > 0.15, "the whole-scene fit over a 500 m plane has a {whole} m texel");
        assert!(view[0].texel < 0.005, "the nearest cascade texel is {} m", view[0].texel);
        assert!(view.iter().all(|c| c.texel < whole / 4.0));
        let far = fit(&camera, &look, 1.6, Some(([-5000.0, 0.0, -5000.0], [5000.0, 1.0, 5000.0])));
        assert!(view.iter().zip(&far).all(|(a, b)| a.texel == b.texel), "the caster extent does not reach the texel");
    }

    #[test]
    fn a_moving_camera_keeps_the_texel_grid_fixed_in_the_world() {
        let look = Look::default();
        let probe = [0.123_f32, 0.0, -0.456];
        let base = Camera::default();
        let first = fit(&base, &look, 1.6, ground());
        for step in 1..40 {
            let dx = step as f32 * 0.0137;
            let moved = Camera {
                eye: [base.eye[0] + dx, base.eye[1], base.eye[2] - dx * 0.5],
                target: [base.target[0] + dx, base.target[1], base.target[2] - dx * 0.5],
                ..base.clone()
            };
            for (a, b) in first.iter().zip(fit(&moved, &look, 1.6, ground())) {
                assert_eq!(a.texel, b.texel);
                let side = SHADOW_SIDE as f32;
                let (ua, ub) = (uv(a, probe), uv(&b, probe));
                for k in 0..2 {
                    let shift = (ua[k] - ub[k]) * side;
                    assert!((shift - shift.round()).abs() < 1e-2, "step {step}: cascade moved {shift} texels");
                }
            }
        }
    }

    #[test]
    fn the_splits_run_from_near_to_the_shadow_distance() {
        let d = splits(0.05, 80.0, 4, 0.75);
        assert_eq!(d.len(), 5);
        assert!((d[0] - 0.05).abs() < 1e-6 && (d[4] - 80.0).abs() < 1e-3);
        assert!(d.windows(2).all(|w| w[1] > w[0]));
    }
}
