use std::collections::HashMap;

use serde::Deserialize;

use super::math::{self, Vec3};

pub const SHAPE_FLOATS: usize = 6;

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Shape {
    Box {
        lo: Vec3,
        hi: Vec3,
    },
    RoundBox {
        lo: Vec3,
        hi: Vec3,
        r: f32,
        #[serde(default = "two")]
        segments: u32,
    },
    Cushion {
        lo: Vec3,
        hi: Vec3,
        r: f32,
        puff: f32,
        #[serde(default = "three")]
        segments: u32,
    },
    Tuft {
        lo: Vec3,
        hi: Vec3,
        #[serde(default = "seven")]
        blades: u32,
    },
}

fn two() -> u32 {
    2
}

fn three() -> u32 {
    3
}

fn seven() -> u32 {
    7
}

impl Shape {
    pub fn check(&self) -> Result<(), String> {
        let (lo, hi) = self.extent();
        let finite = lo.iter().chain(&hi).all(|f| f.is_finite());
        if !finite || (0..3).any(|k| hi[k] <= lo[k]) {
            return Err("a shape's hi exceeds its lo on every axis, in finite numbers".into());
        }
        match self {
            Shape::Box { .. } => Ok(()),
            Shape::Tuft { blades, .. } => {
                if (1..=64).contains(blades) {
                    Ok(())
                } else {
                    Err("blades is a whole number from 1 to 64".into())
                }
            }
            Shape::RoundBox { r, segments, .. } | Shape::Cushion { r, segments, .. } => {
                if !r.is_finite() || *r < 0.0 {
                    Err("r is a finite number, zero or more".into())
                } else if !(1..=16).contains(segments) {
                    Err("segments is a whole number from 1 to 16".into())
                } else {
                    Ok(())
                }
            }
        }
    }

    #[must_use]
    pub fn extent(&self) -> (Vec3, Vec3) {
        match self {
            Shape::Box { lo, hi }
            | Shape::RoundBox { lo, hi, .. }
            | Shape::Cushion { lo, hi, .. }
            | Shape::Tuft { lo, hi, .. } => {
                (*lo, *hi)
            }
        }
    }

    #[must_use]
    pub fn triangles(&self) -> Vec<f32> {
        match *self {
            Shape::Box { lo, hi } => rolled_box(lo, hi, 0.0, 1, 1, 0.0),
            Shape::RoundBox { lo, hi, r, segments } => rolled_box(lo, hi, r, segments, 1, 0.0),
            Shape::Cushion { lo, hi, r, puff, segments } => rolled_box(lo, hi, r, segments, 6, puff),
            Shape::Tuft { lo, hi, blades } => tuft(lo, hi, blades),
        }
    }
}

fn steps(lo: f32, hi: f32, band: f32, m: u32, inner: u32) -> Vec<f32> {
    let mut out = Vec::new();
    if band > 0.0 {
        out.extend((0..=m).map(|k| lo + band * k as f32 / m as f32));
    } else {
        out.push(lo);
    }
    let span = hi - lo - 2.0 * band;
    out.extend((1..inner).map(|k| lo + band + span * k as f32 / inner as f32));
    if band > 0.0 {
        out.extend((0..=m).map(|k| hi - band + band * k as f32 / m as f32));
    } else {
        out.push(hi);
    }
    out.dedup_by(|a, b| (*a - *b).abs() < 1e-7);
    out
}

fn rolled(p: Vec3, lo: Vec3, hi: Vec3, r: f32) -> Vec3 {
    if r <= 0.0 {
        return p;
    }
    let inner: Vec3 = std::array::from_fn(|k| p[k].clamp(lo[k] + r, hi[k] - r));
    let d = math::sub(p, inner);
    let len = math::dot(d, d).sqrt();
    if len < 1e-7 {
        p
    } else {
        std::array::from_fn(|k| inner[k] + d[k] / len * r)
    }
}

fn lifted(q: Vec3, lo: Vec3, hi: Vec3, puff: f32) -> Vec3 {
    let mid = (lo[1] + hi[1]) / 2.0;
    if puff <= 0.0 || q[1] <= mid {
        return q;
    }
    let u = (q[0] - (lo[0] + hi[0]) / 2.0) / ((hi[0] - lo[0]) / 2.0);
    let v = (q[2] - (lo[2] + hi[2]) / 2.0) / ((hi[2] - lo[2]) / 2.0);
    let lift = puff * (1.0 - u * u).max(0.0) * (1.0 - v * v).max(0.0);
    [q[0], q[1] + lift * (q[1] - mid) / (hi[1] - mid), q[2]]
}

fn rolled_box(lo: Vec3, hi: Vec3, r: f32, m: u32, inner: u32, puff: f32) -> Vec<f32> {
    let r = r.min((0..3).map(|k| (hi[k] - lo[k]) / 2.0 - 1e-4).fold(f32::MAX, f32::min)).max(0.0);
    let mut points: Vec<Vec3> = Vec::new();
    for axis in 0..3 {
        let (a, b) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let us = steps(lo[a], hi[a], r, m, inner);
        let vs = steps(lo[b], hi[b], r, m, inner);
        for high in [false, true] {
            let side = if high { hi[axis] } else { lo[axis] };
            let at = |i: usize, j: usize| {
                let mut p = [0.0; 3];
                p[axis] = side;
                p[a] = us[i];
                p[b] = vs[j];
                lifted(rolled(p, lo, hi, r), lo, hi, puff)
            };
            let outward = if axis == 1 { !high } else { high };
            for i in 0..us.len() - 1 {
                for j in 0..vs.len() - 1 {
                    let (p00, p10, p11, p01) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                    let quad = if outward {
                        [p00, p10, p11, p00, p11, p01]
                    } else {
                        [p00, p11, p10, p00, p01, p11]
                    };
                    points.extend(quad);
                }
            }
        }
    }
    with_normals(&points, r > 0.0)
}

/// Blades that rise from the box's floor at its centre and lean out to
/// its sides, each narrowing to a tip: two quads and a tip a blade.
fn tuft(lo: Vec3, hi: Vec3, blades: u32) -> Vec<f32> {
    let centre = [(lo[0] + hi[0]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let reach = [(hi[0] - lo[0]) / 2.0, (hi[2] - lo[2]) / 2.0];
    let width = 0.18 * reach[0].min(reach[1]);
    let height = hi[1] - lo[1];
    let mut points = Vec::new();
    for k in 0..blades {
        let phi = std::f32::consts::TAU * k as f32 / blades as f32 + 0.7 * k as f32;
        let lean = 0.55 + 0.45 * (k * 7 % 5) as f32 / 4.0;
        let (s, c) = phi.sin_cos();
        let at = |t: f32, side: f32| {
            let out = lean * t * t;
            let w = width * (1.0 - t) * side;
            [centre[0] + reach[0] * out * c - w * s, lo[1] + height * t, centre[1] + reach[1] * out * s + w * c]
        };
        for (t0, t1) in [(0.0, 0.4), (0.4, 0.75)] {
            let (p00, p10, p11, p01) = (at(t0, -1.0), at(t0, 1.0), at(t1, 1.0), at(t1, -1.0));
            points.extend([p00, p10, p11, p00, p11, p01]);
        }
        points.extend([at(0.75, -1.0), at(0.75, 1.0), at(1.0, 0.0)]);
    }
    with_normals(&points, false)
}

fn key(p: Vec3) -> [i64; 3] {
    p.map(|f| (f * 1e5).round() as i64)
}

fn with_normals(points: &[Vec3], smooth: bool) -> Vec<f32> {
    let faces: Vec<Vec3> = points
        .chunks_exact(3)
        .map(|t| math::cross(math::sub(t[1], t[0]), math::sub(t[2], t[0])))
        .collect();
    let mut summed: HashMap<[i64; 3], Vec<Vec3>> = HashMap::new();
    if smooth {
        for (t, n) in points.chunks_exact(3).zip(&faces) {
            for p in t {
                summed.entry(key(*p)).or_default().push(*n);
            }
        }
    }
    let mut out = Vec::with_capacity(points.len() * SHAPE_FLOATS);
    for (t, n) in points.chunks_exact(3).zip(&faces) {
        let flat = math::normalize(*n);
        for p in t {
            let normal = if smooth {
                let near: Vec3 = summed[&key(*p)]
                    .iter()
                    .filter(|m| math::dot(math::normalize(**m), flat) > 0.5)
                    .fold([0.0; 3], |acc, m| [acc[0] + m[0], acc[1] + m[1], acc[2] + m[2]]);
                math::normalize(near)
            } else {
                flat
            };
            out.extend_from_slice(p);
            out.extend_from_slice(&normal);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(t: &[f32]) -> impl Iterator<Item = &[f32]> {
        t.chunks_exact(SHAPE_FLOATS)
    }

    #[test]
    fn a_tuft_is_five_triangles_a_blade_inside_its_extent() {
        let shape = Shape::Tuft { lo: [-0.3, 0.0, -0.2], hi: [0.3, 0.6, 0.2], blades: 7 };
        assert!(shape.check().is_ok());
        let t = shape.triangles();
        assert_eq!(t.len(), 7 * 5 * 3 * SHAPE_FLOATS);
        for v in points(&t) {
            assert!(v[0].abs() <= 0.3 + 1e-6 && v[2].abs() <= 0.2 + 1e-6 && (0.0..=0.6).contains(&v[1]), "{v:?}");
            assert!((v[3] * v[3] + v[4] * v[4] + v[5] * v[5] - 1.0).abs() < 1e-4, "{v:?}");
        }
        assert!(Shape::Tuft { lo: [0.0; 3], hi: [1.0; 3], blades: 0 }.check().is_err());
        assert!(Shape::Tuft { lo: [0.0; 3], hi: [1.0; 3], blades: 65 }.check().is_err());
    }

    #[test]
    fn a_box_is_twelve_triangles_inside_its_extent_with_outward_normals() {
        let t = Shape::Box { lo: [0.0, 0.0, 0.0], hi: [2.0, 1.0, 3.0] }.triangles();
        assert_eq!(t.len(), 12 * 3 * SHAPE_FLOATS);
        for v in points(&t) {
            let centre = [1.0, 0.5, 1.5];
            let out = math::sub([v[0], v[1], v[2]], centre);
            assert!(math::dot(out, [v[3], v[4], v[5]]) > 0.0, "{v:?}");
        }
    }

    #[test]
    fn a_rounded_box_keeps_its_extent_rolls_its_corners_and_has_unit_normals() {
        let t = Shape::RoundBox { lo: [0.0; 3], hi: [1.0; 3], r: 0.2, segments: 3 }.triangles();
        let mut far: f32 = 0.0;
        for v in points(&t) {
            assert!(v[..3].iter().all(|x| (-1e-5..=1.0 + 1e-5).contains(x)), "{v:?}");
            let n = math::dot([v[3], v[4], v[5]], [v[3], v[4], v[5]]);
            assert!((n - 1.0).abs() < 1e-3, "{v:?}");
            far = far.max(v[0] + v[1] + v[2]);
        }
        assert!(far < 2.95, "the corner (1,1,1) is rolled in: {far}");
    }

    #[test]
    fn a_cushion_swells_at_its_middle_and_keeps_its_base() {
        let t = Shape::Cushion { lo: [0.0; 3], hi: [1.0, 0.2, 1.0], r: 0.05, puff: 0.05, segments: 2 }
            .triangles();
        let top = points(&t).map(|v| v[1]).fold(f32::MIN, f32::max);
        let low = points(&t).map(|v| v[1]).fold(f32::MAX, f32::min);
        assert!(top > 0.22, "{top}");
        assert!(low > -1e-5, "{low}");
    }

    #[test]
    fn a_shape_with_no_volume_or_a_wild_radius_is_refused() {
        assert!(Shape::Box { lo: [0.0; 3], hi: [1.0, 0.0, 1.0] }.check().is_err());
        assert!(Shape::RoundBox { lo: [0.0; 3], hi: [1.0; 3], r: -1.0, segments: 2 }.check().is_err());
        assert!(Shape::RoundBox { lo: [0.0; 3], hi: [1.0; 3], r: 0.1, segments: 99 }.check().is_err());
        assert!(Shape::Box { lo: [0.0; 3], hi: [1.0; 3] }.check().is_ok());
    }
}
