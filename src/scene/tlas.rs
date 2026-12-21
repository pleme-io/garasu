use super::bvh::{Bvh, MaterialRecord, Node, Shading, Triangle, tree};
use super::math::{self, Mat4, Vec3};

pub const OWN: u32 = u32::MAX;

/// One placed tree as the tracer reads it: the rows of its transform and
/// of the inverse, its root node, the material it wears (OWN keeps each
/// triangle's) and its node count.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Inst {
    pub fwd: [[f32; 4]; 3],
    pub inv: [[f32; 4]; 3],
    pub root: u32,
    pub material: u32,
    pub nodes: u32,
    pub pad: u32,
}

/// A tree placed in the world: which tree, its transform, its material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub blas: usize,
    pub transform: Mat4,
    pub material: u32,
}

/// A two-level stage: a tree over placed boxes whose leaves name
/// instances, then each shape's own tree, the triangles of every shape
/// once, and the instances in the top tree's leaf order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tlas {
    pub bvh: Bvh,
    pub insts: Vec<Inst>,
    pub top: usize,
}

#[must_use]
pub fn rows(m: &Mat4) -> [[f32; 4]; 3] {
    std::array::from_fn(|r| [m[r], m[4 + r], m[8 + r], m[12 + r]])
}

/// The transform's inverse, or why it has none: a number that is not
/// finite, or a scale that flattens the shape.
pub fn inverse(m: &Mat4) -> Result<Mat4, String> {
    if !m.iter().all(|f| f.is_finite()) {
        return Err("transform is 16 finite numbers, column-major".into());
    }
    let a = |c: usize, r: usize| f64::from(m[c * 4 + r]);
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(2, 1) * a(1, 2)) - a(1, 0) * (a(0, 1) * a(2, 2) - a(2, 1) * a(0, 2))
        + a(2, 0) * (a(0, 1) * a(1, 2) - a(1, 1) * a(0, 2));
    if !(det.abs() > 1e-18) {
        return Err(format!("a transform of determinant {det:e} flattens its shape"));
    }
    math::inverse(m).ok_or_else(|| "a transform that does not invert".into())
}

fn world_box(bvh: &Bvh, m: &Mat4) -> (Vec3, Vec3) {
    let root = bvh.nodes[0];
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for c in 0..8 {
        let p = [
            if c & 1 == 0 { root.lo[0] } else { root.hi[0] },
            if c & 2 == 0 { root.lo[1] } else { root.hi[1] },
            if c & 4 == 0 { root.lo[2] } else { root.hi[2] },
        ];
        let w = math::transform(m, [p[0], p[1], p[2], 1.0]);
        for k in 0..3 {
            lo[k] = lo[k].min(w[k]);
            hi[k] = hi[k].max(w[k]);
        }
    }
    (lo, hi)
}

impl Tlas {
    /// Place trees by their transforms: a placement of an empty tree or a
    /// transform with no inverse is dropped, and counted.
    #[must_use]
    pub fn build(blases: &[Bvh], placed: &[Placement], materials: Vec<MaterialRecord>) -> Tlas {
        let mut dropped = 0;
        let live: Vec<(&Placement, Mat4)> = placed
            .iter()
            .filter_map(|p| {
                let kept = blases.get(p.blas).filter(|b| !b.is_empty()).and_then(|_| inverse(&p.transform).ok());
                dropped += usize::from(kept.is_none());
                kept.map(|inv| (p, inv))
            })
            .collect();
        let boxes: Vec<(Vec3, Vec3)> = live.iter().map(|(p, _)| world_box(&blases[p.blas], &p.transform)).collect();
        let (mut nodes, order, depth) = tree(&boxes);
        let top = nodes.len();
        let mut triangles: Vec<Triangle> = Vec::new();
        let mut shading: Vec<Shading> = Vec::new();
        let mut roots = Vec::with_capacity(blases.len());
        for b in blases {
            let (base, first) = (nodes.len() as u32, triangles.len() as u32);
            roots.push(base);
            nodes.extend(b.nodes.iter().map(|n| Node { a: n.a + if n.leaf() { first } else { base }, ..*n }));
            triangles.extend_from_slice(&b.triangles);
            shading.extend_from_slice(&b.shading);
        }
        let insts = order
            .iter()
            .map(|&k| {
                let (p, inv) = live[k as usize];
                Inst {
                    fwd: rows(&p.transform),
                    inv: rows(&inv),
                    root: roots[p.blas],
                    material: p.material,
                    nodes: blases[p.blas].nodes.len() as u32,
                    pad: 0,
                }
            })
            .collect();
        let depth = depth + blases.iter().map(|b| b.depth).max().unwrap_or(0);
        Tlas { bvh: Bvh { nodes, triangles, shading, materials, dropped, depth }, insts, top }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::bvh::{MATERIAL_FLOATS, Soup};
    use crate::scene::protocol::IDENTITY;

    fn tree_of(n: usize) -> Bvh {
        let mut s = Soup::default();
        let m = s.material([0.5; MATERIAL_FLOATS]);
        for i in 0..n {
            let x = i as f32;
            s.push([[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]], [[0.0, 0.0, 1.0]; 3], m);
        }
        Bvh::build(&s)
    }

    fn at(x: f32, scale: f32) -> Mat4 {
        let mut m = IDENTITY;
        m[0] = scale;
        m[5] = scale;
        m[10] = scale;
        m[12] = x;
        m
    }

    #[test]
    fn every_instance_sits_in_one_top_leaf_and_every_tree_keeps_its_offsets() {
        let blases = [tree_of(9), tree_of(1), Bvh::default()];
        let placed: Vec<Placement> = (0..50)
            .map(|i| Placement { blas: i % 3, transform: at(i as f32 * 3.0, 1.0 + i as f32 * 0.01), material: OWN })
            .chain([Placement { blas: 0, transform: at(0.0, 0.0), material: 0 }])
            .collect();
        let t = Tlas::build(&blases, &placed, vec![[0.5; MATERIAL_FLOATS]]);
        assert_eq!((t.insts.len(), t.bvh.dropped), (34, 17));
        let mut seen = vec![0; t.insts.len()];
        for n in t.bvh.nodes[..t.top].iter().filter(|n| n.leaf()) {
            for k in n.a..n.a + n.b {
                seen[k as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1));
        assert_eq!(t.bvh.triangles.len(), 10);
        for inst in &t.insts {
            let root = inst.root as usize;
            let own = &t.bvh.nodes[root..root + inst.nodes as usize];
            for n in own {
                if n.leaf() {
                    assert!((n.a + n.b) as usize <= t.bvh.triangles.len());
                } else {
                    assert!((n.a as usize) > root && (n.a as usize) < root + inst.nodes as usize);
                }
            }
        }
    }

    #[test]
    fn a_flat_or_unfinite_transform_has_no_inverse() {
        assert!(inverse(&at(1.0, 0.0)).is_err());
        let mut nan = IDENTITY;
        nan[3] = f32::NAN;
        assert!(inverse(&nan).is_err());
        let back = inverse(&at(2.0, 0.5)).expect("an inverse");
        assert_eq!(math::transform(&back, [2.5, 0.5, 0.5, 1.0]), [1.0, 1.0, 1.0, 1.0]);
    }
}
