use std::collections::BTreeMap;

use super::math::{self, Vec3};

pub const MATERIAL_FLOATS: usize = 8;
pub const MAX_DEPTH: usize = 60;
pub const MAX_LEAF: usize = 4;
const BINS: usize = 16;
const TRAVERSE_COST: f32 = 1.0;
const TRIANGLE_COST: f32 = 1.0;

pub type MaterialRecord = [f32; MATERIAL_FLOATS];

/// Every triangle of a stage in world space, in a fixed order: each with
/// its vertex normals and the index of its material. A triangle with no
/// area or a coordinate that is not finite is dropped, and counted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Soup {
    pub positions: Vec<[Vec3; 3]>,
    pub normals: Vec<[Vec3; 3]>,
    pub material: Vec<u32>,
    pub materials: Vec<MaterialRecord>,
    pub dropped: usize,
    index: BTreeMap<[u32; MATERIAL_FLOATS], u32>,
}

#[must_use]
pub fn degenerate(p: &[Vec3; 3]) -> bool {
    if !p.iter().flatten().all(|f| f.is_finite()) {
        return true;
    }
    let (e1, e2) = (math::sub(p[1], p[0]), math::sub(p[2], p[0]));
    let e3 = math::sub(p[2], p[1]);
    let n = math::cross(e1, e2);
    let longest = math::dot(e1, e1).max(math::dot(e2, e2)).max(math::dot(e3, e3));
    !(math::dot(n, n).sqrt() > f32::EPSILON * longest)
}

impl Soup {
    pub fn material(&mut self, record: MaterialRecord) -> u32 {
        let key = record.map(f32::to_bits);
        if let Some(&i) = self.index.get(&key) {
            return i;
        }
        let i = self.materials.len() as u32;
        self.materials.push(record);
        self.index.insert(key, i);
        i
    }

    pub fn push(&mut self, p: [Vec3; 3], n: [Vec3; 3], material: u32) -> bool {
        if degenerate(&p) {
            self.dropped += 1;
            return false;
        }
        self.positions.push(p);
        self.normals.push(n);
        self.material.push(material);
        true
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

/// A flattened node: an interior node's left child follows it and `a` is
/// its right child; a leaf holds `b` triangles from `a`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Node {
    pub lo: Vec3,
    pub a: u32,
    pub hi: Vec3,
    pub b: u32,
}

impl Node {
    #[must_use]
    pub fn leaf(&self) -> bool {
        self.b > 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Triangle {
    pub p0: Vec3,
    pub id: u32,
    pub p1: Vec3,
    pub material: u32,
    pub p2: Vec3,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Shading {
    pub n0: [f32; 4],
    pub n1: [f32; 4],
    pub n2: [f32; 4],
}

/// A stage as the tracer reads it: nodes, the triangles in leaf order
/// with their soup ids, their shading and the material table.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bvh {
    pub nodes: Vec<Node>,
    pub triangles: Vec<Triangle>,
    pub shading: Vec<Shading>,
    pub materials: Vec<MaterialRecord>,
    pub dropped: usize,
    pub depth: usize,
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}

impl Bounds {
    const EMPTY: Bounds = Bounds { lo: [f32::MAX; 3], hi: [f32::MIN; 3] };

    fn grow(&mut self, o: &Bounds) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(o.lo[k]);
            self.hi[k] = self.hi[k].max(o.hi[k]);
        }
    }

    fn point(&mut self, p: Vec3) {
        self.grow(&Bounds { lo: p, hi: p });
    }

    fn area(&self) -> f32 {
        let d: Vec3 = std::array::from_fn(|k| (self.hi[k] - self.lo[k]).max(0.0));
        2.0 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
    }
}

fn bin(centroids: &Bounds, axis: usize, c: f32) -> usize {
    let (lo, hi) = (centroids.lo[axis], centroids.hi[axis]);
    (((c - lo) * (BINS as f32 / (hi - lo))) as usize).min(BINS - 1)
}

struct Builder<'a> {
    boxes: &'a [Bounds],
    centres: &'a [Vec3],
    refs: Vec<u32>,
    nodes: Vec<Node>,
    depth: usize,
}

impl Builder<'_> {
    fn split(&self, start: usize, end: usize, centroids: &Bounds) -> Option<(usize, usize, f32)> {
        let mut best: Option<(usize, usize, f32)> = None;
        for axis in 0..3 {
            if centroids.hi[axis] - centroids.lo[axis] <= 0.0 {
                continue;
            }
            let bin = |c: f32| bin(centroids, axis, c);
            let mut boxes = [Bounds::EMPTY; BINS];
            let mut counts = [0usize; BINS];
            for &r in &self.refs[start..end] {
                let b = bin(self.centres[r as usize][axis]);
                counts[b] += 1;
                boxes[b].grow(&self.boxes[r as usize]);
            }
            let mut right_area = [0.0f32; BINS];
            let mut right_count = [0usize; BINS];
            let (mut acc, mut n) = (Bounds::EMPTY, 0);
            for b in (1..BINS).rev() {
                acc.grow(&boxes[b]);
                n += counts[b];
                right_area[b] = acc.area();
                right_count[b] = n;
            }
            let (mut acc, mut n) = (Bounds::EMPTY, 0);
            for b in 1..BINS {
                acc.grow(&boxes[b - 1]);
                n += counts[b - 1];
                if n == 0 || right_count[b] == 0 {
                    continue;
                }
                let cost = acc.area() * n as f32 + right_area[b] * right_count[b] as f32;
                if best.is_none_or(|(_, _, c)| cost < c) {
                    best = Some((axis, b, cost));
                }
            }
        }
        best
    }

    fn node(&mut self, start: usize, end: usize, depth: usize) -> usize {
        self.depth = self.depth.max(depth);
        let at = self.nodes.len();
        let (mut bounds, mut centroids) = (Bounds::EMPTY, Bounds::EMPTY);
        for &r in &self.refs[start..end] {
            bounds.grow(&self.boxes[r as usize]);
            centroids.point(self.centres[r as usize]);
        }
        let count = end - start;
        let leaf = Node { lo: bounds.lo, a: start as u32, hi: bounds.hi, b: count as u32 };
        self.nodes.push(leaf);
        if count <= 1 || depth >= MAX_DEPTH {
            return at;
        }
        let leaf_cost = TRIANGLE_COST * count as f32;
        let chosen = self.split(start, end, &centroids).and_then(|(axis, at_bin, cost)| {
            let cost = TRAVERSE_COST + TRIANGLE_COST * cost / bounds.area().max(f32::MIN_POSITIVE);
            (cost < leaf_cost || count > MAX_LEAF).then_some((axis, at_bin))
        });
        let mid = match chosen {
            Some((axis, at_bin)) => {
                let slice = &mut self.refs[start..end];
                let mut left = 0;
                for i in 0..slice.len() {
                    if bin(&centroids, axis, self.centres[slice[i] as usize][axis]) < at_bin {
                        slice.swap(i, left);
                        left += 1;
                    }
                }
                start + left
            }
            None if count > MAX_LEAF => start + count / 2,
            None => return at,
        };
        if mid == start || mid == end {
            return at;
        }
        self.node(start, mid, depth + 1);
        let right = self.node(mid, end, depth + 1);
        self.nodes[at] = Node { lo: bounds.lo, a: right as u32, hi: bounds.hi, b: 0 };
        at
    }
}

/// A tree over boxes by the surface area heuristic, binned per axis: its
/// flattened nodes, the order of the boxes its leaves index, its depth.
#[must_use]
pub fn tree(boxes: &[(Vec3, Vec3)]) -> (Vec<Node>, Vec<u32>, usize) {
    let boxes: Vec<Bounds> = boxes.iter().map(|&(lo, hi)| Bounds { lo, hi }).collect();
    let centres: Vec<Vec3> = boxes.iter().map(|b| std::array::from_fn(|k| (b.lo[k] + b.hi[k]) * 0.5)).collect();
    let mut builder = Builder {
        boxes: &boxes,
        centres: &centres,
        refs: (0..boxes.len() as u32).collect(),
        nodes: Vec::new(),
        depth: 0,
    };
    if !boxes.is_empty() {
        builder.node(0, boxes.len(), 0);
    }
    (builder.nodes, builder.refs, builder.depth)
}

impl Bvh {
    /// Build over a soup by the surface area heuristic, binned per axis.
    #[must_use]
    pub fn build(soup: &Soup) -> Bvh {
        let boxes: Vec<(Vec3, Vec3)> = soup
            .positions
            .iter()
            .map(|p| {
                let mut b = Bounds::EMPTY;
                p.iter().for_each(|v| b.point(*v));
                (b.lo, b.hi)
            })
            .collect();
        let (nodes, refs, depth) = tree(&boxes);
        let n4 = |n: Vec3, w: f32| [n[0], n[1], n[2], w];
        let triangles = refs
            .iter()
            .map(|&r| {
                let p = soup.positions[r as usize];
                Triangle { p0: p[0], id: r, p1: p[1], material: soup.material[r as usize], p2: p[2], pad: 0 }
            })
            .collect();
        let shading = refs
            .iter()
            .map(|&r| {
                let n = soup.normals[r as usize];
                Shading { n0: n4(n[0], 0.0), n1: n4(n[1], 0.0), n2: n4(n[2], 0.0) }
            })
            .collect();
        Bvh {
            nodes,
            triangles,
            shading,
            materials: soup.materials.clone(),
            dropped: soup.dropped,
            depth,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The bytes each storage buffer is written with, in binding order:
    /// nodes, triangles, shading, materials.
    #[must_use]
    pub fn bytes(&self) -> [&[u8]; 4] {
        [
            bytemuck::cast_slice(&self.nodes),
            bytemuck::cast_slice(&self.triangles),
            bytemuck::cast_slice(&self.shading),
            bytemuck::cast_slice(&self.materials),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn soup(tris: &[[Vec3; 3]]) -> Soup {
        let mut s = Soup::default();
        let m = s.material([0.5; MATERIAL_FLOATS]);
        for t in tris {
            s.push(*t, [[0.0, 1.0, 0.0]; 3], m);
        }
        s
    }

    #[test]
    fn every_triangle_sits_in_exactly_one_leaf_inside_its_box() {
        let tris: Vec<[Vec3; 3]> = (0..200)
            .map(|i| {
                let x = (i * 37 % 101) as f32 * 0.3;
                let z = (i * 53 % 97) as f32 * 0.2;
                [[x, 0.0, z], [x + 0.5, 0.1, z], [x, 0.4, z + 0.5]]
            })
            .collect();
        let bvh = Bvh::build(&soup(&tris));
        let mut seen = vec![0; tris.len()];
        for n in bvh.nodes.iter().filter(|n| n.leaf()) {
            for t in &bvh.triangles[n.a as usize..(n.a + n.b) as usize] {
                seen[t.id as usize] += 1;
                for p in [t.p0, t.p1, t.p2] {
                    assert!((0..3).all(|k| p[k] >= n.lo[k] && p[k] <= n.hi[k]));
                }
            }
        }
        assert!(seen.iter().all(|&c| c == 1));
        assert!(bvh.depth <= MAX_DEPTH);
    }
}
