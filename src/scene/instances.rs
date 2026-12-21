use std::collections::BTreeMap;

use wgpu::util::DeviceExt;

use super::bvh::{Bvh, MATERIAL_FLOATS, MaterialRecord, Soup};
use super::math::{self, Mat4, Vec3};
use super::protocol::{Instance, Material};
use super::tess::{SHAPE_FLOATS, Shape};
use super::tlas::inverse;

pub const INSTANCE_FLOATS: usize = 24;

pub const SHAPE_ATTRS: [wgpu::VertexAttribute; 2] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];

pub const INSTANCE_ATTRS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
    5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4, 10 => Float32x4
];

#[must_use]
pub fn layouts() -> [wgpu::VertexBufferLayout<'static>; 2] {
    [
        wgpu::VertexBufferLayout {
            array_stride: (SHAPE_FLOATS * 4) as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &SHAPE_ATTRS,
        },
        wgpu::VertexBufferLayout {
            array_stride: (INSTANCE_FLOATS * 4) as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &INSTANCE_ATTRS,
        },
    ]
}

struct GpuShape {
    buf: wgpu::Buffer,
    tris: Vec<f32>,
    count: u32,
    lo: Vec3,
    hi: Vec3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub shape: String,
    pub start: u32,
    pub count: u32,
    pub glass: bool,
    pub casts: bool,
}

/// The scene as records: shapes tessellated once on the device, materials,
/// and instances placing a shape in a material by a transform. A frame draws
/// every instance of a shape in one call.
#[derive(Default)]
pub struct Instances {
    shapes: BTreeMap<String, GpuShape>,
    materials: BTreeMap<String, Material>,
    items: BTreeMap<String, Instance>,
    buffer: Option<wgpu::Buffer>,
    runs: Vec<Run>,
    dirty: bool,
}

/// One instance's record as the shader reads it: the transform, then base
/// colour and metallic, then roughness, pattern and scale.
#[must_use]
pub fn record(i: &Instance, m: &Material) -> [f32; INSTANCE_FLOATS] {
    let mut r = [0.0; INSTANCE_FLOATS];
    r[..16].copy_from_slice(&i.transform);
    r[16..19].copy_from_slice(&m.base);
    r[19] = m.metallic;
    r[20] = m.roughness;
    r[21] = m.pattern;
    r[22] = m.scale;
    r
}

/// A material as the tracer reads it: base colour, metallic, roughness,
/// pattern, scale and glass.
#[must_use]
pub fn material_record(m: &Material) -> MaterialRecord {
    let mut r = [0.0; MATERIAL_FLOATS];
    r[..3].copy_from_slice(&m.base);
    r[3] = m.metallic;
    r[4] = m.roughness;
    r[5] = m.pattern;
    r[6] = m.scale;
    r[7] = f32::from(u8::from(m.glass));
    r
}

/// Instances grouped by glass then shape, in id order inside a group: the
/// draw order, and each group's range of the instance buffer.
#[must_use]
pub fn grouped(
    items: &BTreeMap<String, Instance>,
    materials: &BTreeMap<String, Material>,
    has_shape: impl Fn(&str) -> bool,
) -> (Vec<f32>, Vec<Run>) {
    let mut ordered: Vec<(&Instance, &Material)> = items
        .values()
        .filter(|i| has_shape(&i.shape))
        .filter_map(|i| materials.get(&i.material).map(|m| (i, m)))
        .collect();
    ordered.sort_by(|a, b| (a.1.glass, &a.0.shape).cmp(&(b.1.glass, &b.0.shape)));
    let mut data = Vec::with_capacity(ordered.len() * INSTANCE_FLOATS);
    let mut runs: Vec<Run> = Vec::new();
    for (k, (i, m)) in ordered.iter().enumerate() {
        data.extend_from_slice(&record(i, m));
        let casts = m.casts && !m.glass;
        match runs.last_mut() {
            Some(r) if r.shape == i.shape && r.glass == m.glass && r.casts == casts => r.count += 1,
            _ => runs.push(Run {
                shape: i.shape.clone(),
                start: k as u32,
                count: 1,
                glass: m.glass,
                casts,
            }),
        }
    }
    (data, runs)
}

impl Instances {
    pub fn set_shape(&mut self, device: &wgpu::Device, id: String, shape: &Shape) {
        let tris = shape.triangles();
        let (lo, hi) = shape.extent();
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("garasu_scene_shape"),
            contents: bytemuck::cast_slice(&tris),
            usage: wgpu::BufferUsages::VERTEX,
        });
        self.shapes.insert(
            id,
            GpuShape {
                buf,
                count: (tris.len() / SHAPE_FLOATS) as u32,
                tris,
                lo,
                hi,
            },
        );
        self.dirty = true;
    }

    pub fn set_material(&mut self, id: String, material: Material) {
        self.materials.insert(id, material);
        self.dirty = true;
    }

    /// Place an instance; refused, by name, when its shape or material is
    /// not held.
    pub fn set_instance(&mut self, id: String, instance: Instance) -> Result<(), String> {
        if !self.shapes.contains_key(&instance.shape) {
            return Err(format!("no shape is named {}", instance.shape));
        }
        if !self.materials.contains_key(&instance.material) {
            return Err(format!("no material is named {}", instance.material));
        }
        inverse(&instance.transform)?;
        self.items.insert(id, instance);
        self.dirty = true;
        Ok(())
    }

    pub fn pose(&mut self, id: &str, m: &Mat4) -> bool {
        match self.items.get_mut(id) {
            Some(i) => {
                i.transform = *m;
                self.dirty = true;
                true
            }
            None => false,
        }
    }

    #[must_use]
    pub fn casts(&self, id: &str) -> bool {
        self.items
            .get(id)
            .and_then(|i| self.materials.get(&i.material))
            .is_some_and(|m| m.casts && !m.glass)
    }

    pub fn remove(&mut self, id: &str) -> bool {
        let gone = self.items.remove(id).is_some()
            | self.shapes.remove(id).is_some()
            | self.materials.remove(id).is_some();
        self.dirty |= gone;
        gone
    }

    pub fn clear(&mut self) {
        *self = Instances::default();
    }

    pub fn prepare(&mut self, device: &wgpu::Device) {
        if !self.dirty {
            return;
        }
        let (data, runs) = grouped(&self.items, &self.materials, |s| self.shapes.contains_key(s));
        self.buffer = (!data.is_empty()).then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("garasu_scene_instances"),
                contents: bytemuck::cast_slice(&data),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        self.runs = runs;
        self.dirty = false;
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, which: impl Fn(&Run) -> bool) {
        let Some(inst) = &self.buffer else { return };
        pass.set_vertex_buffer(1, inst.slice(..));
        for run in self.runs.iter().filter(|r| which(r)) {
            if let Some(s) = self.shapes.get(&run.shape) {
                pass.set_vertex_buffer(0, s.buf.slice(..));
                pass.draw(0..s.count, run.start..run.start + run.count);
            }
        }
    }

    /// The world box around every instance that casts a shadow.
    #[must_use]
    pub fn casters(&self) -> Option<(Vec3, Vec3)> {
        let mut acc: Option<(Vec3, Vec3)> = None;
        for i in self.items.values() {
            let Some(m) = self.materials.get(&i.material) else { continue };
            let Some(s) = self.shapes.get(&i.shape) else { continue };
            if !m.casts || m.glass {
                continue;
            }
            for c in 0..8 {
                let local = [
                    if c & 1 == 0 { s.lo[0] } else { s.hi[0] },
                    if c & 2 == 0 { s.lo[1] } else { s.hi[1] },
                    if c & 4 == 0 { s.lo[2] } else { s.hi[2] },
                ];
                let w = math::transform(&i.transform, [local[0], local[1], local[2], 1.0]);
                let p = [w[0], w[1], w[2]];
                acc = Some(match acc {
                    None => (p, p),
                    Some((lo, hi)) => (
                        std::array::from_fn(|k| lo[k].min(p[k])),
                        std::array::from_fn(|k| hi[k].max(p[k])),
                    ),
                });
            }
        }
        acc
    }

    /// Every placed instance's triangles in world space, in id order.
    pub fn soup(&self, soup: &mut Soup) {
        for i in self.items.values() {
            let (Some(m), Some(s)) = (self.materials.get(&i.material), self.shapes.get(&i.shape)) else {
                continue;
            };
            let material = soup.material(material_record(m));
            let t = &i.transform;
            let point = |p: &[f32]| {
                let q = math::transform(t, [p[0], p[1], p[2], 1.0]);
                [q[0], q[1], q[2]]
            };
            let dir = |n: &[f32]| math::normalize({
                let q = math::transform(t, [n[0], n[1], n[2], 0.0]);
                [q[0], q[1], q[2]]
            });
            for tri in s.tris.chunks_exact(SHAPE_FLOATS * 3) {
                let v = |k: usize| &tri[k * SHAPE_FLOATS..(k + 1) * SHAPE_FLOATS];
                soup.push(
                    [point(v(0)), point(v(1)), point(v(2))],
                    [dir(&v(0)[3..]), dir(&v(1)[3..]), dir(&v(2)[3..])],
                    material,
                );
            }
        }
    }

    /// Every shape's triangles in its own space as one tree each, in id
    /// order, and every instance as its shape's tree, its transform and
    /// its material in the soup's table, in id order.
    pub fn instanced(&self, soup: &mut Soup) -> (Vec<Bvh>, Vec<(usize, Mat4, u32)>) {
        let mut index = BTreeMap::new();
        let mut trees = Vec::with_capacity(self.shapes.len());
        for (id, s) in &self.shapes {
            let mut local = Soup::default();
            let own = local.material([0.0; MATERIAL_FLOATS]);
            for tri in s.tris.chunks_exact(SHAPE_FLOATS * 3) {
                let v = |k: usize| &tri[k * SHAPE_FLOATS..(k + 1) * SHAPE_FLOATS];
                let at = |k: usize| [v(k)[0], v(k)[1], v(k)[2]];
                let nrm = |k: usize| [v(k)[3], v(k)[4], v(k)[5]];
                local.push([at(0), at(1), at(2)], [nrm(0), nrm(1), nrm(2)], own);
            }
            index.insert(id.as_str(), trees.len());
            trees.push(Bvh::build(&local));
        }
        let placed = self
            .items
            .values()
            .filter_map(|i| {
                let m = self.materials.get(&i.material)?;
                let tree = *index.get(i.shape.as_str())?;
                Some((tree, i.transform, soup.material(material_record(m))))
            })
            .collect();
        (trees, placed)
    }

    #[must_use]
    pub fn counts(&self) -> (usize, usize, usize) {
        (self.shapes.len(), self.materials.len(), self.items.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::protocol::IDENTITY;

    fn mat(glass: bool) -> Material {
        Material {
            base: [0.5, 0.4, 0.3],
            metallic: 0.0,
            roughness: 0.6,
            pattern: 1.0,
            scale: 2.0,
            glass,
            casts: true,
        }
    }

    fn inst(shape: &str, material: &str) -> Instance {
        Instance {
            shape: shape.into(),
            material: material.into(),
            transform: IDENTITY,
        }
    }

    #[test]
    fn a_record_carries_the_transform_then_the_material() {
        let r = record(&inst("s", "m"), &mat(false));
        assert_eq!(&r[..16], &IDENTITY);
        assert_eq!(&r[16..23], &[0.5, 0.4, 0.3, 0.0, 0.6, 1.0, 2.0]);
    }

    #[test]
    fn instances_of_one_shape_draw_as_one_run_and_glass_draws_last() {
        let materials = BTreeMap::from([("wood".to_string(), mat(false)), ("pane".to_string(), mat(true))]);
        let items = BTreeMap::from([
            ("a".to_string(), inst("slat", "wood")),
            ("b".to_string(), inst("slat", "wood")),
            ("c".to_string(), inst("slat", "pane")),
            ("d".to_string(), inst("post", "wood")),
            ("e".to_string(), inst("gone", "wood")),
        ]);
        let (data, runs) = grouped(&items, &materials, |s| s != "gone");
        assert_eq!(data.len(), 4 * INSTANCE_FLOATS);
        let shape: Vec<(&str, u32, u32, bool)> =
            runs.iter().map(|r| (r.shape.as_str(), r.start, r.count, r.glass)).collect();
        assert_eq!(shape, [("post", 0, 1, false), ("slat", 1, 2, false), ("slat", 3, 1, true)]);
    }
}
