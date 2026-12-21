use garasu::GpuContext;
use garasu::scene::math::{self, Mat4, Vec3};
use garasu::scene::protocol::{Instance, Material, MeshData, SceneData};
use garasu::scene::render::Renderer;
use garasu::scene::tess::Shape;

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }

    pub fn point(&mut self, lo: f32, hi: f32) -> Vec3 {
        [self.range(lo, hi), self.range(lo, hi), self.range(lo, hi)]
    }

    pub fn unit(&mut self) -> Vec3 {
        loop {
            let p = self.point(-1.0, 1.0);
            let l = math::dot(p, p);
            if l > 1e-4 && l <= 1.0 {
                return math::normalize(p);
            }
        }
    }
}

pub fn renderer(gpu: &GpuContext) -> Renderer {
    Renderer::new(&gpu.device, wgpu::TextureFormat::Rgba8Unorm)
}

pub fn mesh(tris: &[[Vec3; 3]]) -> MeshData {
    let mut vertices = Vec::new();
    for t in tris {
        let n = math::normalize(math::cross(math::sub(t[1], t[0]), math::sub(t[2], t[0])));
        for p in t {
            vertices.extend_from_slice(&[p[0], p[1], p[2], n[0], n[1], n[2], 0.7, 0.6, 0.5, 0.0, 0.5]);
        }
    }
    MeshData { vertices, lines: Vec::new(), casts: true, glass: false, surface: Vec::new() }
}

pub fn material(base: Vec3, glass: bool) -> Material {
    Material { base, metallic: 0.0, roughness: 0.5, pattern: 0.0, scale: 1.0, glass, casts: true }
}

pub fn placed(at: Vec3, turn: f32, scale: Vec3) -> Mat4 {
    let (s, c) = turn.sin_cos();
    [
        c * scale[0], 0.0, -s * scale[0], 0.0,
        0.0, scale[1], 0.0, 0.0,
        s * scale[2], 0.0, c * scale[2], 0.0,
        at[0], at[1], at[2], 1.0,
    ]
}

pub fn records(instances: Vec<(String, Instance)>) -> SceneData {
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

pub fn instance(shape: &str, material: &str, transform: Mat4) -> Instance {
    Instance { shape: shape.into(), material: material.into(), transform }
}

/// A casa-praia-scale stage: 285 boxes (every ninth glass), a 500 m
/// ground, 40 rounded chairs and 12 cushions.
pub fn casa(gpu: &GpuContext) -> Renderer {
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
