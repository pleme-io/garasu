use super::math::{Mat4, Vec3};
use super::protocol::{Camera, Light, Look};
use super::sky::EnvMap;
use super::trace::{GpuStage, READ, WRITE, bind, kernel, storage};

pub const PATH_WGSL: &str = concat!(
    include_str!("shade.wgsl"),
    include_str!("bvh.wgsl"),
    include_str!("path.wgsl"),
);
const GROUP: u32 = 8;
pub const GUIDED_FRAMES: u64 = 3;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PathParams {
    pub inv_view_proj: Mat4,
    pub inv_view_proj_end: Mat4,
    pub eye: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_rgb: [f32; 4],
    pub sky: [f32; 4],
    pub ground: [f32; 4],
    pub frame: [u32; 4],
    pub config: [u32; 4],
    pub flags: [u32; 4],
    pub sky_map: [f32; 4],
    pub lens: [f32; 4],
    pub eye_end: [f32; 4],
    pub aim: [f32; 4],
    pub aim_end: [f32; 4],
    pub up: [f32; 4],
    pub lights: [[f32; 4]; 16],
}

/// The scale an exposure value at ISO 100 puts on scene radiance before
/// the tone map: a saturation-based sensor, 1 / (1.2 * 2^EV100).
#[must_use]
pub fn ev100_scale(ev100: Option<f32>) -> f32 {
    ev100.map_or(1.0, |ev| 1.0 / (1.2 * 2f32.powf(ev)))
}

/// An environment map on the device: its texels with the chance a draw
/// lands in each, its sampling CDFs, and the file it was read from.
pub struct SkyBuffers {
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub texels: wgpu::Buffer,
    pub cdf: wgpu::Buffer,
}

impl SkyBuffers {
    #[must_use]
    pub fn new(device: &wgpu::Device, path: String, map: &EnvMap) -> SkyBuffers {
        let (texels, cdf) = map.tables();
        SkyBuffers {
            path,
            width: map.width,
            height: map.height,
            texels: storage(device, "garasu_path_sky_texels", bytemuck::cast_slice(&texels)),
            cdf: storage(device, "garasu_path_sky_cdf", bytemuck::cast_slice(&cdf)),
        }
    }

    /// No map: one black texel no draw lands in.
    #[must_use]
    pub fn black(device: &wgpu::Device) -> SkyBuffers {
        SkyBuffers::new(device, String::new(), &EnvMap { width: 1, height: 1, rgb: vec![[0.0; 3]] })
    }
}

/// What an accumulated image depends on: a change to any of it starts
/// the accumulation again.
#[derive(Clone, Debug, PartialEq)]
pub struct PathKey {
    pub camera: Camera,
    pub size: (u32, u32),
    pub stage: usize,
    pub sun_dir: Vec3,
    pub sun_rgb: Vec3,
    pub sky_rgb: Vec3,
    pub ground_rgb: Vec3,
    pub lights: Vec<Light>,
    pub bounces: u32,
    pub roulette: u32,
    pub seed: u32,
    pub sun_radius: f32,
    pub ior: f32,
    pub glass_shadows: bool,
    pub clamp: f32,
    pub sky: String,
    pub bsdf: String,
    pub instancing: String,
    pub sky_map: String,
    pub sky_rotation: f32,
    pub sky_strength: f32,
}

impl PathKey {
    #[must_use]
    pub fn new(look: &Look, camera: &Camera, size: (u32, u32), stage: usize) -> PathKey {
        PathKey {
            camera: camera.clone(),
            size,
            stage,
            sun_dir: look.sun_dir,
            sun_rgb: look.sun_rgb,
            sky_rgb: look.sky_rgb,
            ground_rgb: look.ground_rgb,
            lights: look.lights.clone(),
            bounces: look.path_bounces,
            roulette: look.path_roulette,
            seed: look.path_seed,
            sun_radius: look.path_sun_radius,
            ior: look.path_ior,
            glass_shadows: look.path_glass_shadows,
            clamp: look.path_clamp,
            sky: look.path_sky.clone(),
            bsdf: look.path_bsdf.clone(),
            instancing: look.path_instancing.clone(),
            sky_map: look.path_sky_map.clone(),
            sky_rotation: look.path_sky_rotation,
            sky_strength: look.path_sky_strength,
        }
    }
}

pub const UNIFORM_SKY: u32 = 1;
pub const LAMBERT: u32 = 2;
pub const MAP: u32 = 4;
pub const TLAS: u32 = 8;

/// The variant bits of a look: which sky lights the stage and which
/// BSDF its surfaces scatter by.
#[must_use]
pub fn variants(look: &Look) -> u32 {
    let mut bits = 0;
    if look.path_sky == "uniform" {
        bits |= UNIFORM_SKY;
    }
    if look.path_bsdf == "lambert" {
        bits |= LAMBERT;
    }
    if look.path_sky == "map" {
        bits |= MAP;
    }
    if look.path_instancing == "tlas" {
        bits |= TLAS;
    }
    bits
}

/// The sun as a cone: the cosine of its angular radius and its solid
/// angle; a radius of zero is a direction.
#[must_use]
pub fn sun_cone(radius_deg: f32) -> (f32, f32) {
    let r = f64::from(radius_deg.max(0.0)).to_radians();
    if r <= 0.0 {
        return (1.0, 0.0);
    }
    let one_minus = 2.0 * (r / 2.0).sin().powi(2);
    ((1.0 - one_minus) as f32, (2.0 * std::f64::consts::PI * one_minus) as f32)
}

/// The accumulation: a float sum and a sample count per pixel, added to
/// a frame at a time while its key stands, then the first hit's albedo
/// and normal summed the same way, a frame of each after the radiance.
pub struct Accumulation {
    pub buffer: wgpu::Buffer,
    pub key: Option<PathKey>,
    pub samples: u32,
    pub size: (u32, u32),
    params: wgpu::Buffer,
}

/// The progressive path tracer: one compute kernel over a stage, and a
/// display pass that grades the mean through the raster's tone map.
pub struct PathTracer {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    pub display: wgpu::RenderPipeline,
    pub display_layout: wgpu::BindGroupLayout,
}

impl PathTracer {
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        source: &str,
        display: wgpu::RenderPipeline,
        display_layout: wgpu::BindGroupLayout,
    ) -> PathTracer {
        let (pipeline, layout) = kernel(device, "garasu_path", source, "cs_path", &[
            (0, READ),
            (1, READ),
            (2, READ),
            (3, READ),
            (4, WRITE),
            (5, wgpu::BufferBindingType::Uniform),
            (6, READ),
            (7, READ),
            (8, READ),
        ]);
        PathTracer { pipeline, layout, display, display_layout }
    }

    #[must_use]
    pub fn accumulation(&self, device: &wgpu::Device, size: (u32, u32)) -> Accumulation {
        let pixels = u64::from(size.0.max(1)) * u64::from(size.1.max(1));
        Accumulation {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("garasu_path_accumulation"),
                size: pixels * 16 * GUIDED_FRAMES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("garasu_path_params"),
                size: std::mem::size_of::<PathParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            key: None,
            samples: 0,
            size,
        }
    }

    /// Add `params.frame[3]` samples per pixel to the accumulation, or
    /// write them over it when `params.flags[0]` is set.
    pub fn dispatch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        stage: &GpuStage,
        acc: &Accumulation,
        sky: &SkyBuffers,
        params: &PathParams,
    ) {
        queue.write_buffer(&acc.params, 0, bytemuck::bytes_of(params));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("garasu_path_group"),
            layout: &self.layout,
            entries: &[
                bind(0, &stage.nodes),
                bind(1, &stage.triangles),
                bind(2, &stage.shading),
                bind(3, &stage.materials),
                bind(4, &acc.buffer),
                bind(5, &acc.params),
                bind(6, &sky.texels),
                bind(7, &sky.cdf),
                bind(8, &stage.insts),
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("garasu_path_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("garasu_path_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(acc.size.0.div_ceil(GROUP), acc.size.1.div_ceil(GROUP), 1);
        }
        queue.submit(std::iter::once(encoder.finish()));
    }

    #[must_use]
    pub fn display_group(&self, device: &wgpu::Device, acc: &Accumulation) -> wgpu::BindGroup {
        self.display_of(device, &acc.buffer)
    }

    /// The display reading sums and counts from any buffer of them.
    #[must_use]
    pub fn display_of(&self, device: &wgpu::Device, buffer: &wgpu::Buffer) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("garasu_path_display_group"),
            layout: &self.display_layout,
            entries: &[bind(1, buffer)],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_path_shader_parses_and_validates() {
        crate::scene::validated(PATH_WGSL);
    }

    #[test]
    fn the_sun_cone_holds_its_solid_angle() {
        assert_eq!(sun_cone(0.0), (1.0, 0.0));
        let (cos, omega) = sun_cone(0.27);
        let expect = 2.0 * std::f64::consts::PI * (1.0 - 0.27f64.to_radians().cos());
        assert!((f64::from(omega) - expect).abs() < 1e-11, "{omega} {expect}");
        assert!(cos < 1.0 && cos > 0.9999);
    }

    #[test]
    fn params_are_whole_vec4s() {
        assert_eq!(std::mem::size_of::<PathParams>() % 16, 0);
        assert_eq!(std::mem::size_of::<PathParams>(), 64 * 2 + 16 * 14 + 256);
        assert_eq!(ev100_scale(None), 1.0);
        assert!((ev100_scale(Some(0.0)) - 1.0 / 1.2).abs() < 1e-7);
        assert!((ev100_scale(Some(15.0)) * 1.2 * 32768.0 - 1.0).abs() < 1e-5);
    }
}
