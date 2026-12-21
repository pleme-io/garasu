use super::path::Accumulation;
use super::trace::{READ, WRITE, bind, kernel};

pub const BLOOM_WGSL: &str = include_str!("bloom.wgsl");
pub const MAX_SIGMA: f32 = 32.0;
const GROUP: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BloomParams {
    pub size: [u32; 4],
    pub glow: [f32; 4],
}

impl BloomParams {
    /// The glow a look asks for over a frame: the share of the light above
    /// the threshold that spreads, and a Gaussian of `radius` times the
    /// frame's height as its deviation, cut at three deviations.
    #[must_use]
    pub fn new(size: (u32, u32), strength: f32, threshold: f32, radius: f32) -> BloomParams {
        let sigma = (radius * size.1 as f32).clamp(0.5, MAX_SIGMA);
        BloomParams {
            size: [size.0, size.1, (3.0 * sigma).ceil() as u32, 0],
            glow: [strength, threshold, sigma, 0.0],
        }
    }
}

/// The glow of light past a threshold: what leaves each bright pixel is
/// spread by a normalized kernel, so the frame keeps its energy.
pub struct Bloom {
    kernels: [(wgpu::ComputePipeline, wgpu::BindGroupLayout); 3],
    buffers: [wgpu::Buffer; 3],
    params: wgpu::Buffer,
    pub size: (u32, u32),
}

const ENTRIES: [(u32, wgpu::BufferBindingType); 5] =
    [(0, READ), (1, WRITE), (2, WRITE), (3, WRITE), (4, wgpu::BufferBindingType::Uniform)];

impl Bloom {
    #[must_use]
    pub fn new(device: &wgpu::Device, size: (u32, u32)) -> Bloom {
        let kernels = ["cs_excess", "cs_blur_x", "cs_blur_y"].map(|entry| kernel(device, "garasu_bloom", BLOOM_WGSL, entry, &ENTRIES));
        let pixels = u64::from(size.0.max(1)) * u64::from(size.1.max(1));
        let buffer = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: pixels * 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        Bloom {
            kernels,
            buffers: [buffer("garasu_bloom_excess"), buffer("garasu_bloom_half"), buffer("garasu_bloom_film")],
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("garasu_bloom_params"),
                size: std::mem::size_of::<BloomParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            size,
        }
    }

    /// The film: per pixel, the mean less what left it plus what the glow
    /// brought, with a count of one.
    #[must_use]
    pub fn film(&self) -> &wgpu::Buffer {
        &self.buffers[2]
    }

    pub fn run(&self, device: &wgpu::Device, queue: &wgpu::Queue, acc: &Accumulation, params: &BloomParams) {
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(params));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("garasu_bloom_encoder"),
        });
        for (pipeline, layout) in &self.kernels {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("garasu_bloom_group"),
                layout,
                entries: &[
                    bind(0, &acc.buffer),
                    bind(1, &self.buffers[0]),
                    bind(2, &self.buffers[1]),
                    bind(3, &self.buffers[2]),
                    bind(4, &self.params),
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("garasu_bloom_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(self.size.0.div_ceil(GROUP), self.size.1.div_ceil(GROUP), 1);
        }
        queue.submit(std::iter::once(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bloom_shader_parses_and_validates() {
        crate::scene::validated(BLOOM_WGSL);
    }

    #[test]
    fn the_kernel_is_cut_at_three_deviations_and_bounded() {
        let p = BloomParams::new((960, 600), 0.2, 1.0, 0.01);
        assert_eq!((p.size[2], p.glow[2]), (18, 6.0));
        assert_eq!(BloomParams::new((960, 600), 0.2, 1.0, 1.0).glow[2], MAX_SIGMA);
        assert_eq!(std::mem::size_of::<BloomParams>(), 32);
    }
}
