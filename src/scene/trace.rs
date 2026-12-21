use wgpu::util::DeviceExt;

use super::bvh::Bvh;
use super::tlas::{Inst, Tlas};
use super::math::Vec3;

pub const MISS: u32 = u32::MAX;
const GROUP: u32 = 64;
const MAX_GROUPS: u32 = 65535;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Ray {
    pub origin: Vec3,
    pub tmin: f32,
    pub dir: Vec3,
    pub tmax: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Hit {
    pub t: f32,
    pub id: u32,
    pub u: f32,
    pub v: f32,
}

impl Hit {
    #[must_use]
    pub fn missed(&self) -> bool {
        self.id == MISS
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Query {
    Closest,
    Any,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    count: u32,
    nodes: u32,
    any: u32,
    stride: u32,
}

/// A stage's BVH in storage buffers: nodes, triangles, shading and
/// materials, in binding order.
pub struct GpuStage {
    pub bvh: Bvh,
    pub nodes: wgpu::Buffer,
    pub triangles: wgpu::Buffer,
    pub shading: wgpu::Buffer,
    pub materials: wgpu::Buffer,
    pub insts: wgpu::Buffer,
    pub instances: usize,
    pub top: u32,
}

pub const TRACE_WGSL: &str = concat!(include_str!("bvh.wgsl"), include_str!("trace.wgsl"));
pub(crate) const READ: wgpu::BufferBindingType = wgpu::BufferBindingType::Storage { read_only: true };
pub(crate) const WRITE: wgpu::BufferBindingType = wgpu::BufferBindingType::Storage { read_only: false };

/// A compute pipeline over one bind group of buffers, each at its
/// binding with its type.
pub(crate) fn kernel(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    entry_point: &str,
    entries: &[(u32, wgpu::BufferBindingType)],
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let entries: Vec<wgpu::BindGroupLayoutEntry> = entries
        .iter()
        .map(|&(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        })
        .collect();
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    (pipeline, layout)
}

pub(crate) fn storage(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let padded = [0u8; 64];
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: if bytes.is_empty() { &padded } else { bytes },
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    })
}

pub(crate) fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

const NO_INST: Inst = Inst { fwd: [[0.0; 4]; 3], inv: [[0.0; 4]; 3], root: 0, material: 0, nodes: 0, pad: 0 };

impl GpuStage {
    #[must_use]
    pub fn new(device: &wgpu::Device, bvh: Bvh) -> GpuStage {
        GpuStage::placed(device, bvh, &[], None)
    }

    /// A two-level stage: the top tree's nodes first, then each shape's.
    #[must_use]
    pub fn instanced(device: &wgpu::Device, tlas: Tlas) -> GpuStage {
        GpuStage::placed(device, tlas.bvh, &tlas.insts, Some(tlas.top))
    }

    fn placed(device: &wgpu::Device, bvh: Bvh, insts: &[Inst], top: Option<usize>) -> GpuStage {
        let [nodes, triangles, shading, materials] = bvh.bytes();
        GpuStage {
            nodes: storage(device, "garasu_trace_nodes", nodes),
            triangles: storage(device, "garasu_trace_triangles", triangles),
            shading: storage(device, "garasu_trace_shading", shading),
            materials: storage(device, "garasu_trace_materials", materials),
            insts: storage(device, "garasu_trace_instances", bytemuck::cast_slice(if insts.is_empty() { &[NO_INST] } else { insts })),
            instances: insts.len(),
            top: top.unwrap_or(bvh.nodes.len()) as u32,
            bvh,
        }
    }
}

/// Rays and their answers held on the device for one dispatch.
pub struct Batch {
    count: u32,
    _rays: wgpu::Buffer,
    hits: wgpu::Buffer,
    readback: wgpu::Buffer,
    _params: wgpu::Buffer,
    group: wgpu::BindGroup,
    groups: (u32, u32),
}

/// The traversal kernel: closest-hit and any-hit ray queries over a
/// stage's BVH, one invocation per ray, a stack per invocation.
pub struct Tracer {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl Tracer {
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Tracer {
        let (pipeline, layout) = kernel(device, "garasu_trace", TRACE_WGSL, "cs_trace", &[
            (0, READ),
            (1, READ),
            (3, READ),
            (4, READ),
            (5, WRITE),
            (6, wgpu::BufferBindingType::Uniform),
        ]);
        Tracer { pipeline, layout }
    }

    #[must_use]
    pub fn batch(&self, device: &wgpu::Device, stage: &GpuStage, rays: &[Ray], query: Query) -> Batch {
        let count = rays.len() as u32;
        let total = count.div_ceil(GROUP).max(1);
        let groups = (total.min(MAX_GROUPS), total.div_ceil(MAX_GROUPS));
        let params = Params {
            count,
            nodes: stage.bvh.nodes.len() as u32,
            any: u32::from(query == Query::Any),
            stride: groups.0 * GROUP,
        };
        let hit_bytes = (u64::from(count).max(1)) * std::mem::size_of::<Hit>() as u64;
        let rays = storage(device, "garasu_trace_rays", bytemuck::cast_slice(rays));
        let hits = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("garasu_trace_hits"),
            size: hit_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("garasu_trace_readback"),
            size: hit_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("garasu_trace_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("garasu_trace_group"),
            layout: &self.layout,
            entries: &[
                bind(0, &stage.nodes),
                bind(1, &stage.triangles),
                bind(3, &stage.materials),
                bind(4, &rays),
                bind(5, &hits),
                bind(6, &params),
            ],
        });
        Batch { count, _rays: rays, hits, readback, _params: params, group, groups }
    }

    /// Run a batch and wait for the device to finish it.
    pub fn dispatch(&self, device: &wgpu::Device, queue: &wgpu::Queue, batch: &Batch) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("garasu_trace_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("garasu_trace_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &batch.group, &[]);
            pass.dispatch_workgroups(batch.groups.0, batch.groups.1, 1);
        }
        queue.submit(std::iter::once(encoder.finish()));
        let _ = device.poll(wgpu::PollType::Wait);
    }

    #[must_use]
    pub fn hits(&self, device: &wgpu::Device, queue: &wgpu::Queue, batch: &Batch) -> Vec<Hit> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("garasu_trace_copy"),
        });
        encoder.copy_buffer_to_buffer(&batch.hits, 0, &batch.readback, 0, batch.readback.size());
        queue.submit(std::iter::once(encoder.finish()));
        let slice = batch.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::Wait);
        if !matches!(rx.recv(), Ok(Ok(()))) {
            return Vec::new();
        }
        let hits: Vec<Hit> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        batch.readback.unmap();
        hits.into_iter().take(batch.count as usize).collect()
    }

    /// Answer every ray against a stage.
    #[must_use]
    pub fn trace(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        stage: &GpuStage,
        rays: &[Ray],
        query: Query,
    ) -> Vec<Hit> {
        let batch = self.batch(device, stage, rays, query);
        self.dispatch(device, queue, &batch);
        self.hits(device, queue, &batch)
    }
}

#[cfg(test)]
mod shader_tests {
    #[test]
    fn the_trace_shader_parses_and_validates() {
        crate::scene::validated(super::TRACE_WGSL);
    }
}
