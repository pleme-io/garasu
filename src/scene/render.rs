use std::collections::BTreeMap;

use wgpu::util::DeviceExt;

use super::bloom::{Bloom, BloomParams};
use super::bvh::{Bvh, MATERIAL_FLOATS, Soup};
use super::denoise::{self, Denoised, Denoiser, Guides};
use super::instances::{self, Instances};
use super::math::{self, Mat4, Vec3};
use super::protocol::{Camera, GPU_FLOATS, IDENTITY, Look, MAX_LIGHTS, MeshData, SceneData, film_row};
use super::shadow::{self, CASCADES, Cascade};
use super::path::{self as path_trace, Accumulation, PathKey, PathParams, PathTracer, SkyBuffers};
use super::sky;
use super::tlas::{OWN, Placement, Tlas};
use super::trace::{GpuStage, Hit, Query, Ray, Tracer};
pub use super::shadow::SHADOW_SIDE;

pub const SCENE_WGSL: &str = concat!(include_str!("shade.wgsl"), include_str!("scene.wgsl"));
pub const SAMPLES: u32 = 4;
pub const PATH: &str = "path";
pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const EDGE_PULL: f32 = 0.004;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: Mat4,
    light_vp: [Mat4; CASCADES],
    inv_view_proj: Mat4,
    vecs: [[f32; 4]; 17],
    lights: [[f32; 4]; MAX_LIGHTS * 2],
}

struct GpuMesh {
    tris: Option<(wgpu::Buffer, u32)>,
    lines: Option<(wgpu::Buffer, u32)>,
    casts: bool,
    glass: bool,
    lo: Vec3,
    hi: Vec3,
    base: MeshData,
    pose: Option<Mat4>,
}

pub struct Target {
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    ao_depth: wgpu::TextureView,
    group: wgpu::BindGroup,
    pub width: u32,
    pub height: u32,
}

pub struct Renderer {
    format: wgpu::TextureFormat,
    globals: wgpu::Buffer,
    main_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_group: wgpu::BindGroup,
    shadow_view: wgpu::TextureView,
    cascade_views: Vec<wgpu::TextureView>,
    cascade_bufs: Vec<wgpu::Buffer>,
    cascade_groups: Vec<wgpu::BindGroup>,
    mesh_pipe: wgpu::RenderPipeline,
    line_pipe: wgpu::RenderPipeline,
    glass_pipe: wgpu::RenderPipeline,
    bg_pipe: wgpu::RenderPipeline,
    shadow_pipe: wgpu::RenderPipeline,
    depth_pipe: wgpu::RenderPipeline,
    meshes: BTreeMap<String, GpuMesh>,
    pub instances: Instances,
    inst: InstPipes,
    pub look: Look,
    pub camera: Camera,
    shadow_dirty: bool,
    cascades: Vec<Cascade>,
    started: std::time::Instant,
    stage: Option<GpuStage>,
    tlas: Option<GpuStage>,
    stage_builds: usize,
    tracer: Option<Tracer>,
    path: Option<PathTracer>,
    path_source: Option<String>,
    accumulation: Option<Accumulation>,
    other_size: Option<Accumulation>,
    sky: Option<SkyBuffers>,
    black_sky: Option<SkyBuffers>,
    bloom: Option<Bloom>,
    denoiser: Option<Denoiser>,
    denoise_film: Option<DenoiseFilm>,
    denoised: Denoised,
}

struct DenoiseFilm {
    buffer: wgpu::Buffer,
    size: (u32, u32),
    at: Option<(Option<PathKey>, u32)>,
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    (width, height): (u32, u32),
    samples: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor::default())
}

const MESH_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2, 4 => Float32x2
];
const LINE_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];

fn mesh_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: (GPU_FLOATS * 4) as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &MESH_ATTRS,
    }
}

struct InstPipes {
    mesh: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    depth: wgpu::RenderPipeline,
}

struct PipeSpec<'a> {
    label: &'a str,
    layout: &'a wgpu::PipelineLayout,
    vs: &'a str,
    fs: Option<&'a str>,
    buffers: &'a [wgpu::VertexBufferLayout<'a>],
    topology: wgpu::PrimitiveTopology,
    depth: Option<(wgpu::CompareFunction, bool, wgpu::DepthBiasState)>,
    samples: u32,
    color: Option<(wgpu::TextureFormat, Option<wgpu::BlendState>)>,
}

fn pipeline(device: &wgpu::Device, module: &wgpu::ShaderModule, s: &PipeSpec) -> wgpu::RenderPipeline {
    let targets = [s.color.map(|(format, blend)| wgpu::ColorTargetState {
        format,
        blend,
        write_mask: wgpu::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(s.label),
        layout: Some(s.layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(s.vs),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: s.buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: s.topology,
            ..wgpu::PrimitiveState::default()
        },
        depth_stencil: s.depth.map(|(compare, write, bias)| wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: write,
            depth_compare: compare,
            stencil: wgpu::StencilState::default(),
            bias,
        }),
        multisample: wgpu::MultisampleState {
            count: s.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: s.fs.map(|fs| wgpu::FragmentState {
            module,
            entry_point: Some(fs),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: if s.color.is_some() { &targets } else { &[] },
        }),
        multiview: None,
        cache: None,
    })
}

fn padded(n: f32, v: [f32; 3]) -> [f32; 4] {
    [v[0], v[1], v[2], n]
}

fn lamps(look: &Look) -> [[f32; 4]; MAX_LIGHTS * 2] {
    let mut lights = [[0.0f32; 4]; MAX_LIGHTS * 2];
    for (i, l) in look.lights.iter().take(MAX_LIGHTS).enumerate() {
        lights[i * 2] = [l.at[0], l.at[1], l.at[2], l.range.max(0.01)];
        lights[i * 2 + 1] = [l.rgb[0] * l.power, l.rgb[1] * l.power, l.rgb[2] * l.power, 0.0];
    }
    lights
}

impl Renderer {
    #[must_use]
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("garasu_scene_shader"),
            source: wgpu::ShaderSource::Wgsl(SCENE_WGSL.into()),
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("garasu_scene_globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("garasu_scene_uniform_layout"),
            entries: &[uniform_entry],
        });
        let main_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("garasu_scene_main_layout"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("garasu_scene_shadow"),
            size: wgpu::Extent3d {
                width: SHADOW_SIDE,
                height: SHADOW_SIDE,
                depth_or_array_layers: CASCADES as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..wgpu::TextureViewDescriptor::default()
        });
        let cascade_views: Vec<wgpu::TextureView> = (0..CASCADES as u32)
            .map(|layer| {
                shadow_tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..wgpu::TextureViewDescriptor::default()
                })
            })
            .collect();
        let cascade_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("garasu_scene_cascade_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                visibility: wgpu::ShaderStages::VERTEX,
                ..uniform_entry
            }],
        });
        let cascade_bufs: Vec<wgpu::Buffer> = (0..CASCADES)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("garasu_scene_cascade"),
                    size: std::mem::size_of::<Mat4>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let cascade_groups = cascade_bufs
            .iter()
            .map(|buf| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("garasu_scene_cascade_group"),
                    layout: &cascade_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    }],
                })
            })
            .collect();
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("garasu_scene_shadow_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..wgpu::SamplerDescriptor::default()
        });
        let uniform_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("garasu_scene_uniform_group"),
            layout: &uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            }],
        });
        let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("garasu_scene_main_pl"),
            bind_group_layouts: &[&main_layout],
            push_constant_ranges: &[],
        });
        let uniform_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("garasu_scene_uniform_pl"),
            bind_group_layouts: &[&uniform_layout],
            push_constant_ranges: &[],
        });
        let caster_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("garasu_scene_caster_pl"),
            bind_group_layouts: &[&uniform_layout, &cascade_layout],
            push_constant_ranges: &[],
        });
        let none = wgpu::DepthBiasState::default();
        let tris = wgpu::PrimitiveTopology::TriangleList;
        let mesh_pipe = pipeline(device, &module, &PipeSpec {
            label: "garasu_scene_mesh",
            layout: &main_pl,
            vs: "vs_mesh",
            fs: Some("fs_mesh"),
            buffers: &[mesh_layout()],
            topology: tris,
            depth: Some((wgpu::CompareFunction::Greater, true, none)),
            samples: SAMPLES,
            color: Some((format, None)),
        });
        let line_pipe = pipeline(device, &module, &PipeSpec {
            label: "garasu_scene_line",
            layout: &main_pl,
            vs: "vs_line",
            fs: Some("fs_line"),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &LINE_ATTRS,
            }],
            topology: wgpu::PrimitiveTopology::LineList,
            depth: Some((wgpu::CompareFunction::GreaterEqual, false, none)),
            samples: SAMPLES,
            color: Some((format, Some(wgpu::BlendState::ALPHA_BLENDING))),
        });
        let glass_pipe = pipeline(device, &module, &PipeSpec {
            label: "garasu_scene_glass",
            layout: &main_pl,
            vs: "vs_mesh",
            fs: Some("fs_glass"),
            buffers: &[mesh_layout()],
            topology: tris,
            depth: Some((wgpu::CompareFunction::Greater, false, none)),
            samples: SAMPLES,
            color: Some((format, Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING))),
        });
        let bg_pipe = pipeline(device, &module, &PipeSpec {
            label: "garasu_scene_background",
            layout: &main_pl,
            vs: "vs_bg",
            fs: Some("fs_bg"),
            buffers: &[],
            topology: tris,
            depth: Some((wgpu::CompareFunction::Always, false, none)),
            samples: SAMPLES,
            color: Some((format, None)),
        });
        let shadow_pipe = pipeline(device, &module, &PipeSpec {
            label: "garasu_scene_shadow",
            layout: &caster_pl,
            vs: "vs_shadow",
            fs: None,
            buffers: &[mesh_layout()],
            topology: tris,
            depth: Some((
                wgpu::CompareFunction::Less,
                true,
                wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            )),
            samples: 1,
            color: None,
        });
        let depth_pipe = pipeline(device, &module, &PipeSpec {
            label: "garasu_scene_pick_depth",
            layout: &uniform_pl,
            vs: "vs_depth",
            fs: None,
            buffers: &[mesh_layout()],
            topology: tris,
            depth: Some((wgpu::CompareFunction::Greater, true, none)),
            samples: 1,
            color: None,
        });
        let inst_layouts = instances::layouts();
        let with = |base: &PipeSpec, vs: &'static str| {
            pipeline(device, &module, &PipeSpec {
                vs,
                buffers: &inst_layouts,
                ..*base
            })
        };
        let inst = InstPipes {
            mesh: with(&PipeSpec {
                label: "garasu_scene_inst",
                layout: &main_pl,
                vs: "",
                fs: Some("fs_mesh"),
                buffers: &[],
                topology: tris,
                depth: Some((wgpu::CompareFunction::Greater, true, none)),
                samples: SAMPLES,
                color: Some((format, None)),
            }, "vs_inst"),
            glass: with(&PipeSpec {
                label: "garasu_scene_inst_glass",
                layout: &main_pl,
                vs: "",
                fs: Some("fs_glass"),
                buffers: &[],
                topology: tris,
                depth: Some((wgpu::CompareFunction::Greater, false, none)),
                samples: SAMPLES,
                color: Some((format, Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING))),
            }, "vs_inst"),
            shadow: with(&PipeSpec {
                label: "garasu_scene_inst_shadow",
                layout: &caster_pl,
                vs: "",
                fs: None,
                buffers: &[],
                topology: tris,
                depth: Some((
                    wgpu::CompareFunction::Less,
                    true,
                    wgpu::DepthBiasState {
                        constant: 2,
                        slope_scale: 2.0,
                        clamp: 0.0,
                    },
                )),
                samples: 1,
                color: None,
            }, "vs_inst_shadow"),
            depth: with(&PipeSpec {
                label: "garasu_scene_inst_depth",
                layout: &uniform_pl,
                vs: "",
                fs: None,
                buffers: &[],
                topology: tris,
                depth: Some((wgpu::CompareFunction::Greater, true, none)),
                samples: 1,
                color: None,
            }, "vs_inst_depth"),
        };
        Renderer {
            format,
            globals,
            main_layout,
            sampler,
            uniform_group,
            shadow_view,
            cascade_views,
            cascade_bufs,
            cascade_groups,
            mesh_pipe,
            line_pipe,
            glass_pipe,
            bg_pipe,
            shadow_pipe,
            depth_pipe,
            meshes: BTreeMap::new(),
            instances: Instances::default(),
            inst,
            look: Look::default(),
            camera: Camera::default(),
            shadow_dirty: true,
            cascades: Vec::new(),
            started: std::time::Instant::now(),
            stage: None,
            tlas: None,
            stage_builds: 0,
            tracer: None,
            path: None,
            path_source: None,
            sky: None,
            black_sky: None,
            bloom: None,
            denoiser: None,
            denoise_film: None,
            denoised: Denoised::Off,
            accumulation: None,
            other_size: None,
        }
    }

    #[must_use]
    pub fn target(&self, device: &wgpu::Device, size: (u32, u32)) -> Target {
        let attach = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let ao_depth = view(&texture(
            device,
            "garasu_scene_ao_depth",
            size,
            1,
            DEPTH,
            attach | wgpu::TextureUsages::TEXTURE_BINDING,
        ));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("garasu_scene_main_group"),
            layout: &self.main_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.globals.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&ao_depth),
                },
            ],
        });
        Target {
            color: view(&texture(device, "garasu_scene_msaa", size, SAMPLES, self.format, attach)),
            depth: view(&texture(device, "garasu_scene_depth", size, SAMPLES, DEPTH, attach)),
            ao_depth,
            group,
            width: size.0.max(1),
            height: size.1.max(1),
        }
    }

    pub fn set_mesh(&mut self, device: &wgpu::Device, id: String, mesh: &MeshData) {
        let gpu_vertices = mesh.interleaved();
        let tri_count = (gpu_vertices.len() / GPU_FLOATS) as u32;
        let line_count = (mesh.lines.len() / 3) as u32;
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for v in gpu_vertices.chunks_exact(GPU_FLOATS) {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        let buffer = |label: &str, data: &[f32], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage,
            })
        };
        let vertex = wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST;
        let gpu = GpuMesh {
            tris: (tri_count > 0)
                .then(|| (buffer("garasu_scene_tris", &gpu_vertices, vertex), tri_count)),
            lines: (line_count > 0)
                .then(|| (buffer("garasu_scene_lines", &mesh.lines, vertex), line_count)),
            casts: mesh.casts && !mesh.glass,
            glass: mesh.glass,
            lo,
            hi,
            base: MeshData {
                vertices: gpu_vertices.clone(),
                surface: Vec::new(),
                ..mesh.clone()
            },
            pose: None,
        };
        self.meshes.insert(id, gpu);
        self.shadow_dirty = true;
        self.stage = None;
        self.tlas = None;
    }

    pub fn pose(&mut self, queue: &wgpu::Queue, id: &str, m: &Mat4) -> bool {
        let Some(gpu) = self.meshes.get_mut(id) else {
            let posed = self.instances.pose(id, m);
            self.shadow_dirty |= posed && self.instances.casts(id);
            if posed {
                self.stage = None;
                self.tlas = None;
            }
            return posed;
        };
        gpu.pose = Some(*m);
        self.stage = None;
        self.tlas = None;
        let (vertices, lines) = posed(&gpu.base, m);
        if let Some((buf, _)) = &gpu.tris {
            queue.write_buffer(buf, 0, bytemuck::cast_slice(&vertices));
        }
        if let Some((buf, _)) = &gpu.lines {
            queue.write_buffer(buf, 0, bytemuck::cast_slice(&lines));
        }
        if gpu.casts {
            self.shadow_dirty = true;
        }
        true
    }

    pub fn remove(&mut self, id: &str) {
        self.meshes.remove(id);
        self.instances.remove(id);
        self.shadow_dirty = true;
        self.stage = None;
        self.tlas = None;
    }

    pub fn clear(&mut self) {
        self.meshes.clear();
        self.instances.clear();
        self.shadow_dirty = true;
        self.stage = None;
        self.tlas = None;
    }

    /// Take a scene's records: shapes tessellate here, then materials,
    /// then instances; an instance naming what is not held is refused by
    /// its id and its siblings stand.
    pub fn set_scene(&mut self, device: &wgpu::Device, scene: SceneData) -> Vec<(String, String)> {
        let mut refused = scene.refused;
        for (id, shape) in scene.shapes {
            self.instances.set_shape(device, id, &shape);
        }
        for (id, m) in scene.materials {
            self.instances.set_material(id, m);
        }
        for (id, i) in scene.instances {
            if let Err(why) = self.instances.set_instance(id.clone(), i) {
                refused.push((id, why));
            }
        }
        self.shadow_dirty = true;
        self.stage = None;
        self.tlas = None;
        refused
    }

    /// The stage's triangles in world space: every mesh as posed, in id
    /// order, then every instance.
    #[must_use]
    pub fn soup(&self) -> Soup {
        let mut soup = self.mesh_soup();
        self.instances.soup(&mut soup);
        soup
    }

    fn mesh_soup(&self) -> Soup {
        let mut soup = Soup::default();
        for m in self.meshes.values() {
            let posed_vertices;
            let vertices = match &m.pose {
                Some(t) => {
                    posed_vertices = posed(&m.base, t).0;
                    &posed_vertices
                }
                None => &m.base.vertices,
            };
            for tri in vertices.chunks_exact(GPU_FLOATS * 3) {
                let v = |k: usize| &tri[k * GPU_FLOATS..(k + 1) * GPU_FLOATS];
                let mut record = [0.0; MATERIAL_FLOATS];
                record[..7].copy_from_slice(&v(0)[6..13]);
                record[7] = f32::from(u8::from(m.glass));
                let material = soup.material(record);
                let at = |k: usize| [v(k)[0], v(k)[1], v(k)[2]];
                let nrm = |k: usize| [v(k)[3], v(k)[4], v(k)[5]];
                soup.push([at(0), at(1), at(2)], [nrm(0), nrm(1), nrm(2)], material);
            }
        }
        soup
    }

    /// The stage's BVH on the device, built once per stage change.
    pub fn stage(&mut self, device: &wgpu::Device) -> &GpuStage {
        if self.stage.is_none() {
            let bvh = Bvh::build(&self.soup());
            self.stage = Some(GpuStage::new(device, bvh));
            self.stage_builds += 1;
        }
        self.stage.as_ref().expect("a stage was just built")
    }

    /// The two-level stage: each shape's tree once, every instance a
    /// transform over it, the meshes one tree placed where they stand.
    pub fn tlas_stage(&mut self, device: &wgpu::Device) -> &GpuStage {
        if self.tlas.is_none() {
            let mut soup = self.mesh_soup();
            let world = Bvh::build(&soup);
            let (mut blases, placed) = self.instances.instanced(&mut soup);
            let mut placements: Vec<Placement> =
                placed.into_iter().map(|(blas, transform, material)| Placement { blas, transform, material }).collect();
            placements.push(Placement { blas: blases.len(), transform: IDENTITY, material: OWN });
            blases.push(world);
            let tlas = Tlas::build(&blases, &placements, soup.materials.clone());
            self.tlas = Some(GpuStage::instanced(device, tlas));
            self.stage_builds += 1;
        }
        self.tlas.as_ref().expect("a stage was just built")
    }

    #[must_use]
    pub fn stage_builds(&self) -> usize {
        self.stage_builds
    }

    /// Answer rays against the stage on the device.
    pub fn trace(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, rays: &[Ray], query: Query) -> Vec<Hit> {
        self.stage(device);
        let tracer = self.tracer.get_or_insert_with(|| Tracer::new(device));
        let stage = self.stage.as_ref().expect("a stage was just built");
        tracer.trace(device, queue, stage, rays, query)
    }

    pub fn set_look(&mut self, look: Look) {
        if look.path_instancing != self.look.path_instancing {
            self.tlas = None;
        }
        if look.sun_dir != self.look.sun_dir || look.shadows != self.look.shadows {
            self.shadow_dirty = true;
        }
        self.look = look;
    }

    fn casters(&self) -> Option<(Vec3, Vec3)> {
        let meshes = self.meshes
            .values()
            .filter(|m| m.casts && m.tris.is_some())
            .fold(None, |acc: Option<(Vec3, Vec3)>, m| {
                Some(match acc {
                    None => (m.lo, m.hi),
                    Some((lo, hi)) => (
                        [lo[0].min(m.lo[0]), lo[1].min(m.lo[1]), lo[2].min(m.lo[2])],
                        [hi[0].max(m.hi[0]), hi[1].max(m.hi[1]), hi[2].max(m.hi[2])],
                    ),
                })
            });
        match (meshes, self.instances.casters()) {
            (Some((a, b)), Some((c, d))) => Some((
                std::array::from_fn(|k| a[k].min(c[k])),
                std::array::from_fn(|k| b[k].max(d[k])),
            )),
            (one, other) => one.or(other),
        }
    }

    #[must_use]
    pub fn fit_cascades(&self, aspect: f32) -> Vec<Cascade> {
        shadow::fit(&self.camera, &self.look, aspect, self.casters())
    }

    #[must_use]
    pub fn cascades(&self) -> &[Cascade] {
        &self.cascades
    }

    #[must_use]
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        camera_view_proj(&self.camera, aspect)
    }

    #[must_use]
    pub fn animating(&self) -> bool {
        let max = self.look.path_max_samples;
        self.look.animate || (self.look.view == PATH && (max == 0 || self.path_samples() < max))
    }

    /// The samples per pixel the accumulation holds.
    #[must_use]
    pub fn path_samples(&self) -> u32 {
        self.accumulation.as_ref().map_or(0, |a| a.samples)
    }

    fn path_tracer(&self, device: &wgpu::Device) -> PathTracer {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("garasu_path_display_shader"),
            source: wgpu::ShaderSource::Wgsl(SCENE_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("garasu_path_display_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("garasu_path_display_pl"),
            bind_group_layouts: &[&self.main_layout, &layout],
            push_constant_ranges: &[],
        });
        let display = pipeline(device, &module, &PipeSpec {
            label: "garasu_path_display",
            layout: &pl,
            vs: "vs_bg",
            fs: Some("fs_path"),
            buffers: &[],
            topology: wgpu::PrimitiveTopology::TriangleList,
            depth: None,
            samples: 1,
            color: Some((self.format, None)),
        });
        PathTracer::new(device, self.path_source.as_deref().unwrap_or(path_trace::PATH_WGSL), display, layout)
    }

    /// Read the environment map a look names onto the device, once per
    /// file; a file that does not read is refused with its reason.
    pub fn load_sky(&mut self, device: &wgpu::Device, path: &str) -> Result<(), String> {
        if self.sky.as_ref().is_some_and(|s| s.path == path) {
            return Ok(());
        }
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let map = sky::read_hdr(&bytes).map_err(|e| format!("{path}: {e}"))?;
        self.sky = Some(SkyBuffers::new(device, path.to_string(), &map));
        Ok(())
    }

    /// Trace with another kernel source in place of the shipped one, from
    /// the next frame, the accumulation started again; `None` restores it.
    pub fn set_path_source(&mut self, source: Option<String>) {
        self.path_source = source;
        self.path = None;
        self.accumulation = None;
        self.other_size = None;
    }

    /// Path trace `look.path_spp` more samples per pixel into the
    /// accumulation at `size`, `look.path_chunk` a submission, first
    /// starting it again when the camera, the stage or the light has
    /// changed since its last frame; nothing is added past
    /// `look.path_max_samples`. The accumulation of the last other size
    /// is kept, so a capture beside a window's frames goes on adding.
    pub fn accumulate(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, size: (u32, u32)) {
        let size = (size.0.max(1), size.1.max(1));
        let view_proj = self.view_proj(size.0 as f32 / size.1 as f32);
        let end = self.camera.at_end();
        let end_proj = camera_view_proj(&end, size.0 as f32 / size.1 as f32);
        let instanced = self.look.path_instancing == "tlas";
        if instanced {
            self.tlas_stage(device);
        } else {
            self.stage(device);
        }
        if self.path.is_none() {
            self.path = Some(self.path_tracer(device));
        }
        if self.look.path_sky == "map" && self.sky.as_ref().is_none_or(|s| s.path != self.look.path_sky_map) {
            let path = self.look.path_sky_map.clone();
            if let Err(why) = self.load_sky(device, &path) {
                tracing::warn!("garasu-scene: the sky map does not read, so the sky is black: {why}");
                self.sky = None;
            }
        }
        if self.black_sky.is_none() {
            self.black_sky = Some(SkyBuffers::black(device));
        }
        let tracer = self.path.as_ref().expect("a path tracer was just made");
        if self.accumulation.as_ref().is_none_or(|a| a.size != size) {
            if self.other_size.as_ref().is_some_and(|a| a.size == size) {
                std::mem::swap(&mut self.accumulation, &mut self.other_size);
            } else {
                self.other_size = self.accumulation.replace(tracer.accumulation(device, size));
            }
        }
        let acc = self.accumulation.as_mut().expect("an accumulation was just made");
        let k = &self.look;
        let key = PathKey::new(k, &self.camera, size, self.stage_builds);
        let reset = acc.key.as_ref() != Some(&key);
        if reset {
            acc.samples = 0;
            acc.key = Some(key);
        }
        let spp = match k.path_max_samples {
            0 => k.path_spp,
            max => k.path_spp.min(max.saturating_sub(acc.samples)),
        };
        if spp == 0 && !reset {
            return;
        }
        let (sky, strength) = match &self.sky {
            Some(s) if k.path_sky == "map" && s.path == k.path_sky_map => (s, k.path_sky_strength),
            _ => (self.black_sky.as_ref().expect("a black sky was just made"), 0.0),
        };
        let stage = if instanced { &self.tlas } else { &self.stage }.as_ref().expect("a stage was just built");
        let (cos, omega) = path_trace::sun_cone(k.path_sun_radius);
        let mut params = PathParams {
            inv_view_proj: math::inverse(&view_proj).unwrap_or(view_proj),
            inv_view_proj_end: math::inverse(&end_proj).unwrap_or(end_proj),
            eye: padded(k.path_ior.max(1.0001), self.camera.eye),
            sun_dir: padded(cos, math::normalize(k.sun_dir)),
            sun_rgb: padded(omega, k.sun_rgb),
            sky: padded(k.path_clamp, k.sky_rgb),
            ground: padded(0.0, k.ground_rgb),
            frame: [size.0, size.1, acc.samples, spp],
            config: [
                k.path_bounces,
                k.path_roulette,
                k.lights.len().min(MAX_LIGHTS) as u32,
                stage.top,
            ],
            flags: [u32::from(reset), k.path_seed, u32::from(k.path_glass_shadows), path_trace::variants(k)],
            sky_map: [k.path_sky_rotation.to_radians(), strength, sky.width as f32, sky.height as f32],
            lens: [self.camera.lens_radius(), self.camera.focus, self.camera.shutter, 0.0],
            eye_end: padded(0.0, end.eye),
            aim: padded(0.0, self.camera.target),
            aim_end: padded(0.0, end.target),
            up: padded(0.0, math::normalize(self.camera.up)),
            lights: lamps(k),
        };
        let chunk = if k.path_chunk == 0 { spp.max(1) } else { k.path_chunk };
        let mut left = spp;
        loop {
            let n = left.min(chunk);
            params.frame[2] = acc.samples;
            params.frame[3] = n;
            tracer.dispatch(device, queue, stage, acc, sky, &params);
            acc.samples += n;
            params.flags[0] = 0;
            left -= n;
            if left == 0 {
                break;
            }
        }
    }

    /// The accumulation as it stands: per pixel, from the top row, the
    /// sum of its samples' radiance and their count.
    pub fn accumulation(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Vec<[f32; 4]>> {
        let acc = self.accumulation.as_ref()?;
        let mut all = read_back(device, queue, &acc.buffer)?;
        all.truncate(acc.size.0 as usize * acc.size.1 as usize);
        Some(all)
    }

    /// The guides beside the accumulation: per pixel, from the top row, the
    /// first hit's albedo and shading normal summed with their count.
    pub fn guides(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<(Vec<[f32; 4]>, Vec<[f32; 4]>)> {
        let acc = self.accumulation.as_ref()?;
        let all = read_back(device, queue, &acc.buffer)?;
        let n = acc.size.0 as usize * acc.size.1 as usize;
        Some((all[n..2 * n].to_vec(), all[2 * n..3 * n].to_vec()))
    }

    /// What the denoiser did to the last path frame.
    #[must_use]
    pub fn denoised(&self) -> &Denoised {
        &self.denoised
    }

    /// Denoise the accumulation when the look asks, once per sample count:
    /// true when the denoised film holds the frame. A library that does
    /// not load leaves the frame as it was and says so.
    fn run_denoiser(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if !self.look.path_denoise {
            self.denoised = Denoised::Off;
            return false;
        }
        let Some(acc) = self.accumulation.as_ref() else {
            return false;
        };
        let library = denoise::library(&self.look.path_denoise_library);
        if self.denoiser.as_ref().is_none_or(|d| d.library != library) {
            self.denoiser = Some(Denoiser::open(&library));
        }
        let denoiser = self.denoiser.as_ref().expect("a denoiser was just opened");
        if let Some(why) = denoiser.absent() {
            let absent = Denoised::Absent { library, why: why.to_string() };
            if self.denoised != absent {
                tracing::warn!("garasu-scene: the denoiser is absent, so the path frame is shown raw: {why}");
            }
            self.denoised = absent;
            return false;
        }
        let at = Some((acc.key.clone(), acc.samples));
        let fresh = self.denoise_film.as_ref().is_some_and(|f| f.size == acc.size && f.at == at);
        if fresh && matches!(self.denoised, Denoised::Applied { .. }) {
            return true;
        }
        let started = std::time::Instant::now();
        let Some(all) = read_back(device, queue, &acc.buffer) else {
            return false;
        };
        let n = acc.size.0 as usize * acc.size.1 as usize;
        let mean = |frame: &[[f32; 4]]| -> Vec<[f32; 3]> {
            frame
                .iter()
                .map(|p| if p[3] > 0.0 { [p[0] / p[3], p[1] / p[3], p[2] / p[3]] } else { [0.0; 3] })
                .collect()
        };
        let (color, albedo, normal) = (mean(&all[..n]), mean(&all[n..2 * n]), mean(&all[2 * n..3 * n]));
        let out = match denoiser.run(acc.size, &color, &Guides { albedo: &albedo, normal: &normal }) {
            Ok(out) => out,
            Err(why) => {
                tracing::warn!("garasu-scene: the denoiser failed, so the path frame is shown raw: {why}");
                self.denoised = Denoised::Failed { why };
                return false;
            }
        };
        if self.denoise_film.as_ref().is_none_or(|f| f.size != acc.size) {
            self.denoise_film = Some(DenoiseFilm {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("garasu_path_denoised"),
                    size: n as u64 * 16,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                size: acc.size,
                at: None,
            });
        }
        let film: Vec<[f32; 4]> = out.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect();
        let target = self.denoise_film.as_mut().expect("a denoised film was just made");
        queue.write_buffer(&target.buffer, 0, bytemuck::cast_slice(&film));
        target.at = at;
        self.denoised = Denoised::Applied { samples: acc.samples, millis: started.elapsed().as_secs_f64() * 1000.0 };
        true
    }

    /// The denoised film as it stands: per pixel the denoised mean
    /// radiance, count one; `None` when the look does not denoise or the
    /// denoiser is absent.
    pub fn denoised_film(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Vec<[f32; 4]>> {
        if !self.run_denoiser(device, queue) {
            return None;
        }
        read_back(device, queue, &self.denoise_film.as_ref()?.buffer)
    }

    /// Spread the light past the look's threshold over the frame when the
    /// look blooms, from the denoised film when `denoised`; true when the
    /// film holds the glow.
    fn glow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, denoised: bool) -> bool {
        let k = &self.look;
        let Some(acc) = self.accumulation.as_ref().filter(|_| k.bloom > 0.0) else {
            return false;
        };
        if self.bloom.as_ref().is_none_or(|b| b.size != acc.size) {
            self.bloom = Some(Bloom::new(device, acc.size));
        }
        let source = match (&self.denoise_film, denoised) {
            (Some(film), true) => &film.buffer,
            _ => &acc.buffer,
        };
        let params = BloomParams::new(acc.size, k.bloom, k.bloom_threshold, k.bloom_radius);
        self.bloom.as_ref().expect("a bloom was just made").run(device, queue, source, &params);
        true
    }

    /// The film after the glow: per pixel the mean radiance, less what
    /// left it past the threshold, plus what the glow brought, count one.
    pub fn film(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Vec<[f32; 4]>> {
        let denoised = self.run_denoiser(device, queue);
        if !self.glow(device, queue, denoised) {
            return None;
        }
        read_back(device, queue, self.bloom.as_ref()?.film())
    }

    fn render_path(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &Target, out: &wgpu::TextureView) {
        let size = (target.width, target.height);
        self.accumulate(device, queue, size);
        self.write_globals(queue, size.0 as f32 / size.1 as f32, size);
        let denoised = self.run_denoiser(device, queue);
        let glowing = self.glow(device, queue, denoised);
        let (Some(tracer), Some(acc)) = (&self.path, &self.accumulation) else {
            return;
        };
        let group = match (glowing, &self.bloom, denoised, &self.denoise_film) {
            (true, Some(bloom), _, _) => tracer.display_of(device, bloom.film()),
            (_, _, true, Some(film)) => tracer.display_of(device, &film.buffer),
            _ => tracer.display_group(device, acc),
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("garasu_path_display_encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("garasu_path_display_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: out,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&tracer.display);
            pass.set_bind_group(0, &target.group, &[]);
            pass.set_bind_group(1, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(std::iter::once(encoder.finish()));
    }

    fn write_globals(&self, queue: &wgpu::Queue, aspect: f32, size: (u32, u32)) {
        let k = &self.look;
        let view_proj = self.view_proj(aspect);
        let lights = lamps(k);
        let tonemap = if k.tonemap == "agx" { 1.0 } else { 0.0 };
        let mut light_vp = [math::ortho(-1.0, 1.0, -1.0, 1.0, 0.0, 1.0); CASCADES];
        let mut texel = [0.0f32; 4];
        let mut depth = [1.0f32; 4];
        for (i, c) in self.cascades.iter().take(CASCADES).enumerate() {
            light_vp[i] = c.light_vp;
            texel[i] = c.texel;
            depth[i] = c.depth.max(1e-3);
        }
        let output = if k.output == "shadow" { 1.0 } else { 0.0 };
        let film = film_row(&k.film).unwrap_or(([1.0; 3], 1.0, 1.0));
        let globals = Globals {
            view_proj,
            light_vp,
            inv_view_proj: math::inverse(&view_proj).unwrap_or(view_proj),
            lights,
            vecs: [
                padded(1.0, self.camera.eye),
                padded(0.0, math::normalize(k.sun_dir)),
                padded(0.0, k.sun_rgb),
                padded(0.0, k.sky_rgb),
                padded(0.0, k.ground_rgb),
                padded(0.0, k.background_top),
                padded(0.0, k.background_bottom),
                padded(k.edge_alpha, k.edge_rgb),
                [k.exposure * path_trace::ev100_scale(k.exposure_ev100), f32::from(u8::from(k.shadows)), output, EDGE_PULL],
                [tonemap, k.saturation, k.contrast, k.warmth],
                [k.vignette, k.ao_strength, k.ao_radius, self.started.elapsed().as_secs_f32()],
                [
                    size.0 as f32,
                    size.1 as f32,
                    k.lights.len().min(MAX_LIGHTS) as f32,
                    k.sun_disk,
                ],
                [
                    self.cascades.len().min(CASCADES) as f32,
                    k.shadow_normal_offset,
                    k.shadow_bias,
                    k.shadow_slope_bias,
                ],
                texel,
                [depth[0], depth[1], depth[2], depth[3]],
                [film.0[0], film.0[1], film.0[2], film.1],
                [film.2, 0.0, 0.0, f32::from(u8::from(k.film != "none"))],
            ],
        };
        queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
    }

    fn shadow_pass(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, aspect: f32) {
        let cascades = self.fit_cascades(aspect);
        if !self.shadow_dirty && cascades == self.cascades {
            return;
        }
        self.cascades = cascades;
        for (i, layer) in self.cascade_views.iter().enumerate() {
            if let Some(c) = self.cascades.get(i) {
                queue.write_buffer(&self.cascade_bufs[i], 0, bytemuck::bytes_of(&c.light_vp));
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("garasu_scene_shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: layer,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if i >= self.cascades.len() {
                continue;
            }
            pass.set_pipeline(&self.shadow_pipe);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            pass.set_bind_group(1, &self.cascade_groups[i], &[]);
            for m in self.meshes.values().filter(|m| m.casts) {
                if let Some((buf, n)) = &m.tris {
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*n, 0..1);
                }
            }
            pass.set_pipeline(&self.inst.shadow);
            self.instances.draw(&mut pass, |r| r.casts);
        }
        self.shadow_dirty = false;
    }

    /// Draw the scene into `out`, the single-sample texture `target`
    /// resolves into.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &Target,
        out: &wgpu::TextureView,
    ) {
        if self.look.view == PATH {
            self.render_path(device, queue, target, out);
            return;
        }
        self.instances.prepare(device);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("garasu_scene_encoder"),
        });
        let aspect = target.width as f32 / target.height as f32;
        self.shadow_pass(queue, &mut encoder, aspect);
        self.write_globals(queue, aspect, (target.width, target.height));
        if self.look.ao_strength > 0.0 {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("garasu_scene_ao_depth_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.ao_depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.depth_pipe);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            for m in self.meshes.values().filter(|m| !m.glass) {
                if let Some((buf, n)) = &m.tris {
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*n, 0..1);
                }
            }
            pass.set_pipeline(&self.inst.depth);
            self.instances.draw(&mut pass, |r| !r.glass);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("garasu_scene_main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.color,
                    resolve_target: Some(out),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, &target.group, &[]);
            pass.set_pipeline(&self.bg_pipe);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.mesh_pipe);
            for m in self.meshes.values().filter(|m| !m.glass) {
                if let Some((buf, n)) = &m.tris {
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*n, 0..1);
                }
            }
            pass.set_pipeline(&self.inst.mesh);
            self.instances.draw(&mut pass, |r| !r.glass);
            pass.set_pipeline(&self.glass_pipe);
            for m in self.meshes.values().filter(|m| m.glass) {
                if let Some((buf, n)) = &m.tris {
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*n, 0..1);
                }
            }
            pass.set_pipeline(&self.inst.glass);
            self.instances.draw(&mut pass, |r| r.glass);
            if self.look.edge_alpha > 0.0 {
                pass.set_pipeline(&self.line_pipe);
                for m in self.meshes.values() {
                    if let Some((buf, n)) = &m.lines {
                        pass.set_vertex_buffer(0, buf.slice(..));
                        pass.draw(0..*n, 0..1);
                    }
                }
            }
        }
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// The scene depth under pixel (x, y) of a `size` view, and the
    /// world point there; `None` when the ray meets nothing.
    pub fn pick(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: (u32, u32),
        (x, y): (u32, u32),
    ) -> Option<(f32, Vec3)> {
        let (w, h) = (size.0.max(1), size.1.max(1));
        if x >= w || y >= h {
            return None;
        }
        self.instances.prepare(device);
        let aspect = w as f32 / h as f32;
        self.write_globals(queue, aspect, (w, h));
        let depth = texture(
            device,
            "garasu_scene_pick",
            (w, h),
            1,
            DEPTH,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("garasu_scene_pick_readback"),
            size: 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("garasu_scene_pick_encoder"),
        });
        {
            let dv = view(&depth);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("garasu_scene_pick_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.depth_pipe);
            pass.set_bind_group(0, &self.uniform_group, &[]);
            for m in self.meshes.values().filter(|m| !m.glass) {
                if let Some((buf, n)) = &m.tris {
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*n, 0..1);
                }
            }
            pass.set_pipeline(&self.inst.depth);
            self.instances.draw(&mut pass, |r| !r.glass);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &depth,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));
        let bytes = map_read(device, &readback)?;
        let d = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if d <= 0.0 {
            return None;
        }
        let inv = math::inverse(&self.view_proj(aspect))?;
        let ndc_x = 2.0 * (x as f32 + 0.5) / w as f32 - 1.0;
        let ndc_y = 1.0 - 2.0 * (y as f32 + 0.5) / h as f32;
        let p = math::transform(&inv, [ndc_x, ndc_y, d, 1.0]);
        Some((d, [p[0] / p[3], p[1] / p[3], p[2] / p[3]]))
    }

    /// The scene at `size` as RGB8 rows from the top.
    pub fn capture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: (u32, u32),
    ) -> Option<Vec<u8>> {
        let target = self.target(device, size);
        let (w, h) = (target.width, target.height);
        let out = texture(
            device,
            "garasu_scene_capture",
            (w, h),
            1,
            self.format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        self.render(device, queue, &target, &view(&out));
        let row = (w * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("garasu_scene_capture_readback"),
            size: u64::from(row) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("garasu_scene_capture_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));
        let bytes = map_read(device, &readback)?;
        let bgra = matches!(
            self.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = &bytes[y * row as usize + x * 4..][..4];
                if bgra {
                    rgb.extend_from_slice(&[p[2], p[1], p[0]]);
                } else {
                    rgb.extend_from_slice(&p[..3]);
                }
            }
        }
        Some(rgb)
    }
}

fn read_back(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Option<Vec<[f32; 4]>> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("garasu_path_readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("garasu_path_readback_encoder"),
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
    queue.submit(std::iter::once(encoder.finish()));
    let bytes = map_read(device, &readback)?;
    let float = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    Some(bytes.chunks_exact(16).map(|p| std::array::from_fn(|k| float(&p[k * 4..]))).collect())
}

fn camera_view_proj(c: &Camera, aspect: f32) -> Mat4 {
    let proj = math::reversed_infinite(c.fov.clamp(1.0, 170.0), aspect, c.near.max(1e-5));
    math::mul(&proj, &math::look_at(c.eye, c.target, c.up))
}

fn map_read(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Option<Vec<u8>> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::Wait).ok()?;
    rx.recv().ok()?.ok()?;
    let bytes = slice.get_mapped_range().to_vec();
    buffer.unmap();
    Some(bytes)
}

pub fn posed(base: &MeshData, m: &Mat4) -> (Vec<f32>, Vec<f32>) {
    let point = |p: &[f32]| {
        let q = math::transform(m, [p[0], p[1], p[2], 1.0]);
        [q[0], q[1], q[2]]
    };
    let dir = |n: &[f32]| {
        let q = math::transform(m, [n[0], n[1], n[2], 0.0]);
        let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt().max(1e-12);
        [q[0] / l, q[1] / l, q[2] / l]
    };
    let mut vertices = base.vertices.clone();
    for v in vertices.chunks_exact_mut(GPU_FLOATS) {
        let p = point(&v[0..3]);
        let n = dir(&v[3..6]);
        v[0..3].copy_from_slice(&p);
        v[3..6].copy_from_slice(&n);
    }
    let mut lines = base.lines.clone();
    for v in lines.chunks_exact_mut(3) {
        let p = point(v);
        v.copy_from_slice(&p);
    }
    (vertices, lines)
}

#[cfg(test)]
mod pose_tests {
    use super::*;

    #[test]
    fn a_pose_turns_points_and_normals_about_y() {
        let mut vertices = vec![0.0f32; GPU_FLOATS * 3];
        vertices[0] = 1.0;
        vertices[3] = 1.0;
        let base = MeshData {
            vertices,
            lines: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            casts: true,
            glass: false,
            surface: Vec::new(),
        };
        let quarter = [0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let (v, l) = posed(&base, &quarter);
        assert!((v[2] + 1.0).abs() < 1e-6 && v[0].abs() < 1e-6);
        assert!((v[5] + 1.0).abs() < 1e-6);
        assert!((l[2] + 1.0).abs() < 1e-6);
    }
}

#[cfg(test)]
mod shader_tests {
    #[test]
    fn the_scene_shader_parses_and_validates() {
        crate::scene::validated(super::SCENE_WGSL);
    }
}
