pub mod bloom;
pub mod bvh;
pub mod denoise;
pub mod math;
pub mod path;
pub mod png;
pub mod protocol;
pub mod instances;
pub mod render;
pub mod shadow;
pub mod sky;
pub mod tess;
pub mod tlas;
pub mod trace;
pub mod window;

pub use protocol::{ADDR_VARIABLE, DEFAULT_ADDR, PROTOCOL, addr};

#[cfg(test)]
pub(crate) fn validated(source: &str) {
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    );
    validator.validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
}
