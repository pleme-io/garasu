struct Hit {
    t: f32,
    id: u32,
    u: f32,
    v: f32,
};

struct Params {
    count: u32,
    nodes: u32,
    any: u32,
    stride: u32,
};

@group(0) @binding(4) var<storage, read> rays: array<Ray>;
@group(0) @binding(5) var<storage, read_write> hits: array<Hit>;
@group(0) @binding(6) var<uniform> params: Params;

@compute @workgroup_size(64)
fn cs_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * params.stride;
    if (i >= params.count) {
        return;
    }
    let f = traverse(rays[i], params.any != 0u, params.nodes, 0.0);
    if (f.index == MISS) {
        hits[i] = Hit(f.t, MISS, 0.0, 0.0);
    } else {
        hits[i] = Hit(f.t, tris[f.index].id, f.u, f.v);
    }
}
