struct BloomParams {
    size: vec4<u32>,
    glow: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> accumulated: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> excess: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> half: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> film: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> b: BloomParams;

fn mean_at(i: u32) -> vec3<f32> {
    let at = accumulated[i];
    if (at.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    return at.rgb / at.w;
}

fn tap(t: i32) -> f32 {
    let s = b.glow.z;
    return exp(-f32(t * t) / (2.0 * s * s));
}

fn taps_sum() -> f32 {
    let r = i32(b.size.z);
    var sum = 0.0;
    for (var t = -r; t <= r; t++) {
        sum = sum + tap(t);
    }
    return sum;
}

@compute @workgroup_size(8, 8, 1)
fn cs_excess(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= b.size.x || gid.y >= b.size.y) {
        return;
    }
    let i = gid.y * b.size.x + gid.x;
    let c = mean_at(i);
    let y = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    var e = vec3<f32>(0.0);
    if (y > b.glow.y) {
        e = c * ((y - b.glow.y) / y) * b.glow.x;
    }
    excess[i] = vec4<f32>(e, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_blur_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= b.size.x || gid.y >= b.size.y) {
        return;
    }
    let r = i32(b.size.z);
    let w = i32(b.size.x);
    let norm = taps_sum();
    var sum = vec3<f32>(0.0);
    for (var t = -r; t <= r; t++) {
        let x = i32(gid.x) + t;
        if (x >= 0 && x < w) {
            sum = sum + excess[gid.y * b.size.x + u32(x)].rgb * (tap(t) / norm);
        }
    }
    half[gid.y * b.size.x + gid.x] = vec4<f32>(sum, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_blur_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= b.size.x || gid.y >= b.size.y) {
        return;
    }
    let r = i32(b.size.z);
    let h = i32(b.size.y);
    let norm = taps_sum();
    var sum = vec3<f32>(0.0);
    for (var t = -r; t <= r; t++) {
        let y = i32(gid.y) + t;
        if (y >= 0 && y < h) {
            sum = sum + half[u32(y) * b.size.x + gid.x].rgb * (tap(t) / norm);
        }
    }
    let i = gid.y * b.size.x + gid.x;
    film[i] = vec4<f32>(mean_at(i) - excess[i].rgb + sum, 1.0);
}
