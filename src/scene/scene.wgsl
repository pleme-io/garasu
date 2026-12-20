struct Globals {
    view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    eye: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_rgb: vec4<f32>,
    sky: vec4<f32>,
    ground: vec4<f32>,
    bg_top: vec4<f32>,
    bg_bottom: vec4<f32>,
    edge: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

const PI: f32 = 3.14159265;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec3<f32>,
    @location(3) mr: vec2<f32>,
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec3<f32>,
    @location(3) mr: vec2<f32>,
};

@vertex
fn vs_mesh(v: VIn) -> VOut {
    var o: VOut;
    o.clip = g.view_proj * vec4<f32>(v.pos, 1.0);
    o.world = v.pos;
    o.nrm = v.nrm;
    o.col = v.col;
    o.mr = v.mr;
    return o;
}

@vertex
fn vs_shadow(v: VIn) -> @builtin(position) vec4<f32> {
    return g.light_vp * vec4<f32>(v.pos, 1.0);
}

@vertex
fn vs_depth(v: VIn) -> @builtin(position) vec4<f32> {
    return g.view_proj * vec4<f32>(v.pos, 1.0);
}

fn sky_color(d: vec3<f32>) -> vec3<f32> {
    let t = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(g.ground.rgb, g.sky.rgb, smoothstep(0.42, 0.58, t));
}

fn shadow_at(world: vec3<f32>, n: vec3<f32>) -> f32 {
    if (g.params.y < 0.5) {
        return 1.0;
    }
    let lp = g.light_vp * vec4<f32>(world + n * g.params.z * 2.0, 1.0);
    let ndc = lp.xyz / lp.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let texel = 1.0 / f32(textureDimensions(shadow_map).x);
    var sum = 0.0;
    for (var y = -2; y <= 2; y = y + 1) {
        for (var x = -2; x <= 2; x = x + 1) {
            let o = vec2<f32>(f32(x), f32(y)) * texel * 1.5;
            sum = sum + textureSampleCompareLevel(shadow_map, shadow_sampler, uv + o, ndc.z - 0.0008);
        }
    }
    return sum / 25.0;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_mesh(i: VOut) -> @location(0) vec4<f32> {
    let v = normalize(g.eye.xyz - i.world);
    var n = normalize(i.nrm);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let albedo = i.col;
    let metallic = clamp(i.mr.x, 0.0, 1.0);
    let rough = clamp(i.mr.y, 0.04, 1.0);
    let a = rough * rough;
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let l = normalize(g.sun_dir.xyz);
    let h = normalize(v + l);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 0.0001);
    let nh = max(dot(n, h), 0.0);
    let vh = max(dot(v, h), 0.0);
    let dd = nh * nh * (a * a - 1.0) + 1.0;
    let d = a * a / (PI * dd * dd);
    let k = (rough + 1.0) * (rough + 1.0) / 8.0;
    let gs = (nv / (nv * (1.0 - k) + k)) * (nl / (nl * (1.0 - k) + k));
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vh, 5.0);
    let spec = d * gs * f / (4.0 * nv * max(nl, 0.0001));
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let sh = shadow_at(i.world, n);
    let direct = (kd * albedo / PI + spec) * g.sun_rgb.rgb * nl * sh;
    let hemi = mix(g.ground.rgb, g.sky.rgb, n.y * 0.5 + 0.5);
    let fr = f0 + (max(vec3<f32>(1.0 - rough), f0) - f0) * pow(1.0 - nv, 5.0);
    let env = mix(sky_color(reflect(-v, n)), hemi, rough);
    let occlusion = mix(0.72, 1.0, sh);
    let ambient = (hemi * albedo * (1.0 - metallic) * (vec3<f32>(1.0) - fr) + env * fr) * occlusion;
    return vec4<f32>(aces((direct + ambient) * g.params.x), 1.0);
}

@fragment
fn fs_glass(i: VOut) -> @location(0) vec4<f32> {
    let v = normalize(g.eye.xyz - i.world);
    var n = normalize(i.nrm);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let nv = max(dot(n, v), 0.0);
    let fresnel = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
    let r = reflect(-v, n);
    let l = normalize(g.sun_dir.xyz);
    let h = normalize(v + l);
    let glint = pow(max(dot(n, h), 0.0), 400.0) * g.sun_rgb.rgb * 0.5;
    let reflected = sky_color(r) * 1.1 + glint;
    let tint = i.col;
    let alpha = clamp(0.12 + fresnel * 0.85, 0.0, 0.95);
    let rgb = aces((reflected * fresnel + tint * 0.08) * g.params.x);
    return vec4<f32>(rgb * alpha, alpha);
}

struct BOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) i: u32) -> BOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: BOut;
    o.clip = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = p;
    return o;
}

@fragment
fn fs_bg(i: BOut) -> @location(0) vec4<f32> {
    let t = clamp(i.uv.y, 0.0, 1.0);
    return vec4<f32>(mix(g.bg_bottom.rgb, g.bg_top.rgb, t * t * (3.0 - 2.0 * t)), 1.0);
}

@vertex
fn vs_line(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    var c = g.view_proj * vec4<f32>(pos, 1.0);
    c.z = c.z * (1.0 + g.params.w);
    return c;
}

@fragment
fn fs_line() -> @location(0) vec4<f32> {
    return vec4<f32>(g.edge.rgb, g.edge.a);
}
