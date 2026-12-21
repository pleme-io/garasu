struct Globals {
    view_proj: mat4x4<f32>,
    light_vp: array<mat4x4<f32>, 4>,
    inv_view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_rgb: vec4<f32>,
    sky: vec4<f32>,
    ground: vec4<f32>,
    bg_top: vec4<f32>,
    bg_bottom: vec4<f32>,
    edge: vec4<f32>,
    params: vec4<f32>,
    post: vec4<f32>,
    post2: vec4<f32>,
    res: vec4<f32>,
    shadow: vec4<f32>,
    texel: vec4<f32>,
    depth: vec4<f32>,
    film: vec4<f32>,
    film2: vec4<f32>,
    lights: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var ao_depth: texture_depth_2d;
@group(1) @binding(0) var<uniform> caster: mat4x4<f32>;
@group(1) @binding(1) var<storage, read> accumulated: array<vec4<f32>>;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec3<f32>,
    @location(3) mr: vec2<f32>,
    @location(4) surf: vec2<f32>,
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec3<f32>,
    @location(3) mr: vec2<f32>,
    @location(4) surf: vec2<f32>,
};

@vertex
fn vs_mesh(v: VIn) -> VOut {
    var o: VOut;
    o.clip = g.view_proj * vec4<f32>(v.pos, 1.0);
    o.world = v.pos;
    o.nrm = v.nrm;
    o.col = v.col;
    o.mr = v.mr;
    o.surf = v.surf;
    return o;
}

@vertex
fn vs_shadow(v: VIn) -> @builtin(position) vec4<f32> {
    return caster * vec4<f32>(v.pos, 1.0);
}

@vertex
fn vs_depth(v: VIn) -> @builtin(position) vec4<f32> {
    return g.view_proj * vec4<f32>(v.pos, 1.0);
}

struct IIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(5) m0: vec4<f32>,
    @location(6) m1: vec4<f32>,
    @location(7) m2: vec4<f32>,
    @location(8) m3: vec4<f32>,
    @location(9) cm: vec4<f32>,
    @location(10) rps: vec4<f32>,
}

fn inst_model(v: IIn) -> mat4x4<f32> {
    return mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
}

@vertex
fn vs_inst(v: IIn) -> VOut {
    let m = inst_model(v);
    let w = m * vec4<f32>(v.pos, 1.0);
    var o: VOut;
    o.clip = g.view_proj * w;
    o.world = w.xyz;
    o.nrm = normalize((m * vec4<f32>(v.nrm, 0.0)).xyz);
    o.col = v.cm.xyz;
    o.mr = vec2<f32>(v.cm.w, v.rps.x);
    o.surf = v.rps.yz;
    return o;
}

@vertex
fn vs_inst_shadow(v: IIn) -> @builtin(position) vec4<f32> {
    return caster * inst_model(v) * vec4<f32>(v.pos, 1.0);
}

@vertex
fn vs_inst_depth(v: IIn) -> @builtin(position) vec4<f32> {
    return g.view_proj * inst_model(v) * vec4<f32>(v.pos, 1.0);
}

fn sky_color(d: vec3<f32>) -> vec3<f32> {
    return sky_radiance(d, g.sky.rgb, g.ground.rgb, g.sun_dir.xyz, g.sun_rgb.rgb);
}

fn linear_depth(d: f32) -> f32 {
    return 0.05 / max(d, 0.0000001);
}

fn ambient_occlusion(frag: vec2<f32>, depth: f32) -> f32 {
    let strength = g.post2.y;
    if (strength <= 0.0) {
        return 1.0;
    }
    let dims = vec2<i32>(textureDimensions(ao_depth));
    let z = linear_depth(depth);
    let radius = g.post2.z;
    let px = clamp(radius * g.res.y / (z * 1.6), 2.0, 48.0);
    var occ = 0.0;
    var taken = 0.0;
    for (var k = 0; k < 12; k = k + 1) {
        let a = f32(k) * 2.39996 + hash3(vec3<f32>(frag, 1.0)) * 6.283;
        let r = px * sqrt((f32(k) + 0.5) / 12.0);
        let c = vec2<i32>(frag + vec2<f32>(cos(a), sin(a)) * r);
        if (c.x < 0 || c.y < 0 || c.x >= dims.x || c.y >= dims.y) {
            continue;
        }
        let zs = linear_depth(textureLoad(ao_depth, c, 0));
        let dz = z - zs;
        if (dz > 0.02 * z * 0.05 + 0.01) {
            occ = occ + smoothstep(radius * 2.0, 0.0, dz);
        }
        taken = taken + 1.0;
    }
    if (taken < 1.0) {
        return 1.0;
    }
    return clamp(1.0 - strength * occ / taken, 0.0, 1.0);
}

fn graded(hdr: vec3<f32>, frag: vec2<f32>) -> vec3<f32> {
    var c = hdr * g.params.x;
    c = c * vec3<f32>(1.0 + g.post.w * 0.08, 1.0, 1.0 - g.post.w * 0.08);
    var m: vec3<f32>;
    if (g.post.x > 0.5 && g.film2.w > 0.5) {
        m = pow(agx_film(c, g.film.rgb, g.film.w, g.film2.x), vec3<f32>(2.2));
    } else if (g.post.x > 0.5) {
        m = pow(agx(c), vec3<f32>(2.2));
    } else {
        m = aces(c);
    }
    let lum = dot(m, vec3<f32>(0.2126, 0.7152, 0.0722));
    m = mix(vec3<f32>(lum), m, g.post.y);
    m = clamp((m - 0.18) * g.post.z + 0.18, vec3<f32>(0.0), vec3<f32>(1.0));
    if (g.post2.x > 0.0 && g.res.x > 1.0) {
        let uv = frag / g.res.xy - 0.5;
        m = m * (1.0 - g.post2.x * dot(uv, uv) * 1.6);
    }
    return m;
}

fn point_lights(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, albedo: vec3<f32>, rough: f32, metallic: f32) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    let count = u32(g.res.z + 0.5);
    for (var k = 0u; k < count; k = k + 1u) {
        let at = g.lights[k * 2u];
        let rgb = g.lights[k * 2u + 1u].rgb;
        let to = at.xyz - p;
        let d2 = max(dot(to, to), 0.0001);
        let l = to * inverseSqrt(d2);
        let window = pow(clamp(1.0 - pow(sqrt(d2) / at.w, 4.0), 0.0, 1.0), 2.0);
        let nl = max(dot(n, l), 0.0);
        let h = normalize(l + v);
        let spec = pow(max(dot(n, h), 0.0), mix(256.0, 8.0, rough)) * (1.0 - rough) * 0.5;
        sum = sum + rgb * (albedo * (1.0 - metallic) / PI + vec3<f32>(spec)) * nl * window / d2;
    }
    return sum;
}

fn receiver_slope(m: mat4x4<f32>, n: vec3<f32>) -> vec2<f32> {
    let t1 = normalize(cross(n, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9)));
    let t2 = cross(n, t1);
    let p = cross((m * vec4<f32>(t1, 0.0)).xyz, (m * vec4<f32>(t2, 0.0)).xyz);
    if (abs(p.z) < 1e-6) {
        return vec2<f32>(0.0);
    }
    return vec2<f32>(-p.x / p.z, p.y / p.z) * 2.0;
}

fn shadow_at(world: vec3<f32>, n: vec3<f32>) -> f32 {
    if (g.params.y < 0.5) {
        return 1.0;
    }
    let count = u32(g.shadow.x + 0.5);
    let side = f32(textureDimensions(shadow_map).x);
    let margin = 5.0 / side;
    let nl = clamp(dot(n, normalize(g.sun_dir.xyz)), 0.0, 1.0);
    let sine = sqrt(max(1.0 - nl * nl, 0.0));
    let slope = min(sine / max(nl, 0.001), 10.0);
    for (var i = 0u; i < count; i = i + 1u) {
        let texel = g.texel[i];
        let m = g.light_vp[i];
        let lp = m * vec4<f32>(world + n * texel * g.shadow.y * sine, 1.0);
        let ndc = lp.xyz / lp.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x < margin || uv.x > 1.0 - margin || uv.y < margin || uv.y > 1.0 - margin || ndc.z < 0.0 || ndc.z > 1.0) {
            continue;
        }
        let bias = texel * (g.shadow.z + g.shadow.w * slope) / g.depth[i];
        let reach = texel * side * 10.0 / g.depth[i];
        let grad = clamp(receiver_slope(m, n), vec2<f32>(-reach), vec2<f32>(reach));
        var sum = 0.0;
        for (var y = -2; y <= 2; y = y + 1) {
            for (var x = -2; x <= 2; x = x + 1) {
                let o = vec2<f32>(f32(x), f32(y)) * 1.5 / side;
                let r = min(ndc.z + dot(grad, o) - bias, 1.0);
                sum = sum + textureSampleCompareLevel(shadow_map, shadow_sampler, uv + o, i32(i), r);
            }
        }
        return sum / 25.0;
    }
    return 1.0;
}

@fragment
fn fs_mesh(i: VOut) -> @location(0) vec4<f32> {
    let v = normalize(g.eye.xyz - i.world);
    var n0 = normalize(i.nrm);
    if (dot(n0, v) < 0.0) {
        n0 = -n0;
    }
    let pattern = i.surf.x;
    let scale = i.surf.y;
    let sf = surface(pattern, scale, i.world, n0, i.col, clamp(i.mr.y, 0.04, 1.0));
    var n = bumped(n0, pattern, scale, i.world, i.col, i.mr.y);
    let is_water = pattern > 4.5 && pattern < 5.5;
    if (is_water) {
        n = water_normal(i.world, g.post2.w);
    }
    var albedo = sf.albedo;
    let metallic = clamp(i.mr.x, 0.0, 1.0);
    let rough = sf.rough;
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
    let sh = shadow_at(i.world, n0);
    if (g.params.z > 0.5) {
        return vec4<f32>(sh, sh, sh, 1.0);
    }
    let direct = (kd * albedo / PI + spec) * g.sun_rgb.rgb * nl * sh;
    let hemi = mix(g.ground.rgb, g.sky.rgb, n.y * 0.5 + 0.5);
    let fr = f0 + (max(vec3<f32>(1.0 - rough), f0) - f0) * pow(1.0 - nv, 5.0);
    let env = mix(sky_color(reflect(-v, n)), hemi, rough);
    let ao = ambient_occlusion(i.clip.xy, i.clip.z);
    let occlusion = mix(0.72, 1.0, sh) * ao;
    var ambient = (hemi * albedo * (1.0 - metallic) * (vec3<f32>(1.0) - fr) + env * fr) * occlusion;
    if (is_water) {
        let fres = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
        let deep = albedo * 0.35;
        ambient = mix(deep * hemi * 1.4, sky_color(reflect(-v, n)) * 1.1, fres) * mix(0.8, 1.0, sh);
    }
    let lamps = point_lights(i.world, n, v, albedo, rough, metallic) * ao;
    let glow = albedo * sf.emit;
    return vec4<f32>(graded(direct + ambient + lamps + glow, i.clip.xy), 1.0);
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
    let rgb = graded(reflected * fresnel + tint * 0.08, i.clip.xy);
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
    if (g.params.z > 0.5) {
        return vec4<f32>(1.0);
    }
    let t = clamp(i.uv.y, 0.0, 1.0);
    var c = mix(g.bg_bottom.rgb, g.bg_top.rgb, t * t * (3.0 - 2.0 * t));
    if (g.res.w > 0.0) {
        let ndc = vec4<f32>(i.uv.x * 2.0 - 1.0, i.uv.y * 2.0 - 1.0, 0.5, 1.0);
        let wp = g.inv_view_proj * ndc;
        let dir = normalize(wp.xyz / wp.w - g.eye.xyz);
        let s = dot(dir, normalize(g.sun_dir.xyz));
        let disk = smoothstep(0.9995, 0.9998, s) * g.res.w;
        let halo = pow(max(s, 0.0), 300.0) * 0.6 + pow(max(s, 0.0), 12.0) * 0.12;
        c = c + g.sun_rgb.rgb * (disk * 4.0 + halo * g.res.w);
        let hz = exp(-abs(dir.y) * 8.0) * 0.18 * g.res.w;
        c = c + vec3<f32>(hz);
        return vec4<f32>(graded(c / max(g.params.x, 0.0001), i.clip.xy), 1.0);
    }
    return vec4<f32>(c, 1.0);
}

@fragment
fn fs_path(i: BOut) -> @location(0) vec4<f32> {
    let w = u32(g.res.x + 0.5);
    let at = accumulated[u32(i.clip.y) * w + u32(i.clip.x)];
    if (at.w <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return vec4<f32>(graded(at.rgb / at.w, i.clip.xy), 1.0);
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
