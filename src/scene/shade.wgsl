const PI: f32 = 3.14159265;

fn sky_radiance(d: vec3<f32>, sky: vec3<f32>, ground: vec3<f32>, sun_dir: vec3<f32>, sun_rgb: vec3<f32>) -> vec3<f32> {
    let t = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    let base = mix(ground, sky, smoothstep(0.42, 0.58, t));
    let haze = exp(-abs(d.y) * 6.0) * 0.25;
    let sun = pow(max(dot(normalize(d), normalize(sun_dir)), 0.0), 64.0) * 0.6;
    return base + (sky + vec3<f32>(0.25)) * haze + sun_rgb * sun * 0.15;
}

fn hash3(p: vec3<f32>) -> f32 {
    let q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    let r = q + dot(q, q.yzx + 33.33);
    return fract((r.x + r.y) * r.z);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(mix(hash3(i), hash3(i + vec3<f32>(1.0, 0.0, 0.0)), u.x),
                mix(hash3(i + vec3<f32>(0.0, 1.0, 0.0)), hash3(i + vec3<f32>(1.0, 1.0, 0.0)), u.x), u.y);
    let b = mix(mix(hash3(i + vec3<f32>(0.0, 0.0, 1.0)), hash3(i + vec3<f32>(1.0, 0.0, 1.0)), u.x),
                mix(hash3(i + vec3<f32>(0.0, 1.0, 1.0)), hash3(i + vec3<f32>(1.0, 1.0, 1.0)), u.x), u.y);
    return mix(a, b, u.z);
}

fn fbm(p: vec3<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = p;
    for (var k = 0; k < 4; k = k + 1) {
        sum = sum + amp * noise3(q);
        q = q * 2.03;
        amp = amp * 0.5;
    }
    return sum;
}

struct Surf {
    albedo: vec3<f32>,
    rough: f32,
    height: f32,
    emit: f32,
};

fn wood(p: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    let along = select(p.x, p.z, abs(n.x) > 0.5);
    let across = select(p.z, p.x, abs(n.x) > 0.5);
    let plank = floor(across / 0.15);
    let seam = smoothstep(0.0, 0.012, abs(fract(across / 0.15) - 0.5) * 0.15 - 0.069);
    let grain = fbm(vec3<f32>(along * 1.2, across * 28.0, plank * 7.3) + vec3<f32>(plank * 3.1));
    let rings = 0.5 + 0.5 * sin((across * 90.0 + grain * 9.0));
    return vec2<f32>(mix(0.72, 1.12, grain * 0.6 + rings * 0.4) * mix(0.55, 1.0, seam), seam);
}

fn surface(pattern: f32, scale: f32, p: vec3<f32>, n: vec3<f32>, base: vec3<f32>, rough: f32) -> Surf {
    var o: Surf;
    o.albedo = base;
    o.rough = rough;
    o.height = 0.0;
    o.emit = 0.0;
    let id = u32(pattern + 0.5);
    let q = p / max(scale, 0.0001);
    if (id == 1u) {
        let w = wood(q, n);
        o.albedo = base * w.x;
        o.rough = clamp(rough + (1.0 - w.y) * 0.3, 0.04, 1.0);
        o.height = w.x * 0.4 + (1.0 - w.y) * -0.6;
    } else if (id == 2u) {
        let f = fbm(q * 6.0);
        let pores = smoothstep(0.72, 0.8, noise3(q * 40.0));
        let boards = smoothstep(0.46, 0.5, abs(fract(q.y * 4.0) - 0.5));
        o.albedo = base * (0.86 + f * 0.26 - pores * 0.18 - boards * 0.05);
        o.rough = clamp(rough + f * 0.1, 0.04, 1.0);
        o.height = f * 0.5 - pores * 0.8 - boards * 0.3;
    } else if (id == 3u) {
        let wx = sin(q.x * 260.0 + q.y * 3.0) * sin(q.z * 260.0 + q.y * 3.0);
        let f = fbm(q * 14.0);
        o.albedo = base * (0.9 + wx * 0.06 + f * 0.12);
        o.rough = 0.95;
        o.height = wx * 0.3 + f * 0.3;
    } else if (id == 4u) {
        let ripple = sin(q.x * 6.0 + fbm(q * 0.7) * 6.0) * 0.5 + 0.5;
        let grain = noise3(q * 120.0);
        o.albedo = base * (0.9 + ripple * 0.08 + grain * 0.08);
        o.rough = 0.95;
        o.height = ripple * 0.6 + grain * 0.2;
    } else if (id == 5u) {
        o.rough = 0.03;
    } else if (id == 6u) {
        o.emit = scale;
    } else if (id == 7u) {
        let f = fbm(q * 3.0);
        o.albedo = base * (0.95 + f * 0.08);
        o.height = f * 0.25;
    } else if (id == 8u) {
        let streak = noise3(vec3<f32>(q.x * 2.0, q.y * 300.0, q.z * 2.0));
        o.rough = clamp(rough + streak * 0.2, 0.04, 1.0);
        o.albedo = base * (0.95 + streak * 0.08);
    }
    return o;
}

fn water_normal(p: vec3<f32>, t: f32) -> vec3<f32> {
    var dx = 0.0;
    var dz = 0.0;
    let dirs = array<vec3<f32>, 4>(
        vec3<f32>(1.0, 0.0, 0.3), vec3<f32>(-0.4, 0.0, 1.0),
        vec3<f32>(0.7, 0.0, -0.7), vec3<f32>(-1.0, 0.0, -0.2));
    let freq = array<f32, 4>(2.1, 3.7, 5.3, 8.9);
    for (var k = 0; k < 4; k = k + 1) {
        let d = normalize(dirs[k]);
        let ph = dot(d.xz, p.xz) * freq[k] + t * (1.2 + f32(k) * 0.4);
        let a = 0.035 / f32(k + 1);
        dx = dx + d.x * cos(ph) * a * freq[k];
        dz = dz + d.z * cos(ph) * a * freq[k];
    }
    return normalize(vec3<f32>(-dx, 1.0, -dz));
}

fn bumped(n: vec3<f32>, pattern: f32, scale: f32, p: vec3<f32>, base: vec3<f32>, rough: f32) -> vec3<f32> {
    if (pattern < 0.5 || pattern > 4.5 && pattern < 6.5) {
        return n;
    }
    let e = 0.002 * max(scale, 0.05);
    let h0 = surface(pattern, scale, p, n, base, rough).height;
    let t1 = normalize(cross(n, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9)));
    let t2 = cross(n, t1);
    let h1 = surface(pattern, scale, p + t1 * e, n, base, rough).height;
    let h2 = surface(pattern, scale, p + t2 * e, n, base, rough).height;
    let k = 0.0035 / e;
    return normalize(n - (t1 * (h1 - h0) + t2 * (h2 - h0)) * k);
}

fn agx(c: vec3<f32>) -> vec3<f32> {
    return agx_out(agx_curve(c));
}

fn agx_film(c: vec3<f32>, slope: vec3<f32>, power: f32, sat: f32) -> vec3<f32> {
    let y = agx_curve(c);
    let luma = dot(y, vec3<f32>(0.2126, 0.7152, 0.0722));
    let v = pow(max(y * slope, vec3<f32>(0.0)), vec3<f32>(power));
    return agx_out(luma + sat * (v - luma));
}

fn agx_curve(c: vec3<f32>) -> vec3<f32> {
    let m = mat3x3<f32>(
        vec3<f32>(0.842479, 0.0423282, 0.0423756),
        vec3<f32>(0.0784336, 0.878468, 0.0784336),
        vec3<f32>(0.0792237, 0.0791661, 0.879142));
    let lo = -12.47393;
    let hi = 4.026069;
    var x = m * max(c, vec3<f32>(1e-10));
    x = clamp((log2(x) - lo) / (hi - lo), vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx_out(y: vec3<f32>) -> vec3<f32> {
    let inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
    return clamp(inv * y, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

