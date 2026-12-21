struct Shading {
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
};

struct PathParams {
    inv_view_proj: mat4x4<f32>,
    inv_view_proj_end: mat4x4<f32>,
    eye: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_rgb: vec4<f32>,
    sky: vec4<f32>,
    ground: vec4<f32>,
    frame: vec4<u32>,
    config: vec4<u32>,
    flags: vec4<u32>,
    sky_map: vec4<f32>,
    lens: vec4<f32>,
    eye_end: vec4<f32>,
    aim: vec4<f32>,
    aim_end: vec4<f32>,
    up: vec4<f32>,
    lights: array<vec4<f32>, 16>,
};

const UNIFORM_SKY: u32 = 1u;
const LAMBERT: u32 = 2u;
const MAP: u32 = 4u;
const TLAS: u32 = 8u;

struct Inst {
    fwd0: vec4<f32>,
    fwd1: vec4<f32>,
    fwd2: vec4<f32>,
    inv0: vec4<f32>,
    inv1: vec4<f32>,
    inv2: vec4<f32>,
    root: u32,
    material: u32,
    count: u32,
    pad: u32,
};

@group(0) @binding(8) var<storage, read> insts: array<Inst>;

fn affine(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, v: vec3<f32>, w: f32) -> vec3<f32> {
    return vec3<f32>(dot(r0.xyz, v) + r0.w * w, dot(r1.xyz, v) + r1.w * w, dot(r2.xyz, v) + r2.w * w);
}

fn safe_unit(v: vec3<f32>) -> vec3<f32> {
    return select(v, normalize(v), dot(v, v) > 0.0);
}

fn traverse_top(ray: Ray, any: bool, count: u32, transmit: f32) -> Found {
    var hit = Found(ray.tmax, MISS, 0.0, 0.0, 1.0, MISS);
    if (count == 0u) {
        return hit;
    }
    let inv = safe_inverse(ray.dir);
    var stack: array<u32, 64>;
    var top = 0u;
    var at = 0u;
    if (slab(ray.origin, inv, nodes[0].lo, nodes[0].hi, ray.tmin, hit.t) < 0.0) {
        return hit;
    }
    loop {
        let n = nodes[at];
        if (n.b > 0u) {
            for (var k = n.a; k < n.a + n.b; k++) {
                let s = insts[k];
                let local = Ray(affine(s.inv0, s.inv1, s.inv2, ray.origin, 1.0), ray.tmin, affine(s.inv0, s.inv1, s.inv2, ray.dir, 0.0), hit.t);
                hit = walk(local, any, s.root, transmit, hit, k, s.material);
                if (any && hit.index != MISS) {
                    return hit;
                }
            }
        } else {
            let next = descend(ray.origin, inv, ray.tmin, hit.t, at, n.a, &stack, &top);
            if (next != MISS) {
                at = next;
                continue;
            }
        }
        if (top == 0u) {
            break;
        }
        top -= 1u;
        at = stack[top];
    }
    return hit;
}

fn shoot(ray: Ray, any: bool, transmit: f32) -> Found {
    if ((p.flags.w & TLAS) != 0u) {
        return traverse_top(ray, any, p.config.w, transmit);
    }
    return traverse(ray, any, p.config.w, transmit);
}

struct Lobe {
    albedo: vec3<f32>,
    f0: vec3<f32>,
    metallic: f32,
    a: f32,
    ps: f32,
};

@group(0) @binding(2) var<storage, read> shading: array<Shading>;
@group(0) @binding(4) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> p: PathParams;
@group(0) @binding(6) var<storage, read> sky_texels: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> sky_cdf: array<f32>;

var<private> guide_albedo: vec3<f32>;
var<private> guide_normal: vec3<f32>;

fn map_on() -> bool {
    return (p.flags.w & MAP) != 0u;
}

fn map_index(d: vec3<f32>) -> u32 {
    let w = u32(p.sky_map.z);
    let h = u32(p.sky_map.w);
    let t = acos(clamp(d.y, -1.0, 1.0));
    let u = fract((atan2(d.z, d.x) - p.sky_map.x) / (2.0 * PI));
    let x = min(u32(u * f32(w)), w - 1u);
    let y = min(u32(t / PI * f32(h)), h - 1u);
    return y * w + x;
}

fn map_radiance(d: vec3<f32>) -> vec3<f32> {
    return sky_texels[map_index(d)].rgb * p.sky_map.y;
}

fn map_pdf(d: vec3<f32>) -> f32 {
    let s = sqrt(max(1.0 - d.y * d.y, 0.0));
    if (s <= 0.0) {
        return 0.0;
    }
    return sky_texels[map_index(d)].w * p.sky_map.z * p.sky_map.w / (2.0 * PI * PI * s);
}

fn lower_bound(start: u32, count: u32, u: f32) -> u32 {
    var lo = 0u;
    var hi = count - 1u;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (sky_cdf[start + mid] > u) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

fn map_sample() -> vec4<f32> {
    let w = u32(p.sky_map.z);
    let h = u32(p.sky_map.w);
    let y = lower_bound(0u, h, rand());
    let x = lower_bound(h + y * w, w, rand());
    let t = PI * (f32(y) + rand()) / f32(h);
    let ph = 2.0 * PI * (f32(x) + rand()) / f32(w) + p.sky_map.x;
    let s = sin(t);
    let d = vec3<f32>(s * cos(ph), cos(t), s * sin(ph));
    return vec4<f32>(d, map_pdf(d));
}

const FAR: f32 = 3.0e38;

var<private> state: u32;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rand() -> f32 {
    state = pcg(state);
    return f32(state >> 8u) * (1.0 / 16777216.0);
}

fn basis(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3<f32>(
        vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
        vec3<f32>(b, s + n.y * n.y * a, -n.y),
        n);
}

fn cosine(u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u1, 0.0)));
}

fn ggx_d(nh: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn smith_g1(nx: f32, a: f32) -> f32 {
    let a2 = a * a;
    return 2.0 * nx / (nx + sqrt(a2 + (1.0 - a2) * nx * nx));
}

fn schlick(f0: vec3<f32>, c: f32) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - c, 0.0, 1.0), 5.0);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn visible_normal(v: vec3<f32>, a: f32, u1: f32, u2: f32) -> vec3<f32> {
    let vh = normalize(vec3<f32>(a * v.x, a * v.y, v.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), lensq > 0.0);
    let t2 = cross(vh, t1);
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let q1 = r * cos(phi);
    let s = 0.5 * (1.0 + vh.z);
    let q2 = (1.0 - s) * sqrt(max(1.0 - q1 * q1, 0.0)) + s * r * sin(phi);
    let nh = q1 * t1 + q2 * t2 + sqrt(max(0.0, 1.0 - q1 * q1 - q2 * q2)) * vh;
    return normalize(vec3<f32>(a * nh.x, a * nh.y, max(nh.z, 1e-6)));
}

fn lobe(albedo: vec3<f32>, metallic: f32, rough: f32, nv: f32) -> Lobe {
    var l: Lobe;
    l.albedo = albedo;
    l.metallic = metallic;
    l.a = max(rough * rough, 1e-3);
    l.f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let spec = luminance(schlick(l.f0, nv));
    let diff = (1.0 - metallic) * luminance(albedo) * (1.0 - spec);
    l.ps = select(clamp(spec / max(spec + diff, 1e-6), 0.1, 0.9), 1.0, metallic >= 0.999);
    if ((p.flags.w & LAMBERT) != 0u) {
        l.f0 = vec3<f32>(0.0);
        l.metallic = 0.0;
        l.ps = 0.0;
    }
    return l;
}

fn bsdf(l: Lobe, n: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    let nl = dot(n, wi);
    let nv = dot(n, wo);
    if (nl <= 0.0 || nv <= 0.0) {
        return vec3<f32>(0.0);
    }
    if ((p.flags.w & LAMBERT) != 0u) {
        return l.albedo / PI;
    }
    let h = normalize(wo + wi);
    let f = schlick(l.f0, dot(wo, h));
    let spec = ggx_d(max(dot(n, h), 0.0), l.a) * smith_g1(nv, l.a) * smith_g1(nl, l.a) * f / (4.0 * nv * nl);
    let diff = (vec3<f32>(1.0) - f) * (1.0 - l.metallic) * l.albedo / PI;
    return diff + spec;
}

fn bsdf_pdf(l: Lobe, n: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    let nl = dot(n, wi);
    let nv = dot(n, wo);
    if (nl <= 0.0 || nv <= 0.0) {
        return 0.0;
    }
    if ((p.flags.w & LAMBERT) != 0u) {
        return nl / PI;
    }
    let h = normalize(wo + wi);
    let spec = smith_g1(nv, l.a) * ggx_d(max(dot(n, h), 0.0), l.a) / (4.0 * nv);
    return l.ps * spec + (1.0 - l.ps) * nl / PI;
}

fn offset(at: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let m = max(max(abs(at.x), abs(at.y)), abs(at.z));
    return at + n * (1e-4 + 1e-5 * m);
}

fn transmit() -> f32 {
    if (p.flags.z != 0u) {
        return 0.0;
    }
    let r = (p.eye.w - 1.0) / (p.eye.w + 1.0);
    return max(1.0 - r * r, 1e-6);
}

fn visibility(origin: vec3<f32>, dir: vec3<f32>, tmax: f32) -> f32 {
    let f = shoot(Ray(origin, 0.0, dir, tmax), true, transmit());
    if (f.index != MISS) {
        return 0.0;
    }
    return f.through;
}

fn power(a: f32, b: f32) -> f32 {
    let a2 = a * a;
    return a2 / max(a2 + b * b, 1e-30);
}

fn sun_sample(sun: vec3<f32>) -> vec3<f32> {
    let cosmax = p.sun_dir.w;
    if (cosmax >= 1.0) {
        return sun;
    }
    let ct = 1.0 - rand() * (1.0 - cosmax);
    let st = sqrt(max(1.0 - ct * ct, 0.0));
    let phi = 2.0 * PI * rand();
    return normalize(basis(sun) * vec3<f32>(st * cos(phi), st * sin(phi), ct));
}

fn radiance(start: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let sun = normalize(p.sun_dir.xyz);
    let omega = p.sun_rgb.w;
    let lit = max(max(p.sun_rgb.r, p.sun_rgb.g), p.sun_rgb.b) > 0.0;
    var o = start;
    var d = dir;
    var through = vec3<f32>(1.0);
    var sum = vec3<f32>(0.0);
    var last_pdf = 0.0;
    var delta = true;
    guide_albedo = vec3<f32>(0.0);
    guide_normal = vec3<f32>(0.0);
    for (var depth = 0u; depth < p.config.x; depth++) {
        let f = shoot(Ray(o, 0.0, d, FAR), false, 0.0);
        if (f.index == MISS) {
            var env = sky_radiance(d, p.sky.rgb, p.ground.rgb, sun, p.sun_rgb.rgb);
            if ((p.flags.w & UNIFORM_SKY) != 0u) {
                env = p.sky.rgb;
            }
            if (map_on()) {
                env = map_radiance(d);
                if (!delta) {
                    env = env * power(last_pdf, map_pdf(d));
                }
            }
            if (omega > 0.0 && dot(d, sun) >= p.sun_dir.w) {
                let w = select(power(last_pdf, 1.0 / omega), 1.0, delta);
                env = env + p.sun_rgb.rgb / omega * w;
            }
            sum = sum + through * env;
            if (depth == 0u) {
                guide_albedo = min(env, vec3<f32>(1.0));
            }
            break;
        }
        var tri = tris[f.index];
        var sh = shading[f.index];
        if (f.inst != MISS) {
            let s = insts[f.inst];
            tri.p0 = affine(s.fwd0, s.fwd1, s.fwd2, tri.p0, 1.0);
            tri.p1 = affine(s.fwd0, s.fwd1, s.fwd2, tri.p1, 1.0);
            tri.p2 = affine(s.fwd0, s.fwd1, s.fwd2, tri.p2, 1.0);
            sh.n0 = vec4<f32>(safe_unit(affine(s.fwd0, s.fwd1, s.fwd2, sh.n0.xyz, 0.0)), 0.0);
            sh.n1 = vec4<f32>(safe_unit(affine(s.fwd0, s.fwd1, s.fwd2, sh.n1.xyz, 0.0)), 0.0);
            sh.n2 = vec4<f32>(safe_unit(affine(s.fwd0, s.fwd1, s.fwd2, sh.n2.xyz, 0.0)), 0.0);
            if (s.material != MISS) {
                tri.material = s.material;
            }
        }
        let m = materials[tri.material];
        let at = o + d * f.t;
        var ng = normalize(cross(tri.p1 - tri.p0, tri.p2 - tri.p0));
        let blend = sh.n0.xyz * (1.0 - f.u - f.v) + sh.n1.xyz * f.u + sh.n2.xyz * f.v;
        let ns = select(ng, normalize(blend), dot(blend, blend) > 1e-12);
        if (dot(ng, ns) < 0.0) {
            ng = -ng;
        }
        let wo = -d;
        let ngf = select(-ng, ng, dot(ng, wo) >= 0.0);
        if (depth == 0u) {
            guide_albedo = vec3<f32>(1.0);
            guide_normal = select(-ns, ns, dot(ns, wo) >= 0.0);
        }
        if (m.b.w > 0.5) {
            let entering = dot(ns, d) < 0.0;
            let nf = select(-ns, ns, entering);
            let eta = select(p.eye.w, 1.0 / p.eye.w, entering);
            let ci = clamp(dot(wo, nf), 0.0, 1.0);
            let s2t = eta * eta * (1.0 - ci * ci);
            var fr = 1.0;
            if (s2t < 1.0) {
                let ct = sqrt(1.0 - s2t);
                let rs = (eta * ci - ct) / (eta * ci + ct);
                let rp = (ci - eta * ct) / (ci + eta * ct);
                fr = 0.5 * (rs * rs + rp * rp);
            }
            if (rand() < fr) {
                d = reflect(d, nf);
                o = offset(at, ngf);
            } else {
                d = normalize(refract(d, nf, eta));
                o = offset(at, -ngf);
            }
            delta = delta || p.flags.z != 0u;
        } else {
            var n0 = select(-ns, ns, dot(ns, ngf) >= 0.0);
            if (dot(n0, wo) <= 0.0) {
                n0 = ngf;
            }
            let pattern = m.b.y;
            let scale = m.b.z;
            let sf = surface(pattern, scale, at, n0, m.a.rgb, clamp(m.b.x, 0.04, 1.0));
            var n = bumped(n0, pattern, scale, at, m.a.rgb, m.b.x);
            if (pattern > 4.5 && pattern < 5.5) {
                n = water_normal(at, 0.0);
                n = select(-n, n, dot(n, wo) >= 0.0);
            }
            if (dot(n, wo) <= 0.0) {
                n = n0;
            }
            if (depth == 0u) {
                guide_albedo = sf.albedo;
                guide_normal = n;
            }
            if (sf.emit > 0.0) {
                sum = sum + through * sf.albedo * sf.emit;
            }
            let l = lobe(sf.albedo, clamp(m.a.w, 0.0, 1.0), sf.rough, max(dot(n, wo), 1e-4));
            let origin = offset(at, ngf);
            if (lit) {
                let wi = sun_sample(sun);
                let nl = dot(n, wi);
                if (nl > 0.0 && dot(ngf, wi) > 0.0) {
                    let vis = visibility(origin, wi, FAR);
                    if (vis > 0.0) {
                        var w = 1.0;
                        if (omega > 0.0) {
                            w = power(1.0 / omega, bsdf_pdf(l, n, wo, wi));
                        }
                        sum = sum + through * bsdf(l, n, wo, wi) * nl * p.sun_rgb.rgb * w * vis;
                    }
                }
            }
            if (map_on()) {
                let s = map_sample();
                let wi = s.xyz;
                let nl = dot(n, wi);
                if (s.w > 0.0 && nl > 0.0 && dot(ngf, wi) > 0.0) {
                    let vis = visibility(origin, wi, FAR);
                    if (vis > 0.0) {
                        let w = power(s.w, bsdf_pdf(l, n, wo, wi));
                        sum = sum + through * bsdf(l, n, wo, wi) * nl * map_radiance(wi) * w * vis / s.w;
                    }
                }
            }
            let lamps = p.config.z;
            if (lamps > 0u) {
                let k = min(u32(rand() * f32(lamps)), lamps - 1u);
                let lamp = p.lights[k * 2u];
                let to = lamp.xyz - at;
                let d2 = max(dot(to, to), 0.0001);
                let wi = to * inverseSqrt(d2);
                let nl = dot(n, wi);
                if (nl > 0.0 && dot(ngf, wi) > 0.0) {
                    let window = pow(clamp(1.0 - pow(sqrt(d2) / lamp.w, 4.0), 0.0, 1.0), 2.0);
                    let vis = visibility(origin, wi, sqrt(d2) * 0.9999);
                    let rgb = p.lights[k * 2u + 1u].rgb;
                    sum = sum + through * bsdf(l, n, wo, wi) * nl * rgb * window / d2 * f32(lamps) * vis;
                }
            }
            let frame = basis(n);
            var wi: vec3<f32>;
            if (rand() < l.ps) {
                let h = frame * visible_normal(transpose(frame) * wo, l.a, rand(), rand());
                wi = reflect(-wo, h);
            } else {
                wi = frame * cosine(rand(), rand());
            }
            let nl = dot(n, wi);
            if (nl <= 0.0 || dot(ngf, wi) <= 0.0) {
                break;
            }
            let pdf = bsdf_pdf(l, n, wo, wi);
            if (pdf <= 0.0) {
                break;
            }
            through = through * bsdf(l, n, wo, wi) * nl / pdf;
            last_pdf = pdf;
            delta = false;
            o = origin;
            d = wi;
        }
        if (depth + 1u >= p.config.y) {
            let q = clamp(max(max(through.r, through.g), through.b), 0.05, 1.0);
            if (rand() >= q) {
                break;
            }
            through = through / q;
        }
    }
    return sum;
}

@compute @workgroup_size(8, 8)
fn cs_path(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = p.frame.x;
    let h = p.frame.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let i = gid.y * w + gid.x;
    let pixels = w * h;
    var sum = accum[i];
    var albedo = accum[pixels + i];
    var normal = accum[2u * pixels + i];
    if (p.flags.x != 0u) {
        sum = vec4<f32>(0.0);
        albedo = vec4<f32>(0.0);
        normal = vec4<f32>(0.0);
    }
    for (var s = 0u; s < p.frame.w; s++) {
        state = pcg(i + pcg(p.frame.z + s + pcg(p.flags.y)));
        let x = (f32(gid.x) + rand()) / f32(w);
        let y = (f32(gid.y) + rand()) / f32(h);
        let ndc = vec4<f32>(2.0 * x - 1.0, 1.0 - 2.0 * y, 0.5, 1.0);
        var eye = p.eye.xyz;
        var dir: vec3<f32>;
        if (p.lens.x <= 0.0 && p.lens.z <= 0.0) {
            let wp = p.inv_view_proj * ndc;
            dir = normalize(wp.xyz / wp.w - p.eye.xyz);
        } else {
            let t = p.lens.z * rand();
            let w0 = p.inv_view_proj * ndc;
            let w1 = p.inv_view_proj_end * ndc;
            eye = mix(p.eye.xyz, p.eye_end.xyz, t);
            dir = normalize(mix(w0.xyz / w0.w, w1.xyz / w1.w, t) - eye);
            if (p.lens.x > 0.0) {
                let aim = mix(p.aim.xyz, p.aim_end.xyz, t);
                let f = normalize(aim - eye);
                let side = normalize(cross(f, p.up.xyz));
                let up = cross(side, f);
                let focus = select(p.lens.y, length(aim - eye), p.lens.y <= 0.0);
                let sharp = eye + dir * (focus / dot(dir, f));
                let r = p.lens.x * sqrt(rand());
                let phi = 2.0 * PI * rand();
                eye = eye + (side * cos(phi) + up * sin(phi)) * r;
                dir = normalize(sharp - eye);
            }
        }
        var l = radiance(eye, dir);
        if (p.sky.w > 0.0) {
            l = min(l, vec3<f32>(p.sky.w));
        }
        sum = sum + vec4<f32>(select(l, vec3<f32>(0.0), l != l), 1.0);
        albedo = albedo + vec4<f32>(select(guide_albedo, vec3<f32>(0.0), guide_albedo != guide_albedo), 1.0);
        normal = normal + vec4<f32>(select(guide_normal, vec3<f32>(0.0), guide_normal != guide_normal), 1.0);
    }
    accum[i] = sum;
    accum[pixels + i] = albedo;
    accum[2u * pixels + i] = normal;
}
