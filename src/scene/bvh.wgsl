struct Node {
    lo: vec3<f32>,
    a: u32,
    hi: vec3<f32>,
    b: u32,
};

struct Triangle {
    p0: vec3<f32>,
    id: u32,
    p1: vec3<f32>,
    material: u32,
    p2: vec3<f32>,
    pad: u32,
};

struct Material {
    a: vec4<f32>,
    b: vec4<f32>,
};

struct Ray {
    origin: vec3<f32>,
    tmin: f32,
    dir: vec3<f32>,
    tmax: f32,
};

struct Found {
    t: f32,
    index: u32,
    u: f32,
    v: f32,
    through: f32,
    inst: u32,
};

const MISS: u32 = 0xffffffffu;
const STACK: u32 = 64u;

@group(0) @binding(0) var<storage, read> nodes: array<Node>;
@group(0) @binding(1) var<storage, read> tris: array<Triangle>;
@group(0) @binding(3) var<storage, read> materials: array<Material>;

fn slab(origin: vec3<f32>, inv: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, tmin: f32, tmax: f32) -> f32 {
    let a = (lo - origin) * inv;
    let b = (hi - origin) * inv;
    let near = min(a, b);
    let far = max(a, b);
    let t0 = max(max(near.x, near.y), max(near.z, tmin));
    let t1 = min(min(far.x, far.y), min(far.z, tmax));
    if (t0 <= t1) {
        return t0;
    }
    return -1.0;
}

fn safe_inverse(d: vec3<f32>) -> vec3<f32> {
    let tiny = vec3<f32>(1e-30);
    let s = select(vec3<f32>(-1.0), vec3<f32>(1.0), d >= vec3<f32>(0.0));
    return 1.0 / select(d, s * tiny, abs(d) < tiny);
}

fn triangle(ray: Ray, tri: Triangle, tmax: f32) -> vec3<f32> {
    let e1 = tri.p1 - tri.p0;
    let e2 = tri.p2 - tri.p0;
    let pv = cross(ray.dir, e2);
    let det = dot(e1, pv);
    if (abs(det) < 1e-20) {
        return vec3<f32>(-1.0);
    }
    let inv = 1.0 / det;
    let tv = ray.origin - tri.p0;
    let u = dot(tv, pv) * inv;
    if (u < 0.0 || u > 1.0) {
        return vec3<f32>(-1.0);
    }
    let qv = cross(tv, e1);
    let v = dot(ray.dir, qv) * inv;
    if (v < 0.0 || u + v > 1.0) {
        return vec3<f32>(-1.0);
    }
    let t = dot(e2, qv) * inv;
    if (t <= ray.tmin || t >= tmax) {
        return vec3<f32>(-1.0);
    }
    return vec3<f32>(t, u, v);
}

fn descend(origin: vec3<f32>, inv: vec3<f32>, tmin: f32, tmax: f32, at: u32, right: u32, stack: ptr<function, array<u32, 64>>, top: ptr<function, u32>) -> u32 {
    let left = at + 1u;
    let tl = slab(origin, inv, nodes[left].lo, nodes[left].hi, tmin, tmax);
    let tr = slab(origin, inv, nodes[right].lo, nodes[right].hi, tmin, tmax);
    if (tl >= 0.0 && tr >= 0.0) {
        if (tl <= tr) {
            (*stack)[*top] = right;
            *top = min(*top + 1u, STACK - 1u);
            return left;
        }
        (*stack)[*top] = left;
        *top = min(*top + 1u, STACK - 1u);
        return right;
    }
    if (tl >= 0.0) {
        return left;
    }
    if (tr >= 0.0) {
        return right;
    }
    return MISS;
}

fn walk(ray: Ray, any: bool, root: u32, transmit: f32, start: Found, inst: u32, material: u32) -> Found {
    var hit = start;
    let inv = safe_inverse(ray.dir);
    var stack: array<u32, 64>;
    var top = 0u;
    var at = root;
    if (slab(ray.origin, inv, nodes[root].lo, nodes[root].hi, ray.tmin, hit.t) < 0.0) {
        return hit;
    }
    loop {
        let n = nodes[at];
        if (n.b > 0u) {
            for (var i = n.a; i < n.a + n.b; i++) {
                let tri = tris[i];
                let h = triangle(ray, tri, hit.t);
                if (h.x >= 0.0) {
                    if (transmit > 0.0 && materials[select(tri.material, material, material != MISS)].b.w > 0.5) {
                        hit.through = hit.through * transmit;
                        continue;
                    }
                    hit = Found(h.x, i, h.y, h.z, hit.through, inst);
                    if (any) {
                        return hit;
                    }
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

fn traverse(ray: Ray, any: bool, count: u32, transmit: f32) -> Found {
    let hit = Found(ray.tmax, MISS, 0.0, 0.0, 1.0, MISS);
    if (count == 0u) {
        return hit;
    }
    return walk(ray, any, 0u, transmit, hit, MISS, MISS);
}
