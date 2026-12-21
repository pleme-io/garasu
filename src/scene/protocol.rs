use serde::Deserialize;
use serde_json::{Value, json};

use super::tess::Shape;
use super::tlas::inverse;

pub const PROTOCOL: &str = "garasu-scene/1";
pub const ADDR_VARIABLE: &str = "GARASU_SCENE_ADDR";
pub const DEFAULT_ADDR: &str = "127.0.0.1:7417";
pub const MAX_SIDE: u32 = 8192;
pub const MAX_HEADER: usize = 64 * 1024;
pub const MAX_PAYLOAD: u64 = 1 << 30;
pub const VERTEX_FLOATS: usize = 11;
pub const SURFACE_FLOATS: usize = 2;
pub const GPU_FLOATS: usize = VERTEX_FLOATS + SURFACE_FLOATS;
pub const MAX_LIGHTS: usize = 8;

#[must_use]
pub fn addr() -> String {
    std::env::var(ADDR_VARIABLE).unwrap_or_else(|_| DEFAULT_ADDR.to_string())
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct Look {
    pub background_top: [f32; 3],
    pub background_bottom: [f32; 3],
    pub sun_dir: [f32; 3],
    pub sun_rgb: [f32; 3],
    pub sky_rgb: [f32; 3],
    pub ground_rgb: [f32; 3],
    pub exposure: f32,
    pub edge_rgb: [f32; 3],
    pub edge_alpha: f32,
    pub shadows: bool,
    pub lights: Vec<Light>,
    pub tonemap: String,
    pub saturation: f32,
    pub contrast: f32,
    pub warmth: f32,
    pub vignette: f32,
    pub ao_strength: f32,
    pub ao_radius: f32,
    pub sun_disk: f32,
    pub animate: bool,
    pub shadow_fit: String,
    pub shadow_cascades: u32,
    pub shadow_distance: f32,
    pub shadow_split: f32,
    pub shadow_snap: bool,
    pub shadow_normal_offset: f32,
    pub shadow_bias: f32,
    pub shadow_slope_bias: f32,
    pub output: String,
    pub view: String,
    pub path_spp: u32,
    pub path_max_samples: u32,
    pub path_bounces: u32,
    pub path_roulette: u32,
    pub path_seed: u32,
    pub path_sun_radius: f32,
    pub path_ior: f32,
    pub path_glass_shadows: bool,
    pub path_clamp: f32,
    pub path_sky: String,
    pub path_bsdf: String,
    pub path_sky_map: String,
    pub path_sky_rotation: f32,
    pub path_sky_strength: f32,
    pub exposure_ev100: Option<f32>,
    pub bloom: f32,
    pub bloom_threshold: f32,
    pub bloom_radius: f32,
    pub film: String,
    pub path_instancing: String,
    pub path_chunk: u32,
    pub path_denoise: bool,
    pub path_denoise_library: String,
}

pub const PATH_SKIES: [&str; 3] = ["physical", "uniform", "map"];
pub const PATH_BSDFS: [&str; 2] = ["coat", "lambert"];
pub const PATH_INSTANCINGS: [&str; 2] = ["flat", "tlas"];
pub const FILMS: [&str; 5] = ["none", "punchy", "golden", "greyscale", "faded"];

/// A film look as an AgX look applies it in the curve's space: a slope
/// per channel, a power, and a saturation about luminance.
#[must_use]
pub fn film_row(name: &str) -> Option<([f32; 3], f32, f32)> {
    match name {
        "none" => Some(([1.0; 3], 1.0, 1.0)),
        "punchy" => Some(([1.0; 3], 1.35, 1.4)),
        "golden" => Some(([1.0, 0.9, 0.5], 0.8, 1.3)),
        "greyscale" => Some(([1.0; 3], 1.0, 0.0)),
        "faded" => Some(([0.9; 3], 0.8, 0.75)),
        _ => None,
    }
}

fn one_of(key: &str, value: &str, table: &[&str]) -> Result<(), String> {
    if table.contains(&value) {
        Ok(())
    } else {
        Err(format!("{key} is one of {}, not {value:?}", table.join(", ")))
    }
}

impl Look {
    /// A look names only rows its tables hold.
    pub fn check(&self) -> Result<(), String> {
        one_of("path_sky", &self.path_sky, &PATH_SKIES)?;
        one_of("path_bsdf", &self.path_bsdf, &PATH_BSDFS)?;
        if self.path_sky == "map" && self.path_sky_map.is_empty() {
            return Err("path_sky map names its file in path_sky_map".into());
        }
        if !self.path_sky_rotation.is_finite() {
            return Err("path_sky_rotation is a finite number of degrees".into());
        }
        if !(self.path_sky_strength.is_finite() && self.path_sky_strength >= 0.0) {
            return Err("path_sky_strength is a finite number, zero or more".into());
        }
        if self.exposure_ev100.is_some_and(|ev| !ev.is_finite()) {
            return Err("exposure_ev100 is a finite exposure value".into());
        }
        one_of("film", &self.film, &FILMS)?;
        one_of("path_instancing", &self.path_instancing, &PATH_INSTANCINGS)?;
        if self.film != "none" && self.tonemap != "agx" {
            return Err("a film look is an AgX look: tonemap agx".into());
        }
        if !(0.0..=1.0).contains(&self.bloom) {
            return Err("bloom is the share of light past the threshold that spreads, from 0 to 1".into());
        }
        if !(self.bloom_threshold.is_finite() && self.bloom_threshold >= 0.0) {
            return Err("bloom_threshold is a finite luminance, zero or more".into());
        }
        if !(self.bloom_radius > 0.0 && self.bloom_radius <= 1.0) {
            return Err("bloom_radius is a share of the frame's height, more than 0 and at most 1".into());
        }
        Ok(())
    }
}

impl Default for Look {
    fn default() -> Self {
        Look {
            background_top: [0.20, 0.27, 0.38],
            background_bottom: [0.62, 0.66, 0.70],
            sun_dir: [0.45, 0.80, 0.40],
            sun_rgb: [3.0, 2.85, 2.6],
            sky_rgb: [0.42, 0.50, 0.62],
            ground_rgb: [0.20, 0.18, 0.15],
            exposure: 1.0,
            edge_rgb: [0.05, 0.06, 0.08],
            edge_alpha: 0.85,
            shadows: true,
            lights: Vec::new(),
            tonemap: "aces".into(),
            saturation: 1.0,
            contrast: 1.0,
            warmth: 0.0,
            vignette: 0.0,
            ao_strength: 0.0,
            ao_radius: 0.6,
            sun_disk: 0.0,
            animate: false,
            shadow_fit: "view".into(),
            shadow_cascades: 4,
            shadow_distance: 80.0,
            shadow_split: 0.75,
            shadow_snap: true,
            shadow_normal_offset: 1.0,
            shadow_bias: 0.5,
            shadow_slope_bias: 1.0,
            output: "color".into(),
            view: "raster".into(),
            path_spp: 1,
            path_max_samples: 4096,
            path_bounces: 8,
            path_roulette: 3,
            path_seed: 0,
            path_sun_radius: 0.27,
            path_ior: 1.5,
            path_glass_shadows: false,
            path_clamp: 0.0,
            path_sky: "physical".into(),
            path_bsdf: "coat".into(),
            path_sky_map: String::new(),
            path_sky_rotation: 0.0,
            path_sky_strength: 1.0,
            exposure_ev100: None,
            bloom: 0.0,
            bloom_threshold: 1.0,
            bloom_radius: 0.01,
            film: "none".into(),
            path_instancing: "flat".into(),
            path_chunk: 16,
            path_denoise: false,
            path_denoise_library: String::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct Camera {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov: f32,
    pub near: f32,
    pub fstop: f32,
    pub focus: f32,
    pub sensor: f32,
    pub shutter: f32,
    pub eye_end: Option<[f32; 3]>,
    pub target_end: Option<[f32; 3]>,
}

impl Camera {
    /// A camera's lens and shutter are physical: an f-number of zero is a
    /// pinhole, else at least 0.5; focus zero is the target's distance.
    pub fn check(&self) -> Result<(), String> {
        let ends = self.eye_end.iter().chain(&self.target_end).flatten();
        let nums = [self.fov, self.near, self.fstop, self.focus, self.sensor, self.shutter];
        if !nums.iter().chain(ends).chain(&self.eye).chain(&self.target).chain(&self.up).all(|f| f.is_finite()) {
            return Err("a camera's numbers are finite".into());
        }
        if self.fstop != 0.0 && self.fstop < 0.5 {
            return Err("fstop is 0 (a pinhole) or 0.5 and more".into());
        }
        if self.focus < 0.0 {
            return Err("focus is a distance in metres, or 0 for the target's".into());
        }
        if self.sensor <= 0.0 {
            return Err("sensor is the frame's height in millimetres, more than 0".into());
        }
        if !(0.0..=1.0).contains(&self.shutter) {
            return Err("shutter is the open part of the motion, from 0 to 1".into());
        }
        Ok(())
    }

    /// The camera at the end of its motion.
    #[must_use]
    pub fn at_end(&self) -> Camera {
        Camera {
            eye: self.eye_end.unwrap_or(self.eye),
            target: self.target_end.unwrap_or(self.target),
            ..self.clone()
        }
    }

    /// The radius of the lens in metres: the focal length the field of
    /// view gives the sensor, over twice the f-number; 0 for a pinhole.
    #[must_use]
    pub fn lens_radius(&self) -> f32 {
        if self.fstop <= 0.0 {
            return 0.0;
        }
        let focal_mm = self.sensor / 2.0 / (self.fov.clamp(1.0, 170.0).to_radians() / 2.0).tan();
        focal_mm / (2.0 * self.fstop) / 1000.0
    }
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            eye: [3.0, 2.2, 4.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov: 40.0,
            near: 0.05,
            fstop: 0.0,
            focus: 0.0,
            sensor: 24.0,
            shutter: 0.0,
            eye_end: None,
            target_end: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct MeshData {
    pub vertices: Vec<f32>,
    #[serde(default)]
    pub lines: Vec<f32>,
    #[serde(default = "yes")]
    pub casts: bool,
    #[serde(default)]
    pub glass: bool,
    #[serde(default)]
    pub surface: Vec<f32>,
}

impl MeshData {
    #[must_use]
    pub fn interleaved(&self) -> Vec<f32> {
        let n = self.vertices.len() / VERTEX_FLOATS;
        let mut out = Vec::with_capacity(n * GPU_FLOATS);
        for i in 0..n {
            out.extend_from_slice(&self.vertices[i * VERTEX_FLOATS..(i + 1) * VERTEX_FLOATS]);
            let s = i * SURFACE_FLOATS;
            out.push(self.surface.get(s).copied().unwrap_or(0.0));
            out.push(self.surface.get(s + 1).copied().unwrap_or(1.0));
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Light {
    pub at: [f32; 3],
    #[serde(default = "white")]
    pub rgb: [f32; 3],
    #[serde(default = "one")]
    pub power: f32,
    #[serde(default = "five")]
    pub range: f32,
}

fn white() -> [f32; 3] {
    [1.0, 0.85, 0.7]
}

fn one() -> f32 {
    1.0
}

fn five() -> f32 {
    5.0
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Open {
        width: u32,
        height: u32,
        title: String,
        visible: bool,
    },
    Mesh {
        id: String,
        mesh: MeshData,
    },
    Remove {
        id: String,
    },
    Pose {
        id: String,
        transform: [f32; 16],
    },
    Scene(SceneData),
    Clear,
    Look(Look),
    Camera(Camera),
    Poll,
    Pick {
        x: f32,
        y: f32,
    },
    Capture {
        path: String,
        width: u32,
        height: u32,
    },
    Cursor {
        grab: bool,
    },
    Place {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    Close,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Material {
    #[serde(default = "grey")]
    pub base: [f32; 3],
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "half")]
    pub roughness: f32,
    #[serde(default)]
    pub pattern: f32,
    #[serde(default = "unit")]
    pub scale: f32,
    #[serde(default)]
    pub glass: bool,
    #[serde(default = "yes")]
    pub casts: bool,
}

impl Material {
    /// A material's numbers are finite and its base is an albedo: no
    /// surface sends back more light than reaches it.
    pub fn check(&self) -> Result<(), String> {
        let nums = self.base.iter().chain([&self.metallic, &self.roughness, &self.pattern, &self.scale]);
        if !nums.into_iter().all(|f| f.is_finite()) {
            return Err("a material's numbers are finite".into());
        }
        if !self.base.iter().all(|c| (0.0..=1.0).contains(c)) {
            return Err("base is an albedo, each channel from 0 to 1".into());
        }
        Ok(())
    }
}

fn grey() -> [f32; 3] {
    [0.6, 0.6, 0.6]
}

fn half() -> f32 {
    0.5
}

fn unit() -> f32 {
    1.0
}

pub const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

fn identity() -> [f32; 16] {
    IDENTITY
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Instance {
    pub shape: String,
    pub material: String,
    #[serde(default = "identity")]
    pub transform: [f32; 16],
}

/// A scene's records, each read on its own: an entry that does not read is
/// refused by its id and its siblings stand.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneData {
    pub shapes: Vec<(String, Shape)>,
    pub materials: Vec<(String, Material)>,
    pub instances: Vec<(String, Instance)>,
    pub refused: Vec<(String, String)>,
}

fn entries<T: for<'de> Deserialize<'de>>(
    raw: Option<&Value>,
    check: impl Fn(&T) -> Result<(), String>,
    refused: &mut Vec<(String, String)>,
) -> Vec<(String, T)> {
    let Some(map) = raw.and_then(Value::as_object) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (id, v) in map {
        match serde_json::from_value::<T>(v.clone()).map_err(|e| e.to_string()).and_then(|t| {
            check(&t)?;
            Ok(t)
        }) {
            Ok(t) => out.push((id.clone(), t)),
            Err(why) => refused.push((id.clone(), why)),
        }
    }
    out
}

pub fn scene(payload: &[u8]) -> Result<SceneData, Refusal> {
    let v: Value =
        serde_json::from_slice(payload).map_err(|e| Refusal::new("bad_scene", e.to_string()))?;
    if !v.is_object() {
        return Err(Refusal::new("bad_scene", "a scene is an object of shapes, materials and instances"));
    }
    let mut refused = Vec::new();
    let shapes = entries(v.get("shapes"), Shape::check, &mut refused);
    let materials = entries(
        v.get("materials"),
        Material::check,
        &mut refused,
    );
    let instances = entries(
        v.get("instances"),
        |i: &Instance| inverse(&i.transform).map(|_| ()),
        &mut refused,
    );
    Ok(SceneData {
        shapes,
        materials,
        instances,
        refused,
    })
}

#[must_use]
pub fn refused_entries(refused: &[(String, String)]) -> Value {
    Value::Object(
        refused
            .iter()
            .map(|(id, why)| (id.clone(), Value::String(why.clone())))
            .collect::<serde_json::Map<_, _>>(),
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub name: &'static str,
    pub reason: String,
}

impl Refusal {
    pub fn new(name: &'static str, reason: impl Into<String>) -> Self {
        Refusal {
            name,
            reason: reason.into(),
        }
    }

    #[must_use]
    pub fn reply(&self) -> Value {
        json!({"ok": false, "refusal": self.name, "error": format!("{}: {}", self.name, self.reason)})
    }
}

pub struct Header {
    pub value: Value,
    pub bytes: u64,
}

pub fn header(line: &[u8]) -> Result<Header, Refusal> {
    let value: Value = serde_json::from_slice(line)
        .map_err(|e| Refusal::new("bad_header", e.to_string()))?;
    if !value.is_object() {
        return Err(Refusal::new("bad_header", "the header is not a JSON object"));
    }
    let bytes = match value.get("bytes") {
        None | Some(Value::Null) => 0,
        Some(b) => b
            .as_u64()
            .ok_or_else(|| Refusal::new("bad_header", "bytes is not a whole number"))?,
    };
    if bytes > MAX_PAYLOAD {
        return Err(Refusal::new("payload_too_long", format!("{bytes} bytes")));
    }
    Ok(Header { value, bytes })
}

fn side(value: &Value, key: &str) -> Result<u32, Refusal> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| (1..=MAX_SIDE).contains(n))
        .ok_or_else(|| Refusal::new("bad_size", format!("{key} is a whole number from 1 to {MAX_SIDE}")))
}

fn text(value: &Value, key: &str) -> Result<String, Refusal> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| Refusal::new("missing", format!("{key} is a string")))
}

fn number(value: &Value, key: &str) -> Result<f32, Refusal> {
    value
        .get(key)
        .and_then(Value::as_f64)
        .map(|n| n as f32)
        .ok_or_else(|| Refusal::new("missing", format!("{key} is a number")))
}

fn matrix(value: &Value) -> Result<[f32; 16], Refusal> {
    let refuse = || Refusal::new("bad_value", "transform is 16 finite numbers, column-major");
    let items = value.get("transform").and_then(Value::as_array).ok_or_else(refuse)?;
    if items.len() != 16 {
        return Err(refuse());
    }
    let mut m = [0.0f32; 16];
    for (slot, item) in m.iter_mut().zip(items) {
        let f = item.as_f64().ok_or_else(refuse)? as f32;
        if !f.is_finite() {
            return Err(refuse());
        }
        *slot = f;
    }
    Ok(m)
}

fn typed<T: for<'de> Deserialize<'de>>(value: &Value) -> Result<T, Refusal> {
    serde_json::from_value(value.clone()).map_err(|e| Refusal::new("bad_value", e.to_string()))
}

pub fn mesh(payload: &[u8]) -> Result<MeshData, Refusal> {
    let mesh: MeshData =
        serde_json::from_slice(payload).map_err(|e| Refusal::new("bad_mesh", e.to_string()))?;
    if mesh.vertices.len() % (VERTEX_FLOATS * 3) != 0 {
        return Err(Refusal::new(
            "bad_mesh",
            format!("vertices hold {VERTEX_FLOATS} floats a vertex, three vertices a triangle"),
        ));
    }
    let n = mesh.vertices.len() / VERTEX_FLOATS;
    if !mesh.surface.is_empty() && mesh.surface.len() != n * SURFACE_FLOATS {
        return Err(Refusal::new(
            "bad_mesh",
            format!("surface holds {SURFACE_FLOATS} floats a vertex (pattern, scale), or none"),
        ));
    }
    if mesh.lines.len() % 6 != 0 {
        return Err(Refusal::new("bad_mesh", "lines hold six floats a segment"));
    }
    if mesh.vertices.iter().chain(&mesh.lines).chain(&mesh.surface).any(|f| !f.is_finite()) {
        return Err(Refusal::new("bad_mesh", "a value is not finite"));
    }
    Ok(mesh)
}

pub fn op(head: &Header, payload: &[u8]) -> Result<Op, Refusal> {
    let v = &head.value;
    let name = v
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| Refusal::new("bad_header", "op is a string"))?;
    match name {
        "open" => {
            if v.get("protocol").and_then(Value::as_str) != Some(PROTOCOL) {
                return Err(Refusal::new("bad_protocol", format!("protocol must be {PROTOCOL}")));
            }
            Ok(Op::Open {
                width: side(v, "width")?,
                height: side(v, "height")?,
                title: v
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("garasu-scene")
                    .to_string(),
                visible: v.get("visible").and_then(Value::as_bool).unwrap_or(true),
            })
        }
        "mesh" => Ok(Op::Mesh {
            id: text(v, "id")?,
            mesh: mesh(payload)?,
        }),
        "remove" => Ok(Op::Remove { id: text(v, "id")? }),
        "scene" => Ok(Op::Scene(scene(payload)?)),
        "pose" => Ok(Op::Pose {
            id: text(v, "id")?,
            transform: matrix(v)?,
        }),
        "clear" => Ok(Op::Clear),
        "look" => {
            let look: Look = typed(v)?;
            look.check().map_err(|why| Refusal::new("bad_value", why))?;
            Ok(Op::Look(look))
        }
        "camera" => {
            let camera: Camera = typed(v)?;
            camera.check().map_err(|why| Refusal::new("bad_value", why))?;
            Ok(Op::Camera(camera))
        }
        "poll" => Ok(Op::Poll),
        "pick" => Ok(Op::Pick {
            x: number(v, "x")?,
            y: number(v, "y")?,
        }),
        "capture" => Ok(Op::Capture {
            path: text(v, "path")?,
            width: side(v, "width")?,
            height: side(v, "height")?,
        }),
        "cursor" => Ok(Op::Cursor {
            grab: v.get("grab").and_then(Value::as_bool).unwrap_or(false),
        }),
        "place" => Ok(Op::Place {
            x: f64::from(number(v, "x")?),
            y: f64::from(number(v, "y")?),
            width: f64::from(number(v, "width")?).max(1.0),
            height: f64::from(number(v, "height")?).max(1.0),
        }),
        "close" => Ok(Op::Close),
        other => Err(Refusal::new("unknown_op", format!("no op named {other}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(line: &str, payload: &[u8]) -> Result<Op, Refusal> {
        op(&header(line.as_bytes())?, payload)
    }

    #[test]
    fn open_needs_the_protocol_and_a_size() {
        assert!(matches!(
            parsed(r#"{"op":"open","protocol":"garasu-scene/1","width":640,"height":400}"#, b""),
            Ok(Op::Open { width: 640, height: 400, .. })
        ));
        assert_eq!(
            parsed(r#"{"op":"open","protocol":"garasu-canvas/1","width":1,"height":1}"#, b"")
                .unwrap_err()
                .name,
            "bad_protocol"
        );
        assert_eq!(
            parsed(r#"{"op":"open","protocol":"garasu-scene/1","width":0,"height":1}"#, b"")
                .unwrap_err()
                .name,
            "bad_size"
        );
    }

    #[test]
    fn a_mesh_is_whole_triangles_of_eleven_floats() {
        let tri: Vec<f32> = vec![0.0; VERTEX_FLOATS * 3];
        let ok = serde_json::to_vec(&json!({"vertices": tri, "lines": [0,0,0,1,1,1]})).unwrap();
        assert!(matches!(
            parsed(r#"{"op":"mesh","id":"a","bytes":1}"#, &ok),
            Ok(Op::Mesh { .. })
        ));
        let short = serde_json::to_vec(&json!({"vertices": [0.0, 1.0]})).unwrap();
        assert_eq!(parsed(r#"{"op":"mesh","id":"a"}"#, &short).unwrap_err().name, "bad_mesh");
    }

    #[test]
    fn look_and_camera_fill_what_is_left_out() {
        let Ok(Op::Look(look)) = parsed(r#"{"op":"look","exposure":1.5}"#, b"") else {
            panic!("look parses");
        };
        assert!((look.exposure - 1.5).abs() < 1e-6);
        assert_eq!(look.sun_dir, Look::default().sun_dir);
        assert_eq!(look.view, "raster");
        let Ok(Op::Look(path)) = parsed(r#"{"op":"look","view":"path","path_spp":4}"#, b"") else {
            panic!("a path look parses");
        };
        assert_eq!((path.view.as_str(), path.path_spp, path.path_bounces), ("path", 4, 8));
        let Ok(Op::Camera(cam)) = parsed(r#"{"op":"camera","eye":[1,2,3]}"#, b"") else {
            panic!("camera parses");
        };
        assert_eq!(cam.eye, [1.0, 2.0, 3.0]);
        assert_eq!(cam.up, [0.0, 1.0, 0.0]);
    }

    #[test]
    fn place_takes_a_frame_in_points() {
        assert!(matches!(
            parsed(r#"{"op":"place","x":600,"y":25,"width":590,"height":740}"#, b""),
            Ok(Op::Place { .. })
        ));
        assert_eq!(parsed(r#"{"op":"place","x":1}"#, b"").unwrap_err().name, "missing");
    }

    #[test]
    fn an_unknown_op_is_named() {
        assert_eq!(parsed(r#"{"op":"dance"}"#, b"").unwrap_err().name, "unknown_op");
    }

    #[test]
    fn a_pose_is_sixteen_numbers() {
        assert!(matches!(
            parsed(
                r#"{"op":"pose","id":"d","transform":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]}"#,
                b""
            ),
            Ok(Op::Pose { .. })
        ));
        let short = parsed(r#"{"op":"pose","id":"d","transform":[1,2]}"#, b"");
        assert_eq!(short.unwrap_err().name, "bad_value");
    }

    #[test]
    fn surface_rides_beside_each_vertex_and_defaults_plain() {
        let mesh = MeshData {
            vertices: vec![1.0; VERTEX_FLOATS * 3],
            lines: vec![],
            casts: true,
            glass: false,
            surface: vec![2.0, 0.5],
        };
        let g = mesh.interleaved();
        assert_eq!(g.len(), GPU_FLOATS * 3);
        assert_eq!(&g[VERTEX_FLOATS..GPU_FLOATS], &[2.0, 0.5]);
        assert_eq!(&g[GPU_FLOATS + VERTEX_FLOATS..GPU_FLOATS * 2], &[0.0, 1.0]);
    }

    #[test]
    fn a_look_without_the_new_knobs_still_reads() {
        let Ok(Op::Look(look)) = parsed(r#"{"op":"look","exposure":1.2,"lights":[{"at":[1,2,3]}]}"#, b"") else {
            panic!("look parses");
        };
        assert_eq!(look.tonemap, "aces");
        assert_eq!(look.lights[0].range, 5.0);
    }

    #[test]
    fn a_scene_reads_each_entry_and_refuses_only_the_bad_one() {
        let body = br#"{"shapes":{"slat":{"kind":"round_box","lo":[0,0,0],"hi":[0.1,3,0.16],"r":0.01},"flat":{"kind":"box","lo":[0,0,0],"hi":[1,0,1]}},"materials":{"wood":{"base":[0.5,0.3,0.2],"pattern":1}},"instances":{"slat-0":{"shape":"slat","material":"wood"}}}"#;
        let Ok(Op::Scene(sc)) = parsed(&format!(r#"{{"op":"scene","bytes":{}}}"#, body.len()), body) else {
            panic!("a scene parses");
        };
        assert_eq!(sc.shapes.len(), 1);
        assert_eq!(sc.refused.len(), 1);
        assert_eq!(sc.refused[0].0, "flat");
        assert_eq!(sc.materials[0].1.roughness, 0.5);
        assert_eq!(sc.instances[0].1.transform, IDENTITY);
    }

    #[test]
    fn a_look_naming_a_row_no_table_holds_is_refused() {
        let Ok(Op::Look(look)) = parsed(r#"{"op":"look","path_sky":"uniform","path_bsdf":"lambert"}"#, b"") else {
            panic!("rows the tables hold parse");
        };
        assert_eq!((look.path_sky.as_str(), look.path_bsdf.as_str()), ("uniform", "lambert"));
        assert_eq!(Look::default().path_sky, "physical");
        assert_eq!(Look::default().path_bsdf, "coat");
        for bad in [
            r#"{"op":"look","path_sky":"nebula"}"#,
            r#"{"op":"look","path_bsdf":"chrome"}"#,
            r#"{"op":"look","path_sky":"map"}"#,
            r#"{"op":"look","path_sky_strength":-1}"#,
        ] {
            assert_eq!(parsed(bad, b"").unwrap_err().name, "bad_value", "{bad}");
        }
    }

    #[test]
    fn a_material_sending_back_more_light_than_reaches_it_is_refused() {
        let body = br#"{"materials":{"snow":{"base":[1,1,1]},"glow":{"base":[1.2,0.5,0.5]},"dark":{"base":[-0.1,0,0]}}}"#;
        let Ok(Op::Scene(sc)) = parsed(&format!(r#"{{"op":"scene","bytes":{}}}"#, body.len()), body) else {
            panic!("a scene parses");
        };
        assert_eq!(sc.materials.len(), 1);
        assert_eq!(sc.materials[0].0, "snow");
        let mut refused: Vec<&str> = sc.refused.iter().map(|(id, _)| id.as_str()).collect();
        refused.sort_unstable();
        assert_eq!(refused, ["dark", "glow"]);
        assert!(sc.refused.iter().all(|(_, why)| why.contains("albedo")));
    }

    #[test]
    fn a_camera_lens_out_of_physics_is_refused() {
        let Ok(Op::Camera(cam)) = parsed(r#"{"op":"camera","fstop":2.8,"focus":3,"shutter":0.5,"eye_end":[1,2,3]}"#, b"") else {
            panic!("a lens parses");
        };
        assert_eq!((cam.fstop, cam.sensor, cam.at_end().eye), (2.8, 24.0, [1.0, 2.0, 3.0]));
        assert_eq!(Camera::default().lens_radius(), 0.0);
        for bad in [r#"{"op":"camera","fstop":-1}"#, r#"{"op":"camera","fstop":0.1}"#, r#"{"op":"camera","shutter":2}"#, r#"{"op":"camera","sensor":0}"#, r#"{"op":"camera","focus":-1}"#] {
            assert_eq!(parsed(bad, b"").unwrap_err().name, "bad_value", "{bad}");
        }
    }
}
