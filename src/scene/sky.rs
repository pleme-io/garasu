use std::f64::consts::PI;

/// An environment as the tracer reads it: radiance per texel of an
/// equirectangular map, the top row looking straight up.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvMap {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<[f32; 3]>,
}

/// A Radiance RGBE (`.hdr`) file read into an environment: flat or
/// run-length scanlines, `-Y h +X w` orientation.
pub fn read_hdr(bytes: &[u8]) -> Result<EnvMap, String> {
    let mut at = 0;
    let mut line = || {
        let start = at;
        while at < bytes.len() && bytes[at] != b'\n' {
            at += 1;
        }
        let text = String::from_utf8_lossy(&bytes[start..at]).into_owned();
        at = (at + 1).min(bytes.len());
        (text, at)
    };
    let (magic, _) = line();
    if !magic.starts_with("#?RADIANCE") && !magic.starts_with("#?RGBE") {
        return Err("an .hdr file starts #?RADIANCE".into());
    }
    let mut format = false;
    loop {
        let (text, end) = line();
        if text.trim().is_empty() {
            break;
        }
        if end >= bytes.len() {
            return Err("an .hdr header ends with a blank line".into());
        }
        format |= text.trim() == "FORMAT=32-bit_rle_rgbe";
    }
    if !format {
        return Err("only FORMAT=32-bit_rle_rgbe is read".into());
    }
    let (size, data) = line();
    let parts: Vec<&str> = size.split_whitespace().collect();
    let (height, width) = match parts.as_slice() {
        ["-Y", h, "+X", w] => (
            h.parse::<u32>().map_err(|e| e.to_string())?,
            w.parse::<u32>().map_err(|e| e.to_string())?,
        ),
        _ => return Err(format!("only -Y h +X w maps are read, not {size:?}")),
    };
    if width == 0 || height == 0 || width > 1 << 15 || height > 1 << 15 {
        return Err(format!("a {width}x{height} map is out of range"));
    }
    let mut rgb = Vec::with_capacity((width * height) as usize);
    let mut at = data;
    let mut row = vec![[0u8; 4]; width as usize];
    for y in 0..height {
        let next = bytes.get(at..at + 4).ok_or_else(|| format!("scanline {y} is cut short"))?;
        if (8..0x8000).contains(&width) && next[0] == 2 && next[1] == 2 && next[2] & 0x80 == 0 {
            if (u32::from(next[2]) << 8 | u32::from(next[3])) != width {
                return Err(format!("scanline {y} names another width"));
            }
            at += 4;
            for c in 0..4 {
                let mut x = 0usize;
                while x < width as usize {
                    let count = *bytes.get(at).ok_or_else(|| format!("scanline {y} is cut short"))? as usize;
                    at += 1;
                    if count > 128 {
                        let run = count - 128;
                        let value = *bytes.get(at).ok_or_else(|| format!("scanline {y} is cut short"))?;
                        at += 1;
                        if run == 0 || x + run > width as usize {
                            return Err(format!("scanline {y} runs past its width"));
                        }
                        row[x..x + run].iter_mut().for_each(|p| p[c] = value);
                        x += run;
                    } else {
                        if count == 0 || x + count > width as usize {
                            return Err(format!("scanline {y} runs past its width"));
                        }
                        let literal = bytes.get(at..at + count).ok_or_else(|| format!("scanline {y} is cut short"))?;
                        for (p, v) in row[x..x + count].iter_mut().zip(literal) {
                            p[c] = *v;
                        }
                        at += count;
                        x += count;
                    }
                }
            }
        } else {
            let flat = bytes
                .get(at..at + 4 * width as usize)
                .ok_or_else(|| format!("scanline {y} is cut short"))?;
            for (p, v) in row.iter_mut().zip(flat.chunks_exact(4)) {
                p.copy_from_slice(v);
            }
            at += 4 * width as usize;
        }
        rgb.extend(row.iter().map(|p| rgbe(*p)));
    }
    Ok(EnvMap { width, height, rgb })
}

fn rgbe(p: [u8; 4]) -> [f32; 3] {
    if p[3] == 0 {
        return [0.0; 3];
    }
    let f = 2f32.powi(i32::from(p[3]) - 136);
    [f32::from(p[0]) * f, f32::from(p[1]) * f, f32::from(p[2]) * f]
}

/// Write an environment as a flat RGBE file.
#[must_use]
pub fn write_hdr(map: &EnvMap) -> Vec<u8> {
    let mut out = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {} +X {}\n", map.height, map.width).into_bytes();
    for c in &map.rgb {
        let m = c[0].max(c[1]).max(c[2]);
        if m < 1e-32 {
            out.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        let e = m.log2().floor() as i32 + 1;
        let f = 256.0 / 2f32.powi(e);
        out.extend_from_slice(&[
            (c[0] * f).min(255.0) as u8,
            (c[1] * f).min(255.0) as u8,
            (c[2] * f).min(255.0) as u8,
            (e + 128).clamp(0, 255) as u8,
        ]);
    }
    out
}

fn luminance(c: [f32; 3]) -> f64 {
    0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
}

impl EnvMap {
    /// The polar angle from straight up at the centre of row `y`.
    #[must_use]
    pub fn theta(&self, y: f64) -> f64 {
        PI * (y + 0.5) / f64::from(self.height)
    }

    /// The direction a texel centre looks along, the map turned by
    /// `rotation` radians: `x = sin t cos p, y = cos t, z = sin t sin p`.
    #[must_use]
    pub fn direction(&self, x: f64, y: f64, rotation: f64) -> [f64; 3] {
        let t = self.theta(y);
        let p = 2.0 * PI * (x + 0.5) / f64::from(self.width) + rotation;
        [t.sin() * p.cos(), t.cos(), t.sin() * p.sin()]
    }

    /// Each texel's share of the map's power as importance sampling draws
    /// it, luminance times the sine of its polar angle, and the sum.
    #[must_use]
    pub fn weights(&self) -> (Vec<f64>, f64) {
        let w = self.width as usize;
        let weights: Vec<f64> = self
            .rgb
            .iter()
            .enumerate()
            .map(|(i, c)| luminance(*c) * self.theta((i / w) as f64).sin())
            .collect();
        let total = weights.iter().sum();
        (weights, total)
    }

    /// The storage the kernel reads: per texel its radiance and the chance
    /// a draw lands in it, then the marginal CDF over rows and every row's
    /// conditional CDF.
    #[must_use]
    pub fn tables(&self) -> (Vec<[f32; 4]>, Vec<f32>) {
        let (w, h) = (self.width as usize, self.height as usize);
        let (weights, total) = self.weights();
        let share = |x: f64| if total > 0.0 { x / total } else { 0.0 };
        let texels = self
            .rgb
            .iter()
            .zip(&weights)
            .map(|(c, wt)| [c[0], c[1], c[2], share(*wt) as f32])
            .collect();
        let mut cdf = vec![0.0f32; h + h * w];
        let mut rows = 0.0;
        for y in 0..h {
            let row = &weights[y * w..(y + 1) * w];
            let sum: f64 = row.iter().sum();
            let mut acc = 0.0;
            for (x, v) in row.iter().enumerate() {
                acc += v;
                cdf[h + y * w + x] = if sum > 0.0 { (acc / sum) as f32 } else { (x + 1) as f32 / w as f32 };
            }
            cdf[h + y * w + w - 1] = 1.0;
            rows += sum;
            cdf[y] = share(rows) as f32;
        }
        if total > 0.0 {
            cdf[h - 1] = 1.0;
        }
        (texels, cdf)
    }

    /// The irradiance on a plate facing straight up, the map read texel by
    /// texel as constant: each texel's radiance times the integral of the
    /// cosine over the part of it above the horizon.
    #[must_use]
    pub fn irradiance_up(&self) -> [f64; 3] {
        let (w, h) = (self.width as usize, self.height as usize);
        let dphi = 2.0 * PI / w as f64;
        let mut e = [0.0; 3];
        for y in 0..h {
            let t0 = PI * y as f64 / h as f64;
            let t1 = (PI * (y + 1) as f64 / h as f64).min(PI / 2.0);
            if t1 <= t0 {
                break;
            }
            let band = dphi * (t1.sin().powi(2) - t0.sin().powi(2)) / 2.0;
            for c in &self.rgb[y * w..(y + 1) * w] {
                for k in 0..3 {
                    e[k] += f64::from(c[k]) * band;
                }
            }
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(w: u32, h: u32, f: impl Fn(u32, u32) -> [f32; 3]) -> EnvMap {
        EnvMap { width: w, height: h, rgb: (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| f(x, y)).collect() }
    }

    #[test]
    fn a_flat_file_reads_back_what_was_written_to_rgbe_precision() {
        let m = map(16, 8, |x, y| [x as f32 * 0.25 + 0.01, y as f32 * 3.0, if x == 3 { 5000.0 } else { 0.0 }]);
        let back = read_hdr(&write_hdr(&m)).expect("a flat file reads");
        assert_eq!((back.width, back.height), (16, 8));
        for (a, b) in m.rgb.iter().zip(&back.rgb) {
            for k in 0..3 {
                let m = a[0].max(a[1]).max(a[2]);
                assert!((a[k] - b[k]).abs() <= m / 128.0 + 1e-6, "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn a_run_length_scanline_reads() {
        let mut bytes = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n".to_vec();
        bytes.extend_from_slice(&[2, 2, 0, 8]);
        bytes.extend_from_slice(&[136, 128]);
        bytes.extend_from_slice(&[4, 1, 2, 3, 4, 132, 0]);
        bytes.extend_from_slice(&[136, 0]);
        bytes.extend_from_slice(&[136, 129]);
        let m = read_hdr(&bytes).expect("a run-length scanline reads");
        assert_eq!(m.rgb.len(), 8);
        assert_eq!(m.rgb[0], [1.0, 1.0 / 128.0, 0.0]);
        assert_eq!(m.rgb[7], [1.0, 0.0, 0.0]);
        assert!(read_hdr(&bytes[..bytes.len() - 3]).is_err());
        assert!(read_hdr(b"P6\n").is_err());
    }

    #[test]
    fn a_uniform_map_lights_an_upward_plate_with_pi_times_its_radiance() {
        let m = map(64, 32, |_, _| [2.0, 1.0, 0.5]);
        let e = m.irradiance_up();
        for (k, want) in [2.0, 1.0, 0.5].iter().enumerate() {
            assert!((e[k] - want * PI).abs() < 1e-9, "{e:?}");
        }
        let (texels, cdf) = m.tables();
        let shares: f64 = texels.iter().map(|t| f64::from(t[3])).sum();
        assert!((shares - 1.0).abs() < 1e-5);
        assert_eq!(cdf[31], 1.0);
        assert!(cdf[..32].windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn a_black_map_has_no_shares_and_a_whole_cdf() {
        let (texels, cdf) = map(8, 4, |_, _| [0.0; 3]).tables();
        assert!(texels.iter().all(|t| t[3] == 0.0));
        assert!(cdf.iter().all(|c| c.is_finite()));
    }
}
