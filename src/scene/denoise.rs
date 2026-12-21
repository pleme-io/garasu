use std::ffi::CString;

pub const LIBRARY_VARIABLE: &str = "GARASU_OIDN";

#[cfg(target_os = "macos")]
pub const LIBRARY_NAME: &str = "libOpenImageDenoise.2.dylib";
#[cfg(not(target_os = "macos"))]
pub const LIBRARY_NAME: &str = "libOpenImageDenoise.so.2";

/// What the denoiser did to the last path frame.
#[derive(Clone, Debug, PartialEq)]
pub enum Denoised {
    Off,
    Absent { library: String, why: String },
    Failed { why: String },
    Applied { samples: u32, millis: f64 },
}

/// The library a look names: its own path, else `GARASU_OIDN`, else the
/// platform's name for Open Image Denoise on the loader's search path.
#[must_use]
pub fn library(named: &str) -> String {
    if !named.is_empty() {
        return named.to_string();
    }
    std::env::var(LIBRARY_VARIABLE)
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| LIBRARY_NAME.to_string())
}

/// Open Image Denoise on its CPU device, or why it is absent.
pub struct Denoiser {
    pub library: String,
    seam: Result<seam::Oidn, String>,
}

/// The guides of one frame, per pixel from the top row: the first hit's
/// albedo and its shading normal, means over the frame's samples.
pub struct Guides<'a> {
    pub albedo: &'a [[f32; 3]],
    pub normal: &'a [[f32; 3]],
}

impl Denoiser {
    #[must_use]
    pub fn open(library: &str) -> Denoiser {
        let seam = CString::new(library)
            .map_err(|_| format!("{library:?} holds a NUL"))
            .and_then(|path| seam::Oidn::open(&path).ok_or_else(|| format!("{library} does not load as Open Image Denoise")));
        Denoiser { library: library.to_string(), seam }
    }

    /// Why the library is absent, if it is.
    #[must_use]
    pub fn absent(&self) -> Option<&str> {
        self.seam.as_ref().err().map(String::as_str)
    }

    /// The RT filter over an HDR colour at `size`, guided by albedo and
    /// normal; the denoised colour, or the device's error. A frame with no
    /// light has no noise and comes back as it went in.
    pub fn run(&self, size: (u32, u32), color: &[[f32; 3]], guides: &Guides<'_>) -> Result<Vec<[f32; 3]>, String> {
        let oidn = self.seam.as_ref().map_err(Clone::clone)?;
        let pixels = size.0 as usize * size.1 as usize;
        if color.len() != pixels || guides.albedo.len() != pixels || guides.normal.len() != pixels {
            return Err(format!("a {}x{} frame holds {pixels} pixels in each image", size.0, size.1));
        }
        if color.iter().all(|c| *c == [0.0; 3]) {
            return Ok(color.to_vec());
        }
        let mut out = vec![[0.0f32; 3]; pixels];
        oidn.filter(size, color, guides.albedo, guides.normal, &mut out)?;
        Ok(out)
    }
}

#[allow(unsafe_code)]
mod seam {
    use std::ffi::{CStr, c_char, c_int, c_void};

    type Device = *mut c_void;
    type Filter = *mut c_void;

    const RTLD_NOW: c_int = 2;
    #[cfg(target_os = "macos")]
    const RTLD_LOCAL: c_int = 4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_LOCAL: c_int = 0;
    const CPU: c_int = 1;
    const FLOAT3: c_int = 3;

    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    struct Api {
        new_device: extern "C" fn(c_int) -> Device,
        commit_device: extern "C" fn(Device),
        device_error: extern "C" fn(Device, *mut *const c_char) -> c_int,
        new_filter: extern "C" fn(Device, *const c_char) -> Filter,
        set_image: extern "C" fn(Filter, *const c_char, *mut c_void, c_int, usize, usize, usize, usize, usize),
        set_bool: extern "C" fn(Filter, *const c_char, bool),
        commit_filter: extern "C" fn(Filter),
        execute_filter: extern "C" fn(Filter),
        release_filter: extern "C" fn(Filter),
    }

    pub(super) struct Oidn {
        api: Api,
        device: Device,
    }

    unsafe impl Send for Oidn {}

    fn symbol<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        let found = unsafe { dlsym(handle, name.as_ptr()) };
        (!found.is_null()).then(|| unsafe { std::mem::transmute_copy::<*mut c_void, T>(&found) })
    }

    impl Oidn {
        pub(super) fn open(path: &CStr) -> Option<Oidn> {
            let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                return None;
            }
            let api = Api {
                new_device: symbol(handle, c"oidnNewDevice")?,
                commit_device: symbol(handle, c"oidnCommitDevice")?,
                device_error: symbol(handle, c"oidnGetDeviceError")?,
                new_filter: symbol(handle, c"oidnNewFilter")?,
                set_image: symbol(handle, c"oidnSetSharedFilterImage")?,
                set_bool: symbol(handle, c"oidnSetFilterBool")?,
                commit_filter: symbol(handle, c"oidnCommitFilter")?,
                execute_filter: symbol(handle, c"oidnExecuteFilter")?,
                release_filter: symbol(handle, c"oidnReleaseFilter")?,
            };
            let device = (api.new_device)(CPU);
            if device.is_null() {
                return None;
            }
            (api.commit_device)(device);
            let oidn = Oidn { api, device };
            oidn.error().is_none().then_some(oidn)
        }

        fn error(&self) -> Option<String> {
            let mut message: *const c_char = std::ptr::null();
            let code = (self.api.device_error)(self.device, &raw mut message);
            (code != 0).then(|| {
                let text = if message.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned()
                };
                format!("Open Image Denoise error {code}: {text}")
            })
        }

        pub(super) fn filter(
            &self,
            size: (u32, u32),
            color: &[[f32; 3]],
            albedo: &[[f32; 3]],
            normal: &[[f32; 3]],
            out: &mut [[f32; 3]],
        ) -> Result<(), String> {
            let (w, h) = (size.0 as usize, size.1 as usize);
            let filter = (self.api.new_filter)(self.device, c"RT".as_ptr());
            if filter.is_null() {
                return Err(self.error().unwrap_or_else(|| "the RT filter was not made".into()));
            }
            let image = |name: &CStr, data: *mut c_void| (self.api.set_image)(filter, name.as_ptr(), data, FLOAT3, w, h, 0, 12, 12 * w);
            image(c"color", color.as_ptr().cast_mut().cast());
            image(c"albedo", albedo.as_ptr().cast_mut().cast());
            image(c"normal", normal.as_ptr().cast_mut().cast());
            image(c"output", out.as_mut_ptr().cast());
            (self.api.set_bool)(filter, c"hdr".as_ptr(), true);
            (self.api.commit_filter)(filter);
            (self.api.execute_filter)(filter);
            let error = self.error();
            (self.api.release_filter)(filter);
            error.map_or(Ok(()), Err)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_library_that_is_not_there_is_absent_by_name() {
        let d = Denoiser::open("/nonexistent/libOpenImageDenoise.dylib");
        assert_eq!(d.absent(), Some("/nonexistent/libOpenImageDenoise.dylib does not load as Open Image Denoise"));
        let guides = Guides { albedo: &[[0.0; 3]], normal: &[[0.0; 3]] };
        assert!(d.run((1, 1), &[[1.0; 3]], &guides).is_err());
    }

    #[test]
    fn the_look_names_the_library_before_the_environment() {
        assert_eq!(library("/x/liboidn.dylib"), "/x/liboidn.dylib");
        assert!(!library("").is_empty());
    }
}
