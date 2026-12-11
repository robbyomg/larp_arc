//! Intel XeSS in place of the title's FidelityFX upscaler: the fourth answer
//! of [`crate::dlss`], evaluated as DLSS is, on the title's command list.
//!
//! Intel's `libxess.dll` is not part of larp (its licence): it is read from
//! `LARP_XESS_PATH`, else from beside `larp.exe`. Its D3D12 entry points are
//! called by export name. XeSS takes the title's colour, motion vectors,
//! depth, exposure and output as host copies, the same inputs DLSS takes.

use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW};

use crate::dlss::{FFX_AUTO_EXPOSURE, FFX_DEPTH_INVERTED, FFX_DISPLAY_RESOLUTION_MV, FFX_HDR, FFX_MV_JITTERED};
use crate::object::This;

/// The card's time in a dispatch of XeSS goes under this (`crate::cardzones`).
pub(crate) const CARD_UPSCALING: &str = "layer: XeSS upscaling";

/// `xess_result_t`: 0 and the warnings (positive) succeed.
const SUCCESS: i32 = 0;

/// `xess_quality_settings_t` values.
const QUALITY_ULTRA_PERFORMANCE: i32 = 100;
const QUALITY_PERFORMANCE: i32 = 101;
const QUALITY_BALANCED: i32 = 102;
const QUALITY_QUALITY: i32 = 103;
const QUALITY_ULTRA_QUALITY: i32 = 104;
const QUALITY_AA: i32 = 106;

/// `xess_init_flags_t`.
const INIT_HIGH_RES_MV: u32 = 1 << 0;
const INIT_INVERTED_DEPTH: u32 = 1 << 1;
const INIT_EXPOSURE_SCALE_TEXTURE: u32 = 1 << 2;
const INIT_JITTERED_MV: u32 = 1 << 7;
const INIT_ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

/// `xess_2d_t`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Size2 {
    x: u32,
    y: u32,
}

/// `xess_d3d12_init_params_t` (packed to 8, as the SDK's own layout).
#[repr(C)]
struct InitParams {
    output: Size2,
    quality: i32,
    flags: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
}

/// `xess_d3d12_execute_params_t` (packed to 8, as the SDK's own layout).
#[repr(C)]
struct ExecuteParams {
    color: *mut c_void,
    velocity: *mut c_void,
    depth: *mut c_void,
    exposure: *mut c_void,
    responsive_mask: *mut c_void,
    output: *mut c_void,
    jitter_x: f32,
    jitter_y: f32,
    exposure_scale: f32,
    reset_history: u32,
    input_width: u32,
    input_height: u32,
    color_base: Size2,
    velocity_base: Size2,
    depth_base: Size2,
    responsive_mask_base: Size2,
    reserved: Size2,
    output_base: Size2,
    descriptor_heap: *mut c_void,
    descriptor_heap_offset: u32,
}

const _: () = {
    assert!(std::mem::size_of::<InitParams>() == 64);
    assert!(std::mem::size_of::<ExecuteParams>() == 136);
    assert!(std::mem::offset_of!(ExecuteParams, output_base) == 112);
    assert!(std::mem::offset_of!(ExecuteParams, descriptor_heap) == 120);
};

/// `xess_version_t`.
#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

type CreateContext = unsafe extern "system" fn(device: *mut c_void, handle: *mut *mut c_void) -> i32;
type Init = unsafe extern "system" fn(handle: *mut c_void, params: *const InitParams) -> i32;
type Execute = unsafe extern "system" fn(handle: *mut c_void, list: *mut c_void, params: *const ExecuteParams) -> i32;
type Destroy = unsafe extern "system" fn(handle: *mut c_void) -> i32;
type SetVelocityScale = unsafe extern "system" fn(handle: *mut c_void, x: f32, y: f32) -> i32;
type GetVersion = unsafe extern "system" fn(version: *mut Version) -> i32;

/// The runtime's entry points, and its version.
pub(crate) struct Api {
    create: CreateContext,
    init: Init,
    execute: Execute,
    destroy: Destroy,
    set_velocity_scale: SetVelocityScale,
    version: String,
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();

/// The runtime, loaded at the first ask. Err: why it is not there.
pub(crate) fn api() -> Result<&'static Api, String> {
    match API.get_or_init(load) {
        Ok(api) => Ok(api),
        Err(why) => Err(why.clone()),
    }
}

/// The version of the loaded runtime, for the menu and the log.
pub(crate) fn version() -> Option<&'static str> {
    api().ok().map(|api| api.version.as_str())
}

/// `libxess.dll`: in `LARP_XESS_PATH`'s folder, else beside `larp.exe`.
fn dll_path() -> Result<String, String> {
    let folder = match larp_core::config::env_path("LARP_XESS_PATH").and_then(|p| p.to_str().map(str::to_owned)) {
        Some(folder) => folder,
        None => {
            let exe = std::env::current_exe().map_err(|e| format!("the executable's folder is not known ({e})"))?;
            exe.parent().ok_or("the executable has no folder")?.display().to_string()
        }
    };
    Ok(format!(r"{}\libxess.dll", folder.trim_end_matches(['\\', '/'])))
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn load() -> Result<Api, String> {
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x8;
    let path = dll_path()?;
    let w = wide(&path);
    // SAFETY: a terminated path; no file handle.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("{path} could not be loaded (put libxess.dll beside larp.exe, or set LARP_XESS_PATH)"));
    }
    let export = |name: &CStr| -> Result<usize, String> {
        // SAFETY: a loaded module and a terminated name.
        match unsafe { GetProcAddress(module, name.as_ptr().cast()) } {
            Some(f) => Ok(f as usize),
            None => Err(format!("{path} has no {}", name.to_string_lossy())),
        }
    };
    // SAFETY (all transmutes): the SDK's signatures, `xess_d3d12.h` and `xess.h`.
    let api = unsafe {
        Api {
            create: std::mem::transmute::<usize, CreateContext>(export(c"xessD3D12CreateContext")?),
            init: std::mem::transmute::<usize, Init>(export(c"xessD3D12Init")?),
            execute: std::mem::transmute::<usize, Execute>(export(c"xessD3D12Execute")?),
            destroy: std::mem::transmute::<usize, Destroy>(export(c"xessDestroyContext")?),
            set_velocity_scale: std::mem::transmute::<usize, SetVelocityScale>(export(c"xessSetVelocityScale")?),
            version: {
                let get = std::mem::transmute::<usize, GetVersion>(export(c"xessGetVersion")?);
                let mut v = Version::default();
                if get(&mut v) != SUCCESS {
                    return Err(format!("{path}: xessGetVersion failed"));
                }
                format!("{}.{}.{}", v.major, v.minor, v.patch)
            },
        }
    };
    tracing::info!(version = %api.version, path = %path, "XeSS: libxess.dll loaded");
    Ok(api)
}

/// The quality setting whose scale is nearest the title's render size,
/// as a part of the output's (`render` over `upscale`).
fn quality_for(render: [u32; 2], upscale: [u32; 2]) -> i32 {
    const PRESETS: [(f32, i32); 6] = [
        (1.0 / 3.0, QUALITY_ULTRA_PERFORMANCE),
        (0.5, QUALITY_PERFORMANCE),
        (0.58, QUALITY_BALANCED),
        (2.0 / 3.0, QUALITY_QUALITY),
        (0.77, QUALITY_ULTRA_QUALITY),
        (1.0, QUALITY_AA),
    ];
    let scale = render[0] as f32 / upscale[0].max(1) as f32;
    PRESETS
        .iter()
        .min_by(|a, b| (a.0 - scale).abs().total_cmp(&(b.0 - scale).abs()))
        .map_or(QUALITY_QUALITY, |p| p.1)
}

/// The XeSS init flags for the title's context flags, and whether it
/// gives an exposure texture or lets XeSS find the exposure.
fn init_flags(ctx_flags: u32, exposure: bool) -> u32 {
    let auto = ctx_flags & FFX_AUTO_EXPOSURE != 0 || !exposure;
    [
        (ctx_flags & FFX_DISPLAY_RESOLUTION_MV != 0, INIT_HIGH_RES_MV),
        (ctx_flags & FFX_DEPTH_INVERTED != 0, INIT_INVERTED_DEPTH),
        (ctx_flags & FFX_MV_JITTERED != 0, INIT_JITTERED_MV),
        (exposure, INIT_EXPOSURE_SCALE_TEXTURE),
        (auto, INIT_ENABLE_AUTOEXPOSURE),
    ]
    .into_iter()
    .filter(|(on, _)| *on)
    .fold(0, |flags, (_, bit)| flags | bit)
}

/// What a XeSS context is made for; a new one when any of it changes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    render: [u32; 2],
    upscale: [u32; 2],
    quality: i32,
    flags: u32,
}

/// A XeSS context: destroyed when the last share goes, which is after the
/// lists that ran it ([`crate::host::HostList::hold`]).
struct Feature {
    handle: *mut c_void,
    key: Key,
}

// SAFETY: the handle is used by the title's render thread only, through
// [`Context`]; XeSS's calls for it are made in order.
unsafe impl Send for Feature {}
// SAFETY: as above.
unsafe impl Sync for Feature {}

impl Drop for Feature {
    fn drop(&mut self) {
        let Ok(api) = api() else { return };
        // SAFETY: a context made by `Feature::make`, used by nothing still to run.
        let result = unsafe { (api.destroy)(self.handle) };
        if result != SUCCESS {
            tracing::warn!(result, "XeSS: a context could not be destroyed");
        }
    }
}

impl Feature {
    fn make(key: Key) -> Result<Self, String> {
        let api = api()?;
        let host = crate::host::host().ok_or("no host device")?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: the host's device and a slot for the handle.
        let result = unsafe { (api.create)(host.device.as_raw(), &mut handle) };
        if result != SUCCESS || handle.is_null() {
            return Err(format!("xessD3D12CreateContext returned {result}"));
        }
        let feature = Feature { handle, key };
        let params = InitParams {
            output: Size2 { x: key.upscale[0], y: key.upscale[1] },
            quality: key.quality,
            flags: key.flags,
            creation_node_mask: 0,
            visible_node_mask: 0,
            temp_buffer_heap: std::ptr::null_mut(),
            buffer_heap_offset: 0,
            temp_texture_heap: std::ptr::null_mut(),
            texture_heap_offset: 0,
            pipeline_library: std::ptr::null_mut(),
        };
        // SAFETY: the handle made above and the parameters, alive for the call.
        let result = unsafe { (api.init)(feature.handle, &params) };
        if result != SUCCESS {
            // Destroyed by `Drop` with the handle.
            return Err(format!("xessD3D12Init returned {result}"));
        }
        Ok(feature)
    }
}

/// The XeSS side of a title's upscaler context: the current feature, and
/// what could not be made, not tried again.
pub(crate) struct Context {
    feature: Mutex<Option<Arc<Feature>>>,
    refused: Mutex<Option<Key>>,
}

/// Since the start: dispatches recorded, dispatches with nothing recorded,
/// failed evaluations.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

impl Context {
    pub(crate) fn new() -> Self {
        Context { feature: Mutex::new(None), refused: Mutex::new(None) }
    }

    /// The feature for `key`, made if the current one is not for it.
    fn feature(&self, key: Key) -> Result<Arc<Feature>, String> {
        let mut slot = self.feature.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(current) = slot.as_ref().filter(|f| f.key == key) {
            return Ok(current.clone());
        }
        if *self.refused.lock().unwrap_or_else(|e| e.into_inner()) == Some(key) {
            return Err("not made for these sizes (said before)".to_owned());
        }
        match Feature::make(key) {
            Ok(feature) => {
                let feature = Arc::new(feature);
                tracing::info!(
                    render = format_args!("{}x{}", key.render[0], key.render[1]),
                    upscale = format_args!("{}x{}", key.upscale[0], key.upscale[1]),
                    quality = key.quality,
                    flags = format_args!("{:#x}", key.flags),
                    "XeSS: context made"
                );
                *slot = Some(feature.clone());
                Ok(feature)
            }
            Err(why) => {
                *self.refused.lock().unwrap_or_else(|e| e.into_inner()) = Some(key);
                Err(why)
            }
        }
    }
}

/// The title's dispatch, read as [`crate::dlss::dispatch`] reads it.
pub(crate) struct Dispatch {
    pub(crate) title_list: This,
    pub(crate) color: This,
    pub(crate) depth: This,
    pub(crate) vectors: This,
    pub(crate) exposure: This,
    pub(crate) output: This,
    pub(crate) jitter: [f32; 2],
    pub(crate) vectors_scale: [f32; 2],
    pub(crate) render: [u32; 2],
    pub(crate) upscale: [u32; 2],
    pub(crate) pre_exposure: f32,
    pub(crate) reset: bool,
    pub(crate) planes: [f32; 2],
    pub(crate) fov: f32,
    /// The title's context flags.
    pub(crate) flags: u32,
}

/// Records XeSS on the title's list where the dispatch stands. True when
/// it was recorded.
pub(crate) fn dispatch(ctx: &Context, d: &Dispatch) -> bool {
    let _zone = larp_tracy::zone!("upscaler: XeSS evaluate");
    let Ok(api) = api() else { return false };
    let mut ok = false;
    let mut ran = false;
    crate::list::with_state(d.title_list, |list, state| {
        ran = true;
        let found = (
            crate::dlss::input_resource(list, d.color),
            crate::dlss::input_resource(list, d.depth),
            crate::dlss::input_resource(list, d.vectors),
            crate::dlss::output_resource(list, d.output),
        );
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = found.0.is_some(),
                    depth = found.1.is_some(),
                    motion_vectors = found.2.is_some(),
                    output = found.3.is_some(),
                    "XeSS: a dispatch recorded nothing; a resource the title named has no host copy (false), and the \
                     output keeps what it had (said once; counted)"
                );
            }
            return;
        };
        let exposure = crate::dlss::input_resource(list, d.exposure);
        let key = Key {
            render: d.render,
            upscale: d.upscale,
            quality: quality_for(d.render, d.upscale),
            flags: init_flags(d.flags, exposure.is_some()),
        };
        let feature = match ctx.feature(key) {
            Ok(feature) => feature,
            Err(why) => {
                SKIPPED.fetch_add(1, Relaxed);
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    tracing::error!(why, "XeSS: no context for the title's upscaler dispatch; the output keeps what it had (said once; counted)");
                }
                return;
            }
        };
        // Scale 0 is the title's "no scale", as DLSS reads it.
        let scale = |s: f32| if s == 0.0 { 1.0 } else { s };
        // SAFETY: a live context of ours; set between its calls on this thread.
        unsafe {
            (api.set_velocity_scale)(feature.handle, scale(d.vectors_scale[0]), scale(d.vectors_scale[1]));
        }
        // The pre-exposure the title scaled its colour by, which XeSS's
        // exposure scale multiplies back in.
        let exposure_scale = if d.pre_exposure.is_finite() && d.pre_exposure > 0.0 { d.pre_exposure } else { 1.0 };
        let params = ExecuteParams {
            color: color.as_raw(),
            velocity: vectors.as_raw(),
            depth: depth.as_raw(),
            exposure: exposure.map_or(std::ptr::null_mut(), |e| e.as_raw()),
            responsive_mask: std::ptr::null_mut(),
            output: out.as_raw(),
            jitter_x: d.jitter[0],
            jitter_y: d.jitter[1],
            exposure_scale,
            reset_history: u32::from(d.reset),
            input_width: d.render[0],
            input_height: d.render[1],
            color_base: Size2 { x: 0, y: 0 },
            velocity_base: Size2 { x: 0, y: 0 },
            depth_base: Size2 { x: 0, y: 0 },
            responsive_mask_base: Size2 { x: 0, y: 0 },
            reserved: Size2 { x: 0, y: 0 },
            output_base: Size2 { x: 0, y: 0 },
            descriptor_heap: std::ptr::null_mut(),
            descriptor_heap_offset: 0,
        };
        crate::cardzones::own(list, CARD_UPSCALING);
        // SAFETY: an open host list, live host resources and the feature.
        let result = unsafe { (api.execute)(feature.handle, list.list.as_raw(), &params) };
        // XeSS left the list in a state of its own.
        state.after_foreign(list);
        // The list's run needs the context: released only after it.
        list.hold(Box::new(feature));
        if result >= SUCCESS {
            EVALUATED.fetch_add(1, Relaxed);
            crate::sharpen::record(list, state, out.as_raw(), d.flags & FFX_HDR != 0);
            crate::dlssfg::dispatched(
                list,
                d.title_list,
                &crate::dlssfg::Dispatched {
                    depth: d.depth,
                    vectors: d.vectors,
                    render: d.render,
                    upscale: d.upscale,
                    vectors_scale: d.vectors_scale,
                    jitter: d.jitter,
                    reset: d.reset,
                    planes: d.planes,
                    fov: d.fov,
                    depth_inverted: d.flags & FFX_DEPTH_INVERTED != 0,
                    vectors_jittered: d.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: d.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                },
            );
            ok = true;
        } else {
            FAILED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::error!(result, "XeSS: evaluating failed; the title's upscaled picture is not written (said once; counted)");
            }
        }
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::{init_flags, quality_for, INIT_ENABLE_AUTOEXPOSURE, INIT_EXPOSURE_SCALE_TEXTURE, INIT_HIGH_RES_MV};
    use super::{QUALITY_AA, QUALITY_BALANCED, QUALITY_PERFORMANCE, QUALITY_QUALITY, QUALITY_ULTRA_PERFORMANCE, QUALITY_ULTRA_QUALITY};
    use crate::dlss::{FFX_AUTO_EXPOSURE, FFX_DISPLAY_RESOLUTION_MV};

    #[test]
    fn quality_follows_the_title_render_scale() {
        let out = [2560, 1440];
        let at = |w: u32, h: u32| quality_for([w, h], out);
        assert_eq!(at(2560, 1440), QUALITY_AA);
        assert_eq!(at(1980, 1080), QUALITY_ULTRA_QUALITY);
        assert_eq!(at(1707, 960), QUALITY_QUALITY);
        assert_eq!(at(1485, 835), QUALITY_BALANCED);
        assert_eq!(at(1280, 720), QUALITY_PERFORMANCE);
        assert_eq!(at(853, 480), QUALITY_ULTRA_PERFORMANCE);
    }

    #[test]
    fn init_flags_follow_the_title_context() {
        assert_eq!(init_flags(0, true), 0);
        assert_eq!(init_flags(FFX_DISPLAY_RESOLUTION_MV, true), INIT_HIGH_RES_MV);
        // No exposure texture: XeSS finds the exposure itself.
        assert_eq!(init_flags(0, false), INIT_ENABLE_AUTOEXPOSURE);
        assert_eq!(init_flags(FFX_AUTO_EXPOSURE, true), INIT_ENABLE_AUTOEXPOSURE);
        assert_eq!(init_flags(0, true), INIT_EXPOSURE_SCALE_TEXTURE);
    }
}
