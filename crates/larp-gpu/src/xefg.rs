//! Intel XeSS frame generation (XeFG) in place of the layer's own: the fifth
//! generator of [`crate::dlssfg`], which generates through Intel's swap chain.
//!
//! XeFG makes its own DXGI swap chain on the title's, so it is chosen when
//! larp starts (`LARP_FRAME_GENERATOR=xefg`): [`make_swap_chain`] then makes
//! the window's swap chain through it, and the title's presents go to it.
//! Its frames are generated when the title presents: [`tag`] gives it the
//! frame's colour without the interface, depth, motion vectors and camera
//! before the present, as Intel's sample does (`basic_sample.cpp`, "Present
//! rendered frame"). Intel's `libxess_fg.dll` is not part of larp (its
//! licence): it is read from `LARP_XESS_PATH`, else from beside `larp.exe`.

use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12DescriptorHeap, ID3D12Device, ID3D12Resource, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
};
use windows::Win32::Graphics::Dxgi::{IDXGIFactory2, IDXGISwapChain3, DXGI_SWAP_CHAIN_DESC1};
use windows::core::{Interface, GUID};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW};

/// `XEFG_SWAPCHAIN_USE_MAX_SUPPORTED_INTERPOLATED_FRAMES`: the device's most.
const XEFG_USE_MAX_INTERPOLATED: u32 = u32::MAX;

/// `xefg_swapchain_result_t`: success, and the warnings above it.
const SUCCESS: i32 = 0;

/// `xefg_swapchain_resource_type_t` and `xefg_swapchain_resource_validity_t`.
const RES_HUDLESS_COLOR: i32 = 0;
const RES_DEPTH: i32 = 1;
const RES_MOTION_VECTOR: i32 = 2;
const VALID_UNTIL_NEXT_PRESENT: i32 = 0;

/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE` and
/// `D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE`, the layer's states for its
/// copies of the title's depth and motion vectors and of its pictures
/// (`crate::dlssfg`).
const STATE_INPUT: i32 = 0x40 | 0x80;
const STATE_PICTURE: i32 = 0x80;

/// Frames of descriptors in the ring the heap is split into (as the
/// sample's frame ring).
const RING: u32 = 3;

/// `xefg_swapchain_d3d12_init_params_t`, packed to 8.
#[repr(C)]
struct InitParams {
    application_swap_chain: *mut c_void,
    flags: u32,
    max_interpolated_frames: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
    ui_mode: i32,
}

/// `xefg_swapchain_d3d12_resource_data_t`, packed to 8.
#[repr(C)]
struct ResourceData {
    kind: i32,
    validity: i32,
    base: [u32; 2],
    size: [u32; 2],
    resource: *mut c_void,
    incoming_state: i32,
}

/// `xefg_swapchain_frame_constant_data_t`, packed to 8.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct FrameConstants {
    /// Row-major: the camera's view and projection (`crate::dlssfg`'s camera).
    pub view: [f32; 16],
    pub projection: [f32; 16],
    pub jitter: [f32; 2],
    pub motion_vector_scale: [f32; 2],
    pub reset: u32,
    pub frame_render_ms: f32,
}

/// `xefg_swapchain_properties_t`, packed to 8.
#[repr(C)]
#[derive(Default)]
struct Properties {
    required_descriptors: u32,
    temp_buffer_heap_size: u64,
    temp_texture_heap_size: u64,
    constant_buffer_size: u64,
    max_interpolations: u32,
}

/// `xefg_swapchain_present_status_t`, packed to 8.
#[repr(C)]
#[derive(Default)]
struct PresentStatus {
    frames_presented: u32,
    frame_gen_result: i32,
    is_frame_gen_enabled: u32,
}

/// `xefg_swapchain_version_t`.
#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

const _: () = {
    assert!(std::mem::size_of::<InitParams>() == 72);
    assert!(std::mem::offset_of!(InitParams, ui_mode) == 64);
    assert!(std::mem::size_of::<ResourceData>() == 40);
    assert!(std::mem::offset_of!(ResourceData, resource) == 24);
    assert!(std::mem::offset_of!(ResourceData, incoming_state) == 32);
    assert!(std::mem::size_of::<FrameConstants>() == 152);
    assert!(std::mem::offset_of!(FrameConstants, reset) == 144);
    assert!(std::mem::size_of::<Properties>() == 40);
    assert!(std::mem::size_of::<PresentStatus>() == 12);
};

type Handle = *mut c_void;
type CreateContext = unsafe extern "system" fn(device: *mut c_void, handle: *mut Handle) -> i32;
type GetProperties = unsafe extern "system" fn(
    handle: Handle,
    init: *const InitParams,
    width: u32,
    height: u32,
    format: i32,
    out: *mut Properties,
) -> i32;
type InitFromSwapChainDesc = unsafe extern "system" fn(
    handle: Handle,
    hwnd: HWND,
    desc: *const DXGI_SWAP_CHAIN_DESC1,
    fullscreen: *const c_void,
    queue: *mut c_void,
    factory: *mut c_void,
    init: *const InitParams,
) -> i32;
type GetSwapChainPtr = unsafe extern "system" fn(handle: Handle, riid: *const GUID, out: *mut *mut c_void) -> i32;
type TagFrameResource = unsafe extern "system" fn(handle: Handle, list: *mut c_void, id: u32, data: *const ResourceData) -> i32;
type TagFrameConstants = unsafe extern "system" fn(handle: Handle, id: u32, constants: *const FrameConstants) -> i32;
type SetPresentId = unsafe extern "system" fn(handle: Handle, id: u32) -> i32;
type SetDescriptorHeap = unsafe extern "system" fn(handle: Handle, heap: *mut c_void, offset: u32) -> i32;
type GetLastPresentStatus = unsafe extern "system" fn(handle: Handle, status: *mut PresentStatus) -> i32;
type GetVersion = unsafe extern "system" fn(version: *mut Version) -> i32;
type SetLatencyReduction = unsafe extern "system" fn(handle: Handle, xell: *mut c_void) -> i32;
type XellCreate = unsafe extern "system" fn(device: *mut c_void, out: *mut *mut c_void) -> i32;
type SetEnabled = unsafe extern "system" fn(handle: Handle, enable: u32) -> i32;
type SetNumInterpolated = unsafe extern "system" fn(handle: Handle, count: u32) -> i32;

/// The runtime's entry points.
struct Api {
    create: CreateContext,
    properties: GetProperties,
    init_from_desc: InitFromSwapChainDesc,
    swap_chain_ptr: GetSwapChainPtr,
    tag_resource: TagFrameResource,
    tag_constants: TagFrameConstants,
    set_present_id: SetPresentId,
    set_descriptor_heap: SetDescriptorHeap,
    last_status: GetLastPresentStatus,
    set_latency_reduction: SetLatencyReduction,
    set_enabled: SetEnabled,
    set_num_interpolated: SetNumInterpolated,
    version: String,
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();

fn api() -> Result<&'static Api, String> {
    match API.get_or_init(load) {
        Ok(api) => Ok(api),
        Err(why) => Err(why.clone()),
    }
}

/// `file` (`libxess_fg.dll` or `libxell.dll`): in `LARP_XESS_PATH`'s folder, else beside `larp.exe`.
fn dll_path(file: &str) -> Result<String, String> {
    let folder = match larp_core::config::env_path("LARP_XESS_PATH").and_then(|p| p.to_str().map(str::to_owned)) {
        Some(folder) => folder,
        None => {
            let exe = std::env::current_exe().map_err(|e| format!("the executable's folder is not known ({e})"))?;
            exe.parent().ok_or("the executable has no folder")?.display().to_string()
        }
    };
    Ok(format!(r"{}\{file}", folder.trim_end_matches(['\\', '/'])))
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn load() -> Result<Api, String> {
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x8;
    let path = dll_path("libxess_fg.dll")?;
    let w = wide(&path);
    // SAFETY: a terminated path; no file handle.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("{path} could not be loaded (put libxess_fg.dll beside larp.exe, or set LARP_XESS_PATH)"));
    }
    let export = |name: &CStr| -> Result<usize, String> {
        // SAFETY: a loaded module and a terminated name.
        match unsafe { GetProcAddress(module, name.as_ptr().cast()) } {
            Some(f) => Ok(f as usize),
            None => Err(format!("{path} has no {}", name.to_string_lossy())),
        }
    };
    // SAFETY (all transmutes): the SDK's signatures in `xefg_swapchain_d3d12.h`.
    let api = unsafe {
        let get_version = std::mem::transmute::<usize, GetVersion>(export(c"xefgSwapChainGetVersion")?);
        let mut v = Version::default();
        if get_version(&mut v) != SUCCESS {
            return Err(format!("{path}: xefgSwapChainGetVersion failed"));
        }
        Api {
            create: std::mem::transmute::<usize, CreateContext>(export(c"xefgSwapChainD3D12CreateContext")?),
            properties: std::mem::transmute::<usize, GetProperties>(export(c"xefgSwapChainD3D12GetProperties")?),
            init_from_desc: std::mem::transmute::<usize, InitFromSwapChainDesc>(export(c"xefgSwapChainD3D12InitFromSwapChainDesc")?),
            swap_chain_ptr: std::mem::transmute::<usize, GetSwapChainPtr>(export(c"xefgSwapChainD3D12GetSwapChainPtr")?),
            tag_resource: std::mem::transmute::<usize, TagFrameResource>(export(c"xefgSwapChainD3D12TagFrameResource")?),
            tag_constants: std::mem::transmute::<usize, TagFrameConstants>(export(c"xefgSwapChainTagFrameConstants")?),
            set_present_id: std::mem::transmute::<usize, SetPresentId>(export(c"xefgSwapChainSetPresentId")?),
            set_descriptor_heap: std::mem::transmute::<usize, SetDescriptorHeap>(export(c"xefgSwapChainD3D12SetDescriptorHeap")?),
            last_status: std::mem::transmute::<usize, GetLastPresentStatus>(export(c"xefgSwapChainGetLastPresentStatus")?),
            set_latency_reduction: std::mem::transmute::<usize, SetLatencyReduction>(export(c"xefgSwapChainSetLatencyReduction")?),
            set_enabled: std::mem::transmute::<usize, SetEnabled>(export(c"xefgSwapChainSetEnabled")?),
            set_num_interpolated: std::mem::transmute::<usize, SetNumInterpolated>(export(c"xefgSwapChainSetNumInterpolatedFrames")?),
            version: format!("{}.{}.{}", v.major, v.minor, v.patch),
        }
    };
    tracing::info!(version = %api.version, path = %path, "XeFG: libxess_fg.dll loaded");
    Ok(api)
}

/// `xell_sleep_params_t`: `bLowLatencyMode` is the first bit of the flags.
#[repr(C)]
struct SleepParams {
    minimum_interval_us: u32,
    flags: u32,
}

type XellSetSleepMode = unsafe extern "system" fn(context: *mut c_void, params: *const SleepParams) -> i32;
type XellSleep = unsafe extern "system" fn(context: *mut c_void, frame: u32) -> i32;

/// `libxell.dll`'s entry points, loaded at the first ask.
struct XellApi {
    create: XellCreate,
    set_sleep_mode: XellSetSleepMode,
    sleep: XellSleep,
}

/// `libxell.dll`, loaded once. Its contexts are kept for the run: XeFG reads
/// them at each present.
fn load_xell() -> Result<&'static XellApi, String> {
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x8;
    static XELL: OnceLock<Result<XellApi, String>> = OnceLock::new();
    let found = XELL.get_or_init(|| {
        let path = dll_path("libxell.dll")?;
        let w = wide(&path);
        // SAFETY: a terminated path; no file handle.
        let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if module.is_null() {
            return Err(format!("{path} could not be loaded (put libxell.dll beside larp.exe, or set LARP_XESS_PATH)"));
        }
        let export = |name: &CStr| -> Result<usize, String> {
            // SAFETY: a loaded module and a terminated name.
            match unsafe { GetProcAddress(module, name.as_ptr().cast()) } {
                Some(f) => Ok(f as usize),
                None => Err(format!("{path} has no {}", name.to_string_lossy())),
            }
        };
        // SAFETY (all transmutes): the SDK's signatures, `xell.h` and `xell_d3d12.h`.
        unsafe {
            Ok(XellApi {
                create: std::mem::transmute::<usize, XellCreate>(export(c"xellD3D12CreateContext")?),
                set_sleep_mode: std::mem::transmute::<usize, XellSetSleepMode>(export(c"xellSetSleepMode")?),
                sleep: std::mem::transmute::<usize, XellSleep>(export(c"xellSleep")?),
            })
        }
    });
    found.as_ref().map_err(|why| why.clone())
}

/// The XeFG session of the run: its swap chain's context, and the
/// descriptors it writes into.
struct Session {
    handle: Handle,
    descriptor_heap: ID3D12DescriptorHeap,
    /// Descriptors per frame of the ring, and the bytes of one descriptor.
    per_frame: u32,
    increment: u32,
    max_interpolations: u32,
    /// What XeFG was last told: enabled, and frames to each of the title's.
    frames: Option<(bool, u32)>,
    /// The XeLL context of the swap chain (`load_xell`).
    xell: *mut c_void,
}

// SAFETY: the handle is used on the title's present thread, under [`SESSION`].
unsafe impl Send for Session {}

static SESSION: Mutex<Option<Session>> = Mutex::new(None);
static LIVE: AtomicBool = AtomicBool::new(false);
static NEXT_ID: AtomicU32 = AtomicU32::new(1);
static STATUS_SAID: AtomicBool = AtomicBool::new(false);

fn held() -> std::sync::MutexGuard<'static, Option<Session>> {
    SESSION.lock().unwrap_or_else(|e| e.into_inner())
}

/// XeFG was chosen at start (`LARP_FRAME_GENERATOR=xefg`).
pub(crate) fn selected() -> bool {
    crate::dlssfg::asked_generator() == crate::dlssfg::XEFG_NUMBER
}

/// The session is up: the window's swap chain is XeFG's and its frames are
/// tagged at each present.
pub(crate) fn live() -> bool {
    LIVE.load(Relaxed)
}

/// The most frames XeFG generates to one of the title's on this device.
pub(crate) fn most_generated() -> Option<u32> {
    held().as_ref().map(|s| s.max_interpolations)
}

/// Makes the window's swap chain through XeFG: a context on the host's
/// device, initialised from the swap chain description, and the swap chain
/// it made (the one presents go to). Interpolation is set to the most the
/// device supports.
pub(crate) fn make_swap_chain(
    factory: &IDXGIFactory2,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
    queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
) -> Result<IDXGISwapChain3, String> {
    let api = api()?;
    let host = crate::host::host().ok_or("no host device")?;
    let device: &ID3D12Device = &host.device;
    let mut handle: Handle = std::ptr::null_mut();
    // SAFETY: the host's device and a slot for the handle.
    let result = unsafe { (api.create)(device.as_raw(), &mut handle) };
    if result != SUCCESS || handle.is_null() {
        return Err(format!("xefgSwapChainD3D12CreateContext returned {result}"));
    }
    // The sample passes its init parameters here too (`basic_sample.cpp`); NULL is refused as UNINITIALIZED.
    let params = InitParams {
        application_swap_chain: std::ptr::null_mut(),
        flags: 0,
        max_interpolated_frames: XEFG_USE_MAX_INTERPOLATED,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: std::ptr::null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: std::ptr::null_mut(),
        texture_heap_offset: 0,
        pipeline_library: std::ptr::null_mut(),
        ui_mode: 0,
    };
    // The SDK refuses the swap chain without a latency reduction context
    // (XeLL), which Intel's sample sets before it initialises (`basic_sample.cpp`).
    let xell_api = load_xell()?;
    let mut xell: *mut c_void = std::ptr::null_mut();
    // SAFETY: the host's device and a slot for the context.
    let result = unsafe { (xell_api.create)(device.as_raw(), &mut xell) };
    if result != SUCCESS || xell.is_null() {
        return Err(format!("xellD3D12CreateContext returned {result}"));
    }
    // SAFETY: the handle and the XeLL context made above, kept for the run.
    let result = unsafe { (api.set_latency_reduction)(handle, xell) };
    if result != SUCCESS {
        return Err(format!("xefgSwapChainSetLatencyReduction returned {result}"));
    }
    // Low-latency sleep, as Intel's sample sets it (`basic_sample.cpp`); XeFG
    // refuses to be enabled without it.
    let sleep = SleepParams { minimum_interval_us: 0, flags: 1 };
    // SAFETY: the XeLL context made above and the parameters, alive for the call.
    let result = unsafe { (xell_api.set_sleep_mode)(xell, &sleep) };
    if result != SUCCESS {
        tracing::warn!(result, "XeLL: the low-latency sleep mode is not set");
    }
    let mut props = Properties::default();
    // SAFETY: the handle, the params and an out structure, alive for the call.
    let result = unsafe { (api.properties)(handle, &params, desc.Width, desc.Height, desc.Format.0, &mut props) };
    if result != SUCCESS {
        return Err(format!("xefgSwapChainD3D12GetProperties returned {result}"));
    }
    // SAFETY: the handle, the description and the factory and queue of the
    // host, all alive for the call.
    let result = unsafe {
        (api.init_from_desc)(
            handle,
            hwnd,
            desc,
            std::ptr::null(),
            queue.as_raw(),
            factory.as_raw(),
            &params,
        )
    };
    if result != SUCCESS {
        return Err(format!("xefgSwapChainD3D12InitFromSwapChainDesc returned {result}"));
    }
    let mut ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: the handle, the interface's id and a slot for the pointer.
    let result = unsafe { (api.swap_chain_ptr)(handle, &IDXGISwapChain3::IID, &mut ptr) };
    if result != SUCCESS || ptr.is_null() {
        return Err(format!("xefgSwapChainD3D12GetSwapChainPtr returned {result}"));
    }
    // SAFETY: an IDXGISwapChain3 the call returned a reference to.
    let swap_chain = unsafe { IDXGISwapChain3::from_raw(ptr) };

    let count = props.required_descriptors.max(1) * RING;
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: count,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    // SAFETY: a valid description on the host's device.
    let descriptor_heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&heap_desc) }.map_err(|e| format!("descriptor heap: {e}"))?;
    // SAFETY: the host's device.
    let increment = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    *held() = Some(Session {
        handle,
        descriptor_heap,
        per_frame: props.required_descriptors.max(1),
        increment,
        max_interpolations: props.max_interpolations,
        frames: None,
        xell,
    });
    LIVE.store(true, Relaxed);
    tracing::info!(
        version = %api.version,
        max_interpolations = props.max_interpolations,
        "XeFG: the window's swap chain is made through XeFG; frames are generated at each present"
    );
    Ok(swap_chain)
}

/// Turns XeFG's interpolation on or off and sets the frames it makes to each
/// of the title's. Called when either changes; XeFG's count is not to be set
/// on every frame (`xefgSwapChainSetNumInterpolatedFrames`).
pub(crate) fn set_frames(enabled: bool, count: u32) {
    let Ok(api) = api() else { return };
    let mut guard = held();
    let Some(session) = guard.as_mut() else { return };
    let want = (enabled, count.clamp(1, session.max_interpolations.max(1)));
    if session.frames == Some(want) {
        return;
    }
    // SAFETY: the session's handle, used under its lock.
    unsafe {
        let result = (api.set_num_interpolated)(session.handle, want.1);
        if result != SUCCESS {
            tracing::warn!(result, "XeFG: the interpolation count is not set");
        }
        let result = (api.set_enabled)(session.handle, u32::from(want.0));
        if result != SUCCESS {
            tracing::warn!(result, "XeFG: interpolation is not switched");
        }
    }
    session.frames = Some(want);
}

/// XeLL's sleep at the start of a frame (`xellSleep`), called on each present
/// while XeFG is on.
pub(crate) fn sleep(frame: u32) {
    let Ok(xell_api) = load_xell() else { return };
    let guard = held();
    let Some(session) = guard.as_ref() else { return };
    if session.xell.is_null() {
        return;
    }
    // SAFETY: the XeLL context made for this swap chain, kept for the run.
    let result = unsafe { (xell_api.sleep)(session.xell, frame) };
    if result != SUCCESS {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(result, "XeLL: the frame sleep failed (said once)");
        }
    }
}

/// One present's inputs: the frame's colour without the interface, the
/// depth and motion vector copies (`crate::dlssfg`), and the camera.
pub(crate) struct Frame<'a> {
    pub colour: &'a ID3D12Resource,
    pub depth: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    pub constants: Option<FrameConstants>,
}

/// Tags the frame about to be presented on XeFG's swap chain. Called before
/// the title's present; false when XeFG is not up.
pub(crate) fn tag(frame: &Frame) -> bool {
    let _zone = larp_tracy::zone!("frame generation: XeFG tag");
    let Ok(api) = api() else { return false };
    let mut guard = held();
    let Some(session) = guard.as_mut() else { return false };
    let id = NEXT_ID.fetch_add(1, Relaxed);
    let offset = (id % RING) * session.per_frame * session.increment;
    let resource = |kind, res: &ID3D12Resource, state| ResourceData {
        kind,
        validity: VALID_UNTIL_NEXT_PRESENT,
        base: [0, 0],
        size: [0, 0],
        resource: res.as_raw(),
        incoming_state: state,
    };
    let (colour, depth, vectors) = (
        resource(RES_HUDLESS_COLOR, frame.colour, STATE_PICTURE),
        resource(RES_DEPTH, frame.depth, STATE_INPUT),
        resource(RES_MOTION_VECTOR, frame.vectors, STATE_INPUT),
    );
    // SAFETY: the session's handle; each description and resource is alive
    // for the call, and the resources stay so until the present (the layer's
    // copies, `crate::dlssfg`).
    unsafe {
        (api.set_descriptor_heap)(session.handle, session.descriptor_heap.as_raw(), offset);
        for data in [&colour, &depth, &vectors] {
            let result = (api.tag_resource)(session.handle, std::ptr::null_mut(), id, data);
            if result != SUCCESS {
                tracing::warn!(result, "XeFG: a frame resource was not tagged; the frame may not be generated");
            }
        }
        if let Some(constants) = &frame.constants {
            (api.tag_constants)(session.handle, id, constants);
        }
        (api.set_present_id)(session.handle, id);
    }
    let mut status = PresentStatus::default();
    // SAFETY: the session's handle and an out structure.
    if unsafe { (api.last_status)(session.handle, &mut status) } == SUCCESS
        && status.frame_gen_result != SUCCESS
        && !STATUS_SAID.swap(true, Relaxed)
    {
        tracing::warn!(result = status.frame_gen_result, "XeFG: the last present's frame generation failed (said once)");
    }
    true
}
