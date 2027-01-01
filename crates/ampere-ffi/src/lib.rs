use anyhow::{bail, Context, Result};
use bytes::Bytes;
use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::{mpsc, oneshot};

pub const EXPECTED_BRIDGE_VERSION: u32 = 2;

#[repr(C)]
pub struct AmpereEngineRaw {
    _private: [u8; 0],
}

type LogCb = extern "C" fn(level: c_int, text: *const c_char, user_data: *mut c_void);
type ProgressCb = extern "C" fn(percent: c_int, user_data: *mut c_void);
type HeadCb = extern "C" fn(
    status: c_int,
    content_type: *const c_char,
    is_stream: c_int,
    user_data: *mut c_void,
);
type ChunkCb = extern "C" fn(data: *const c_char, len: usize, user_data: *mut c_void) -> c_int;

type FnVersion = unsafe extern "C" fn() -> u32;
type FnSetEnv = unsafe extern "C" fn(key: *const c_char, val: *const c_char) -> c_int;
type FnSetLogCb = unsafe extern "C" fn(cb: Option<LogCb>, user_data: *mut c_void);
type FnCreate = unsafe extern "C" fn(
    argc: c_int,
    argv: *const *const c_char,
    progress_cb: Option<ProgressCb>,
    progress_ud: *mut c_void,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut AmpereEngineRaw;
type FnRequest = unsafe extern "C" fn(
    engine: *mut AmpereEngineRaw,
    method: *const c_char,
    path: *const c_char,
    query: *const c_char,
    body: *const c_char,
    body_len: usize,
    header_keys: *const *const c_char,
    header_vals: *const *const c_char,
    n_headers: usize,
    cancel_flag: *const i32,
    head_cb: HeadCb,
    chunk_cb: ChunkCb,
    user_data: *mut c_void,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int;
type FnMmprojStatus =
    unsafe extern "C" fn(engine: *mut AmpereEngineRaw, out_loaded: *mut c_int, out_lazy: *mut c_int);
type FnMmprojAction =
    unsafe extern "C" fn(engine: *mut AmpereEngineRaw, err_buf: *mut c_char, err_cap: usize) -> c_int;
type FnEomGuardStats = unsafe extern "C" fn(
    engine: *mut AmpereEngineRaw,
    out_enabled: *mut c_int,
    out_triggers: *mut u64,
);
type FnThinkingGuardStats = unsafe extern "C" fn(
    engine: *mut AmpereEngineRaw,
    out_loop_tokens: *mut c_int,
    out_max_codeblocks: *mut c_int,
    out_loop_triggers: *mut u64,
    out_codeblock_triggers: *mut u64,
);
type FnDestroy = unsafe extern "C" fn(engine: *mut AmpereEngineRaw);

struct BridgeFns {
    _lib: Library,
    version: FnVersion,
    set_env: FnSetEnv,
    set_log_cb: FnSetLogCb,
    create: FnCreate,
    request: FnRequest,
    mmproj_status: FnMmprojStatus,
    ensure_mmproj: FnMmprojAction,
    unload_mmproj: FnMmprojAction,
    eom_guard_stats: FnEomGuardStats,
    thinking_guard_stats: Option<FnThinkingGuardStats>,
    destroy: FnDestroy,
}

unsafe impl Send for BridgeFns {}
unsafe impl Sync for BridgeFns {}

static LOG_SINK: OnceLock<Mutex<Option<Arc<dyn Fn(i32, &str) + Send + Sync>>>> = OnceLock::new();

extern "C" fn rust_log_trampoline(level: c_int, text: *const c_char, _user_data: *mut c_void) {
    if text.is_null() {
        return;
    }
    let s = unsafe { CStr::from_ptr(text) }.to_string_lossy();
    let trimmed = s.trim_end_matches(&['\r', '\n'][..]);
    if trimmed.is_empty() {
        return;
    }
    if let Some(lock) = LOG_SINK.get() {
        if let Ok(guard) = lock.lock() {
            if let Some(ref sink) = *guard {
                sink(level, trimmed);
            }
        }
    }
}

extern "C" fn progress_trampoline(percent: c_int, user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    let cb = unsafe { &*(user_data as *const &(dyn Fn(i32) + Send + Sync)) };
    cb(percent);
}

#[derive(Clone)]
pub struct BridgeLib {
    fns: Arc<BridgeFns>,
}

impl BridgeLib {
    pub fn load(dll_path: &Path) -> Result<Self> {
        if !dll_path.exists() {
            bail!("ampere-bridge DLL not found: {}", dll_path.display());
        }
        if let Some(dir) = dll_path.parent() {
            add_dll_search_dirs(dir);
        }
        let lib = unsafe { Library::new(dll_path) }
            .with_context(|| format!("Failed to load {}", dll_path.display()))?;

        let version: FnVersion = unsafe { *lib.get(b"ampere_bridge_version\0")? };
        let set_env: FnSetEnv = unsafe { *lib.get(b"ampere_bridge_set_env\0")? };
        let set_log_cb: FnSetLogCb = unsafe { *lib.get(b"ampere_bridge_set_log_cb\0")? };
        let create: FnCreate = unsafe { *lib.get(b"ampere_engine_create\0")? };
        let request: FnRequest = unsafe { *lib.get(b"ampere_engine_request\0")? };
        let mmproj_status: FnMmprojStatus = unsafe { *lib.get(b"ampere_engine_mmproj_status\0")? };
        let ensure_mmproj: FnMmprojAction = unsafe { *lib.get(b"ampere_engine_ensure_mmproj\0")? };
        let unload_mmproj: FnMmprojAction = unsafe { *lib.get(b"ampere_engine_unload_mmproj\0")? };
        let eom_guard_stats: FnEomGuardStats =
            unsafe { *lib.get(b"ampere_engine_eom_guard_stats\0")? };
        let thinking_guard_stats: Option<FnThinkingGuardStats> =
            unsafe { lib.get(b"ampere_engine_thinking_guard_stats\0").ok().map(|s| *s) };
        let destroy: FnDestroy = unsafe { *lib.get(b"ampere_engine_destroy\0")? };

        let ver = unsafe { version() };
        if ver != EXPECTED_BRIDGE_VERSION {
            bail!(
                "ampere-bridge ABI mismatch: got v{ver}, expected v{EXPECTED_BRIDGE_VERSION}"
            );
        }

        Ok(Self {
            fns: Arc::new(BridgeFns {
                _lib: lib,
                version,
                set_env,
                set_log_cb,
                create,
                request,
                mmproj_status,
                ensure_mmproj,
                unload_mmproj,
                eom_guard_stats,
                thinking_guard_stats,
                destroy,
            }),
        })
    }

    pub fn version(&self) -> u32 {
        unsafe { (self.fns.version)() }
    }

    pub fn set_env(&self, key: &str, val: &str) -> Result<()> {
        let ck = CString::new(key).context("env key contains NUL")?;
        let cv = CString::new(val).context("env value contains NUL")?;
        let rc = unsafe { (self.fns.set_env)(ck.as_ptr(), cv.as_ptr()) };
        if rc != 0 {
            bail!("ampere_bridge_set_env({key}) failed with rc={rc}");
        }
        Ok(())
    }

    pub fn set_log_sink(&self, sink: Option<Arc<dyn Fn(i32, &str) + Send + Sync>>) {
        let cell = LOG_SINK.get_or_init(|| Mutex::new(None));
        *cell.lock().unwrap() = sink;
        unsafe {
            (self.fns.set_log_cb)(Some(rust_log_trampoline), std::ptr::null_mut());
        }
    }

    pub fn create_engine<F>(
        &self,
        args: &[String],
        on_progress: F,
    ) -> Result<InProcessEngine>
    where
        F: Fn(i32) + Send + Sync,
    {
        let mut cargs = Vec::with_capacity(args.len() + 1);
        cargs.push(CString::new("ampere-bridge").unwrap());
        for a in args {
            cargs.push(CString::new(a.as_str()).context("argument contains NUL byte")?);
        }
        let ptrs: Vec<*const c_char> = cargs.iter().map(|s| s.as_ptr()).collect();
        let mut err_buf = vec![0u8; 2048];
        let cb_ref: &(dyn Fn(i32) + Send + Sync) = &on_progress;
        let cb_ptr = &cb_ref as *const &(dyn Fn(i32) + Send + Sync) as *mut c_void;

        let raw = unsafe {
            (self.fns.create)(
                ptrs.len() as c_int,
                ptrs.as_ptr(),
                Some(progress_trampoline),
                cb_ptr,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if raw.is_null() {
            let msg = c_err_to_string(&err_buf);
            bail!(
                "ampere_engine_create failed: {}",
                if msg.is_empty() {
                    "unknown error"
                } else {
                    &msg
                }
            );
        }
        Ok(InProcessEngine {
            fns: Arc::clone(&self.fns),
            raw,
        })
    }
}

pub struct InProcessEngine {
    fns: Arc<BridgeFns>,
    raw: *mut AmpereEngineRaw,
}

unsafe impl Send for InProcessEngine {}
unsafe impl Sync for InProcessEngine {}

impl Drop for InProcessEngine {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.fns.destroy)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

pub struct EngineResponseHead {
    pub status: u16,
    pub content_type: String,
    pub is_stream: bool,
}

pub enum EngineResponseBody {
    Full(Bytes),
    Stream {
        rx: mpsc::Receiver<Result<Bytes, std::io::Error>>,
        cancel: Arc<AtomicI32>,
    },
}

pub struct EngineResponse {
    pub head: EngineResponseHead,
    pub body: EngineResponseBody,
}

struct BlockingCtx {
    status: u16,
    content_type: String,
    is_stream: bool,
    buf: Vec<u8>,
}

extern "C" fn blocking_head_cb(
    status: c_int,
    content_type: *const c_char,
    is_stream: c_int,
    ud: *mut c_void,
) {
    let ctx = unsafe { &mut *(ud as *mut BlockingCtx) };
    ctx.status = status.clamp(100, 599) as u16;
    ctx.content_type = if content_type.is_null() {
        "application/json; charset=utf-8".to_string()
    } else {
        unsafe { CStr::from_ptr(content_type) }
            .to_string_lossy()
            .into_owned()
    };
    ctx.is_stream = is_stream != 0;
}

extern "C" fn blocking_chunk_cb(data: *const c_char, len: usize, ud: *mut c_void) -> c_int {
    if data.is_null() || len == 0 {
        return 0;
    }
    let ctx = unsafe { &mut *(ud as *mut BlockingCtx) };
    let slice = unsafe { std::slice::from_raw_parts(data as *const u8, len) };
    ctx.buf.extend_from_slice(slice);
    0
}

struct StreamCtx {
    head_tx: Option<oneshot::Sender<Result<EngineResponseHead>>>,
    chunk_tx: Option<mpsc::Sender<Result<Bytes, std::io::Error>>>,
    cancel: Arc<AtomicI32>,
    is_stream: bool,
    full_buf: Vec<u8>,
}

extern "C" fn stream_head_cb(
    status: c_int,
    content_type: *const c_char,
    is_stream: c_int,
    ud: *mut c_void,
) {
    let ctx = unsafe { &mut *(ud as *mut StreamCtx) };
    ctx.is_stream = is_stream != 0;
    let ctype = if content_type.is_null() {
        "application/json; charset=utf-8".to_string()
    } else {
        unsafe { CStr::from_ptr(content_type) }
            .to_string_lossy()
            .into_owned()
    };
    let head = EngineResponseHead {
        status: status.clamp(100, 599) as u16,
        content_type: ctype,
        is_stream: ctx.is_stream,
    };
    if ctx.is_stream {
        if let Some(tx) = ctx.head_tx.take() {
            let _ = tx.send(Ok(head));
        }
    } else {
        // Defer sending until full body is buffered? Actually we send immediately so consumer reads rx.
        if let Some(tx) = ctx.head_tx.take() {
            let _ = tx.send(Ok(head));
        }
    }
}

extern "C" fn stream_chunk_cb(data: *const c_char, len: usize, ud: *mut c_void) -> c_int {
    let ctx = unsafe { &mut *(ud as *mut StreamCtx) };
    if ctx.cancel.load(Ordering::Relaxed) != 0 {
        return 1;
    }
    if data.is_null() || len == 0 {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts(data as *const u8, len) };
    let b = Bytes::copy_from_slice(slice);
    if ctx.is_stream {
        if let Some(ref tx) = ctx.chunk_tx {
            if tx.blocking_send(Ok(b)).is_err() {
                ctx.cancel.store(1, Ordering::Relaxed);
                return 1;
            }
        }
    } else {
        ctx.full_buf.extend_from_slice(slice);
    }
    0
}

impl InProcessEngine {
    pub fn request_blocking(
        &self,
        method: &str,
        path: &str,
        query: &str,
        body: &[u8],
        headers: &[(String, String)],
    ) -> Result<(u16, String, Bytes)> {
        let c_method = CString::new(method)?;
        let c_path = CString::new(path)?;
        let c_query = CString::new(query)?;
        let c_keys: Vec<CString> = headers
            .iter()
            .filter_map(|(k, _)| CString::new(k.as_str()).ok())
            .collect();
        let c_vals: Vec<CString> = headers
            .iter()
            .filter_map(|(_, v)| CString::new(v.as_str()).ok())
            .collect();
        let k_ptrs: Vec<*const c_char> = c_keys.iter().map(|s| s.as_ptr()).collect();
        let v_ptrs: Vec<*const c_char> = c_vals.iter().map(|s| s.as_ptr()).collect();
        let n_hdr = k_ptrs.len().min(v_ptrs.len());

        let mut ctx = BlockingCtx {
            status: 500,
            content_type: "application/json; charset=utf-8".to_string(),
            is_stream: false,
            buf: Vec::new(),
        };
        let mut err_buf = vec![0u8; 2048];
        let rc = unsafe {
            (self.fns.request)(
                self.raw,
                c_method.as_ptr(),
                c_path.as_ptr(),
                c_query.as_ptr(),
                if body.is_empty() {
                    std::ptr::null()
                } else {
                    body.as_ptr() as *const c_char
                },
                body.len(),
                k_ptrs.as_ptr(),
                v_ptrs.as_ptr(),
                n_hdr,
                std::ptr::null(),
                blocking_head_cb,
                blocking_chunk_cb,
                &mut ctx as *mut BlockingCtx as *mut c_void,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if rc != 0 {
            bail!("ampere_engine_request failed: {}", c_err_to_string(&err_buf));
        }
        Ok((ctx.status, ctx.content_type, Bytes::from(ctx.buf)))
    }

    pub async fn request_async(
        self: &Arc<Self>,
        method: String,
        path: String,
        query: String,
        body: Bytes,
        headers: Vec<(String, String)>,
    ) -> Result<EngineResponse> {
        let (head_tx, head_rx) = oneshot::channel::<Result<EngineResponseHead>>();
        let (chunk_tx, mut chunk_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let cancel = Arc::new(AtomicI32::new(0));
        let cancel_worker = Arc::clone(&cancel);
        let me = Arc::clone(self);

        tokio::task::spawn_blocking(move || {
            let mut ctx = StreamCtx {
                head_tx: Some(head_tx),
                chunk_tx: Some(chunk_tx),
                cancel: Arc::clone(&cancel_worker),
                is_stream: false,
                full_buf: Vec::new(),
            };
            let c_method = CString::new(method.as_str()).unwrap_or_else(|_| CString::new("GET").unwrap());
            let c_path = CString::new(path.as_str()).unwrap_or_else(|_| CString::new("/").unwrap());
            let c_query = CString::new(query.as_str()).unwrap_or_default();
            let c_keys: Vec<CString> = headers
                .iter()
                .filter_map(|(k, _)| CString::new(k.as_str()).ok())
                .collect();
            let c_vals: Vec<CString> = headers
                .iter()
                .filter_map(|(_, v)| CString::new(v.as_str()).ok())
                .collect();
            let k_ptrs: Vec<*const c_char> = c_keys.iter().map(|s| s.as_ptr()).collect();
            let v_ptrs: Vec<*const c_char> = c_vals.iter().map(|s| s.as_ptr()).collect();
            let n_hdr = k_ptrs.len().min(v_ptrs.len());
            let mut err_buf = vec![0u8; 2048];

            let rc = unsafe {
                (me.fns.request)(
                    me.raw,
                    c_method.as_ptr(),
                    c_path.as_ptr(),
                    c_query.as_ptr(),
                    if body.is_empty() {
                        std::ptr::null()
                    } else {
                        body.as_ptr() as *const c_char
                    },
                    body.len(),
                    k_ptrs.as_ptr(),
                    v_ptrs.as_ptr(),
                    n_hdr,
                    cancel_worker.as_ptr(),
                    stream_head_cb,
                    stream_chunk_cb,
                    &mut ctx as *mut StreamCtx as *mut c_void,
                    err_buf.as_mut_ptr() as *mut c_char,
                    err_buf.len(),
                )
            };

            if rc != 0 {
                let msg = c_err_to_string(&err_buf);
                if let Some(tx) = ctx.head_tx.take() {
                    let _ = tx.send(Err(anyhow::anyhow!("ampere_engine_request failed: {msg}")));
                } else if let Some(ref tx) = ctx.chunk_tx {
                    let _ = tx.blocking_send(Err(std::io::Error::other(msg)));
                }
            } else if !ctx.is_stream && !ctx.full_buf.is_empty() {
                if let Some(ref tx) = ctx.chunk_tx {
                    let _ = tx.blocking_send(Ok(Bytes::from(ctx.full_buf)));
                }
            }
            ctx.chunk_tx.take();
        });

        let head = head_rx
            .await
            .context("engine request worker dropped before sending headers")??;
        if head.is_stream {
            Ok(EngineResponse {
                head,
                body: EngineResponseBody::Stream {
                    rx: chunk_rx,
                    cancel,
                },
            })
        } else {
            let mut full = Vec::new();
            while let Some(item) = chunk_rx.recv().await {
                let b = item?;
                full.extend_from_slice(&b);
            }
            Ok(EngineResponse {
                head,
                body: EngineResponseBody::Full(Bytes::from(full)),
            })
        }
    }

    pub fn mmproj_status(&self) -> (bool, bool) {
        let mut loaded: c_int = 0;
        let mut lazy: c_int = 0;
        unsafe { (self.fns.mmproj_status)(self.raw, &mut loaded, &mut lazy) };
        (loaded != 0, lazy != 0)
    }

    pub fn ensure_mmproj(&self) -> Result<()> {
        let mut err_buf = vec![0u8; 1024];
        let ok = unsafe {
            (self.fns.ensure_mmproj)(self.raw, err_buf.as_mut_ptr() as *mut c_char, err_buf.len())
        };
        if ok == 0 {
            bail!("ensure_mmproj failed: {}", c_err_to_string(&err_buf));
        }
        Ok(())
    }

    pub fn unload_mmproj(&self) -> Result<()> {
        let mut err_buf = vec![0u8; 1024];
        let ok = unsafe {
            (self.fns.unload_mmproj)(self.raw, err_buf.as_mut_ptr() as *mut c_char, err_buf.len())
        };
        if ok == 0 {
            bail!("unload_mmproj failed: {}", c_err_to_string(&err_buf));
        }
        Ok(())
    }

    pub fn eom_guard_stats(&self) -> (bool, u64) {
        let mut enabled: c_int = 0;
        let mut triggers: u64 = 0;
        unsafe { (self.fns.eom_guard_stats)(self.raw, &mut enabled, &mut triggers) };
        (enabled != 0, triggers)
    }

    pub fn thinking_guard_stats(&self) -> (u32, u32, u64, u64) {
        let Some(f) = self.fns.thinking_guard_stats else {
            return (0, 0, 0, 0);
        };
        let mut loop_tok: c_int = 0;
        let mut max_cb: c_int = 0;
        let mut loop_trig: u64 = 0;
        let mut cb_trig: u64 = 0;
        unsafe { f(self.raw, &mut loop_tok, &mut max_cb, &mut loop_trig, &mut cb_trig) };
        (
            loop_tok.max(0) as u32,
            max_cb.max(0) as u32,
            loop_trig,
            cb_trig,
        )
    }
}

fn c_err_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

#[cfg(windows)]
fn add_dll_search_dirs(bin_dir: &Path) {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::SetDllDirectoryW;

    let mut path_parts: Vec<String> = vec![bin_dir.to_string_lossy().into_owned()];
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        for sub in ["bin\\x64", "bin"] {
            let p = Path::new(&cuda_path).join(sub);
            if p.is_dir() {
                path_parts.push(p.to_string_lossy().into_owned());
            }
        }
    }
    if let Ok(cur) = std::env::var("PATH") {
        path_parts.push(cur);
    }
    std::env::set_var("PATH", path_parts.join(";"));

    let wide: Vec<u16> = bin_dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    unsafe {
        let _ = SetDllDirectoryW(wide.as_ptr());
    }
}

#[cfg(not(windows))]
fn add_dll_search_dirs(_bin_dir: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_built_bridge_dll_if_present() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("llama.cpp")
            .join("build-z7")
            .join("bin")
            .join("ampere-bridge.dll");
        if !p.exists() {
            return;
        }
        let lib = BridgeLib::load(&p).expect("load ampere-bridge.dll");
        assert_eq!(lib.version(), EXPECTED_BRIDGE_VERSION);
    }
}
