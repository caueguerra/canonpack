//! C ABI (`libcanonpack.dylib` / `libcanonpack.so` / `canonpack.dll`) for embedding `canonpack`
//! from C, C++, Python (`ctypes`), Go (`cgo`), Swift, or other native hosts.
//!
//! All functions return `0` on success, `1` on operational error, or `-1` if an internal panic
//! is caught at the FFI boundary. Call `canonpack_last_error()` to read the thread-local UTF-8
//! error message.

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use crate::archive::{
    apply_diff, create_diff, create_full, extract_full, sync_from_source, verify_archive,
    CreateOpts, ExtractOpts, SyncStats,
};

thread_local! {
    static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: &str) {
    let clean = msg.replace('\0', " ");
    let cs = CString::new(clean).unwrap_or_else(|_| CString::new("unknown error").unwrap());
    LAST_ERR.with(|cell| *cell.borrow_mut() = cs);
}

fn clear_last_error() {
    LAST_ERR.with(|cell| *cell.borrow_mut() = CString::new("").unwrap());
}

fn ffi_guard<F>(f: F) -> c_int
where
    F: FnOnce() -> anyhow::Result<()>,
{
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_last_error(&format!("{e:#}"));
            1
        }
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                format!("internal panic: {s}")
            } else if let Some(s) = payload.downcast_ref::<String>() {
                format!("internal panic: {s}")
            } else {
                "internal panic in libcanonpack".to_owned()
            };
            set_last_error(&msg);
            -1
        }
    }
}

unsafe fn opt_cstr(ptr: *const c_char) -> Result<Option<String>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = CStr::from_ptr(ptr)
        .to_str()
        .map_err(|_| "invalid UTF-8 string argument".to_owned())?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(s.to_owned()))
    }
}

unsafe fn req_cstr(ptr: *const c_char, name: &str) -> Result<String, String> {
    match opt_cstr(ptr)? {
        Some(s) => Ok(s),
        None => Err(format!("missing required argument `{name}`")),
    }
}

/// Statistics populated by `canonpack_sync`.
#[repr(C)]
#[derive(Default)]
pub struct CanonpackSyncStats {
    pub archive_bytes_downloaded: u64,
    pub http_requests: u64,
    pub total_chunks: u64,
    pub reused_chunks: u64,
    pub reused_raw_bytes: u64,
    pub reflinked_files: u64,
    pub fetched_blocks: u64,
    pub total_blocks: u64,
    pub sig_verified: c_int,
}

impl From<SyncStats> for CanonpackSyncStats {
    fn from(s: SyncStats) -> Self {
        Self {
            archive_bytes_downloaded: s.archive_bytes_downloaded,
            http_requests: s.http_requests,
            total_chunks: s.total_chunks as u64,
            reused_chunks: s.reused_chunks as u64,
            reused_raw_bytes: s.reused_raw_bytes,
            reflinked_files: s.reflinked_files as u64,
            fetched_blocks: s.fetched_blocks as u64,
            total_blocks: s.total_blocks as u64,
            sig_verified: if s.sig_verified { 1 } else { 0 },
        }
    }
}

/// Return a pointer to the NUL-terminated UTF-8 error message from the most recent failed call on this thread.
/// The pointer remains valid until the next `canonpack_*` call on the same thread.
#[no_mangle]
pub extern "C" fn canonpack_last_error() -> *const c_char {
    match catch_unwind(|| LAST_ERR.with(|cell| cell.borrow().as_ptr())) {
        Ok(ptr) => ptr,
        Err(_) => c"internal error".as_ptr(),
    }
}

/// Return a static NUL-terminated UTF-8 version string (e.g. `"0.7.0"`).
#[no_mangle]
pub extern "C" fn canonpack_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// Pack `src_dir` into a `CPX5` archive at `out_cpk`.
/// - `level`: zstd level (e.g. `19`; `<= 0` uses default `19`)
/// - `cdc_avg_kb`: `0` = solid whole-file mode, `> 0` = FastCDC average KiB (e.g. `16`)
/// - `dict_chunks`: non-zero enables canonical ELF/Mach-O/PE + per-stripe self-dicts
/// - `fn_order`: non-zero enables `OFS1` order-invariant function sorting
/// - `sign_key_path`: optional path to Ed25519 secret key (`NULL` for unsigned)
///
/// # Safety
/// Every non-null pointer argument must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn canonpack_pack(
    src_dir: *const c_char,
    out_cpk: *const c_char,
    level: c_int,
    cdc_avg_kb: c_int,
    dict_chunks: c_int,
    fn_order: c_int,
    sign_key_path: *const c_char,
) -> c_int {
    ffi_guard(|| {
        let src = req_cstr(src_dir, "src_dir").map_err(anyhow::Error::msg)?;
        let out = req_cstr(out_cpk, "out_cpk").map_err(anyhow::Error::msg)?;
        let sign_key = opt_cstr(sign_key_path).map_err(anyhow::Error::msg)?.map(PathBuf::from);
        let use_dict = dict_chunks != 0 || fn_order != 0;
        let use_fn = fn_order != 0;
        let cdc_kb = if cdc_avg_kb > 0 {
            cdc_avg_kb as usize
        } else if use_fn {
            8
        } else if use_dict {
            16
        } else {
            0
        };
        let opts = CreateOpts {
            level: if level > 0 { level } else { 19 },
            block_bytes: if cdc_kb > 0 { 1 << 20 } else { 8 << 20 },
            cdc_avg_kb: cdc_kb,
            elf_canon: use_dict,
            dict_chunks: use_dict,
            order_invariant: use_fn,
            preserve_mtime: false,
            sign_key,
        };
        create_full(Path::new(&src), Path::new(&out), opts)
    })
}

/// Extract a local `CPX5` archive into `out_dir`.
/// `pubkey_path` and `prefix` may be `NULL`.
///
/// # Safety
/// Every non-null pointer argument must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn canonpack_unpack(
    arc_path: *const c_char,
    out_dir: *const c_char,
    pubkey_path: *const c_char,
    prefix: *const c_char,
    reflink: c_int,
    atomic: c_int,
) -> c_int {
    ffi_guard(|| {
        let arc = req_cstr(arc_path, "arc_path").map_err(anyhow::Error::msg)?;
        let out = req_cstr(out_dir, "out_dir").map_err(anyhow::Error::msg)?;
        let pubkey = opt_cstr(pubkey_path).map_err(anyhow::Error::msg)?.map(PathBuf::from);
        let pref = opt_cstr(prefix).map_err(anyhow::Error::msg)?;
        let opts = ExtractOpts {
            pubkey,
            reflink: reflink != 0,
            atomic: atomic != 0,
            prefix: pref,
            progress: None,
        };
        extract_full(Path::new(&arc), Path::new(&out), &opts)
    })
}

/// Incrementally sync a remote (`http://`/`https://`) or local `CPX5` archive into `out_dir`,
/// reusing chunks & files from optional `base_dir`.
/// `base_dir`, `pubkey_path`, `prefix`, and `out_stats` may be `NULL`.
///
/// # Safety
/// Every non-null string pointer must point to a valid NUL-terminated UTF-8 C string, and
/// if `out_stats` is non-null it must be valid for writing a `CanonpackSyncStats`.
#[no_mangle]
pub unsafe extern "C" fn canonpack_sync(
    url_or_path: *const c_char,
    base_dir: *const c_char,
    out_dir: *const c_char,
    pubkey_path: *const c_char,
    prefix: *const c_char,
    reflink: c_int,
    atomic: c_int,
    out_stats: *mut CanonpackSyncStats,
) -> c_int {
    ffi_guard(|| {
        let src = req_cstr(url_or_path, "url_or_path").map_err(anyhow::Error::msg)?;
        let base = opt_cstr(base_dir).map_err(anyhow::Error::msg)?.map(PathBuf::from);
        let out = req_cstr(out_dir, "out_dir").map_err(anyhow::Error::msg)?;
        let pubkey = opt_cstr(pubkey_path).map_err(anyhow::Error::msg)?.map(PathBuf::from);
        let pref = opt_cstr(prefix).map_err(anyhow::Error::msg)?;
        let opts = ExtractOpts {
            pubkey,
            reflink: reflink != 0,
            atomic: atomic != 0,
            prefix: pref,
            progress: None,
        };
        let stats = sync_from_source(&src, base.as_deref(), Path::new(&out), &opts)?;
        if !out_stats.is_null() {
            *out_stats = CanonpackSyncStats::from(stats);
        }
        Ok(())
    })
}

/// Create a zero-cache delta archive (`old_dir -> new_dir`) at `out_cpk`.
///
/// # Safety
/// Every non-null pointer argument must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn canonpack_diff(
    old_dir: *const c_char,
    new_dir: *const c_char,
    out_cpk: *const c_char,
    level: c_int,
    sign_key_path: *const c_char,
) -> c_int {
    ffi_guard(|| {
        let old = req_cstr(old_dir, "old_dir").map_err(anyhow::Error::msg)?;
        let new = req_cstr(new_dir, "new_dir").map_err(anyhow::Error::msg)?;
        let out = req_cstr(out_cpk, "out_cpk").map_err(anyhow::Error::msg)?;
        let sk = opt_cstr(sign_key_path).map_err(anyhow::Error::msg)?.map(PathBuf::from);
        create_diff(
            Path::new(&old),
            Path::new(&new),
            Path::new(&out),
            if level > 0 { level } else { 9 },
            sk.as_deref(),
        )
    })
}

/// Apply an explicit `CPX5` delta archive against `old_dir` into `out_dir`.
///
/// # Safety
/// Every non-null pointer argument must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn canonpack_apply(
    old_dir: *const c_char,
    upd_cpk: *const c_char,
    out_dir: *const c_char,
    pubkey_path: *const c_char,
    reflink: c_int,
    atomic: c_int,
) -> c_int {
    ffi_guard(|| {
        let old = req_cstr(old_dir, "old_dir").map_err(anyhow::Error::msg)?;
        let upd = req_cstr(upd_cpk, "upd_cpk").map_err(anyhow::Error::msg)?;
        let out = req_cstr(out_dir, "out_dir").map_err(anyhow::Error::msg)?;
        let pubkey = opt_cstr(pubkey_path).map_err(anyhow::Error::msg)?.map(PathBuf::from);
        let opts = ExtractOpts {
            pubkey,
            reflink: reflink != 0,
            atomic: atomic != 0,
            prefix: None,
            progress: None,
        };
        apply_diff(Path::new(&old), Path::new(&upd), Path::new(&out), &opts)
    })
}

/// Verify a local `CPX5` archive's header, Ed25519 signature (if `pubkey_path != NULL`), and all chunks.
///
/// # Safety
/// Every non-null pointer argument must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn canonpack_verify(
    arc_path: *const c_char,
    pubkey_path: *const c_char,
) -> c_int {
    ffi_guard(|| {
        let arc = req_cstr(arc_path, "arc_path").map_err(anyhow::Error::msg)?;
        let pk = opt_cstr(pubkey_path).map_err(anyhow::Error::msg)?.map(PathBuf::from);
        verify_archive(Path::new(&arc), pk.as_deref()).map(|_| ())
    })
}
