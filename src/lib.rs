//! # `canonpack` — Embeddable Canonical Binary Archiver & HTTP Range Sync Engine
//!
//! `canonpack` provides a clean Rust library API for creating, verifying, extracting,
//! incrementally syncing over HTTP Range requests, and applying zero-cache binary deltas
//! on `CPX5` archives — across Linux (ELF64 x86-64/ARM64), macOS (Mach-O ARM64), and
//! Windows (PE/COFF PE32+ x86-64/ARM64).
//!
//! ## 10-line Self-Updater Example
//! ```no_run
//! use std::path::Path;
//! use std::sync::Arc;
//! use canonpack::{sync, ExtractOpts, ProgressEvent};
//!
//! let opts = ExtractOpts {
//!     pubkey: Some("release.pub".into()),
//!     reflink: true,
//!     atomic: true,
//!     prefix: None, // or Some("darwin-arm64".into()) for a universal multi-platform .cpk!
//!     progress: Some(Arc::new(|ev| match ev {
//!         ProgressEvent::BlocksProgress { blocks_done, blocks_total, bytes_downloaded } => {
//!             eprintln!("downloaded {bytes_downloaded} B ({blocks_done}/{blocks_total} blocks)");
//!         }
//!         _ => {}
//!     })),
//! };
//! let stats = sync("https://releases.example.com/app-v2.cpk", Some(Path::new("/opt/app")), Path::new("/opt/app-new"), &opts)?;
//! println!("synced {:.2} MB in {} HTTP reqs", stats.archive_bytes_downloaded as f64 / 1e6, stats.http_requests);
//! # Ok::<(), anyhow::Error>(())
//! ```

pub mod archive;
pub mod cdc;
pub mod crypto_fs;
pub mod elf_canon;
pub mod ffi;
pub mod format;
pub mod import;
pub mod seq_split;
pub mod source;
pub mod tensor_canon;

use anyhow::Result;
use std::path::Path;

pub use archive::{
    apply_diff, create_diff, create_diff_with_opts, create_full, extract_full, sync_from_source,
    verify_archive, CreateOpts, ExtractOpts, ProgressCallback, ProgressEvent, SyncStats,
};
pub use crypto_fs::generate_keypair;
pub use elf_canon::{
    is_canonicalizable_magic, reconstruct_elf, try_canonicalize_elf_owned,
    try_canonicalize_elf_with_opts, CanonicalElf,
};
pub use import::{import_archive, ImportFormat};
pub use source::{FileRangeSource, HttpRangeSource, RangeSource};

/// Create a full `CPX5` archive from `src_dir`.
pub fn pack(src_dir: &Path, out_path: &Path, opts: CreateOpts) -> Result<()> {
    create_full(src_dir, out_path, opts)
}

/// Extract a local `CPX5` archive into `out_dir`.
pub fn unpack(arc_path: &Path, out_dir: &Path, opts: &ExtractOpts) -> Result<()> {
    extract_full(arc_path, out_dir, opts)
}

/// Incrementally sync a remote (`http://`/`https://`) or local `CPX5` archive into `out_dir`,
/// reusing chunks & whole files from `base_dir` when present.
pub fn sync(url_or_path: &str, base_dir: Option<&Path>, out_dir: &Path, opts: &ExtractOpts) -> Result<SyncStats> {
    sync_from_source(url_or_path, base_dir, out_dir, opts)
}

/// Create a zero-cache installed-tree delta archive (`old_dir -> new_dir`).
pub fn diff(old_dir: &Path, new_dir: &Path, out_path: &Path, level: i32, sign_key: Option<&Path>) -> Result<()> {
    create_diff(old_dir, new_dir, out_path, level, sign_key)
}

/// Apply an explicit `CPX5` delta archive against `old_dir` into `out_dir`.
pub fn apply(old_dir: &Path, upd_path: &Path, out_dir: &Path, opts: &ExtractOpts) -> Result<()> {
    apply_diff(old_dir, upd_path, out_dir, opts)
}

/// Verify an archive's header, Ed25519 signature (if `pubkey` provided), manifest, and all chunk BLAKE3 digests.
pub fn verify(arc_path: &Path, pubkey: Option<&Path>) -> Result<String> {
    verify_archive(arc_path, pubkey)
}
