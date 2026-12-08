//! Core CPX5 archive engine:
//!   - `create` : Full archive (FastCDC mode for single-file HTTP sync, OR whole-file/multi-chunk mode)
//!   - `extract`: Multi-core streaming decode with per-chunk & per-file BLAKE3 verification
//!   - `sync`   : Single-file remote (HTTP Range) or local FastCDC sync from ANY installed base directory!
//!   - `diff`   : Explicit zero-cache installed-tree delta archive (exact reuse + 8 MiB zstd prefix-deltas)
//!   - `apply`  : Verifies base fingerprint and applies `diff` archive with bounded memory
//!   - `verify` : Full archive verification without writing to disk

use crate::cdc::{chunk_ranges, CdcConfig};
use crate::crypto_fs::{
    create_symlink, file_mode, file_mtime_secs, file_read_exact_at, file_write_all_at, load_signing_key,
    load_verifying_key, set_file_mode, set_path_mode, set_path_mtime, sign_block, signing_digest,
    try_reflink_file, verify_block, SIG_BLOCK_LEN,
};
use crate::elf_canon::{
    chunk_oifs_two_tier, is_canonicalizable_magic, reconstruct_elf, try_canonicalize_elf_owned,
    try_canonicalize_elf_with_opts,
};
use crate::format::*;
use crate::seq_split::{
    compress_section_chunks_single_pass, decompress_split_entropy_block_contiguous, RawDCtx, RawDDict,
};
use crate::source::{batch_spans, coalesce_ranges, FileRangeSource, HttpRangeSource, RangeSource};
use crate::tensor_canon::{
    bf16_exp_plane_decode, bf16_exp_plane_encode, bf16_ordered_sub_decode, bf16_ordered_sub_encode,
    detect_safetensors_f16_header, detect_safetensors_f16_payload,
};

#[inline]
fn is_std_zstd_frame(comp: &[u8]) -> bool {
    comp.len() >= 4 && comp[0..4] == [0x28, 0xB5, 0x2F, 0xFD]
}

#[inline]
fn chunk_hash_matches(got: &[u8; 32], expected: &[u8; 32], short: bool) -> bool {
    if short {
        got[..16] == expected[..16]
    } else {
        got == expected
    }
}

#[inline]
fn chunk_hash_key(h: [u8; 32], short: bool) -> [u8; 32] {
    if short {
        let mut k = [0u8; 32];
        k[..16].copy_from_slice(&h[..16]);
        k
    } else {
        h
    }
}

#[inline]
fn apply_chunk_xform(slice: &mut [u8], xform: u8, encode: bool) {
    if xform == XFORM_X86_BCJ {
        x86_bcj_code(slice, encode);
    } else if xform == XFORM_TENSOR_BF16 {
        let tmp = if encode {
            bf16_exp_plane_encode(slice)
        } else {
            bf16_exp_plane_decode(slice)
        };
        slice.copy_from_slice(&tmp);
    }
}
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

const DELTA_MIN_FILE: u64 = 64 * 1024;
const DELTA_CHUNK_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug)]
struct ScannedEntry {
    rel: String,
    full: PathBuf,
    mode: u32,
    mtime: i64,
    kind: u8,
    link_target: Option<String>,
    size: u64,
    cat: u8,
    blake3: [u8; 32],
}

fn classify_file(rel: &str, head: &[u8]) -> u8 {
    if head.len() >= 4 && &head[0..4] == b"PK\x03\x04" {
        return 4;
    }
    if is_canonicalizable_magic(head) {
        return 2;
    }
    if head.len() >= 2 && &head[0..2] == b"MZ" {
        return 0;
    }
    if let Some(ext) = Path::new(rel).extension().and_then(|s| s.to_str()) {
        let e = ext.to_ascii_lowercase();
        if matches!(e.as_str(), "nupkg" | "zip" | "gz" | "xz" | "zst") {
            return 4;
        }
        if matches!(
            e.as_str(),
            "json" | "xml" | "txt" | "props" | "targets" | "cs" | "h" | "c" | "cpp"
                | "md" | "js" | "cjs" | "mjs" | "ts" | "config" | "deps" | "rs" | "toml"
        ) {
            return 1;
        }
    }
    3
}

fn collect_tree(root: &Path) -> Result<(u32, i64, Vec<ScannedEntry>)> {
    let root_meta = fs::symlink_metadata(root).with_context(|| format!("lstat {}", root.display()))?;
    if !root_meta.is_dir() {
        bail!("source path must be a directory: {}", root.display());
    }
    let root_mode = file_mode(&root_meta);
    let root_mtime = file_mtime_secs(&root_meta);
    let mut entries = Vec::new();
    collect_rec(root, "", &mut entries)?;
    entries.sort_by(|a, b| a.rel.cmp(&b.rel));
    Ok((root_mode, root_mtime, entries))
}

fn collect_rec(root: &Path, rel: &str, out: &mut Vec<ScannedEntry>) -> Result<()> {
    let cur = if rel.is_empty() { root.to_path_buf() } else { root.join(rel) };
    for item in fs::read_dir(&cur).with_context(|| format!("readdir {}", cur.display()))? {
        let item = item?;
        let name = item.file_name();
        let name_s = name.to_str().context("non-UTF-8 filename")?;
        let crel = if rel.is_empty() {
            name_s.to_owned()
        } else {
            format!("{rel}/{name_s}")
        };
        let cfull = root.join(&crel);
        let meta = fs::symlink_metadata(&cfull)?;
        let mode = file_mode(&meta);
        let mtime = file_mtime_secs(&meta);
        let ft = meta.file_type();
        if ft.is_dir() {
            out.push(ScannedEntry {
                rel: crel.clone(),
                full: cfull,
                mode,
                mtime,
                kind: ENT_DIR,
                link_target: None,
                size: 0,
                cat: 0,
                blake3: [0; 32],
            });
            collect_rec(root, &crel, out)?;
        } else if ft.is_file() {
            out.push(ScannedEntry {
                rel: crel,
                full: cfull,
                mode,
                mtime,
                kind: ENT_FILE,
                link_target: None,
                size: meta.len(),
                cat: 3,
                blake3: [0; 32],
            });
        } else if ft.is_symlink() {
            let tgt = fs::read_link(&cfull)?;
            let tgt_s = tgt.to_str().context("non-UTF-8 symlink target")?.to_owned();
            out.push(ScannedEntry {
                rel: crel,
                full: cfull,
                mode,
                mtime,
                kind: ENT_SYMLINK,
                link_target: Some(tgt_s),
                size: 0,
                cat: 0,
                blake3: [0; 32],
            });
        } else {
            bail!("unsupported filesystem entry type: {}", cfull.display());
        }
    }
    Ok(())
}

fn blake3_file_and_head(path: &Path) -> Result<([u8; 32], u64, Vec<u8>)> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut head = Vec::with_capacity(16);
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if head.len() < 16 {
            let take = (16 - head.len()).min(n);
            head.extend_from_slice(&buf[..take]);
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((*hasher.finalize().as_bytes(), total, head))
}

fn parallel_hash_entries(entries: &mut [ScannedEntry]) -> Result<()> {
    entries.par_iter_mut().try_for_each(|e| -> Result<()> {
        if e.kind == ENT_FILE {
            let (h, sz, head) = blake3_file_and_head(&e.full)?;
            e.blake3 = h;
            e.size = sz;
            e.cat = classify_file(&e.rel, &head);
        }
        Ok(())
    })
}

fn compute_tree_fingerprint(root_mode: u32, entries: &[ScannedEntry]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&root_mode.to_le_bytes());
    for e in entries {
        h.update(&[e.kind]);
        let eff_mode = if e.kind == ENT_SYMLINK { 0 } else { e.mode };
        h.update(&eff_mode.to_le_bytes());
        h.update(&(e.rel.len() as u32).to_le_bytes());
        h.update(e.rel.as_bytes());
        if e.kind == ENT_FILE {
            h.update(&e.size.to_le_bytes());
            h.update(&e.blake3);
        } else if let Some(ref tgt) = e.link_target {
            h.update(&(tgt.len() as u32).to_le_bytes());
            h.update(tgt.as_bytes());
        }
    }
    *h.finalize().as_bytes()
}

fn normalize_version_path(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        // 1. Dotted version segments: e.g. `8.0.401`, `23.1.5` -> `{v}`
        if b[i].is_ascii_digit() && (i == 0 || !b[i - 1].is_ascii_digit()) {
            let mut j = i;
            let mut dots = 0;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            while j + 1 < b.len() && b[j] == b'.' && b[j + 1].is_ascii_digit() {
                dots += 1;
                j += 1;
                while j < b.len() && b[j].is_ascii_digit() {
                    j += 1;
                }
            }
            if dots >= 2 && (j == b.len() || !b[j].is_ascii_digit()) {
                out.push_str("{v}");
                i = j;
                continue;
            }
        }
        // 2. Content-hash suffixes in build artifacts (Rust crates, JS bundles, Nix/Go):
        //    e.g. `librustc_driver-972b46a09083d334.so`, `libcore-dae1bfd9e20658be.rmeta` -> `-{h}`
        if (b[i] == b'-' || b[i] == b'_' || b[i] == b'.') && i + 1 < b.len() {
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_hexdigit() {
                j += 1;
            }
            let hlen = j - (i + 1);
            let at_boundary = j == b.len() || !b[j].is_ascii_alphanumeric();
            if hlen >= 8 && at_boundary {
                out.push(b[i] as char);
                out.push_str("{h}");
                i = j;
                continue;
            }
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

fn lower_basename(rel: &str) -> String {
    rel.rsplit('/').next().unwrap_or(rel).to_ascii_lowercase()
}

fn choose_window_log(raw_size: u64) -> u32 {
    let mut wl = 18u32;
    while wl < 24 && (1u64 << wl) < raw_size {
        wl += 1;
    }
    wl
}

fn zstd_compress_block(raw: &[u8], level: i32) -> Result<Vec<u8>> {
    let mut c = zstd::bulk::Compressor::new(level)?;
    let wl = choose_window_log(raw.len() as u64);
    c.set_parameter(zstd::zstd_safe::CParameter::WindowLog(wl))?;
    if raw.len() > (4 << 20) {
        c.set_parameter(zstd::zstd_safe::CParameter::EnableLongDistanceMatching(true))?;
    }
    Ok(c.compress(raw)?)
}

fn zstd_compress_with_cdict(raw: &[u8], cdict: &zstd::dict::EncoderDictionary<'_>) -> Result<Vec<u8>> {
    let mut c = zstd::bulk::Compressor::with_prepared_dictionary(cdict)?;
    Ok(c.compress(raw)?)
}

fn zstd_compress_with_cdict_reuse<'a>(
    raw: &[u8],
    cdict: &zstd::zstd_safe::CDict<'a>,
    cctx: &mut zstd::zstd_safe::CCtx<'a>,
) -> Result<Vec<u8>> {
    cctx.reset(zstd::zstd_safe::ResetDirective::SessionOnly)
        .map_err(|e| anyhow::anyhow!("zstd reset: {}", zstd::zstd_safe::get_error_name(e)))?;
    cctx.set_parameter(zstd::zstd_safe::CParameter::ContentSizeFlag(false))
        .map_err(|e| anyhow::anyhow!("zstd csize: {}", zstd::zstd_safe::get_error_name(e)))?;
    cctx.set_parameter(zstd::zstd_safe::CParameter::DictIdFlag(false))
        .map_err(|e| anyhow::anyhow!("zstd dictid: {}", zstd::zstd_safe::get_error_name(e)))?;
    cctx.ref_cdict(cdict)
        .map_err(|e| anyhow::anyhow!("zstd ref_cdict: {}", zstd::zstd_safe::get_error_name(e)))?;
    let bound = zstd::zstd_safe::compress_bound(raw.len());
    let mut out = vec![0u8; bound];
    let n = cctx
        .compress2(&mut out, raw)
        .map_err(|e| anyhow::anyhow!("zstd compress2: {}", zstd::zstd_safe::get_error_name(e)))?;
    out.truncate(n);
    Ok(out)
}

const OIFS_SOLO_BYTES: usize = 2048;
const OIFS_SMALL_AVG_BYTES: usize = 8192;
const STRIPE_BYTES: usize = 64 * 1024;
/// Single-pass zero-blind-gap Zstd sequence-split predecessor window (64 MiB - 256 KiB so
/// `prefix + chunk <= 64 MiB` fits cleanly inside `WindowLog = 26` — covering ENTIRE 30–55 MiB
/// `.text` / `.rodata` / `.rdata` / `__const` sections end-to-end with ZERO blind gap!).
const SEQ_SPLIT_PREFIX_BYTES: usize = 64 * 1024 * 1024 - 256 * 1024;
const STRIPE_PREFIX_BYTES: usize = 4 * 1024 * 1024;

fn zstd_decompress_block(
    comp: &[u8],
    raw_size: usize,
    ddict: Option<&zstd::dict::DecoderDictionary<'_>>,
) -> Result<Vec<u8>> {
    let out = match ddict {
        Some(d) => {
            let mut dec = zstd::bulk::Decompressor::with_prepared_dictionary(d)?;
            dec.decompress(comp, raw_size)?
        }
        None => zstd::bulk::decompress(comp, raw_size)?,
    };
    if out.len() != raw_size {
        bail!("decompressed length mismatch ({} != {raw_size})", out.len());
    }
    Ok(out)
}

fn train_zstd_dict(samples: &[&[u8]], dict_size: usize) -> Option<Vec<u8>> {
    if samples.len() < 16 {
        return None;
    }
    let total: usize = samples.iter().map(|s| s.len()).sum();
    if total < 256 * 1024 {
        return None;
    }
    zstd::dict::from_samples(samples, dict_size).ok()
}

fn zstd_compress_prefix(prefix: &[u8], target: &[u8], level: i32) -> Result<Vec<u8>> {
    let mut cctx = zstd::zstd_safe::CCtx::create();
    cctx.set_parameter(zstd::zstd_safe::CParameter::CompressionLevel(level))
        .map_err(|e| anyhow::anyhow!("zstd param: {}", zstd::zstd_safe::get_error_name(e)))?;
    cctx.set_parameter(zstd::zstd_safe::CParameter::WindowLog(24))
        .map_err(|e| anyhow::anyhow!("zstd wlog: {}", zstd::zstd_safe::get_error_name(e)))?;
    cctx.set_parameter(zstd::zstd_safe::CParameter::EnableLongDistanceMatching(true))
        .map_err(|e| anyhow::anyhow!("zstd ldm: {}", zstd::zstd_safe::get_error_name(e)))?;
    if !prefix.is_empty() {
        cctx.ref_prefix(prefix)
            .map_err(|e| anyhow::anyhow!("zstd ref_prefix: {}", zstd::zstd_safe::get_error_name(e)))?;
    }
    let bound = zstd::zstd_safe::compress_bound(target.len());
    let mut out = vec![0u8; bound];
    let n = cctx
        .compress2(&mut out, target)
        .map_err(|e| anyhow::anyhow!("zstd compress2: {}", zstd::zstd_safe::get_error_name(e)))?;
    out.truncate(n);
    Ok(out)
}

fn zstd_decompress_prefix_into<'a>(
    dctx: &mut zstd::zstd_safe::DCtx<'a>,
    prefix: &'a [u8],
    comp: &[u8],
    out: &mut [u8],
) -> Result<()> {
    if !prefix.is_empty() {
        dctx.ref_prefix(prefix)
            .map_err(|e| anyhow::anyhow!("zstd dctx ref_prefix: {}", zstd::zstd_safe::get_error_name(e)))?;
    } else {
        dctx.ref_prefix(&[])
            .map_err(|e| anyhow::anyhow!("zstd dctx ref_prefix: {}", zstd::zstd_safe::get_error_name(e)))?;
    }
    let n = dctx
        .decompress(out, comp)
        .map_err(|e| anyhow::anyhow!("zstd decompress: {}", zstd::zstd_safe::get_error_name(e)))?;
    if n != out.len() {
        bail!("prefix chunk decompressed {n} bytes, expected {}", out.len());
    }
    Ok(())
}

fn zstd_decompress_prefix(prefix: &[u8], comp: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    let mut dctx = zstd::zstd_safe::DCtx::create();
    let mut out = vec![0u8; raw_len];
    zstd_decompress_prefix_into(&mut dctx, prefix, comp, &mut out)?;
    Ok(out)
}

/// Chunk source descriptor for building blocks in parallel without holding whole tree in RAM.
#[derive(Clone)]
struct ChunkSource {
    blake3: [u8; 32],
    path: Option<PathBuf>, // None when `inline` holds canonical ELF / sideband bytes
    inline: Option<Vec<u8>>,
    file_off: u64,
    len: u32,
    xform: u8,
    cat: u8,
    /// Zone hint for ELF canonical hybrid packing:
    /// 0 = normal, 1 = ELF `.text`, 2 = ELF `.rodata`, 3 = ELF solid metadata/sideband
    zone: u8,
    prefix_ref: BlockPrefixRef,
    base_lower: String,
    block_id: u32,
    block_off: u32,
}

#[derive(Clone)]
pub struct CreateOpts {
    pub level: i32,
    pub block_bytes: usize,
    pub cdc_avg_kb: usize,     // 0 = file/multi-chunk mode, >0 = FastCDC sync mode (e.g. 16 or 32)
    pub elf_canon: bool,       // Address-invariant ELF64/Mach-O/PE32+ canonicalization before chunking
    pub dict_chunks: bool,     // Hybrid zone layout: single-pass split-entropy chunks + solid metadata
    pub order_invariant: bool, // Order-invariant lexicographic function/unwind sorting (survives LTO/PGO/CGU reorder!)
    pub preserve_mtime: bool,  // Opt-in modification timestamp preservation (`FLAG_MTIME`, default false for reproducible archives)
    pub sign_key: Option<PathBuf>,
}

impl Default for CreateOpts {
    fn default() -> Self {
        Self {
            level: 19,
            block_bytes: 8 << 20,
            cdc_avg_kb: 0,
            elf_canon: false,
            dict_chunks: false,
            order_invariant: false,
            preserve_mtime: false,
            sign_key: None,
        }
    }
}

/// Structured progress events emitted by `extract_full`, `sync_from_source`, and `apply_diff`
/// when a caller supplies `ExtractOpts.progress`.
#[derive(Clone, Debug)]
pub enum ProgressEvent {
    /// Archive header, manifest, block table, and optional Ed25519 signature loaded.
    ManifestLoaded {
        entries: usize,
        blocks: usize,
        chunks: usize,
        sig_verified: bool,
    },
    /// Local base directory indexed during `sync` (chunk reuse plan computed).
    BaseIndexed {
        reused_chunks: usize,
        total_chunks: usize,
        blocks_to_fetch: usize,
        bytes_to_fetch: u64,
    },
    /// Incremental progress while fetching/decoding blocks.
    BlocksProgress {
        blocks_done: usize,
        blocks_total: usize,
        bytes_downloaded: u64,
    },
    /// All payloads written, verified, and atomically committed.
    Finished,
}

pub type ProgressCallback = Arc<dyn Fn(ProgressEvent) + Send + Sync>;

#[derive(Clone, Default)]
pub struct ExtractOpts {
    pub pubkey: Option<PathBuf>,
    pub reflink: bool,
    pub atomic: bool,
    /// Optional archive subtree prefix filter (e.g. `"darwin-arm64"` or `"linux-x86_64"`).
    /// When set, `extract_full` and `sync_from_source` materialize ONLY entries under that prefix
    /// (stripping the prefix from output paths) and fetch ONLY the blocks required by those entries!
    /// This enables a single universal multi-platform `.cpk` archive to serve Linux, macOS, and Windows.
    pub prefix: Option<String>,
    pub progress: Option<ProgressCallback>,
}

impl ExtractOpts {
    #[inline]
    fn emit(&self, ev: ProgressEvent) {
        if let Some(ref cb) = self.progress {
            cb(ev);
        }
    }
}

/// Create a full `CPX5` archive (either FastCDC sync-ready or whole-file multi-chunk).
pub fn create_full(src_dir: &Path, out_path: &Path, opts: CreateOpts) -> Result<()> {
    let (root_mode, root_mtime, mut entries) = collect_tree(src_dir)?;
    let use_cdc = opts.cdc_avg_kb > 0;
    let cdc_cfg = CdcConfig::from_avg_kb(opts.cdc_avg_kb.max(4));

    // Step 1: Parallel scan — compute file BLAKE3 + chunk list per file!
    // In CDC mode, each file is chunked with FastCDC (raw bytes, no BCJ so chunks match unmodified installed files!).
    // In non-CDC mode, files <= block_bytes stay as 1 chunk, > block_bytes split on block_bytes, ELF gets x86 BCJ.
    type PlannedChunk = (u64, u32, [u8; 32], u8, u8, BlockPrefixRef, Option<Vec<u8>>);
    type SeqSplitSection = (usize, usize, Vec<(usize, usize)>);
    type SeqSplitJob = (usize, usize, usize, Vec<(usize, usize)>);
    type SeqSplitOut = (usize, usize, Vec<(usize, usize)>, Vec<Vec<u8>>, Vec<(Option<u8>, Vec<u8>)>);

    struct FilePlan {
        blake3: [u8; 32],
        size: u64,
        cat: u8,
        is_canon_elf: bool,
        canon_body: Option<Vec<u8>>,
        /// (file_off, len, chunk_blake3, xform, zone, prefix_ref, inline_opt)
        chunks: Vec<PlannedChunk>,
        /// Single-pass zero-blind-gap sections `(sec_start, sec_end, chunk_spans_rel)` for `seq_split`
        seq_split_sections: Vec<SeqSplitSection>,
        sideband_size: u64,
        sideband_chunks: Vec<(u32, [u8; 32], Vec<u8>)>,
    }

    let plans: Vec<Option<FilePlan>> = entries
        .par_iter()
        .enumerate()
        .map(|(entry_idx, e)| -> Result<Option<FilePlan>> {
            if e.kind != ENT_FILE {
                return Ok(None);
            }
            let data = fs::read(&e.full)?;
            let sz = data.len() as u64;
            let file_hash = *blake3::hash(&data).as_bytes();
            let cat = classify_file(&e.rel, &data[..data.len().min(16)]);
            let no_pref = BlockPrefixRef { entry_idx: u32::MAX, pref_off: 0, pref_len: 0 };

            if opts.elf_canon && cat == 2 {
                if let Some(ce) = try_canonicalize_elf_with_opts(data, opts.order_invariant) {
                    let mut chs = Vec::new();
                    let mut seq_split_sections: Vec<SeqSplitSection> = Vec::new();
                    if use_cdc && opts.dict_chunks {
                        let mut segs: Vec<(usize, usize, u8)> = Vec::new();
                        let mut special: Vec<(usize, usize, u8)> = Vec::new();
                        if ce.tx_size > 0 {
                            special.push((ce.tx_off, ce.tx_off + ce.tx_size, 1));
                        }
                        if ce.ro_size > 0 {
                            special.push((ce.ro_off, ce.ro_off + ce.ro_size, 2));
                        }
                        for &(eo, esz) in &ce.extra_cdc {
                            if esz > 0 {
                                special.push((eo, eo + esz, 2));
                            }
                        }
                        special.sort_by_key(|x| x.0);
                        let mut cur = 0usize;
                        for (s, end, z) in special {
                            if s < cur {
                                continue;
                            }
                            if s > cur {
                                segs.push((cur, s, 3));
                            }
                            if end > s {
                                segs.push((s, end, z));
                                cur = end;
                            }
                        }
                        if cur < ce.body.len() {
                            segs.push((cur, ce.body.len(), 3));
                        }
                        for (s, end, z) in segs {
                            if z == 1 || z == 2 {
                                let ranges = if z == 1 && !ce.oifs_fn_spans.is_empty() {
                                    // 2-Tier Function-Aligned Chunking for `OFS1`:
                                    // Large functions (>= OIFS_SOLO_BYTES) become solo chunks (zero birthday paradox!);
                                    // small functions group via content-defined function cuts (~OIFS_SMALL_AVG_BYTES avg).
                                    chunk_oifs_two_tier(&ce.body[s..end], &ce.oifs_fn_spans, OIFS_SOLO_BYTES, OIFS_SMALL_AVG_BYTES)
                                } else {
                                    chunk_ranges(&ce.body[s..end], cdc_cfg)
                                };
                                // Zero-blind-gap per-chunk prefix: EVERY chunk `k > 0` sees the immediately
                                // preceding `min(ro, SEQ_SPLIT_PREFIX_BYTES)` bytes up to `ro - 1`!
                                // Single-pass `ZSTD_generateSequences` + `ZSTD_compressSequences` produces
                                // 100% standard RFC 8878 Zstd frames 10-15x faster than per-stripe CDict!
                                for &(ro, len) in &ranges {
                                    let off = s + ro;
                                    let pref_start = off.saturating_sub(SEQ_SPLIT_PREFIX_BYTES).max(s);
                                    let pref_len = off - pref_start;
                                    let pref = if pref_len > 0 {
                                        BlockPrefixRef {
                                            entry_idx: entry_idx as u32,
                                            pref_off: pref_start as u64,
                                            pref_len: pref_len as u32,
                                        }
                                    } else {
                                        no_pref
                                    };
                                    let sl = &ce.body[off..off + len];
                                    let ch_h = *blake3::hash(sl).as_bytes();
                                    chs.push((off as u64, len as u32, ch_h, XFORM_RAW, z, pref, Some(sl.to_vec())));
                                }
                                seq_split_sections.push((s, end, ranges));
                            } else {
                                let mut off = s;
                                while off < end {
                                    let len = (end - off).min(8 << 20);
                                    let sl = &ce.body[off..off + len];
                                    let ch_h = *blake3::hash(sl).as_bytes();
                                    chs.push((off as u64, len as u32, ch_h, XFORM_RAW, 3, no_pref, Some(sl.to_vec())));
                                    off += len;
                                }
                            }
                        }
                    } else if use_cdc {
                        for (off, len) in chunk_ranges(&ce.body, cdc_cfg) {
                            let sl = &ce.body[off..off + len];
                            let ch_h = *blake3::hash(sl).as_bytes();
                            chs.push((off as u64, len as u32, ch_h, XFORM_RAW, 0, no_pref, Some(sl.to_vec())));
                        }
                    } else {
                        let step = opts.block_bytes;
                        let mut off = 0usize;
                        while off < ce.body.len() {
                            let len = (ce.body.len() - off).min(step);
                            let sl = &ce.body[off..off + len];
                            let ch_h = *blake3::hash(sl).as_bytes();
                            chs.push((off as u64, len as u32, ch_h, XFORM_RAW, 0, no_pref, Some(sl.to_vec())));
                            off += len;
                        }
                    }
                    let sb_sz = ce.sideband.len() as u64;
                    let mut sb_chs = Vec::new();
                    let sb_step = if opts.dict_chunks { 8 << 20 } else { opts.block_bytes.max(256 * 1024) };
                    let mut soff = 0usize;
                    while soff < ce.sideband.len() {
                        let slen = (ce.sideband.len() - soff).min(sb_step);
                        let sl = &ce.sideband[soff..soff + slen];
                        let sh = *blake3::hash(sl).as_bytes();
                        sb_chs.push((slen as u32, sh, sl.to_vec()));
                        soff += slen;
                    }
                    return Ok(Some(FilePlan {
                        blake3: file_hash,
                        size: sz,
                        cat,
                        is_canon_elf: true,
                        canon_body: if use_cdc && opts.dict_chunks { Some(ce.body) } else { None },
                        chunks: chs,
                        seq_split_sections,
                        sideband_size: sb_sz,
                        sideband_chunks: sb_chs,
                    }));
                }
                let data = fs::read(&e.full)?;
                let mut chs = Vec::new();
                if !data.is_empty() {
                    if use_cdc {
                        for (off, len) in chunk_ranges(&data, cdc_cfg) {
                            let ch_h = *blake3::hash(&data[off..off + len]).as_bytes();
                            chs.push((off as u64, len as u32, ch_h, XFORM_RAW, 0, no_pref, None));
                        }
                    } else {
                        let xform = if cat == 2 && data.len() >= 4096 && &data[0..4] == b"\x7fELF" { XFORM_X86_BCJ } else { XFORM_RAW };
                        let step = opts.block_bytes;
                        let mut off = 0usize;
                        while off < data.len() {
                            let len = (data.len() - off).min(step);
                            let ch_h = *blake3::hash(&data[off..off + len]).as_bytes();
                            chs.push((off as u64, len as u32, ch_h, xform, 0, no_pref, None));
                            off += len;
                        }
                    }
                }
                return Ok(Some(FilePlan {
                    blake3: file_hash,
                    size: sz,
                    cat,
                    is_canon_elf: false,
                    canon_body: None,
                    chunks: chs,
                    seq_split_sections: Vec::new(),
                    sideband_size: 0,
                    sideband_chunks: Vec::new(),
                }));
            }

            let mut chs = Vec::new();
            let mut ar_stripe_body: Option<Vec<u8>> = None;
            if !data.is_empty() {
                if use_cdc {
                    // For large GNU `ar` static libraries (`!<arch>\n`, e.g. `.a` >= 512 KiB) in `--dict-chunks` mode:
                    // give each FastCDC chunk its own 1-chunk block with a 0-overhead Per-Stripe Predecessor CDict
                    // (zone 2) so unchanged `.a` regions never suffer 1 MiB solid-block amplification!
                    let is_large_ar = opts.dict_chunks
                        && data.len() >= STRIPE_BYTES
                        && data.len() >= 8
                        && &data[0..8] == b"!<arch>\n"
                        && e.rel.ends_with(".a");
                    if is_large_ar {
                        let mut stripe_start = 0usize;
                        let mut stripe_cnt = 0usize;
                        let mut cur_pref = no_pref;
                        for (off, len) in chunk_ranges(&data, cdc_cfg) {
                            if stripe_cnt > 0 && (off + len - stripe_start) > STRIPE_BYTES {
                                stripe_start = off;
                                stripe_cnt = 0;
                                let pref_start = stripe_start.saturating_sub(STRIPE_PREFIX_BYTES);
                                cur_pref = BlockPrefixRef {
                                    entry_idx: entry_idx as u32,
                                    pref_off: pref_start as u64,
                                    pref_len: (stripe_start - pref_start) as u32,
                                };
                            }
                            let sl = &data[off..off + len];
                            let ch_h = *blake3::hash(sl).as_bytes();
                            chs.push((off as u64, len as u32, ch_h, XFORM_RAW, 2, cur_pref, Some(sl.to_vec())));
                            stripe_cnt += 1;
                        }
                        ar_stripe_body = Some(data);
                    } else {
                        for (off, len) in chunk_ranges(&data, cdc_cfg) {
                            let ch_h = *blake3::hash(&data[off..off + len]).as_bytes();
                            chs.push((off as u64, len as u32, ch_h, XFORM_RAW, 0, no_pref, None));
                        }
                    }
                } else if let Some(pay_off) = detect_safetensors_f16_payload(&e.rel, &data) {
                    // Lossless BF16/FP16 `.safetensors` archive encoding:
                    // keep JSON header verbatim (`XFORM_RAW`) and apply `XFORM_TENSOR_BF16`
                    // (exponent-plane split `rol16(w, 1)`) to 8 MiB payload chunks!
                    let step = opts.block_bytes.max(1 << 20);
                    let hdr_h = *blake3::hash(&data[..pay_off]).as_bytes();
                    chs.push((0u64, pay_off as u32, hdr_h, XFORM_RAW, 0, no_pref, None));
                    let mut off = pay_off;
                    while off < data.len() {
                        let len = (data.len() - off).min(step);
                        let ch_h = *blake3::hash(&data[off..off + len]).as_bytes();
                        chs.push((off as u64, len as u32, ch_h, XFORM_TENSOR_BF16, 0, no_pref, None));
                        off += len;
                    }
                } else {
                    let xform = if cat == 2 && data.len() >= 4096 && &data[0..4] == b"\x7fELF" { XFORM_X86_BCJ } else { XFORM_RAW };
                    let step = opts.block_bytes;
                    let mut off = 0usize;
                    while off < data.len() {
                        let len = (data.len() - off).min(step);
                        let ch_h = *blake3::hash(&data[off..off + len]).as_bytes();
                        chs.push((off as u64, len as u32, ch_h, xform, 0, no_pref, None));
                        off += len;
                    }
                }
            }
            Ok(Some(FilePlan {
                blake3: file_hash,
                size: sz,
                cat,
                is_canon_elf: false,
                canon_body: ar_stripe_body,
                chunks: chs,
                seq_split_sections: Vec::new(),
                sideband_size: 0,
                sideband_chunks: Vec::new(),
            }))
        })
        .collect::<Result<Vec<_>>>()?;

    for (e, pl) in entries.iter_mut().zip(plans.iter()) {
        if let Some(p) = pl {
            e.blake3 = p.blake3;
            e.size = p.size;
            e.cat = p.cat;
        }
    }

    let mut file_order: Vec<usize> = (0..entries.len()).filter(|&i| entries[i].kind == ENT_FILE).collect();
    file_order.sort_by(|&a, &b| {
        let ea = &entries[a];
        let eb = &entries[b];
        ea.cat
            .cmp(&eb.cat)
            .then_with(|| lower_basename(&ea.rel).cmp(&lower_basename(&eb.rel)))
            .then_with(|| ea.rel.cmp(&eb.rel))
    });

    let mut chunk_map: HashMap<([u8; 32], u8), u32> = HashMap::new();
    let mut chunk_owner_entry: Vec<u32> = Vec::new();
    let mut uniq_chunks: Vec<ChunkSource> = Vec::new();
    let mut file_chunk_ids: Vec<Vec<u32>> = vec![Vec::new(); entries.len()];
    let mut file_sb_chunk_ids: Vec<Vec<u32>> = vec![Vec::new(); entries.len()];
    let mut any_canon_elf = false;

    let no_pref = BlockPrefixRef { entry_idx: u32::MAX, pref_off: 0, pref_len: 0 };
    for &fi in &file_order {
        let e = &entries[fi];
        let pl = plans[fi].as_ref().unwrap();
        let bn = lower_basename(&e.rel);
        let mut ids = Vec::with_capacity(pl.chunks.len());
        for (foff, len, ch_h, xf, zone, pref, inl) in &pl.chunks {
            let cid = match chunk_map.get(&(*ch_h, *xf)) {
                Some(&id) => {
                    // If a chunk is deduplicated across TWO different entries (e.g. shared `.rodata`
                    // between `darwin-arm64/canonpack` and `linux-x86_64/canonpack` in a universal
                    // multi-platform archive), it MUST NOT depend on one entry's stripe prefix —
                    // otherwise `--prefix linux-x86_64` would fail trying to read `darwin-arm64`'s
                    // prefix! Making cross-entry shared chunks self-contained keeps `--prefix` safe
                    // while preserving 100% of cross-entry deduplication!
                    if chunk_owner_entry[id as usize] != fi as u32 {
                        uniq_chunks[id as usize].prefix_ref = no_pref;
                    }
                    id
                }
                None => {
                    let id = uniq_chunks.len() as u32;
                    chunk_map.insert((*ch_h, *xf), id);
                    chunk_owner_entry.push(fi as u32);
                    uniq_chunks.push(ChunkSource {
                        blake3: *ch_h,
                        path: if inl.is_some() { None } else { Some(e.full.clone()) },
                        inline: inl.clone(),
                        file_off: *foff,
                        len: *len,
                        xform: *xf,
                        cat: e.cat,
                        zone: *zone,
                        prefix_ref: *pref,
                        base_lower: bn.clone(),
                        block_id: 0,
                        block_off: 0,
                    });
                    id
                }
            };
            ids.push(cid);
        }
        file_chunk_ids[fi] = ids;

        if pl.is_canon_elf {
            any_canon_elf = true;
            let mut sb_ids = Vec::with_capacity(pl.sideband_chunks.len());
            for (slen, sh, sdata) in &pl.sideband_chunks {
                let cid = match chunk_map.get(&(*sh, XFORM_RAW)) {
                    Some(&id) => id,
                    None => {
                        let id = uniq_chunks.len() as u32;
                        chunk_map.insert((*sh, XFORM_RAW), id);
                        chunk_owner_entry.push(fi as u32);
                        uniq_chunks.push(ChunkSource {
                            blake3: *sh,
                            path: None,
                            inline: Some(sdata.clone()),
                            file_off: 0,
                            len: *slen,
                            xform: XFORM_RAW,
                            cat: 5,
                            zone: if opts.dict_chunks { 3 } else { 0 },
                            prefix_ref: no_pref,
                            base_lower: format!("{bn}.sideband"),
                            block_id: 0,
                            block_off: 0,
                        });
                        id
                    }
                };
                sb_ids.push(cid);
            }
            file_sb_chunk_ids[fi] = sb_ids;
        }
    }

    // Step 3: Pack unique chunks into blocks!
    // In hybrid `--dict-chunks` mode:
    //   - zone 1 (`.text`) and zone 2 (`.rodata`): 1 chunk per block (ZERO block amplification!).
    //     Chunks in stripes >= 1 use a ZERO-OVERHEAD 4 MiB Per-Stripe Predecessor CDict (`block_prefixes`);
    //     stripe 0 chunks (no predecessor) use a small trained zstd dict (`dicts`).
    //   - zone 3 (ELF metadata/strings/sideband): solid blocks up to 8 MiB.
    //   - zone 0 (regular non-ELF files): standard `opts.block_bytes` blocks.
    let mut dicts: Vec<Vec<u8>> = Vec::new();
    let mut zone_to_dict_id: [u8; 4] = [0; 4];

    // Only train/embed a 64 KiB Zstd dict for zone `z` when enough unprefixed chunks remain
    // (>= 16 unprefixed chunks, ~256 KiB); with chunk-0 solo bootstrap, only 1 chunk per section is
    // unprefixed, saving ~128 KiB raw (~70 KiB compressed) from EVERY archive & sync manifest!
    if opts.dict_chunks && use_cdc {
        for z in [1u8, 2u8] {
            let unpref_chunks: usize = uniq_chunks
                .iter()
                .filter(|c| c.zone == z && c.prefix_ref.entry_idx == u32::MAX)
                .count();
            if unpref_chunks < 16 {
                continue;
            }
            let z_chunks: Vec<&[u8]> = uniq_chunks
                .iter()
                .filter(|c| c.zone == z)
                .filter_map(|c| c.inline.as_deref())
                .collect();
            if z_chunks.len() >= 16 {
                let tot: usize = z_chunks.iter().map(|s| s.len()).sum();
                let step = (tot / (8 << 20)).max(1);
                let mut samp = Vec::new();
                let mut acc = 0usize;
                for (idx, &s) in z_chunks.iter().enumerate() {
                    if idx % step != 0 {
                        continue;
                    }
                    if acc + s.len() > (8 << 20) {
                        break;
                    }
                    samp.push(s);
                    acc += s.len();
                }
                if let Some(d) = train_zstd_dict(&samp, 64 * 1024) {
                    dicts.push(d);
                    zone_to_dict_id[z as usize] = dicts.len() as u8;
                }
            }
        }
    }

    // (start_chunk, end_chunk, raw_sz, dict_id, prefix_ref)
    let mut block_ranges: Vec<(usize, usize, u64, u8, BlockPrefixRef)> = Vec::new();
    let mut any_stripe_prefix = false;
    let mut ci = 0usize;
    while ci < uniq_chunks.len() {
        let start = ci;
        let z = uniq_chunks[ci].zone;
        let bid = block_ranges.len() as u32;
        if opts.dict_chunks && (z == 1 || z == 2) {
            let clen = uniq_chunks[ci].len as u64;
            let pref = uniq_chunks[ci].prefix_ref;
            let did = if pref.entry_idx != u32::MAX {
                any_stripe_prefix = true;
                0
            } else {
                zone_to_dict_id[z as usize]
            };
            uniq_chunks[ci].block_id = bid;
            uniq_chunks[ci].block_off = 0;
            ci += 1;
            block_ranges.push((start, ci, clen, did, pref));
            continue;
        }
        let max_blk = if opts.dict_chunks && z == 3 {
            8u64 << 20
        } else if opts.dict_chunks && use_cdc && z == 0 {
            // Cap Zone 0 small-file solid blocks at 64 KiB in `--dict-chunks` sync mode so changing
            // 1 small header/metadata file doesn't amplify into downloading a 1 MiB solid block!
            (opts.block_bytes as u64).min(64 * 1024)
        } else {
            opts.block_bytes as u64
        };
        let mut raw_sz = 0u64;
        while ci < uniq_chunks.len() {
            if opts.dict_chunks && uniq_chunks[ci].zone != z {
                break;
            }
            let clen = uniq_chunks[ci].len as u64;
            let cap = if !use_cdc
                && ci > start
                && uniq_chunks[ci].cat == uniq_chunks[ci - 1].cat
                && uniq_chunks[ci].base_lower == uniq_chunks[ci - 1].base_lower
            {
                ((opts.block_bytes as u64) * 3 / 2).min(16 << 20)
            } else {
                max_blk
            };
            if ci > start && raw_sz + clen > cap {
                break;
            }
            uniq_chunks[ci].block_id = bid;
            uniq_chunks[ci].block_off = raw_sz as u32;
            raw_sz += clen;
            ci += 1;
            if raw_sz >= max_blk && use_cdc {
                break;
            }
        }
        block_ranges.push((start, ci, raw_sz, 0, no_pref));
    }

    // Step 4: Parallel zstd compression!
    // Group blocks sharing the SAME `(entry_idx, pref_off, pref_len)` stripe prefix so we build
    // ONE `EncoderDictionary` per 1 MiB stripe (instead of rebuilding per 16 KiB chunk -> ~5x faster encode!)
    let prepared_cdicts: Vec<zstd::dict::EncoderDictionary<'_>> = dicts
        .iter()
        .map(|d| zstd::dict::EncoderDictionary::copy(d, opts.level))
        .collect();

    let mut stripe_groups: HashMap<(u32, u64, u32), Vec<usize>> = HashMap::new();
    let mut non_prefix_blocks: Vec<usize> = Vec::new();
    for (bi, &(_, _, _, _, pref)) in block_ranges.iter().enumerate() {
        if pref.entry_idx != u32::MAX {
            stripe_groups
                .entry((pref.entry_idx, pref.pref_off, pref.pref_len))
                .or_default()
                .push(bi);
        } else {
            non_prefix_blocks.push(bi);
        }
    }

    let mut comp_blocks: Vec<Vec<u8>> = vec![Vec::new(); block_ranges.len()];

    // 4a-pre. Single-pass zero-blind-gap Zstd sequence-split compression for all canonical ELF/Mach-O/PE
    //         sections! Runs `ZSTD_generateSequences` ONCE per section with a 64 MiB sliding window
    //         (0-byte blind gap between adjacent chunks!) and encodes every unique chunk in parallel via
    //         `ZSTD_compressSequences` -> 10-15x faster than per-stripe CDict + tighter compression!
    let mut seq_split_done: Vec<bool> = vec![false; block_ranges.len()];
    // Map `(entry_idx, file_off, len) -> block_id` ONLY for 1-chunk blocks whose canonical owner
    // is `entry_idx` (so chunks deduplicated across two binaries do not clobber each other!).
    let mut blk_by_pos: HashMap<(u32, u64, u32), usize> = HashMap::new();
    for (bi, &(start, end, _, _, pref)) in block_ranges.iter().enumerate() {
        if end == start + 1 {
            let ch = &uniq_chunks[start];
            if pref.entry_idx != u32::MAX {
                blk_by_pos.insert((pref.entry_idx, ch.file_off, ch.len), bi);
            }
        }
    }
    // Also map chunk 0 of each `seq_split_section` (which has `pref == no_pref`) ONLY if `ch.file_off`
    // matches `s` AND the block isn't already owned by another entry (prevents cross-binary dedup
    // from tagging a standard Zstd frame with an entropy dict or vice-versa)!
    for (ei, pl_opt) in plans.iter().enumerate() {
        let Some(pl) = pl_opt else { continue };
        if pl.seq_split_sections.is_empty() {
            continue;
        }
        let mut sec_starts: HashSet<(u64, u32)> = HashSet::new();
        for (s, _, ranges) in &pl.seq_split_sections {
            if let Some(&(ro, len)) = ranges.first() {
                sec_starts.insert(((*s + ro) as u64, len as u32));
            }
        }
        for &cid in &file_chunk_ids[ei] {
            let ch = &uniq_chunks[cid as usize];
            let bi = ch.block_id as usize;
            let (bs, be, _, _, pref) = block_ranges[bi];
            if be == bs + 1
                && pref.entry_idx == u32::MAX
                && (ch.zone == 1 || ch.zone == 2)
                && sec_starts.contains(&(ch.file_off, ch.len))
            {
                blk_by_pos.entry((ei as u32, ch.file_off, ch.len)).or_insert(bi);
            }
        }
    }
    let mut sec_jobs: Vec<SeqSplitJob> = Vec::new();
    for (ei, pl_opt) in plans.iter().enumerate() {
        let Some(pl) = pl_opt else { continue };
        for (s, end, ranges) in &pl.seq_split_sections {
            sec_jobs.push((ei, *s, *end, ranges.clone()));
        }
    }
    let n_sec_jobs = sec_jobs.len().max(1);
    let avail_dict_slots = 255usize.saturating_sub(dicts.len());
    // Distribute the 255 available 1-byte `dict_id` slots across sections proportional to chunk count
    // (each entropy dict is only ~170 bytes; large heterogeneous sections like `.rdata`/`__const` get up to 24!).
    let total_sec_chunks: usize = sec_jobs.iter().map(|j| j.3.len()).sum::<usize>().max(1);
    let sec_budgets: Vec<usize> = sec_jobs
        .iter()
        .map(|j| {
            if avail_dict_slots == 0 {
                0
            } else if avail_dict_slots <= n_sec_jobs {
                1
            } else {
                let share = (avail_dict_slots * j.3.len()) / total_sec_chunks;
                share.clamp(1, 24)
            }
        })
        .collect();
    let sec_frames: Vec<SeqSplitOut> = sec_jobs
        .into_par_iter()
        .zip(sec_budgets.into_par_iter())
        .map(|((ei, s, end, ranges), max_k)| -> Result<_> {
            let body = plans[ei]
                .as_ref()
                .and_then(|p| p.canon_body.as_deref())
                .context("missing canon_body for seq_split")?;
            let (eds, frames) = compress_section_chunks_single_pass(
                &body[s..end],
                &ranges,
                opts.level,
                SEQ_SPLIT_PREFIX_BYTES,
                max_k,
            )?;
            Ok((ei, s, ranges, eds, frames))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut any_split_entropy = false;
    for (ei, s, ranges, eds, frames) in sec_frames {
        // Only register this section's clustered entropy dicts if all fit in the remaining `1..=255` slots;
        // otherwise skip assigning them (fall back cleanly to standard frame pass below).
        if !eds.is_empty() && dicts.len() + eds.len() <= 255 {
            let base_id = dicts.len() as u8 + 1;
            dicts.extend(eds);
            for (&(ro, len), (local_did, frame)) in ranges.iter().zip(frames) {
                let off = (s + ro) as u64;
                if let Some(&bi) = blk_by_pos.get(&(ei as u32, off, len as u32)) {
                    if !seq_split_done[bi] {
                        comp_blocks[bi] = frame;
                        if let Some(ld) = local_did {
                            block_ranges[bi].3 = base_id + ld;
                            any_split_entropy = true;
                        }
                        seq_split_done[bi] = true;
                    }
                }
            }
        } else if eds.is_empty() {
            for (&(ro, len), (_, frame)) in ranges.iter().zip(frames) {
                let off = (s + ro) as u64;
                if let Some(&bi) = blk_by_pos.get(&(ei as u32, off, len as u32)) {
                    if !seq_split_done[bi] {
                        comp_blocks[bi] = frame;
                        seq_split_done[bi] = true;
                    }
                }
            }
        }
    }

    // 4a. Compress remaining non-prefix blocks in parallel
    let non_pref_out: Vec<(usize, Vec<u8>)> = non_prefix_blocks
        .par_iter()
        .filter(|&&bi| !seq_split_done[bi])
        .map(|&bi| -> Result<(usize, Vec<u8>)> {
            let (start, end, raw_sz, dict_id, _) = block_ranges[bi];
            let mut raw = vec![0u8; raw_sz as usize];
            for ch in &uniq_chunks[start..end] {
                let dst = &mut raw[ch.block_off as usize..ch.block_off as usize + ch.len as usize];
                if let Some(ref inl) = ch.inline {
                    dst.copy_from_slice(inl);
                } else {
                    let f = File::open(ch.path.as_ref().unwrap())?;
                    file_read_exact_at(&f, dst, ch.file_off)?;
                }
                apply_chunk_xform(dst, ch.xform, true);
            }
            let c = if dict_id > 0 {
                zstd_compress_with_cdict(&raw, &prepared_cdicts[(dict_id - 1) as usize])?
            } else {
                zstd_compress_block(&raw, opts.level)?
            };
            Ok((bi, c))
        })
        .collect::<Result<Vec<_>>>()?;
    for (bi, c) in non_pref_out {
        comp_blocks[bi] = c;
    }

    // 4b. Compress any remaining stripe-prefixed blocks (e.g., `.a` static archives) via thread-local CCtx
    let stripe_list: Vec<((u32, u64, u32), Vec<usize>)> = stripe_groups
        .into_iter()
        .filter_map(|(k, bis)| {
            let rem: Vec<usize> = bis.into_iter().filter(|&bi| !seq_split_done[bi]).collect();
            if rem.is_empty() { None } else { Some((k, rem)) }
        })
        .collect();
    let pref_out: Vec<Vec<(usize, Vec<u8>)>> = stripe_list
        .par_iter()
        .map_init(
            zstd::zstd_safe::CCtx::create,
            |cctx, &((eidx, poff, plen), ref bis)| -> Result<Vec<(usize, Vec<u8>)>> {
                let body = plans[eidx as usize]
                    .as_ref()
                    .and_then(|p| p.canon_body.as_deref())
                    .context("missing canon_body for stripe prefix")?;
                let pref_slice = &body[poff as usize..poff as usize + plen as usize];
                let mut local = Vec::with_capacity(bis.len());
                // Guard against the 1-in-2^32 chance a raw binary prefix begins with ZSTD_MAGIC_DICTIONARY!
                let looks_like_zdict = pref_slice.len() >= 4
                    && pref_slice[0..4] == [0x37, 0xA4, 0x30, 0xEC];
                if looks_like_zdict {
                    let cdict = zstd::zstd_safe::create_cdict(pref_slice, opts.level);
                    for &bi in bis {
                        let (start, _, _, _, _) = block_ranges[bi];
                        let raw = uniq_chunks[start].inline.as_deref().context("missing inline chunk")?;
                        let c = zstd_compress_with_cdict_reuse(raw, &cdict, cctx)?;
                        local.push((bi, c));
                    }
                } else {
                    cctx.reset(zstd::zstd_safe::ResetDirective::SessionAndParameters)
                        .map_err(|e| anyhow::anyhow!("zstd reset: {}", zstd::zstd_safe::get_error_name(e)))?;
                    cctx.set_parameter(zstd::zstd_safe::CParameter::CompressionLevel(opts.level))
                        .map_err(|e| anyhow::anyhow!("zstd level: {}", zstd::zstd_safe::get_error_name(e)))?;
                    if opts.level >= 18 {
                        let wl = choose_window_log((pref_slice.len() + STRIPE_BYTES) as u64).min(23);
                        cctx.set_parameter(zstd::zstd_safe::CParameter::WindowLog(wl))
                            .map_err(|e| anyhow::anyhow!("zstd wlog: {}", zstd::zstd_safe::get_error_name(e)))?;
                        // B-tree matchfinder requires `chainLog = windowLog + 1` (up to 24) to avoid
                        // truncating prefix positions (e.g. `ChainLog(23)` for 4 MiB, `ChainLog(24)` for 8 MiB)!
                        cctx.set_parameter(zstd::zstd_safe::CParameter::ChainLog((wl + 1).min(24)))
                            .map_err(|e| anyhow::anyhow!("zstd clog: {}", zstd::zstd_safe::get_error_name(e)))?;
                    }
                    cctx.set_parameter(zstd::zstd_safe::CParameter::ContentSizeFlag(false))
                        .map_err(|e| anyhow::anyhow!("zstd csize: {}", zstd::zstd_safe::get_error_name(e)))?;
                    cctx.set_parameter(zstd::zstd_safe::CParameter::DictIdFlag(false))
                        .map_err(|e| anyhow::anyhow!("zstd dictid: {}", zstd::zstd_safe::get_error_name(e)))?;
                    cctx.load_dictionary(pref_slice)
                        .map_err(|e| anyhow::anyhow!("zstd load_dict: {}", zstd::zstd_safe::get_error_name(e)))?;
                    for &bi in bis {
                        let (start, _, _, _, _) = block_ranges[bi];
                        let raw = uniq_chunks[start].inline.as_deref().context("missing inline chunk")?;
                        cctx.reset(zstd::zstd_safe::ResetDirective::SessionOnly)
                            .map_err(|e| anyhow::anyhow!("zstd reset: {}", zstd::zstd_safe::get_error_name(e)))?;
                        let bound = zstd::zstd_safe::compress_bound(raw.len());
                        let mut out = vec![0u8; bound];
                        let n = cctx
                            .compress2(&mut out, raw)
                            .map_err(|e| anyhow::anyhow!("zstd compress2: {}", zstd::zstd_safe::get_error_name(e)))?;
                        out.truncate(n);
                        local.push((bi, out));
                    }
                }
                Ok(local)
            },
        )
        .collect::<Result<Vec<_>>>()?;
    for group in pref_out {
        for (bi, c) in group {
            comp_blocks[bi] = c;
        }
    }

    // Step 5: Build manifest and write CPX5 container
    let chunks_meta: Vec<ChunkMeta> = uniq_chunks
        .iter()
        .map(|c| ChunkMeta {
            blake3: c.blake3,
            len: c.len,
            block_id: c.block_id,
            block_off: c.block_off,
            xform: c.xform,
        })
        .collect();

    let mtimes = if opts.preserve_mtime {
        Some((root_mtime, entries.iter().map(|e| e.mtime).collect()))
    } else {
        None
    };

    let man_entries: Vec<ManifestEntry> = entries
        .into_iter()
        .enumerate()
        .map(|(i, e)| {
            let body = match e.kind {
                ENT_DIR => EntryBody::Dir,
                ENT_SYMLINK => EntryBody::Symlink { target: e.link_target.unwrap() },
                ENT_FILE => {
                    let pl = plans[i].as_ref().unwrap();
                    if pl.is_canon_elf {
                        EntryBody::FileCanonElf {
                            size: e.size,
                            blake3: e.blake3,
                            chunk_ids: std::mem::take(&mut file_chunk_ids[i]),
                            sideband_size: pl.sideband_size,
                            sideband_chunk_ids: std::mem::take(&mut file_sb_chunk_ids[i]),
                        }
                    } else {
                        EntryBody::FileChunks {
                            size: e.size,
                            blake3: e.blake3,
                            chunk_ids: std::mem::take(&mut file_chunk_ids[i]),
                        }
                    }
                }
                _ => unreachable!(),
            };
            ManifestEntry { rel: e.rel, mode: e.mode, body }
        })
        .collect();

    let has_dicts = !dicts.is_empty();
    let block_dicts: Vec<u8> = if has_dicts {
        block_ranges.iter().map(|b| b.3).collect()
    } else {
        Vec::new()
    };
    let block_prefixes: Vec<BlockPrefixRef> = if any_stripe_prefix {
        block_ranges.iter().map(|b| b.4).collect()
    } else {
        Vec::new()
    };

    let manifest = Manifest {
        root_mode,
        base_fp: [0; 32],
        dicts,
        block_dicts,
        block_prefixes,
        mtimes,
        chunks: chunks_meta,
        entries: man_entries,
    };
    let block_sizes: Vec<(u64, u64)> = block_ranges
        .iter()
        .zip(&comp_blocks)
        .map(|(&(_, _, raw_sz, _, _), comp)| (raw_sz, comp.len() as u64))
        .collect();
    let short_chunk_hash = true;
    let man_raw = manifest.encode_compact_v2(&block_sizes, short_chunk_hash);
    let man_comp = zstd_compress_block(&man_raw, opts.level)?;
    let btab_off = HEADER_SIZE as u64 + man_comp.len() as u64;

    let signed = opts.sign_key.is_some();
    let hdr = Header {
        version: VERSION,
        flags: FLAG_COMPACT_META
            | FLAG_COMPACT_META_V2
            | (if short_chunk_hash { FLAG_SHORT_CHUNK_HASH } else { 0 })
            | (if any_split_entropy { FLAG_SPLIT_ENTROPY } else { 0 })
            | (if opts.preserve_mtime { FLAG_MTIME } else { 0 })
            | (if use_cdc { FLAG_CDC } else { 0 })
            | (if signed { FLAG_SIGNED } else { 0 })
            | (if any_canon_elf { FLAG_ELF_CANON } else { 0 })
            | (if has_dicts { FLAG_DICTS } else { 0 })
            | (if any_stripe_prefix { FLAG_STRIPE_PREFIX } else { 0 })
            | (if opts.order_invariant && any_canon_elf { FLAG_ORDER_INVARIANT } else { 0 }),
        cdc_avg_kb: if use_cdc { opts.cdc_avg_kb as u32 } else { 0 },
        n_blocks: block_ranges.len() as u32,
        n_deltas: 0,
        man_raw: man_raw.len() as u64,
        man_comp: man_comp.len() as u64,
        dtab_raw: 0,
        dtab_comp: 0,
        btab_off,
    };
    let hdr_bytes = hdr.encode();

    let mut out = File::create(out_path).with_context(|| format!("create {}", out_path.display()))?;
    out.write_all(&hdr_bytes)?;
    out.write_all(&man_comp)?;
    if let Some(ref sk_path) = opts.sign_key {
        let sk = load_signing_key(sk_path)?;
        let dig = signing_digest(&hdr_bytes, &man_comp);
        out.write_all(&sign_block(&sk, &dig))?;
    }
    for comp in &comp_blocks {
        out.write_all(comp)?;
    }
    Ok(())
}

/// Read header + manifest + block table + optional delta table + optional Ed25519 signature from any `RangeSource`.
struct OpenedArchive {
    hdr: Header,
    manifest: Manifest,
    blocks: Vec<BlockEntry>,
    deltas: Vec<DeltaEntry>,
    sig_verified: bool,
}

fn open_archive_meta(src: &dyn RangeSource, pubkey_path: Option<&Path>) -> Result<OpenedArchive> {
    // Speculative 1-RTT prefix fetch (64 KiB): covers Header + Manifest + Block Table + Signature
    // in a SINGLE HTTP request for small/medium archives without over-reading payload bytes on
    // archives where the manifest is <64 KiB; larger manifests fetch the exact remaining tail in 1 extra RTT.
    const PREFETCH_LEN: usize = 64 * 1024;
    let first = src.read_prefix(0, PREFETCH_LEN)?;
    if first.len() < HEADER_SIZE {
        bail!("truncated CPX5 header");
    }
    let hdr_bytes = &first[..HEADER_SIZE];
    let hdr = Header::decode(hdr_bytes)?;
    // Sanity bounds on untrusted header metadata lengths before allocating/reading (prevents
    // crafted 64-byte header OOMs on unsigned archives!).
    const MAX_META_BYTES: u64 = 512 * 1024 * 1024;
    let ext_btab_len = if hdr.is_compact_meta() { 0u64 } else { (hdr.n_blocks as u64).saturating_mul(16) };
    let meta_len_u64 = hdr
        .man_comp
        .checked_add(hdr.dtab_comp)
        .and_then(|v| v.checked_add(ext_btab_len))
        .ok_or_else(|| anyhow::anyhow!("CPX5 header metadata length overflow"))?;
    let sig_len = if hdr.is_signed() { SIG_BLOCK_LEN as u64 } else { 0 };
    let total_meta_u64 = meta_len_u64
        .checked_add(sig_len)
        .ok_or_else(|| anyhow::anyhow!("CPX5 header total metadata length overflow"))?;
    if total_meta_u64 > MAX_META_BYTES || hdr.man_raw > MAX_META_BYTES || hdr.dtab_raw > MAX_META_BYTES {
        bail!("CPX5 header metadata length exceeds safety limit ({MAX_META_BYTES} B)");
    }
    if hdr.btab_off != (HEADER_SIZE as u64).saturating_add(hdr.man_comp).saturating_add(hdr.dtab_comp) {
        bail!("CPX5 header btab_off mismatch");
    }
    let meta_len = meta_len_u64 as usize;
    let total_meta = total_meta_u64 as usize;

    let have = (first.len() - HEADER_SIZE).min(total_meta);
    let mut buf = Vec::with_capacity(have);
    buf.extend_from_slice(&first[HEADER_SIZE..HEADER_SIZE + have]);
    if have < total_meta {
        let rest = src.read_range((HEADER_SIZE + have) as u64, total_meta - have)?;
        if rest.len() != total_meta - have {
            bail!("truncated CPX5 metadata");
        }
        buf.extend_from_slice(&rest);
    }
    let meta_bytes = &buf[..meta_len];

    let mut sig_verified = false;
    if let Some(pk_path) = pubkey_path {
        if !hdr.is_signed() {
            bail!("--pubkey was specified, but archive is NOT signed");
        }
        let vk = load_verifying_key(pk_path)?;
        let dig = signing_digest(hdr_bytes, meta_bytes);
        verify_block(&vk, &buf[meta_len..total_meta], &dig)?;
        sig_verified = true;
    }

    let m_end = hdr.man_comp as usize;
    let d_end = m_end + hdr.dtab_comp as usize;
    let man_raw = zstd::bulk::decompress(&meta_bytes[..m_end], hdr.man_raw as usize)?;
    if man_raw.len() != hdr.man_raw as usize {
        bail!("manifest size mismatch");
    }
    let mut data_off = HEADER_SIZE as u64 + total_meta as u64;
    let (manifest, blocks) = if hdr.is_compact_meta() {
        let (man, bszs) = if hdr.is_compact_meta_v2() {
            Manifest::decode_compact_v2(
                &man_raw,
                hdr.n_blocks,
                hdr.n_deltas,
                hdr.is_delta(),
                hdr.has_dicts(),
                hdr.has_stripe_prefix(),
                hdr.has_short_chunk_hash(),
                hdr.has_mtime(),
            )?
        } else {
            Manifest::decode_compact(
                &man_raw,
                hdr.n_blocks,
                hdr.n_deltas,
                hdr.is_delta(),
                hdr.has_dicts(),
                hdr.has_stripe_prefix(),
                hdr.has_short_chunk_hash(),
            )?
        };
        let mut blks = Vec::with_capacity(bszs.len());
        for (raw_size, comp_size) in bszs {
            blks.push(BlockEntry { raw_size, comp_size, file_off: data_off });
            data_off += comp_size;
        }
        (man, blks)
    } else {
        let man = Manifest::decode_with_mtime(
            &man_raw,
            hdr.n_blocks,
            hdr.n_deltas,
            hdr.is_delta(),
            hdr.has_dicts(),
            hdr.has_stripe_prefix(),
            hdr.has_mtime(),
        )?;
        let mut blks = Vec::with_capacity(hdr.n_blocks as usize);
        let btab = &meta_bytes[d_end..];
        for i in 0..hdr.n_blocks as usize {
            let raw_size = u64::from_le_bytes(btab[i * 16..i * 16 + 8].try_into()?);
            let comp_size = u64::from_le_bytes(btab[i * 16 + 8..i * 16 + 16].try_into()?);
            blks.push(BlockEntry { raw_size, comp_size, file_off: data_off });
            data_off += comp_size;
        }
        (man, blks)
    };

    let deltas = if hdr.n_deltas > 0 {
        let dt_raw = zstd::bulk::decompress(&meta_bytes[m_end..d_end], hdr.dtab_raw as usize)?;
        decode_delta_table(&dt_raw, hdr.n_deltas, data_off)?
    } else {
        Vec::new()
    };

    Ok(OpenedArchive { hdr, manifest, blocks, deltas, sig_verified })
}

/// Atomic staging guard: when `atomic == true`, extracts into a sibling `.cpx5-stage-<pid>` directory,
/// swaps atomically into `out_dir` on success, and automatically cleans up on any error!
struct AtomicTarget {
    final_dir: PathBuf,
    work_dir: PathBuf,
    atomic: bool,
    committed: bool,
}

impl AtomicTarget {
    fn new(out_dir: &Path, atomic: bool) -> Result<Self> {
        if !atomic {
            return Ok(Self {
                final_dir: out_dir.to_path_buf(),
                work_dir: out_dir.to_path_buf(),
                atomic: false,
                committed: false,
            });
        }
        let parent = out_dir.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let fname = out_dir.file_name().and_then(|s| s.to_str()).unwrap_or("out");
        let stage = parent.join(format!(".{fname}.cpx5-stage-{}", std::process::id()));
        if stage.exists() {
            fs::remove_dir_all(&stage)?;
        }
        Ok(Self {
            final_dir: out_dir.to_path_buf(),
            work_dir: stage,
            atomic: true,
            committed: false,
        })
    }

    fn path(&self) -> &Path {
        &self.work_dir
    }

    fn commit(mut self) -> Result<()> {
        if !self.atomic {
            self.committed = true;
            return Ok(());
        }
        if self.final_dir.exists() {
            let parent = self.final_dir.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
            let fname = self.final_dir.file_name().and_then(|s| s.to_str()).unwrap_or("out");
            let backup = parent.join(format!(".{fname}.cpx5-old-{}", std::process::id()));
            if backup.exists() {
                fs::remove_dir_all(&backup)?;
            }
            fs::rename(&self.final_dir, &backup)?;
            if let Err(e) = fs::rename(&self.work_dir, &self.final_dir) {
                let _ = fs::rename(&backup, &self.final_dir);
                return Err(e.into());
            }
            let _ = fs::remove_dir_all(&backup);
        } else {
            fs::rename(&self.work_dir, &self.final_dir)?;
        }
        self.committed = true;
        Ok(())
    }
}

impl Drop for AtomicTarget {
    fn drop(&mut self) {
        if self.atomic && !self.committed && self.work_dir.exists() {
            let _ = fs::remove_dir_all(&self.work_dir);
        }
    }
}

/// Write placements for chunk `cid`: list of `(file_idx, file_offset)` where this chunk belongs.
#[derive(Clone, Copy)]
struct ChunkWrite {
    file_idx: usize,
    file_off: u64,
    is_sideband: bool,
}

fn sideband_tmp_path(file_path: &Path) -> PathBuf {
    let mut os = file_path.as_os_str().to_os_string();
    os.push(".cpx5-sb");
    PathBuf::from(os)
}

fn normalize_prefix(raw: &str) -> Result<String> {
    let trimmed = raw.trim().trim_matches('/');
    if trimmed.is_empty() {
        bail!("--prefix cannot be empty");
    }
    for part in trimmed.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            bail!("unsafe --prefix `{raw}`");
        }
    }
    Ok(trimmed.to_owned())
}

/// Filter manifest entries by an optional `--prefix` (stripping `prefix/` from output paths),
/// returning `(active_flags, stripped_rels)`. When `prefix` is `None`, all entries are active.
fn select_entries_by_prefix(manifest: &Manifest, prefix: Option<&str>) -> Result<(Vec<bool>, Vec<String>)> {
    let n = manifest.entries.len();
    let Some(raw_p) = prefix else {
        let rels = manifest.entries.iter().map(|e| e.rel.clone()).collect();
        return Ok((vec![true; n], rels));
    };
    let p = normalize_prefix(raw_p)?;
    let p_slash = format!("{p}/");
    let mut active = vec![false; n];
    let mut rels = vec![String::new(); n];
    let mut matched = 0usize;
    for (i, e) in manifest.entries.iter().enumerate() {
        if let Some(rest) = e.rel.strip_prefix(&p_slash) {
            if !rest.is_empty() {
                active[i] = true;
                rels[i] = rest.to_owned();
                matched += 1;
            }
        } else if e.rel == p && !matches!(e.body, EntryBody::Dir) {
            // Exact single-file match under prefix: extract using its basename
            active[i] = true;
            rels[i] = p.rsplit('/').next().unwrap_or(&p).to_owned();
            matched += 1;
        }
    }
    if matched == 0 {
        bail!("no entries in archive matched --prefix `{p}`");
    }
    Ok((active, rels))
}

type PreparedDirs = (Vec<PathBuf>, Vec<(PathBuf, u32)>);

fn prepare_output_dirs(
    out_dir: &Path,
    manifest: &Manifest,
    active: &[bool],
    stripped_rels: &[String],
) -> Result<PreparedDirs> {
    fs::create_dir_all(out_dir)?;
    let mut dirs = Vec::new();
    let mut file_paths = Vec::with_capacity(manifest.entries.len());
    for (i, e) in manifest.entries.iter().enumerate() {
        if !active[i] {
            file_paths.push(PathBuf::new());
            continue;
        }
        let dst = out_dir.join(&stripped_rels[i]);
        match &e.body {
            EntryBody::Dir => {
                fs::create_dir_all(&dst)?;
                dirs.push((dst.clone(), e.mode));
                file_paths.push(dst);
            }
            EntryBody::Symlink { target } => {
                if let Some(p) = dst.parent() {
                    fs::create_dir_all(p)?;
                }
                let _ = fs::remove_file(&dst);
                create_symlink(target, &dst)?;
                file_paths.push(dst);
            }
            EntryBody::FileChunks { size, .. }
            | EntryBody::FileBaseCopy { size, .. }
            | EntryBody::FileChunkDelta { size, .. }
            | EntryBody::FileCanonElf { size, .. } => {
                if let Some(p) = dst.parent() {
                    if !p.exists() {
                        fs::create_dir_all(p)?;
                    }
                }
                if *size == 0 {
                    let f = OpenOptions::new().write(true).create(true).truncate(true).open(&dst)?;
                    set_file_mode(&f, e.mode)?;
                }
                file_paths.push(dst);
            }
        }
    }
    Ok((file_paths, dirs))
}

/// Open/pre-size only multi-chunk target files once up front; single-chunk files are created,
/// written, and chmod'd in a single open+write+fchmod without a second open/verify pass!
fn precreate_multi_chunk_files(manifest: &Manifest, active: &[bool], file_paths: &[PathBuf]) -> Result<Vec<bool>> {
    let mut is_multi = vec![false; manifest.entries.len()];
    for (i, e) in manifest.entries.iter().enumerate() {
        if !active[i] {
            continue;
        }
        match &e.body {
            EntryBody::FileChunks { size, chunk_ids, .. } if chunk_ids.len() > 1 => {
                is_multi[i] = true;
                let f = OpenOptions::new().write(true).create(true).truncate(true).open(&file_paths[i])?;
                if *size > 0 {
                    f.set_len(*size)?;
                }
            }
            EntryBody::FileCanonElf { size, sideband_size, .. } => {
                is_multi[i] = true;
                let f = OpenOptions::new().write(true).create(true).truncate(true).open(&file_paths[i])?;
                if *size > 0 {
                    f.set_len(*size)?;
                }
                let sbf = OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(sideband_tmp_path(&file_paths[i]))?;
                if *sideband_size > 0 {
                    sbf.set_len(*sideband_size)?;
                }
            }
            _ => {}
        }
    }
    Ok(is_multi)
}

fn finalize_multi_and_dirs(
    out_dir: &Path,
    manifest: &Manifest,
    file_paths: &[PathBuf],
    is_multi: &[bool],
    dirs: &[(PathBuf, u32)],
) -> Result<()> {
    // Process multi-chunk files in parallel, except FileCanonElf which runs sequentially
    // so peak RSS stays bounded to 1 reconstructed binary at a time!
    manifest
        .entries
        .par_iter()
        .enumerate()
        .try_for_each(|(i, e)| -> Result<()> {
            if !is_multi[i] {
                return Ok(());
            }
            if let EntryBody::FileChunks { size, blake3, .. } = &e.body {
                let (got_h, got_sz, _) = blake3_file_and_head(&file_paths[i])?;
                if got_sz != *size || got_h != *blake3 {
                    bail!("integrity verification failed on {}", e.rel);
                }
                set_path_mode(&file_paths[i], e.mode)?;
            }
            Ok(())
        })?;
    for (i, e) in manifest.entries.iter().enumerate() {
        if !is_multi[i] {
            continue;
        }
        if let EntryBody::FileCanonElf { size, blake3, .. } = &e.body {
            let sb_p = sideband_tmp_path(&file_paths[i]);
            let sb = fs::read(&sb_p)?;
            let _ = fs::remove_file(&sb_p);
            let mut body = fs::read(&file_paths[i])?;
            reconstruct_elf(&mut body, &sb)?;
            drop(sb);
            let mut fh = blake3::Hasher::new();
            fh.update_rayon(&body);
            if body.len() as u64 != *size || *fh.finalize().as_bytes() != *blake3 {
                bail!("canonical binary reconstruction BLAKE3 mismatch on {}", e.rel);
            }
            write_single_file(&file_paths[i], e.mode, &body)?;
        }
    }
    // Restore modification timestamps when `FLAG_MTIME` is present in the manifest!
    // Apply file/symlink mtimes first, then directories bottom-up so creating/updating children
    // never clobbers parent directory timestamps!
    if let Some((root_mt, ref entry_mts)) = manifest.mtimes {
        for (i, e) in manifest.entries.iter().enumerate() {
            if file_paths[i].as_os_str().is_empty() || matches!(e.body, EntryBody::Dir) {
                continue;
            }
            if let Some(&mt) = entry_mts.get(i) {
                let _ = set_path_mtime(&file_paths[i], mt);
            }
        }
        for (i, e) in manifest.entries.iter().enumerate().rev() {
            if file_paths[i].as_os_str().is_empty() || !matches!(e.body, EntryBody::Dir) {
                continue;
            }
            if let Some(&mt) = entry_mts.get(i) {
                let _ = set_path_mtime(&file_paths[i], mt);
            }
        }
        for (d, m) in dirs.iter().rev() {
            set_path_mode(d, *m)?;
        }
        let _ = set_path_mtime(out_dir, root_mt);
        set_path_mode(out_dir, manifest.root_mode)?;
        return Ok(());
    }
    for (d, m) in dirs.iter().rev() {
        set_path_mode(d, *m)?;
    }
    set_path_mode(out_dir, manifest.root_mode)?;
    Ok(())
}

/// Write a single complete file in one syscall path (create + write_all + fchmod), skipping redundant open/verify!
fn write_single_file(path: &Path, mode: u32, data: &[u8]) -> Result<()> {
    let mut f = OpenOptions::new().write(true).create(true).truncate(true).open(path)?;
    f.write_all(data)?;
    set_file_mode(&f, mode)?;
    Ok(())
}

fn prepare_ddicts(manifest: &Manifest) -> Result<Vec<zstd::dict::DecoderDictionary<'static>>> {
    let mut out = Vec::with_capacity(manifest.dicts.len());
    for d in &manifest.dicts {
        // Validate dictionary via `RawDDict::new` (which returns `Err` instead of panicking!) before
        // wrapping in `zstd::dict::DecoderDictionary::copy` (whose upstream wrapper panics on NULL).
        let _validate = RawDDict::new(d)?;
        out.push(zstd::dict::DecoderDictionary::copy(d));
    }
    Ok(out)
}

fn ddict_for_block<'a>(
    manifest: &Manifest,
    ddicts: &'a [zstd::dict::DecoderDictionary<'static>],
    bi: usize,
) -> Option<&'a zstd::dict::DecoderDictionary<'static>> {
    let did = *manifest.block_dicts.get(bi)? as usize;
    if did == 0 {
        None
    } else {
        ddicts.get(did - 1)
    }
}

/// Extract a full local `CPX5` archive using bounded-memory parallel block decode.
pub fn extract_full(arc_path: &Path, out_dir: &Path, opts: &ExtractOpts) -> Result<()> {
    let src = FileRangeSource::open(arc_path)?;
    let arch = open_archive_meta(&src, opts.pubkey.as_deref())?;
    if arch.hdr.is_delta() {
        bail!("archive is a delta update; use `apply <old_dir> <upd.cpx5> <out_dir>`");
    }
    opts.emit(ProgressEvent::ManifestLoaded {
        entries: arch.manifest.entries.len(),
        blocks: arch.blocks.len(),
        chunks: arch.manifest.chunks.len(),
        sig_verified: arch.sig_verified,
    });
    let (active, stripped_rels) = select_entries_by_prefix(&arch.manifest, opts.prefix.as_deref())?;
    let stage = AtomicTarget::new(out_dir, opts.atomic)?;
    let work_dir = stage.path();
    let (file_paths, dirs) = prepare_output_dirs(work_dir, &arch.manifest, &active, &stripped_rels)?;

    let mut chunk_writes: Vec<Vec<ChunkWrite>> = vec![Vec::new(); arch.manifest.chunks.len()];
    for (fi, e) in arch.manifest.entries.iter().enumerate() {
        if !active[fi] {
            continue;
        }
        match &e.body {
            EntryBody::FileChunks { chunk_ids, .. } => {
                let mut off = 0u64;
                for &cid in chunk_ids {
                    chunk_writes[cid as usize].push(ChunkWrite { file_idx: fi, file_off: off, is_sideband: false });
                    off += arch.manifest.chunks[cid as usize].len as u64;
                }
            }
            EntryBody::FileCanonElf { chunk_ids, sideband_chunk_ids, .. } => {
                let mut off = 0u64;
                for &cid in chunk_ids {
                    chunk_writes[cid as usize].push(ChunkWrite { file_idx: fi, file_off: off, is_sideband: false });
                    off += arch.manifest.chunks[cid as usize].len as u64;
                }
                let mut soff = 0u64;
                for &cid in sideband_chunk_ids {
                    chunk_writes[cid as usize].push(ChunkWrite { file_idx: fi, file_off: soff, is_sideband: true });
                    soff += arch.manifest.chunks[cid as usize].len as u64;
                }
            }
            _ => {}
        }
    }
    let mut block_chunks: Vec<Vec<usize>> = vec![Vec::new(); arch.blocks.len()];
    for (cid, cm) in arch.manifest.chunks.iter().enumerate() {
        if !chunk_writes[cid].is_empty() {
            block_chunks[cm.block_id as usize].push(cid);
        }
    }

    let ddicts = prepare_ddicts(&arch.manifest)?;
    let has_pref = arch.hdr.has_stripe_prefix();
    let short_ch = arch.hdr.has_short_chunk_hash();
    let has_split_ent = arch.hdr.has_split_entropy();
    let raw_ddicts: Vec<RawDDict> = if has_split_ent {
        arch.manifest
            .dicts
            .iter()
            .map(|d| RawDDict::new(d))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };

    // Fast path for stripe-prefixed archives (`--dict-chunks`):
    // Stream stripe-prefixed entries ONE ENTRY AT A TIME directly into an in-memory buffer with
    // per-thread reused `ZSTD_DCtx` (zero per-chunk open/pwrite/close, zero per-stripe disk re-reads,
    // zero double-write for canonical ELF reconstruction!).
    if has_pref {
        let mut stripe_entries: HashSet<usize> = HashSet::new();
        let mut entry_stripes: HashMap<usize, HashMap<(u64, u32), Vec<usize>>> = HashMap::new();
        let mut entry_indep: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut global_indep: Vec<usize> = Vec::new();

        for bi in 0..arch.blocks.len() {
            if block_chunks[bi].is_empty() {
                continue;
            }
            let bp = arch.manifest.block_prefixes[bi];
            if bp.entry_idx != u32::MAX {
                let ei = bp.entry_idx as usize;
                if !active[ei] {
                    bail!(
                        "block {bi} requires stripe prefix from filtered-out entry `{}`; extract without --prefix or ensure prefix-selected entries do not deduplicate into other subtrees",
                        arch.manifest.entries[ei].rel
                    );
                }
                stripe_entries.insert(ei);
                entry_stripes.entry(ei).or_default().entry((bp.pref_off, bp.pref_len)).or_default().push(bi);
            }
        }
        // Any independent block that ONLY writes into a single stripe_entry can be decoded right
        // alongside that entry (eliminating all disk I/O for stripe-0 chunks too!).
        for bi in 0..arch.blocks.len() {
            if block_chunks[bi].is_empty() || arch.manifest.block_prefixes[bi].entry_idx != u32::MAX {
                continue;
            }
            let mut single_owner: Option<usize> = None;
            let mut mixed = false;
            for &cid in &block_chunks[bi] {
                for w in &chunk_writes[cid] {
                    if w.is_sideband || !stripe_entries.contains(&w.file_idx) {
                        mixed = true;
                        break;
                    }
                    match single_owner {
                        None => single_owner = Some(w.file_idx),
                        Some(prev) if prev != w.file_idx => {
                            mixed = true;
                            break;
                        }
                        _ => {}
                    }
                }
                if mixed {
                    break;
                }
            }
            if !mixed {
                if let Some(ei) = single_owner {
                    entry_indep.entry(ei).or_default().push(bi);
                    continue;
                }
            }
            global_indep.push(bi);
        }

        // Precreate multi-chunk files: any entry whose chunks are written via `global_indep` or
        // via cross-entry deduplication needs its target file pre-created on disk.
        let mut is_multi = vec![false; arch.manifest.entries.len()];
        let mut stripe_entry_has_disk_chunks: HashSet<usize> = HashSet::new();
        for &bi in &global_indep {
            for &cid in &block_chunks[bi] {
                for w in &chunk_writes[cid] {
                    if !w.is_sideband && stripe_entries.contains(&w.file_idx) {
                        stripe_entry_has_disk_chunks.insert(w.file_idx);
                    }
                }
            }
        }
        // Check if any stripe block of entry `ei` ALSO writes a deduplicated chunk into another entry `ej`!
        let mut extra_write_targets: HashSet<usize> = HashSet::new();
        for (&ei, smap) in &entry_stripes {
            for bis in smap.values() {
                for &bi in bis {
                    for &cid in &block_chunks[bi] {
                        for w in &chunk_writes[cid] {
                            if !w.is_sideband && w.file_idx != ei {
                                extra_write_targets.insert(w.file_idx);
                                if stripe_entries.contains(&w.file_idx) {
                                    stripe_entry_has_disk_chunks.insert(w.file_idx);
                                }
                            }
                        }
                    }
                }
            }
        }
        for (i, e) in arch.manifest.entries.iter().enumerate() {
            if !active[i] {
                continue;
            }
            match &e.body {
                EntryBody::FileChunks { size, chunk_ids, .. } if chunk_ids.len() > 1 || extra_write_targets.contains(&i) => {
                    if !stripe_entries.contains(&i) || stripe_entry_has_disk_chunks.contains(&i) {
                        is_multi[i] = true;
                        let f = OpenOptions::new().write(true).create(true).truncate(true).open(&file_paths[i])?;
                        if *size > 0 { f.set_len(*size)?; }
                    }
                }
                EntryBody::FileCanonElf { size, sideband_size, .. } => {
                    if !stripe_entries.contains(&i) || stripe_entry_has_disk_chunks.contains(&i) {
                        is_multi[i] = true;
                        let f = OpenOptions::new().write(true).create(true).truncate(true).open(&file_paths[i])?;
                        if *size > 0 { f.set_len(*size)?; }
                    }
                    let sbf = OpenOptions::new()
                        .write(true)
                        .create(true)
                        .truncate(true)
                        .open(sideband_tmp_path(&file_paths[i]))?;
                    if *sideband_size > 0 { sbf.set_len(*sideband_size)?; }
                }
                _ => {}
            }
        }

        // 1. Decode all global independent blocks (Zone 0 + Zone 3 metadata/sidebands, plus any
        //    chunk-0 split-entropy block deduplicated across multiple entries!) in parallel!
        global_indep.par_iter().try_for_each_init(RawDCtx::new, |rdctx_res, &bi| -> Result<()> {
            let blk = arch.blocks[bi];
            let comp = src.read_range(blk.file_off, blk.comp_size as usize)?;
            let did = if bi < arch.manifest.block_dicts.len() {
                arch.manifest.block_dicts[bi] as usize
            } else {
                0
            };
            let mut raw = if has_split_ent && did > 0 && !is_std_zstd_frame(&comp) {
                let rdctx = rdctx_res.as_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
                let rdict = raw_ddicts.get(did - 1).context("split-entropy dict id out of bounds")?;
                let mut out = vec![0u8; blk.raw_size as usize];
                unsafe {
                    decompress_split_entropy_block_contiguous(
                        rdctx,
                        rdict,
                        &[],
                        &comp,
                        &mut out,
                    )?;
                }
                out
            } else {
                zstd_decompress_block(&comp, blk.raw_size as usize, ddict_for_block(&arch.manifest, &ddicts, bi))?
            };
            let mut multi_fds: HashMap<(usize, bool), File> = HashMap::new();
            for &cid in &block_chunks[bi] {
                let cm = &arch.manifest.chunks[cid];
                let s = cm.block_off as usize;
                let slice = &mut raw[s..s + cm.len as usize];
                apply_chunk_xform(slice, cm.xform, false);
                let got_h = *blake3::hash(slice).as_bytes();
                if !chunk_hash_matches(&got_h, &cm.blake3, short_ch) {
                    bail!("chunk {cid} BLAKE3 mismatch in block {bi}");
                }
                let mut first_written: Option<PathBuf> = None;
                for w in &chunk_writes[cid] {
                    if !is_multi[w.file_idx] && !w.is_sideband && !stripe_entries.contains(&w.file_idx) {
                        if let EntryBody::FileChunks { blake3: fhash, .. } = arch.manifest.entries[w.file_idx].body {
                            if fhash != got_h {
                                bail!("single-chunk file hash mismatch on {}", arch.manifest.entries[w.file_idx].rel);
                            }
                        }
                        let dst = &file_paths[w.file_idx];
                        let mode = arch.manifest.entries[w.file_idx].mode;
                        if opts.reflink {
                            if let Some(ref prev) = first_written {
                                if try_reflink_file(prev, dst)? {
                                    set_path_mode(dst, mode)?;
                                    continue;
                                }
                            }
                        }
                        write_single_file(dst, mode, slice)?;
                        if first_written.is_none() {
                            first_written = Some(dst.clone());
                        }
                    } else {
                        let key = (w.file_idx, w.is_sideband);
                        let f = match multi_fds.entry(key) {
                            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                            std::collections::hash_map::Entry::Vacant(v) => {
                                let target_p = if w.is_sideband {
                                    sideband_tmp_path(&file_paths[w.file_idx])
                                } else {
                                    file_paths[w.file_idx].clone()
                                };
                                v.insert(OpenOptions::new().write(true).open(target_p)?)
                            }
                        };
                        file_write_all_at(f, slice, w.file_off)?;
                    }
                }
            }
            Ok(())
        })?;

        // 2. Materialize each stripe-prefixed entry IN MEMORY one binary at a time!
        //    - Reuses 1 ZSTD_DCtx per Rayon thread across all chunks in a stripe
        //    - Zero per-chunk file open/pwrite/close syscalls
        //    - Zero per-stripe pread from disk (prefix slices directly out of `&buf[poff..poff+plen]`)
        //    - Reconstructs canonical ELF & verifies BLAKE3 directly in memory, then writes file ONCE!
        let mut sorted_entries: Vec<usize> = stripe_entries.iter().copied().collect();
        sorted_entries.sort_unstable();
        for ei in sorted_entries {
            let e = &arch.manifest.entries[ei];
            let (file_sz, expected_h, is_canon) = match &e.body {
                EntryBody::FileCanonElf { size, blake3, .. } => (*size as usize, *blake3, true),
                EntryBody::FileChunks { size, blake3, .. } => (*size as usize, *blake3, false),
                _ => continue,
            };
            let mut buf = if stripe_entry_has_disk_chunks.contains(&ei) {
                // Already contains Zone-3 ELF headers/metadata written by global_indep
                fs::read(&file_paths[ei])?
            } else {
                vec![0u8; file_sz]
            };
            if buf.len() != file_sz {
                bail!("unexpected staged size on {}", e.rel);
            }

            // 2a. Decode entry-owned independent blocks (stripe 0 / chunk 0) in parallel
            if let Some(indep_bis) = entry_indep.get(&ei) {
                let decoded: Vec<(usize, Vec<u8>)> = indep_bis
                    .par_iter()
                    .map_init(RawDCtx::new, |rdctx_res, &bi| -> Result<(usize, Vec<u8>)> {
                        let blk = arch.blocks[bi];
                        let comp = src.read_range(blk.file_off, blk.comp_size as usize)?;
                        let did = if bi < arch.manifest.block_dicts.len() {
                            arch.manifest.block_dicts[bi] as usize
                        } else {
                            0
                        };
                        let mut raw = if has_split_ent && did > 0 && !is_std_zstd_frame(&comp) {
                            let rdctx = rdctx_res.as_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
                            let rdict = raw_ddicts.get(did - 1).context("split-entropy dict id out of bounds")?;
                            let mut out = vec![0u8; blk.raw_size as usize];
                            unsafe {
                                decompress_split_entropy_block_contiguous(
                                    rdctx,
                                    rdict,
                                    &[],
                                    &comp,
                                    &mut out,
                                )?;
                            }
                            out
                        } else {
                            zstd_decompress_block(
                                &comp,
                                blk.raw_size as usize,
                                ddict_for_block(&arch.manifest, &ddicts, bi),
                            )?
                        };
                        for &cid in &block_chunks[bi] {
                            let cm = &arch.manifest.chunks[cid];
                            let s = cm.block_off as usize;
                            let slice = &mut raw[s..s + cm.len as usize];
                            apply_chunk_xform(slice, cm.xform, false);
                            if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                                bail!("chunk {cid} BLAKE3 mismatch in block {bi}");
                            }
                        }
                        Ok((bi, raw))
                    })
                    .collect::<Result<Vec<_>>>()?;
                for (bi, raw) in decoded {
                    for &cid in &block_chunks[bi] {
                        let cm = &arch.manifest.chunks[cid];
                        let s = cm.block_off as usize;
                        let slice = &raw[s..s + cm.len as usize];
                        for w in &chunk_writes[cid] {
                            if !w.is_sideband && w.file_idx == ei {
                                let o = w.file_off as usize;
                                buf[o..o + slice.len()].copy_from_slice(slice);
                            }
                        }
                    }
                }
            }

            // 2b. Decode all stripes of `ei` in ascending `(pref_off, pref_len)` order:
            //     1 contiguous pread for the entire entry + single persistent `DCtx` across all
            //     1-2 block micro-stripes (zero `DCtx::create` churn across thousands of chunks!)
            //     + Rayon parallel decode for wider stripes!
            if let Some(smap) = entry_stripes.remove(&ei) {
                let mut stripes: Vec<((u64, u32), Vec<usize>)> = smap.into_iter().collect();
                stripes.sort_by_key(|&((po, pl), _)| (po, pl));
                let mut min_off = u64::MAX;
                let mut max_end = 0u64;
                for (_, bis) in &stripes {
                    for &bi in bis {
                        let b = arch.blocks[bi];
                        min_off = min_off.min(b.file_off);
                        max_end = max_end.max(b.file_off + b.comp_size);
                    }
                }
                let entry_comp = if min_off < max_end && (max_end - min_off) <= 128 * 1024 * 1024 {
                    Some(src.read_range(min_off, (max_end - min_off) as usize)?)
                } else {
                    None
                };
                let mut extra_fds: HashMap<usize, File> = HashMap::new();
                let mut scratch = Vec::new();
                // Single persistent `DCtx` reused across ALL micro-stripes via raw pointer to `buf`
                // (safe: `pref_slice` is strictly `< dst_off` and `dctx.ref_prefix(&[])` clears the
                // borrow immediately before mutating `buf`!).
                let mut fast_dctx = zstd::zstd_safe::DCtx::create();
                let mut split_dctx = if has_split_ent { Some(RawDCtx::new()?) } else { None };
                for ((poff, plen), mut bis) in stripes {
                    let poff_u = usize::try_from(poff).map_err(|_| anyhow::anyhow!("stripe pref_off overflow"))?;
                    let dst_off_check = poff_u
                        .checked_add(plen as usize)
                        .ok_or_else(|| anyhow::anyhow!("stripe prefix overflow"))?;
                    if dst_off_check > buf.len() {
                        bail!("stripe prefix {poff_u}..{dst_off_check} exceeds entry size {}", buf.len());
                    }
                    bis.sort_unstable();
                    if bis.len() <= 2 {
                        // Fast zero-copy direct-into-`buf` path for 1-block split-entropy chunks!
                        let can_direct_split = has_split_ent
                            && bis.len() == 1
                            && {
                                let bi = bis[0];
                                let did = if bi < arch.manifest.block_dicts.len() { arch.manifest.block_dicts[bi] } else { 0 };
                                did > 0 && block_chunks[bi].len() == 1
                            };
                        if can_direct_split {
                            let bi = bis[0];
                            let blk = arch.blocks[bi];
                            let cid = block_chunks[bi][0];
                            let cm = &arch.manifest.chunks[cid];
                            let did = arch.manifest.block_dicts[bi] as usize;
                            let comp_owned: Vec<u8>;
                            let comp: &[u8] = if let Some(ref ec) = entry_comp {
                                let ro = (blk.file_off - min_off) as usize;
                                &ec[ro..ro + blk.comp_size as usize]
                            } else {
                                comp_owned = src.read_range(blk.file_off, blk.comp_size as usize)?;
                                &comp_owned
                            };
                            let dst_off = (poff as usize) + (plen as usize);
                            if !is_std_zstd_frame(comp)
                                && dst_off + (blk.raw_size as usize) <= buf.len()
                                && cm.block_off == 0
                                && cm.len as u64 == blk.raw_size
                            {
                                let rdict = raw_ddicts.get(did - 1).context("split-entropy dict id out of bounds")?;
                                let (left, right) = buf.split_at_mut(dst_off);
                                let pref = &left[poff as usize..dst_off];
                                let dst = &mut right[..blk.raw_size as usize];
                                unsafe {
                                    decompress_split_entropy_block_contiguous(
                                        split_dctx.as_mut().unwrap(),
                                        rdict,
                                        pref,
                                        comp,
                                        dst,
                                    )?;
                                }
                                apply_chunk_xform(dst, cm.xform, false);
                                if !chunk_hash_matches(blake3::hash(dst).as_bytes(), &cm.blake3, short_ch) {
                                    bail!("chunk {cid} BLAKE3 mismatch in split-entropy block {bi}");
                                }
                                // Copy to any additional deduplicated targets (if chunk appears >1 time)
                                for w in &chunk_writes[cid] {
                                    if !w.is_sideband && w.file_idx == ei {
                                        let o = w.file_off as usize;
                                        if o != dst_off {
                                            buf.copy_within(dst_off..dst_off + cm.len as usize, o);
                                        }
                                    } else if !w.is_sideband {
                                        let f = match extra_fds.entry(w.file_idx) {
                                            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                                            std::collections::hash_map::Entry::Vacant(v) => {
                                                v.insert(OpenOptions::new().write(true).open(&file_paths[w.file_idx])?)
                                            }
                                        };
                                        file_write_all_at(f, &buf[dst_off..dst_off + cm.len as usize], w.file_off)?;
                                    }
                                }
                                continue;
                            }
                        }
                        let mut decoded: Vec<(usize, Vec<u8>)> = Vec::with_capacity(bis.len());
                        {
                            // SAFETY: `buf` is not mutated inside this scope; we clear `fast_dctx`'s
                            // prefix reference via `ref_prefix(&[])` before exiting the scope.
                            let pref_static: &'static [u8] = unsafe {
                                std::slice::from_raw_parts(buf.as_ptr().add(poff as usize), plen as usize)
                            };
                            for &bi in &bis {
                                let blk = arch.blocks[bi];
                                let comp_owned: Vec<u8>;
                                let comp: &[u8] = if let Some(ref ec) = entry_comp {
                                    let ro = (blk.file_off - min_off) as usize;
                                    &ec[ro..ro + blk.comp_size as usize]
                                } else {
                                    comp_owned = src.read_range(blk.file_off, blk.comp_size as usize)?;
                                    &comp_owned
                                };
                                scratch.resize(blk.raw_size as usize, 0);
                                zstd_decompress_prefix_into(&mut fast_dctx, pref_static, comp, &mut scratch)?;
                                for &cid in &block_chunks[bi] {
                                    let cm = &arch.manifest.chunks[cid];
                                    let s = cm.block_off as usize;
                                    let slice = &mut scratch[s..s + cm.len as usize];
                                    apply_chunk_xform(slice, cm.xform, false);
                                    if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                                        bail!("chunk {cid} BLAKE3 mismatch in stripe block {bi}");
                                    }
                                }
                                decoded.push((bi, std::mem::take(&mut scratch)));
                            }
                            let _ = fast_dctx.ref_prefix(&[]);
                        }
                        for (bi, raw) in decoded {
                            for &cid in &block_chunks[bi] {
                                let cm = &arch.manifest.chunks[cid];
                                let s = cm.block_off as usize;
                                let slice = &raw[s..s + cm.len as usize];
                                for w in &chunk_writes[cid] {
                                    if !w.is_sideband && w.file_idx == ei {
                                        let o = w.file_off as usize;
                                        buf[o..o + slice.len()].copy_from_slice(slice);
                                    } else if !w.is_sideband {
                                        let f = match extra_fds.entry(w.file_idx) {
                                            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                                            std::collections::hash_map::Entry::Vacant(v) => {
                                                v.insert(OpenOptions::new().write(true).open(&file_paths[w.file_idx])?)
                                            }
                                        };
                                        file_write_all_at(f, slice, w.file_off)?;
                                    }
                                }
                            }
                            if scratch.capacity() < raw.capacity() {
                                scratch = raw;
                            }
                        }
                    } else {
                        let pref_slice = &buf[poff as usize..poff as usize + plen as usize];
                        let decoded: Vec<(usize, Vec<u8>)> = bis
                            .par_iter()
                            .map_init(
                                zstd::zstd_safe::DCtx::create,
                                |dctx, &bi| -> Result<(usize, Vec<u8>)> {
                                    let blk = arch.blocks[bi];
                                    let comp_owned: Vec<u8>;
                                    let comp: &[u8] = if let Some(ref ec) = entry_comp {
                                        let ro = (blk.file_off - min_off) as usize;
                                        &ec[ro..ro + blk.comp_size as usize]
                                    } else {
                                        comp_owned = src.read_range(blk.file_off, blk.comp_size as usize)?;
                                        &comp_owned
                                    };
                                    let mut raw = vec![0u8; blk.raw_size as usize];
                                    zstd_decompress_prefix_into(dctx, pref_slice, comp, &mut raw)?;
                                    for &cid in &block_chunks[bi] {
                                        let cm = &arch.manifest.chunks[cid];
                                        let s = cm.block_off as usize;
                                        let slice = &mut raw[s..s + cm.len as usize];
                                        apply_chunk_xform(slice, cm.xform, false);
                                        if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                                            bail!("chunk {cid} BLAKE3 mismatch in stripe block {bi}");
                                        }
                                    }
                                    Ok((bi, raw))
                                },
                            )
                            .collect::<Result<Vec<_>>>()?;

                        for (bi, raw) in decoded {
                            for &cid in &block_chunks[bi] {
                                let cm = &arch.manifest.chunks[cid];
                                let s = cm.block_off as usize;
                                let slice = &raw[s..s + cm.len as usize];
                                for w in &chunk_writes[cid] {
                                    if !w.is_sideband && w.file_idx == ei {
                                        let o = w.file_off as usize;
                                        buf[o..o + slice.len()].copy_from_slice(slice);
                                    } else if !w.is_sideband {
                                        let f = match extra_fds.entry(w.file_idx) {
                                            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                                            std::collections::hash_map::Entry::Vacant(v) => {
                                                v.insert(OpenOptions::new().write(true).open(&file_paths[w.file_idx])?)
                                            }
                                        };
                                        file_write_all_at(f, slice, w.file_off)?;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if is_canon {
                let sb_p = sideband_tmp_path(&file_paths[ei]);
                let sb = fs::read(&sb_p)?;
                let _ = fs::remove_file(&sb_p);
                reconstruct_elf(&mut buf, &sb)?;
                drop(sb);
            }
            let mut fh = blake3::Hasher::new();
            fh.update_rayon(&buf);
            if buf.len() != file_sz || *fh.finalize().as_bytes() != expected_h {
                bail!("integrity verification failed on {}", e.rel);
            }
            write_single_file(&file_paths[ei], e.mode, &buf)?;
            is_multi[ei] = false; // already verified & written!
        }

        finalize_multi_and_dirs(work_dir, &arch.manifest, &file_paths, &is_multi, &dirs)?;
        stage.commit()?;
        opts.emit(ProgressEvent::Finished);
        return Ok(());
    }

    let is_multi = precreate_multi_chunk_files(&arch.manifest, &active, &file_paths)?;
    let done_blks = AtomicUsize::new(0);
    let active_blks: Vec<usize> = (0..arch.blocks.len()).filter(|&bi| !block_chunks[bi].is_empty()).collect();
    let total_blks = active_blks.len();
    active_blks.par_iter().try_for_each(|&bi| -> Result<()> {
        let blk = arch.blocks[bi];
        let comp = src.read_range(blk.file_off, blk.comp_size as usize)?;
        let mut raw = zstd_decompress_block(&comp, blk.raw_size as usize, ddict_for_block(&arch.manifest, &ddicts, bi))?;
        let mut multi_fds: HashMap<(usize, bool), File> = HashMap::new();
        for &cid in &block_chunks[bi] {
            let cm = &arch.manifest.chunks[cid];
            let s = cm.block_off as usize;
            let slice = &mut raw[s..s + cm.len as usize];
            apply_chunk_xform(slice, cm.xform, false);
            let got_h = *blake3::hash(slice).as_bytes();
            if !chunk_hash_matches(&got_h, &cm.blake3, short_ch) {
                bail!("chunk {cid} BLAKE3 mismatch in block {bi}");
            }
            let mut first_written: Option<PathBuf> = None;
            for w in &chunk_writes[cid] {
                if !is_multi[w.file_idx] && !w.is_sideband {
                    if let EntryBody::FileChunks { blake3: fhash, .. } = arch.manifest.entries[w.file_idx].body {
                        if fhash != got_h {
                            bail!("single-chunk file hash mismatch on {}", arch.manifest.entries[w.file_idx].rel);
                        }
                    }
                    let dst = &file_paths[w.file_idx];
                    let mode = arch.manifest.entries[w.file_idx].mode;
                    if opts.reflink {
                        if let Some(ref prev) = first_written {
                            if try_reflink_file(prev, dst)? {
                                set_path_mode(dst, mode)?;
                                continue;
                            }
                        }
                    }
                    write_single_file(dst, mode, slice)?;
                    if first_written.is_none() {
                        first_written = Some(dst.clone());
                    }
                } else {
                    let key = (w.file_idx, w.is_sideband);
                    let f = match multi_fds.entry(key) {
                        std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                        std::collections::hash_map::Entry::Vacant(v) => {
                            let target_p = if w.is_sideband {
                                sideband_tmp_path(&file_paths[w.file_idx])
                            } else {
                                file_paths[w.file_idx].clone()
                            };
                            v.insert(OpenOptions::new().write(true).open(target_p)?)
                        }
                    };
                    file_write_all_at(f, slice, w.file_off)?;
                }
            }
        }
        let d = done_blks.fetch_add(1, Ordering::Relaxed) + 1;
        opts.emit(ProgressEvent::BlocksProgress {
            blocks_done: d,
            blocks_total: total_blks,
            bytes_downloaded: src.total_bytes_read(),
        });
        Ok(())
    })?;

    finalize_multi_and_dirs(work_dir, &arch.manifest, &file_paths, &is_multi, &dirs)?;
    stage.commit()?;
    opts.emit(ProgressEvent::Finished);
    Ok(())
}

/// Statistics returned by `sync` (HTTP Range or local single-file FastCDC sync!).
#[derive(Debug, Clone)]
pub struct SyncStats {
    pub archive_bytes_downloaded: u64,
    pub http_requests: u64,
    pub total_chunks: usize,
    pub reused_chunks: usize,
    pub reused_raw_bytes: u64,
    pub reflinked_files: usize,
    pub fetched_blocks: usize,
    pub total_blocks: usize,
    pub sig_verified: bool,
}

/// Single-file remote (HTTP/HTTPS Range) or local FastCDC sync from ANY installed `base_dir`!
pub fn sync_from_source(
    source_spec: &str,
    base_dir: Option<&Path>,
    out_dir: &Path,
    opts: &ExtractOpts,
) -> Result<SyncStats> {
    let is_http = source_spec.starts_with("http://") || source_spec.starts_with("https://");
    let src_box: Box<dyn RangeSource> = if is_http {
        Box::new(HttpRangeSource::new(source_spec))
    } else {
        Box::new(FileRangeSource::open(Path::new(source_spec))?)
    };
    let src = src_box.as_ref();
    let arch = open_archive_meta(src, opts.pubkey.as_deref())?;
    if arch.hdr.is_delta() {
        bail!("sync expects a full CPX5 archive (use `apply` for explicit delta archives)");
    }
    opts.emit(ProgressEvent::ManifestLoaded {
        entries: arch.manifest.entries.len(),
        blocks: arch.blocks.len(),
        chunks: arch.manifest.chunks.len(),
        sig_verified: arch.sig_verified,
    });

    // Step 1: Index local installed `base_dir` (whole-file BLAKE3 + FastCDC chunks + canonical ELF/Mach-O chunks!)
    // Memory optimization: we NEVER hold full canonical binary buffers in RAM across indexing!
    // Instead we store only lightweight `(PathBuf, offset, len)` metadata (~40 B/chunk) and materialize
    // matched canonical binaries ONE AT A TIME on demand during Step 3!
    #[derive(Clone)]
    enum LocalChunkSrc {
        FileSlice(PathBuf, u64, u32),
        CanonBinSlice(PathBuf, usize, usize), // (base_file_path, canon_off, len)
    }
    let short_ch = arch.hdr.has_short_chunk_hash();
    let mut local_files: HashMap<[u8; 32], PathBuf> = HashMap::new();
    let mut local_chunks: HashMap<[u8; 32], LocalChunkSrc> = HashMap::new();
    let mut base_canon_paths: Vec<PathBuf> = Vec::new();
    if let Some(base) = base_dir {
        if base.is_dir() {
            let (_, _, base_entries) = collect_tree(base)?;
            let use_cdc = arch.hdr.is_cdc();
            let use_canon = arch.hdr.is_elf_canon();
            let cdc_cfg = CdcConfig::from_avg_kb((arch.hdr.cdc_avg_kb as usize).max(4));
            type BaseFileIndex = ([u8; 32], PathBuf, bool, Vec<([u8; 32], u64, u32)>);
            let indexed: Vec<BaseFileIndex> = base_entries
                .par_iter()
                .filter(|e| e.kind == ENT_FILE && e.size > 0)
                .map(|e| -> Result<_> {
                    let (fh, sz, head) = blake3_file_and_head(&e.full)?;
                    let is_big_canon = use_canon && sz >= (1 << 20) && is_canonicalizable_magic(&head);
                    let mut list = Vec::new();
                    list.push((chunk_hash_key(fh, short_ch), 0, sz as u32));
                    if use_cdc && !is_big_canon && (sz as usize) > cdc_cfg.min_size {
                        let data = fs::read(&e.full)?;
                        for (off, len) in chunk_ranges(&data, cdc_cfg) {
                            let ch = chunk_hash_key(*blake3::hash(&data[off..off + len]).as_bytes(), short_ch);
                            list.push((ch, off as u64, len as u32));
                        }
                    }
                    Ok((fh, e.full.clone(), is_big_canon, list))
                })
                .collect::<Result<Vec<_>>>()?;
            for (fh, p, is_big_canon, v) in indexed {
                local_files.entry(fh).or_insert_with(|| p.clone());
                if is_big_canon {
                    base_canon_paths.push(p.clone());
                }
                for (h, off, len) in v {
                    local_chunks.entry(h).or_insert_with(|| LocalChunkSrc::FileSlice(p.clone(), off, len));
                }
            }
            // Sequentially canonicalize & index large ELF/Mach-O/PE base binaries (in-place, 1 buffer in RAM!)
            let order_inv = arch.hdr.is_order_invariant();
            for p in base_canon_paths {
                let data = fs::read(&p)?;
                if let Some(ce) = try_canonicalize_elf_with_opts(data, order_inv) {
                    if use_cdc {
                        if arch.hdr.has_dicts() || arch.hdr.has_stripe_prefix() {
                            let mut seg_list: Vec<(usize, usize)> = Vec::with_capacity(2 + ce.extra_cdc.len());
                            if ce.tx_size > 0 { seg_list.push((ce.tx_off, ce.tx_size)); }
                            if ce.ro_size > 0 { seg_list.push((ce.ro_off, ce.ro_size)); }
                            seg_list.extend_from_slice(&ce.extra_cdc);
                            for (s, sz) in seg_list {
                                if sz > 0 && s + sz <= ce.body.len() {
                                    let ranges = if s == ce.tx_off && !ce.oifs_fn_spans.is_empty() {
                                        chunk_oifs_two_tier(&ce.body[s..s + sz], &ce.oifs_fn_spans, OIFS_SOLO_BYTES, OIFS_SMALL_AVG_BYTES)
                                    } else {
                                        chunk_ranges(&ce.body[s..s + sz], cdc_cfg)
                                    };
                                    for (ro, len) in ranges {
                                        let off = s + ro;
                                        let ch = chunk_hash_key(*blake3::hash(&ce.body[off..off + len]).as_bytes(), short_ch);
                                        local_chunks.entry(ch).or_insert_with(|| LocalChunkSrc::CanonBinSlice(p.clone(), off, len));
                                    }
                                }
                            }
                        } else {
                            for (off, len) in chunk_ranges(&ce.body, cdc_cfg) {
                                let ch = chunk_hash_key(*blake3::hash(&ce.body[off..off + len]).as_bytes(), short_ch);
                                local_chunks.entry(ch).or_insert_with(|| LocalChunkSrc::CanonBinSlice(p.clone(), off, len));
                            }
                        }
                    }
                }
            }
        }
    }

    let (active, stripped_rels) = select_entries_by_prefix(&arch.manifest, opts.prefix.as_deref())?;
    let stage = AtomicTarget::new(out_dir, opts.atomic)?;
    let work_dir = stage.path();
    let (file_paths, dirs) = prepare_output_dirs(work_dir, &arch.manifest, &active, &stripped_rels)?;

    // Fast path: any active target file (including FileCanonElf!) whose whole-file BLAKE3 matches an existing file
    // in `base_dir` can be zero-copy CoW-cloned immediately!
    let mut whole_file_done = vec![false; arch.manifest.entries.len()];
    let mut whole_file_clones: Vec<(usize, PathBuf, u32)> = Vec::new();
    let reflinked_count = AtomicUsize::new(0);
    let mut reused_chunks_set: HashSet<usize> = HashSet::new();
    let mut reused_raw_bytes = 0u64;

    if opts.reflink && !local_files.is_empty() {
        for (fi, e) in arch.manifest.entries.iter().enumerate() {
            if !active[fi] {
                continue;
            }
            let match_info = match &e.body {
                EntryBody::FileChunks { size, blake3, chunk_ids } if *size > 0 => Some((blake3, chunk_ids)),
                EntryBody::FileCanonElf { size, blake3, chunk_ids, .. } if *size > 0 => Some((blake3, chunk_ids)),
                _ => None,
            };
            if let Some((blake3, chunk_ids)) = match_info {
                if let Some(lp) = local_files.get(blake3) {
                    whole_file_done[fi] = true;
                    whole_file_clones.push((fi, lp.clone(), e.mode));
                    for &cid in chunk_ids {
                        if reused_chunks_set.insert(cid as usize) {
                            reused_raw_bytes += arch.manifest.chunks[cid as usize].len as u64;
                        }
                    }
                }
            }
        }
    }

    whole_file_clones.par_iter().try_for_each(|(fi, lp, mode)| -> Result<()> {
        let dst = &file_paths[*fi];
        if try_reflink_file(lp, dst)? {
            reflinked_count.fetch_add(1, Ordering::Relaxed);
            set_path_mode(dst, *mode)?;
        } else {
            fs::copy(lp, dst)?;
            set_path_mode(dst, *mode)?;
        }
        Ok(())
    })?;

    let mut is_multi = vec![false; arch.manifest.entries.len()];
    for (i, e) in arch.manifest.entries.iter().enumerate() {
        if !active[i] || whole_file_done[i] {
            continue;
        }
        match &e.body {
            EntryBody::FileChunks { size, chunk_ids, .. } if chunk_ids.len() > 1 => {
                is_multi[i] = true;
                let f = OpenOptions::new().write(true).create(true).truncate(true).open(&file_paths[i])?;
                if *size > 0 { f.set_len(*size)?; }
            }
            EntryBody::FileCanonElf { size, sideband_size, .. } => {
                is_multi[i] = true;
                let f = OpenOptions::new().write(true).create(true).truncate(true).open(&file_paths[i])?;
                if *size > 0 { f.set_len(*size)?; }
                let sbf = OpenOptions::new().write(true).create(true).truncate(true).open(sideband_tmp_path(&file_paths[i]))?;
                if *sideband_size > 0 { sbf.set_len(*sideband_size)?; }
            }
            _ => {}
        }
    }

    let n_chunks = arch.manifest.chunks.len();
    let mut chunk_writes: Vec<Vec<ChunkWrite>> = vec![Vec::new(); n_chunks];
    let mut active_chunks_set: HashSet<usize> = HashSet::new();
    for (fi, e) in arch.manifest.entries.iter().enumerate() {
        if !active[fi] {
            continue;
        }
        match &e.body {
            EntryBody::FileChunks { chunk_ids, .. } => {
                for &cid in chunk_ids {
                    active_chunks_set.insert(cid as usize);
                }
            }
            EntryBody::FileCanonElf { chunk_ids, sideband_chunk_ids, .. } => {
                for &cid in chunk_ids {
                    active_chunks_set.insert(cid as usize);
                }
                for &cid in sideband_chunk_ids {
                    active_chunks_set.insert(cid as usize);
                }
            }
            _ => {}
        }
        if whole_file_done[fi] {
            continue;
        }
        match &e.body {
            EntryBody::FileChunks { chunk_ids, .. } => {
                let mut off = 0u64;
                for &cid in chunk_ids {
                    chunk_writes[cid as usize].push(ChunkWrite { file_idx: fi, file_off: off, is_sideband: false });
                    off += arch.manifest.chunks[cid as usize].len as u64;
                }
            }
            EntryBody::FileCanonElf { chunk_ids, sideband_chunk_ids, .. } => {
                let mut off = 0u64;
                for &cid in chunk_ids {
                    chunk_writes[cid as usize].push(ChunkWrite { file_idx: fi, file_off: off, is_sideband: false });
                    off += arch.manifest.chunks[cid as usize].len as u64;
                }
                let mut soff = 0u64;
                for &cid in sideband_chunk_ids {
                    chunk_writes[cid as usize].push(ChunkWrite { file_idx: fi, file_off: soff, is_sideband: true });
                    soff += arch.manifest.chunks[cid as usize].len as u64;
                }
            }
            _ => {}
        }
    }

    let mut file_local_hits: HashMap<PathBuf, Vec<(usize, u64, u32)>> = HashMap::new();
    let mut canon_hits_by_src: HashMap<PathBuf, Vec<(usize, usize, usize)>> = HashMap::new();
    let mut needed_blocks_map: HashMap<u32, Vec<usize>> = HashMap::new();

    for (cid, cm) in arch.manifest.chunks.iter().enumerate() {
        if chunk_writes[cid].is_empty() {
            continue;
        }
        if let Some(src_hit) = local_chunks.get(&cm.blake3) {
            match src_hit {
                LocalChunkSrc::FileSlice(lp, loff, llen) if *llen == cm.len => {
                    file_local_hits.entry(lp.clone()).or_default().push((cid, *loff, *llen));
                    if reused_chunks_set.insert(cid) { reused_raw_bytes += cm.len as u64; }
                    continue;
                }
                LocalChunkSrc::CanonBinSlice(lp, loff, llen) if *llen == cm.len as usize => {
                    canon_hits_by_src.entry(lp.clone()).or_default().push((cid, *loff, *llen));
                    if reused_chunks_set.insert(cid) { reused_raw_bytes += cm.len as u64; }
                    continue;
                }
                _ => {}
            }
        }
        needed_blocks_map.entry(cm.block_id).or_default().push(cid);
    }
    drop(local_chunks);
    drop(local_files);

    type LocalHitGroup = (PathBuf, Vec<(usize, u64, u32)>);
    let hit_groups: Vec<LocalHitGroup> = file_local_hits.into_iter().collect();
    hit_groups.par_iter().try_for_each(|(lp, items)| -> Result<()> {
        let sf = File::open(lp)?;
        let mut multi_fds: HashMap<(usize, bool), File> = HashMap::new();
        let mut buf = Vec::new();
        for &(cid, loff, llen) in items {
            buf.resize(llen as usize, 0);
            file_read_exact_at(&sf, &mut buf, loff)?;
            if !chunk_hash_matches(blake3::hash(&buf).as_bytes(), &arch.manifest.chunks[cid].blake3, short_ch) {
                bail!("local base chunk changed during sync");
            }
            for w in &chunk_writes[cid] {
                if !is_multi[w.file_idx] && !w.is_sideband {
                    write_single_file(&file_paths[w.file_idx], arch.manifest.entries[w.file_idx].mode, &buf)?;
                } else {
                    let key = (w.file_idx, w.is_sideband);
                    let f = match multi_fds.entry(key) {
                        std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                        std::collections::hash_map::Entry::Vacant(v) => {
                            let tp = if w.is_sideband { sideband_tmp_path(&file_paths[w.file_idx]) } else { file_paths[w.file_idx].clone() };
                            v.insert(OpenOptions::new().write(true).open(tp)?)
                        }
                    };
                    file_write_all_at(f, &buf, w.file_off)?;
                }
            }
        }
        Ok(())
    })?;

    // Stream canonical base binaries ONE AT A TIME IN-PLACE so peak RAM stays at 1x binary size (not 2x)!
    let order_inv = arch.hdr.is_order_invariant();
    for (base_path, items) in canon_hits_by_src {
        let raw_base = fs::read(&base_path)?;
        let ce = try_canonicalize_elf_with_opts(raw_base, order_inv)
            .context("re-canonicalize local base binary")?;
        let mut target_fds: HashMap<usize, File> = HashMap::new();
        for (cid, loff, llen) in items {
            let slice = &ce.body[loff..loff + llen];
            if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &arch.manifest.chunks[cid].blake3, short_ch) {
                bail!("local canonical base chunk changed during sync");
            }
            for w in &chunk_writes[cid] {
                if !w.is_sideband {
                    let f = match target_fds.entry(w.file_idx) {
                        std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                        std::collections::hash_map::Entry::Vacant(v) => {
                            v.insert(OpenOptions::new().write(true).open(&file_paths[w.file_idx])?)
                        }
                    };
                    file_write_all_at(f, slice, w.file_off)?;
                }
            }
        }
    }

    let needed_list: Vec<(u32, u64, u64)> = needed_blocks_map
        .keys()
        .map(|&bid| {
            let b = arch.blocks[bid as usize];
            (bid, b.file_off, b.comp_size)
        })
        .collect();
    let fetched_blocks = needed_list.len();
    let bytes_to_fetch: u64 = needed_list.iter().map(|&(_, _, sz)| sz).sum();
    let total_active_chunks = if opts.prefix.is_some() { active_chunks_set.len() } else { n_chunks };
    opts.emit(ProgressEvent::BaseIndexed {
        reused_chunks: reused_chunks_set.len(),
        total_chunks: total_active_chunks,
        blocks_to_fetch: fetched_blocks,
        bytes_to_fetch,
    });
    let ddicts = prepare_ddicts(&arch.manifest)?;
    let has_pref = arch.hdr.has_stripe_prefix();
    let spans = coalesce_ranges(
        &needed_list,
        if arch.hdr.has_dicts() || has_pref { 8 * 1024 } else { 16 * 1024 },
        8 * 1024 * 1024,
    );
    let batches = batch_spans(&spans, 64, 4 * 1024 * 1024);
    let blocks_done = AtomicUsize::new(0);
    let bytes_prog = AtomicU64::new(0);

    if !has_pref {
        batches.par_iter().try_for_each(|batch| -> Result<()> {
            let req_ranges: Vec<(u64, usize)> = batch.iter().map(|s| (s.file_off, s.total_len)).collect();
            let payloads = src.read_ranges(&req_ranges)?;
            let mut batch_blks = 0usize;
            let mut multi_fds: HashMap<(usize, bool), File> = HashMap::new();
            for (sp, payload) in batch.iter().zip(payloads.iter()) {
                for &(bid, rel_off, clen) in &sp.items {
                    batch_blks += 1;
                    let blk = arch.blocks[bid as usize];
                    let mut raw = zstd_decompress_block(
                        &payload[rel_off..rel_off + clen],
                        blk.raw_size as usize,
                        ddict_for_block(&arch.manifest, &ddicts, bid as usize),
                    )?;
                    for &cid in &needed_blocks_map[&bid] {
                        let cm = &arch.manifest.chunks[cid];
                        let s = cm.block_off as usize;
                        let slice = &mut raw[s..s + cm.len as usize];
                        apply_chunk_xform(slice, cm.xform, false);
                        if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                            bail!("synced chunk {cid} BLAKE3 mismatch");
                        }
                        for w in &chunk_writes[cid] {
                            if !is_multi[w.file_idx] && !w.is_sideband {
                                write_single_file(&file_paths[w.file_idx], arch.manifest.entries[w.file_idx].mode, slice)?;
                            } else {
                                let key = (w.file_idx, w.is_sideband);
                                let f = match multi_fds.entry(key) {
                                    std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                                    std::collections::hash_map::Entry::Vacant(v) => {
                                        let tp = if w.is_sideband { sideband_tmp_path(&file_paths[w.file_idx]) } else { file_paths[w.file_idx].clone() };
                                        v.insert(OpenOptions::new().write(true).open(tp)?)
                                    }
                                };
                                file_write_all_at(f, slice, w.file_off)?;
                            }
                        }
                    }
                }
            }
            let d = blocks_done.fetch_add(batch_blks, Ordering::Relaxed) + batch_blks;
            let _ = &bytes_prog;
            opts.emit(ProgressEvent::BlocksProgress {
                blocks_done: d,
                blocks_total: fetched_blocks,
                bytes_downloaded: src.total_bytes_read(),
            });
            Ok(())
        })?;
    } else {
        let fetched_parts: Vec<Vec<(u32, Vec<u8>)>> = batches
            .par_iter()
            .map(|batch| -> Result<Vec<(u32, Vec<u8>)>> {
                let req_ranges: Vec<(u64, usize)> = batch.iter().map(|s| (s.file_off, s.total_len)).collect();
                let payloads = src.read_ranges(&req_ranges)?;
                let mut out = Vec::new();
                for (sp, payload) in batch.iter().zip(payloads.iter()) {
                    for &(bid, rel_off, clen) in &sp.items {
                        out.push((bid, payload[rel_off..rel_off + clen].to_vec()));
                    }
                }
                let d = blocks_done.fetch_add(out.len(), Ordering::Relaxed) + out.len();
                bytes_prog.store(src.total_bytes_read(), Ordering::Relaxed);
                opts.emit(ProgressEvent::BlocksProgress {
                    blocks_done: d,
                    blocks_total: fetched_blocks,
                    bytes_downloaded: src.total_bytes_read(),
                });
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;

        let mut comp_map: HashMap<u32, Vec<u8>> = HashMap::new();
        for g in fetched_parts {
            for (bid, data) in g {
                comp_map.insert(bid, data);
            }
        }

        let mut indep_bids: Vec<u32> = Vec::new();
        let mut pref_by_stripe: HashMap<(u32, u64, u32), Vec<u32>> = HashMap::new();
        for &bid in comp_map.keys() {
            let bp = arch.manifest.block_prefixes[bid as usize];
            if bp.entry_idx != u32::MAX {
                let ei = bp.entry_idx as usize;
                if !active[ei] {
                    bail!(
                        "synced block {bid} requires stripe prefix from filtered-out entry `{}`; sync without --prefix",
                        arch.manifest.entries[ei].rel
                    );
                }
                pref_by_stripe.entry((bp.entry_idx, bp.pref_off, bp.pref_len)).or_default().push(bid);
            } else {
                indep_bids.push(bid);
            }
        }

        let has_split_ent = arch.hdr.has_split_entropy();
        let raw_ddicts: Vec<RawDDict> = if has_split_ent {
            arch.manifest
                .dicts
                .iter()
                .map(|d| RawDDict::new(d))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };

        indep_bids.par_iter().try_for_each_init(RawDCtx::new, |rdctx_res, &bid| -> Result<()> {
            let blk = arch.blocks[bid as usize];
            let did = if (bid as usize) < arch.manifest.block_dicts.len() {
                arch.manifest.block_dicts[bid as usize] as usize
            } else {
                0
            };
            let comp = &comp_map[&bid];
            let mut raw = if has_split_ent && did > 0 && !is_std_zstd_frame(comp) {
                let rdctx = rdctx_res.as_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
                let rdict = raw_ddicts.get(did - 1).context("split-entropy dict id out of bounds")?;
                let mut out = vec![0u8; blk.raw_size as usize];
                unsafe {
                    decompress_split_entropy_block_contiguous(
                        rdctx,
                        rdict,
                        &[],
                        comp,
                        &mut out,
                    )?;
                }
                out
            } else {
                zstd_decompress_block(
                    comp,
                    blk.raw_size as usize,
                    ddict_for_block(&arch.manifest, &ddicts, bid as usize),
                )?
            };
            let mut multi_fds: HashMap<(usize, bool), File> = HashMap::new();
            for &cid in &needed_blocks_map[&bid] {
                let cm = &arch.manifest.chunks[cid];
                let s = cm.block_off as usize;
                let slice = &mut raw[s..s + cm.len as usize];
                apply_chunk_xform(slice, cm.xform, false);
                if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                    bail!("synced chunk {cid} BLAKE3 mismatch");
                }
                for w in &chunk_writes[cid] {
                    if !is_multi[w.file_idx] && !w.is_sideband {
                        write_single_file(&file_paths[w.file_idx], arch.manifest.entries[w.file_idx].mode, slice)?;
                    } else {
                        let key = (w.file_idx, w.is_sideband);
                        let f = match multi_fds.entry(key) {
                            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                            std::collections::hash_map::Entry::Vacant(v) => {
                                let tp = if w.is_sideband { sideband_tmp_path(&file_paths[w.file_idx]) } else { file_paths[w.file_idx].clone() };
                                v.insert(OpenOptions::new().write(true).open(tp)?)
                            }
                        };
                        file_write_all_at(f, slice, w.file_off)?;
                    }
                }
            }
            Ok(())
        })?;

        // Group synced prefix stripes by entry_idx and materialize each entry's buffer in RAM
        // (1 read + 1 write instead of thousands of 16 MiB pread syscalls in zero-blind-gap mode!).
        type EntryStripeList = Vec<((u64, u32), Vec<u32>)>;
        let mut by_entry: HashMap<u32, EntryStripeList> = HashMap::new();
        for ((ei, po, pl), bids) in pref_by_stripe {
            by_entry.entry(ei).or_default().push(((po, pl), bids));
        }
        let mut sorted_eis: Vec<u32> = by_entry.keys().copied().collect();
        sorted_eis.sort_unstable();
        for eidx in sorted_eis {
            let mut stripes = by_entry.remove(&eidx).unwrap();
            stripes.sort_by_key(|&((po, pl), _)| (po, pl));
            let mut entry_buf = fs::read(&file_paths[eidx as usize])?;
            let mut extra_fds: HashMap<(usize, bool), File> = HashMap::new();
            let mut fast_dctx = zstd::zstd_safe::DCtx::create();
            let mut split_dctx = if has_split_ent { Some(RawDCtx::new()?) } else { None };
            let mut scratch = Vec::new();
            for ((poff, plen), bids) in stripes {
                if (poff as usize).saturating_add(plen as usize) > entry_buf.len() {
                    bail!("synced stripe prefix out of bounds");
                }
                if has_split_ent && bids.len() == 1 {
                    let bid = bids[0];
                    let did = if (bid as usize) < arch.manifest.block_dicts.len() {
                        arch.manifest.block_dicts[bid as usize] as usize
                    } else {
                        0
                    };
                    if did > 0 {
                        let blk = arch.blocks[bid as usize];
                        let comp = &comp_map[&bid];
                        let dst_off = (poff as usize) + (plen as usize);
                        if !is_std_zstd_frame(comp) && dst_off + (blk.raw_size as usize) <= entry_buf.len() {
                            {
                                let rdict = raw_ddicts.get(did - 1).context("split-entropy dict id out of bounds")?;
                                let (left, right) = entry_buf.split_at_mut(dst_off);
                                let pref = &left[poff as usize..dst_off];
                                let dst = &mut right[..blk.raw_size as usize];
                                unsafe {
                                    decompress_split_entropy_block_contiguous(
                                        split_dctx.as_mut().unwrap(),
                                        rdict,
                                        pref,
                                        &comp_map[&bid],
                                        dst,
                                    )?;
                                }
                                for &cid in &needed_blocks_map[&bid] {
                                    let cm = &arch.manifest.chunks[cid];
                                    let s = cm.block_off as usize;
                                    let slice = &mut dst[s..s + cm.len as usize];
                                    apply_chunk_xform(slice, cm.xform, false);
                                    if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                                        bail!("synced split-entropy chunk {cid} BLAKE3 mismatch");
                                    }
                                }
                            }
                            for &cid in &needed_blocks_map[&bid] {
                                let cm = &arch.manifest.chunks[cid];
                                let s = cm.block_off as usize;
                                for w in &chunk_writes[cid] {
                                    if !w.is_sideband && w.file_idx == eidx as usize {
                                        let o = w.file_off as usize;
                                        if o != dst_off + s {
                                            entry_buf.copy_within(dst_off + s..dst_off + s + cm.len as usize, o);
                                        }
                                    } else {
                                        let key = (w.file_idx, w.is_sideband);
                                        let f = match extra_fds.entry(key) {
                                            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                                            std::collections::hash_map::Entry::Vacant(v) => {
                                                let tp = if w.is_sideband { sideband_tmp_path(&file_paths[w.file_idx]) } else { file_paths[w.file_idx].clone() };
                                                v.insert(OpenOptions::new().write(true).open(tp)?)
                                            }
                                        };
                                        file_write_all_at(f, &entry_buf[dst_off + s..dst_off + s + cm.len as usize], w.file_off)?;
                                    }
                                }
                            }
                            continue;
                        }
                    }
                }
                let mut decoded: Vec<(u32, Vec<u8>)> = Vec::with_capacity(bids.len());
                {
                    // SAFETY: `entry_buf` is not mutated until after `fast_dctx.ref_prefix(&[])`.
                    let pref_static: &'static [u8] = unsafe {
                        std::slice::from_raw_parts(entry_buf.as_ptr().add(poff as usize), plen as usize)
                    };
                    for &bid in &bids {
                        let blk = arch.blocks[bid as usize];
                        scratch.resize(blk.raw_size as usize, 0);
                        zstd_decompress_prefix_into(&mut fast_dctx, pref_static, &comp_map[&bid], &mut scratch)?;
                        for &cid in &needed_blocks_map[&bid] {
                            let cm = &arch.manifest.chunks[cid];
                            let s = cm.block_off as usize;
                            let slice = &mut scratch[s..s + cm.len as usize];
                            apply_chunk_xform(slice, cm.xform, false);
                            if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                                bail!("synced stripe chunk {cid} BLAKE3 mismatch");
                            }
                        }
                        decoded.push((bid, std::mem::take(&mut scratch)));
                    }
                    let _ = fast_dctx.ref_prefix(&[]);
                }
                for (bid, raw) in decoded {
                    for &cid in &needed_blocks_map[&bid] {
                        let cm = &arch.manifest.chunks[cid];
                        let s = cm.block_off as usize;
                        let slice = &raw[s..s + cm.len as usize];
                        for w in &chunk_writes[cid] {
                            if !w.is_sideband && w.file_idx == eidx as usize {
                                let o = w.file_off as usize;
                                entry_buf[o..o + slice.len()].copy_from_slice(slice);
                            } else {
                                let key = (w.file_idx, w.is_sideband);
                                let f = match extra_fds.entry(key) {
                                    std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                                    std::collections::hash_map::Entry::Vacant(v) => {
                                        let tp = if w.is_sideband { sideband_tmp_path(&file_paths[w.file_idx]) } else { file_paths[w.file_idx].clone() };
                                        v.insert(OpenOptions::new().write(true).open(tp)?)
                                    }
                                };
                                file_write_all_at(f, slice, w.file_off)?;
                            }
                        }
                    }
                    if scratch.capacity() < raw.capacity() {
                        scratch = raw;
                    }
                }
            }
            fs::write(&file_paths[eidx as usize], &entry_buf)?;
        }
    }

    finalize_multi_and_dirs(work_dir, &arch.manifest, &file_paths, &is_multi, &dirs)?;
    stage.commit()?;
    opts.emit(ProgressEvent::Finished);

    Ok(SyncStats {
        archive_bytes_downloaded: src.total_bytes_read(),
        http_requests: src.total_requests(),
        total_chunks: total_active_chunks,
        reused_chunks: reused_chunks_set.len(),
        reused_raw_bytes,
        reflinked_files: reflinked_count.load(Ordering::Relaxed),
        fetched_blocks,
        total_blocks: arch.blocks.len(),
        sig_verified: arch.sig_verified,
    })
}

/// Explicit zero-cache installed-tree delta archive (`canonpack diff <old_dir> <new_dir> <upd.cpk>`).
pub fn create_diff(old_dir: &Path, new_dir: &Path, out_path: &Path, level: i32, sign_key: Option<&Path>) -> Result<()> {
    create_diff_with_opts(old_dir, new_dir, out_path, level, sign_key, false)
}

/// Explicit zero-cache installed-tree delta archive with optional `mtime` preservation (`FLAG_MTIME`).
pub fn create_diff_with_opts(
    old_dir: &Path,
    new_dir: &Path,
    out_path: &Path,
    level: i32,
    sign_key: Option<&Path>,
    preserve_mtime: bool,
) -> Result<()> {
    let (old_root_mode, _old_root_mtime, mut old_entries) = collect_tree(old_dir)?;
    let (new_root_mode, new_root_mtime, mut new_entries) = collect_tree(new_dir)?;
    parallel_hash_entries(&mut old_entries)?;
    parallel_hash_entries(&mut new_entries)?;
    let base_fp = compute_tree_fingerprint(old_root_mode, &old_entries);

    // Build base lookup maps: exact hash, exact path, normalized path, unambiguous basename
    let mut old_by_hash: HashMap<[u8; 32], usize> = HashMap::new();
    let mut old_by_path: HashMap<String, usize> = HashMap::new();
    let mut old_by_norm: HashMap<String, Vec<usize>> = HashMap::new();
    let mut old_by_base: HashMap<String, Vec<usize>> = HashMap::new();

    for (i, e) in old_entries.iter().enumerate() {
        if e.kind != ENT_FILE {
            continue;
        }
        old_by_hash.entry(e.blake3).or_insert(i);
        if e.size > 0 {
            old_by_path.insert(e.rel.clone(), i);
            let np = normalize_version_path(&e.rel);
            let bn = lower_basename(&np);
            old_by_norm.entry(np).or_default().push(i);
            old_by_base.entry(bn).or_default().push(i);
        }
    }

    let lookup_unique = |map: &HashMap<String, Vec<usize>>, key: &str| -> Option<usize> {
        let list = map.get(key)?;
        let first_h = old_entries[list[0]].blake3;
        if list.iter().all(|&idx| old_entries[idx].blake3 == first_h) {
            Some(list[0])
        } else {
            None
        }
    };

    // Deduplicate target files by BLAKE3 so duplicate new files are only delta'd or stored once!
    #[derive(Clone)]
    enum BlobDecision {
        BaseCopy { base_rel: String },
        ChunkDelta { base_rel: String, base_size: u64, xform: u8, delta: DeltaEntry, payload: Vec<u8> },
        Literal { path: PathBuf, rel: String, size: u64, cat: u8, xform: u8 },
    }

    let mut uniq_targets: Vec<(usize, [u8; 32])> = Vec::new();
    let mut target_hash_to_uid: HashMap<[u8; 32], usize> = HashMap::new();
    for (i, e) in new_entries.iter().enumerate() {
        if e.kind == ENT_FILE && !target_hash_to_uid.contains_key(&e.blake3) {
            let uid = uniq_targets.len();
            target_hash_to_uid.insert(e.blake3, uid);
            uniq_targets.push((i, e.blake3));
        }
    }

    let dlvl = level.clamp(1, 22);
    let decisions: Vec<BlobDecision> = uniq_targets
        .par_iter()
        .map(|&(fi, fh)| -> Result<BlobDecision> {
            let e = &new_entries[fi];
            if let Some(&oi) = old_by_hash.get(&fh) {
                return Ok(BlobDecision::BaseCopy { base_rel: old_entries[oi].rel.clone() });
            }
            let xform = if e.cat == 2 && e.size >= 4096 { XFORM_X86_BCJ } else { XFORM_RAW };
            if e.size >= DELTA_MIN_FILE {
                let cand = old_by_path
                    .get(&e.rel)
                    .copied()
                    .or_else(|| {
                        let np = normalize_version_path(&e.rel);
                        lookup_unique(&old_by_norm, &np).or_else(|| {
                            let bn = lower_basename(&np);
                            lookup_unique(&old_by_base, &bn)
                        })
                    });
                if let Some(oi) = cand {
                    let oe = &old_entries[oi];

                    // Fast path for >= 1 MiB ELF64 / Mach-O ARM64 binaries:
                    // Canonicalize both old and new into `[canon_body || sideband]` (`XFORM_ELF_CANON`),
                    // then run parallel 8 MiB zstd prefix-delta on body & sideband separately!
                    // Eliminates address-shift entropy across versions (cuts ELF diffs 1.5–2.2×!).
                    if e.size >= (1 << 20) && oe.size >= (1 << 20) {
                        let mut h_new = [0u8; 4];
                        let mut h_old = [0u8; 4];
                        let ok_magic = File::open(&e.full)
                            .and_then(|mut f| f.read_exact(&mut h_new))
                            .is_ok()
                            && File::open(&oe.full)
                                .and_then(|mut f| f.read_exact(&mut h_old))
                                .is_ok()
                            && is_canonicalizable_magic(&h_new)
                            && is_canonicalizable_magic(&h_old);
                        if ok_magic {
                            let new_raw = fs::read(&e.full)?;
                            let old_raw = fs::read(&oe.full)?;
                            if let (Some(c_new), Some(c_old)) = (
                                try_canonicalize_elf_owned(new_raw),
                                try_canonicalize_elf_owned(old_raw),
                            ) {
                                // Only pair when both sidebands share the same architecture format
                                let same_sb_kind = c_new.sideband.get(0..4) == c_old.sideband.get(0..4);
                                if same_sb_kind {
                                    let n_body_chunks =
                                        c_new.body.len().div_ceil(DELTA_CHUNK_BYTES) as u32;
                                    let n_sb_chunks =
                                        c_new.sideband.len().div_ceil(DELTA_CHUNK_BYTES) as u32;
                                    let body_parts: Vec<(u32, Vec<u8>, usize)> = (0..n_body_chunks)
                                        .into_par_iter()
                                        .map(|ci| -> Result<(u32, Vec<u8>, usize)> {
                                            let off = (ci as usize) * DELTA_CHUNK_BYTES;
                                            let end = (off + DELTA_CHUNK_BYTES).min(c_new.body.len());
                                            let nslice = &c_new.body[off..end];
                                            let o_off = if off >= c_old.body.len() {
                                                c_old.body.len().saturating_sub(DELTA_CHUNK_BYTES)
                                            } else {
                                                off
                                            };
                                            let o_end = (o_off + DELTA_CHUNK_BYTES).min(c_old.body.len());
                                            let oslice = &c_old.body[o_off..o_end];
                                            let sa = zstd::bulk::compress(nslice, 3)?.len();
                                            let df = zstd_compress_prefix(oslice, nslice, dlvl)?;
                                            Ok(((end - off) as u32, df, sa))
                                        })
                                        .collect::<Result<Vec<_>>>()?;
                                    let sb_parts: Vec<(u32, Vec<u8>, usize)> = (0..n_sb_chunks)
                                        .into_par_iter()
                                        .map(|ci| -> Result<(u32, Vec<u8>, usize)> {
                                            let off = (ci as usize) * DELTA_CHUNK_BYTES;
                                            let end = (off + DELTA_CHUNK_BYTES).min(c_new.sideband.len());
                                            let nslice = &c_new.sideband[off..end];
                                            let o_off = if off >= c_old.sideband.len() {
                                                c_old.sideband.len().saturating_sub(DELTA_CHUNK_BYTES)
                                            } else {
                                                off
                                            };
                                            let o_end = (o_off + DELTA_CHUNK_BYTES).min(c_old.sideband.len());
                                            let oslice = &c_old.sideband[o_off..o_end];
                                            let sa = zstd::bulk::compress(nslice, 3)?.len();
                                            let df = zstd_compress_prefix(oslice, nslice, dlvl)?;
                                            Ok(((end - off) as u32, df, sa))
                                        })
                                        .collect::<Result<Vec<_>>>()?;

                                    let n_chunks = n_body_chunks + n_sb_chunks;
                                    let mut c_raw = Vec::with_capacity(n_chunks as usize);
                                    let mut c_cmp = Vec::with_capacity(n_chunks as usize);
                                    let mut payload = Vec::new();
                                    let mut standalone_tot = 0usize;
                                    let mut delta_tot = 0usize;
                                    for (rl, df, sa) in body_parts.into_iter().chain(sb_parts) {
                                        standalone_tot += sa;
                                        delta_tot += df.len();
                                        c_raw.push(rl);
                                        c_cmp.push(df.len() as u32);
                                        payload.extend_from_slice(&df);
                                    }
                                    if (delta_tot as u64) < e.size && (delta_tot + 256) * 5 <= standalone_tot * 4 {
                                        return Ok(BlobDecision::ChunkDelta {
                                            base_rel: oe.rel.clone(),
                                            base_size: oe.size,
                                            xform: XFORM_ELF_CANON,
                                            delta: DeltaEntry {
                                                n_chunks,
                                                payload_len: payload.len() as u64,
                                                file_off: 0,
                                                chunk_raw: c_raw,
                                                chunk_comp: c_cmp,
                                            },
                                            payload,
                                        });
                                    }
                                }
                            }
                        }
                    }

                    // Fast path for >= 1 MiB BF16/FP16 `.safetensors` AI weight checkpoints:
                    // Use `XFORM_TENSOR_BF16_DELTA` (Ordered-BF16 Zigzag-Subtraction byte planes)!
                    // Chunk 0 stores the raw JSON header + initial payload prefix via zstd prefix-delta;
                    // chunks 1..N store exact 8 MiB aligned Ordered-BF16 Zigzag-Sub planes (34%+ smaller than zstd --patch-from!).
                    if e.rel.ends_with(".safetensors") && e.size >= (1 << 20) && oe.size >= (1 << 20) {
                        let mut head_new = vec![0u8; (64 * 1024).min(e.size as usize)];
                        let mut head_old = vec![0u8; (64 * 1024).min(oe.size as usize)];
                        let ok_st = File::open(&e.full)
                            .and_then(|mut f| f.read_exact(&mut head_new))
                            .is_ok()
                            && File::open(&oe.full)
                                .and_then(|mut f| f.read_exact(&mut head_old))
                                .is_ok();
                        if ok_st {
                            if let (Some(pay_new), Some(pay_old)) = (
                                detect_safetensors_f16_header(&e.rel, &head_new, e.size),
                                detect_safetensors_f16_header(&oe.rel, &head_old, oe.size),
                            ) {
                                let new_pay_len = e.size as usize - pay_new;
                                let old_pay_len = oe.size as usize - pay_old;
                                let n_pay_chunks = new_pay_len.div_ceil(DELTA_CHUNK_BYTES);
                                // Chunk 0: JSON header (`0..pay_new`) compressed against old JSON header (`0..pay_old`)
                                let mut hdr_new = vec![0u8; pay_new];
                                let mut hdr_old = vec![0u8; pay_old];
                                file_read_exact_at(&File::open(&e.full)?, &mut hdr_new, 0)?;
                                file_read_exact_at(&File::open(&oe.full)?, &mut hdr_old, 0)?;
                                let hdr_sa = zstd::bulk::compress(&hdr_new, 3)?.len();
                                let hdr_df = zstd_compress_prefix(&hdr_old, &hdr_new, dlvl)?;

                                let pay_parts: Vec<(u32, Vec<u8>, usize)> = (0..n_pay_chunks)
                                    .into_par_iter()
                                    .map(|ci| -> Result<(u32, Vec<u8>, usize)> {
                                        let f_new = File::open(&e.full)?;
                                        let f_old = File::open(&oe.full)?;
                                        let rel_off = ci * DELTA_CHUNK_BYTES;
                                        let nlen = (new_pay_len - rel_off).min(DELTA_CHUNK_BYTES);
                                        let mut nbuf = vec![0u8; nlen];
                                        file_read_exact_at(&f_new, &mut nbuf, (pay_new + rel_off) as u64)?;
                                        let olen = if rel_off < old_pay_len {
                                            (old_pay_len - rel_off).min(nlen)
                                        } else {
                                            0
                                        };
                                        let mut obuf = vec![0u8; olen];
                                        if olen > 0 {
                                            file_read_exact_at(&f_old, &mut obuf, (pay_old + rel_off) as u64)?;
                                        }
                                        let exp_sa = zstd::bulk::compress(&bf16_exp_plane_encode(&nbuf), 3)?.len();
                                        let sub_planes = bf16_ordered_sub_encode(&obuf, &nbuf);
                                        let df = zstd_compress_block(&sub_planes, dlvl)?;
                                        Ok((nlen as u32, df, exp_sa))
                                    })
                                    .collect::<Result<Vec<_>>>()?;

                                let n_chunks = 1 + n_pay_chunks as u32;
                                let mut c_raw = Vec::with_capacity(n_chunks as usize);
                                let mut c_cmp = Vec::with_capacity(n_chunks as usize);
                                let mut payload = Vec::new();
                                let mut standalone_tot = hdr_sa;
                                let mut delta_tot = hdr_df.len();
                                c_raw.push(pay_new as u32);
                                c_cmp.push(hdr_df.len() as u32);
                                payload.extend_from_slice(&hdr_df);
                                for (rl, df, sa) in pay_parts {
                                    standalone_tot += sa;
                                    delta_tot += df.len();
                                    c_raw.push(rl);
                                    c_cmp.push(df.len() as u32);
                                    payload.extend_from_slice(&df);
                                }
                                if (delta_tot as u64) < e.size && (delta_tot + 256) * 20 <= standalone_tot * 19 {
                                    return Ok(BlobDecision::ChunkDelta {
                                        base_rel: oe.rel.clone(),
                                        base_size: oe.size,
                                        xform: XFORM_TENSOR_BF16_DELTA,
                                        delta: DeltaEntry {
                                            n_chunks,
                                            payload_len: payload.len() as u64,
                                            file_off: 0,
                                            chunk_raw: c_raw,
                                            chunk_comp: c_cmp,
                                        },
                                        payload,
                                    });
                                }
                            }
                        }
                    }

                    let n_chunks = e.size.div_ceil(DELTA_CHUNK_BYTES as u64) as u32;
                    let parts: Vec<(u32, Vec<u8>, usize)> = (0..n_chunks)
                        .into_par_iter()
                        .map(|ci| -> Result<(u32, Vec<u8>, usize)> {
                            let f_new = File::open(&e.full)?;
                            let f_old = File::open(&oe.full)?;
                            let off = (ci as u64) * (DELTA_CHUNK_BYTES as u64);
                            let nlen = ((e.size - off) as usize).min(DELTA_CHUNK_BYTES);
                            let mut nbuf = vec![0u8; nlen];
                            file_read_exact_at(&f_new, &mut nbuf, off)?;

                            let mut o_off = off;
                            if o_off >= oe.size {
                                o_off = oe.size.saturating_sub(DELTA_CHUNK_BYTES as u64);
                            }
                            let olen = ((oe.size - o_off) as usize).min(DELTA_CHUNK_BYTES);
                            let mut obuf = vec![0u8; olen];
                            if olen > 0 {
                                file_read_exact_at(&f_old, &mut obuf, o_off)?;
                            }
                            if xform == XFORM_X86_BCJ {
                                x86_bcj_code(&mut nbuf, true);
                                if olen > 0 {
                                    x86_bcj_code(&mut obuf, true);
                                }
                            }
                            let sa = zstd::bulk::compress(&nbuf, 3)?.len();
                            let d_frame = zstd_compress_prefix(&obuf, &nbuf, dlvl)?;
                            Ok((nlen as u32, d_frame, sa))
                        })
                        .collect::<Result<Vec<_>>>()?;

                    let mut c_raw = Vec::with_capacity(n_chunks as usize);
                    let mut c_cmp = Vec::with_capacity(n_chunks as usize);
                    let mut payload = Vec::new();
                    let mut standalone_tot = 0usize;
                    let mut delta_tot = 0usize;
                    for (rl, d_frame, sa) in parts {
                        standalone_tot += sa;
                        delta_tot += d_frame.len();
                        c_raw.push(rl);
                        c_cmp.push(d_frame.len() as u32);
                        payload.extend_from_slice(&d_frame);
                    }
                    if (delta_tot as u64) < e.size && (delta_tot + 256) * 5 <= standalone_tot * 4 {
                        return Ok(BlobDecision::ChunkDelta {
                            base_rel: oe.rel.clone(),
                            base_size: oe.size,
                            xform,
                            delta: DeltaEntry {
                                n_chunks,
                                payload_len: payload.len() as u64,
                                file_off: 0,
                                chunk_raw: c_raw,
                                chunk_comp: c_cmp,
                            },
                            payload,
                        });
                    }
                }
            }
            Ok(BlobDecision::Literal {
                path: e.full.clone(),
                rel: e.rel.clone(),
                size: e.size,
                cat: e.cat,
                xform,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    // Collect literal blobs into 8 MiB blocks and delta blobs into delta list
    let mut literal_uids: Vec<usize> = (0..decisions.len())
        .filter(|&u| matches!(decisions[u], BlobDecision::Literal { size, .. } if size > 0))
        .collect();
    literal_uids.sort_by(|&a, &b| {
        if let (
            BlobDecision::Literal { cat: ca, rel: ra, .. },
            BlobDecision::Literal { cat: cb, rel: rb, .. },
        ) = (&decisions[a], &decisions[b])
        {
            ca.cmp(cb)
                .then_with(|| lower_basename(ra).cmp(&lower_basename(rb)))
                .then_with(|| ra.cmp(rb))
        } else {
            std::cmp::Ordering::Equal
        }
    });

    let mut uniq_chunks: Vec<ChunkSource> = Vec::new();
    let mut uid_chunk_ids: HashMap<usize, Vec<u32>> = HashMap::new();
    for &u in &literal_uids {
        if let BlobDecision::Literal { path, rel, size, cat, xform } = &decisions[u] {
            let mut ids = Vec::new();
            let mut off = 0u64;
            let f = File::open(path)?;
            let bn = lower_basename(rel);
            while off < *size {
                let len = ((*size - off) as usize).min(DELTA_CHUNK_BYTES);
                let mut tmp = vec![0u8; len];
                file_read_exact_at(&f, &mut tmp, off)?;
                let ch_h = *blake3::hash(&tmp).as_bytes();
                let cid = uniq_chunks.len() as u32;
                uniq_chunks.push(ChunkSource {
                    blake3: ch_h,
                    path: Some(path.clone()),
                    inline: None,
                    file_off: off,
                    len: len as u32,
                    xform: *xform,
                    cat: *cat,
                    zone: 0,
                    prefix_ref: BlockPrefixRef { entry_idx: u32::MAX, pref_off: 0, pref_len: 0 },
                    base_lower: bn.clone(),
                    block_id: 0,
                    block_off: 0,
                });
                ids.push(cid);
                off += len as u64;
            }
            uid_chunk_ids.insert(u, ids);
        }
    }

    let mut block_ranges: Vec<(usize, usize, u64)> = Vec::new();
    let mut ci = 0;
    while ci < uniq_chunks.len() {
        let start = ci;
        let mut raw_sz = 0u64;
        let bid = block_ranges.len() as u32;
        while ci < uniq_chunks.len() {
            let clen = uniq_chunks[ci].len as u64;
            if ci > start && raw_sz + clen > DELTA_CHUNK_BYTES as u64 {
                break;
            }
            uniq_chunks[ci].block_id = bid;
            uniq_chunks[ci].block_off = raw_sz as u32;
            raw_sz += clen;
            ci += 1;
        }
        block_ranges.push((start, ci, raw_sz));
    }

    let comp_blocks: Vec<Vec<u8>> = block_ranges
        .par_iter()
        .map(|&(start, end, raw_sz)| -> Result<Vec<u8>> {
            let mut raw = vec![0u8; raw_sz as usize];
            for ch in &uniq_chunks[start..end] {
                let f = File::open(ch.path.as_ref().unwrap())?;
                let dst = &mut raw[ch.block_off as usize..ch.block_off as usize + ch.len as usize];
                file_read_exact_at(&f, dst, ch.file_off)?;
                apply_chunk_xform(dst, ch.xform, true);
            }
            zstd_compress_block(&raw, level)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut deltas_meta: Vec<DeltaEntry> = Vec::new();
    let mut delta_payloads: Vec<Vec<u8>> = Vec::new();
    let mut uid_delta_id: HashMap<usize, u32> = HashMap::new();
    for (u, d) in decisions.iter().enumerate() {
        if let BlobDecision::ChunkDelta { delta, payload, .. } = d {
            let did = deltas_meta.len() as u32;
            uid_delta_id.insert(u, did);
            deltas_meta.push(delta.clone());
            delta_payloads.push(payload.clone());
        }
    }

    let chunks_meta: Vec<ChunkMeta> = uniq_chunks
        .iter()
        .map(|c| ChunkMeta {
            blake3: c.blake3,
            len: c.len,
            block_id: c.block_id,
            block_off: c.block_off,
            xform: c.xform,
        })
        .collect();

    let mtimes = if preserve_mtime {
        Some((new_root_mtime, new_entries.iter().map(|e| e.mtime).collect()))
    } else {
        None
    };

    let man_entries: Vec<ManifestEntry> = new_entries
        .into_iter()
        .map(|e| {
            let body = match e.kind {
                ENT_DIR => EntryBody::Dir,
                ENT_SYMLINK => EntryBody::Symlink { target: e.link_target.unwrap() },
                ENT_FILE => {
                    let u = target_hash_to_uid[&e.blake3];
                    match &decisions[u] {
                        BlobDecision::BaseCopy { base_rel } => EntryBody::FileBaseCopy {
                            size: e.size,
                            blake3: e.blake3,
                            base_rel: base_rel.clone(),
                        },
                        BlobDecision::ChunkDelta { base_rel, base_size, xform, .. } => EntryBody::FileChunkDelta {
                            size: e.size,
                            blake3: e.blake3,
                            base_rel: base_rel.clone(),
                            base_size: *base_size,
                            xform: *xform,
                            delta_id: uid_delta_id[&u],
                        },
                        BlobDecision::Literal { .. } => EntryBody::FileChunks {
                            size: e.size,
                            blake3: e.blake3,
                            chunk_ids: uid_chunk_ids.get(&u).cloned().unwrap_or_default(),
                        },
                    }
                }
                _ => unreachable!(),
            };
            ManifestEntry { rel: e.rel, mode: e.mode, body }
        })
        .collect();

    let manifest = Manifest {
        root_mode: new_root_mode,
        base_fp,
        dicts: Vec::new(),
        block_dicts: Vec::new(),
        block_prefixes: Vec::new(),
        mtimes,
        chunks: chunks_meta,
        entries: man_entries,
    };
    let man_raw = manifest.encode();
    let man_comp = zstd_compress_block(&man_raw, level)?;
    let dtab_raw = encode_delta_table(&deltas_meta);
    let dtab_comp = if dtab_raw.is_empty() {
        Vec::new()
    } else {
        zstd_compress_block(&dtab_raw, level)?
    };
    let btab_off = HEADER_SIZE as u64 + man_comp.len() as u64 + dtab_comp.len() as u64;

    let hdr = Header {
        version: VERSION,
        flags: FLAG_DELTA
            | (if sign_key.is_some() { FLAG_SIGNED } else { 0 })
            | (if preserve_mtime { FLAG_MTIME } else { 0 }),
        cdc_avg_kb: 0,
        n_blocks: block_ranges.len() as u32,
        n_deltas: deltas_meta.len() as u32,
        man_raw: man_raw.len() as u64,
        man_comp: man_comp.len() as u64,
        dtab_raw: dtab_raw.len() as u64,
        dtab_comp: dtab_comp.len() as u64,
        btab_off,
    };
    let hdr_bytes = hdr.encode();
    let mut btab_bytes = Vec::with_capacity(block_ranges.len() * 16);
    for (&(_, _, raw_sz), comp) in block_ranges.iter().zip(&comp_blocks) {
        btab_bytes.extend_from_slice(&raw_sz.to_le_bytes());
        btab_bytes.extend_from_slice(&(comp.len() as u64).to_le_bytes());
    }

    let mut out = File::create(out_path)?;
    out.write_all(&hdr_bytes)?;
    out.write_all(&man_comp)?;
    out.write_all(&dtab_comp)?;
    out.write_all(&btab_bytes)?;
    if let Some(sk_path) = sign_key {
        let sk = load_signing_key(sk_path)?;
        let mut meta_all = Vec::with_capacity(man_comp.len() + dtab_comp.len() + btab_bytes.len());
        meta_all.extend_from_slice(&man_comp);
        meta_all.extend_from_slice(&dtab_comp);
        meta_all.extend_from_slice(&btab_bytes);
        let dig = signing_digest(&hdr_bytes, &meta_all);
        out.write_all(&sign_block(&sk, &dig))?;
    }
    for comp in &comp_blocks {
        out.write_all(comp)?;
    }
    for pay in &delta_payloads {
        out.write_all(pay)?;
    }
    Ok(())
}

/// Apply an explicit `CPX5` delta update against `old_dir` into a fresh `out_dir`.
pub fn apply_diff(old_dir: &Path, upd_path: &Path, out_dir: &Path, opts: &ExtractOpts) -> Result<()> {
    let src = FileRangeSource::open(upd_path)?;
    let arch = open_archive_meta(&src, opts.pubkey.as_deref())?;
    if !arch.hdr.is_delta() {
        bail!("archive is not a delta update (use `d` or `sync`)");
    }
    opts.emit(ProgressEvent::ManifestLoaded {
        entries: arch.manifest.entries.len(),
        blocks: arch.blocks.len(),
        chunks: arch.manifest.chunks.len(),
        sig_verified: arch.sig_verified,
    });

    // Verify entire base tree BEFORE creating out_dir!
    let (old_root_mode, _, mut old_entries) = collect_tree(old_dir)?;
    parallel_hash_entries(&mut old_entries)?;
    let actual_fp = compute_tree_fingerprint(old_root_mode, &old_entries);
    if actual_fp != arch.manifest.base_fp {
        bail!("wrong base tree (BLAKE3 fingerprint mismatch)");
    }

    let (all_active, all_rels) = select_entries_by_prefix(&arch.manifest, None)?;
    let stage = AtomicTarget::new(out_dir, opts.atomic)?;
    let work_dir = stage.path();
    let (file_paths, dirs) = prepare_output_dirs(work_dir, &arch.manifest, &all_active, &all_rels)?;
    let is_multi = precreate_multi_chunk_files(&arch.manifest, &all_active, &file_paths)?;

    // 1. Decode literal blocks
    let mut chunk_writes: Vec<Vec<ChunkWrite>> = vec![Vec::new(); arch.manifest.chunks.len()];
    let mut base_copies: Vec<(usize, String, [u8; 32], u64, u32)> = Vec::new();
    let mut delta_groups: HashMap<u32, (String, u64, u8, Vec<usize>)> = HashMap::new();

    for (fi, e) in arch.manifest.entries.iter().enumerate() {
        match &e.body {
            EntryBody::FileChunks { chunk_ids, .. } => {
                let mut off = 0u64;
                for &cid in chunk_ids {
                    chunk_writes[cid as usize].push(ChunkWrite { file_idx: fi, file_off: off, is_sideband: false });
                    off += arch.manifest.chunks[cid as usize].len as u64;
                }
            }
            EntryBody::FileBaseCopy { size, blake3, base_rel } => {
                if *size > 0 {
                    base_copies.push((fi, base_rel.clone(), *blake3, *size, e.mode));
                }
            }
            EntryBody::FileChunkDelta { base_rel, base_size, xform, delta_id, .. } => {
                delta_groups
                    .entry(*delta_id)
                    .or_insert_with(|| (base_rel.clone(), *base_size, *xform, Vec::new()))
                    .3
                    .push(fi);
            }
            _ => {}
        }
    }

    let mut block_chunks: Vec<Vec<usize>> = vec![Vec::new(); arch.blocks.len()];
    for (cid, cm) in arch.manifest.chunks.iter().enumerate() {
        block_chunks[cm.block_id as usize].push(cid);
    }

    let short_ch = arch.hdr.has_short_chunk_hash();
    (0..arch.blocks.len()).into_par_iter().try_for_each(|bi| -> Result<()> {
        let blk = arch.blocks[bi];
        let comp = src.read_range(blk.file_off, blk.comp_size as usize)?;
        let mut raw = zstd::bulk::decompress(&comp, blk.raw_size as usize)?;
        let mut multi_fds: HashMap<usize, File> = HashMap::new();
        for &cid in &block_chunks[bi] {
            let cm = &arch.manifest.chunks[cid];
            let s = cm.block_off as usize;
            let slice = &mut raw[s..s + cm.len as usize];
            apply_chunk_xform(slice, cm.xform, false);
            if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                bail!("delta literal chunk {cid} BLAKE3 mismatch");
            }
            for w in &chunk_writes[cid] {
                if !is_multi[w.file_idx] {
                    write_single_file(&file_paths[w.file_idx], arch.manifest.entries[w.file_idx].mode, slice)?;
                } else {
                    let f = match multi_fds.entry(w.file_idx) {
                        std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                        std::collections::hash_map::Entry::Vacant(v) => {
                            v.insert(OpenOptions::new().write(true).open(&file_paths[w.file_idx])?)
                        }
                    };
                    file_write_all_at(f, slice, w.file_off)?;
                }
            }
        }
        Ok(())
    })?;

    // 2. Materialize exact-reused files from old_dir in parallel:
    //    Since we ALREADY verified the entire old_dir BLAKE3 tree fingerprint above,
    //    `--reflink` can zero-copy CoW clone (`clonefile` / `FICLONE`) unchanged files instantaneously!
    base_copies.par_iter().try_for_each(|(fi, base_rel, expected_h, expected_sz, mode)| -> Result<()> {
        let src_p = old_dir.join(base_rel);
        let dst_p = &file_paths[*fi];
        if opts.reflink && try_reflink_file(&src_p, dst_p)? {
            set_path_mode(dst_p, *mode)?;
            return Ok(());
        }
        let mut sf = File::open(&src_p)?;
        let mut df = OpenOptions::new().write(true).create(true).truncate(true).open(dst_p)?;
        let mut hasher = blake3::Hasher::new();
        let mut buf = vec![0u8; 256 * 1024];
        let mut tot = 0u64;
        loop {
            let n = sf.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            df.write_all(&buf[..n])?;
            tot += n as u64;
        }
        if tot != *expected_sz || *hasher.finalize().as_bytes() != *expected_h {
            bail!("base copy integrity mismatch on {}", base_rel);
        }
        set_file_mode(&df, *mode)?;
        Ok(())
    })?;

    // 3. Reconstruct chunked prefix-delta files:
    //    Run non-canonical files in parallel, and stream canonical ELF deltas one binary at a time
    //    (parallelizing their 8 MiB chunks internally) so peak RSS stays bounded to ~2x the single largest ELF!
    let mut std_delta_jobs: Vec<(u32, String, u64, u8, Vec<usize>)> = Vec::new();
    let mut canon_delta_jobs: Vec<(u32, String, u64, u8, Vec<usize>)> = Vec::new();
    for (did, (br, bs, xf, fis)) in delta_groups {
        if xf == XFORM_ELF_CANON {
            canon_delta_jobs.push((did, br, bs, xf, fis));
        } else {
            std_delta_jobs.push((did, br, bs, xf, fis));
        }
    }

    // 3a. Standard (non-canonical) delta jobs in parallel
    std_delta_jobs.par_iter().try_for_each(|(did, base_rel, base_size, xform, fis)| -> Result<()> {
        let dd = &arch.deltas[*did as usize];
        let mut out_files: Vec<File> = Vec::with_capacity(fis.len());
        for &fi in fis {
            out_files.push(OpenOptions::new().write(true).create(true).truncate(true).open(&file_paths[fi])?);
        }
        let f_old = File::open(old_dir.join(base_rel))?;
        let mut hasher = blake3::Hasher::new();
        if *xform == XFORM_TENSOR_BF16_DELTA {
            // Ordered-BF16 Zigzag-Subtraction `.safetensors` delta reconstruction!
            // Chunk 0 = JSON header (prefix-delta against old JSON header);
            // Chunks 1..N = 8 MiB Ordered-BF16 Zigzag-Sub planes decoded in parallel!
            if dd.n_chunks == 0 {
                bail!("empty XFORM_TENSOR_BF16_DELTA on {}", base_rel);
            }
            let mut tot = 0u64;
            let mut old_hlen_b = [0u8; 8];
            file_read_exact_at(&f_old, &mut old_hlen_b, 0)?;
            let pay_old = 8usize + u64::from_le_bytes(old_hlen_b) as usize;
            if pay_old as u64 > *base_size {
                bail!("invalid old safetensors header length on {}", base_rel);
            }
            let old_pay_len = (*base_size as usize) - pay_old;

            // Decode Chunk 0 (JSON header)
            let hdr_rlen = dd.chunk_raw[0] as usize;
            let hdr_clen = dd.chunk_comp[0] as usize;
            let hdr_comp = src.read_range(dd.file_off, hdr_clen)?;
            let mut old_hdr = vec![0u8; pay_old];
            file_read_exact_at(&f_old, &mut old_hdr, 0)?;
            let new_hdr = zstd_decompress_prefix(&old_hdr, &hdr_comp, hdr_rlen)?;
            hasher.update(&new_hdr);
            for f in &mut out_files {
                f.write_all(&new_hdr)?;
            }
            tot += hdr_rlen as u64;

            // Compute offsets for payload chunks 1..N and decode in bounded parallel batches (8 chunks = 64 MiB)!
            let mut p_off = dd.file_off + hdr_clen as u64;
            let mut p_jobs: Vec<(usize, u64, usize, usize)> = Vec::with_capacity((dd.n_chunks as usize) - 1);
            for ci in 1..dd.n_chunks as usize {
                let rlen = dd.chunk_raw[ci] as usize;
                let clen = dd.chunk_comp[ci] as usize;
                p_jobs.push((ci - 1, p_off, rlen, clen));
                p_off += clen as u64;
            }
            let base_path = old_dir.join(base_rel);
            for batch in p_jobs.chunks(8) {
                let decoded: Vec<Vec<u8>> = batch
                    .par_iter()
                    .map(|&(p_idx, foff, rlen, clen)| -> Result<Vec<u8>> {
                        let comp = src.read_range(foff, clen)?;
                        let delta_planes = zstd::bulk::decompress(&comp, rlen)?;
                        let rel_off = p_idx * DELTA_CHUNK_BYTES;
                        let olen = if rel_off < old_pay_len {
                            (old_pay_len - rel_off).min(rlen)
                        } else {
                            0
                        };
                        let mut obuf = vec![0u8; olen];
                        if olen > 0 {
                            file_read_exact_at(&File::open(&base_path)?, &mut obuf, (pay_old + rel_off) as u64)?;
                        }
                        Ok(bf16_ordered_sub_decode(&obuf, &delta_planes))
                    })
                    .collect::<Result<Vec<_>>>()?;
                for nbuf in decoded {
                    hasher.update(&nbuf);
                    for f in &mut out_files {
                        f.write_all(&nbuf)?;
                    }
                    tot += nbuf.len() as u64;
                }
            }
            let got_h = *hasher.finalize().as_bytes();
            for (&fi, f) in fis.iter().zip(out_files.iter()) {
                if let EntryBody::FileChunkDelta { size, blake3, .. } = arch.manifest.entries[fi].body {
                    if tot != size || got_h != blake3 {
                        bail!("tensor delta BLAKE3 mismatch on {}", arch.manifest.entries[fi].rel);
                    }
                }
                set_file_mode(f, arch.manifest.entries[fi].mode)?;
            }
            return Ok(());
        }

        let mut pay_off = dd.file_off;
        let mut tot = 0u64;
        for ci in 0..dd.n_chunks as usize {
            let rlen = dd.chunk_raw[ci] as usize;
            let clen = dd.chunk_comp[ci] as usize;
            let comp = src.read_range(pay_off, clen)?;
            pay_off += clen as u64;

            let mut o_off = (ci as u64) * (DELTA_CHUNK_BYTES as u64);
            if o_off >= *base_size {
                o_off = base_size.saturating_sub(DELTA_CHUNK_BYTES as u64);
            }
            let olen = ((*base_size - o_off) as usize).min(DELTA_CHUNK_BYTES);
            let mut obuf = vec![0u8; olen];
            if olen > 0 {
                file_read_exact_at(&f_old, &mut obuf, o_off)?;
                if *xform == XFORM_X86_BCJ {
                    x86_bcj_code(&mut obuf, true);
                }
            }
            let mut nbuf = zstd_decompress_prefix(&obuf, &comp, rlen)?;
            if *xform == XFORM_X86_BCJ {
                x86_bcj_code(&mut nbuf, false);
            }
            hasher.update(&nbuf);
            for f in &mut out_files {
                f.write_all(&nbuf)?;
            }
            tot += rlen as u64;
        }
        let got_h = *hasher.finalize().as_bytes();
        for (&fi, f) in fis.iter().zip(out_files.iter()) {
            if let EntryBody::FileChunkDelta { size, blake3, .. } = arch.manifest.entries[fi].body {
                if tot != size || got_h != blake3 {
                    bail!("delta BLAKE3 mismatch on {}", arch.manifest.entries[fi].rel);
                }
            }
            set_file_mode(f, arch.manifest.entries[fi].mode)?;
        }
        Ok(())
    })?;

    // 3b. Canonical ELF delta jobs sequentially across binaries, parallel across chunks,
    //     writing body directly into a single flat pre-allocated Vec to keep RSS bounded!
    for (did, base_rel, _base_size, _xform, fis) in canon_delta_jobs {
        let dd = &arch.deltas[did as usize];
        let target_size = match arch.manifest.entries[fis[0]].body {
            EntryBody::FileChunkDelta { size, .. } => size as usize,
            _ => bail!("expected FileChunkDelta entry"),
        };
        let old_raw = fs::read(old_dir.join(&base_rel))?;
        let c_old = try_canonicalize_elf_owned(old_raw)
            .ok_or_else(|| anyhow::anyhow!("base binary {} is not canonicalizable", base_rel))?;

        let n_body_chunks = target_size.div_ceil(DELTA_CHUNK_BYTES);
        if n_body_chunks > dd.n_chunks as usize {
            bail!("corrupt XFORM_ELF_CANON delta chunk count on {}", base_rel);
        }
        let mut chunk_offs = Vec::with_capacity(dd.n_chunks as usize);
        let mut cur_off = dd.file_off;
        for ci in 0..dd.n_chunks as usize {
            chunk_offs.push((cur_off, dd.chunk_raw[ci] as usize, dd.chunk_comp[ci] as usize));
            cur_off += dd.chunk_comp[ci] as u64;
        }

        // Decode body chunks in parallel directly into pre-allocated `body` slices (no double allocation!)
        let mut body = vec![0u8; target_size];
        body.par_chunks_mut(DELTA_CHUNK_BYTES)
            .enumerate()
            .try_for_each(|(ci, dst)| -> Result<()> {
                let (foff, rlen, clen) = chunk_offs[ci];
                if rlen != dst.len() {
                    bail!("XFORM_ELF_CANON body chunk {ci} length mismatch ({rlen} != {})", dst.len());
                }
                let comp = src.read_range(foff, clen)?;
                let off = ci * DELTA_CHUNK_BYTES;
                let o_off = if off >= c_old.body.len() {
                    c_old.body.len().saturating_sub(DELTA_CHUNK_BYTES)
                } else {
                    off
                };
                let o_end = (o_off + DELTA_CHUNK_BYTES).min(c_old.body.len());
                let dec = zstd_decompress_prefix(&c_old.body[o_off..o_end], &comp, rlen)?;
                dst.copy_from_slice(&dec);
                Ok(())
            })?;

        let sb_parts: Vec<Vec<u8>> = (n_body_chunks..dd.n_chunks as usize)
            .into_par_iter()
            .map(|ci| -> Result<Vec<u8>> {
                let (foff, rlen, clen) = chunk_offs[ci];
                let comp = src.read_range(foff, clen)?;
                let local_ci = ci - n_body_chunks;
                let off = local_ci * DELTA_CHUNK_BYTES;
                let o_off = if off >= c_old.sideband.len() {
                    c_old.sideband.len().saturating_sub(DELTA_CHUNK_BYTES)
                } else {
                    off
                };
                let o_end = (o_off + DELTA_CHUNK_BYTES).min(c_old.sideband.len());
                zstd_decompress_prefix(&c_old.sideband[o_off..o_end], &comp, rlen)
            })
            .collect::<Result<Vec<_>>>()?;

        drop(c_old); // Free old canonical buffer BEFORE reconstructing & writing!

        let sb_len: usize = sb_parts.iter().map(|v| v.len()).sum();
        let mut sideband = Vec::with_capacity(sb_len);
        for part in sb_parts {
            sideband.extend_from_slice(&part);
        }
        reconstruct_elf(&mut body, &sideband)?;
        drop(sideband);

        let mut fh = blake3::Hasher::new();
        fh.update_rayon(&body);
        let got_h = *fh.finalize().as_bytes();
        for &fi in &fis {
            if let EntryBody::FileChunkDelta { size, blake3, .. } = arch.manifest.entries[fi].body {
                if body.len() as u64 != size || got_h != blake3 {
                    bail!("canonical delta BLAKE3 mismatch on {}", arch.manifest.entries[fi].rel);
                }
            }
            write_single_file(&file_paths[fi], arch.manifest.entries[fi].mode, &body)?;
        }
    }

    finalize_multi_and_dirs(work_dir, &arch.manifest, &file_paths, &is_multi, &dirs)?;
    stage.commit()?;
    opts.emit(ProgressEvent::Finished);
    Ok(())
}

/// Verify an archive's header, Ed25519 signature (if `--pubkey` provided), manifest, blocks, and chunk BLAKE3 hashes.
pub fn verify_archive(arc_path: &Path, pubkey: Option<&Path>) -> Result<String> {
    let file_sz = fs::metadata(arc_path)?.len();
    let src = FileRangeSource::open(arc_path)?;
    let arch = open_archive_meta(&src, pubkey)?;

    let mut block_chunks: Vec<Vec<usize>> = vec![Vec::new(); arch.blocks.len()];
    for (cid, cm) in arch.manifest.chunks.iter().enumerate() {
        block_chunks[cm.block_id as usize].push(cid);
    }

    let ddicts = prepare_ddicts(&arch.manifest)?;
    let short_ch = arch.hdr.has_short_chunk_hash();
    if !arch.hdr.has_stripe_prefix() {
        (0..arch.blocks.len()).into_par_iter().try_for_each(|bi| -> Result<()> {
            let blk = arch.blocks[bi];
            let comp = src.read_range(blk.file_off, blk.comp_size as usize)?;
            let mut raw = zstd_decompress_block(&comp, blk.raw_size as usize, ddict_for_block(&arch.manifest, &ddicts, bi))?;
            for &cid in &block_chunks[bi] {
                let cm = &arch.manifest.chunks[cid];
                let s = cm.block_off as usize;
                let slice = &mut raw[s..s + cm.len as usize];
                apply_chunk_xform(slice, cm.xform, false);
                if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                    bail!("chunk {cid} BLAKE3 mismatch");
                }
            }
            Ok(())
        })?;
    } else {
        let mut entry_bufs: HashMap<u32, Vec<u8>> = HashMap::new();
        let mut chunk_to_entry_off: HashMap<usize, Vec<(u32, usize)>> = HashMap::new();
        let mut needed_entries: HashSet<u32> = HashSet::new();
        for bp in &arch.manifest.block_prefixes {
            if bp.entry_idx != u32::MAX {
                needed_entries.insert(bp.entry_idx);
            }
        }
        for (ei, e) in arch.manifest.entries.iter().enumerate() {
            if !needed_entries.contains(&(ei as u32)) {
                continue;
            }
            let (sz, cids) = match &e.body {
                EntryBody::FileCanonElf { size, chunk_ids, .. } => (*size, chunk_ids),
                EntryBody::FileChunks { size, chunk_ids, .. } => (*size, chunk_ids),
                _ => continue,
            };
            entry_bufs.insert(ei as u32, vec![0u8; sz as usize]);
            let mut off = 0usize;
            for &cid in cids {
                chunk_to_entry_off.entry(cid as usize).or_default().push((ei as u32, off));
                off += arch.manifest.chunks[cid as usize].len as usize;
            }
        }
        let mut indep = Vec::new();
        let mut by_stripe: HashMap<(u32, u64, u32), Vec<usize>> = HashMap::new();
        for (bi, &bp) in arch.manifest.block_prefixes.iter().enumerate().take(arch.blocks.len()) {
            if bp.entry_idx != u32::MAX {
                by_stripe.entry((bp.entry_idx, bp.pref_off, bp.pref_len)).or_default().push(bi);
            } else {
                indep.push(bi);
            }
        }
        let has_split_ent = arch.hdr.has_split_entropy();
        let raw_ddicts: Vec<RawDDict> = if has_split_ent {
            arch.manifest
                .dicts
                .iter()
                .map(|d| RawDDict::new(d))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let decoded_indep: Vec<(usize, Vec<u8>)> = indep
            .par_iter()
            .map_init(RawDCtx::new, |rdctx_res, &bi| -> Result<(usize, Vec<u8>)> {
                let blk = arch.blocks[bi];
                let comp = src.read_range(blk.file_off, blk.comp_size as usize)?;
                let did = if bi < arch.manifest.block_dicts.len() {
                    arch.manifest.block_dicts[bi] as usize
                } else {
                    0
                };
                let mut raw = if has_split_ent && did > 0 && !is_std_zstd_frame(&comp) {
                    let rdctx = rdctx_res.as_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
                    let rdict = raw_ddicts.get(did - 1).context("split-entropy dict id out of bounds")?;
                    let mut out = vec![0u8; blk.raw_size as usize];
                    unsafe {
                        decompress_split_entropy_block_contiguous(
                            rdctx,
                            rdict,
                            &[],
                            &comp,
                            &mut out,
                        )?;
                    }
                    out
                } else {
                    zstd_decompress_block(&comp, blk.raw_size as usize, ddict_for_block(&arch.manifest, &ddicts, bi))?
                };
                for &cid in &block_chunks[bi] {
                    let cm = &arch.manifest.chunks[cid];
                    let s = cm.block_off as usize;
                    let e = s.checked_add(cm.len as usize).ok_or_else(|| anyhow::anyhow!("chunk slice overflow"))?;
                    if e > raw.len() {
                        bail!("chunk {cid} bounds {s}..{e} exceed block raw_size {}", raw.len());
                    }
                    let slice = &mut raw[s..e];
                    apply_chunk_xform(slice, cm.xform, false);
                    if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                        bail!("chunk {cid} BLAKE3 mismatch");
                    }
                }
                Ok((bi, raw))
            })
            .collect::<Result<Vec<_>>>()?;
        for (bi, raw) in decoded_indep {
            for &cid in &block_chunks[bi] {
                if let Some(places) = chunk_to_entry_off.get(&cid) {
                    let cm = &arch.manifest.chunks[cid];
                    let s = cm.block_off as usize;
                    let sl = &raw[s..s + cm.len as usize];
                    for &(ei, eoff) in places {
                        if let Some(buf) = entry_bufs.get_mut(&ei) {
                            let end = eoff.checked_add(sl.len()).ok_or_else(|| anyhow::anyhow!("verify write overflow"))?;
                            if end > buf.len() {
                                bail!("verify chunk {cid} write {eoff}..{end} exceeds entry size {}", buf.len());
                            }
                            buf[eoff..end].copy_from_slice(sl);
                        }
                    }
                }
            }
        }
        let mut stripes: Vec<((u32, u64, u32), Vec<usize>)> = by_stripe.into_iter().collect();
        stripes.sort_by_key(|&((ei, po, pl), _)| (ei, po, pl));
        let mut split_dctx = if has_split_ent { Some(RawDCtx::new()?) } else { None };
        for ((ei, po, pl), bis) in stripes {
            let po_u = usize::try_from(po).map_err(|_| anyhow::anyhow!("stripe pref_off overflow"))?;
            let dst_off = po_u.checked_add(pl as usize).ok_or_else(|| anyhow::anyhow!("stripe dst_off overflow"))?;
            if has_split_ent && bis.len() == 1 {
                let bi = bis[0];
                let did = if bi < arch.manifest.block_dicts.len() {
                    arch.manifest.block_dicts[bi] as usize
                } else {
                    0
                };
                if did > 0 {
                    let blk = arch.blocks[bi];
                    let comp = src.read_range(blk.file_off, blk.comp_size as usize)?;
                    let buf = entry_bufs.get_mut(&ei).context("missing verify entry_buf")?;
                    let dst_end = dst_off.saturating_add(blk.raw_size as usize);
                    if !is_std_zstd_frame(&comp) && dst_end <= buf.len() {
                        let rdict = raw_ddicts.get(did - 1).context("split-entropy dict id out of bounds")?;
                        let (left, right) = buf.split_at_mut(dst_off);
                        let pref = &left[po_u..dst_off];
                        let dst = &mut right[..blk.raw_size as usize];
                        unsafe {
                            decompress_split_entropy_block_contiguous(
                                split_dctx.as_mut().unwrap(),
                                rdict,
                                pref,
                                &comp,
                                dst,
                            )?;
                        }
                        for &cid in &block_chunks[bi] {
                            let cm = &arch.manifest.chunks[cid];
                            let s = cm.block_off as usize;
                            let e = s.checked_add(cm.len as usize).ok_or_else(|| anyhow::anyhow!("chunk slice overflow"))?;
                            if e > dst.len() {
                                bail!("stripe chunk {cid} bounds {s}..{e} exceed block raw_size {}", dst.len());
                            }
                            let slice = &mut dst[s..e];
                            apply_chunk_xform(slice, cm.xform, false);
                            if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                                bail!("stripe chunk {cid} BLAKE3 mismatch");
                            }
                        }
                        for &cid in &block_chunks[bi] {
                            if let Some(places) = chunk_to_entry_off.get(&cid) {
                                let cm = &arch.manifest.chunks[cid];
                                let s = cm.block_off as usize;
                                let sl = entry_bufs[&ei][dst_off + s..dst_off + s + cm.len as usize].to_vec();
                                for &(e2, eoff) in places {
                                    if e2 != ei || eoff != dst_off + s {
                                        if let Some(b2) = entry_bufs.get_mut(&e2) {
                                            let end = eoff.checked_add(sl.len()).ok_or_else(|| anyhow::anyhow!("verify write overflow"))?;
                                            if end > b2.len() {
                                                bail!("verify chunk {cid} write {eoff}..{end} exceeds entry size {}", b2.len());
                                            }
                                            b2[eoff..end].copy_from_slice(&sl);
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }
            }
            let pref_buf = entry_bufs.get(&ei).context("missing verify prefix entry_buf")?;
            if dst_off > pref_buf.len() {
                bail!("verify stripe prefix {po_u}..{dst_off} exceeds entry size {}", pref_buf.len());
            }
            let pref = pref_buf[po_u..dst_off].to_vec();
            let decoded: Vec<(usize, Vec<u8>)> = bis
                .par_iter()
                .map(|&bi| -> Result<(usize, Vec<u8>)> {
                    let blk = arch.blocks[bi];
                    let comp = src.read_range(blk.file_off, blk.comp_size as usize)?;
                    let mut raw = zstd_decompress_prefix(&pref, &comp, blk.raw_size as usize)?;
                    for &cid in &block_chunks[bi] {
                        let cm = &arch.manifest.chunks[cid];
                        let s = cm.block_off as usize;
                        let e = s.checked_add(cm.len as usize).ok_or_else(|| anyhow::anyhow!("chunk slice overflow"))?;
                        if e > raw.len() {
                            bail!("stripe chunk {cid} bounds {s}..{e} exceed block raw_size {}", raw.len());
                        }
                        let slice = &mut raw[s..e];
                        apply_chunk_xform(slice, cm.xform, false);
                        if !chunk_hash_matches(blake3::hash(slice).as_bytes(), &cm.blake3, short_ch) {
                            bail!("stripe chunk {cid} BLAKE3 mismatch");
                        }
                    }
                    Ok((bi, raw))
                })
                .collect::<Result<Vec<_>>>()?;
            for (bi, raw) in decoded {
                for &cid in &block_chunks[bi] {
                    if let Some(places) = chunk_to_entry_off.get(&cid) {
                        let cm = &arch.manifest.chunks[cid];
                        let s = cm.block_off as usize;
                        let sl = &raw[s..s + cm.len as usize];
                        for &(e2, eoff) in places {
                            if let Some(buf) = entry_bufs.get_mut(&e2) {
                                let end = eoff.checked_add(sl.len()).ok_or_else(|| anyhow::anyhow!("verify write overflow"))?;
                                if end > buf.len() {
                                    bail!("verify chunk {cid} write {eoff}..{end} exceeds entry size {}", buf.len());
                                }
                                buf[eoff..end].copy_from_slice(sl);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut logical = 0u64;
    let mut seen_blocks = HashSet::new();
    for b in &arch.manifest.chunks {
        seen_blocks.insert(b.block_id);
    }
    for e in &arch.manifest.entries {
        match e.body {
            EntryBody::FileChunks { size, .. }
            | EntryBody::FileBaseCopy { size, .. }
            | EntryBody::FileChunkDelta { size, .. }
            | EntryBody::FileCanonElf { size, .. } => logical += size,
            _ => {}
        }
    }
    let kind = if arch.hdr.is_delta() {
        "DELTA"
    } else if arch.hdr.is_cdc() && arch.hdr.is_elf_canon() {
        "FULL+CDC+ELF_CANON"
    } else if arch.hdr.is_cdc() {
        "FULL+CDC"
    } else if arch.hdr.is_elf_canon() {
        "FULL+ELF_CANON"
    } else {
        "FULL"
    };
    let sig_note = if arch.sig_verified {
        " sig=ED25519_VERIFIED"
    } else if arch.hdr.is_signed() {
        " sig=PRESENT_UNVERIFIED"
    } else {
        ""
    };
    Ok(format!(
        "CPX5 v{} {} OK{}: entries={} chunks={} blocks={} deltas={} logical={} B archive={} B",
        arch.hdr.version,
        kind,
        sig_note,
        arch.manifest.entries.len(),
        arch.manifest.chunks.len(),
        arch.blocks.len(),
        arch.deltas.len(),
        logical,
        file_sz
    ))
}
