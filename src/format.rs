//! Wire format `CPX5` (version 5) — unified streaming FastCDC + BLAKE3 + HTTP Range sync + delta format.
//!
//! Layout:
//!   [0..64)               : Fixed 64-byte header:
//!                             magic[4] = "CPX5"
//!                             version(u32) = 5
//!                             flags(u32)   : bit 0 = DELTA, bit 1 = CDC_ENABLED
//!                             cdc_avg_kb(u32)
//!                             n_blocks(u32)
//!                             n_deltas(u32)
//!                             man_raw(u64)
//!                             man_comp(u64)
//!                             dtab_raw(u64)
//!                             dtab_comp(u64)
//!                             btab_off(u64) = 64 + man_comp + dtab_comp
//!   [64 .. 64+man_comp)   : zstd-compressed manifest
//!   [.. + dtab_comp)      : zstd-compressed delta table (only if n_deltas > 0)
//!   [btab_off .. +16*nb)  : block table: n_blocks * (raw_size: u64, comp_size: u64)
//!   [data_off .. )        : block payloads[0..n_blocks), then delta payloads[0..n_deltas)
//!
//! Because header + manifest + block table sit contiguously at offset 0, a remote HTTP client
//! fetches them in 1–2 small Range requests, matches chunk BLAKE3 hashes against any local
//! directory, and downloads ONLY the needed blocks via coalesced HTTP Range requests!

use anyhow::{bail, Result};

pub const MAGIC: &[u8; 4] = b"CPX5";
pub const VERSION: u32 = 5;
pub const HEADER_SIZE: usize = 64;

pub const FLAG_DELTA: u32 = 1 << 0;
pub const FLAG_CDC: u32 = 1 << 1;
pub const FLAG_SIGNED: u32 = 1 << 2;
pub const FLAG_ELF_CANON: u32 = 1 << 3;
pub const FLAG_DICTS: u32 = 1 << 4;
pub const FLAG_STRIPE_PREFIX: u32 = 1 << 5;
pub const FLAG_ORDER_INVARIANT: u32 = 1 << 6;
/// Compact columnar manifest + embedded varint block table (`btab` lives inside compressed manifest;
/// header `btab_off` still marks the end of manifest+dtab, and external uncompressed block table is 0 bytes!).
pub const FLAG_COMPACT_META: u32 = 1 << 7;
/// Store 128-bit (16-byte) BLAKE3-128 chunk digests in compact manifest (half the incompressible hash slab!)
/// while preserving full 256-bit whole-file BLAKE3 verification on every extracted/synced file.
pub const FLAG_SHORT_CHUNK_HASH: u32 = 1 << 8;
/// Split-Entropy Hybrid Blocks: blocks with `dict_id > 0` inside a `FLAG_STRIPE_PREFIX` archive
/// combine `manifest.dicts[dict_id - 1]` (a tiny ~200-byte section entropy dictionary) with the
/// block's predecessor prefix `block_prefixes[bi]` using compact 1-byte-tagged raw Zstd blocks!
pub const FLAG_SPLIT_ENTROPY: u32 = 1 << 9;
/// Compact Manifest v2 (`FLAG_COMPACT_META_V2`): extends `FLAG_COMPACT_META` by omitting derived
/// `raw_sizes` (reconstructed from chunk lengths) and sequential `block_offs`, byte-planing
/// `comp_sizes` & chunk `lens`, and compressing `block_prefixes` via 4-mode predictive recurrence
/// runs (static / growing / sliding window -> 99.6% of prefix metadata collapses to ~0 bytes!).
pub const FLAG_COMPACT_META_V2: u32 = 1 << 10;
/// Opt-in modification timestamp preservation (`--preserve-mtime`): appends delta-zigzag-varint
/// Unix-second `mtime` values for `(root_mtime, entry_mtimes[0..entries.len()])` at the tail of
/// the manifest so extract/sync/apply restore exact file and directory modification timestamps.
pub const FLAG_MTIME: u32 = 1 << 11;

/// Bitmask of all `CPX5` header flags understood by this version of `canonpack`.
/// Any unknown bit set in `Header.flags` indicates an archive created by a newer release
/// using features this binary cannot safely decode, and is rejected immediately in `Header::decode`.
pub const KNOWN_FLAGS: u32 = FLAG_DELTA
    | FLAG_CDC
    | FLAG_SIGNED
    | FLAG_ELF_CANON
    | FLAG_DICTS
    | FLAG_STRIPE_PREFIX
    | FLAG_ORDER_INVARIANT
    | FLAG_COMPACT_META
    | FLAG_SHORT_CHUNK_HASH
    | FLAG_SPLIT_ENTROPY
    | FLAG_COMPACT_META_V2
    | FLAG_MTIME;

pub const ENT_FILE: u8 = 0;
pub const ENT_DIR: u8 = 1;
pub const ENT_SYMLINK: u8 = 2;

pub const XFORM_RAW: u8 = 0;
pub const XFORM_X86_BCJ: u8 = 1;
/// Canonical binary delta transform for `FileChunkDelta`:
/// old and new ELF64/Mach-O/PE32+ files are canonicalized into `[canon_body || sideband]`
/// before 8 MiB chunked zstd prefix-delta; `apply` splits `[body(size) || sideband]`
/// and calls `reconstruct_elf` to recover the exact original binary.
pub const XFORM_ELF_CANON: u8 = 2;
/// Lossless BF16/FP16 tensor exponent-plane split (`rol16(w, 1)` -> `[exp || sign_mant]`)
/// for `.safetensors` weights in full archives & literal delta chunks.
pub const XFORM_TENSOR_BF16: u8 = 3;
/// Lossless Ordered-BF16 Zigzag-Subtraction delta (`[hi_plane || lo_plane]`) for
/// `.safetensors` fine-tune / RLHF weight updates (`diff` / `apply`).
pub const XFORM_TENSOR_BF16_DELTA: u8 = 4;

fn validate_chunk_xform(xform: u8) -> Result<()> {
    match xform {
        XFORM_RAW | XFORM_X86_BCJ | XFORM_TENSOR_BF16 => Ok(()),
        other => bail!(
            "unsupported chunk transform id {other} (archive requires a newer canonpack version; current: v{})",
            env!("CARGO_PKG_VERSION")
        ),
    }
}

fn validate_delta_xform(xform: u8) -> Result<()> {
    match xform {
        XFORM_RAW | XFORM_X86_BCJ | XFORM_ELF_CANON | XFORM_TENSOR_BF16 | XFORM_TENSOR_BF16_DELTA => Ok(()),
        other => bail!(
            "unsupported delta transform id {other} (archive requires a newer canonpack version; current: v{})",
            env!("CARGO_PKG_VERSION")
        ),
    }
}

pub const FILE_CHUNKS: u8 = 0;
pub const FILE_BASE_COPY: u8 = 1;
pub const FILE_CHUNK_DELTA: u8 = 2;
pub const FILE_CANON_ELF: u8 = 3;

#[derive(Clone, Debug)]
pub struct Header {
    pub version: u32,
    pub flags: u32,
    pub cdc_avg_kb: u32,
    pub n_blocks: u32,
    pub n_deltas: u32,
    pub man_raw: u64,
    pub man_comp: u64,
    pub dtab_raw: u64,
    pub dtab_comp: u64,
    pub btab_off: u64,
}

impl Header {
    pub fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut out = [0u8; HEADER_SIZE];
        out[0..4].copy_from_slice(MAGIC);
        out[4..8].copy_from_slice(&self.version.to_le_bytes());
        out[8..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.cdc_avg_kb.to_le_bytes());
        out[16..20].copy_from_slice(&self.n_blocks.to_le_bytes());
        out[20..24].copy_from_slice(&self.n_deltas.to_le_bytes());
        out[24..32].copy_from_slice(&self.man_raw.to_le_bytes());
        out[32..40].copy_from_slice(&self.man_comp.to_le_bytes());
        out[40..48].copy_from_slice(&self.dtab_raw.to_le_bytes());
        out[48..56].copy_from_slice(&self.dtab_comp.to_le_bytes());
        out[56..64].copy_from_slice(&self.btab_off.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        if b.len() < HEADER_SIZE {
            bail!("truncated CPX5 header");
        }
        if &b[0..4] != MAGIC {
            bail!("bad magic (expected CPX5)");
        }
        let version = u32::from_le_bytes(b[4..8].try_into()?);
        if version != VERSION {
            bail!(
                "unsupported CPX5 version {version} (this canonpack v{} supports format version {VERSION}; please upgrade canonpack)",
                env!("CARGO_PKG_VERSION")
            );
        }
        let flags = u32::from_le_bytes(b[8..12].try_into()?);
        let unknown_flags = flags & !KNOWN_FLAGS;
        if unknown_flags != 0 {
            bail!(
                "archive uses unsupported CPX5 feature flags 0x{unknown_flags:08x} (this canonpack v{} only supports flags 0x{KNOWN_FLAGS:08x}; please upgrade canonpack)",
                env!("CARGO_PKG_VERSION")
            );
        }
        Ok(Self {
            version,
            flags,
            cdc_avg_kb: u32::from_le_bytes(b[12..16].try_into()?),
            n_blocks: u32::from_le_bytes(b[16..20].try_into()?),
            n_deltas: u32::from_le_bytes(b[20..24].try_into()?),
            man_raw: u64::from_le_bytes(b[24..32].try_into()?),
            man_comp: u64::from_le_bytes(b[32..40].try_into()?),
            dtab_raw: u64::from_le_bytes(b[40..48].try_into()?),
            dtab_comp: u64::from_le_bytes(b[48..56].try_into()?),
            btab_off: u64::from_le_bytes(b[56..64].try_into()?),
        })
    }

    pub fn is_delta(&self) -> bool {
        (self.flags & FLAG_DELTA) != 0
    }

    pub fn is_cdc(&self) -> bool {
        (self.flags & FLAG_CDC) != 0
    }

    pub fn is_signed(&self) -> bool {
        (self.flags & FLAG_SIGNED) != 0
    }

    pub fn is_elf_canon(&self) -> bool {
        (self.flags & FLAG_ELF_CANON) != 0
    }

    pub fn has_dicts(&self) -> bool {
        (self.flags & FLAG_DICTS) != 0
    }

    pub fn has_stripe_prefix(&self) -> bool {
        (self.flags & FLAG_STRIPE_PREFIX) != 0
    }

    pub fn is_order_invariant(&self) -> bool {
        (self.flags & FLAG_ORDER_INVARIANT) != 0
    }

    pub fn is_compact_meta(&self) -> bool {
        (self.flags & FLAG_COMPACT_META) != 0
    }

    pub fn has_short_chunk_hash(&self) -> bool {
        (self.flags & FLAG_SHORT_CHUNK_HASH) != 0
    }

    pub fn has_split_entropy(&self) -> bool {
        (self.flags & FLAG_SPLIT_ENTROPY) != 0
    }

    pub fn is_compact_meta_v2(&self) -> bool {
        (self.flags & FLAG_COMPACT_META_V2) != 0
    }

    pub fn has_mtime(&self) -> bool {
        (self.flags & FLAG_MTIME) != 0
    }
}

#[derive(Clone, Debug)]
pub struct ChunkMeta {
    pub blake3: [u8; 32],
    pub len: u32,
    pub block_id: u32,
    pub block_off: u32,
    pub xform: u8,
}

#[derive(Clone, Debug)]
pub enum EntryBody {
    Dir,
    Symlink { target: String },
    FileChunks {
        size: u64,
        blake3: [u8; 32],
        chunk_ids: Vec<u32>,
    },
    FileBaseCopy {
        size: u64,
        blake3: [u8; 32],
        base_rel: String,
    },
    FileChunkDelta {
        size: u64,
        blake3: [u8; 32],
        base_rel: String,
        base_size: u64,
        xform: u8,
        delta_id: u32,
    },
    /// Address-invariant canonical ELF64 x86-64 file:
    /// `chunk_ids` reconstruct the canonical body; `sideband_chunk_ids` reconstruct the exact
    /// relocation/address sideband so `reconstruct_elf` restores the exact original binary!
    FileCanonElf {
        size: u64,
        blake3: [u8; 32],
        chunk_ids: Vec<u32>,
        sideband_size: u64,
        sideband_chunk_ids: Vec<u32>,
    },
}

#[derive(Clone, Debug)]
pub struct ManifestEntry {
    pub rel: String,
    pub mode: u32,
    pub body: EntryBody,
}

/// Predecessor-stripe prefix reference for a block (`FLAG_STRIPE_PREFIX`):
/// Block `i` was compressed with `ZSTD_CDict` built from `canon_body[pref_off..pref_off+pref_len]`
/// of manifest entry `entry_idx` (always strictly earlier chunks inside the same file!).
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockPrefixRef {
    pub entry_idx: u32, // u32::MAX means no predecessor-stripe prefix
    pub pref_off: u64,
    pub pref_len: u32,
}

#[derive(Clone, Debug)]
pub struct Manifest {
    pub root_mode: u32,
    pub base_fp: [u8; 32],
    /// Optional trained zstd dictionaries (dict_id = 1..=dicts.len(); 0 means no dict).
    pub dicts: Vec<Vec<u8>>,
    /// Per-block dictionary ID (empty when `dicts` is empty -> 0 for all blocks).
    pub block_dicts: Vec<u8>,
    /// Per-block predecessor-stripe prefix reference (empty unless `FLAG_STRIPE_PREFIX`).
    pub block_prefixes: Vec<BlockPrefixRef>,
    /// Optional root + per-entry Unix `mtime` in seconds (`FLAG_MTIME`):
    /// `Some((root_mtime, entry_mtimes))` with `entry_mtimes.len() == entries.len()`.
    pub mtimes: Option<(i64, Vec<i64>)>,
    pub chunks: Vec<ChunkMeta>,
    pub entries: Vec<ManifestEntry>,
}

#[derive(Clone, Copy, Debug)]
pub struct BlockEntry {
    pub raw_size: u64,
    pub comp_size: u64,
    pub file_off: u64,
}

#[derive(Clone, Debug)]
pub struct DeltaEntry {
    pub n_chunks: u32,
    pub payload_len: u64,
    pub file_off: u64,
    pub chunk_raw: Vec<u32>,
    pub chunk_comp: Vec<u32>,
}

pub fn validate_rel_path(rel: &str) -> Result<()> {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\0') {
        bail!("unsafe relative path: {rel:?}");
    }
    for comp in rel.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            bail!("unsafe path component in: {rel:?}");
        }
    }
    Ok(())
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }
    #[inline]
    fn rem(&self) -> usize {
        self.b.len().saturating_sub(self.pos)
    }
    /// Validate that `count` items each requiring at least `min_bytes_per_item` can possibly fit
    /// in the remaining input before allocating a `Vec` (prevents untrusted varint/u32 OOMs!).
    fn check_count(&self, count: u64, min_bytes_per_item: usize, label: &str) -> Result<usize> {
        let c = usize::try_from(count).map_err(|_| anyhow::anyhow!("{label} count overflow"))?;
        let need = c
            .checked_mul(min_bytes_per_item)
            .ok_or_else(|| anyhow::anyhow!("{label} size overflow"))?;
        if need > self.rem() {
            bail!("truncated {label}: count {c} exceeds remaining {} bytes", self.rem());
        }
        Ok(c)
    }
    fn uvar_count(&mut self, min_bytes_per_item: usize, label: &str) -> Result<usize> {
        let v = self.uvar()?;
        self.check_count(v, min_bytes_per_item, label)
    }
    fn u32_count(&mut self, min_bytes_per_item: usize, label: &str) -> Result<usize> {
        let v = self.u32()? as u64;
        self.check_count(v, min_bytes_per_item, label)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos.checked_add(n).map(|e| e > self.b.len()).unwrap_or(true) {
            bail!("truncated binary structure");
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn hash32(&mut self) -> Result<[u8; 32]> {
        Ok(self.take(32)?.try_into()?)
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        let s = std::str::from_utf8(self.take(len)?)?;
        Ok(s.to_owned())
    }
    fn uvar(&mut self) -> Result<u64> {
        let mut v = 0u64;
        let mut shift = 0u32;
        loop {
            if shift > 63 {
                bail!("corrupt varint in manifest");
            }
            let b = self.u8()?;
            v |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(v);
            }
            shift += 7;
        }
    }
}

fn push_uvar(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn zigzag_i64(d: i64) -> u64 {
    ((d << 1) ^ (d >> 63)) as u64
}

#[inline]
fn unzigzag_i64(z: u64) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn push_delta_u32_vec(out: &mut Vec<u8>, ids: &[u32]) {
    push_uvar(out, ids.len() as u64);
    let mut prev: i64 = -1;
    for &id in ids {
        let cur = id as i64;
        // Delta from `prev + 1` so sequential `0, 1, 2, ...` encodes as all `0x00` bytes!
        let d = cur - (prev + 1);
        push_uvar(out, zigzag_i64(d));
        prev = cur;
    }
}

fn read_delta_u32_vec(r: &mut Reader<'_>, max_id: usize) -> Result<Vec<u32>> {
    let n = r.uvar_count(1, "delta_u32_vec")?;
    let mut out = Vec::with_capacity(n);
    let mut prev: i64 = -1;
    for _ in 0..n {
        let d = unzigzag_i64(r.uvar()?);
        let cur = prev.wrapping_add(1).wrapping_add(d);
        if cur < 0 || (cur as usize) >= max_id {
            bail!("invalid compact chunk id {cur}");
        }
        out.push(cur as u32);
        prev = cur;
    }
    Ok(out)
}

fn push_mtimes_tail(out: &mut Vec<u8>, mtimes: &Option<(i64, Vec<i64>)>) {
    if let Some((root_mt, entry_mts)) = mtimes {
        push_uvar(out, zigzag_i64(*root_mt));
        let mut prev = *root_mt;
        for &mt in entry_mts {
            push_uvar(out, zigzag_i64(mt.wrapping_sub(prev)));
            prev = mt;
        }
    }
}

fn read_mtimes_tail(r: &mut Reader<'_>, n_entries: usize) -> Result<(i64, Vec<i64>)> {
    let root_mt = unzigzag_i64(r.uvar()?);
    let n = r.check_count(n_entries as u64, 1, "manifest mtimes")?;
    let mut entry_mts = Vec::with_capacity(n);
    let mut prev = root_mt;
    for _ in 0..n {
        let cur = prev.wrapping_add(unzigzag_i64(r.uvar()?));
        entry_mts.push(cur);
        prev = cur;
    }
    Ok((root_mt, entry_mts))
}

impl Manifest {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 * 1024);
        out.extend_from_slice(&self.root_mode.to_le_bytes());
        out.extend_from_slice(&self.base_fp);
        out.extend_from_slice(&(self.chunks.len() as u32).to_le_bytes());
        for c in &self.chunks {
            out.extend_from_slice(&c.blake3);
            out.extend_from_slice(&c.len.to_le_bytes());
            out.extend_from_slice(&c.block_id.to_le_bytes());
            out.extend_from_slice(&c.block_off.to_le_bytes());
            out.push(c.xform);
        }
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for e in &self.entries {
            match &e.body {
                EntryBody::Dir => {
                    out.push(ENT_DIR);
                    out.extend_from_slice(&e.mode.to_le_bytes());
                    push_str(&mut out, &e.rel);
                }
                EntryBody::Symlink { target } => {
                    out.push(ENT_SYMLINK);
                    out.extend_from_slice(&e.mode.to_le_bytes());
                    push_str(&mut out, &e.rel);
                    push_str(&mut out, target);
                }
                EntryBody::FileChunks { size, blake3, chunk_ids } => {
                    out.push(ENT_FILE);
                    out.extend_from_slice(&e.mode.to_le_bytes());
                    push_str(&mut out, &e.rel);
                    out.push(FILE_CHUNKS);
                    out.extend_from_slice(&size.to_le_bytes());
                    out.extend_from_slice(blake3);
                    out.extend_from_slice(&(chunk_ids.len() as u32).to_le_bytes());
                    for &cid in chunk_ids {
                        out.extend_from_slice(&cid.to_le_bytes());
                    }
                }
                EntryBody::FileBaseCopy { size, blake3, base_rel } => {
                    out.push(ENT_FILE);
                    out.extend_from_slice(&e.mode.to_le_bytes());
                    push_str(&mut out, &e.rel);
                    out.push(FILE_BASE_COPY);
                    out.extend_from_slice(&size.to_le_bytes());
                    out.extend_from_slice(blake3);
                    push_str(&mut out, base_rel);
                }
                EntryBody::FileChunkDelta { size, blake3, base_rel, base_size, xform, delta_id } => {
                    out.push(ENT_FILE);
                    out.extend_from_slice(&e.mode.to_le_bytes());
                    push_str(&mut out, &e.rel);
                    out.push(FILE_CHUNK_DELTA);
                    out.extend_from_slice(&size.to_le_bytes());
                    out.extend_from_slice(blake3);
                    push_str(&mut out, base_rel);
                    out.extend_from_slice(&base_size.to_le_bytes());
                    out.push(*xform);
                    out.extend_from_slice(&delta_id.to_le_bytes());
                }
                EntryBody::FileCanonElf { size, blake3, chunk_ids, sideband_size, sideband_chunk_ids } => {
                    out.push(ENT_FILE);
                    out.extend_from_slice(&e.mode.to_le_bytes());
                    push_str(&mut out, &e.rel);
                    out.push(FILE_CANON_ELF);
                    out.extend_from_slice(&size.to_le_bytes());
                    out.extend_from_slice(blake3);
                    out.extend_from_slice(&(chunk_ids.len() as u32).to_le_bytes());
                    for &cid in chunk_ids {
                        out.extend_from_slice(&cid.to_le_bytes());
                    }
                    out.extend_from_slice(&sideband_size.to_le_bytes());
                    out.extend_from_slice(&(sideband_chunk_ids.len() as u32).to_le_bytes());
                    for &cid in sideband_chunk_ids {
                        out.extend_from_slice(&cid.to_le_bytes());
                    }
                }
            }
        }
        if !self.dicts.is_empty() {
            out.extend_from_slice(&(self.dicts.len() as u32).to_le_bytes());
            for d in &self.dicts {
                out.extend_from_slice(&(d.len() as u32).to_le_bytes());
                out.extend_from_slice(d);
            }
            out.extend_from_slice(&(self.block_dicts.len() as u32).to_le_bytes());
            out.extend_from_slice(&self.block_dicts);
        }
        if !self.block_prefixes.is_empty() {
            out.extend_from_slice(&(self.block_prefixes.len() as u32).to_le_bytes());
            for bp in &self.block_prefixes {
                out.extend_from_slice(&bp.entry_idx.to_le_bytes());
                out.extend_from_slice(&bp.pref_off.to_le_bytes());
                out.extend_from_slice(&bp.pref_len.to_le_bytes());
            }
        }
        push_mtimes_tail(&mut out, &self.mtimes);
        out
    }

    /// Compact columnar manifest encoding (`FLAG_COMPACT_META`):
    /// - Separates incompressible 32-byte chunk `blake3` hashes into a contiguous slab so Zstd sees
    ///   pure delta-varint columns for `len`, `block_id`, `block_off`, `xform`.
    /// - Delta-varint encodes `chunk_ids` (`0,1,2,...` -> run of `0x00` bytes).
    /// - RLE-encodes `block_prefixes` (stripes share identical `(entry_idx, pref_off, pref_len)`).
    /// - Embeds the block table `(raw_size, comp_size)` as two varint columns inside the compressed
    ///   manifest so the external uncompressed `n_blocks * 16 B` block table shrinks to 0 bytes!
    pub fn encode_compact(&self, block_sizes: &[(u64, u64)], short_chunk_hash: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 * 1024);
        out.extend_from_slice(&self.root_mode.to_le_bytes());
        out.extend_from_slice(&self.base_fp);

        // 1. Embedded columnar block table: raw_sizes + comp_sizes as varints
        push_uvar(&mut out, block_sizes.len() as u64);
        for &(r, _) in block_sizes {
            push_uvar(&mut out, r);
        }
        for &(_, c) in block_sizes {
            push_uvar(&mut out, c);
        }

        // 2. Columnar ChunkMeta: contiguous hashes slab (16B or 32B), then len, delta block_id, block_off, xform
        push_uvar(&mut out, self.chunks.len() as u64);
        if short_chunk_hash {
            for c in &self.chunks {
                out.extend_from_slice(&c.blake3[..16]);
            }
        } else {
            for c in &self.chunks {
                out.extend_from_slice(&c.blake3);
            }
        }
        for c in &self.chunks {
            push_uvar(&mut out, c.len as u64);
        }
        let mut prev_bid: i64 = -1;
        for c in &self.chunks {
            let cur = c.block_id as i64;
            push_uvar(&mut out, zigzag_i64(cur - (prev_bid + 1)));
            prev_bid = cur;
        }
        for c in &self.chunks {
            push_uvar(&mut out, c.block_off as u64);
        }
        for c in &self.chunks {
            out.push(c.xform);
        }

        // 3. Entries with delta-varint chunk_ids
        push_uvar(&mut out, self.entries.len() as u64);
        for e in &self.entries {
            match &e.body {
                EntryBody::Dir => {
                    out.push(ENT_DIR);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                }
                EntryBody::Symlink { target } => {
                    out.push(ENT_SYMLINK);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                    push_str(&mut out, target);
                }
                EntryBody::FileChunks { size, blake3, chunk_ids } => {
                    out.push(ENT_FILE);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                    out.push(FILE_CHUNKS);
                    push_uvar(&mut out, *size);
                    out.extend_from_slice(blake3);
                    push_delta_u32_vec(&mut out, chunk_ids);
                }
                EntryBody::FileBaseCopy { size, blake3, base_rel } => {
                    out.push(ENT_FILE);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                    out.push(FILE_BASE_COPY);
                    push_uvar(&mut out, *size);
                    out.extend_from_slice(blake3);
                    push_str(&mut out, base_rel);
                }
                EntryBody::FileChunkDelta { size, blake3, base_rel, base_size, xform, delta_id } => {
                    out.push(ENT_FILE);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                    out.push(FILE_CHUNK_DELTA);
                    push_uvar(&mut out, *size);
                    out.extend_from_slice(blake3);
                    push_str(&mut out, base_rel);
                    push_uvar(&mut out, *base_size);
                    out.push(*xform);
                    push_uvar(&mut out, *delta_id as u64);
                }
                EntryBody::FileCanonElf { size, blake3, chunk_ids, sideband_size, sideband_chunk_ids } => {
                    out.push(ENT_FILE);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                    out.push(FILE_CANON_ELF);
                    push_uvar(&mut out, *size);
                    out.extend_from_slice(blake3);
                    push_delta_u32_vec(&mut out, chunk_ids);
                    push_uvar(&mut out, *sideband_size);
                    push_delta_u32_vec(&mut out, sideband_chunk_ids);
                }
            }
        }

        // 4. Optional dicts
        if !self.dicts.is_empty() {
            push_uvar(&mut out, self.dicts.len() as u64);
            for d in &self.dicts {
                push_uvar(&mut out, d.len() as u64);
                out.extend_from_slice(d);
            }
            push_uvar(&mut out, self.block_dicts.len() as u64);
            out.extend_from_slice(&self.block_dicts);
        }

        // 5. Optional RLE + delta block_prefixes
        if !self.block_prefixes.is_empty() {
            // Group consecutive identical `(entry_idx, pref_off, pref_len)` into runs
            let mut runs: Vec<(u32, BlockPrefixRef)> = Vec::new();
            for &bp in &self.block_prefixes {
                if let Some((cnt, prev)) = runs.last_mut() {
                    if prev.entry_idx == bp.entry_idx && prev.pref_off == bp.pref_off && prev.pref_len == bp.pref_len {
                        *cnt += 1;
                        continue;
                    }
                }
                runs.push((1, bp));
            }
            push_uvar(&mut out, runs.len() as u64);
            let mut prev_off: i64 = 0;
            for (cnt, bp) in runs {
                push_uvar(&mut out, cnt as u64);
                let enc_ei = if bp.entry_idx == u32::MAX { 0u64 } else { (bp.entry_idx as u64) + 1 };
                push_uvar(&mut out, enc_ei);
                if bp.entry_idx != u32::MAX {
                    let cur = bp.pref_off as i64;
                    push_uvar(&mut out, zigzag_i64(cur - prev_off));
                    prev_off = cur;
                    push_uvar(&mut out, bp.pref_len as u64);
                }
            }
        }
        out
    }

    /// Compact Manifest v2 (`FLAG_COMPACT_META_V2`):
    /// - Omits derived `raw_sizes` (summed per block from chunks) and sequential `block_offs`
    /// - Byte-planes `comp_sizes` (`u32`) and chunk `lens` (`u32`)
    /// - Encodes `block_prefixes` via 4-mode predictive recurrence runs:
    ///   `0` = no prefix, `1` = static stripe, `2` = growing window (`pref_len += prev_raw`),
    ///   `3` = sliding window (`pref_off += prev_raw`) -> ~99.6% of prefix metadata vanishes!
    pub fn encode_compact_v2(&self, block_sizes: &[(u64, u64)], short_chunk_hash: bool) -> Vec<u8> {
        let nb = block_sizes.len();
        let nc = self.chunks.len();
        // Verify that sequential chunk packing reproduces every chunk's `block_off` and every block's `raw_size`
        let mut derived_raw = vec![0u64; nb];
        let mut boffs_sequential = true;
        for c in &self.chunks {
            let bi = c.block_id as usize;
            if bi >= nb || derived_raw[bi] != c.block_off as u64 {
                boffs_sequential = false;
                break;
            }
            derived_raw[bi] += c.len as u64;
        }
        let raw_exact = boffs_sequential
            && derived_raw.iter().zip(block_sizes.iter()).all(|(&dr, &(rs, _))| dr == rs);
        let comp_fits_u32 = block_sizes.iter().all(|&(_, cs)| cs <= u32::MAX as u64);

        let mut out = Vec::with_capacity(64 * 1024);
        out.extend_from_slice(&self.root_mode.to_le_bytes());
        out.extend_from_slice(&self.base_fp);
        let sub_flags = (u8::from(raw_exact)) | (u8::from(comp_fits_u32) << 1);
        out.push(sub_flags);

        // 1. Embedded block table (`comp_sizes` byte-planed u32 if fits, else uvar; `raw_sizes` only if !raw_exact)
        push_uvar(&mut out, nb as u64);
        if !raw_exact {
            for &(r, _) in block_sizes {
                push_uvar(&mut out, r);
            }
        }
        if comp_fits_u32 {
            let base = out.len();
            out.resize(base + nb * 4, 0);
            for (i, &(_, cs)) in block_sizes.iter().enumerate() {
                let b = (cs as u32).to_le_bytes();
                out[base + i] = b[0];
                out[base + nb + i] = b[1];
                out[base + 2 * nb + i] = b[2];
                out[base + 3 * nb + i] = b[3];
            }
        } else {
            for &(_, cs) in block_sizes {
                push_uvar(&mut out, cs);
            }
        }

        // 2. Columnar ChunkMeta: contiguous hash slab, byte-planed `lens`, delta `block_id`, optional `block_off`, `xform`
        push_uvar(&mut out, nc as u64);
        if short_chunk_hash {
            for c in &self.chunks {
                out.extend_from_slice(&c.blake3[..16]);
            }
        } else {
            for c in &self.chunks {
                out.extend_from_slice(&c.blake3);
            }
        }
        {
            let base = out.len();
            out.resize(base + nc * 4, 0);
            for (i, c) in self.chunks.iter().enumerate() {
                let b = c.len.to_le_bytes();
                out[base + i] = b[0];
                out[base + nc + i] = b[1];
                out[base + 2 * nc + i] = b[2];
                out[base + 3 * nc + i] = b[3];
            }
        }
        let mut prev_bid: i64 = -1;
        for c in &self.chunks {
            let cur = c.block_id as i64;
            push_uvar(&mut out, zigzag_i64(cur - (prev_bid + 1)));
            prev_bid = cur;
        }
        if !raw_exact {
            for c in &self.chunks {
                push_uvar(&mut out, c.block_off as u64);
            }
        }
        for c in &self.chunks {
            out.push(c.xform);
        }

        // 3. Entries with delta-varint chunk_ids
        push_uvar(&mut out, self.entries.len() as u64);
        for e in &self.entries {
            match &e.body {
                EntryBody::Dir => {
                    out.push(ENT_DIR);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                }
                EntryBody::Symlink { target } => {
                    out.push(ENT_SYMLINK);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                    push_str(&mut out, target);
                }
                EntryBody::FileChunks { size, blake3, chunk_ids } => {
                    out.push(ENT_FILE);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                    out.push(FILE_CHUNKS);
                    push_uvar(&mut out, *size);
                    out.extend_from_slice(blake3);
                    push_delta_u32_vec(&mut out, chunk_ids);
                }
                EntryBody::FileBaseCopy { size, blake3, base_rel } => {
                    out.push(ENT_FILE);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                    out.push(FILE_BASE_COPY);
                    push_uvar(&mut out, *size);
                    out.extend_from_slice(blake3);
                    push_str(&mut out, base_rel);
                }
                EntryBody::FileChunkDelta { size, blake3, base_rel, base_size, xform, delta_id } => {
                    out.push(ENT_FILE);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                    out.push(FILE_CHUNK_DELTA);
                    push_uvar(&mut out, *size);
                    out.extend_from_slice(blake3);
                    push_str(&mut out, base_rel);
                    push_uvar(&mut out, *base_size);
                    out.push(*xform);
                    push_uvar(&mut out, *delta_id as u64);
                }
                EntryBody::FileCanonElf { size, blake3, chunk_ids, sideband_size, sideband_chunk_ids } => {
                    out.push(ENT_FILE);
                    push_uvar(&mut out, e.mode as u64);
                    push_str(&mut out, &e.rel);
                    out.push(FILE_CANON_ELF);
                    push_uvar(&mut out, *size);
                    out.extend_from_slice(blake3);
                    push_delta_u32_vec(&mut out, chunk_ids);
                    push_uvar(&mut out, *sideband_size);
                    push_delta_u32_vec(&mut out, sideband_chunk_ids);
                }
            }
        }

        // 4. Optional dicts + block_dicts
        if !self.dicts.is_empty() {
            push_uvar(&mut out, self.dicts.len() as u64);
            for d in &self.dicts {
                push_uvar(&mut out, d.len() as u64);
                out.extend_from_slice(d);
            }
            push_uvar(&mut out, self.block_dicts.len() as u64);
            out.extend_from_slice(&self.block_dicts);
        }

        // 5. Optional predictive recurrence `block_prefixes` runs!
        if !self.block_prefixes.is_empty() {
            let mut runs: Vec<(usize, u8, BlockPrefixRef)> = Vec::new();
            let mut i = 0usize;
            while i < self.block_prefixes.len() {
                let bp = self.block_prefixes[i];
                if bp.entry_idx == u32::MAX {
                    let mut j = i + 1;
                    while j < self.block_prefixes.len() && self.block_prefixes[j].entry_idx == u32::MAX {
                        j += 1;
                    }
                    runs.push((j - i, 0, bp));
                    i = j;
                } else {
                    // Mode 2: growing prefix (`pref_off` fixed, `pref_len += raw_size[j-1]`)
                    let mut j2 = i + 1;
                    let mut cur_pl = bp.pref_len as u64;
                    while j2 < self.block_prefixes.len() {
                        let nxt = self.block_prefixes[j2];
                        let want = cur_pl.saturating_add(block_sizes[j2 - 1].0);
                        if nxt.entry_idx == bp.entry_idx && nxt.pref_off == bp.pref_off && nxt.pref_len as u64 == want {
                            cur_pl = want;
                            j2 += 1;
                        } else {
                            break;
                        }
                    }
                    // Mode 3: sliding window (`pref_len` fixed, `pref_off += raw_size[j-1]`)
                    let mut j3 = i + 1;
                    let mut cur_po = bp.pref_off;
                    while j3 < self.block_prefixes.len() {
                        let nxt = self.block_prefixes[j3];
                        let want = cur_po.saturating_add(block_sizes[j3 - 1].0);
                        if nxt.entry_idx == bp.entry_idx && nxt.pref_len == bp.pref_len && nxt.pref_off == want {
                            cur_po = want;
                            j3 += 1;
                        } else {
                            break;
                        }
                    }
                    // Mode 1: static stripe (identical `(entry_idx, pref_off, pref_len)`)
                    let mut j1 = i + 1;
                    while j1 < self.block_prefixes.len() {
                        let nxt = self.block_prefixes[j1];
                        if nxt.entry_idx == bp.entry_idx && nxt.pref_off == bp.pref_off && nxt.pref_len == bp.pref_len {
                            j1 += 1;
                        } else {
                            break;
                        }
                    }
                    let (cnt, mode) = if j2 >= j3 && j2 >= j1 {
                        (j2 - i, 2u8)
                    } else if j3 >= j1 {
                        (j3 - i, 3u8)
                    } else {
                        (j1 - i, 1u8)
                    };
                    runs.push((cnt, mode, bp));
                    i += cnt;
                }
            }
            push_uvar(&mut out, runs.len() as u64);
            for (cnt, mode, bp) in runs {
                push_uvar(&mut out, ((cnt as u64) << 2) | (mode as u64));
                if mode != 0 {
                    push_uvar(&mut out, bp.entry_idx as u64);
                    push_uvar(&mut out, bp.pref_off);
                    push_uvar(&mut out, bp.pref_len as u64);
                }
            }
        }
        push_mtimes_tail(&mut out, &self.mtimes);
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_compact_v2(
        data: &[u8],
        n_blocks: u32,
        n_deltas: u32,
        is_delta: bool,
        has_dicts: bool,
        has_stripe_prefix: bool,
        short_chunk_hash: bool,
        has_mtime: bool,
    ) -> Result<(Self, Vec<(u64, u64)>)> {
        let mut r = Reader::new(data);
        let root_mode = r.u32()?;
        let base_fp = r.hash32()?;
        let sub_flags = r.u8()?;
        let raw_exact = (sub_flags & 1) != 0;
        let comp_u32 = (sub_flags & 2) != 0;

        // 1. Embedded block table
        let nb = r.uvar_count(if comp_u32 { 4 } else { 1 }, "compact v2 block table")?;
        if nb != n_blocks as usize {
            bail!("compact v2 block table count {nb} != n_blocks {n_blocks}");
        }
        let mut raw_sizes = vec![0u64; nb];
        if !raw_exact {
            for rs in &mut raw_sizes {
                *rs = r.uvar()?;
            }
        }
        let mut comp_sizes = Vec::with_capacity(nb);
        if comp_u32 {
            let bp = r.take(nb.checked_mul(4).ok_or_else(|| anyhow::anyhow!("block table overflow"))?)?;
            for i in 0..nb {
                comp_sizes.push(u32::from_le_bytes([bp[i], bp[nb + i], bp[2 * nb + i], bp[3 * nb + i]]) as u64);
            }
        } else {
            for _ in 0..nb {
                comp_sizes.push(r.uvar()?);
            }
        }

        // 2. Columnar ChunkMeta (each chunk needs >= 16/32B hash + 4B len + 1B bid + 1B xform!)
        let min_ch_b = if short_chunk_hash { 22 } else { 38 };
        let n_chunks = r.uvar_count(min_ch_b, "compact v2 chunks")?;
        let mut hashes = Vec::with_capacity(n_chunks);
        if short_chunk_hash {
            for _ in 0..n_chunks {
                let mut h = [0u8; 32];
                h[..16].copy_from_slice(r.take(16)?);
                hashes.push(h);
            }
        } else {
            for _ in 0..n_chunks {
                hashes.push(r.hash32()?);
            }
        }
        let mut lens = Vec::with_capacity(n_chunks);
        {
            let bp = r.take(n_chunks.checked_mul(4).ok_or_else(|| anyhow::anyhow!("chunk len overflow"))?)?;
            for i in 0..n_chunks {
                lens.push(u32::from_le_bytes([bp[i], bp[n_chunks + i], bp[2 * n_chunks + i], bp[3 * n_chunks + i]]));
            }
        }
        let mut bids = Vec::with_capacity(n_chunks);
        let mut prev_bid: i64 = -1;
        for _ in 0..n_chunks {
            let cur = prev_bid.wrapping_add(1).wrapping_add(unzigzag_i64(r.uvar()?));
            if cur < 0 || (cur as u32) >= n_blocks {
                bail!("compact v2 chunk references invalid block {cur}");
            }
            bids.push(cur as u32);
            prev_bid = cur;
        }
        let mut boffs = Vec::with_capacity(n_chunks);
        if raw_exact {
            for i in 0..n_chunks {
                let bi = bids[i] as usize;
                boffs.push(raw_sizes[bi] as u32);
                raw_sizes[bi] = raw_sizes[bi].saturating_add(lens[i] as u64);
            }
        } else {
            for _ in 0..n_chunks {
                boffs.push(r.uvar()? as u32);
            }
        }
        let xfs = r.take(n_chunks)?;
        let mut chunks = Vec::with_capacity(n_chunks);
        for i in 0..n_chunks {
            validate_chunk_xform(xfs[i])?;
            chunks.push(ChunkMeta {
                blake3: hashes[i],
                len: lens[i],
                block_id: bids[i],
                block_off: boffs[i],
                xform: xfs[i],
            });
        }
        let block_sizes: Vec<(u64, u64)> = raw_sizes.into_iter().zip(comp_sizes).collect();

        // 3. Entries (each entry requires at least 6 bytes: kind + mode + 4B rel len)
        let n_entries = r.uvar_count(6, "compact v2 entries")?;
        let mut entries = Vec::with_capacity(n_entries);
        for _ in 0..n_entries {
            let kind = r.u8()?;
            let mode = r.uvar()? as u32;
            let rel = r.string()?;
            validate_rel_path(&rel)?;
            let body = match kind {
                ENT_DIR => EntryBody::Dir,
                ENT_SYMLINK => EntryBody::Symlink { target: r.string()? },
                ENT_FILE => {
                    let fkind = r.u8()?;
                    let size = r.uvar()?;
                    let blake3 = r.hash32()?;
                    match fkind {
                        FILE_CHUNKS => {
                            let chunk_ids = read_delta_u32_vec(&mut r, chunks.len())?;
                            EntryBody::FileChunks { size, blake3, chunk_ids }
                        }
                        FILE_BASE_COPY => {
                            if !is_delta {
                                bail!("base copy in non-delta archive");
                            }
                            let base_rel = r.string()?;
                            validate_rel_path(&base_rel)?;
                            EntryBody::FileBaseCopy { size, blake3, base_rel }
                        }
                        FILE_CHUNK_DELTA => {
                            if !is_delta {
                                bail!("chunk delta in non-delta archive");
                            }
                            let base_rel = r.string()?;
                            validate_rel_path(&base_rel)?;
                            let base_size = r.uvar()?;
                            let xform = r.u8()?;
                            validate_delta_xform(xform)?;
                            let delta_id = r.uvar()? as u32;
                            if delta_id >= n_deltas {
                                bail!("invalid delta id {delta_id}");
                            }
                            EntryBody::FileChunkDelta { size, blake3, base_rel, base_size, xform, delta_id }
                        }
                        FILE_CANON_ELF => {
                            let chunk_ids = read_delta_u32_vec(&mut r, chunks.len())?;
                            let sideband_size = r.uvar()?;
                            let sideband_chunk_ids = read_delta_u32_vec(&mut r, chunks.len())?;
                            EntryBody::FileCanonElf { size, blake3, chunk_ids, sideband_size, sideband_chunk_ids }
                        }
                        other => bail!("unknown file storage kind {other}"),
                    }
                }
                other => bail!("unknown entry kind {other}"),
            };
            entries.push(ManifestEntry { rel, mode, body });
        }

        // 4. Optional dicts
        let mut dicts = Vec::new();
        let mut block_dicts = Vec::new();
        if has_dicts {
            let nd = r.uvar_count(1, "compact v2 dicts")?;
            dicts.reserve(nd);
            for _ in 0..nd {
                let dlen = r.uvar_count(1, "compact v2 dict bytes")?;
                dicts.push(r.take(dlen)?.to_vec());
            }
            let nbd = r.uvar_count(1, "compact v2 block_dicts")?;
            if nbd != n_blocks as usize {
                bail!("block_dicts length {nbd} != n_blocks {n_blocks}");
            }
            block_dicts = r.take(nbd)?.to_vec();
            for &did in &block_dicts {
                if did as usize > dicts.len() {
                    bail!("invalid dict id {did}");
                }
            }
        }

        // 5. Optional predictive recurrence `block_prefixes`
        let mut block_prefixes = Vec::new();
        if has_stripe_prefix {
            let n_runs = r.uvar_count(1, "compact v2 prefix runs")?;
            block_prefixes.reserve(nb);
            for _ in 0..n_runs {
                let hdr_v = r.uvar()?;
                let mode = (hdr_v & 3) as u8;
                let cnt = (hdr_v >> 2) as usize;
                if block_prefixes.len().saturating_add(cnt) > nb {
                    bail!("compact v2 block_prefixes run overflow");
                }
                if mode == 0 {
                    let bp = BlockPrefixRef { entry_idx: u32::MAX, pref_off: 0, pref_len: 0 };
                    for _ in 0..cnt {
                        block_prefixes.push(bp);
                    }
                } else {
                    let ei = r.uvar()? as u32;
                    if (ei as usize) >= entries.len() {
                        bail!("invalid compact v2 block prefix entry_idx {ei}");
                    }
                    let mut po = r.uvar()?;
                    let mut pl = r.uvar()? as u32;
                    for k in 0..cnt {
                        if k > 0 {
                            let prev_bi = block_prefixes.len() - 1;
                            let prev_raw = block_sizes[prev_bi].0;
                            if mode == 2 {
                                pl = pl.saturating_add(prev_raw as u32);
                            } else if mode == 3 {
                                po = po.saturating_add(prev_raw);
                            }
                        }
                        block_prefixes.push(BlockPrefixRef { entry_idx: ei, pref_off: po, pref_len: pl });
                    }
                }
            }
            if block_prefixes.len() != nb {
                bail!("compact v2 block_prefixes count {} != n_blocks {nb}", block_prefixes.len());
            }
        }
        let mtimes = if has_mtime {
            Some(read_mtimes_tail(&mut r, entries.len())?)
        } else {
            None
        };

        Ok((
            Self { root_mode, base_fp, dicts, block_dicts, block_prefixes, mtimes, chunks, entries },
            block_sizes,
        ))
    }

    pub fn decode_compact(
        data: &[u8],
        n_blocks: u32,
        n_deltas: u32,
        is_delta: bool,
        has_dicts: bool,
        has_stripe_prefix: bool,
        short_chunk_hash: bool,
    ) -> Result<(Self, Vec<(u64, u64)>)> {
        let mut r = Reader::new(data);
        let root_mode = r.u32()?;
        let base_fp = r.hash32()?;

        // 1. Embedded block table
        let nb = r.uvar_count(2, "compact block table")?;
        if nb != n_blocks as usize {
            bail!("compact block table count {nb} != n_blocks {n_blocks}");
        }
        let mut raw_sizes = Vec::with_capacity(nb);
        for _ in 0..nb {
            raw_sizes.push(r.uvar()?);
        }
        let mut block_sizes = Vec::with_capacity(nb);
        for rsz in raw_sizes {
            let csz = r.uvar()?;
            block_sizes.push((rsz, csz));
        }

        // 2. Columnar ChunkMeta
        let min_ch_b = if short_chunk_hash { 20 } else { 36 };
        let n_chunks = r.uvar_count(min_ch_b, "compact chunks")?;
        let mut hashes = Vec::with_capacity(n_chunks);
        if short_chunk_hash {
            for _ in 0..n_chunks {
                let mut h = [0u8; 32];
                h[..16].copy_from_slice(r.take(16)?);
                hashes.push(h);
            }
        } else {
            for _ in 0..n_chunks {
                hashes.push(r.hash32()?);
            }
        }
        let mut lens = Vec::with_capacity(n_chunks);
        for _ in 0..n_chunks {
            lens.push(r.uvar()? as u32);
        }
        let mut bids = Vec::with_capacity(n_chunks);
        let mut prev_bid: i64 = -1;
        for _ in 0..n_chunks {
            let cur = prev_bid.wrapping_add(1).wrapping_add(unzigzag_i64(r.uvar()?));
            if cur < 0 || (cur as u32) >= n_blocks {
                bail!("compact chunk references invalid block {cur}");
            }
            bids.push(cur as u32);
            prev_bid = cur;
        }
        let mut boffs = Vec::with_capacity(n_chunks);
        for _ in 0..n_chunks {
            boffs.push(r.uvar()? as u32);
        }
        let xfs = r.take(n_chunks)?;
        let mut chunks = Vec::with_capacity(n_chunks);
        for i in 0..n_chunks {
            validate_chunk_xform(xfs[i])?;
            chunks.push(ChunkMeta {
                blake3: hashes[i],
                len: lens[i],
                block_id: bids[i],
                block_off: boffs[i],
                xform: xfs[i],
            });
        }

        // 3. Entries
        let n_entries = r.uvar_count(6, "compact entries")?;
        let mut entries = Vec::with_capacity(n_entries);
        for _ in 0..n_entries {
            let kind = r.u8()?;
            let mode = r.uvar()? as u32;
            let rel = r.string()?;
            validate_rel_path(&rel)?;
            let body = match kind {
                ENT_DIR => EntryBody::Dir,
                ENT_SYMLINK => EntryBody::Symlink { target: r.string()? },
                ENT_FILE => {
                    let fkind = r.u8()?;
                    let size = r.uvar()?;
                    let blake3 = r.hash32()?;
                    match fkind {
                        FILE_CHUNKS => {
                            let chunk_ids = read_delta_u32_vec(&mut r, chunks.len())?;
                            EntryBody::FileChunks { size, blake3, chunk_ids }
                        }
                        FILE_BASE_COPY => {
                            if !is_delta {
                                bail!("base copy in non-delta archive");
                            }
                            let base_rel = r.string()?;
                            validate_rel_path(&base_rel)?;
                            EntryBody::FileBaseCopy { size, blake3, base_rel }
                        }
                        FILE_CHUNK_DELTA => {
                            if !is_delta {
                                bail!("chunk delta in non-delta archive");
                            }
                            let base_rel = r.string()?;
                            validate_rel_path(&base_rel)?;
                            let base_size = r.uvar()?;
                            let xform = r.u8()?;
                            validate_delta_xform(xform)?;
                            let delta_id = r.uvar()? as u32;
                            if delta_id >= n_deltas {
                                bail!("invalid delta id {delta_id}");
                            }
                            EntryBody::FileChunkDelta { size, blake3, base_rel, base_size, xform, delta_id }
                        }
                        FILE_CANON_ELF => {
                            let chunk_ids = read_delta_u32_vec(&mut r, chunks.len())?;
                            let sideband_size = r.uvar()?;
                            let sideband_chunk_ids = read_delta_u32_vec(&mut r, chunks.len())?;
                            EntryBody::FileCanonElf { size, blake3, chunk_ids, sideband_size, sideband_chunk_ids }
                        }
                        other => bail!("unknown file storage kind {other}"),
                    }
                }
                other => bail!("unknown entry kind {other}"),
            };
            entries.push(ManifestEntry { rel, mode, body });
        }

        // 4. Optional dicts
        let mut dicts = Vec::new();
        let mut block_dicts = Vec::new();
        if has_dicts {
            let nd = r.uvar_count(1, "compact dicts")?;
            dicts.reserve(nd);
            for _ in 0..nd {
                let dlen = r.uvar_count(1, "compact dict bytes")?;
                dicts.push(r.take(dlen)?.to_vec());
            }
            let nbd = r.uvar_count(1, "compact block_dicts")?;
            if nbd != n_blocks as usize {
                bail!("block_dicts length {nbd} != n_blocks {n_blocks}");
            }
            block_dicts = r.take(nbd)?.to_vec();
            for &did in &block_dicts {
                if did as usize > dicts.len() {
                    bail!("invalid dict id {did}");
                }
            }
        }

        // 5. Optional RLE block_prefixes
        let mut block_prefixes = Vec::new();
        if has_stripe_prefix {
            let n_runs = r.uvar_count(2, "compact prefix runs")?;
            block_prefixes.reserve(n_blocks as usize);
            let mut prev_off: i64 = 0;
            for _ in 0..n_runs {
                let cnt = r.uvar()? as usize;
                let enc_ei = r.uvar()?;
                let bp = if enc_ei == 0 {
                    BlockPrefixRef { entry_idx: u32::MAX, pref_off: 0, pref_len: 0 }
                } else {
                    let ei = (enc_ei - 1) as u32;
                    if (ei as usize) >= entries.len() {
                        bail!("invalid compact block prefix entry_idx {ei}");
                    }
                    let cur = prev_off.wrapping_add(unzigzag_i64(r.uvar()?));
                    if cur < 0 {
                        bail!("negative compact block prefix offset");
                    }
                    prev_off = cur;
                    let plen = r.uvar()? as u32;
                    BlockPrefixRef { entry_idx: ei, pref_off: cur as u64, pref_len: plen }
                };
                if block_prefixes.len().saturating_add(cnt) > n_blocks as usize {
                    bail!("compact block_prefixes run overflow");
                }
                for _ in 0..cnt {
                    block_prefixes.push(bp);
                }
            }
            if block_prefixes.len() != n_blocks as usize {
                bail!("compact block_prefixes count {} != n_blocks {n_blocks}", block_prefixes.len());
            }
        }

        Ok((
            Self { root_mode, base_fp, dicts, block_dicts, block_prefixes, mtimes: None, chunks, entries },
            block_sizes,
        ))
    }

    pub fn decode(
        data: &[u8],
        n_blocks: u32,
        n_deltas: u32,
        is_delta: bool,
        has_dicts: bool,
        has_stripe_prefix: bool,
    ) -> Result<Self> {
        Self::decode_with_mtime(data, n_blocks, n_deltas, is_delta, has_dicts, has_stripe_prefix, false)
    }

    pub fn decode_with_mtime(
        data: &[u8],
        n_blocks: u32,
        n_deltas: u32,
        is_delta: bool,
        has_dicts: bool,
        has_stripe_prefix: bool,
        has_mtime: bool,
    ) -> Result<Self> {
        let mut r = Reader::new(data);
        let root_mode = r.u32()?;
        let base_fp = r.hash32()?;
        let n_chunks = r.u32_count(45, "manifest chunks")?;
        let mut chunks = Vec::with_capacity(n_chunks);
        for _ in 0..n_chunks {
            let blake3 = r.hash32()?;
            let len = r.u32()?;
            let block_id = r.u32()?;
            let block_off = r.u32()?;
            let xform = r.u8()?;
            validate_chunk_xform(xform)?;
            if block_id >= n_blocks {
                bail!("chunk references invalid block {block_id}");
            }
            chunks.push(ChunkMeta { blake3, len, block_id, block_off, xform });
        }
        let n_entries = r.u32_count(9, "manifest entries")?;
        let mut entries = Vec::with_capacity(n_entries);
        for _ in 0..n_entries {
            let kind = r.u8()?;
            let mode = r.u32()?;
            let rel = r.string()?;
            validate_rel_path(&rel)?;
            let body = match kind {
                ENT_DIR => EntryBody::Dir,
                ENT_SYMLINK => EntryBody::Symlink { target: r.string()? },
                ENT_FILE => {
                    let fkind = r.u8()?;
                    let size = r.u64()?;
                    let blake3 = r.hash32()?;
                    match fkind {
                        FILE_CHUNKS => {
                            let nc = r.u32_count(4, "file chunk_ids")?;
                            let mut chunk_ids = Vec::with_capacity(nc);
                            for _ in 0..nc {
                                let cid = r.u32()?;
                                if (cid as usize) >= chunks.len() {
                                    bail!("invalid chunk id {cid}");
                                }
                                chunk_ids.push(cid);
                            }
                            EntryBody::FileChunks { size, blake3, chunk_ids }
                        }
                        FILE_BASE_COPY => {
                            if !is_delta {
                                bail!("base copy in non-delta archive");
                            }
                            let base_rel = r.string()?;
                            validate_rel_path(&base_rel)?;
                            EntryBody::FileBaseCopy { size, blake3, base_rel }
                        }
                        FILE_CHUNK_DELTA => {
                            if !is_delta {
                                bail!("chunk delta in non-delta archive");
                            }
                            let base_rel = r.string()?;
                            validate_rel_path(&base_rel)?;
                            let base_size = r.u64()?;
                            let xform = r.u8()?;
                            validate_delta_xform(xform)?;
                            let delta_id = r.u32()?;
                            if delta_id >= n_deltas {
                                bail!("invalid delta id {delta_id}");
                            }
                            EntryBody::FileChunkDelta { size, blake3, base_rel, base_size, xform, delta_id }
                        }
                        FILE_CANON_ELF => {
                            let nc = r.u32_count(4, "canon chunk_ids")?;
                            let mut chunk_ids = Vec::with_capacity(nc);
                            for _ in 0..nc {
                                let cid = r.u32()?;
                                if (cid as usize) >= chunks.len() {
                                    bail!("invalid canon chunk id {cid}");
                                }
                                chunk_ids.push(cid);
                            }
                            let sideband_size = r.u64()?;
                            let nsb = r.u32_count(4, "sideband chunk_ids")?;
                            let mut sideband_chunk_ids = Vec::with_capacity(nsb);
                            for _ in 0..nsb {
                                let cid = r.u32()?;
                                if (cid as usize) >= chunks.len() {
                                    bail!("invalid sideband chunk id {cid}");
                                }
                                sideband_chunk_ids.push(cid);
                            }
                            EntryBody::FileCanonElf { size, blake3, chunk_ids, sideband_size, sideband_chunk_ids }
                        }
                        other => bail!("unknown file storage kind {other}"),
                    }
                }
                other => bail!("unknown entry kind {other}"),
            };
            entries.push(ManifestEntry { rel, mode, body });
        }
        let mut dicts = Vec::new();
        let mut block_dicts = Vec::new();
        if has_dicts {
            let nd = r.u32_count(4, "manifest dicts")?;
            dicts.reserve(nd);
            for _ in 0..nd {
                let dlen = r.u32_count(1, "manifest dict bytes")?;
                dicts.push(r.take(dlen)?.to_vec());
            }
            let nbd = r.u32_count(1, "manifest block_dicts")?;
            if nbd != n_blocks as usize {
                bail!("block_dicts length {nbd} != n_blocks {n_blocks}");
            }
            block_dicts = r.take(nbd)?.to_vec();
            for &did in &block_dicts {
                if did as usize > dicts.len() {
                    bail!("invalid dict id {did}");
                }
            }
        }
        let mut block_prefixes = Vec::new();
        if has_stripe_prefix {
            let nbp = r.u32_count(16, "manifest block_prefixes")?;
            if nbp != n_blocks as usize {
                bail!("block_prefixes length {nbp} != n_blocks {n_blocks}");
            }
            block_prefixes.reserve(nbp);
            for _ in 0..nbp {
                let entry_idx = r.u32()?;
                let pref_off = r.u64()?;
                let pref_len = r.u32()?;
                if entry_idx != u32::MAX && (entry_idx as usize) >= entries.len() {
                    bail!("invalid block prefix entry_idx {entry_idx}");
                }
                block_prefixes.push(BlockPrefixRef { entry_idx, pref_off, pref_len });
            }
        }
        let mtimes = if has_mtime {
            Some(read_mtimes_tail(&mut r, entries.len())?)
        } else {
            None
        };
        Ok(Self { root_mode, base_fp, dicts, block_dicts, block_prefixes, mtimes, chunks, entries })
    }
}

pub fn encode_delta_table(deltas: &[DeltaEntry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(deltas.len() * 32 + 16);
    for d in deltas {
        out.extend_from_slice(&d.n_chunks.to_le_bytes());
        out.extend_from_slice(&d.payload_len.to_le_bytes());
        for (&rw, &cp) in d.chunk_raw.iter().zip(&d.chunk_comp) {
            out.extend_from_slice(&rw.to_le_bytes());
            out.extend_from_slice(&cp.to_le_bytes());
        }
    }
    out
}

pub fn decode_delta_table(data: &[u8], n_deltas: u32, mut data_off: u64) -> Result<Vec<DeltaEntry>> {
    let mut r = Reader::new(data);
    let nd = r.check_count(n_deltas as u64, 12, "delta table")?;
    let mut out = Vec::with_capacity(nd);
    for _ in 0..nd {
        let n_chunks = r.u32()?;
        let payload_len = r.u64()?;
        let nc = r.check_count(n_chunks as u64, 8, "delta chunks")?;
        let mut chunk_raw = Vec::with_capacity(nc);
        let mut chunk_comp = Vec::with_capacity(nc);
        let mut sum = 0u64;
        for _ in 0..nc {
            chunk_raw.push(r.u32()?);
            let cp = r.u32()?;
            sum = sum.saturating_add(cp as u64);
            chunk_comp.push(cp);
        }
        if sum != payload_len {
            bail!("delta table chunk sum mismatch");
        }
        out.push(DeltaEntry { n_chunks, payload_len, file_off: data_off, chunk_raw, chunk_comp });
        data_off = data_off.saturating_add(payload_len);
    }
    Ok(out)
}

/// Standard 7-Zip/XZ bijective x86 CALL(E8)/JMP(E9) BCJ filter.
pub fn x86_bcj_code(buf: &mut [u8], encoding: bool) {
    if buf.len() < 5 {
        return;
    }
    const ALLOWED: [bool; 8] = [true, true, true, false, true, false, false, false];
    const BIT_NUM: [usize; 8] = [0, 1, 2, 2, 3, 3, 3, 3];
    let mut mask = 0usize;
    let mut pos = 0usize;
    let mut prev_pos = usize::MAX;
    let limit = buf.len() - 5;
    while pos <= limit {
        if (buf[pos] & 0xfe) != 0xe8 {
            pos += 1;
            continue;
        }
        let diff = pos.wrapping_sub(prev_pos);
        prev_pos = pos;
        if diff > 3 {
            mask = 0;
        } else {
            mask = (mask << (diff - 1)) & 7;
            if mask != 0 {
                let b = buf[pos + 4 - BIT_NUM[mask]];
                if !ALLOWED[mask] || b == 0x00 || b == 0xff {
                    mask = (mask << 1) | 1;
                    pos += 1;
                    continue;
                }
            }
        }
        if buf[pos + 4] == 0x00 || buf[pos + 4] == 0xff {
            let mut v = u32::from_le_bytes(buf[pos + 1..pos + 5].try_into().unwrap());
            let mut dst;
            loop {
                dst = if encoding {
                    v.wrapping_add((pos + 5) as u32)
                } else {
                    v.wrapping_sub((pos + 5) as u32)
                };
                if mask == 0 {
                    break;
                }
                let sh = 24 - BIT_NUM[mask] * 8;
                let ms = (dst >> sh) as u8;
                if ms != 0x00 && ms != 0xff {
                    break;
                }
                v = dst ^ ((1u32 << (32 - BIT_NUM[mask] * 8)) - 1);
            }
            dst &= 0x01ff_ffff;
            dst |= 0u32.wrapping_sub(dst & 0x0100_0000);
            buf[pos + 1..pos + 5].copy_from_slice(&dst.to_le_bytes());
            pos += 5;
            mask = 0;
        } else {
            mask = (mask << 1) | 1;
            pos += 1;
        }
    }
}
