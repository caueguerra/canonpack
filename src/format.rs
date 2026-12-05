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
            bail!("unsupported CPX5 version {version}");
        }
        Ok(Self {
            version,
            flags: u32::from_le_bytes(b[8..12].try_into()?),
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
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.b.len() {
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
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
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
        out
    }

    pub fn decode(
        data: &[u8],
        n_blocks: u32,
        n_deltas: u32,
        is_delta: bool,
        has_dicts: bool,
        has_stripe_prefix: bool,
    ) -> Result<Self> {
        let mut r = Reader::new(data);
        let root_mode = r.u32()?;
        let base_fp = r.hash32()?;
        let n_chunks = r.u32()? as usize;
        let mut chunks = Vec::with_capacity(n_chunks);
        for _ in 0..n_chunks {
            let blake3 = r.hash32()?;
            let len = r.u32()?;
            let block_id = r.u32()?;
            let block_off = r.u32()?;
            let xform = r.u8()?;
            if block_id >= n_blocks {
                bail!("chunk references invalid block {block_id}");
            }
            chunks.push(ChunkMeta { blake3, len, block_id, block_off, xform });
        }
        let n_entries = r.u32()? as usize;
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
                            let nc = r.u32()? as usize;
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
                            let delta_id = r.u32()?;
                            if delta_id >= n_deltas {
                                bail!("invalid delta id {delta_id}");
                            }
                            EntryBody::FileChunkDelta { size, blake3, base_rel, base_size, xform, delta_id }
                        }
                        FILE_CANON_ELF => {
                            let nc = r.u32()? as usize;
                            let mut chunk_ids = Vec::with_capacity(nc);
                            for _ in 0..nc {
                                let cid = r.u32()?;
                                if (cid as usize) >= chunks.len() {
                                    bail!("invalid canon chunk id {cid}");
                                }
                                chunk_ids.push(cid);
                            }
                            let sideband_size = r.u64()?;
                            let nsb = r.u32()? as usize;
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
            let nd = r.u32()? as usize;
            dicts.reserve(nd);
            for _ in 0..nd {
                let dlen = r.u32()? as usize;
                dicts.push(r.take(dlen)?.to_vec());
            }
            let nbd = r.u32()? as usize;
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
            let nbp = r.u32()? as usize;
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
        Ok(Self { root_mode, base_fp, dicts, block_dicts, block_prefixes, chunks, entries })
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
    let mut out = Vec::with_capacity(n_deltas as usize);
    for _ in 0..n_deltas {
        let n_chunks = r.u32()?;
        let payload_len = r.u64()?;
        let mut chunk_raw = Vec::with_capacity(n_chunks as usize);
        let mut chunk_comp = Vec::with_capacity(n_chunks as usize);
        let mut sum = 0u64;
        for _ in 0..n_chunks {
            chunk_raw.push(r.u32()?);
            let cp = r.u32()?;
            sum += cp as u64;
            chunk_comp.push(cp);
        }
        if sum != payload_len {
            bail!("delta table chunk sum mismatch");
        }
        out.push(DeltaEntry { n_chunks, payload_len, file_off: data_off, chunk_raw, chunk_comp });
        data_off += payload_len;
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
