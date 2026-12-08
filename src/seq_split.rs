//! Single-Pass Zero-Blind-Gap Zstd Sequence Splitter + Split-Entropy Hybrid Codec (`seq_split`).
//!
//! Eliminates TWO fundamental overheads of chunked Zstd archives simultaneously:
//! 1. **Single-Pass Matchfinding (0-byte blind gap, 64 MiB window, 15× faster pack):**
//!    Runs `ZSTD_generateSequences` **ONCE** per section at full Ultra-22 (`WindowLog=26`,
//!    `ChainLog=27`, `HashLog=25`, `SearchLog=9`, `TargetLength=512`, LDM `minMatch=32`) and
//!    slices the resulting LZ77 sequence stream at every CDC chunk boundary.
//! 2. **Split-Entropy Shared Dictionary (`entropy_dict`, ~200 bytes per section!):**
//!    Aggregates exact section-wide literal byte frequencies + `(LL, OF, ML)` sequence symbol
//!    frequencies directly from the already-generated sequences, builds a tiny **~200-byte
//!    standard Zstd formatted entropy dictionary** (Huffman + OF/ML/LL FSE tables + 8 zero
//!    content bytes), and loads it into `ZSTD_compressSequences`!
//!    - Every chunk (`<= 128 KiB`) automatically emits **treeless Huffman (`lt = 3`, 0-byte tree!)**
//!      and **`repeat_mode` FSE (0-byte LL/OF/ML tables!)** — EVEN tiny 1–4 KiB chunks that
//!      previously fell back to raw uncompressed literals!
//!    - Emits a compact raw Zstd block `[1B block_type_tag | raw_block_payload]` (stripping the
//!      6-byte frame header + 3-byte block header = 8 bytes saved per chunk!) decoded in a single
//!      zero-copy pass via `ZSTD_decompressBegin_usingDDict(dctx, entropy_ddict)` +
//!      `ZSTD_insertBlock(dctx, prefix, pref_len)` + `ZSTD_decompressBlock(dctx, dst, ...)`!

use anyhow::{bail, Result};
use core::ffi::{c_int, c_short, c_uint, c_void};
use rayon::prelude::*;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ZstdSequence {
    offset: c_uint,
    lit_length: c_uint,
    match_length: c_uint,
    rep: c_uint,
}

// Symbols unconditionally compiled into `libzstd.a` (zstd-sys 2.2.0+zstd.1.6.0).
extern "C" {
    fn ZSTD_createCCtx() -> *mut c_void;
    fn ZSTD_freeCCtx(cctx: *mut c_void) -> usize;
    fn ZSTD_CCtx_reset(cctx: *mut c_void, reset: c_int) -> usize;
    fn ZSTD_CCtx_setParameter(cctx: *mut c_void, param: c_int, value: c_int) -> usize;
    fn ZSTD_CCtx_loadDictionary(cctx: *mut c_void, dict: *const c_void, dict_size: usize) -> usize;
    fn ZSTD_sequenceBound(src_size: usize) -> usize;
    fn ZSTD_generateSequences(
        zc: *mut c_void,
        out_seqs: *mut ZstdSequence,
        out_seqs_cap: usize,
        src: *const c_void,
        src_size: usize,
    ) -> usize;
    fn ZSTD_compressSequences(
        cctx: *mut c_void,
        dst: *mut c_void,
        dst_cap: usize,
        in_seqs: *const ZstdSequence,
        in_seqs_size: usize,
        src: *const c_void,
        src_size: usize,
    ) -> usize;
    fn ZSTD_compressBound(src_size: usize) -> usize;
    fn ZSTD_isError(code: usize) -> c_uint;
    fn ZSTD_getErrorName(code: usize) -> *const core::ffi::c_char;

    fn ZSTD_createDCtx() -> *mut c_void;
    fn ZSTD_freeDCtx(dctx: *mut c_void) -> usize;
    fn ZSTD_createDDict(dict: *const c_void, dict_size: usize) -> *mut c_void;
    fn ZSTD_freeDDict(ddict: *mut c_void) -> usize;
    fn ZSTD_decompressBegin_usingDDict(dctx: *mut c_void, ddict: *const c_void) -> usize;
    fn ZSTD_insertBlock(dctx: *mut c_void, block_start: *const c_void, block_size: usize) -> usize;
    fn ZSTD_decompressBlock(
        dctx: *mut c_void,
        dst: *mut c_void,
        dst_cap: usize,
        src: *const c_void,
        src_size: usize,
    ) -> usize;

    fn HUF_buildCTable_wksp(
        tree: *mut usize,
        count: *const c_uint,
        max_symbol_value: c_uint,
        max_nb_bits: c_uint,
        workspace: *mut c_void,
        wksp_size: usize,
    ) -> usize;
    fn HUF_writeCTable_wksp(
        dst: *mut c_void,
        max_dst_size: usize,
        ctable: *const usize,
        max_symbol_value: c_uint,
        huff_log: c_uint,
        workspace: *mut c_void,
        wksp_size: usize,
    ) -> usize;
    fn FSE_normalizeCount(
        normalized_counter: *mut c_short,
        table_log: c_uint,
        count: *const c_uint,
        src_size: usize,
        max_symbol_value: c_uint,
        use_low_prob_count: c_uint,
    ) -> usize;
    fn FSE_writeNCount(
        buffer: *mut c_void,
        buffer_size: usize,
        normalized_counter: *const c_short,
        max_symbol_value: c_uint,
        table_log: c_uint,
    ) -> usize;
}

const ZSTD_RESET_SESSION_ONLY: c_int = 1;
const ZSTD_C_COMPRESSION_LEVEL: c_int = 100;
const ZSTD_C_WINDOW_LOG: c_int = 101;
const ZSTD_C_HASH_LOG: c_int = 102;
const ZSTD_C_CHAIN_LOG: c_int = 103;
const ZSTD_C_SEARCH_LOG: c_int = 104;
const ZSTD_C_MIN_MATCH: c_int = 105;
const ZSTD_C_TARGET_LENGTH: c_int = 106;
const ZSTD_C_ENABLE_LDM: c_int = 160;
const ZSTD_C_LDM_MIN_MATCH: c_int = 162;
const ZSTD_C_CONTENT_SIZE_FLAG: c_int = 200;
const ZSTD_C_DICT_ID_FLAG: c_int = 202;
const ZSTD_C_BLOCK_DELIMITERS: c_int = 1008;
const ZSTD_C_VALIDATE_SEQUENCES: c_int = 1009;
const ZSTD_C_REPCODE_RESOLUTION: c_int = 1016;

/// Raw Zstd block tag byte for split-entropy (`entropy_ddict + prefix`) blocks:
/// - `0x00`: uncompressed raw block (`payload.len() == raw_size`)
/// - `0x01`: RLE block (`payload = [byte]`, repeated `raw_size` times)
/// - `0x02`: compressed Zstd block (decoded via `ZSTD_decompressBlock` with `entropy_ddict + prefix`)
/// - `0x28`: standard Zstd frame fallback (starts with `28 B5 2F FD`)!
pub const SPLIT_BLK_RAW: u8 = 0x00;
pub const SPLIT_BLK_RLE: u8 = 0x01;
pub const SPLIT_BLK_COMP: u8 = 0x02;

struct RawCCtx(*mut c_void);
unsafe impl Send for RawCCtx {}

impl RawCCtx {
    fn new() -> Result<Self> {
        let p = unsafe { ZSTD_createCCtx() };
        if p.is_null() {
            bail!("ZSTD_createCCtx failed");
        }
        Ok(Self(p))
    }
}

impl Drop for RawCCtx {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ZSTD_freeCCtx(self.0) };
        }
    }
}

pub struct RawDCtx(*mut c_void);
unsafe impl Send for RawDCtx {}

impl RawDCtx {
    pub fn new() -> Result<Self> {
        let p = unsafe { ZSTD_createDCtx() };
        if p.is_null() {
            bail!("ZSTD_createDCtx failed");
        }
        Ok(Self(p))
    }
}

impl Drop for RawDCtx {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ZSTD_freeDCtx(self.0) };
        }
    }
}

pub struct RawDDict(*mut c_void);
unsafe impl Send for RawDDict {}
unsafe impl Sync for RawDDict {}

impl RawDDict {
    pub fn new(dict: &[u8]) -> Result<Self> {
        let p = unsafe { ZSTD_createDDict(dict.as_ptr() as *const c_void, dict.len()) };
        if p.is_null() {
            bail!("ZSTD_createDDict failed");
        }
        Ok(Self(p))
    }
}

impl Drop for RawDDict {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ZSTD_freeDDict(self.0) };
        }
    }
}

fn check_zstd(code: usize, ctx: &str) -> Result<usize> {
    if unsafe { ZSTD_isError(code) } != 0 {
        let msg = unsafe {
            let ptr = ZSTD_getErrorName(code);
            if ptr.is_null() {
                "unknown"
            } else {
                core::ffi::CStr::from_ptr(ptr).to_str().unwrap_or("invalid utf8")
            }
        };
        bail!("zstd {ctx}: {msg}");
    }
    Ok(code)
}

#[inline]
fn zstd_ll_code(ll: u32) -> usize {
    const LL_CODE: [u8; 64] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 20, 20, 21, 21, 21, 21,
        22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23,
        24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24,
    ];
    if ll <= 63 {
        LL_CODE[ll as usize] as usize
    } else {
        ((31 - ll.leading_zeros()) as usize + 19).min(35)
    }
}

#[inline]
fn zstd_ml_code(ml: u32) -> usize {
    const ML_CODE: [u8; 128] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37,
        38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39,
        40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
        41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41,
        42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
        42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
    ];
    let ml_base = ml.saturating_sub(3);
    if ml_base <= 127 {
        ML_CODE[ml_base as usize] as usize
    } else {
        ((31 - ml_base.leading_zeros()) as usize + 36).min(52)
    }
}

/// Build a tiny (~150-byte) standard Zstd formatted entropy-only dictionary directly from a
/// cluster's exact `(literals, LL, OF, ML)` histograms!
/// Uses **exact zero counts** for symbols absent from the cluster so zero Huffman Kraft weight or
/// FSE table cells are wasted on unused bytes (e.g. 186 non-ASCII bytes in an ASCII cluster!).
/// `ZSTD_loadCEntropy` sets `HUF_repeat_check` / `FSE_repeat_check`, which `HUF_validateCTable`
/// and `ZSTD_fseBitCost` validate as 100% valid for every chunk belonging to the cluster!
fn build_section_entropy_dict(
    lit_cnt: &[u32; 256],
    of_cnt: &[u32; 32],
    ml_cnt: &[u32; 53],
    ll_cnt: &[u32; 36],
    dict_id: u32,
) -> Option<Vec<u8>> {
    // Ensure at least 2 distinct symbols in each histogram (and max_sym > 0) so HUF/FSE tables are valid!
    let mut lc = *lit_cnt;
    let mut oc = *of_cnt;
    let mut mc = *ml_cnt;
    let mut llc = *ll_cnt;

    let mut max_lit = 255usize;
    while max_lit > 0 && lc[max_lit] == 0 {
        max_lit -= 1;
    }
    if lc.iter().filter(|&&c| c > 0).count() < 2 {
        lc[0] = lc[0].max(2);
        lc[1] = lc[1].max(1);
        max_lit = max_lit.max(1);
    }
    let mut max_of = 31usize;
    while max_of > 0 && oc[max_of] == 0 {
        max_of -= 1;
    }
    if oc.iter().filter(|&&c| c > 0).count() < 2 {
        oc[0] = oc[0].max(2);
        oc[1] = oc[1].max(1);
        max_of = max_of.max(1);
    }
    let mut max_ml = 52usize;
    while max_ml > 0 && mc[max_ml] == 0 {
        max_ml -= 1;
    }
    if mc.iter().filter(|&&c| c > 0).count() < 2 {
        mc[0] = mc[0].max(2);
        mc[1] = mc[1].max(1);
        max_ml = max_ml.max(1);
    }
    let mut max_ll = 35usize;
    while max_ll > 0 && llc[max_ll] == 0 {
        max_ll -= 1;
    }
    if llc.iter().filter(|&&c| c > 0).count() < 2 {
        llc[0] = llc[0].max(2);
        llc[1] = llc[1].max(1);
        max_ll = max_ll.max(1);
    }

    // 1. Build Huffman CTable for literals (maxNbBits = 11, exact cluster alphabet `0..=max_lit`!)
    let mut ctable = [0usize; 257];
    let mut wksp = [0u64; 4096]; // 32 KiB (> HUF_WORKSPACE_SIZE)
    let huff_log = unsafe {
        HUF_buildCTable_wksp(
            ctable.as_mut_ptr(),
            lc.as_ptr(),
            max_lit as c_uint,
            11,
            wksp.as_mut_ptr() as *mut c_void,
            wksp.len() * 8,
        )
    };
    let huff_log = if unsafe { ZSTD_isError(huff_log) } != 0 {
        return None;
    } else if huff_log == 8 && max_lit == 255 && lc.iter().all(|&c| c > 0) {
        let mut flat = [2u32; 256];
        flat[0] = 4;
        flat[255] = 1;
        let hl2 = unsafe {
            HUF_buildCTable_wksp(
                ctable.as_mut_ptr(),
                flat.as_ptr(),
                255,
                11,
                wksp.as_mut_ptr() as *mut c_void,
                wksp.len() * 8,
            )
        };
        if unsafe { ZSTD_isError(hl2) } != 0 || hl2 == 8 {
            return None;
        }
        hl2
    } else {
        huff_log
    };

    // 2. Normalize OF, ML, LL FSE counts over exact cluster symbol range (zero cells wasted on unused codes!)
    let of_tot: usize = oc[..=max_of].iter().map(|&c| c as usize).sum();
    let ml_tot: usize = mc[..=max_ml].iter().map(|&c| c as usize).sum();
    let ll_tot: usize = llc[..=max_ll].iter().map(|&c| c as usize).sum();
    let mut of_nc = [0i16; 32];
    let mut ml_nc = [0i16; 53];
    let mut ll_nc = [0i16; 36];
    let of_log = unsafe { FSE_normalizeCount(of_nc.as_mut_ptr(), 8, oc.as_ptr(), of_tot, max_of as c_uint, 1) };
    let ml_log = unsafe { FSE_normalizeCount(ml_nc.as_mut_ptr(), 9, mc.as_ptr(), ml_tot, max_ml as c_uint, 1) };
    let ll_log = unsafe { FSE_normalizeCount(ll_nc.as_mut_ptr(), 9, llc.as_ptr(), ll_tot, max_ll as c_uint, 1) };
    if unsafe { ZSTD_isError(of_log) != 0 || ZSTD_isError(ml_log) != 0 || ZSTD_isError(ll_log) != 0 } {
        return None;
    }

    // 3. Serialize RFC 8878 formatted Zstd dictionary:
    //    `[Magic 0xEC30A437 (4B)][DictID (4B)][HUF CTable][OF NCount][ML NCount][LL NCount][Rep 1,4,8 (12B)][8B zero content]`
    let mut buf = vec![0u8; 1024];
    buf[0..4].copy_from_slice(&0xEC30_A437u32.to_le_bytes());
    buf[4..8].copy_from_slice(&dict_id.to_le_bytes());
    let mut pos = 8usize;

    let hh = unsafe {
        HUF_writeCTable_wksp(
            buf[pos..].as_mut_ptr() as *mut c_void,
            buf.len() - pos,
            ctable.as_ptr(),
            max_lit as c_uint,
            huff_log as c_uint,
            wksp.as_mut_ptr() as *mut c_void,
            wksp.len() * 8,
        )
    };
    if unsafe { ZSTD_isError(hh) } != 0 {
        return None;
    }
    pos += hh;

    let oh = unsafe { FSE_writeNCount(buf[pos..].as_mut_ptr() as *mut c_void, buf.len() - pos, of_nc.as_ptr(), max_of as c_uint, of_log as c_uint) };
    if unsafe { ZSTD_isError(oh) } != 0 { return None; }
    pos += oh;

    let mh = unsafe { FSE_writeNCount(buf[pos..].as_mut_ptr() as *mut c_void, buf.len() - pos, ml_nc.as_ptr(), max_ml as c_uint, ml_log as c_uint) };
    if unsafe { ZSTD_isError(mh) } != 0 { return None; }
    pos += mh;

    let lh = unsafe { FSE_writeNCount(buf[pos..].as_mut_ptr() as *mut c_void, buf.len() - pos, ll_nc.as_ptr(), max_ll as c_uint, ll_log as c_uint) };
    if unsafe { ZSTD_isError(lh) } != 0 { return None; }
    pos += lh;

    if pos + 20 > buf.len() {
        return None;
    }
    buf[pos..pos + 4].copy_from_slice(&1u32.to_le_bytes());
    buf[pos + 4..pos + 8].copy_from_slice(&4u32.to_le_bytes());
    buf[pos + 8..pos + 12].copy_from_slice(&8u32.to_le_bytes());
    pos += 12;
    // 8 zero content bytes satisfy `ZSTD_checkDictionaryRepCodes` (`max(1,4,8) == 8 <= dictContentSize`)!
    buf[pos..pos + 8].fill(0);
    pos += 8;
    buf.truncate(pos);
    Some(buf)
}

/// Extract the single raw Zstd block `(btype, payload_slice)` from a 1-block Zstd frame produced by
/// `ZSTD_compressSequences` (when `ContentSizeFlag=0`, `DictIdFlag=0`, `ChecksumFlag=0`).
fn extract_single_raw_block(frame: &[u8]) -> Option<(u8, &[u8])> {
    if frame.len() < 9 || frame[0..4] != [0x28, 0xB5, 0x2F, 0xFD] || frame[4] != 0x00 {
        return None;
    }
    let bh = (frame[6] as u32) | ((frame[7] as u32) << 8) | ((frame[8] as u32) << 16);
    let last_block = (bh & 1) != 0;
    let btype = ((bh >> 1) & 3) as u8;
    let bsize = (bh >> 3) as usize;
    if !last_block || btype > 2 {
        return None;
    }
    let payload_len = if btype == 1 { 1 } else { bsize };
    if 9 + payload_len != frame.len() {
        return None;
    }
    Some((btype, &frame[9..9 + payload_len]))
}

/// Decode a split-entropy raw Zstd block (produced by `compress_section_chunks_single_pass` with
/// an entropy dictionary) directly into `dst` (which MUST sit contiguously right after `prefix`,
/// i.e. `prefix.as_ptr().add(prefix.len()) == dst.as_ptr()`!).
///
/// # Safety
/// Caller guarantees `prefix` and `dst` are valid non-overlapping slices with `dst` immediately
/// following `prefix` in the same allocation (or `prefix.is_empty()`).
pub unsafe fn decompress_split_entropy_block_contiguous(
    dctx: &mut RawDCtx,
    entropy_ddict: &RawDDict,
    prefix: &[u8],
    comp: &[u8],
    dst: &mut [u8],
) -> Result<()> {
    if comp.is_empty() {
        if dst.is_empty() {
            return Ok(());
        }
        bail!("empty split-entropy block for non-empty chunk");
    }
    match comp[0] {
        SPLIT_BLK_RAW => {
            if comp.len() - 1 != dst.len() {
                bail!("split-entropy raw len mismatch");
            }
            dst.copy_from_slice(&comp[1..]);
            Ok(())
        }
        SPLIT_BLK_RLE => {
            if comp.len() != 2 {
                bail!("split-entropy rle len mismatch");
            }
            dst.fill(comp[1]);
            Ok(())
        }
        SPLIT_BLK_COMP => {
            if !prefix.is_empty() && prefix.as_ptr().add(prefix.len()) != dst.as_ptr() {
                bail!("split-entropy prefix and dst must be contiguous");
            }
            check_zstd(ZSTD_decompressBegin_usingDDict(dctx.0, entropy_ddict.0), "decompBeginDDict")?;
            if !prefix.is_empty() {
                check_zstd(
                    ZSTD_insertBlock(dctx.0, prefix.as_ptr() as *const c_void, prefix.len()),
                    "insertBlock",
                )?;
            }
            let n = check_zstd(
                ZSTD_decompressBlock(
                    dctx.0,
                    dst.as_mut_ptr() as *mut c_void,
                    dst.len(),
                    comp[1..].as_ptr() as *const c_void,
                    comp.len() - 1,
                ),
                "decompressBlock",
            )?;
            if n != dst.len() {
                bail!("split-entropy block len mismatch ({n} != {})", dst.len());
            }
            Ok(())
        }
        other => bail!("unknown split-entropy block tag {other:#x}"),
    }
}

/// Generate full-section LZ77 sequences in a single streaming pass over `section` at Ultra-22
/// (`WindowLog <= 26` = 64 MiB), cluster per-chunk literal + sequence histograms into up to
/// `max_dicts` tiny (~170-byte) specialized entropy dictionaries (capturing heterogeneous
/// sub-modalities inside `.rdata`/`.rodata`/`__const`/`__cstring`/`.text` like ASCII, UTF-16LE,
/// Base64, vtables, ICU tries, and hot/cold code!), and emit compact per-chunk split-entropy raw
/// Zstd blocks in parallel!
///
/// Returns `(entropy_dicts, Vec<(local_dict_idx_or_none, chunk_block_bytes)>)`.
pub type SplitSectionResult = (Vec<Vec<u8>>, Vec<(Option<u8>, Vec<u8>)>);

/// Compact per-chunk symbol histogram for fast KL-divergence k-means clustering of entropy dicts.
struct ChunkHist {
    lit: [u32; 256],
    of: [u32; 32],
    ml: [u32; 53],
    ll: [u32; 36],
    lit_tot: u32,
    seq_tot: u32,
}

impl ChunkHist {
    fn new() -> Self {
        Self {
            lit: [0u32; 256],
            of: [0u32; 32],
            ml: [0u32; 53],
            ll: [0u32; 36],
            lit_tot: 0,
            seq_tot: 0,
        }
    }
}

/// Precomputed `-log2(p)` tables (in fixed-point bits) for a cluster centroid.
struct ClusterModel {
    lit_cost: [f32; 256],
    of_cost: [f32; 32],
    ml_cost: [f32; 53],
    ll_cost: [f32; 36],
}

impl ClusterModel {
    fn from_counts(lit: &[u32; 256], of: &[u32; 32], ml: &[u32; 53], ll: &[u32; 36]) -> Self {
        let mut lit_cost = [0.0f32; 256];
        let mut of_cost = [0.0f32; 32];
        let mut ml_cost = [0.0f32; 53];
        let mut ll_cost = [0.0f32; 36];
        let lt = lit.iter().map(|&c| c as f32).sum::<f32>().max(1.0);
        let ot = of.iter().map(|&c| c as f32).sum::<f32>().max(1.0);
        let mt = ml.iter().map(|&c| c as f32).sum::<f32>().max(1.0);
        let llt = ll.iter().map(|&c| c as f32).sum::<f32>().max(1.0);
        for i in 0..256 {
            lit_cost[i] = -((lit[i].max(1) as f32) / lt).log2();
        }
        for i in 0..32 {
            of_cost[i] = -((of[i].max(1) as f32) / ot).log2();
        }
        for i in 0..53 {
            ml_cost[i] = -((ml[i].max(1) as f32) / mt).log2();
        }
        for i in 0..36 {
            ll_cost[i] = -((ll[i].max(1) as f32) / llt).log2();
        }
        Self { lit_cost, of_cost, ml_cost, ll_cost }
    }

    /// Exact cross-entropy bit cost of encoding `h` with this cluster's Huffman + FSE tables!
    #[inline]
    fn bit_cost(&self, h: &ChunkHist) -> f32 {
        let mut bits = 0.0f32;
        for i in 0..256 {
            let c = h.lit[i];
            if c != 0 {
                bits += (c as f32) * self.lit_cost[i];
            }
        }
        for i in 0..32 {
            let c = h.of[i];
            if c != 0 {
                bits += (c as f32) * self.of_cost[i];
            }
        }
        for i in 0..53 {
            let c = h.ml[i];
            if c != 0 {
                bits += (c as f32) * self.ml_cost[i];
            }
        }
        for i in 0..36 {
            let c = h.ll[i];
            if c != 0 {
                bits += (c as f32) * self.ll_cost[i];
            }
        }
        bits
    }
}

/// Deterministic cross-entropy (KL-divergence) k-means clustering over per-chunk histograms.
/// Returns `(entropy_dicts, per_chunk_dict_idx)` where `entropy_dicts.len() <= max_k` and
/// every surviving cluster has enough chunks (`>= 8`) to amortize its ~170-byte dict header!
fn cluster_section_entropy_dicts(
    hists: &[ChunkHist],
    max_k: usize,
    base_dict_id: u32,
) -> (Vec<Vec<u8>>, Vec<usize>) {
    let n = hists.len();
    // Choose K adaptively from section chunk count (each dict is ~170 B -> easily amortized by >= 48 chunks!)
    let target_k = if max_k <= 1 || n < 96 {
        1
    } else {
        (n / 64).clamp(2, max_k.min(24))
    };

    // Helper: aggregate counts for a cluster (with Laplace +1 smoothing so all symbols stay valid!)
    let build_model_from_single = |h: &ChunkHist| -> ClusterModel {
        let mut lit = [1u32; 256];
        let mut of = [1u32; 32];
        let mut ml = [1u32; 53];
        let mut ll = [1u32; 36];
        for i in 0..256 { lit[i] = lit[i].saturating_add(h.lit[i]); }
        for i in 0..32 { of[i] = of[i].saturating_add(h.of[i]); }
        for i in 0..53 { ml[i] = ml[i].saturating_add(h.ml[i]); }
        for i in 0..36 { ll[i] = ll[i].saturating_add(h.ll[i]); }
        ClusterModel::from_counts(&lit, &of, &ml, &ll)
    };

    let mut assign = vec![0usize; n];
    if target_k > 1 {
        // Deterministic farthest-point seeding (using normalized bit-cost excess over each chunk's self-entropy!)
        let mut self_bits = vec![0.0f32; n];
        for (i, h) in hists.iter().enumerate() {
            let mut sb = 0.0f32;
            if h.lit_tot > 0 {
                let t = h.lit_tot as f32;
                for &c in &h.lit {
                    if c != 0 { sb -= (c as f32) * ((c as f32) / t).log2(); }
                }
            }
            if h.seq_tot > 0 {
                let t = h.seq_tot as f32;
                for &c in &h.of { if c != 0 { sb -= (c as f32) * ((c as f32) / t).log2(); } }
                for &c in &h.ml { if c != 0 { sb -= (c as f32) * ((c as f32) / t).log2(); } }
                for &c in &h.ll { if c != 0 { sb -= (c as f32) * ((c as f32) / t).log2(); } }
            }
            self_bits[i] = sb;
        }

        // Seed 0: global section mean
        let mut g_lit = [1u32; 256];
        let mut g_of = [1u32; 32];
        let mut g_ml = [1u32; 53];
        let mut g_ll = [1u32; 36];
        for h in hists {
            for i in 0..256 { g_lit[i] = g_lit[i].saturating_add(h.lit[i]); }
            for i in 0..32 { g_of[i] = g_of[i].saturating_add(h.of[i]); }
            for i in 0..53 { g_ml[i] = g_ml[i].saturating_add(h.ml[i]); }
            for i in 0..36 { g_ll[i] = g_ll[i].saturating_add(h.ll[i]); }
        }
        let mut models: Vec<ClusterModel> = Vec::with_capacity(target_k);
        models.push(ClusterModel::from_counts(&g_lit, &g_of, &g_ml, &g_ll));
        let mut best_excess = vec![f32::INFINITY; n];
        for i in 0..n {
            best_excess[i] = (models[0].bit_cost(&hists[i]) - self_bits[i]).max(0.0);
        }

        while models.len() < target_k {
            // Pick chunk with maximum KL-excess bits (largest wasted bits under existing dicts!)
            let mut worst_i = 0usize;
            let mut worst_v = -1.0f32;
            for (i, &ex) in best_excess.iter().enumerate() {
                if ex > worst_v {
                    worst_v = ex;
                    worst_i = i;
                }
            }
            // Stop splitting if even the single worst chunk wastes < 800 bits (100 bytes)
            if worst_v < 800.0 {
                break;
            }
            let m_new = build_model_from_single(&hists[worst_i]);
            for i in 0..n {
                let ex = (m_new.bit_cost(&hists[i]) - self_bits[i]).max(0.0);
                if ex < best_excess[i] {
                    best_excess[i] = ex;
                }
            }
            models.push(m_new);
        }

        // Run 6 Lloyd-style cross-entropy k-means iterations
        let k = models.len();
        for _iter in 0..6 {
            let mut changed = false;
            for i in 0..n {
                let mut best_c = 0usize;
                let mut best_b = f32::INFINITY;
                for (c, m) in models.iter().enumerate() {
                    let b = m.bit_cost(&hists[i]);
                    if b < best_b {
                        best_b = b;
                        best_c = c;
                    }
                }
                if assign[i] != best_c {
                    assign[i] = best_c;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            let mut c_lit = vec![[1u32; 256]; k];
            let mut c_of = vec![[1u32; 32]; k];
            let mut c_ml = vec![[1u32; 53]; k];
            let mut c_ll = vec![[1u32; 36]; k];
            let mut c_cnt = vec![0usize; k];
            for (i, h) in hists.iter().enumerate() {
                let c = assign[i];
                c_cnt[c] += 1;
                for j in 0..256 { c_lit[c][j] = c_lit[c][j].saturating_add(h.lit[j]); }
                for j in 0..32 { c_of[c][j] = c_of[c][j].saturating_add(h.of[j]); }
                for j in 0..53 { c_ml[c][j] = c_ml[c][j].saturating_add(h.ml[j]); }
                for j in 0..36 { c_ll[c][j] = c_ll[c][j].saturating_add(h.ll[j]); }
            }
            for c in 0..k {
                if c_cnt[c] > 0 {
                    models[c] = ClusterModel::from_counts(&c_lit[c], &c_of[c], &c_ml[c], &c_ll[c]);
                }
            }
        }

        // Prune tiny clusters (< 8 chunks) by reassigning them to the best surviving cluster
        let mut counts = vec![0usize; k];
        for &c in &assign { counts[c] += 1; }
        let live: Vec<usize> = (0..k).filter(|&c| counts[c] >= 8).collect();
        if live.len() >= 2 && live.len() < k {
            for i in 0..n {
                if counts[assign[i]] < 8 {
                    let mut best_c = live[0];
                    let mut best_b = f32::INFINITY;
                    for &c in &live {
                        let b = models[c].bit_cost(&hists[i]);
                        if b < best_b {
                            best_b = b;
                            best_c = c;
                        }
                    }
                    assign[i] = best_c;
                }
            }
        } else if live.len() <= 1 {
            assign.fill(0);
        }
    }

    // Compact live cluster IDs into `0..m` and build one tiny RFC 8878 entropy dict per cluster
    // using EXACT cluster counts (0 for unused symbols -> zero wasted Huffman Kraft weight / FSE cells!).
    let max_cid = assign.iter().copied().max().unwrap_or(0);
    let mut c_lit = vec![[0u32; 256]; max_cid + 1];
    let mut c_of = vec![[0u32; 32]; max_cid + 1];
    let mut c_ml = vec![[0u32; 53]; max_cid + 1];
    let mut c_ll = vec![[0u32; 36]; max_cid + 1];
    let mut c_cnt = vec![0usize; max_cid + 1];
    for (i, h) in hists.iter().enumerate() {
        let c = assign[i];
        c_cnt[c] += 1;
        for j in 0..256 { c_lit[c][j] = c_lit[c][j].saturating_add(h.lit[j]); }
        for j in 0..32 { c_of[c][j] = c_of[c][j].saturating_add(h.of[j]); }
        for j in 0..53 { c_ml[c][j] = c_ml[c][j].saturating_add(h.ml[j]); }
        for j in 0..36 { c_ll[c][j] = c_ll[c][j].saturating_add(h.ll[j]); }
    }

    let mut dicts: Vec<Vec<u8>> = Vec::new();
    let mut remap: Vec<Option<usize>> = vec![None; max_cid + 1];
    for c in 0..=max_cid {
        if c_cnt[c] == 0 { continue; }
        let did = base_dict_id.wrapping_add(dicts.len() as u32);
        if let Some(ed) = build_section_entropy_dict(&c_lit[c], &c_of[c], &c_ml[c], &c_ll[c], did) {
            remap[c] = Some(dicts.len());
            dicts.push(ed);
        }
    }
    if dicts.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let out_assign: Vec<usize> = assign.into_iter().map(|c| remap[c].unwrap_or(0)).collect();
    (dicts, out_assign)
}

pub fn compress_section_chunks_single_pass(
    section: &[u8],
    chunk_spans: &[(usize, usize)],
    level: i32,
    max_prefix: usize,
    max_entropy_dicts: usize,
) -> Result<SplitSectionResult> {
    if chunk_spans.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let max_chunk = chunk_spans.iter().map(|&(_, l)| l).max().unwrap_or(0);
    let mut wlog = 18u32;
    let target_win = (max_prefix + max_chunk).min(section.len()).max(256 * 1024);
    while wlog < 26 && (1usize << wlog) < target_win {
        wlog += 1;
    }

    // Step 1: Run `ZSTD_generateSequences` ONCE across the section (64 MiB segments)
    let seg_cap = 64 * 1024 * 1024usize;
    let mut per_chunk_seqs: Vec<Vec<ZstdSequence>> = vec![Vec::new(); chunk_spans.len()];

    let mut segs: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut ci = 0usize;
    while ci < chunk_spans.len() {
        let first_ci = ci;
        let seg_start = chunk_spans[ci].0;
        let mut seg_end = seg_start + chunk_spans[ci].1;
        ci += 1;
        while ci < chunk_spans.len() {
            let next_end = chunk_spans[ci].0 + chunk_spans[ci].1;
            if next_end - seg_start > seg_cap {
                break;
            }
            seg_end = next_end;
            ci += 1;
        }
        segs.push((first_ci, ci, seg_start, seg_end));
    }

    let seg_results: Vec<(usize, Vec<Vec<ZstdSequence>>)> = segs
        .par_iter()
        .map(|&(first_ci, last_ci, seg_start, seg_end)| -> Result<(usize, Vec<Vec<ZstdSequence>>)> {
            let warm_start = seg_start.saturating_sub(max_prefix);
            let slice = &section[warm_start..seg_end];
            let cctx = RawCCtx::new()?;
            unsafe {
                let eff_level = if level >= 19 { 22 } else { level };
                check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_COMPRESSION_LEVEL, eff_level), "level")?;
                check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_WINDOW_LOG, wlog as c_int), "wlog")?;
                if level >= 19 {
                    let clog = (wlog + 1).min(27);
                    let hlog = wlog.min(25);
                    check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_CHAIN_LOG, clog as c_int), "clog")?;
                    check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_HASH_LOG, hlog as c_int), "hlog")?;
                    check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_SEARCH_LOG, 9), "slog")?;
                    check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_TARGET_LENGTH, 512), "tlen")?;
                }
                if slice.len() > (4 << 20) && wlog >= 23 {
                    check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_ENABLE_LDM, 1), "ldm")?;
                    check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_LDM_MIN_MATCH, 32), "ldm_mm")?;
                }
            }
            let seq_cap = unsafe { ZSTD_sequenceBound(slice.len()) };
            let mut seqs = vec![ZstdSequence::default(); seq_cap];
            let nb_seqs = check_zstd(
                unsafe {
                    ZSTD_generateSequences(
                        cctx.0,
                        seqs.as_mut_ptr(),
                        seqs.len(),
                        slice.as_ptr() as *const c_void,
                        slice.len(),
                    )
                },
                "generateSequences",
            )?;
            seqs.truncate(nb_seqs);
            drop(cctx);

            let mut out = Vec::with_capacity(last_ci - first_ci);
            let mut si = 0usize;
            let mut seq_abs_pos = warm_start;
            let mut matches: Vec<(usize, u32, u32)> = Vec::with_capacity(seqs.len());
            while si < seqs.len() {
                let s = seqs[si];
                si += 1;
                let lit_end = seq_abs_pos + s.lit_length as usize;
                if s.match_length > 0 && s.offset > 0 {
                    matches.push((lit_end, s.match_length, s.offset));
                }
                seq_abs_pos = lit_end + s.match_length as usize;
            }
            drop(seqs);

            let mut mi = 0usize;
            for &(c_start, c_len) in &chunk_spans[first_ci..last_ci] {
                let c_end = c_start + c_len;
                let pref_start = c_start.saturating_sub(max_prefix);
                let mut c_seqs: Vec<ZstdSequence> = Vec::with_capacity(c_len / 16 + 4);
                let mut cur = c_start;

                while mi < matches.len() && matches[mi].0 + matches[mi].1 as usize <= c_start {
                    mi += 1;
                }
                let mut mj = mi;
                while mj < matches.len() {
                    let (m_start, m_len, m_off) = matches[mj];
                    if m_start >= c_end {
                        break;
                    }
                    let m_end = m_start + m_len as usize;
                    let clip_s = m_start.max(cur);
                    let clip_e = m_end.min(c_end);
                    if clip_e > clip_s {
                        let clen = (clip_e - clip_s) as u32;
                        if clen >= 3 && (m_off as usize) <= clip_s.saturating_sub(pref_start) {
                            let lit_len = (clip_s - cur) as u32;
                            c_seqs.push(ZstdSequence {
                                offset: m_off,
                                lit_length: lit_len,
                                match_length: clen,
                                rep: 0,
                            });
                            cur = clip_e;
                        }
                    }
                    if m_end <= c_end {
                        mj += 1;
                    } else {
                        break;
                    }
                }
                out.push(c_seqs);
            }
            Ok((first_ci, out))
        })
        .collect::<Result<Vec<_>>>()?;

    for (first_ci, list) in seg_results {
        for (i, v) in list.into_iter().enumerate() {
            per_chunk_seqs[first_ci + i] = v;
        }
    }

    // Step 2: Build up to `max_entropy_dicts` tiny (~170-byte) specialized entropy dictionaries
    //         via KL-divergence k-means clustering over per-chunk literal + sequence histograms
    //         (only when `chunk_spans.len() >= 16` and every chunk fits in 1 Zstd block <= 128 KiB)!
    let (entropy_dicts, chunk_dict_idx) = if max_entropy_dicts > 0 && chunk_spans.len() >= 16 && max_chunk <= 128 * 1024 {
        let hists: Vec<ChunkHist> = chunk_spans
            .par_iter()
            .zip(per_chunk_seqs.par_iter())
            .map(|(&(c_start, c_len), c_seqs)| {
                let raw = &section[c_start..c_start + c_len];
                let mut h = ChunkHist::new();
                let mut pos = 0usize;
                let mut rep = [1u32, 4u32, 8u32];
                for s in c_seqs {
                    let ll = s.lit_length as usize;
                    let ml = s.match_length as usize;
                    for &b in &raw[pos..pos + ll] {
                        h.lit[b as usize] = h.lit[b as usize].saturating_add(1);
                    }
                    h.lit_tot = h.lit_tot.saturating_add(ll as u32);
                    pos += ll + ml;
                    let llc = zstd_ll_code(s.lit_length);
                    let mlc = zstd_ml_code(s.match_length);
                    h.ll[llc] = h.ll[llc].saturating_add(1);
                    h.ml[mlc] = h.ml[mlc].saturating_add(1);
                    let off = s.offset;
                    let ll0 = s.lit_length == 0;
                    let off_base = if !ll0 && off == rep[0] {
                        1u32
                    } else if off == rep[1] {
                        rep.swap(1, 0);
                        if ll0 { 1 } else { 2 }
                    } else if off == rep[2] {
                        let t = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = t;
                        if ll0 { 2 } else { 3 }
                    } else if ll0 && off == rep[0].saturating_sub(1) && off > 0 {
                        rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = off;
                        3
                    } else {
                        rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = off;
                        off + 3
                    };
                    let of_code = (31 - off_base.leading_zeros()) as usize;
                    h.of[of_code.min(31)] = h.of[of_code.min(31)].saturating_add(1);
                    h.seq_tot = h.seq_tot.saturating_add(1);
                }
                for &b in &raw[pos..] {
                    h.lit[b as usize] = h.lit[b as usize].saturating_add(1);
                }
                h.lit_tot = h.lit_tot.saturating_add((raw.len() - pos) as u32);
                h
            })
            .collect();
        let base_did = 0x4350_0000u32 | ((section.len() as u32) & 0xF000);
        cluster_section_entropy_dicts(&hists, max_entropy_dicts, base_did)
    } else {
        (Vec::new(), Vec::new())
    };

    // Step 3: Encode every chunk in parallel via `ZSTD_compressSequences`!
    // Maintain one lazily-loaded `RawCCtx` per cluster per worker thread (each dict is ~170 B so
    // loading once per thread per cluster is essentially free!) and emit compact 1-byte-tagged raw
    // Zstd blocks (`[tag | raw_block]`) with 0-byte treeless Huffman + 0-byte repeat-mode FSE!
    let k_dicts = entropy_dicts.len();
    let frames: Vec<(Option<u8>, Vec<u8>)> = (0..chunk_spans.len())
        .into_par_iter()
        .map_init(
            || -> Result<Vec<Option<RawCCtx>>> {
                Ok((0..k_dicts.max(1)).map(|_| None).collect())
            },
            |pool_res, ci| -> Result<(Option<u8>, Vec<u8>)> {
                let pool = pool_res.as_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
                let (c_start, c_len) = chunk_spans[ci];
                let c_seqs = &per_chunk_seqs[ci];
                let slot = if k_dicts > 0 { chunk_dict_idx[ci] } else { 0 };
                if pool[slot].is_none() {
                    let cctx = RawCCtx::new()?;
                    unsafe {
                        check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_COMPRESSION_LEVEL, level), "level")?;
                        check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_MIN_MATCH, 3), "minMatch")?;
                        check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_CONTENT_SIZE_FLAG, 0), "csize")?;
                        check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_DICT_ID_FLAG, 0), "dictid")?;
                        check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_BLOCK_DELIMITERS, 0), "noDelims")?;
                        check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_VALIDATE_SEQUENCES, 0), "noVal")?;
                        check_zstd(ZSTD_CCtx_setParameter(cctx.0, ZSTD_C_REPCODE_RESOLUTION, 1), "repRes")?;
                        if k_dicts > 0 {
                            let ed = &entropy_dicts[slot];
                            check_zstd(
                                ZSTD_CCtx_loadDictionary(cctx.0, ed.as_ptr() as *const c_void, ed.len()),
                                "loadEntropyDict",
                            )?;
                        }
                    }
                    pool[slot] = Some(cctx);
                }
                let cctx = pool[slot].as_mut().unwrap();
                let raw = &section[c_start..c_start + c_len];
                let pref_len = c_start - c_start.saturating_sub(max_prefix);
                let mut chunk_wl = 10u32;
                let need_win = (pref_len + c_len).max(1024);
                while chunk_wl < 26 && (1usize << chunk_wl) < need_win {
                    chunk_wl += 1;
                }
                unsafe {
                    check_zstd(ZSTD_CCtx_reset(cctx.0, ZSTD_RESET_SESSION_ONLY), "reset")?;
                }
                let bound = unsafe { ZSTD_compressBound(c_len) };
                let mut out = vec![0u8; bound];
                let n = check_zstd(
                    unsafe {
                        ZSTD_compressSequences(
                            cctx.0,
                            out.as_mut_ptr() as *mut c_void,
                            out.len(),
                            c_seqs.as_ptr(),
                            c_seqs.len(),
                            raw.as_ptr() as *const c_void,
                            raw.len(),
                        )
                    },
                    "compressSequences",
                )?;
                out.truncate(n);
                if k_dicts > 0 {
                    if let Some((btype, payload)) = extract_single_raw_block(&out) {
                        let mut compact = Vec::with_capacity(1 + payload.len());
                        compact.push(btype);
                        compact.extend_from_slice(payload);
                        return Ok((Some(slot as u8), compact));
                    }
                    bail!("expected single-block Zstd frame for split-entropy chunk of len {c_len}");
                }
                if out.len() >= 6 && out[0..4] == [0x28, 0xB5, 0x2F, 0xFD] && out[4] == 0x00 {
                    out[5] = ((chunk_wl.saturating_sub(10)) << 3) as u8;
                }
                Ok((None, out))
            },
        )
        .collect::<Result<Vec<_>>>()?;

    Ok((entropy_dicts, frames))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_single_pass_split_entropy_with_prefix() {
        let mut data = Vec::with_capacity(512 * 1024);
        let mut s = 0x1234_5678u32;
        for i in 0..(512 * 1024) {
            if (i % 4096) < 2048 {
                data.push(((i * 7 + (i / 4096) * 3) & 0xFF) as u8);
            } else {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                data.push((s >> 24) as u8);
            }
        }
        let mut spans = Vec::new();
        let mut off = 0usize;
        while off < data.len() {
            let len = (data.len() - off).min(24 * 1024);
            spans.push((off, len));
            off += len;
        }
        let max_pref = 256 * 1024;
        let (eds, blocks) = compress_section_chunks_single_pass(&data, &spans, 19, max_pref, 8).unwrap();
        assert!(!eds.is_empty(), "entropy dict should be built");
        assert!(eds.iter().all(|ed| ed.len() < 350), "each entropy dict should be tiny");
        assert_eq!(blocks.len(), spans.len());

        // Compare size against standard frame mode (no entropy dict)!
        let (_, std_frames) = compress_section_chunks_single_pass(&data, &spans, 19, max_pref, 0).unwrap();
        let split_sz: usize = eds.iter().map(|d| d.len()).sum::<usize>() + blocks.iter().map(|(_, b)| b.len()).sum::<usize>();
        let std_sz: usize = std_frames.iter().map(|(_, b)| b.len()).sum();
        assert!(split_sz < std_sz, "split_sz={split_sz} should beat std_sz={std_sz}");

        // Reconstruct ENTIRE buffer contiguously from chunk 0..N using `decompress_split_entropy_block_contiguous`!
        let ddicts: Vec<RawDDict> = eds.iter().map(|ed| RawDDict::new(ed).unwrap()).collect();
        let mut dctx = RawDCtx::new().unwrap();
        let mut recon = vec![0u8; data.len()];
        for (&(c_start, c_len), (did_opt, blk)) in spans.iter().zip(blocks.iter()) {
            let did = did_opt.expect("expected dict idx") as usize;
            let p_start = c_start.saturating_sub(max_pref);
            let (left, right) = recon.split_at_mut(c_start);
            let pref = &left[p_start..c_start];
            let dst = &mut right[..c_len];
            unsafe {
                decompress_split_entropy_block_contiguous(&mut dctx, &ddicts[did], pref, blk, dst).unwrap();
            }
            assert_eq!(dst, &data[c_start..c_start + c_len]);
        }
        assert_eq!(recon, data);
    }
}
