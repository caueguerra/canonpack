//! Address-Invariant Canonical Executable Transform (100% bijective & lossless).
//!
//! Supports three binary formats transparently:
//!   1. **ELF64 x86-64** (`e_machine == 62`):
//!        - `.text`: masks `CALL`/`JMP`/`Jcc`/RIP-relative `rel32` displacements + in-range `abs32` operands
//!        - `.rodata`: masks 8-byte aligned 64-bit pointers in `[va_lo, va_hi)`
//!   2. **ELF64 ARM64 / AArch64** (`e_machine == 183`):
//!        - `.text`: masks `B`/`BL` 26-bit PC-rel, `ADRP` 21-bit page-rel, and `ADD`/`LDR`/`STR` 12-bit
//!          page-offset immediates immediately following an `ADRP` to the same base register!
//!        - `.rodata`: masks 8-byte aligned 64-bit pointers in `[va_lo, va_hi)`
//!   3. **Mach-O 64-bit ARM64** (`MH_MAGIC_64 = 0xfeedfacf`, `CPU_TYPE_ARM64 = 0x0100000c`):
//!        - `__TEXT,__text`: exact same ARM64 `B`/`BL`/`ADRP`+`ADD`/`LDR`/`STR` canonicalization!
//!        - `__TEXT,__const`: masks 8-byte aligned 64-bit pointers in `[va_lo, va_hi)`
//!
//! Sideband format (self-describing, versioned with 4-byte magic):
//!   - Legacy x86-64 sideband (`ECX1` or raw 64B header): `[tx_addr, tx_off, tx_size, ro_off, ro_size, nr, na, np]`
//!   - ARM64 sideband (`ECA1`, 48B header): `[magic="ECA1", flags:u32, tx_addr:u64, tx_off:u64, tx_size:u64, ro_off:u64, ro_size:u64, n_bl:u32, n_adrp:u32, n_lo12:u32, n_ptr:u32]`
//!     followed by packed `bl_targets: u32[]`, `adrp_pages: u32[]`, `lo12_imms: u16[]`, `ptrs64: u64[]`!
//!
//! Every transform is 100% stateless, per-binary, and verified bit-for-bit reversible.

use anyhow::{bail, Result};
use rayon::prelude::*;


mod arm64;
mod data_transforms;
mod eh_frame;
mod lkm;
mod oifs;
mod parsers;
mod sideband;
mod x64;

use arm64::*;
use data_transforms::*;
use eh_frame::*;
use lkm::*;
use oifs::*;
use parsers::*;
use sideband::*;
use x64::*;

const ABS_SENTINEL32: u32 = 0x0040_0001;
const ABS_SENTINEL64: u64 = 0x0000_0000_0040_0001;
const FAR_BR_SENTINEL32: i32 = 0x7FFF_FFFF;
const FAR_BR_THRESH: i32 = 32_768;
const MAGIC_ARM64_SB: &[u8; 4] = b"ECA1";
const MAGIC_ARM64_V2_SB: &[u8; 4] = b"ECA2";
const MAGIC_ARM64_V3_SB: &[u8; 4] = b"ECA3";
const MAGIC_X64_V2_SB: &[u8; 4] = b"ECX2";
const MAGIC_X64_V3_SB: &[u8; 4] = b"ECX3";
const MAGIC_X64_V4_SB: &[u8; 4] = b"ECX4";
/// ECX5: identical to ECX4 except `far_jcc` also uses `encode_hot_u32_stream` (cutting x64 far_jcc 34 -> 22 KiB!).
const MAGIC_X64_V5_SB: &[u8; 4] = b"ECX5";
/// Near-branch threshold for ARM64 `B`: keep |imm26| < 8192 insns (±32 KiB) verbatim in `__text`
/// so intra-function branches take 0 sideband bytes; only far/tail-call `B` uses sentinel `0x0200_0000`!
const ARM64_FAR_B_THRESH: i32 = 8192;
const ARM64_FAR_B_SENTINEL: u32 = 0x0200_0000; // imm26 = -33_554_432 (minimum 26-bit signed int)
const MAGIC_EH_TRAILER: &[u8; 4] = b"EHF1";
const MAGIC_EH2_TRAILER: &[u8; 4] = b"EHF2";
/// EHF3: 2-bank hot/cold align16(prev_pc + pc_range) predictor for `.eh_frame` `pc_begin`
/// (eliminating ~61 KiB on x64 node and ~133 KiB on LLVM!) + optional LSDA delta stream!
const MAGIC_EH3_TRAILER: &[u8; 4] = b"EHF3";
const MAGIC_OIFS_TRAILER: &[u8; 4] = b"OFS1";
const MAGIC_OIFS2_TRAILER: &[u8; 4] = b"OFS2";
/// OFS3: OFS2 + align16-predicted `gap_lens` (98.5% exact 0!) + 1-bit-per-gap `0xCC` fast-fill
/// (eliminating 16 KiB of `gap_lens` + ~7 KiB of pure-`0xCC` `gap_bytes` on LTO `.text`!).
const MAGIC_OIFS3_TRAILER: &[u8; 4] = b"OFS3";
/// Derived/Columnar Linker Metadata Trailer (`LKM1`):
/// Encodes zero-byte derived `.eh_frame_hdr` synthesis + columnar delta-planed linker tables
/// (Mach-O `LC_SYMTAB` `nlist_64`, PE `.pdata`, ELF `.rela.dyn`, ELF `.symtab`/`.dynsym`) in place!
const MAGIC_LKM_TRAILER: &[u8; 4] = b"LKM1";
const LKM_KIND_EH_HDR: u8 = 1;
const LKM_KIND_MACHO_NLIST: u8 = 2;
const LKM_KIND_PE_PDATA: u8 = 3;
const LKM_KIND_ELF_RELA: u8 = 4;
const LKM_KIND_ELF_SYM: u8 = 5;
const LKM_KIND_GNU_HASH: u8 = 6;
const LKM_KIND_MACHO_CODESIG: u8 = 7;
const LKM_KIND_MACHO_NLIST_V2: u8 = 8;
const LKM_KIND_ELF_SYM_V2: u8 = 9;
const LKM_KIND_PE_PDATA_V2: u8 = 10;
const LKM_KIND_MACHO_EXPORT_TRIE: u8 = 11;
const LKM_KIND_PE_UNWIND: u8 = 12;
const LKM_KIND_PE_EXPORT_AON: u8 = 13;
const LKM_KIND_PE_EXPORT_AOO: u8 = 14;
const LKM_KIND_MACHO_FUNC_STARTS: u8 = 15;
const LKM_KIND_MACHO_DATA_CONST_PTRS: u8 = 16;
const LKM_KIND_PE_RELOC: u8 = 17;
const LKM_KIND_ELF_RELA_V2: u8 = 18;
const LKM_KIND_MACHO_NLIST_V3: u8 = 19;
const LKM_KIND_PE_PDATA_V3: u8 = 20;
/// In-place bijective RFC 4648 Base64 canonical decode for large (`>= 16 KiB`) embedded Base64
/// payloads inside read-only/string sections (e.g. embedded WASM, JS/TS assets, fonts, certs):
/// replaces `[off .. off + b64_len)` with `[decoded_bytes(dec_len) || zeros(b64_len - dec_len)]`
/// (shrinking entropy ~28% with 0-byte offset shift and deduplicating trailing zeros to ~2 B!).
/// Re-encoded bit-exact in `apply_lkm_restore` Phase B (before `LC_CODE_SIGNATURE` SHA-256!).
const LKM_KIND_B64_INPLACE: u8 = 21;
/// PE32+ `.pdata` v4: 0xCC-padding-assisted `begin_rva` anchor bitmap + local-delta stream +
/// 0xCC-predicted `end_rva` error planes + hot-unwind `unwind_rva` (slashes `.pdata` by ~60 KiB!).
const LKM_KIND_PE_PDATA_V4: u8 = 22;
/// General-purpose In-Place Monotonic Integer Table Delta-Planing (`LKM_KIND_MONO_DELTA_INPLACE`):
/// Detects sorted/monotonic `u32[]`, `u16[]`, `(u32,u32)[]`, and `(u16,u16)[]` lookup tables
/// inside read-only data sections (Unicode/ICU tables, LLVM opcode/attribute tables, Rust lookup
/// tables, PE VolatileMetadata RVAs) and delta-planes them IN PLACE (preserving exact section length
/// and 100% CDC chunk match on unchanged tables while slashing compressed size by 75–90%!).
const LKM_KIND_MONO_DELTA_INPLACE: u8 = 23;
const ARM64_V2_ADRP_WIN: u8 = 64;
const X64_CKPT_STRIDE: usize = 4 * 1024 * 1024; // 4 MiB instruction-aligned checkpoints for parallel decode!

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RelKind {
    Call,
    Jmp,
    Jcc,
    Rip,
}

#[derive(Clone, Copy, Debug)]
struct BinSec {
    addr: u64,
    off: u64,
    size: u64,
}

#[derive(Clone, Copy, Debug)]
enum BinKind {
    ElfX64,
    ElfArm64,
    MachoArm64,
    PeX64,
    PeArm64,
}

type PeRelocDesc = (usize, usize, u64, u64, Vec<(u32, usize, usize)>);

struct ParsedBin {
    kind: BinKind,
    /// Virtual address range `[va_lo, va_hi)` for 64-bit pointers (`.rodata` / `.rdata`)
    va_lo: u64,
    va_hi: u64,
    /// 32-bit immediate/disp32 address range `[abs32_lo, abs32_hi)` in `.text`:
    /// For ELF64 x86-64 this is `[va_lo, va_hi)` when <= 4 GiB; for PE32+ x86-64 this is the
    /// RVA range `[0x1000, size_of_image)` used by MSVC jump tables (`mov ecx, [rdx + rax*4 + RVA]`)!
    abs32_lo: u64,
    abs32_hi: u64,
    tx: BinSec,
    ro: Option<BinSec>,
    eh: Option<BinSec>,
    eh_hdr: Option<BinSec>,
    gcc_except: Option<BinSec>,
    /// Optional ELF `.gnu.hash` triple: `(gnu_hash, dynsym, dynstr)` for 0-byte derived synthesis.
    gnu_hash: Option<(BinSec, BinSec, BinSec)>,
    /// Optional Mach-O `LC_CODE_SIGNATURE` `(dataoff, datasize)` for 0-byte CodeDirectory SHA-256 synthesis.
    macho_codesig: Option<(usize, usize)>,
    /// Optional Mach-O Export Trie synthesis descriptor: `(exp_off, exp_sz, sym_off, sym_sz, str_off, str_sz, text_vmaddr)`
    macho_export_trie: Option<(usize, usize, usize, usize, usize, usize, u64)>,
    /// Optional Mach-O `LC_FUNCTION_STARTS` synthesis descriptor: `(fs_off, fs_sz, sym_off, sym_sz, text_vmaddr)`
    macho_func_starts: Option<(usize, usize, usize, usize, u64)>,
    /// Optional Mach-O `__DATA_CONST.__const` `(off, size)` for pointer canonicalization + Per-Stripe CDC
    macho_data_const: Option<(usize, usize)>,
    /// Optional Mach-O `nlist_64` v3 2-pass STAB cross-predictive codec: `(sym_off, sym_sz, str_off, str_sz)`
    macho_nlist_v3: Option<(usize, usize, usize, usize)>,
    /// Optional PE `.pdata` v3 hot-unwind sideband codec: `(pdata_off, pdata_sz)`
    pe_pdata_v3: Option<(usize, usize)>,
    /// Optional PE `UNWIND_INFO` canonicalization descriptor: `(rdata_rva, rdata_off, rdata_sz, pdata_off, pdata_sz)`
    pe_unwind: Option<(u32, usize, usize, usize, usize)>,
    /// Optional PE Export Directory AON/AOO synthesis descriptor: `(aon_off, aoo_off, n_names, rdata_rva, rdata_off, rdata_sz)`
    pe_export: Option<(usize, usize, usize, u32, usize, usize)>,
    /// Optional PE `.reloc` synthesis descriptor: `(reloc_off, reloc_sz, image_base, size_of_image, scan_secs)`
    pe_reloc: Option<PeRelocDesc>,
    /// Optional ELF `.rela.dyn` hot-dict sideband descriptor: `(off, size)`
    elf_rela_v2: Option<(usize, usize)>,
    pdata: Option<BinSec>,
    /// Linker tables eligible for `LKM1` in-place columnar delta-planing: `(lkm_kind, off, size, str_off, str_size)`
    lkm_tables: Vec<(u8, usize, usize, usize, usize)>,
    extra_cdc: Vec<(usize, usize)>,
}

pub struct CanonicalElf {
    pub body: Vec<u8>,
    pub sideband: Vec<u8>,
    pub tx_off: usize,
    pub tx_size: usize,
    pub ro_off: usize,
    pub ro_size: usize,
    /// Additional high-reuse canonical/string sections (e.g. `.eh_frame`, `.dynstr`, `__TEXT,__cstring`)
    /// to place in Per-Stripe Predecessor CDC (Zone 2) so they suffer zero solid-block amplification!
    pub extra_cdc: Vec<(usize, usize)>,
    /// When `order_invariant` (`OFS1`) is active, holds the exact `(rel_off, len)` spans of the
    /// deduplicated, lexicographically-sorted unique functions inside `body[tx_off..tx_off+tx_size]`
    /// so Zone 1 can use birthday-paradox-resistant 2-Tier Function-Aligned Chunking!
    pub oifs_fn_spans: Vec<(usize, usize)>,
}

/// Content-defined 2-Tier function-aligned chunker for `OFS1` sorted unique functions:
/// - Any function `>= solo_bytes` (default `1024 B`) becomes its own independent chunk (0% birthday-paradox loss!).
/// - Smaller functions accumulate until a content-defined cut (`blake3(fn)[0..4] < (len << 32) / small_avg`)
///   or `small_avg * 4` max length.
pub fn chunk_oifs_two_tier(
    sorted_text: &[u8],
    fn_spans: &[(usize, usize)],
    solo_bytes: usize,
    small_avg: usize,
) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(fn_spans.len() / 4);
    let mut cur_s = 0usize;
    let mut cur_l = 0usize;
    let small_max = (small_avg * 4).max(solo_bytes);
    for &(off, l) in fn_spans {
        if l >= solo_bytes {
            if cur_l > 0 {
                out.push((cur_s, cur_l));
                cur_l = 0;
            }
            out.push((off, l));
            continue;
        }
        if cur_l == 0 {
            cur_s = off;
        }
        cur_l += l;
        let h = blake3::hash(&sorted_text[off..off + l]);
        let r = u32::from_le_bytes(h.as_bytes()[0..4].try_into().unwrap()) as u64;
        let thresh = ((l as u64) << 32) / (small_avg as u64).max(1);
        if r < thresh || cur_l >= small_max {
            out.push((cur_s, cur_l));
            cur_l = 0;
        }
    }
    if cur_l > 0 {
        out.push((cur_s, cur_l));
    }
    out
}

/// Quick magic sniff to check if a file may be canonicalizable (ELF64 LE, Mach-O 64-bit ARM64, or Windows PE32+).
#[inline]
pub fn is_canonicalizable_magic(head: &[u8]) -> bool {
    if head.len() < 2 {
        return false;
    }
    if &head[0..2] == b"MZ" {
        return true;
    }
    if head.len() < 4 {
        return false;
    }
    &head[0..4] == b"\x7fELF" || head[0..4] == 0xfeed_facfu32.to_le_bytes()
}

pub fn try_canonicalize_elf_owned(data: Vec<u8>) -> Option<CanonicalElf> {
    try_canonicalize_elf_with_opts(data, false)
}

/// Canonicalize an ELF64, Mach-O ARM64, or Windows PE32+ binary in place.
/// When `order_invariant == true`, applies `OFS1` (BWT-style lexicographic function sorting via
/// `.eh_frame` FDE / PE `.pdata` function tables) to `.text` so chunking survives PGO/LTO/CGU
/// function reordering across releases!
pub fn try_canonicalize_elf_with_opts(data: Vec<u8>, order_invariant: bool) -> Option<CanonicalElf> {
    if data.len() < (1 << 20) {
        return None;
    }
    let pb = parse_elf64(&data)
        .or_else(|| parse_macho_arm64(&data))
        .or_else(|| parse_pe64(&data))?;
    // Extract exact function table BEFORE mutating `.eh_frame` or `.pdata` in place!
    let funcs_opt = if order_invariant {
        if let Some(eh) = pb.eh {
            extract_elf_eh_funcs(&data, eh, pb.tx)
        } else if let Some(pd) = pb.pdata {
            extract_pe_pdata_funcs(&data, pd, pb.tx)
        } else {
            None
        }
    } else {
        None
    };
    let lsda_spans_opt = if order_invariant {
        match (pb.eh, pb.gcc_except) {
            (Some(eh), Some(ge)) => extract_elf_lsda_spans(&data, eh, ge),
            _ => None,
        }
    } else {
        None
    };

    // For Mach-O `LC_CODE_SIGNATURE` and PE `.reloc`, verify against original uncanonicalized bytes BEFORE in-place mutation!
    let codesig_slots = if let Some((cs_off, cs_sz)) = pb.macho_codesig {
        find_macho_codesig_sha256_slots(&data, cs_off, cs_sz)
    } else {
        Vec::new()
    };
    let pe_reloc_patch = if let Some((roff, rsz, ib, soi, ref scan_secs)) = pb.pe_reloc {
        encode_pe_reloc_patch(&data, roff, rsz, ib, soi, scan_secs)
            .map(|payload| (roff, rsz, ib, soi, scan_secs.clone(), payload))
    } else {
        None
    };

    let mut ce = match pb.kind {
        BinKind::ElfX64 | BinKind::PeX64 => {
            canonicalize_x64_in_place(data, pb.va_lo, pb.va_hi, pb.abs32_lo, pb.abs32_hi, pb.tx, pb.ro)?
        }
        BinKind::ElfArm64 | BinKind::MachoArm64 | BinKind::PeArm64 => {
            canonicalize_arm64_in_place(data, pb.va_lo, pb.va_hi, pb.tx, pb.ro)?
        }
    };
    let mut extra = pb.extra_cdc;
    if let Some((dc_off, dc_sz)) = pb.macho_data_const {
        extra.push((dc_off, dc_sz));
    }
    // Apply LKM1 BEFORE mutating `.eh_frame` so `synthesize_eh_frame_hdr` reads the original `.eh_frame`!
    let macho_dc_arg = pb.macho_data_const.map(|(o, s)| (o, s, pb.va_lo, pb.va_hi));
    let pe_text_arg = if matches!(pb.kind, BinKind::PeX64) {
        Some((pb.tx.addr.wrapping_sub(pb.va_lo) as u32, pb.tx.off as usize, pb.tx.size as usize))
    } else {
        None
    };
    let lkm_tr_opt = {
        let mut tr_opt = apply_lkm_in_place(
            &mut ce.body,
            None,
            pb.eh,
            pb.eh_hdr,
            pb.gnu_hash,
            pb.macho_export_trie,
            pb.macho_func_starts,
            macho_dc_arg,
            pb.macho_nlist_v3,
            pb.pe_pdata_v3,
            pe_text_arg,
            pb.pe_unwind,
            pb.pe_export,
            pb.elf_rela_v2,
            None,
            &pb.lkm_tables,
        );
        let mut extra_recs = Vec::new();
        let mut added = 0u32;
        if let Some((roff, rsz, ib, soi, scan_secs, payload)) = pe_reloc_patch {
            if roff.saturating_add(rsz) <= ce.body.len() {
                ce.body[roff..roff + rsz].fill(0);
                extra_recs.push(LKM_KIND_PE_RELOC);
                extra_recs.extend_from_slice(&(roff as u64).to_le_bytes());
                extra_recs.extend_from_slice(&(rsz as u64).to_le_bytes());
                extra_recs.extend_from_slice(&ib.to_le_bytes());
                extra_recs.extend_from_slice(&soi.to_le_bytes());
                extra_recs.extend_from_slice(&(scan_secs.len() as u32).to_le_bytes());
                for (srva, soff, ssz) in scan_secs {
                    extra_recs.extend_from_slice(&srva.to_le_bytes());
                    extra_recs.extend_from_slice(&(soff as u64).to_le_bytes());
                    extra_recs.extend_from_slice(&(ssz as u64).to_le_bytes());
                }
                extra_recs.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                extra_recs.extend_from_slice(&payload);
                added += 1;
            }
        }
        // Scan read-only / string CDC sections for large (>= 16 KiB) strictly canonical Base64 blobs
        // and decode them in-place to `[decoded || zeros]`!
        let mut b64_ranges: Vec<(usize, usize)> = Vec::new();
        if ce.ro_size > 0 {
            b64_ranges.push((ce.ro_off, ce.ro_off + ce.ro_size));
        }
        for &(eo, esz) in &extra {
            if esz > 0 {
                b64_ranges.push((eo, eo + esz));
            }
        }
        let mut b64_excl: Vec<(usize, usize)> = Vec::new();
        for (boff, b64_len, dec_len) in apply_b64_inplace_on_ranges(&mut ce.body, &b64_ranges) {
            b64_excl.push((boff as usize, boff as usize + b64_len as usize));
            extra_recs.push(LKM_KIND_B64_INPLACE);
            extra_recs.extend_from_slice(&boff.to_le_bytes());
            extra_recs.extend_from_slice(&b64_len.to_le_bytes());
            extra_recs.extend_from_slice(&dec_len.to_le_bytes());
            added += 1;
        }
        // Scan read-only `.rodata`/`.rdata`/`__const` for monotonic integer lookup tables
        // (`u32[]`, `u16[]`, `(u32,u32)[]`, `(u16,u16)[]`) and delta-plane them IN PLACE!
        if ce.ro_size >= 4096 {
            if let Some(payload) = apply_mono_delta_inplace_on_range(
                &mut ce.body,
                ce.ro_off,
                ce.ro_off + ce.ro_size,
                &b64_excl,
            ) {
                extra_recs.push(LKM_KIND_MONO_DELTA_INPLACE);
                extra_recs.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                extra_recs.extend_from_slice(&payload);
                added += 1;
            }
        }
        for (arr_off, code_lim, page_sz, n_code) in codesig_slots {
            let ao = arr_off as usize;
            let alen = (n_code as usize) * 32;
            if ao.saturating_add(alen) <= ce.body.len() {
                ce.body[ao..ao + alen].fill(0);
                extra_recs.push(LKM_KIND_MACHO_CODESIG);
                extra_recs.extend_from_slice(&arr_off.to_le_bytes());
                extra_recs.extend_from_slice(&code_lim.to_le_bytes());
                extra_recs.extend_from_slice(&page_sz.to_le_bytes());
                extra_recs.extend_from_slice(&n_code.to_le_bytes());
                added += 1;
            }
        }
        if added > 0 {
            if let Some(mut tr) = tr_opt.take() {
                let prev_n = u32::from_le_bytes(tr[4..8].try_into().unwrap());
                tr[4..8].copy_from_slice(&(prev_n + added).to_le_bytes());
                tr.truncate(tr.len() - 8);
                tr.extend_from_slice(&extra_recs);
                let tot = (tr.len() + 8) as u32;
                tr.extend_from_slice(&tot.to_le_bytes());
                tr.extend_from_slice(MAGIC_LKM_TRAILER);
                tr_opt = Some(tr);
            } else {
                let tot = (8 + extra_recs.len() + 8) as u32;
                let mut tr = Vec::with_capacity(tot as usize);
                tr.extend_from_slice(MAGIC_LKM_TRAILER);
                tr.extend_from_slice(&added.to_le_bytes());
                tr.extend_from_slice(&extra_recs);
                tr.extend_from_slice(&tot.to_le_bytes());
                tr.extend_from_slice(MAGIC_LKM_TRAILER);
                tr_opt = Some(tr);
            }
        }
        tr_opt
    };
    let mut eh_sorted_in_place = false;
    if let Some(eh) = pb.eh {
        if let Some(tr) = canonicalize_eh_frame_in_place(&mut ce.body, eh) {
            ce.sideband.extend_from_slice(&tr);
            if order_invariant {
                if let Some(fde_spans) = extract_elf_fde_spans(&ce.body, eh) {
                    if let Some((sorted_eh_len, _, eh_ofs_tr)) = apply_oifs_in_place(&mut ce.body, eh, &fde_spans) {
                        ce.sideband.extend_from_slice(&eh_ofs_tr);
                        extra.push((eh.off as usize, sorted_eh_len));
                        eh_sorted_in_place = true;
                    }
                }
            }
            if !eh_sorted_in_place {
                extra.push((eh.off as usize, eh.size as usize));
            }
        }
    }
    if let (Some(ge), Some(lsda_spans)) = (pb.gcc_except, lsda_spans_opt) {
        if let Some((sorted_ge_len, _, ge_ofs_tr)) = apply_oifs_in_place(&mut ce.body, ge, &lsda_spans) {
            ce.sideband.extend_from_slice(&ge_ofs_tr);
            extra.push((ge.off as usize, sorted_ge_len));
        }
    }
    if let Some(funcs) = funcs_opt {
        if let Some((sorted_len, fn_spans, ofs_tr)) = apply_oifs_in_place(&mut ce.body, pb.tx, &funcs) {
            ce.sideband.extend_from_slice(&ofs_tr);
            ce.tx_size = sorted_len;
            ce.oifs_fn_spans = fn_spans;
        }
    }
    if let Some(lkm_tr) = lkm_tr_opt {
        ce.sideband.extend_from_slice(&lkm_tr);
    }
    ce.extra_cdc = extra;
    Some(ce)
}

/// Exact inverse reconstruction from `(canon_body, sideband)` -> original bit-identical ELF, Mach-O, or PE bytes.
pub fn reconstruct_elf(body: &mut [u8], sideband: &[u8]) -> Result<()> {
    if sideband.len() < 64 {
        bail!("truncated binary canonicalization sideband");
    }
    // 0. Peel optional `"LKM1"` trailer (applied after `EHF1` restores `.eh_frame`!).
    let (after_lkm, lkm_tr) = peel_lkm_trailer(sideband);
    // 1. Peel & restore optional `"OFS1"` order-invariant function stream trailer (restores original .text order)!
    let after_oifs = reconstruct_oifs_trailer(body, after_lkm)?;
    // 2. Peel & restore optional `"EHF1"` `.eh_frame` trailer if present!
    let core_sb = reconstruct_eh_frame_trailer(body, after_oifs)?;
    // 3. Restore `"LKM1"` phase A (columnar linker tables + `.eh_frame_hdr` + `.gnu.hash` + Mach-O export trie)!
    if let Some(lkm) = lkm_tr {
        apply_lkm_restore(body, lkm, false)?;
    }
    if core_sb.len() < 64 {
        bail!("truncated core binary canonicalization sideband");
    }
    if &core_sb[0..4] == MAGIC_ARM64_V3_SB {
        reconstruct_arm64_v3(body, core_sb)?;
    } else if &core_sb[0..4] == MAGIC_ARM64_V2_SB {
        reconstruct_arm64_v2(body, core_sb)?;
    } else if &core_sb[0..4] == MAGIC_ARM64_SB {
        reconstruct_arm64(body, core_sb)?;
    } else if &core_sb[0..4] == MAGIC_X64_V5_SB {
        reconstruct_x64_v4(body, core_sb, true)?;
    } else if &core_sb[0..4] == MAGIC_X64_V4_SB {
        reconstruct_x64_v4(body, core_sb, false)?;
    } else if &core_sb[0..4] == MAGIC_X64_V3_SB {
        reconstruct_x64_v3(body, core_sb)?;
    } else if &core_sb[0..4] == MAGIC_X64_V2_SB {
        reconstruct_x64_v2(body, core_sb)?;
    } else {
        reconstruct_x64(body, core_sb)?;
    }
    // 4. Restore `"LKM1"` phase B (Mach-O `LC_CODE_SIGNATURE` CodeDirectory SHA-256 page hashes
    //    computed in parallel over the fully-restored `[0..code_limit)` binary!).
    if let Some(lkm) = lkm_tr {
        apply_lkm_restore(body, lkm, true)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn u32(&mut self) -> u32 {
            self.next() as u32
        }
        fn byte(&mut self) -> u8 {
            (self.next() >> 24) as u8
        }
    }

    #[test]
    fn randomized_x64_and_arm64_canonicalization_bit_exact_roundtrip() {
        let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
        // 1. Fuzz 32 randomized x86-64 `.text` + `.rodata` slices (including literal sentinels,
        //    near & far JMP/Jcc, CALL, RIP-rel, VEX/REX prefixes, and pure random bytes!)
        for case in 0..32 {
            let tx_sz = 4096 + (case % 5) * 1024;
            let ro_sz = 2048;
            let mut orig = vec![0u8; 64 + tx_sz + ro_sz];
            for b in &mut orig[64..] {
                *b = rng.byte();
            }
            // Inject deliberate edge-case patterns (sentinels, E8/E9/0F 8x, ModRM RIP-rel)
            for k in (0..tx_sz - 16).step_by(64) {
                let o = 64 + k;
                match (k / 64 + case) % 5 {
                    0 => {
                        orig[o] = 0xE8;
                        orig[o + 1..o + 5].copy_from_slice(&rng.u32().to_le_bytes());
                    }
                    1 => {
                        orig[o] = 0xE9;
                        let rel = if (k & 64) == 0 { FAR_BR_SENTINEL32 } else { 100_000 };
                        orig[o + 1..o + 5].copy_from_slice(&rel.to_le_bytes());
                    }
                    2 => {
                        orig[o] = 0x0F;
                        orig[o + 1] = 0x84;
                        let rel = if (k & 64) == 0 { FAR_BR_SENTINEL32 } else { -80_000 };
                        orig[o + 2..o + 6].copy_from_slice(&rel.to_le_bytes());
                    }
                    3 => {
                        orig[o] = 0x68; // push imm32 = literal ABS_SENTINEL32
                        orig[o + 1..o + 5].copy_from_slice(&ABS_SENTINEL32.to_le_bytes());
                    }
                    _ => {
                        orig[o..o + 3].copy_from_slice(&[0x48, 0x8D, 0x05]);
                        orig[o + 3..o + 7].copy_from_slice(&rng.u32().to_le_bytes());
                    }
                }
            }
            // Inject literal ABS_SENTINEL64 & in-range pointers in .rodata
            let ro_off = 64 + tx_sz;
            orig[ro_off..ro_off + 8].copy_from_slice(&ABS_SENTINEL64.to_le_bytes());
            orig[ro_off + 8..ro_off + 16].copy_from_slice(&0x0040_2000u64.to_le_bytes());

            let tx = BinSec { addr: 0x0040_1000, off: 64, size: tx_sz as u64 };
            let ro = BinSec { addr: 0x0040_1000 + tx_sz as u64, off: ro_off as u64, size: ro_sz as u64 };
            let mut ce = canonicalize_x64_in_place(
                orig.clone(),
                0x0040_0000,
                0x0050_0000,
                0x0040_0000,
                0x0050_0000,
                tx,
                Some(ro),
            )
            .expect("x64 canon");
            reconstruct_elf(&mut ce.body, &ce.sideband).expect("x64 recon");
            assert_eq!(ce.body, orig, "x64 fuzz case {case} bit-exact mismatch");
        }

        // 2. Fuzz 32 randomized ARM64 `.text` + `.rodata` slices (including literal ARM64_FAR_B_SENTINEL,
        //    near & far B, BL, ADRP + ADD/LDR/STR pairs, SIMD loads, and pure random 32-bit words!)
        for case in 0..32 {
            let tx_sz = 4096 + (case % 5) * 1024;
            let ro_sz = 2048;
            let mut orig = vec![0u8; 64 + tx_sz + ro_sz];
            for b in &mut orig[64..] {
                *b = rng.byte();
            }
            for k in (0..tx_sz - 16).step_by(32) {
                let o = 64 + k;
                // ADRP x3, page; ADD x3, x3, #imm12; B far/sentinel; BL target
                let adrp = 0x9000_0003u32 | ((rng.u32() & 0x7FFFF) << 5) | ((rng.u32() & 3) << 29);
                let add = 0x9100_0063u32 | ((rng.u32() & 0xFFF) << 10);
                let b_ins = 0x1400_0000u32
                    | if (k & 32) == 0 { ARM64_FAR_B_SENTINEL } else { rng.u32() & 0x03FF_FFFF };
                let bl_ins = 0x9400_0000u32 | (rng.u32() & 0x03FF_FFFF);
                orig[o..o + 4].copy_from_slice(&adrp.to_le_bytes());
                orig[o + 4..o + 8].copy_from_slice(&add.to_le_bytes());
                orig[o + 8..o + 12].copy_from_slice(&b_ins.to_le_bytes());
                orig[o + 12..o + 16].copy_from_slice(&bl_ins.to_le_bytes());
            }
            let ro_off = 64 + tx_sz;
            orig[ro_off..ro_off + 8].copy_from_slice(&ABS_SENTINEL64.to_le_bytes());
            orig[ro_off + 8..ro_off + 16].copy_from_slice(&0x1_0000_2000u64.to_le_bytes());

            let tx = BinSec { addr: 0x1_0000_1000, off: 64, size: tx_sz as u64 };
            let ro = BinSec { addr: 0x1_0000_1000 + tx_sz as u64, off: ro_off as u64, size: ro_sz as u64 };
            let mut ce = canonicalize_arm64_in_place(
                orig.clone(),
                0x1_0000_0000,
                0x1_0010_0000,
                tx,
                Some(ro),
            )
            .expect("arm64 canon");
            reconstruct_elf(&mut ce.body, &ce.sideband).expect("arm64 recon");
            assert_eq!(ce.body, orig, "arm64 fuzz case {case} bit-exact mismatch");
        }
    }

    #[test]
    fn randomized_hot_streams_base64_and_monotonic_tables_bit_exact() {
        let mut rng = XorShift64(0xDEAD_BEEF_9988_7766);

        // 1. Hot u32/u64 target-dict codecs across skewed, uniform, tiny, and high-cardinality distributions
        for n in [0usize, 1, 17, 511, 512, 2048, 8192] {
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                let v = match i % 4 {
                    0 => 0x0040_0000u32 + (rng.u32() % 32) * 16,
                    1 => 0x0040_0000u32 + (rng.u32() % 500) * 8,
                    2 => 0x0080_0000u32.wrapping_add(i as u32 * 13),
                    _ => rng.u32(),
                };
                vals.push(v);
            }
            let mut enc = Vec::new();
            encode_hot_u32_stream(&mut enc, &vals, 3);
            let mut pos = 0usize;
            let dec = decode_hot_u32_stream(&enc, &mut pos, n).unwrap();
            assert_eq!(pos, enc.len());
            assert_eq!(dec, vals);

            let vals64: Vec<u64> = vals.iter().map(|&v| 0x0000_0001_0000_0000u64 + (v as u64 & 0x0FFF_FFFF)).collect();
            let mut enc64 = Vec::new();
            encode_hot_u64_stream(&mut enc64, &vals64);
            let mut pos64 = 0usize;
            let dec64 = decode_hot_u64_stream(&enc64, &mut pos64, n).unwrap();
            assert_eq!(pos64, enc64.len());
            assert_eq!(dec64, vals64);
        }

        // 2. Strict Base64 in-place round-trip for all 3 padding lengths (rem 0, 1, 2) + random framing
        for rem in 0..3usize {
            let raw_len = 15_000 + rem;
            let raw: Vec<u8> = (0..raw_len).map(|_| rng.byte()).collect();
            let b64_len = raw_len.div_ceil(3) * 4;
            let mut b64 = vec![0u8; b64_len];
            b64_encode_into(&raw, &mut b64).unwrap();
            let mut body = vec![0u8; 128];
            body.extend_from_slice(&b64);
            body.extend_from_slice(&[0u8; 128]);
            let orig = body.clone();
            let hits = apply_b64_inplace_on_ranges(&mut body, &[(0, orig.len())]);
            assert_eq!(hits.len(), 1);
            assert_ne!(body, orig);
            for (off, bl, dl) in hits {
                let dec = body[off as usize..off as usize + dl as usize].to_vec();
                b64_encode_into(&dec, &mut body[off as usize..off as usize + bl as usize]).unwrap();
            }
            assert_eq!(body, orig, "base64 roundtrip mismatch for rem={rem}");
        }

        // 3. Monotonic integer table delta-planing across all 4 modes (u32[], u16[], (u32,u32)[], (u16,u16)[])
        //    plus interleaved ABS_SENTINEL64 slots that MUST remain untouched!
        let mut body = vec![0xAAu8; 64];
        // u32[] (200 entries)
        let mut acc32 = 0x1000u32;
        for _ in 0..200 {
            acc32 += 1 + (rng.u32() % 500);
            body.extend_from_slice(&acc32.to_le_bytes());
        }
        // Sentinel divider
        while !body.len().is_multiple_of(8) { body.push(0xBB); }
        let sent_pos = body.len();
        body.extend_from_slice(&ABS_SENTINEL64.to_le_bytes());
        // u16[] (200 entries)
        let mut acc16 = 100u16;
        for _ in 0..200 {
            acc16 = acc16.saturating_add(1 + (rng.u32() % 30) as u16);
            body.extend_from_slice(&acc16.to_le_bytes());
        }
        body.extend_from_slice(&[0xFF; 16]);
        // (u32, u32)[] at phase 4 (150 entries)
        body.extend_from_slice(&[0x77; 4]);
        let mut pk32 = 5000u32;
        for _ in 0..150 {
            pk32 += 1 + (rng.u32() % 400);
            body.extend_from_slice(&pk32.to_le_bytes());
            body.extend_from_slice(&rng.u32().to_le_bytes());
        }
        body.extend_from_slice(&[0xEE; 18]);
        // (u16, u16)[] at phase 2 (150 entries)
        let mut pk16 = 50u16;
        for _ in 0..150 {
            pk16 = pk16.saturating_add(1 + (rng.u32() % 20) as u16);
            body.extend_from_slice(&pk16.to_le_bytes());
            body.extend_from_slice(&(rng.u32() as u16).to_le_bytes());
        }
        let orig = body.clone();
        let payload = apply_mono_delta_inplace_on_range(&mut body, 0, orig.len(), &[]).expect("mono runs");
        assert_eq!(&body[sent_pos..sent_pos + 8], &ABS_SENTINEL64.to_le_bytes());
        assert_ne!(body, orig);
        restore_mono_delta_inplace(&mut body, &payload).unwrap();
        assert_eq!(body, orig, "mono delta roundtrip mismatch");
    }

    #[test]
    fn randomized_malformed_sidebands_never_panic() {
        let mut rng = XorShift64(0x1122_3344_5566_7788);
        let magics: [&[u8; 4]; 12] = [
            b"ECX2", b"ECX3", b"ECX4", b"ECX5", b"ECA1", b"ECA2", b"ECA3",
            b"EHF1", b"EHF2", b"EHF3", b"OFS3", b"LKM1",
        ];
        for i in 0..200 {
            let mut body = vec![0x90u8; 512];
            let sb_len = 16 + (rng.u32() as usize % 256);
            let mut sb = vec![0u8; sb_len];
            for b in &mut sb {
                *b = rng.byte();
            }
            let m = magics[i % magics.len()];
            sb[0..4].copy_from_slice(m);
            if i % 3 == 0 && sb_len >= 16 {
                let tlen = (sb_len as u32).to_le_bytes();
                sb[sb_len - 8..sb_len - 4].copy_from_slice(&tlen);
                sb[sb_len - 4..sb_len].copy_from_slice(m);
            }
            // Must return Ok or Err without ever panicking or doing OOB access!
            let _ = reconstruct_elf(&mut body, &sb);
        }
    }
}

