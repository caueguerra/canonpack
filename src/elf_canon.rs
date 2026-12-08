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

fn parse_elf64(data: &[u8]) -> Option<ParsedBin> {
    if data.len() < 64 || &data[0..4] != b"\x7fELF" || data[4] != 2 || data[5] != 1 {
        return None;
    }
    let e_machine = u16::from_le_bytes(data[18..20].try_into().ok()?);
    let kind = match e_machine {
        62 => BinKind::ElfX64,
        183 => BinKind::ElfArm64,
        _ => return None,
    };
    let e_shoff = u64::from_le_bytes(data[40..48].try_into().ok()?) as usize;
    let e_shentsize = u16::from_le_bytes(data[58..60].try_into().ok()?) as usize;
    let e_shnum = u16::from_le_bytes(data[60..62].try_into().ok()?) as usize;
    let e_shstrndx = u16::from_le_bytes(data[62..64].try_into().ok()?) as usize;
    if e_shentsize < 64 || e_shnum == 0 || e_shstrndx >= e_shnum {
        return None;
    }
    if e_shoff.checked_add(e_shnum.checked_mul(e_shentsize)?)? > data.len() {
        return None;
    }

    let shstr_h = &data[e_shoff + e_shstrndx * e_shentsize..e_shoff + (e_shstrndx + 1) * e_shentsize];
    let str_off = u64::from_le_bytes(shstr_h[24..32].try_into().ok()?) as usize;
    let str_sz = u64::from_le_bytes(shstr_h[32..40].try_into().ok()?) as usize;
    if str_off.checked_add(str_sz)? > data.len() {
        return None;
    }
    let strtab = &data[str_off..str_off + str_sz];

    let mut va_lo = u64::MAX;
    let mut va_hi = 0u64;
    let mut text: Option<BinSec> = None;
    let mut rodata: Option<BinSec> = None;
    let mut eh_frame: Option<BinSec> = None;
    let mut eh_hdr: Option<BinSec> = None;
    let mut gcc_except: Option<BinSec> = None;
    let mut gnu_hash_sec: Option<BinSec> = None;
    let mut dynsym_sec: Option<BinSec> = None;
    let mut dynstr_sec: Option<BinSec> = None;
    let mut elf_rela_v2: Option<(usize, usize)> = None;
    let mut elf_relro: Option<(usize, usize)> = None;
    let mut lkm_tables: Vec<(u8, usize, usize, usize, usize)> = Vec::new();
    let mut extra_cdc: Vec<(usize, usize)> = Vec::new();

    for i in 0..e_shnum {
        let h = &data[e_shoff + i * e_shentsize..e_shoff + (i + 1) * e_shentsize];
        let sh_name = u32::from_le_bytes(h[0..4].try_into().ok()?) as usize;
        let sh_type = u32::from_le_bytes(h[4..8].try_into().ok()?);
        let sh_flags = u64::from_le_bytes(h[8..16].try_into().ok()?);
        let sh_addr = u64::from_le_bytes(h[16..24].try_into().ok()?);
        let sh_off = u64::from_le_bytes(h[24..32].try_into().ok()?);
        let sh_size = u64::from_le_bytes(h[32..40].try_into().ok()?);
        let sh_link = u32::from_le_bytes(h[40..44].try_into().ok()?) as usize;

        if (sh_flags & 2) != 0 && sh_addr >= 0x40_0000 && sh_addr.saturating_add(sh_size) < 0x8000_0000 {
            va_lo = va_lo.min(sh_addr);
            va_hi = va_hi.max(sh_addr + sh_size);
        }
        if sh_type != 8 && sh_size >= 4096 && (sh_off as usize).saturating_add(sh_size as usize) <= data.len() && sh_name < strtab.len() {
            let end = strtab[sh_name..].iter().position(|&b| b == 0).map(|p| sh_name + p).unwrap_or(strtab.len());
            if let Ok(nm) = std::str::from_utf8(&strtab[sh_name..end]) {
                if sh_type == 1 && nm == ".text" {
                    text = Some(BinSec { addr: sh_addr, off: sh_off, size: sh_size });
                } else if sh_type == 1 && nm == ".rodata" {
                    rodata = Some(BinSec { addr: sh_addr, off: sh_off, size: sh_size });
                } else if sh_type == 1 && nm == ".eh_frame" && sh_size >= 64 * 1024 {
                    eh_frame = Some(BinSec { addr: sh_addr, off: sh_off, size: sh_size });
                } else if sh_type == 1 && nm == ".eh_frame_hdr" && sh_size >= 16 * 1024 {
                    eh_hdr = Some(BinSec { addr: sh_addr, off: sh_off, size: sh_size });
                } else if sh_type == 1 && nm == ".gcc_except_table" && sh_size >= 64 * 1024 {
                    gcc_except = Some(BinSec { addr: sh_addr, off: sh_off, size: sh_size });
                } else if sh_type == 0x6fff_fff6 && nm == ".gnu.hash" && sh_size >= 16 * 1024 {
                    gnu_hash_sec = Some(BinSec { addr: sh_addr, off: sh_off, size: sh_size });
                } else if sh_type == 1 && nm == ".data.rel.ro" && sh_size >= 256 * 1024 {
                    // Canonicalize 64-bit in-place pointers (DT_RELR / vtables) via LKM1 `DATA_CONST_PTRS`
                    // + route into Per-Stripe CDC (recovers 100% of `.data.rel.ro` v1->v2 while shrinking full!).
                    elf_relro = Some((sh_off as usize, sh_size as usize));
                } else if sh_type == 4 && nm == ".rela.dyn" && sh_size >= 64 * 1024 && sh_size.is_multiple_of(24) {
                    elf_rela_v2 = Some((sh_off as usize, sh_size as usize));
                } else if (sh_type == 2 || sh_type == 11) && (nm == ".symtab" || nm == ".dynsym") {
                    if nm == ".dynsym" {
                        dynsym_sec = Some(BinSec { addr: sh_addr, off: sh_off, size: sh_size });
                    }
                    if sh_size >= 64 * 1024 && sh_size.is_multiple_of(24) {
                        let (st_off, st_sz) = if sh_link < e_shnum {
                            let lh = &data[e_shoff + sh_link * e_shentsize..e_shoff + (sh_link + 1) * e_shentsize];
                            let lo = u64::from_le_bytes(lh[24..32].try_into().ok()?) as usize;
                            let ls = u64::from_le_bytes(lh[32..40].try_into().ok()?) as usize;
                            if lo.saturating_add(ls) <= data.len() { (lo, ls) } else { (0, 0) }
                        } else {
                            (0, 0)
                        };
                        if st_sz > 0 {
                            lkm_tables.push((LKM_KIND_ELF_SYM_V2, sh_off as usize, sh_size as usize, st_off, st_sz));
                        } else {
                            lkm_tables.push((LKM_KIND_ELF_SYM, sh_off as usize, sh_size as usize, 0, 0));
                        }
                    }
                } else if sh_type == 3 && (nm == ".dynstr" || nm == ".strtab") {
                    if nm == ".dynstr" {
                        dynstr_sec = Some(BinSec { addr: sh_addr, off: sh_off, size: sh_size });
                    }
                    if sh_size >= 512 * 1024 {
                        extra_cdc.push((sh_off as usize, sh_size as usize));
                    }
                }
            }
        }
    }
    let tx = text?;
    if va_lo >= va_hi {
        va_lo = 0;
        va_hi = 0;
    }
    let gnu_hash = match (gnu_hash_sec, dynsym_sec, dynstr_sec) {
        (Some(gh), Some(ds), Some(st)) => Some((gh, ds, st)),
        _ => None,
    };
    Some(ParsedBin {
        kind,
        va_lo,
        va_hi,
        abs32_lo: va_lo,
        abs32_hi: va_hi,
        tx,
        ro: rodata,
        eh: eh_frame,
        eh_hdr,
        gcc_except,
        gnu_hash,
        macho_codesig: None,
        macho_export_trie: None,
        macho_func_starts: None,
        macho_data_const: elf_relro,
        macho_nlist_v3: None,
        pe_pdata_v3: None,
        pe_unwind: None,
        pe_export: None,
        pe_reloc: None,
        elf_rela_v2,
        pdata: None,
        lkm_tables,
        extra_cdc,
    })
}

fn parse_macho_arm64(data: &[u8]) -> Option<ParsedBin> {
    if data.len() < 32 {
        return None;
    }
    let magic = u32::from_le_bytes(data[0..4].try_into().ok()?);
    let cputype = u32::from_le_bytes(data[4..8].try_into().ok()?);
    if magic != 0xfeed_facf || cputype != 0x0100_000c {
        return None; // MH_MAGIC_64 + CPU_TYPE_ARM64
    }
    let ncmds = u32::from_le_bytes(data[16..20].try_into().ok()?) as usize;
    let sizeofcmds = u32::from_le_bytes(data[20..24].try_into().ok()?) as usize;
    if 32usize.checked_add(sizeofcmds)? > data.len() {
        return None;
    }

    let mut va_lo = u64::MAX;
    let mut va_hi = 0u64;
    let mut text_vmaddr = 0x1_0000_0000u64;
    let mut text: Option<BinSec> = None;
    let mut rodata: Option<BinSec> = None;
    let mut macho_codesig: Option<(usize, usize)> = None;
    let mut macho_data_const: Option<(usize, usize)> = None;
    let mut macho_nlist_v3: Option<(usize, usize, usize, usize)> = None;
    let mut symtab_loc: Option<(usize, usize, usize, usize)> = None;
    let mut export_loc: Option<(usize, usize)> = None;
    let mut fstarts_loc: Option<(usize, usize)> = None;
    let mut lkm_tables: Vec<(u8, usize, usize, usize, usize)> = Vec::new();
    let mut extra_cdc: Vec<(usize, usize)> = Vec::new();

    let mut off = 32usize;
    for _ in 0..ncmds {
        if off + 8 > data.len() {
            break;
        }
        let cmd = u32::from_le_bytes(data[off..off + 4].try_into().ok()?);
        let cmdsize = u32::from_le_bytes(data[off + 4..off + 8].try_into().ok()?) as usize;
        if cmdsize < 8 || off + cmdsize > data.len() {
            break;
        }
        if cmd == 0x19 && cmdsize >= 72 {
            // LC_SEGMENT_64
            let segname = &data[off + 8..off + 24];
            let vmaddr = u64::from_le_bytes(data[off + 24..off + 32].try_into().ok()?);
            let vmsize = u64::from_le_bytes(data[off + 32..off + 40].try_into().ok()?);
            let nsects = u32::from_le_bytes(data[off + 64..off + 68].try_into().ok()?) as usize;
            if segname.starts_with(b"__TEXT\0") {
                text_vmaddr = vmaddr;
            }
            if !segname.starts_with(b"__PAGEZERO") && vmsize > 0 && vmaddr < 0x0001_0000_0000_0000 {
                if vmaddr > 0 {
                    va_lo = va_lo.min(vmaddr);
                }
                va_hi = va_hi.max(vmaddr.saturating_add(vmsize));
            }
            let mut soff = off + 72;
            for _ in 0..nsects {
                if soff + 80 > off + cmdsize {
                    break;
                }
                let secname = &data[soff..soff + 16];
                let segnm = &data[soff + 16..soff + 32];
                let addr = u64::from_le_bytes(data[soff + 32..soff + 40].try_into().ok()?);
                let size = u64::from_le_bytes(data[soff + 40..soff + 48].try_into().ok()?);
                let foff = u32::from_le_bytes(data[soff + 48..soff + 52].try_into().ok()?) as u64;
                if size >= 4096 && (foff as usize).saturating_add(size as usize) <= data.len() {
                    if segnm.starts_with(b"__TEXT\0") && secname.starts_with(b"__text\0") {
                        text = Some(BinSec { addr, off: foff, size });
                    } else if segnm.starts_with(b"__TEXT\0") && secname.starts_with(b"__const\0") {
                        rodata = Some(BinSec { addr, off: foff, size });
                    } else if segnm.starts_with(b"__TEXT\0") && (secname.starts_with(b"__cstring\0") || secname.starts_with(b"__ustring\0")) && size >= 512 * 1024 {
                        extra_cdc.push((foff as usize, size as usize));
                    } else if segnm.starts_with(b"__DATA_CONST\0") && secname.starts_with(b"__const\0") && size >= 256 * 1024 {
                        macho_data_const = Some((foff as usize, size as usize));
                    }
                }
                soff += 80;
            }
        } else if cmd == 0x02 && cmdsize >= 24 {
            // LC_SYMTAB:
            //   1. Route large __LINKEDIT string table (>= 512 KiB) into Per-Stripe CDC
            //   2. Predictive columnar delta-plane large nlist_64 table (>= 64 KiB) in place via LKM1!
            let symoff = u32::from_le_bytes(data[off + 8..off + 12].try_into().ok()?) as usize;
            let nsyms = u32::from_le_bytes(data[off + 12..off + 16].try_into().ok()?) as usize;
            let symsz = nsyms.saturating_mul(16);
            let stroff = u32::from_le_bytes(data[off + 16..off + 20].try_into().ok()?) as usize;
            let strsize = u32::from_le_bytes(data[off + 20..off + 24].try_into().ok()?) as usize;
            let str_ok = strsize > 0 && stroff.saturating_add(strsize) <= data.len();
            if symsz >= 64 * 1024 && symoff.saturating_add(symsz) <= data.len() {
                if str_ok {
                    macho_nlist_v3 = Some((symoff, symsz, stroff, strsize));
                } else {
                    lkm_tables.push((LKM_KIND_MACHO_NLIST, symoff, symsz, 0, 0));
                }
            }
            if symsz > 0 && symoff.saturating_add(symsz) <= data.len() && str_ok {
                symtab_loc = Some((symoff, symsz, stroff, strsize));
            }
            if strsize >= 512 * 1024 && stroff.saturating_add(strsize) <= data.len() {
                extra_cdc.push((stroff, strsize));
            }
        } else if (cmd == 0x8000_0022 || cmd == 0x22) && cmdsize >= 48 {
            // LC_DYLD_INFO / LC_DYLD_INFO_ONLY: export trie at fields [8], [9] (bytes 40..48)
            let eoff = u32::from_le_bytes(data[off + 40..off + 44].try_into().ok()?) as usize;
            let esz = u32::from_le_bytes(data[off + 44..off + 48].try_into().ok()?) as usize;
            if esz >= 4096 && eoff.saturating_add(esz) <= data.len() {
                export_loc = Some((eoff, esz));
            }
        } else if cmd == 0x8000_0033 && cmdsize >= 16 {
            // LC_DYLD_EXPORTS_TRIE
            let eoff = u32::from_le_bytes(data[off + 8..off + 12].try_into().ok()?) as usize;
            let esz = u32::from_le_bytes(data[off + 12..off + 16].try_into().ok()?) as usize;
            if esz >= 4096 && eoff.saturating_add(esz) <= data.len() {
                export_loc = Some((eoff, esz));
            }
        } else if cmd == 0x26 && cmdsize >= 16 {
            // LC_FUNCTION_STARTS: zero-byte/tiny-patch synthesis from LC_SYMTAB nlist_64!
            let foff = u32::from_le_bytes(data[off + 8..off + 12].try_into().ok()?) as usize;
            let fsz = u32::from_le_bytes(data[off + 12..off + 16].try_into().ok()?) as usize;
            if fsz >= 4096 && foff.saturating_add(fsz) <= data.len() {
                fstarts_loc = Some((foff, fsz));
            }
        } else if cmd == 0x1D && cmdsize >= 16 {
            // LC_CODE_SIGNATURE: zero-byte derived SHA-256 CodeDirectory page hash recomputation!
            let doff = u32::from_le_bytes(data[off + 8..off + 12].try_into().ok()?) as usize;
            let dsz = u32::from_le_bytes(data[off + 12..off + 16].try_into().ok()?) as usize;
            if dsz >= 64 && doff.saturating_add(dsz) <= data.len() {
                macho_codesig = Some((doff, dsz));
            }
        }
        off += cmdsize;
    }
    let tx = text?;
    if va_lo == u64::MAX {
        va_lo = 0x1000;
    }
    if va_lo >= va_hi {
        va_lo = 0;
        va_hi = 0;
    }
    let macho_export_trie = match (export_loc, symtab_loc) {
        (Some((eo, es)), Some((syo, sys, sto, sts))) => Some((eo, es, syo, sys, sto, sts, text_vmaddr)),
        _ => None,
    };
    let macho_func_starts = match (fstarts_loc, symtab_loc) {
        (Some((fo, fs)), Some((syo, sys, _, _))) => Some((fo, fs, syo, sys, text_vmaddr)),
        _ => None,
    };
    Some(ParsedBin {
        kind: BinKind::MachoArm64,
        va_lo,
        va_hi,
        abs32_lo: 0,
        abs32_hi: 0,
        tx,
        ro: rodata,
        eh: None,
        eh_hdr: None,
        gcc_except: None,
        gnu_hash: None,
        macho_codesig,
        macho_export_trie,
        macho_func_starts,
        macho_data_const,
        macho_nlist_v3,
        pe_pdata_v3: None,
        pe_unwind: None,
        pe_export: None,
        pe_reloc: None,
        elf_rela_v2: None,
        pdata: None,
        lkm_tables,
        extra_cdc,
    })
}

/// Parse Windows PE/COFF PE32+ (64-bit) executables & DLLs (`MZ` + `PE\0\0`, x86-64 `0x8664` or ARM64 `0xAA64`).
/// Extracts `.text`, `.rdata`, and any large `.rsrc` (`>= 512 KiB`) for Per-Stripe CDC, plus exact
/// `[image_base, image_base + size_of_image)` virtual address bounds for pointer canonicalization.
fn parse_pe64(data: &[u8]) -> Option<ParsedBin> {
    if data.len() < 0x100 || &data[0..2] != b"MZ" {
        return None;
    }
    let pe_off = u32::from_le_bytes(data[0x3C..0x40].try_into().ok()?) as usize;
    if pe_off.checked_add(24)? > data.len() || &data[pe_off..pe_off + 4] != b"PE\0\0" {
        return None;
    }
    let coff = pe_off + 4;
    let machine = u16::from_le_bytes(data[coff..coff + 2].try_into().ok()?);
    let kind = match machine {
        0x8664 => BinKind::PeX64,
        0xAA64 => BinKind::PeArm64,
        _ => return None,
    };
    let n_sects = u16::from_le_bytes(data[coff + 2..coff + 4].try_into().ok()?) as usize;
    let opt_sz = u16::from_le_bytes(data[coff + 16..coff + 18].try_into().ok()?) as usize;
    if n_sects == 0 || n_sects > 256 || opt_sz < 64 {
        return None;
    }
    let opt_off = coff + 20;
    let sec_off = opt_off.checked_add(opt_sz)?;
    if sec_off.checked_add(n_sects.checked_mul(40)?)? > data.len() {
        return None;
    }
    let opt_magic = u16::from_le_bytes(data[opt_off..opt_off + 2].try_into().ok()?);
    if opt_magic != 0x020B {
        return None; // PE32+ (64-bit) only
    }
    let image_base = u64::from_le_bytes(data[opt_off + 24..opt_off + 32].try_into().ok()?);
    let size_of_image = u32::from_le_bytes(data[opt_off + 56..opt_off + 60].try_into().ok()?) as u64;
    if size_of_image == 0 {
        return None;
    }
    let va_lo = image_base;
    let va_hi = image_base.saturating_add(size_of_image);

    let mut text: Option<BinSec> = None;
    let mut rodata: Option<BinSec> = None;
    let mut rdata_rva = 0u32;
    let mut pdata: Option<BinSec> = None;
    let mut pe_pdata_v3: Option<(usize, usize)> = None;
    let mut reloc_sec: Option<(u32, usize, usize)> = None;
    let mut scan_secs: Vec<(u32, usize, usize)> = Vec::new();
    let lkm_tables: Vec<(u8, usize, usize, usize, usize)> = Vec::new();
    let mut extra_cdc: Vec<(usize, usize)> = Vec::new();

    for i in 0..n_sects {
        let h = &data[sec_off + i * 40..sec_off + (i + 1) * 40];
        let name = &h[0..8];
        let v_size = u32::from_le_bytes(h[8..12].try_into().ok()?) as u64;
        let v_addr = u32::from_le_bytes(h[12..16].try_into().ok()?) as u64;
        let raw_sz = u32::from_le_bytes(h[16..20].try_into().ok()?) as u64;
        let raw_ptr = u32::from_le_bytes(h[20..24].try_into().ok()?) as u64;
        let chars = u32::from_le_bytes(h[36..40].try_into().ok()?);
        let eff_sz = raw_sz.min(if v_size > 0 { v_size } else { raw_sz });
        if eff_sz < 4096 || (raw_ptr as usize).saturating_add(eff_sz as usize) > data.len() {
            continue;
        }
        let va = image_base.wrapping_add(v_addr);
        if text.is_none() && (name.starts_with(b".text\0") || name == b".text\0\0\0" || (chars & 0x2000_0020) == 0x2000_0020) {
            text = Some(BinSec { addr: va, off: raw_ptr, size: eff_sz });
        } else if rodata.is_none() && (name.starts_with(b".rdata\0") || name == b".rdata\0\0") {
            rodata = Some(BinSec { addr: va, off: raw_ptr, size: eff_sz });
            rdata_rva = v_addr as u32;
            scan_secs.push((v_addr as u32, raw_ptr as usize, eff_sz as usize));
        } else if name.starts_with(b".data\0") || name == b".data\0\0\0" {
            scan_secs.push((v_addr as u32, raw_ptr as usize, eff_sz as usize));
        } else if pdata.is_none() && (name.starts_with(b".pdata\0") || name == b".pdata\0\0") {
            pdata = Some(BinSec { addr: image_base, off: raw_ptr, size: eff_sz });
            if eff_sz >= 64 * 1024 {
                pe_pdata_v3 = Some((raw_ptr as usize, eff_sz as usize));
            }
        } else if reloc_sec.is_none() && (name.starts_with(b".reloc\0") || name == b".reloc\0\0") && eff_sz >= 8192 {
            reloc_sec = Some((v_addr as u32, raw_ptr as usize, eff_sz as usize));
        } else if name.starts_with(b".rsrc\0") && eff_sz >= 512 * 1024 {
            extra_cdc.push((raw_ptr as usize, eff_sz as usize));
        }
    }
    let tx = text?;
    let mut pe_reloc = None;
    if let Some((rrva, roff, rsz)) = reloc_sec {
        if opt_sz >= 160 && opt_off + 160 <= data.len() && !scan_secs.is_empty() {
            let dd_rva = u32::from_le_bytes(data[opt_off + 152..opt_off + 156].try_into().ok()?);
            let dd_sz = u32::from_le_bytes(data[opt_off + 156..opt_off + 160].try_into().ok()?) as usize;
            if dd_rva == rrva && dd_sz >= 4096 && dd_sz <= rsz && roff.saturating_add(dd_sz) <= data.len() {
                pe_reloc = Some((roff, dd_sz, image_base, size_of_image, scan_secs));
            }
        }
    }
    let pe_unwind = match (rodata, pdata) {
        (Some(ro), Some(pd)) if ro.size >= 64 * 1024 && pd.size >= 64 * 1024 => {
            Some((rdata_rva, ro.off as usize, ro.size as usize, pd.off as usize, pd.size as usize))
        }
        _ => None,
    };
    let mut pe_export = None;
    if let Some(ro) = rodata {
        if opt_sz >= 120 && opt_off + 120 <= data.len() {
            let exp_rva = u32::from_le_bytes(data[opt_off + 112..opt_off + 116].try_into().ok()?);
            let exp_sz = u32::from_le_bytes(data[opt_off + 116..opt_off + 120].try_into().ok()?) as usize;
            let ro_end_rva = rdata_rva.saturating_add(ro.size as u32);
            if exp_sz >= 40 && exp_rva >= rdata_rva && exp_rva.saturating_add(40) <= ro_end_rva {
                let eoff = ro.off as usize + (exp_rva - rdata_rva) as usize;
                let n_names = u32::from_le_bytes(data[eoff + 24..eoff + 28].try_into().ok()?) as usize;
                let aon_rva = u32::from_le_bytes(data[eoff + 32..eoff + 36].try_into().ok()?);
                let aoo_rva = u32::from_le_bytes(data[eoff + 36..eoff + 40].try_into().ok()?);
                if n_names >= 64
                    && aon_rva >= rdata_rva
                    && aoo_rva >= rdata_rva
                    && (aon_rva - rdata_rva) as usize + n_names * 4 <= ro.size as usize
                    && (aoo_rva - rdata_rva) as usize + n_names * 2 <= ro.size as usize
                {
                    let aon_off = ro.off as usize + (aon_rva - rdata_rva) as usize;
                    let aoo_off = ro.off as usize + (aoo_rva - rdata_rva) as usize;
                    pe_export = Some((aon_off, aoo_off, n_names, rdata_rva, ro.off as usize, ro.size as usize));
                }
            }
        }
    }
    // For PE32+ x86-64, MSVC/Clang emit 32-bit image-relative RVAs `[0x10000, size_of_image)` in
    // jump-table disp32 operands (`mov ecx, [rdx + rax*4 + RVA]`), while 64-bit pointers in `.rdata`
    // live in `[image_base, image_base + size_of_image)`.
    let abs32_lo = 0x1_0000u64;
    let abs32_hi = size_of_image;
    Some(ParsedBin {
        kind,
        va_lo,
        va_hi,
        abs32_lo,
        abs32_hi,
        tx,
        ro: rodata,
        eh: None,
        eh_hdr: None,
        gcc_except: None,
        gnu_hash: None,
        macho_codesig: None,
        macho_export_trie: None,
        macho_func_starts: None,
        macho_data_const: None,
        macho_nlist_v3: None,
        pe_pdata_v3,
        pe_unwind,
        pe_export,
        pe_reloc,
        elf_rela_v2: None,
        pdata,
        lkm_tables,
        extra_cdc,
    })
}

// Precomputed 256-entry fast-path lookup tables for x86-64 opcode decoding:
// Eliminates multi-way match branches on every single instruction (~25M instructions in libLLVM!).
// Bitflags for `X64_OP_FLAGS`:
//   bit 0 (0x01): legacy prefix (non-66/67)
//   bit 1 (0x02): 1-byte standalone opcode (len=0 extra)
//   bit 2 (0x04): 1-byte opcode + imm8 (len=1 extra)
//   bit 3 (0x08): has_modrm (default op with no imm)
//   bit 4 (0x10): has_modrm + imm8
//   bit 5 (0x20): has_modrm + imm32/16
//   bit 6 (0x40): special (0x0F, 0xE8, 0xE9, 0x66, 0x67, 0xC4/C5, REX, 0xB8..BF, 0x68/etc, 0xC2/C8, 0xA0..A3)
const X64_OP_KIND: [u8; 256] = {
    let mut t = [0x08u8; 256]; // default: has_modrm, imm=0
    let mut k = 0usize;
    while k < 256 {
        let b = k as u8;
        t[k] = match b {
            0xF0 | 0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 => 0x01,
            0x50..=0x5F | 0x90 | 0xC3 | 0xC9 | 0xCC | 0xF4 | 0x98 | 0x99 | 0x9C..=0x9F
            | 0xA4..=0xA7 | 0xAA..=0xAF | 0xF8 | 0xF9 | 0xFC | 0xFD | 0xCB | 0xCF => 0x02,
            0xEB | 0x70..=0x7F | 0xE0..=0xE3 | 0xB0..=0xB7
            | 0x6A | 0xCD | 0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C | 0xA8 | 0xE4..=0xE7 => 0x04,
            0x6B | 0x80 | 0x82 | 0x83 | 0xC0 | 0xC1 | 0xC6 => 0x10,
            0x69 | 0x81 | 0xC7 => 0x20,
            0x0F | 0x40..=0x4F | 0x66 | 0x67 | 0xC4 | 0xC5
            | 0xE8 | 0xE9 | 0xC2 | 0xC8 | 0xB8..=0xBF
            | 0x68 | 0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0xA9
            | 0xA0..=0xA3 => 0x40,
            _ => 0x08,
        };
        k += 1;
    }
    t
};

type X64InstFields = (usize, Option<(usize, RelKind)>, Option<usize>, Option<usize>);
type OifsResult = (usize, Vec<(usize, usize)>, Vec<u8>);

/// Lightweight x86-64 instruction-length & address-operand field decoder.
/// Returns `(inst_len, rel32_field: Option<(off, RelKind)>, abs32_1, abs32_2)`.
#[inline(always)]
fn x64_inst_fields(p: &[u8]) -> X64InstFields {
    let rem = p.len();
    if rem == 0 {
        return (0, None, None, None);
    }
    let mut i = 0usize;
    let mut p66 = false;
    let mut p67 = false;
    let mut rex = 0u8;

    // Fast path: 90%+ of x86-64 instructions have NO legacy prefix!
    let b0 = p[0];
    if X64_OP_KIND[b0 as usize] == 0x01 || b0 == 0x66 || b0 == 0x67 {
        while i < rem && i < 12 {
            let b = p[i];
            if X64_OP_KIND[b as usize] == 0x01 {
                i += 1;
            } else if b == 0x66 {
                p66 = true;
                i += 1;
            } else if b == 0x67 {
                p67 = true;
                i += 1;
            } else {
                break;
            }
        }
        if i >= rem {
            return (1, None, None, None);
        }
    }

    let mut cur = p[i];
    if (cur & 0xF0) == 0x40 {
        rex = cur;
        i += 1;
        if i >= rem {
            return (1, None, None, None);
        }
        cur = p[i];
    } else if cur == 0xC4 || cur == 0xC5 {
        let vex3 = cur == 0xC4;
        let hdr = if vex3 { 3 } else { 2 };
        if i + hdr + 2 > rem { return (1, None, None, None); }
        let map = if vex3 { p[i + 1] & 0x1F } else { 1 };
        i += hdr;
        let op = p[i]; i += 1;
        let m = p[i]; i += 1;
        let md = m >> 6; let rm = m & 7;
        let mut rel_off = None;
        let mut abs1 = None;
        if md != 3 && rm == 4 {
            if i >= rem { return (1, None, None, None); }
            let sib = p[i]; i += 1;
            if md == 0 && (sib & 7) == 5 { abs1 = Some(i); i += 4; }
        } else if md == 0 && rm == 5 {
            rel_off = Some((i, RelKind::Rip)); i += 4;
        }
        if md == 1 { i += 1; } else if md == 2 { abs1 = Some(i); i += 4; }
        if map == 3 || matches!(op, 0xC2 | 0xC4 | 0xC5 | 0xC6 | 0x70..=0x73) { i += 1; }
        return if i <= rem { (i, rel_off, abs1, None) } else { (1, None, None, None) };
    }

    let op = cur;
    i += 1;
    let kind = X64_OP_KIND[op as usize];
    let mut imm_sz = 0usize;

    if kind == 0x02 {
        return (i, None, None, None);
    }
    if kind == 0x04 {
        return if i < rem { (i + 1, None, None, None) } else { (1, None, None, None) };
    }

    let has_modrm = if kind == 0x08 {
        true
    } else if kind == 0x10 {
        imm_sz = 1;
        true
    } else if kind == 0x20 {
        imm_sz = if p66 { 2 } else { 4 };
        true
    } else if op == 0x0F {
        if i >= rem { return (1, None, None, None); }
        let op2 = p[i]; i += 1;
        if (0x80..=0x8F).contains(&op2) {
            return if i + 4 <= rem { (i + 4, Some((i, RelKind::Jcc)), None, None) } else { (1, None, None, None) };
        }
        if op2 == 0x38 || op2 == 0x3A {
            if i >= rem { return (1, None, None, None); }
            i += 1;
            if op2 == 0x3A { imm_sz = 1; }
            true
        } else if matches!(op2, 0x05 | 0x07 | 0x0B | 0x31 | 0xA2 | 0x77 | 0xA0 | 0xA1 | 0xA8 | 0xA9 | 0xC8..=0xCF) {
            false
        } else {
            if matches!(op2, 0x70..=0x73 | 0xA4 | 0xAC | 0xBA | 0xC2 | 0xC4 | 0xC5 | 0xC6) { imm_sz = 1; }
            true
        }
    } else {
        match op {
            0xE8 => return if i + 4 <= rem { (i + 4, Some((i, RelKind::Call)), None, None) } else { (1, None, None, None) },
            0xE9 => return if i + 4 <= rem { (i + 4, Some((i, RelKind::Jmp)), None, None) } else { (1, None, None, None) },
            0xC2 => return if i + 2 <= rem { (i + 2, None, None, None) } else { (1, None, None, None) },
            0xC8 => return if i + 3 <= rem { (i + 3, None, None, None) } else { (1, None, None, None) },
            0xB8..=0xBF => {
                let k = if (rex & 8) != 0 { 8 } else if p66 { 2 } else { 4 };
                return if i + k <= rem { (i + k, None, None, if k == 4 { Some(i) } else { None }) } else { (1, None, None, None) };
            }
            0x68 | 0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0xA9 => {
                let k = if p66 { 2 } else { 4 };
                return if i + k <= rem { (i + k, None, None, if k == 4 { Some(i) } else { None }) } else { (1, None, None, None) };
            }
            0xA0..=0xA3 => {
                let k = if p67 { 4 } else { 8 };
                return if i + k <= rem { (i + k, None, None, None) } else { (1, None, None, None) };
            }
            _ => true,
        }
    };

    let mut rel_off = None;
    let mut abs1 = None;
    let mut abs2 = None;
    if has_modrm {
        if i >= rem { return (1, None, None, None); }
        let m = p[i]; i += 1;
        let md = m >> 6; let rm = m & 7;
        if op == 0xF6 && ((m >> 3) & 7) <= 1 { imm_sz = 1; }
        else if op == 0xF7 && ((m >> 3) & 7) <= 1 { imm_sz = if p66 { 2 } else { 4 }; }
        if md != 3 {
            if rm == 4 {
                if i >= rem { return (1, None, None, None); }
                let sib = p[i]; i += 1;
                if md == 0 && (sib & 7) == 5 { abs1 = Some(i); i += 4; }
            } else if md == 0 && rm == 5 {
                rel_off = Some((i, RelKind::Rip)); i += 4;
            }
            if md == 1 { i += 1; } else if md == 2 { abs1 = Some(i); i += 4; }
        }
    }
    if imm_sz == 4 && i + 4 <= rem { abs2 = Some(i); }
    i += imm_sz;
    if i <= rem { (i, rel_off, abs1, abs2) } else { (1, None, None, None) }
}

/// Check if an ARM64 instruction is an ADD (imm12, shift=0) or unsigned-offset LDR/STR
/// whose base register `Rn` matches a recently seen `ADRP Rd`.
#[inline]
fn arm64_is_page_lo12(ins: u32) -> Option<(u8, u16)> {
    // 1) ADD Xd, Xn, #imm12 (sh=0): 0x9100_0000 mask 0xFFC0_0000
    if (ins & 0xFFC0_0000) == 0x9100_0000 {
        let rn = ((ins >> 5) & 31) as u8;
        let imm12 = ((ins >> 10) & 0xFFF) as u16;
        return Some((rn, imm12));
    }
    // 2) Unsigned-offset LDR/STR (8/16/32/64/128-bit GPR or SIMD/FP): (ins & 0x3B00_0000) == 0x3900_0000
    if (ins & 0x3B00_0000) == 0x3900_0000 {
        let rn = ((ins >> 5) & 31) as u8;
        let imm12 = ((ins >> 10) & 0xFFF) as u16;
        return Some((rn, imm12));
    }
    None
}

/// Returns true if `ins` writes general-purpose register `reg` (used to invalidate ADRP tracking conservatively,
/// symmetrically in both forward & inverse because we only inspect opcode/Rd bits which are NEVER masked!).
#[inline]
fn arm64_adrp_rd(ins: u32) -> Option<u8> {
    if (ins & 0x9F00_0000) == 0x9000_0000 {
        Some((ins & 31) as u8)
    } else {
        None
    }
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

/// Lossless, 100% bijective DWARF `.eh_frame` FDE canonicalization:
/// - Replaces each FDE's back-offset `cie_id` with an invariant 1-based CIE index.
/// - For CIEs using 4-byte PC-relative `pc_begin` (`0x03`/`0x0B` low nibble), extracts
///   monotonic `pc_abs` deltas as zigzag byte planes into an optional `"EHF1"` trailer appended
///   to `sideband`, and zeroes `pc_begin` in place.
fn canonicalize_eh_frame_in_place(body: &mut [u8], eh: BinSec) -> Option<Vec<u8>> {
    use std::collections::HashMap;
    let eh_off = eh.off as usize;
    let eh_sz = eh.size as usize;
    if eh_off.checked_add(eh_sz)? > body.len() {
        return None;
    }
    // First validate the entire `.eh_frame` stream read-only so we never partially mutate corrupt sections!
    let slice = &body[eh_off..eh_off + eh_sz];
    let mut cie_map: HashMap<usize, (u32, u8, u8)> = HashMap::new(); // (cidx, pc_sz, lsda_sz)
    let mut n_cie = 0u32;
    let mut fde_sites: Vec<(usize, u32, bool, bool)> = Vec::new(); // (pos, cidx, mask_pc, mask_lsda)
    let mut pos = 0usize;
    while pos + 4 <= slice.len() {
        let len = u32::from_le_bytes(slice[pos..pos + 4].try_into().ok()?) as usize;
        if len == 0 {
            pos += 4;
            continue;
        }
        if len == 0xFFFF_FFFF || len < 4 || pos + 4 + len > slice.len() {
            return None;
        }
        let rec_end = pos + 4 + len;
        let cie_id = u32::from_le_bytes(slice[pos + 4..pos + 8].try_into().ok()?);
        if cie_id == 0 {
            n_cie = n_cie.checked_add(1)?;
            let mut p = pos + 8;
            if p >= rec_end { return None; }
            let ver = slice[p]; p += 1;
            let aug_s = p;
            while p < rec_end && slice[p] != 0 { p += 1; }
            let aug = &slice[aug_s..p];
            if p < rec_end { p += 1; }
            let skip_leb = |buf: &[u8], idx: &mut usize, end: usize| {
                while *idx < end {
                    let b = buf[*idx]; *idx += 1;
                    if (b & 0x80) == 0 { break; }
                }
            };
            skip_leb(slice, &mut p, rec_end);
            skip_leb(slice, &mut p, rec_end);
            if ver == 1 { if p < rec_end { p += 1; } } else { skip_leb(slice, &mut p, rec_end); }
            let mut fde_enc = 0u8;
            let mut lsda_enc = 0xFFu8;
            if aug.first() == Some(&b'z') {
                skip_leb(slice, &mut p, rec_end);
                for &ch in &aug[1..] {
                    if p >= rec_end { break; }
                    match ch {
                        b'R' => { fde_enc = slice[p]; p += 1; }
                        b'L' => { lsda_enc = slice[p]; p += 1; }
                        b'P' => {
                            let penc = slice[p]; p += 1;
                            let psz = match penc & 0x0F { 2 | 0xA => 2, 3 | 0xB => 4, 4 | 0xC => 8, _ => 8 };
                            p = (p + psz).min(rec_end);
                        }
                        b'S' | b'B' => {}
                        _ => break,
                    }
                }
            }
            let ptr_sz = match fde_enc & 0x0F { 0x03 | 0x0B => 4u8, _ => 0u8 };
            let lsda_sz = if (lsda_enc & 0x70) == 0x10 && matches!(lsda_enc & 0x0F, 0x03 | 0x0B) {
                4u8 // DW_EH_PE_pcrel | (udata4 | sdata4)
            } else {
                0u8
            };
            cie_map.insert(pos, (n_cie, ptr_sz, lsda_sz));
        } else {
            let cie_off = (pos + 4).checked_sub(cie_id as usize)?;
            let &(cidx, ptr_sz, lsda_sz) = cie_map.get(&cie_off)?;
            let mask_pc = ptr_sz == 4 && pos + 12 <= rec_end;
            let mask_lsda = mask_pc && lsda_sz == 4 && pos + 21 <= rec_end && slice[pos + 16] == 4;
            fde_sites.push((pos, cidx, mask_pc, mask_lsda));
        }
        pos = rec_end;
    }
    if fde_sites.is_empty() {
        return None;
    }

    // Mutate `.eh_frame` in place and emit `"EHF3"`:
    //   2-bank hot/cold `align16(prev_end)` predictor for `pc_begin` (1 bit/FDE bank selector +
    //   zigzag byte planes: 76-81% of FDEs hit exact 0 error!) + optional LSDA delta stream!
    let eh_mut = &mut body[eh_off..eh_off + eh_sz];
    let mut pc_deltas: Vec<i32> = Vec::with_capacity(fde_sites.len());
    let mut bank_bits: Vec<u8> = vec![0u8; fde_sites.len().div_ceil(8)];
    let mut lsda_stream: Vec<u8> = Vec::new();
    let mut n_lsda = 0u32;
    let mut banks = [0i64; 2];
    let mut prev_lsda: i64 = 0;
    for &(fpos, cidx, mask_pc, mask_lsda) in &fde_sites {
        eh_mut[fpos + 4..fpos + 8].copy_from_slice(&cidx.to_le_bytes());
        if mask_pc {
            let rel = i32::from_le_bytes(eh_mut[fpos + 8..fpos + 12].try_into().unwrap());
            let pc_rng = if fpos + 16 <= eh_mut.len() {
                u32::from_le_bytes(eh_mut[fpos + 12..fpos + 16].try_into().unwrap()) as i64
            } else {
                0
            };
            let abs_pc = (eh.addr as i64).wrapping_add((fpos + 8) as i64).wrapping_add(rel as i64);
            let a0 = (banks[0].wrapping_add(15)) & !15;
            let a1 = (banks[1].wrapping_add(15)) & !15;
            let d0 = abs_pc.wrapping_sub(a0) as i32;
            let d1 = abs_pc.wrapping_sub(a1) as i32;
            let idx = pc_deltas.len();
            if (d0 as i64).abs() <= (d1 as i64).abs() {
                pc_deltas.push(d0);
                banks[0] = abs_pc.wrapping_add(pc_rng);
            } else {
                pc_deltas.push(d1);
                banks[1] = abs_pc.wrapping_add(pc_rng);
                bank_bits[idx >> 3] |= 1u8 << (idx & 7);
            }
            eh_mut[fpos + 8..fpos + 12].fill(0);
        }
        if mask_lsda {
            let rel = i32::from_le_bytes(eh_mut[fpos + 17..fpos + 21].try_into().unwrap());
            n_lsda += 1;
            if rel == 0 {
                lsda_stream.push(0);
            } else {
                let abs_l = (eh.addr as i64).wrapping_add((fpos + 17) as i64).wrapping_add(rel as i64);
                let d = abs_l.wrapping_sub(prev_lsda) as i32;
                prev_lsda = abs_l;
                push_uleb64(&mut lsda_stream, (zz32(d) as u64) + 1);
            }
            eh_mut[fpos + 17..fpos + 21].fill(0);
        }
    }
    bank_bits.truncate(pc_deltas.len().div_ceil(8));
    // EHF3 layout:
    //   magic="EHF3"(4B), n_pc(u32), eh_addr(u64), eh_off(u64), eh_size(u64), n_lsda(u32), lsda_len(u32) [40B]
    //   + bank_bits [(n_pc + 7) / 8]
    //   + zigzag_byte_planes(pc_deltas) [4 * n_pc]
    //   + lsda_stream [lsda_len]
    //   + total_len(u32) + magic="EHF3"(4B)
    let total_len = 40 + bank_bits.len() + pc_deltas.len() * 4 + lsda_stream.len() + 8;
    let mut tr = Vec::with_capacity(total_len);
    tr.extend_from_slice(MAGIC_EH3_TRAILER);
    tr.extend_from_slice(&(pc_deltas.len() as u32).to_le_bytes());
    tr.extend_from_slice(&eh.addr.to_le_bytes());
    tr.extend_from_slice(&eh.off.to_le_bytes());
    tr.extend_from_slice(&eh.size.to_le_bytes());
    tr.extend_from_slice(&n_lsda.to_le_bytes());
    tr.extend_from_slice(&(lsda_stream.len() as u32).to_le_bytes());
    tr.extend_from_slice(&bank_bits);
    push_zigzag_byte_planes(&mut tr, &pc_deltas);
    tr.extend_from_slice(&lsda_stream);
    tr.extend_from_slice(&(total_len as u32).to_le_bytes());
    tr.extend_from_slice(MAGIC_EH3_TRAILER);
    Some(tr)
}

fn reconstruct_eh_frame_trailer<'a>(body: &mut [u8], sideband: &'a [u8]) -> Result<&'a [u8]> {
    if sideband.len() < 40 {
        return Ok(sideband);
    }
    let tail_magic = &sideband[sideband.len() - 4..];
    let ver_ehf = if tail_magic == MAGIC_EH3_TRAILER {
        3u8
    } else if tail_magic == MAGIC_EH2_TRAILER {
        2u8
    } else if tail_magic == MAGIC_EH_TRAILER {
        1u8
    } else {
        return Ok(sideband);
    };
    let min_len = if ver_ehf >= 2 { 48 } else { 40 };
    if sideband.len() < min_len {
        return Ok(sideband);
    }
    let total_len = u32::from_le_bytes(sideband[sideband.len() - 8..sideband.len() - 4].try_into().unwrap()) as usize;
    if total_len < min_len || total_len > sideband.len() {
        return Ok(sideband);
    }
    let tr_start = sideband.len() - total_len;
    let tr = &sideband[tr_start..];
    let exp_magic = match ver_ehf {
        3 => MAGIC_EH3_TRAILER,
        2 => MAGIC_EH2_TRAILER,
        _ => MAGIC_EH_TRAILER,
    };
    if &tr[0..4] != exp_magic {
        return Ok(sideband);
    }
    let n_pc = u32::from_le_bytes(tr[4..8].try_into().unwrap()) as usize;
    let eh_addr = u64::from_le_bytes(tr[8..16].try_into().unwrap());
    let eh_off = u64::from_le_bytes(tr[16..24].try_into().unwrap()) as usize;
    let eh_sz = u64::from_le_bytes(tr[24..32].try_into().unwrap()) as usize;
    let (bank_bits, planes, n_lsda, lsda_buf) = if ver_ehf == 3 {
        let nl = u32::from_le_bytes(tr[32..36].try_into().unwrap()) as usize;
        let ll = u32::from_le_bytes(tr[36..40].try_into().unwrap()) as usize;
        let bl = n_pc.div_ceil(8);
        if total_len != 48 + bl + n_pc * 4 + ll {
            bail!("EHF3 trailer length mismatch ({total_len} != {})", 48 + bl + n_pc * 4 + ll);
        }
        (&tr[40..40 + bl], &tr[40 + bl..40 + bl + n_pc * 4], nl, &tr[40 + bl + n_pc * 4..40 + bl + n_pc * 4 + ll])
    } else if ver_ehf == 2 {
        let nl = u32::from_le_bytes(tr[32..36].try_into().unwrap()) as usize;
        let ll = u32::from_le_bytes(tr[36..40].try_into().unwrap()) as usize;
        if total_len != 48 + n_pc * 4 + ll {
            bail!("EHF2 trailer length mismatch ({total_len} != {})", 48 + n_pc * 4 + ll);
        }
        (&[][..], &tr[40..40 + n_pc * 4], nl, &tr[40 + n_pc * 4..40 + n_pc * 4 + ll])
    } else {
        if total_len != 40 + n_pc * 4 {
            bail!("EHF1 trailer length mismatch ({total_len} != {})", 40 + n_pc * 4);
        }
        (&[][..], &tr[32..32 + n_pc * 4], 0usize, &[][..])
    };
    if eh_off.saturating_add(eh_sz) > body.len() {
        bail!("EHF section bounds exceed canonical body");
    }

    let eh = &mut body[eh_off..eh_off + eh_sz];
    let mut cie_offs: Vec<(usize, u8, u8)> = Vec::new(); // 0-based index -> (cie_pos, ptr_sz, lsda_sz)
    let mut ipc = 0usize;
    let mut ilsda = 0usize;
    let mut lpos = 0usize;
    let mut prev_pc: i64 = 0;
    let mut banks = [0i64; 2];
    let mut prev_lsda: i64 = 0;
    let mut pos = 0usize;
    while pos + 4 <= eh.len() {
        let len = u32::from_le_bytes(eh[pos..pos + 4].try_into().unwrap()) as usize;
        if len == 0 {
            pos += 4;
            continue;
        }
        if len == 0xFFFF_FFFF || len < 4 || pos + 4 + len > eh.len() {
            bail!("corrupt canonical .eh_frame record at {pos}");
        }
        let rec_end = pos + 4 + len;
        let cie_field = u32::from_le_bytes(eh[pos + 4..pos + 8].try_into().unwrap());
        if cie_field == 0 {
            let mut p = pos + 8;
            let ver = eh[p]; p += 1;
            let aug_s = p;
            while p < rec_end && eh[p] != 0 { p += 1; }
            let aug = eh[aug_s..p].to_vec();
            if p < rec_end { p += 1; }
            let skip_leb = |buf: &[u8], idx: &mut usize, end: usize| {
                while *idx < end {
                    let b = buf[*idx]; *idx += 1;
                    if (b & 0x80) == 0 { break; }
                }
            };
            skip_leb(eh, &mut p, rec_end);
            skip_leb(eh, &mut p, rec_end);
            if ver == 1 { if p < rec_end { p += 1; } } else { skip_leb(eh, &mut p, rec_end); }
            let mut fde_enc = 0u8;
            let mut lsda_enc = 0xFFu8;
            if aug.first() == Some(&b'z') {
                skip_leb(eh, &mut p, rec_end);
                for &ch in &aug[1..] {
                    if p >= rec_end { break; }
                    match ch {
                        b'R' => { fde_enc = eh[p]; p += 1; }
                        b'L' => { lsda_enc = eh[p]; p += 1; }
                        b'P' => {
                            let penc = eh[p]; p += 1;
                            let psz = match penc & 0x0F { 2 | 0xA => 2, 3 | 0xB => 4, 4 | 0xC => 8, _ => 8 };
                            p = (p + psz).min(rec_end);
                        }
                        b'S' | b'B' => {}
                        _ => break,
                    }
                }
            }
            let ptr_sz = match fde_enc & 0x0F { 0x03 | 0x0B => 4u8, _ => 0u8 };
            let lsda_sz = if ver_ehf >= 2 && n_lsda > 0 && (lsda_enc & 0x70) == 0x10 && matches!(lsda_enc & 0x0F, 0x03 | 0x0B) {
                4u8
            } else {
                0u8
            };
            cie_offs.push((pos, ptr_sz, lsda_sz));
        } else {
            let cidx = (cie_field as usize).checked_sub(1).ok_or_else(|| anyhow::anyhow!("bad CIE idx"))?;
            if cidx >= cie_offs.len() {
                bail!("EHF CIE index {cidx} out of bounds");
            }
            let (cie_pos, ptr_sz, lsda_sz) = cie_offs[cidx];
            let orig_cie_id = (pos + 4).checked_sub(cie_pos).ok_or_else(|| anyhow::anyhow!("EHF CIE offset underflow"))? as u32;
            eh[pos + 4..pos + 8].copy_from_slice(&orig_cie_id.to_le_bytes());
            if ptr_sz == 4 && pos + 12 <= rec_end {
                if ipc >= n_pc { bail!("EHF pc_delta underrun"); }
                let delta = read_zigzag_byte_plane(planes, n_pc, ipc);
                let abs_pc = if ver_ehf == 3 {
                    let sel = ((bank_bits[ipc >> 3] >> (ipc & 7)) & 1) as usize;
                    let base = (banks[sel].wrapping_add(15)) & !15;
                    let apc = base.wrapping_add(delta as i64);
                    let pc_rng = if pos + 16 <= eh.len() {
                        u32::from_le_bytes(eh[pos + 12..pos + 16].try_into().unwrap()) as i64
                    } else {
                        0
                    };
                    banks[sel] = apc.wrapping_add(pc_rng);
                    apc
                } else {
                    let apc = prev_pc.wrapping_add(delta as i64);
                    prev_pc = apc;
                    apc
                };
                ipc += 1;
                let rel = abs_pc.wrapping_sub((eh_addr as i64).wrapping_add((pos + 8) as i64)) as i32;
                eh[pos + 8..pos + 12].copy_from_slice(&rel.to_le_bytes());
                if lsda_sz == 4 && pos + 21 <= rec_end && eh[pos + 16] == 4 {
                    if ilsda >= n_lsda { bail!("EHF2/3 lsda underrun"); }
                    let code = read_uleb64(lsda_buf, &mut lpos)?;
                    ilsda += 1;
                    let rel_l = if code == 0 {
                        0i32
                    } else {
                        let d = unzz32((code - 1) as u32);
                        let abs_l = prev_lsda.wrapping_add(d as i64);
                        prev_lsda = abs_l;
                        abs_l.wrapping_sub((eh_addr as i64).wrapping_add((pos + 17) as i64)) as i32
                    };
                    eh[pos + 17..pos + 21].copy_from_slice(&rel_l.to_le_bytes());
                }
            }
        }
        pos = rec_end;
    }
    if ipc != n_pc || ilsda != n_lsda || lpos != lsda_buf.len() {
        bail!("EHF count mismatch (pc {ipc}/{n_pc}, lsda {ilsda}/{n_lsda})");
    }
    Ok(&sideband[..tr_start])
}

/// Extract sorted, non-overlapping `(off_in_text, len)` function spans from ELF64 `.eh_frame` FDE records.
fn extract_elf_eh_funcs(data: &[u8], eh: BinSec, tx: BinSec) -> Option<Vec<(usize, usize)>> {
    let eh_off = eh.off as usize;
    let eh_sz = eh.size as usize;
    let tx_sz = tx.size as usize;
    if eh_off.checked_add(eh_sz)? > data.len() {
        return None;
    }
    let sl = &data[eh_off..eh_off + eh_sz];
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= sl.len() {
        let len = u32::from_le_bytes(sl[pos..pos + 4].try_into().ok()?) as usize;
        if len == 0 {
            pos += 4;
            continue;
        }
        if len == 0xFFFF_FFFF || pos + 4 + len > sl.len() {
            return None;
        }
        let cie_id = u32::from_le_bytes(sl[pos + 4..pos + 8].try_into().ok()?);
        if cie_id != 0 && len >= 16 {
            let rel = i32::from_le_bytes(sl[pos + 8..pos + 12].try_into().ok()?);
            let rng = u32::from_le_bytes(sl[pos + 12..pos + 16].try_into().ok()?) as usize;
            let pc = (eh.addr as i64).wrapping_add((pos + 8) as i64).wrapping_add(rel as i64) as u64;
            if pc >= tx.addr && rng > 0 && ((pc - tx.addr) as usize).saturating_add(rng) <= tx_sz {
                out.push(((pc - tx.addr) as usize, rng));
            }
        }
        pos += 4 + len;
    }
    out.sort_unstable();
    let mut clean = Vec::with_capacity(out.len());
    let mut cur_end = 0usize;
    for (s, l) in out {
        if s >= cur_end && l > 0 {
            clean.push((s, l));
            cur_end = s + l;
        }
    }
    if clean.len() < 64 {
        return None;
    }
    Some(clean)
}

/// Extract sorted, non-overlapping `(off_in_gcc_except, len)` LSDA spans from `.eh_frame` FDEs.
fn extract_elf_lsda_spans(data: &[u8], eh: BinSec, ge: BinSec) -> Option<Vec<(usize, usize)>> {
    let eh_off = eh.off as usize;
    let eh_sz = eh.size as usize;
    let ge_sz = ge.size as usize;
    if eh_off.checked_add(eh_sz)? > data.len() || (ge.off as usize).checked_add(ge_sz)? > data.len() {
        return None;
    }
    let sl = &data[eh_off..eh_off + eh_sz];
    let mut cie_l: std::collections::HashMap<usize, bool> = std::collections::HashMap::new();
    let mut ptrs: Vec<usize> = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= sl.len() {
        let len = u32::from_le_bytes(sl[pos..pos + 4].try_into().ok()?) as usize;
        if len == 0 {
            pos += 4;
            continue;
        }
        if len == 0xFFFF_FFFF || len < 4 || pos + 4 + len > sl.len() {
            return None;
        }
        let rec_end = pos + 4 + len;
        let cie_id = u32::from_le_bytes(sl[pos + 4..pos + 8].try_into().ok()?);
        if cie_id == 0 {
            let mut p = pos + 9;
            if p < rec_end {
                let aug_s = p;
                while p < rec_end && sl[p] != 0 { p += 1; }
                let has_l = sl[aug_s..p].contains(&b'L');
                cie_l.insert(pos, has_l);
            }
        } else {
            let cie_off = (pos + 4).checked_sub(cie_id as usize)?;
            if cie_l.get(&cie_off).copied().unwrap_or(false) && pos + 21 <= rec_end && sl[pos + 16] == 4 {
                let rel = i32::from_le_bytes(sl[pos + 17..pos + 21].try_into().ok()?);
                if rel != 0 {
                    let addr = (eh.addr as i64).wrapping_add((pos + 17) as i64).wrapping_add(rel as i64) as u64;
                    if addr >= ge.addr && addr < ge.addr.saturating_add(ge.size) {
                        ptrs.push((addr - ge.addr) as usize);
                    }
                }
            }
        }
        pos = rec_end;
    }
    ptrs.sort_unstable();
    ptrs.dedup();
    if ptrs.len() < 64 {
        return None;
    }
    let mut spans = Vec::with_capacity(ptrs.len());
    for i in 0..ptrs.len() {
        let s = ptrs[i];
        let e = if i + 1 < ptrs.len() { ptrs[i + 1] } else { ge_sz };
        if e > s {
            spans.push((s, e - s));
        }
    }
    if spans.len() < 64 {
        return None;
    }
    Some(spans)
}

/// Extract non-overlapping `(off_in_eh, len)` FDE spans from canonicalized `.eh_frame`.
fn extract_elf_fde_spans(body: &[u8], eh: BinSec) -> Option<Vec<(usize, usize)>> {
    let eh_off = eh.off as usize;
    let eh_sz = eh.size as usize;
    if eh_off.checked_add(eh_sz)? > body.len() {
        return None;
    }
    let sl = &body[eh_off..eh_off + eh_sz];
    let mut spans = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= sl.len() {
        let len = u32::from_le_bytes(sl[pos..pos + 4].try_into().ok()?) as usize;
        if len == 0 {
            pos += 4;
            continue;
        }
        if len == 0xFFFF_FFFF || len < 4 || pos + 4 + len > sl.len() {
            return None;
        }
        let cie_field = u32::from_le_bytes(sl[pos + 4..pos + 8].try_into().ok()?);
        if cie_field != 0 {
            spans.push((pos, 4 + len));
        }
        pos += 4 + len;
    }
    if spans.len() < 64 {
        return None;
    }
    Some(spans)
}

/// Extract sorted, non-overlapping `(off_in_text, len)` function spans from Windows PE32+ `.pdata`.
fn extract_pe_pdata_funcs(data: &[u8], pdata: BinSec, tx: BinSec) -> Option<Vec<(usize, usize)>> {
    let poff = pdata.off as usize;
    let psz = pdata.size as usize;
    let tx_sz = tx.size as usize;
    if poff.checked_add(psz)? > data.len() || tx.addr < pdata.addr {
        return None;
    }
    let tx_rva = (tx.addr - pdata.addr) as u32;
    let mut out = Vec::with_capacity(psz / 12);
    for ch in data[poff..poff + psz].as_chunks::<12>().0 {
        let b_rva = u32::from_le_bytes(ch[0..4].try_into().unwrap());
        let e_rva = u32::from_le_bytes(ch[4..8].try_into().unwrap());
        if b_rva == 0 && e_rva == 0 {
            break;
        }
        if b_rva >= tx_rva && e_rva > b_rva && (e_rva - tx_rva) as usize <= tx_sz {
            out.push(((b_rva - tx_rva) as usize, (e_rva - b_rva) as usize));
        }
    }
    out.sort_unstable();
    let mut clean = Vec::with_capacity(out.len());
    let mut cur_end = 0usize;
    for (s, l) in out {
        if s >= cur_end && l > 0 {
            clean.push((s, l));
            cur_end = s + l;
        }
    }
    if clean.len() < 64 {
        return None;
    }
    Some(clean)
}

fn push_uvar(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn read_uvar(buf: &[u8], pos: &mut usize) -> Result<u32> {
    let mut v = 0u32;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() || shift > 28 {
            bail!("truncated varint in OFS1 trailer");
        }
        let b = buf[*pos];
        *pos += 1;
        v |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Ok(v);
        }
        shift += 7;
    }
}

/// Lossless, 100% bijective **Order-Invariant Function Stream (`OFS1`)** transform on canonical `.text`:
/// Deduplicates and lexicographically sorts all non-overlapping function slices (BWT-style function clustering),
/// replaces `body[tx_off..tx_off+tx_size]` with `[lex_sorted_unique_functions || zero_pad]` (preserving exact
/// `body.len()`), and returns a compact self-delimited `"OFS1"` trailer containing:
///   `magic="OFS1"(4B), tx_off(u64), tx_size(u64), sorted_len(u64), n_uniq(u32), n_funcs(u32)` [36 B]
///   + `uniq_lens(varint[n_uniq])` + `perm(u32[n_funcs])` + `gap_lens(varint[n_funcs+1])` + `gap_bytes`
///   + `trailer_len(u32)` + `magic="OFS1"(4B)`.
///
/// Survives PGO / ThinLTO / BOLT / Rust CGU function reordering completely, while shrinking full `.text`
/// compression via BWT-like lexicographic grouping and identical-function deduplication!
fn apply_oifs_in_place(body: &mut [u8], tx: BinSec, funcs: &[(usize, usize)]) -> Option<OifsResult> {
    use std::collections::HashMap;
    let tx_off = tx.off as usize;
    let tx_sz = tx.size as usize;
    if tx_off.checked_add(tx_sz)? > body.len() {
        return None;
    }
    let tc = &body[tx_off..tx_off + tx_sz];
    let mut uniq: Vec<&[u8]> = funcs.iter().map(|&(o, l)| &tc[o..o + l]).collect();
    uniq.sort_unstable();
    uniq.dedup();
    let mut idx_map: HashMap<&[u8], u32> = HashMap::with_capacity(uniq.len());
    let mut sorted_text = Vec::with_capacity(tx_sz);
    let mut fn_spans: Vec<(usize, usize)> = Vec::with_capacity(uniq.len());
    for (i, &sl) in uniq.iter().enumerate() {
        idx_map.insert(sl, i as u32);
        let so = sorted_text.len();
        sorted_text.extend_from_slice(sl);
        fn_spans.push((so, sl.len()));
    }
    let sorted_len = sorted_text.len();
    if sorted_len > tx_sz {
        return None;
    }

    let use_bp16 = uniq.len() <= u16::MAX as usize;
    let mut gaps = Vec::new();
    let mut gap_lens = Vec::with_capacity(funcs.len() + 1);
    let mut perm = Vec::with_capacity(funcs.len());
    let mut cur = 0usize;
    let mut non_zero_gaps = 0usize;
    let mut cc_gaps = 0usize;
    for &(o, l) in funcs {
        let g = &tc[cur..o];
        gap_lens.push(g.len() as u32);
        if !g.is_empty() {
            non_zero_gaps += 1;
            if g.iter().all(|&b| b == 0xCC) {
                cc_gaps += 1;
            }
        }
        gaps.extend_from_slice(g);
        perm.push(idx_map[&tc[o..o + l]]);
        cur = o + l;
    }
    let tail_g = &tc[cur..];
    gap_lens.push(tail_g.len() as u32);
    gaps.extend_from_slice(tail_g);

    // Emit OFS3 (align16-predicted `gap_lens` + 1-bit `all-0xCC` gap bitmap) when `use_bp16` and
    // section uses 0xCC alignment padding (`.text`!); otherwise OFS2/OFS1!
    let use_v3 = use_bp16 && non_zero_gaps >= 64 && cc_gaps * 2 >= non_zero_gaps;
    let magic = if use_v3 {
        MAGIC_OIFS3_TRAILER
    } else if use_bp16 {
        MAGIC_OIFS2_TRAILER
    } else {
        MAGIC_OIFS_TRAILER
    };
    let mut tr = Vec::with_capacity(64 + funcs.len() * if use_bp16 { 4 } else { 6 });
    tr.extend_from_slice(magic);
    tr.extend_from_slice(&(tx_off as u64).to_le_bytes());
    tr.extend_from_slice(&(tx_sz as u64).to_le_bytes());
    tr.extend_from_slice(&(sorted_len as u64).to_le_bytes());
    tr.extend_from_slice(&(uniq.len() as u32).to_le_bytes());
    tr.extend_from_slice(&(funcs.len() as u32).to_le_bytes());
    for &sl in &uniq {
        push_uvar(&mut tr, sl.len() as u32);
    }

    if use_bp16 {
        for &p in &perm { tr.push((p & 0xFF) as u8); }
        for &p in &perm { tr.push(((p >> 8) & 0xFF) as u8); }
    } else {
        for &p in &perm {
            tr.extend_from_slice(&p.to_le_bytes());
        }
    }
    if use_v3 {
        // Align16-predicted zigzag gap errors (98.5% exact 0!) + 1-bit/gap `is_all_0xCC` bitmap!
        let mut pos_acc = gap_lens[0] as usize;
        push_uvar(&mut tr, gap_lens[0]);
        for i in 0..funcs.len() {
            pos_acc += uniq[perm[i] as usize].len();
            let pred_g = ((pos_acc + 15) & !15) - pos_acc;
            let actual_g = gap_lens[i + 1] as usize;
            let err = (actual_g as i64 - pred_g as i64) as i32;
            push_uvar(&mut tr, zz32(err));
            pos_acc += actual_g;
        }
        let n_gaps = funcs.len() + 1;
        let mut cc_bm = vec![0u8; n_gaps.div_ceil(8)];
        let mut lit_gaps = Vec::new();
        let mut go = 0usize;
        for (gi, &gl) in gap_lens.iter().enumerate() {
            let g = &gaps[go..go + gl as usize];
            go += gl as usize;
            if !g.is_empty() && g.iter().all(|&b| b == 0xCC) {
                cc_bm[gi >> 3] |= 1u8 << (gi & 7);
            } else {
                lit_gaps.extend_from_slice(g);
            }
        }
        tr.extend_from_slice(&cc_bm);
        tr.extend_from_slice(&lit_gaps);
    } else {
        for &gl in &gap_lens {
            push_uvar(&mut tr, gl);
        }
        tr.extend_from_slice(&gaps);
    }

    let total_len = tr.len() + 8;
    if total_len > u32::MAX as usize {
        return None;
    }
    tr.extend_from_slice(&(total_len as u32).to_le_bytes());
    tr.extend_from_slice(magic);

    // Overwrite `body[tx_off..tx_off+tx_sz]` in place with `[sorted_text || zeros]`
    body[tx_off..tx_off + sorted_len].copy_from_slice(&sorted_text);
    body[tx_off + sorted_len..tx_off + tx_sz].fill(0);
    Some((sorted_len, fn_spans, tr))
}

/// Inverse of `apply_oifs_in_place`: peels one or more stacked `"OFS1"`/`"OFS2"`/`"OFS3"` trailers (if present
/// at EOF of `sideband`) and restores exact original linker-ordered canonical sections in LIFO order!
fn reconstruct_oifs_trailer<'a>(body: &mut [u8], mut sideband: &'a [u8]) -> Result<&'a [u8]> {
    while sideband.len() >= 44 {
        let tail = &sideband[sideband.len() - 4..];
        let ver_ofs = if tail == MAGIC_OIFS3_TRAILER {
            3u8
        } else if tail == MAGIC_OIFS2_TRAILER {
            2u8
        } else if tail == MAGIC_OIFS_TRAILER {
            1u8
        } else {
            break;
        };
        let is_bp16 = ver_ofs >= 2;
        let total_len = u32::from_le_bytes(sideband[sideband.len() - 8..sideband.len() - 4].try_into().unwrap()) as usize;
        if total_len < 44 || total_len > sideband.len() {
            break;
        }
        let tr_start = sideband.len() - total_len;
        let tr = &sideband[tr_start..sideband.len() - 8];
        let exp_magic = match ver_ofs {
            3 => MAGIC_OIFS3_TRAILER,
            2 => MAGIC_OIFS2_TRAILER,
            _ => MAGIC_OIFS_TRAILER,
        };
        if &tr[0..4] != exp_magic {
            break;
        }
        let tx_off = u64::from_le_bytes(tr[4..12].try_into().unwrap()) as usize;
        let tx_sz = u64::from_le_bytes(tr[12..20].try_into().unwrap()) as usize;
        let sorted_len = u64::from_le_bytes(tr[20..28].try_into().unwrap()) as usize;
        let n_uniq = u32::from_le_bytes(tr[28..32].try_into().unwrap()) as usize;
        let n_funcs = u32::from_le_bytes(tr[32..36].try_into().unwrap()) as usize;
        if tx_off.saturating_add(tx_sz) > body.len() || sorted_len > tx_sz {
            bail!("OFS section bounds exceed canonical body");
        }

        let mut p = 36usize;
        let mut uniq_spans: Vec<(usize, usize)> = Vec::with_capacity(n_uniq);
        let mut u_off = 0usize;
        for _ in 0..n_uniq {
            let l = read_uvar(tr, &mut p)? as usize;
            if u_off.checked_add(l).map(|e| e > sorted_len).unwrap_or(true) {
                bail!("OFS unique function length overflow");
            }
            uniq_spans.push((u_off, l));
            u_off += l;
        }
        if u_off != sorted_len {
            bail!("OFS sorted_len mismatch ({u_off} != {sorted_len})");
        }

        let perm_bytes = n_funcs
            .checked_mul(if is_bp16 { 2 } else { 4 })
            .ok_or_else(|| anyhow::anyhow!("OFS perm overflow"))?;
        if p.checked_add(perm_bytes).map(|e| e > tr.len()).unwrap_or(true) {
            bail!("OFS truncated perm table");
        }
        let perm_slice = &tr[p..p + perm_bytes];
        p += perm_bytes;

        let mut gap_lens: Vec<usize> = Vec::with_capacity(n_funcs + 1);
        let cc_bm: &[u8];
        if ver_ofs == 3 {
            let g0 = read_uvar(tr, &mut p)? as usize;
            gap_lens.push(g0);
            let mut pos_acc = g0;
            for fi in 0..n_funcs {
                let uid = u16::from_le_bytes([perm_slice[fi], perm_slice[n_funcs + fi]]) as usize;
                if uid >= n_uniq {
                    bail!("OFS3 function index {uid} out of bounds");
                }
                pos_acc += uniq_spans[uid].1;
                let pred_g = ((pos_acc + 15) & !15) - pos_acc;
                let err = unzz32(read_uvar(tr, &mut p)?);
                let ag = (pred_g as i64 + err as i64) as usize;
                gap_lens.push(ag);
                pos_acc += ag;
            }
            let bm_len = (n_funcs + 1).div_ceil(8);
            if p + bm_len > tr.len() {
                bail!("OFS3 truncated 0xCC bitmap");
            }
            cc_bm = &tr[p..p + bm_len];
            p += bm_len;
        } else {
            for _ in 0..=n_funcs {
                gap_lens.push(read_uvar(tr, &mut p)? as usize);
            }
            cc_bm = &[];
        }
        let gap_bytes = &tr[p..];

        let sorted_copy = body[tx_off..tx_off + sorted_len].to_vec();
        let dst = &mut body[tx_off..tx_off + tx_sz];
        let mut out_pos = 0usize;
        let mut g_pos = 0usize;
        for fi in 0..n_funcs {
            let gl = gap_lens[fi];
            if out_pos + gl > tx_sz {
                bail!("OFS gap overflow at function {fi}");
            }
            if ver_ofs == 3 && ((cc_bm[fi >> 3] >> (fi & 7)) & 1) != 0 {
                dst[out_pos..out_pos + gl].fill(0xCC);
            } else {
                if g_pos + gl > gap_bytes.len() {
                    bail!("OFS gap underrun at function {fi}");
                }
                dst[out_pos..out_pos + gl].copy_from_slice(&gap_bytes[g_pos..g_pos + gl]);
                g_pos += gl;
            }
            out_pos += gl;

            let uid = if is_bp16 {
                u16::from_le_bytes([perm_slice[fi], perm_slice[n_funcs + fi]]) as usize
            } else {
                u32::from_le_bytes(perm_slice[fi * 4..fi * 4 + 4].try_into().unwrap()) as usize
            };
            if uid >= n_uniq {
                bail!("OFS function index {uid} out of bounds");
            }
            let (so, sl) = uniq_spans[uid];
            if out_pos + sl > tx_sz {
                bail!("OFS reconstructed section overflow");
            }
            dst[out_pos..out_pos + sl].copy_from_slice(&sorted_copy[so..so + sl]);
            out_pos += sl;
        }
        let tail_gl = gap_lens[n_funcs];
        if out_pos + tail_gl != tx_sz {
            bail!("OFS tail length mismatch (out={out_pos}+{tail_gl} vs {tx_sz})");
        }
        if ver_ofs == 3 && ((cc_bm[n_funcs >> 3] >> (n_funcs & 7)) & 1) != 0 {
            dst[out_pos..out_pos + tail_gl].fill(0xCC);
        } else {
            if g_pos + tail_gl != gap_bytes.len() {
                bail!("OFS tail gap bytes mismatch");
            }
            dst[out_pos..out_pos + tail_gl].copy_from_slice(&gap_bytes[g_pos..g_pos + tail_gl]);
        }
        sideband = &sideband[..tr_start];
    }
    Ok(sideband)
}

/// Zero-byte derived synthesis of `.eh_frame_hdr` from `.eh_frame` FDEs:
/// Builds the exact `.eh_frame_hdr` binary search table `(initial_loc, fde_ptr)` sorted by `initial_loc`.
/// Used on BOTH encode (to verify 100% bit-exact match before zeroing `.eh_frame_hdr`!) and decode.
fn synthesize_eh_frame_hdr(eh: &[u8], eh_addr: u64, hdr_addr: u64, hdr_prefix: [u8; 4]) -> Option<Vec<u8>> {
    use std::collections::HashMap;
    if hdr_prefix != [1, 0x1B, 0x03, 0x3B] {
        return None;
    }
    let mut cie_penc: HashMap<usize, u8> = HashMap::new();
    let mut fdes: Vec<(u64, u64)> = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= eh.len() {
        let len = u32::from_le_bytes(eh[pos..pos + 4].try_into().unwrap()) as usize;
        if len == 0 {
            break;
        }
        if len == 0xFFFF_FFFF || len < 4 || pos + 4 + len > eh.len() {
            return None;
        }
        let rec_end = pos + 4 + len;
        let cie_id = u32::from_le_bytes(eh[pos + 4..pos + 8].try_into().unwrap());
        if cie_id == 0 {
            let mut p = pos + 8;
            if p >= rec_end { return None; }
            let ver = eh[p]; p += 1;
            let aug_s = p;
            while p < rec_end && eh[p] != 0 { p += 1; }
            let aug = &eh[aug_s..p];
            if p < rec_end { p += 1; }
            let skip_leb = |buf: &[u8], idx: &mut usize, end: usize| {
                while *idx < end {
                    let b = buf[*idx]; *idx += 1;
                    if (b & 0x80) == 0 { break; }
                }
            };
            skip_leb(eh, &mut p, rec_end);
            skip_leb(eh, &mut p, rec_end);
            if ver == 1 { if p < rec_end { p += 1; } } else { skip_leb(eh, &mut p, rec_end); }
            let mut fde_enc = 0u8;
            if aug.first() == Some(&b'z') {
                skip_leb(eh, &mut p, rec_end);
                for &ch in &aug[1..] {
                    if p >= rec_end { break; }
                    match ch {
                        b'R' => { fde_enc = eh[p]; p += 1; }
                        b'L' => { p += 1; }
                        b'P' => {
                            let penc = eh[p]; p += 1;
                            let psz = match penc & 0x0F { 2 | 0xA => 2, 3 | 0xB => 4, 4 | 0xC => 8, _ => 8 };
                            p = (p + psz).min(rec_end);
                        }
                        b'S' | b'B' => {}
                        _ => break,
                    }
                }
            }
            cie_penc.insert(pos, fde_enc);
        } else {
            let cie_pos = (pos + 4).checked_sub(cie_id as usize)?;
            let penc = *cie_penc.get(&cie_pos)?;
            if (penc & 0x70) == 0x10 && matches!(penc & 0x0F, 0x03 | 0x0B) && pos + 12 <= rec_end {
                let pc_rel = i32::from_le_bytes(eh[pos + 8..pos + 12].try_into().unwrap());
                let pc_abs = (eh_addr as i64).wrapping_add((pos + 8) as i64).wrapping_add(pc_rel as i64) as u64;
                let fde_abs = eh_addr.wrapping_add(pos as u64);
                fdes.push((pc_abs, fde_abs));
            }
        }
        pos = rec_end;
    }
    fdes.sort_unstable();
    let mut out = Vec::with_capacity(12 + fdes.len() * 8);
    out.extend_from_slice(&hdr_prefix);
    let ef_ptr = (eh_addr as i64).wrapping_sub((hdr_addr as i64).wrapping_add(4)) as i32;
    out.extend_from_slice(&ef_ptr.to_le_bytes());
    out.extend_from_slice(&(fdes.len() as u32).to_le_bytes());
    for (pc_abs, fde_abs) in fdes {
        let loc_rel = (pc_abs as i64).wrapping_sub(hdr_addr as i64) as i32;
        let fde_rel = (fde_abs as i64).wrapping_sub(hdr_addr as i64) as i32;
        out.extend_from_slice(&loc_rel.to_le_bytes());
        out.extend_from_slice(&fde_rel.to_le_bytes());
    }
    Some(out)
}

#[inline]
fn zz32(d: i32) -> u32 {
    ((d << 1) ^ (d >> 31)) as u32
}

#[inline]
fn unzz32(z: u32) -> i32 {
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

#[inline]
fn zz64(d: i64) -> u64 {
    ((d << 1) ^ (d >> 63)) as u64
}

#[inline]
fn unzz64(z: u64) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

#[inline]
fn next_strtab_off(strtab: &[u8], prev_off: u32) -> u32 {
    let p = prev_off as usize;
    if p > 1 && p < strtab.len() {
        if let Some(rel) = strtab[p..].iter().position(|&b| b == 0) {
            return (p + rel + 1) as u32;
        }
    }
    prev_off
}

/// Lossless, 100% bijective in-place columnar delta-plane transform for structured linker tables.
/// `strtab_opt` is required for `LKM_KIND_MACHO_NLIST_V2` and `LKM_KIND_ELF_SYM_V2` (next-NUL string prediction).
fn transform_lkm_table_in_place(slice: &mut [u8], strtab_opt: Option<&[u8]>, kind: u8, encode: bool) -> Result<()> {
    match kind {
        LKM_KIND_MACHO_NLIST => {
            let n = slice.len() / 16;
            if n == 0 { return Ok(()); }
            let mut tmp = vec![0u8; n * 16];
            if encode {
                let mut psx = 0u32;
                let mut pvl = 0u64;
                for i in 0..n {
                    let o = i * 16;
                    let sx = u32::from_le_bytes(slice[o..o + 4].try_into().unwrap());
                    let dsx = zz32(sx.wrapping_sub(psx) as i32).to_le_bytes();
                    psx = sx;
                    let vl = u64::from_le_bytes(slice[o + 8..o + 16].try_into().unwrap());
                    let dvl = zz64(vl.wrapping_sub(pvl) as i64).to_le_bytes();
                    pvl = vl;
                    for p in 0..4 { tmp[p * n + i] = dsx[p]; }
                    tmp[4 * n + i] = slice[o + 4];
                    tmp[5 * n + i] = slice[o + 5];
                    tmp[6 * n + i] = slice[o + 6];
                    tmp[7 * n + i] = slice[o + 7];
                    for p in 0..8 { tmp[(8 + p) * n + i] = dvl[p]; }
                }
                slice[..n * 16].copy_from_slice(&tmp);
            } else {
                let mut psx = 0u32;
                let mut pvl = 0u64;
                for i in 0..n {
                    let o = i * 16;
                    let dsx = u32::from_le_bytes([slice[i], slice[n + i], slice[2 * n + i], slice[3 * n + i]]);
                    psx = psx.wrapping_add(unzz32(dsx) as u32);
                    let mut vb = [0u8; 8];
                    for p in 0..8 { vb[p] = slice[(8 + p) * n + i]; }
                    pvl = pvl.wrapping_add(unzz64(u64::from_le_bytes(vb)) as u64);
                    tmp[o..o + 4].copy_from_slice(&psx.to_le_bytes());
                    tmp[o + 4] = slice[4 * n + i];
                    tmp[o + 5] = slice[5 * n + i];
                    tmp[o + 6] = slice[6 * n + i];
                    tmp[o + 7] = slice[7 * n + i];
                    tmp[o + 8..o + 16].copy_from_slice(&pvl.to_le_bytes());
                }
                slice[..n * 16].copy_from_slice(&tmp);
            }
        }
        LKM_KIND_MACHO_NLIST_V2 => {
            // STAB-aware predictive columnar delta-planing for Mach-O `nlist_64`:
            // - Per `(n_type, n_sect != 0)` string-table predictor using `next_strtab_off(strtab, prev)`
            // - Per `n_sect` address predictor (`sc != 0`), with `N_FUN(sc==0)` size lookahead for `N_BNSYM(0x2e)`
            // - `sc == 0` values (function sizes/ordinals/abs) stay un-differenced small integers!
            let strtab = strtab_opt.ok_or_else(|| anyhow::anyhow!("LKM1 NLIST_V2 missing strtab"))?;
            let n = slice.len() / 16;
            if n == 0 { return Ok(()); }
            let mut tmp = vec![0u8; n * 16];
            let mut prev_s = [0u32; 512]; // indexed by (n_type as usize) * 2 + usize::from(n_sect != 0)
            let mut prev_v = [0u64; 256]; // indexed by n_sect
            let mut pending_sz = 0u64;
            if encode {
                for i in 0..n {
                    let o = i * 16;
                    let s = u32::from_le_bytes(slice[o..o + 4].try_into().unwrap());
                    let t = slice[o + 4];
                    let sc = slice[o + 5];
                    let v = u64::from_le_bytes(slice[o + 8..o + 16].try_into().unwrap());
                    let ks = (t as usize) * 2 + usize::from(sc != 0);
                    let pred_s = next_strtab_off(strtab, prev_s[ks]);
                    let ds = zz32(s.wrapping_sub(pred_s) as i32).to_le_bytes();
                    prev_s[ks] = s;
                    let dv_raw = if sc != 0 {
                        let pv = prev_v[sc as usize];
                        let pred_v = if t == 0x2e { pv.wrapping_add(pending_sz) } else { pv };
                        if t == 0x2e { pending_sz = 0; }
                        prev_v[sc as usize] = v;
                        v.wrapping_sub(pred_v)
                    } else {
                        if t == 0x24 { pending_sz = v; }
                        v
                    };
                    let dv = zz64(dv_raw as i64).to_le_bytes();
                    tmp[i] = t;
                    tmp[n + i] = sc;
                    tmp[2 * n + i] = slice[o + 6];
                    tmp[3 * n + i] = slice[o + 7];
                    for p in 0..4 { tmp[(4 + p) * n + i] = ds[p]; }
                    for p in 0..8 { tmp[(8 + p) * n + i] = dv[p]; }
                }
                slice[..n * 16].copy_from_slice(&tmp);
            } else {
                for i in 0..n {
                    let o = i * 16;
                    let t = slice[i];
                    let sc = slice[n + i];
                    let ds = u32::from_le_bytes([
                        slice[4 * n + i], slice[5 * n + i], slice[6 * n + i], slice[7 * n + i],
                    ]);
                    let mut vb = [0u8; 8];
                    for p in 0..8 { vb[p] = slice[(8 + p) * n + i]; }
                    let dv = unzz64(u64::from_le_bytes(vb)) as u64;
                    let ks = (t as usize) * 2 + usize::from(sc != 0);
                    let pred_s = next_strtab_off(strtab, prev_s[ks]);
                    let s = pred_s.wrapping_add(unzz32(ds) as u32);
                    prev_s[ks] = s;
                    let v = if sc != 0 {
                        let pv = prev_v[sc as usize];
                        let pred_v = if t == 0x2e { pv.wrapping_add(pending_sz) } else { pv };
                        if t == 0x2e { pending_sz = 0; }
                        let val = pred_v.wrapping_add(dv);
                        prev_v[sc as usize] = val;
                        val
                    } else {
                        if t == 0x24 { pending_sz = dv; }
                        dv
                    };
                    tmp[o..o + 4].copy_from_slice(&s.to_le_bytes());
                    tmp[o + 4] = t;
                    tmp[o + 5] = sc;
                    tmp[o + 6] = slice[2 * n + i];
                    tmp[o + 7] = slice[3 * n + i];
                    tmp[o + 8..o + 16].copy_from_slice(&v.to_le_bytes());
                }
                slice[..n * 16].copy_from_slice(&tmp);
            }
        }
        LKM_KIND_PE_PDATA => {
            let n = slice.len() / 12;
            if n == 0 { return Ok(()); }
            let mut tmp = vec![0u8; n * 12];
            if encode {
                let mut pb = 0u32;
                let mut pu = 0u32;
                for i in 0..n {
                    let o = i * 12;
                    let b = u32::from_le_bytes(slice[o..o + 4].try_into().unwrap());
                    let e = u32::from_le_bytes(slice[o + 4..o + 8].try_into().unwrap());
                    let u = u32::from_le_bytes(slice[o + 8..o + 12].try_into().unwrap());
                    let db = zz32(b.wrapping_sub(pb) as i32).to_le_bytes();
                    let fl = e.wrapping_sub(b).to_le_bytes();
                    let du = zz32(u.wrapping_sub(pu) as i32).to_le_bytes();
                    pb = b;
                    pu = u;
                    for p in 0..4 {
                        tmp[p * n + i] = db[p];
                        tmp[(4 + p) * n + i] = fl[p];
                        tmp[(8 + p) * n + i] = du[p];
                    }
                }
                slice[..n * 12].copy_from_slice(&tmp);
            } else {
                let mut pb = 0u32;
                let mut pu = 0u32;
                for i in 0..n {
                    let o = i * 12;
                    let db = u32::from_le_bytes([slice[i], slice[n + i], slice[2 * n + i], slice[3 * n + i]]);
                    let fl = u32::from_le_bytes([slice[4 * n + i], slice[5 * n + i], slice[6 * n + i], slice[7 * n + i]]);
                    let du = u32::from_le_bytes([slice[8 * n + i], slice[9 * n + i], slice[10 * n + i], slice[11 * n + i]]);
                    pb = pb.wrapping_add(unzz32(db) as u32);
                    let e = pb.wrapping_add(fl);
                    pu = pu.wrapping_add(unzz32(du) as u32);
                    tmp[o..o + 4].copy_from_slice(&pb.to_le_bytes());
                    tmp[o + 4..o + 8].copy_from_slice(&e.to_le_bytes());
                    tmp[o + 8..o + 12].copy_from_slice(&pu.to_le_bytes());
                }
                slice[..n * 12].copy_from_slice(&tmp);
            }
        }
        LKM_KIND_PE_PDATA_V2 => {
            // Predict `begin[i]` from `prev_end` (inter-function gap is almost always 0..15 B padding!)
            let n = slice.len() / 12;
            if n == 0 { return Ok(()); }
            let mut tmp = vec![0u8; n * 12];
            if encode {
                let mut pe = 0u32;
                let mut pu = 0u32;
                for i in 0..n {
                    let o = i * 12;
                    let b = u32::from_le_bytes(slice[o..o + 4].try_into().unwrap());
                    let e = u32::from_le_bytes(slice[o + 4..o + 8].try_into().unwrap());
                    let u = u32::from_le_bytes(slice[o + 8..o + 12].try_into().unwrap());
                    let gap = zz32(b.wrapping_sub(pe) as i32).to_le_bytes();
                    let fl = e.wrapping_sub(b).to_le_bytes();
                    let du = zz32(u.wrapping_sub(pu) as i32).to_le_bytes();
                    pe = e;
                    pu = u;
                    for p in 0..4 {
                        tmp[p * n + i] = gap[p];
                        tmp[(4 + p) * n + i] = fl[p];
                        tmp[(8 + p) * n + i] = du[p];
                    }
                }
                slice[..n * 12].copy_from_slice(&tmp);
            } else {
                let mut pe = 0u32;
                let mut pu = 0u32;
                for i in 0..n {
                    let o = i * 12;
                    let gap = u32::from_le_bytes([slice[i], slice[n + i], slice[2 * n + i], slice[3 * n + i]]);
                    let fl = u32::from_le_bytes([slice[4 * n + i], slice[5 * n + i], slice[6 * n + i], slice[7 * n + i]]);
                    let du = u32::from_le_bytes([slice[8 * n + i], slice[9 * n + i], slice[10 * n + i], slice[11 * n + i]]);
                    let b = pe.wrapping_add(unzz32(gap) as u32);
                    let e = b.wrapping_add(fl);
                    pu = pu.wrapping_add(unzz32(du) as u32);
                    pe = e;
                    tmp[o..o + 4].copy_from_slice(&b.to_le_bytes());
                    tmp[o + 4..o + 8].copy_from_slice(&e.to_le_bytes());
                    tmp[o + 8..o + 12].copy_from_slice(&pu.to_le_bytes());
                }
                slice[..n * 12].copy_from_slice(&tmp);
            }
        }
        LKM_KIND_ELF_RELA => {
            let n = slice.len() / 24;
            if n == 0 { return Ok(()); }
            let mut tmp = vec![0u8; n * 24];
            if encode {
                let (mut po, mut pi, mut pa) = (0u64, 0u64, 0u64);
                for i in 0..n {
                    let o = i * 24;
                    let ro = u64::from_le_bytes(slice[o..o + 8].try_into().unwrap());
                    let ri = u64::from_le_bytes(slice[o + 8..o + 16].try_into().unwrap());
                    let ra = u64::from_le_bytes(slice[o + 16..o + 24].try_into().unwrap());
                    let dro = zz64(ro.wrapping_sub(po) as i64).to_le_bytes();
                    let dri = zz64(ri.wrapping_sub(pi) as i64).to_le_bytes();
                    let dra = zz64(ra.wrapping_sub(pa) as i64).to_le_bytes();
                    po = ro; pi = ri; pa = ra;
                    for p in 0..8 {
                        tmp[p * n + i] = dro[p];
                        tmp[(8 + p) * n + i] = dri[p];
                        tmp[(16 + p) * n + i] = dra[p];
                    }
                }
                slice[..n * 24].copy_from_slice(&tmp);
            } else {
                let (mut po, mut pi, mut pa) = (0u64, 0u64, 0u64);
                for i in 0..n {
                    let o = i * 24;
                    let mut b0 = [0u8; 8];
                    let mut b1 = [0u8; 8];
                    let mut b2 = [0u8; 8];
                    for p in 0..8 {
                        b0[p] = slice[p * n + i];
                        b1[p] = slice[(8 + p) * n + i];
                        b2[p] = slice[(16 + p) * n + i];
                    }
                    po = po.wrapping_add(unzz64(u64::from_le_bytes(b0)) as u64);
                    pi = pi.wrapping_add(unzz64(u64::from_le_bytes(b1)) as u64);
                    pa = pa.wrapping_add(unzz64(u64::from_le_bytes(b2)) as u64);
                    tmp[o..o + 8].copy_from_slice(&po.to_le_bytes());
                    tmp[o + 8..o + 16].copy_from_slice(&pi.to_le_bytes());
                    tmp[o + 16..o + 24].copy_from_slice(&pa.to_le_bytes());
                }
                slice[..n * 24].copy_from_slice(&tmp);
            }
        }
        LKM_KIND_ELF_SYM => {
            let n = slice.len() / 24;
            if n == 0 { return Ok(()); }
            let mut tmp = vec![0u8; n * 24];
            if encode {
                let (mut pn, mut pv) = (0u32, 0u64);
                for i in 0..n {
                    let o = i * 24;
                    let sn = u32::from_le_bytes(slice[o..o + 4].try_into().unwrap());
                    let dn = zz32(sn.wrapping_sub(pn) as i32).to_le_bytes();
                    pn = sn;
                    let val = u64::from_le_bytes(slice[o + 8..o + 16].try_into().unwrap());
                    let dv = zz64(val.wrapping_sub(pv) as i64).to_le_bytes();
                    pv = val;
                    let ssz = &slice[o + 16..o + 24];
                    for p in 0..4 { tmp[p * n + i] = dn[p]; }
                    tmp[4 * n + i] = slice[o + 4];
                    tmp[5 * n + i] = slice[o + 5];
                    tmp[6 * n + i] = slice[o + 6];
                    tmp[7 * n + i] = slice[o + 7];
                    for p in 0..8 {
                        tmp[(8 + p) * n + i] = dv[p];
                        tmp[(16 + p) * n + i] = ssz[p];
                    }
                }
                slice[..n * 24].copy_from_slice(&tmp);
            } else {
                let (mut pn, mut pv) = (0u32, 0u64);
                for i in 0..n {
                    let o = i * 24;
                    let dn = u32::from_le_bytes([slice[i], slice[n + i], slice[2 * n + i], slice[3 * n + i]]);
                    pn = pn.wrapping_add(unzz32(dn) as u32);
                    let mut vb = [0u8; 8];
                    let mut sb = [0u8; 8];
                    for p in 0..8 {
                        vb[p] = slice[(8 + p) * n + i];
                        sb[p] = slice[(16 + p) * n + i];
                    }
                    pv = pv.wrapping_add(unzz64(u64::from_le_bytes(vb)) as u64);
                    tmp[o..o + 4].copy_from_slice(&pn.to_le_bytes());
                    tmp[o + 4] = slice[4 * n + i];
                    tmp[o + 5] = slice[5 * n + i];
                    tmp[o + 6] = slice[6 * n + i];
                    tmp[o + 7] = slice[7 * n + i];
                    tmp[o + 8..o + 16].copy_from_slice(&pv.to_le_bytes());
                    tmp[o + 16..o + 24].copy_from_slice(&sb);
                }
                slice[..n * 24].copy_from_slice(&tmp);
            }
        }
        LKM_KIND_ELF_SYM_V2 => {
            // Predictive ELF `.symtab`/`.dynsym`:
            // - Next-NUL `st_name` prediction from linked `.strtab`/`.dynstr` (skipping `st_name == 0`)
            // - Per-`shndx` `st_value` prediction using `prev_val[shndx] + prev_size[shndx]`
            let strtab = strtab_opt.ok_or_else(|| anyhow::anyhow!("LKM1 ELF_SYM_V2 missing strtab"))?;
            let n = slice.len() / 24;
            if n == 0 { return Ok(()); }
            let mut tmp = vec![0u8; n * 24];
            let mut prev_n = 0u32;
            let mut prev_v: std::collections::HashMap<u16, (u64, u64)> = std::collections::HashMap::new();
            if encode {
                for i in 0..n {
                    let o = i * 24;
                    let nm = u32::from_le_bytes(slice[o..o + 4].try_into().unwrap());
                    let info = slice[o + 4];
                    let oth = slice[o + 5];
                    let shn = u16::from_le_bytes(slice[o + 6..o + 8].try_into().unwrap());
                    let val = u64::from_le_bytes(slice[o + 8..o + 16].try_into().unwrap());
                    let ssz = u64::from_le_bytes(slice[o + 16..o + 24].try_into().unwrap());
                    let pred_n = if prev_n > 0 && (prev_n as usize) < strtab.len() {
                        strtab[prev_n as usize..]
                            .iter()
                            .position(|&b| b == 0)
                            .map(|r| (prev_n as usize + r + 1) as u32)
                            .unwrap_or(prev_n)
                    } else {
                        prev_n
                    };
                    let dn = zz32(nm.wrapping_sub(pred_n) as i32).to_le_bytes();
                    if nm != 0 { prev_n = nm; }
                    let dv_raw = if shn != 0 && shn < 0xfff0 {
                        let (pv, psz) = prev_v.get(&shn).copied().unwrap_or((0, 0));
                        let pred_v = pv.wrapping_add(psz);
                        prev_v.insert(shn, (val, ssz));
                        val.wrapping_sub(pred_v)
                    } else {
                        val
                    };
                    let dv = zz64(dv_raw as i64).to_le_bytes();
                    let sb = ssz.to_le_bytes();
                    tmp[i] = info;
                    tmp[n + i] = oth;
                    tmp[2 * n + i] = (shn & 0xff) as u8;
                    tmp[3 * n + i] = (shn >> 8) as u8;
                    for p in 0..4 { tmp[(4 + p) * n + i] = dn[p]; }
                    for p in 0..8 {
                        tmp[(8 + p) * n + i] = dv[p];
                        tmp[(16 + p) * n + i] = sb[p];
                    }
                }
                slice[..n * 24].copy_from_slice(&tmp);
            } else {
                for i in 0..n {
                    let o = i * 24;
                    let info = slice[i];
                    let oth = slice[n + i];
                    let shn = u16::from_le_bytes([slice[2 * n + i], slice[3 * n + i]]);
                    let dn = u32::from_le_bytes([
                        slice[4 * n + i], slice[5 * n + i], slice[6 * n + i], slice[7 * n + i],
                    ]);
                    let mut vb = [0u8; 8];
                    let mut sb = [0u8; 8];
                    for p in 0..8 {
                        vb[p] = slice[(8 + p) * n + i];
                        sb[p] = slice[(16 + p) * n + i];
                    }
                    let dv = unzz64(u64::from_le_bytes(vb)) as u64;
                    let ssz = u64::from_le_bytes(sb);
                    let pred_n = if prev_n > 0 && (prev_n as usize) < strtab.len() {
                        strtab[prev_n as usize..]
                            .iter()
                            .position(|&b| b == 0)
                            .map(|r| (prev_n as usize + r + 1) as u32)
                            .unwrap_or(prev_n)
                    } else {
                        prev_n
                    };
                    let nm = pred_n.wrapping_add(unzz32(dn) as u32);
                    if nm != 0 { prev_n = nm; }
                    let val = if shn != 0 && shn < 0xfff0 {
                        let (pv, psz) = prev_v.get(&shn).copied().unwrap_or((0, 0));
                        let pred_v = pv.wrapping_add(psz);
                        let v = pred_v.wrapping_add(dv);
                        prev_v.insert(shn, (v, ssz));
                        v
                    } else {
                        dv
                    };
                    tmp[o..o + 4].copy_from_slice(&nm.to_le_bytes());
                    tmp[o + 4] = info;
                    tmp[o + 5] = oth;
                    tmp[o + 6..o + 8].copy_from_slice(&shn.to_le_bytes());
                    tmp[o + 8..o + 16].copy_from_slice(&val.to_le_bytes());
                    tmp[o + 16..o + 24].copy_from_slice(&sb);
                }
                slice[..n * 24].copy_from_slice(&tmp);
            }
        }
        other => bail!("unknown LKM1 table kind {other}"),
    }
    Ok(())
}

/// Minimal, self-contained FIPS 180-4 SHA-256 (0 external crate deps) for zero-byte recomputation
/// of Mach-O `LC_CODE_SIGNATURE` CodeDirectory page hashes in parallel across all CPU cores!
fn sha256_bytes(msg: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let compress = |h: &mut [u32; 8], blk: &[u8]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(blk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    };
    let full = msg.len() & !63;
    for chunk in msg[..full].as_chunks::<64>().0 {
        compress(&mut h, chunk);
    }
    let mut tail = [0u8; 128];
    let rem = msg.len() - full;
    tail[..rem].copy_from_slice(&msg[full..]);
    tail[rem] = 0x80;
    let pad_len = if rem + 1 + 8 <= 64 { 64 } else { 128 };
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    tail[pad_len - 8..pad_len].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &tail[..64]);
    if pad_len == 128 {
        compress(&mut h, &tail[64..128]);
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[i * 4..i * 4 + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

/// Zero-byte derived synthesis of ELF `.gnu.hash` from `.dynsym` + `.dynstr`.
fn synthesize_gnu_hash(dynsym: &[u8], dynstr: &[u8], hdr16: [u8; 16]) -> Option<Vec<u8>> {
    let nbuckets = u32::from_le_bytes(hdr16[0..4].try_into().unwrap()) as usize;
    let symoffset = u32::from_le_bytes(hdr16[4..8].try_into().unwrap()) as usize;
    let bloom_sz = u32::from_le_bytes(hdr16[8..12].try_into().unwrap()) as usize;
    let bloom_shift = u32::from_le_bytes(hdr16[12..16].try_into().unwrap());
    let nsyms = dynsym.len() / 24;
    if nbuckets == 0 || bloom_sz == 0 || symoffset > nsyms || bloom_shift >= 64 {
        return None;
    }
    let mut bloom = vec![0u64; bloom_sz];
    let mut buckets = vec![0u32; nbuckets];
    let n_hashed = nsyms - symoffset;
    let mut hashes = Vec::with_capacity(n_hashed);
    for idx in symoffset..nsyms {
        let st_name = u32::from_le_bytes(dynsym[idx * 24..idx * 24 + 4].try_into().unwrap()) as usize;
        if st_name >= dynstr.len() {
            return None;
        }
        let end = dynstr[st_name..].iter().position(|&b| b == 0).map(|p| st_name + p)?;
        let mut h = 5381u32;
        for &c in &dynstr[st_name..end] {
            h = h.wrapping_shl(5).wrapping_add(h).wrapping_add(c as u32);
        }
        hashes.push(h);
        let word = ((h as usize) / 64) % bloom_sz;
        bloom[word] |= (1u64 << (h % 64)) | (1u64 << ((h >> bloom_shift) % 64));
    }
    let mut chains = Vec::with_capacity(n_hashed);
    for (rel_i, &h) in hashes.iter().enumerate() {
        let sym_i = (symoffset + rel_i) as u32;
        let bkt = (h as usize) % nbuckets;
        if buckets[bkt] == 0 {
            buckets[bkt] = sym_i;
        }
        let is_last = (rel_i + 1 == n_hashed) || (((hashes[rel_i + 1] as usize) % nbuckets) != bkt);
        chains.push((h & !1u32) | if is_last { 1 } else { 0 });
    }
    let mut out = Vec::with_capacity(16 + bloom_sz * 8 + nbuckets * 4 + n_hashed * 4);
    out.extend_from_slice(&hdr16);
    for w in bloom { out.extend_from_slice(&w.to_le_bytes()); }
    for b in buckets { out.extend_from_slice(&b.to_le_bytes()); }
    for c in chains { out.extend_from_slice(&c.to_le_bytes()); }
    Some(out)
}

/// Find and verify all SHA-256 CodeDirectory page-hash arrays in a Mach-O `LC_CODE_SIGNATURE` superblob.
/// Returns `Vec<(slot_array_file_off, code_limit, page_sz, n_code_slots)>` verified 100% bit-exact against `raw`.
fn find_macho_codesig_sha256_slots(raw: &[u8], cs_off: usize, cs_sz: usize) -> Vec<(u64, u64, u32, u32)> {
    let mut out = Vec::new();
    if cs_off.saturating_add(cs_sz) > raw.len() || cs_sz < 12 {
        return out;
    }
    let sb = &raw[cs_off..cs_off + cs_sz];
    let magic = u32::from_be_bytes(sb[0..4].try_into().unwrap());
    let count = u32::from_be_bytes(sb[8..12].try_into().unwrap()) as usize;
    if magic != 0xFADE_0CC0 || 12 + count.saturating_mul(8) > cs_sz {
        return out;
    }
    for i in 0..count {
        let boff = u32::from_be_bytes(sb[12 + i * 8 + 4..12 + i * 8 + 8].try_into().unwrap()) as usize;
        if boff + 44 > cs_sz {
            continue;
        }
        let bmagic = u32::from_be_bytes(sb[boff..boff + 4].try_into().unwrap());
        if bmagic != 0xFADE_0C02 {
            continue; // CSMAGIC_CODEDIRECTORY
        }
        let hash_off = u32::from_be_bytes(sb[boff + 16..boff + 20].try_into().unwrap()) as usize;
        let n_code = u32::from_be_bytes(sb[boff + 28..boff + 32].try_into().unwrap()) as usize;
        let code_lim = u32::from_be_bytes(sb[boff + 32..boff + 36].try_into().unwrap()) as usize;
        let hash_sz = sb[boff + 36] as usize;
        let hash_type = sb[boff + 37];
        let page_log = sb[boff + 39] as u32;
        if hash_type != 2 || hash_sz != 32 || n_code == 0 || !(10..=20).contains(&page_log) {
            continue; // SHA-256 (32 B) only
        }
        let page_sz = 1usize << page_log;
        let arr_rel = boff.saturating_add(hash_off);
        let arr_len = n_code.saturating_mul(32);
        let arr_off = cs_off.saturating_add(arr_rel);
        if arr_rel.saturating_add(arr_len) > cs_sz || code_lim > cs_off || code_lim > raw.len() {
            continue;
        }
        // Verify 100% of page hashes in parallel before zeroing!
        let all_match = (0..n_code).into_par_iter().all(|slot| {
            let ps = slot * page_sz;
            let pe = (ps + page_sz).min(code_lim);
            if ps >= code_lim {
                return false;
            }
            let got = sha256_bytes(&raw[ps..pe]);
            got.as_slice() == &raw[arr_off + slot * 32..arr_off + (slot + 1) * 32]
        });
        if all_match {
            out.push((arr_off as u64, code_lim as u64, page_sz as u32, n_code as u32));
        }
    }
    out
}

#[inline]
fn uleb64_len(mut v: u64) -> usize {
    let mut n = 1usize;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

#[inline]
fn push_uleb64(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            out.push(b | 0x80);
        } else {
            out.push(b);
            break;
        }
    }
}

/// Zero-byte derived synthesis of Apple `ld64`/`ld-prime` Mach-O dyld export trie from `LC_SYMTAB`
/// (`nlist_64` + string table) + `__TEXT` `vmaddr`.
/// Returns synthesized trie bytes (exact length `exp_sz` with trailing zero alignment padding) if valid.
fn synthesize_macho_export_trie(
    nlist: &[u8],
    strtab: &[u8],
    text_vmaddr: u64,
    exp_sz: usize,
    root_pad: u8,
) -> Option<Vec<u8>> {
    let nsyms = nlist.len() / 16;
    let mut syms: Vec<(&[u8], u64, u64)> = Vec::new();
    for i in 0..nsyms {
        let o = i * 16;
        let t = nlist[o + 4];
        if t != 0x0F {
            continue; // N_EXT | N_SECT
        }
        let s = u32::from_le_bytes(nlist[o..o + 4].try_into().unwrap()) as usize;
        let desc = u16::from_le_bytes(nlist[o + 6..o + 8].try_into().unwrap());
        let val = u64::from_le_bytes(nlist[o + 8..o + 16].try_into().unwrap());
        if s >= strtab.len() || val < text_vmaddr {
            return None;
        }
        let nul = strtab[s..].iter().position(|&b| b == 0)?;
        let name = &strtab[s..s + nul];
        if name.is_empty() {
            return None;
        }
        let fl = if (desc & 0x0080) != 0 { 0x04u64 } else { 0u64 }; // N_WEAK_DEF -> EXPORT_SYMBOL_FLAGS_WEAK_DEFINITION
        syms.push((name, fl, val - text_vmaddr));
    }
    if syms.is_empty() {
        return None;
    }
    syms.sort_unstable_by(|a, b| a.0.cmp(b.0));

    struct TrieNode<'a> {
        term: Vec<u8>,
        children: Vec<(&'a [u8], usize)>,
        off: usize,
    }
    let mut nodes: Vec<TrieNode> = Vec::with_capacity(syms.len() * 2);
    nodes.push(TrieNode { term: Vec::new(), children: Vec::new(), off: 0 });

    for (name, fl, addr) in syms {
        let mut cur = 0usize;
        let mut rem = name;
        while !rem.is_empty() {
            let mut found = None;
            for (ci, &(edge, child_idx)) in nodes[cur].children.iter().enumerate() {
                if edge[0] == rem[0] {
                    found = Some((ci, edge, child_idx));
                    break;
                }
            }
            match found {
                None => {
                    let nn = nodes.len();
                    nodes.push(TrieNode { term: Vec::new(), children: Vec::new(), off: 0 });
                    nodes[cur].children.push((rem, nn));
                    cur = nn;
                    rem = &[];
                }
                Some((ci, edge, child_idx)) => {
                    let lim = edge.len().min(rem.len());
                    let mut k = 0usize;
                    while k < lim && edge[k] == rem[k] {
                        k += 1;
                    }
                    if k == edge.len() {
                        cur = child_idx;
                        rem = &rem[k..];
                    } else {
                        let mid = nodes.len();
                        nodes.push(TrieNode {
                            term: Vec::new(),
                            children: vec![(&edge[k..], child_idx)],
                            off: 0,
                        });
                        nodes[cur].children[ci] = (&edge[..k], mid);
                        cur = mid;
                        rem = &rem[k..];
                    }
                }
            }
        }
        let term = &mut nodes[cur].term;
        term.clear();
        push_uleb64(term, fl);
        push_uleb64(term, addr);
    }

    // Sort children lexicographically at every node (ld64/ld-prime canonical order)
    for nd in &mut nodes {
        if nd.children.len() > 1 {
            nd.children.sort_unstable_by(|a, b| a.0.cmp(b.0));
        }
    }

    // Order nodes: root FIRST, then post-order DFS of root's children (iterative stack, no recursion limit)
    let mut ordered: Vec<usize> = Vec::with_capacity(nodes.len());
    ordered.push(0);
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(128);
    for &(_, ch) in nodes[0].children.iter().rev() {
        stack.push((ch, 0));
    }
    while let Some((nid, ci)) = stack.pop() {
        if ci < nodes[nid].children.len() {
            stack.push((nid, ci + 1));
            let ch = nodes[nid].children[ci].1;
            stack.push((ch, 0));
        } else {
            ordered.push(nid);
        }
    }

    // Fixed-point offset convergence
    let pad = root_pad as usize;
    let mut total = 0usize;
    for _ in 0..16 {
        let mut cur_off = 0usize;
        let mut changed = false;
        for (idx, &nid) in ordered.iter().enumerate() {
            if nodes[nid].off != cur_off {
                nodes[nid].off = cur_off;
                changed = true;
            }
            let nd = &nodes[nid];
            let mut sz = uleb64_len(nd.term.len() as u64) + nd.term.len() + 1;
            for &(edge, ch) in &nd.children {
                sz += edge.len() + 1 + uleb64_len(nodes[ch].off as u64);
            }
            cur_off += sz;
            if idx == 0 {
                cur_off += pad;
            }
        }
        total = cur_off;
        if !changed {
            break;
        }
    }
    if total > exp_sz {
        return None;
    }

    let mut out = Vec::with_capacity(exp_sz);
    for (idx, &nid) in ordered.iter().enumerate() {
        let nd = &nodes[nid];
        push_uleb64(&mut out, nd.term.len() as u64);
        out.extend_from_slice(&nd.term);
        if nd.children.len() > 255 {
            return None;
        }
        out.push(nd.children.len() as u8);
        for &(edge, ch) in &nd.children {
            out.extend_from_slice(edge);
            out.push(0);
            push_uleb64(&mut out, nodes[ch].off as u64);
        }
        if idx == 0 && pad > 0 {
            out.resize(out.len() + pad, 0);
        }
    }
    out.resize(exp_sz, 0);
    Some(out)
}

/// Canonicalize Windows PE32+ `UNWIND_INFO` structures inside `.rdata` referenced by `.pdata`:
/// - Replaces 12-byte chained `RUNTIME_FUNCTION` records (`UNW_FLAG_CHAININFO`) with zeros in `.rdata`
///   and encodes each as a tiny `zigzag(parent_pdata_idx - self_pdata_idx)` varint (almost always -1/-2 -> ~5.6 KiB!).
/// - Replaces 4-byte `ExceptionHandler` RVAs (`UNW_FLAG_EHANDLER`/`UHANDLER`) with zeros in `.rdata`
///   and encodes them via `encode_hot_u32_stream` (~2 KiB!).
///
/// Returns `Some(payload_bytes)` only if 100% of chained records exist verbatim in `.pdata` and 0 slots collide with `ABS_SENTINEL64`!
fn encode_pe_unwind_in_place(
    body: &mut [u8],
    rdata_rva: u32,
    rdata_off: usize,
    rdata_sz: usize,
    pdata_off: usize,
    pdata_sz: usize,
) -> Option<Vec<u8>> {
    if rdata_off.saturating_add(rdata_sz) > body.len()
        || pdata_off.saturating_add(pdata_sz) > body.len()
        || (rdata_off < pdata_off + pdata_sz && pdata_off < rdata_off + rdata_sz)
    {
        return None;
    }
    let n_pdata = pdata_sz / 12;
    if n_pdata < 64 {
        return None;
    }
    let mut pdata_map: std::collections::HashMap<(u32, u32, u32), u32> =
        std::collections::HashMap::with_capacity(n_pdata);
    let mut first_owner: std::collections::HashMap<u32, u32> =
        std::collections::HashMap::with_capacity(n_pdata / 2);
    for idx in 0..n_pdata {
        let o = pdata_off + idx * 12;
        let b = u32::from_le_bytes(body[o..o + 4].try_into().unwrap());
        let e = u32::from_le_bytes(body[o + 4..o + 8].try_into().unwrap());
        let u = u32::from_le_bytes(body[o + 8..o + 12].try_into().unwrap());
        if b == 0 && e == 0 && u == 0 {
            continue;
        }
        pdata_map.entry((b, e, u)).or_insert(idx as u32);
        if u >= rdata_rva && (u - rdata_rva) as usize + 4 <= rdata_sz {
            first_owner.entry(u).or_insert(idx as u32);
        }
    }
    let mut u_list: Vec<(u32, u32)> = first_owner.into_iter().collect();
    u_list.sort_unstable_by_key(|&(u, _)| u);

    let sent64 = ABS_SENTINEL64.to_le_bytes();
    let has_sentinel64 = |rdata: &[u8], rel_s: usize, rel_e: usize| -> bool {
        let a0 = rel_s & !7;
        let a1 = (rel_e + 7) & !7;
        let mut p = a0;
        while p + 8 <= a1 && p + 8 <= rdata.len() {
            if rdata[p..p + 8] == sent64 {
                return true;
            }
            p += 8;
        }
        false
    };

    let mut chain_slots: Vec<(usize, i32)> = Vec::new();
    let mut eh_slots: Vec<(usize, u32)> = Vec::new();
    {
        let rdata = &body[rdata_off..rdata_off + rdata_sz];
        for &(urva, self_idx) in &u_list {
            let rel = (urva - rdata_rva) as usize;
            if rel + 4 > rdata.len() {
                continue;
            }
            let vf = rdata[rel];
            let ver = vf & 7;
            if ver != 1 && ver != 2 {
                continue;
            }
            let flags = vf >> 3;
            let ncodes = rdata[rel + 2] as usize;
            let after = rel + 4 + ((ncodes + 1) & !1) * 2;
            if (flags & 4) != 0 && after + 12 <= rdata.len() {
                if has_sentinel64(rdata, after, after + 12) {
                    return None;
                }
                let b = u32::from_le_bytes(rdata[after..after + 4].try_into().unwrap());
                let e = u32::from_le_bytes(rdata[after + 4..after + 8].try_into().unwrap());
                let u = u32::from_le_bytes(rdata[after + 8..after + 12].try_into().unwrap());
                let &parent_idx = pdata_map.get(&(b, e, u))?;
                chain_slots.push((after, (parent_idx as i32) - (self_idx as i32)));
            } else if (flags & 3) != 0 && after + 4 <= rdata.len() {
                if has_sentinel64(rdata, after, after + 4) {
                    return None;
                }
                let h = u32::from_le_bytes(rdata[after..after + 4].try_into().unwrap());
                eh_slots.push((after, h));
            }
        }
    }
    if chain_slots.len() + eh_slots.len() < 64 {
        return None;
    }
    // Zero the canonicalized slots in `.rdata`!
    let rdata = &mut body[rdata_off..rdata_off + rdata_sz];
    for &(rel, _) in &chain_slots {
        rdata[rel..rel + 12].fill(0);
    }
    for &(rel, _) in &eh_slots {
        rdata[rel..rel + 4].fill(0);
    }
    let mut payload = Vec::with_capacity(16 + chain_slots.len() * 2 + eh_slots.len() * 2);
    payload.extend_from_slice(&(chain_slots.len() as u32).to_le_bytes());
    payload.extend_from_slice(&(eh_slots.len() as u32).to_le_bytes());
    for &(_, diff) in &chain_slots {
        push_uleb64(&mut payload, zz32(diff) as u64);
    }
    let eh_vals: Vec<u32> = eh_slots.into_iter().map(|(_, h)| h).collect();
    encode_hot_u32_stream(&mut payload, &eh_vals, 3);
    Some(payload)
}

fn restore_pe_unwind_in_place(
    body: &mut [u8],
    rdata_rva: u32,
    rdata_off: usize,
    rdata_sz: usize,
    pdata_off: usize,
    pdata_sz: usize,
    payload: &[u8],
) -> Result<()> {
    if payload.len() < 8
        || rdata_off.saturating_add(rdata_sz) > body.len()
        || pdata_off.saturating_add(pdata_sz) > body.len()
        || (rdata_off < pdata_off + pdata_sz && pdata_off < rdata_off + rdata_sz)
    {
        bail!("LKM1 PE_UNWIND invalid bounds");
    }
    let n_chain = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let n_eh = u32::from_le_bytes(payload[4..8].try_into().unwrap()) as usize;
    let mut pos = 8usize;
    let mut chain_diffs = Vec::with_capacity(n_chain);
    for _ in 0..n_chain {
        chain_diffs.push(unzz32(read_uleb64(payload, &mut pos)? as u32));
    }
    let eh_vals = decode_hot_u32_stream(payload, &mut pos, n_eh)?;
    if pos != payload.len() {
        bail!("LKM1 PE_UNWIND trailing bytes ({pos} != {})", payload.len());
    }

    let n_pdata = pdata_sz / 12;
    let mut pdata_recs: Vec<[u8; 12]> = Vec::with_capacity(n_pdata);
    let mut first_owner: std::collections::HashMap<u32, u32> =
        std::collections::HashMap::with_capacity(n_pdata / 2);
    for idx in 0..n_pdata {
        let o = pdata_off + idx * 12;
        let rec: [u8; 12] = body[o..o + 12].try_into().unwrap();
        let b = u32::from_le_bytes(rec[0..4].try_into().unwrap());
        let e = u32::from_le_bytes(rec[4..8].try_into().unwrap());
        let u = u32::from_le_bytes(rec[8..12].try_into().unwrap());
        pdata_recs.push(rec);
        if (b != 0 || e != 0 || u != 0) && u >= rdata_rva && (u - rdata_rva) as usize + 4 <= rdata_sz {
            first_owner.entry(u).or_insert(idx as u32);
        }
    }
    let mut u_list: Vec<(u32, u32)> = first_owner.into_iter().collect();
    u_list.sort_unstable_by_key(|&(u, _)| u);

    let rdata = &mut body[rdata_off..rdata_off + rdata_sz];
    let mut ic = 0usize;
    let mut ie = 0usize;
    for &(urva, self_idx) in &u_list {
        let rel = (urva - rdata_rva) as usize;
        if rel + 4 > rdata.len() {
            continue;
        }
        let vf = rdata[rel];
        let ver = vf & 7;
        if ver != 1 && ver != 2 {
            continue;
        }
        let flags = vf >> 3;
        let ncodes = rdata[rel + 2] as usize;
        let after = rel + 4 + ((ncodes + 1) & !1) * 2;
        if (flags & 4) != 0 && after + 12 <= rdata.len() {
            if ic >= chain_diffs.len() {
                bail!("LKM1 PE_UNWIND chain underrun");
            }
            let pidx = (self_idx as i64 + chain_diffs[ic] as i64) as usize;
            ic += 1;
            if pidx >= pdata_recs.len() {
                bail!("LKM1 PE_UNWIND parent pdata idx {pidx} OOB");
            }
            rdata[after..after + 12].copy_from_slice(&pdata_recs[pidx]);
        } else if (flags & 3) != 0 && after + 4 <= rdata.len() {
            if ie >= eh_vals.len() {
                bail!("LKM1 PE_UNWIND eh underrun");
            }
            rdata[after..after + 4].copy_from_slice(&eh_vals[ie].to_le_bytes());
            ie += 1;
        }
    }
    if ic != n_chain || ie != n_eh {
        bail!("LKM1 PE_UNWIND count mismatch (chain {ic}/{n_chain}, eh {ie}/{n_eh})");
    }
    Ok(())
}

/// Synthesize Mach-O `LC_FUNCTION_STARTS` from `nlist_64` non-STAB section-1 addresses + tiny
/// symmetric-difference patch list (`add` and `rem`).
fn build_macho_func_starts_bytes(
    nlist: &[u8],
    text_vmaddr: u64,
    add: &[u64],
    rem: &[u64],
    target_len: usize,
) -> Option<Vec<u8>> {
    let nsyms = nlist.len() / 16;
    let mut addrs: Vec<u64> = Vec::with_capacity(nsyms / 4 + add.len());
    for i in 0..nsyms {
        let o = i * 16;
        let t = nlist[o + 4];
        let sc = nlist[o + 5];
        if sc == 1 && (t & 0xE0) == 0 {
            let v = u64::from_le_bytes(nlist[o + 8..o + 16].try_into().unwrap());
            if v >= text_vmaddr {
                addrs.push(v - text_vmaddr);
            }
        }
    }
    addrs.extend_from_slice(add);
    addrs.sort_unstable();
    addrs.dedup();
    if !rem.is_empty() {
        addrs.retain(|a| rem.binary_search(a).is_err());
    }
    let mut out = Vec::with_capacity(target_len);
    let mut prev = 0u64;
    for a in addrs {
        push_uleb64(&mut out, a.checked_sub(prev)?);
        prev = a;
    }
    out.push(0);
    if out.len() > target_len {
        return None;
    }
    out.resize(target_len, 0);
    Some(out)
}

fn encode_macho_func_starts_patch(
    fraw: &[u8],
    nlist: &[u8],
    text_vmaddr: u64,
) -> Option<Vec<u8>> {
    // Decode ULEB128 delta sequence in `fraw`
    let mut faddrs: Vec<u64> = Vec::with_capacity(fraw.len() / 2);
    let mut pos = 0usize;
    let mut cur = 0u64;
    while pos < fraw.len() {
        let d = read_uleb64(fraw, &mut pos).ok()?;
        if d == 0 {
            break;
        }
        cur = cur.checked_add(d)?;
        faddrs.push(cur);
    }
    if faddrs.len() < 64 || fraw[pos..].iter().any(|&b| b != 0) {
        return None;
    }
    let nsyms = nlist.len() / 16;
    let mut saddrs: Vec<u64> = Vec::with_capacity(nsyms / 4);
    for i in 0..nsyms {
        let o = i * 16;
        let t = nlist[o + 4];
        let sc = nlist[o + 5];
        if sc == 1 && (t & 0xE0) == 0 {
            let v = u64::from_le_bytes(nlist[o + 8..o + 16].try_into().unwrap());
            if v >= text_vmaddr {
                saddrs.push(v - text_vmaddr);
            }
        }
    }
    saddrs.sort_unstable();
    saddrs.dedup();
    // Compute sorted symmetric diff (add = faddrs \ saddrs, rem = saddrs \ faddrs)
    let mut add = Vec::new();
    let mut rem = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < faddrs.len() && j < saddrs.len() {
        match faddrs[i].cmp(&saddrs[j]) {
            std::cmp::Ordering::Less => { add.push(faddrs[i]); i += 1; }
            std::cmp::Ordering::Greater => { rem.push(saddrs[j]); j += 1; }
            std::cmp::Ordering::Equal => { i += 1; j += 1; }
        }
    }
    add.extend_from_slice(&faddrs[i..]);
    rem.extend_from_slice(&saddrs[j..]);
    // Only synthesize when patch is tiny (< 5% of functions and <= 4096 entries)
    if add.len() + rem.len() > 4096 || (add.len() + rem.len()) * 20 > faddrs.len() {
        return None;
    }
    let rebuilt = build_macho_func_starts_bytes(nlist, text_vmaddr, &add, &rem, fraw.len())?;
    if rebuilt.as_slice() != fraw {
        return None;
    }
    let mut payload = Vec::with_capacity(16 + (add.len() + rem.len()) * 4);
    push_uleb64(&mut payload, add.len() as u64);
    let mut pv = 0u64;
    for &a in &add {
        push_uleb64(&mut payload, a - pv);
        pv = a;
    }
    push_uleb64(&mut payload, rem.len() as u64);
    pv = 0;
    for &r in &rem {
        push_uleb64(&mut payload, r - pv);
        pv = r;
    }
    Some(payload)
}

/// Synthesize Windows PE32+ `.reloc` (`IMAGE_REL_BASED_DIR64` base relocations) from 8-byte aligned
/// `[image_base, image_base + size_of_image)` pointer scans of `.rdata`/`.data` + tiny symmetric diff.
fn build_pe_reloc_bytes(
    body: &[u8],
    image_base: u64,
    size_of_image: u64,
    scan_secs: &[(u32, usize, usize)],
    add: &[u32],
    rem: &[u32],
    target_len: usize,
) -> Option<Vec<u8>> {
    let va_hi = image_base.saturating_add(size_of_image);
    let mut rvas: Vec<u32> = Vec::with_capacity(65536);
    for &(sec_rva, sec_off, sec_sz) in scan_secs {
        if sec_off.saturating_add(sec_sz) > body.len() {
            return None;
        }
        let sl = &body[sec_off..sec_off + sec_sz];
        let mut i = 0usize;
        while i + 8 <= sec_sz {
            let v = u64::from_le_bytes(sl[i..i + 8].try_into().unwrap());
            if v >= image_base && v < va_hi {
                rvas.push(sec_rva.wrapping_add(i as u32));
            }
            i += 8;
        }
    }
    rvas.extend_from_slice(add);
    rvas.sort_unstable();
    rvas.dedup();
    if !rem.is_empty() {
        rvas.retain(|r| rem.binary_search(r).is_err());
    }
    let mut out = Vec::with_capacity(target_len);
    let mut i = 0usize;
    while i < rvas.len() {
        let page = rvas[i] & !0xFFF;
        let start = i;
        while i < rvas.len() && (rvas[i] & !0xFFF) == page {
            i += 1;
        }
        let cnt = i - start;
        let padded = (cnt + 1) & !1;
        let blk_sz = (8 + padded * 2) as u32;
        out.extend_from_slice(&page.to_le_bytes());
        out.extend_from_slice(&blk_sz.to_le_bytes());
        for &r in &rvas[start..i] {
            let e = ((10u16) << 12) | ((r & 0xFFF) as u16);
            out.extend_from_slice(&e.to_le_bytes());
        }
        if (cnt & 1) != 0 {
            out.extend_from_slice(&0u16.to_le_bytes());
        }
    }
    if out.len() != target_len {
        return None;
    }
    Some(out)
}

fn encode_pe_reloc_patch(
    raw: &[u8],
    reloc_off: usize,
    reloc_sz: usize,
    image_base: u64,
    size_of_image: u64,
    scan_secs: &[(u32, usize, usize)],
) -> Option<Vec<u8>> {
    if reloc_off.saturating_add(reloc_sz) > raw.len() {
        return None;
    }
    let rel_raw = &raw[reloc_off..reloc_off + reloc_sz];
    let mut actual: Vec<u32> = Vec::with_capacity(reloc_sz / 2);
    let mut pos = 0usize;
    while pos + 8 <= rel_raw.len() {
        let page = u32::from_le_bytes(rel_raw[pos..pos + 4].try_into().unwrap());
        let bsz = u32::from_le_bytes(rel_raw[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if bsz < 8 || pos + bsz > rel_raw.len() || (bsz & 1) != 0 {
            return None;
        }
        let n = (bsz - 8) / 2;
        for j in 0..n {
            let e = u16::from_le_bytes(rel_raw[pos + 8 + j * 2..pos + 10 + j * 2].try_into().unwrap());
            let typ = e >> 12;
            let off12 = (e & 0xFFF) as u32;
            if typ == 10 {
                actual.push(page.wrapping_add(off12));
            } else if typ != 0 {
                return None; // non-DIR64 reloc present; skip synthesis
            }
        }
        pos += bsz;
    }
    if pos != rel_raw.len() || actual.len() < 64 {
        return None;
    }
    actual.sort_unstable();
    actual.dedup();
    let va_hi = image_base.saturating_add(size_of_image);
    let mut scanned: Vec<u32> = Vec::with_capacity(actual.len());
    for &(sec_rva, sec_off, sec_sz) in scan_secs {
        if sec_off.saturating_add(sec_sz) > raw.len() {
            return None;
        }
        let sl = &raw[sec_off..sec_off + sec_sz];
        let mut i = 0usize;
        while i + 8 <= sec_sz {
            let v = u64::from_le_bytes(sl[i..i + 8].try_into().unwrap());
            if v >= image_base && v < va_hi {
                scanned.push(sec_rva.wrapping_add(i as u32));
            }
            i += 8;
        }
    }
    scanned.sort_unstable();
    scanned.dedup();
    let mut add = Vec::new();
    let mut rem = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < actual.len() && j < scanned.len() {
        match actual[i].cmp(&scanned[j]) {
            std::cmp::Ordering::Less => { add.push(actual[i]); i += 1; }
            std::cmp::Ordering::Greater => { rem.push(scanned[j]); j += 1; }
            std::cmp::Ordering::Equal => { i += 1; j += 1; }
        }
    }
    add.extend_from_slice(&actual[i..]);
    rem.extend_from_slice(&scanned[j..]);
    if add.len() + rem.len() > 2048 || (add.len() + rem.len()) * 20 > actual.len() {
        return None;
    }
    let rebuilt = build_pe_reloc_bytes(raw, image_base, size_of_image, scan_secs, &add, &rem, reloc_sz)?;
    if rebuilt.as_slice() != rel_raw {
        return None;
    }
    let mut payload = Vec::with_capacity(16 + (add.len() + rem.len()) * 4);
    push_uleb64(&mut payload, add.len() as u64);
    let mut pv = 0u32;
    for &a in &add {
        push_uleb64(&mut payload, (a - pv) as u64);
        pv = a;
    }
    push_uleb64(&mut payload, rem.len() as u64);
    pv = 0;
    for &r in &rem {
        push_uleb64(&mut payload, (r - pv) as u64);
        pv = r;
    }
    Some(payload)
}

/// Encode ELF64 `.rela.dyn` into a compact hot-target-dictionary sideband payload (zeroing `.rela.dyn` in place!):
/// `r_offset` and `r_info` use delta-zigzag varints (~4.8 KiB); `r_addend` uses `encode_hot_u64_stream`!
fn encode_elf_rela_v2(slice: &[u8]) -> Option<Vec<u8>> {
    if !slice.len().is_multiple_of(24) || slice.len() < 64 * 1024 {
        return None;
    }
    let n = slice.len() / 24;
    let mut payload = Vec::with_capacity(slice.len() / 3);
    let mut po = 0u64;
    let mut pi = 0u64;
    let mut addends = Vec::with_capacity(n);
    for i in 0..n {
        let o = i * 24;
        let ro = u64::from_le_bytes(slice[o..o + 8].try_into().unwrap());
        let ri = u64::from_le_bytes(slice[o + 8..o + 16].try_into().unwrap());
        let ra = u64::from_le_bytes(slice[o + 16..o + 24].try_into().unwrap());
        push_uleb64(&mut payload, zz64(ro.wrapping_sub(po) as i64));
        po = ro;
        push_uleb64(&mut payload, zz64(ri.wrapping_sub(pi) as i64));
        pi = ri;
        addends.push(ra);
    }
    encode_hot_u64_stream(&mut payload, &addends);
    Some(payload)
}

fn decode_elf_rela_v2(dst: &mut [u8], payload: &[u8]) -> Result<()> {
    if !dst.len().is_multiple_of(24) {
        bail!("LKM1 ELF_RELA_V2 invalid size");
    }
    let n = dst.len() / 24;
    let mut pos = 0usize;
    let mut po = 0u64;
    let mut pi = 0u64;
    let mut offs = Vec::with_capacity(n);
    let mut infos = Vec::with_capacity(n);
    for _ in 0..n {
        po = po.wrapping_add(unzz64(read_uleb64(payload, &mut pos)?) as u64);
        pi = pi.wrapping_add(unzz64(read_uleb64(payload, &mut pos)?) as u64);
        offs.push(po);
        infos.push(pi);
    }
    let addends = decode_hot_u64_stream(payload, &mut pos, n)?;
    if pos != payload.len() {
        bail!("LKM1 ELF_RELA_V2 trailing bytes");
    }
    for i in 0..n {
        let o = i * 24;
        dst[o..o + 8].copy_from_slice(&offs[i].to_le_bytes());
        dst[o + 8..o + 16].copy_from_slice(&infos[i].to_le_bytes());
        dst[o + 16..o + 24].copy_from_slice(&addends[i].to_le_bytes());
    }
    Ok(())
}

/// 2-pass cross-predictive Mach-O `nlist_64` v3 codec:
/// - Pass 1 encodes non-STAB symbols (`(n_type & 0xE0) == 0`) with next-NUL strx prediction & per-section value delta (4B-aligned `sect==1` shifted right by 2).
/// - Builds exact lookup tables (`val -> first non-STAB strx`, sorted unique `sect==1` addresses + `next_addr`) from Pass 1.
/// - Pass 2 cross-predicts STAB entries (`N_BNSYM` via `sec1_idx - (prev_idx + 1)` == 0 on 99.6%!, `N_FUN`/`N_STSYM` strx via `nonstab_strx[val]` == 0 on 100.0%!, `N_FUN` size via `next_addr[val] - val` == 0 on 100.0%!).
/// - Encodes separate non-STAB & STAB residual streams as compact ULEB128 (`9.0 MiB -> 186 KiB` compressed!), zeroing `nlist_64` in `body`!
fn encode_macho_nlist_v3(slice: &[u8], strtab: &[u8]) -> Option<Vec<u8>> {
    let n = slice.len() / 16;
    if n < 64 || !slice.len().is_multiple_of(16) {
        return None;
    }
    let mut payload = Vec::with_capacity(n * 5);
    let mut meta = vec![0u8; n * 4]; // [type..][sect..][desc_lo..][desc_hi..]
    let mut nonstab_strx: std::collections::HashMap<u64, u32> = std::collections::HashMap::with_capacity(n / 4);
    let mut sec1_vals: Vec<u64> = Vec::with_capacity(n / 4);

    let mut ns_s: Vec<u32> = Vec::with_capacity(n / 4);
    let mut ns_v: Vec<u64> = Vec::with_capacity(n / 4);
    let mut prev_s_ns = [0u32; 512];
    let mut prev_v_ns = [0u64; 256];
    for i in 0..n {
        let o = i * 16;
        let s = u32::from_le_bytes(slice[o..o + 4].try_into().unwrap());
        let t = slice[o + 4];
        let sc = slice[o + 5];
        let v = u64::from_le_bytes(slice[o + 8..o + 16].try_into().unwrap());
        meta[i] = t;
        meta[n + i] = sc;
        meta[2 * n + i] = slice[o + 6];
        meta[3 * n + i] = slice[o + 7];
        if (t & 0xE0) == 0 {
            if sc != 0 {
                nonstab_strx.entry(v).or_insert(s);
                if sc == 1 {
                    sec1_vals.push(v);
                }
            }
            let ks = (t as usize) * 2 + usize::from(sc != 0);
            let pred_s = next_strtab_off(strtab, prev_s_ns[ks]);
            let ds = zz32(s.wrapping_sub(pred_s) as i32);
            prev_s_ns[ks] = s;
            let zdv = if sc != 0 {
                let df = v.wrapping_sub(prev_v_ns[sc as usize]);
                prev_v_ns[sc as usize] = v;
                if sc == 1 {
                    // low bit 0 => 4B-aligned delta shifted right by 2; low bit 1 => unaligned raw delta
                    if (df & 3) == 0 {
                        zz64((df as i64) >> 2).wrapping_shl(1)
                    } else {
                        zz64(df as i64).wrapping_shl(1) | 1
                    }
                } else {
                    zz64(df as i64)
                }
            } else {
                zz64(v as i64)
            };
            ns_s.push(ds);
            ns_v.push(zdv);
        }
    }

    sec1_vals.sort_unstable();
    sec1_vals.dedup();
    let mut s1_idx: std::collections::HashMap<u64, usize> = std::collections::HashMap::with_capacity(sec1_vals.len());
    for (idx, &v) in sec1_vals.iter().enumerate() {
        s1_idx.insert(v, idx);
    }

    let mut st_s: Vec<u32> = Vec::with_capacity(n);
    let mut st_v: Vec<u64> = Vec::with_capacity(n);
    let mut prev_s_st = [0u32; 512];
    let mut prev_v_st = [0u64; 256];
    let mut prev_idx: i64 = -1;
    let mut last_fun_v = 0u64;
    for i in 0..n {
        let o = i * 16;
        let t = slice[o + 4];
        if (t & 0xE0) == 0 {
            continue;
        }
        let s = u32::from_le_bytes(slice[o..o + 4].try_into().unwrap());
        let sc = slice[o + 5];
        let v = u64::from_le_bytes(slice[o + 8..o + 16].try_into().unwrap());
        let zdv = if t == 0x2E && sc == 1 {
            let z = if let Some(&idx) = s1_idx.get(&v) {
                let di = (idx as i64) - (prev_idx + 1);
                prev_idx = idx as i64;
                zz64(di).wrapping_shl(1)
            } else {
                let df = v.wrapping_sub(prev_v_st[1]);
                zz64(df as i64).wrapping_shl(1) | 1
            };
            prev_v_st[1] = v;
            z
        } else if t == 0x24 && sc == 0 {
            let pred_sz = if let Some(&idx) = s1_idx.get(&last_fun_v) {
                if idx + 1 < sec1_vals.len() {
                    sec1_vals[idx + 1].wrapping_sub(last_fun_v)
                } else {
                    0
                }
            } else {
                0
            };
            zz64(v.wrapping_sub(pred_sz) as i64)
        } else if sc != 0 {
            let df = v.wrapping_sub(prev_v_st[sc as usize]);
            prev_v_st[sc as usize] = v;
            if t == 0x24 {
                last_fun_v = v;
            }
            zz64(df as i64)
        } else {
            zz64(v as i64)
        };
        let pred_s = if (t == 0x24 || t == 0x26) && sc != 0 {
            if let Some(&ps) = nonstab_strx.get(&v) {
                ps
            } else {
                let ks = (t as usize) * 2 + 1;
                let ps = next_strtab_off(strtab, prev_s_st[ks]);
                prev_s_st[ks] = s;
                ps
            }
        } else {
            let ks = (t as usize) * 2 + usize::from(sc != 0);
            let ps = next_strtab_off(strtab, prev_s_st[ks]);
            prev_s_st[ks] = s;
            ps
        };
        st_s.push(zz32(s.wrapping_sub(pred_s) as i32));
        st_v.push(zdv);
    }

    payload.extend_from_slice(&meta);
    for &z in &ns_s { push_uleb64(&mut payload, z as u64); }
    for &z in &ns_v { push_uleb64(&mut payload, z); }
    for &z in &st_s { push_uleb64(&mut payload, z as u64); }
    for &z in &st_v { push_uleb64(&mut payload, z); }
    Some(payload)
}

fn decode_macho_nlist_v3(dst: &mut [u8], strtab: &[u8], payload: &[u8]) -> Result<()> {
    let n = dst.len() / 16;
    if !dst.len().is_multiple_of(16) || payload.len() < n * 4 {
        bail!("LKM1 MACHO_NLIST_V3 invalid size");
    }
    let meta = &payload[..n * 4];
    let mut pos = n * 4;
    let mut n_ns = 0usize;
    for &t in &meta[..n] {
        if (t & 0xE0) == 0 {
            n_ns += 1;
        }
    }
    let n_st = n - n_ns;
    let mut ns_s = Vec::with_capacity(n_ns);
    for _ in 0..n_ns { ns_s.push(read_uleb64(payload, &mut pos)? as u32); }
    let mut ns_v = Vec::with_capacity(n_ns);
    for _ in 0..n_ns { ns_v.push(read_uleb64(payload, &mut pos)?); }
    let mut st_s = Vec::with_capacity(n_st);
    for _ in 0..n_st { st_s.push(read_uleb64(payload, &mut pos)? as u32); }
    let mut st_v = Vec::with_capacity(n_st);
    for _ in 0..n_st { st_v.push(read_uleb64(payload, &mut pos)?); }
    if pos != payload.len() {
        bail!("LKM1 MACHO_NLIST_V3 trailing bytes ({pos} != {})", payload.len());
    }

    let mut nonstab_strx: std::collections::HashMap<u64, u32> = std::collections::HashMap::with_capacity(n_ns);
    let mut sec1_vals: Vec<u64> = Vec::with_capacity(n_ns);
    let mut prev_s_ns = [0u32; 512];
    let mut prev_v_ns = [0u64; 256];
    let mut ins = 0usize;
    for i in 0..n {
        let t = meta[i];
        let sc = meta[n + i];
        let o = i * 16;
        dst[o + 4] = t;
        dst[o + 5] = sc;
        dst[o + 6] = meta[2 * n + i];
        dst[o + 7] = meta[3 * n + i];
        if (t & 0xE0) == 0 {
            let ks = (t as usize) * 2 + usize::from(sc != 0);
            let pred_s = next_strtab_off(strtab, prev_s_ns[ks]);
            let s = pred_s.wrapping_add(unzz32(ns_s[ins]) as u32);
            prev_s_ns[ks] = s;
            let zdv = ns_v[ins];
            ins += 1;
            let v = if sc != 0 {
                let df = if sc == 1 {
                    if (zdv & 1) == 0 {
                        (unzz64(zdv >> 1) << 2) as u64
                    } else {
                        unzz64(zdv >> 1) as u64
                    }
                } else {
                    unzz64(zdv) as u64
                };
                let val = prev_v_ns[sc as usize].wrapping_add(df);
                prev_v_ns[sc as usize] = val;
                nonstab_strx.entry(val).or_insert(s);
                if sc == 1 {
                    sec1_vals.push(val);
                }
                val
            } else {
                unzz64(zdv) as u64
            };
            dst[o..o + 4].copy_from_slice(&s.to_le_bytes());
            dst[o + 8..o + 16].copy_from_slice(&v.to_le_bytes());
        }
    }

    sec1_vals.sort_unstable();
    sec1_vals.dedup();
    let mut s1_idx: std::collections::HashMap<u64, usize> = std::collections::HashMap::with_capacity(sec1_vals.len());
    for (idx, &v) in sec1_vals.iter().enumerate() {
        s1_idx.insert(v, idx);
    }

    let mut prev_s_st = [0u32; 512];
    let mut prev_v_st = [0u64; 256];
    let mut prev_idx: i64 = -1;
    let mut last_fun_v = 0u64;
    let mut ist = 0usize;
    for i in 0..n {
        let t = meta[i];
        if (t & 0xE0) == 0 {
            continue;
        }
        let sc = meta[n + i];
        let o = i * 16;
        let zds = st_s[ist];
        let zdv = st_v[ist];
        ist += 1;
        let v = if t == 0x2E && sc == 1 {
            let val = if (zdv & 1) == 0 {
                let di = unzz64(zdv >> 1);
                let idx = (prev_idx + 1 + di) as usize;
                if idx >= sec1_vals.len() {
                    bail!("LKM1 MACHO_NLIST_V3 sec1 idx OOB");
                }
                prev_idx = idx as i64;
                sec1_vals[idx]
            } else {
                prev_v_st[1].wrapping_add(unzz64(zdv >> 1) as u64)
            };
            prev_v_st[1] = val;
            val
        } else if t == 0x24 && sc == 0 {
            let pred_sz = if let Some(&idx) = s1_idx.get(&last_fun_v) {
                if idx + 1 < sec1_vals.len() {
                    sec1_vals[idx + 1].wrapping_sub(last_fun_v)
                } else {
                    0
                }
            } else {
                0
            };
            pred_sz.wrapping_add(unzz64(zdv) as u64)
        } else if sc != 0 {
            let val = prev_v_st[sc as usize].wrapping_add(unzz64(zdv) as u64);
            prev_v_st[sc as usize] = val;
            if t == 0x24 {
                last_fun_v = val;
            }
            val
        } else {
            unzz64(zdv) as u64
        };
        let s = if (t == 0x24 || t == 0x26) && sc != 0 {
            if let Some(&ps) = nonstab_strx.get(&v) {
                ps.wrapping_add(unzz32(zds) as u32)
            } else {
                let ks = (t as usize) * 2 + 1;
                let ps = next_strtab_off(strtab, prev_s_st[ks]);
                let sv = ps.wrapping_add(unzz32(zds) as u32);
                prev_s_st[ks] = sv;
                sv
            }
        } else {
            let ks = (t as usize) * 2 + usize::from(sc != 0);
            let ps = next_strtab_off(strtab, prev_s_st[ks]);
            let sv = ps.wrapping_add(unzz32(zds) as u32);
            prev_s_st[ks] = sv;
            sv
        };
        dst[o..o + 4].copy_from_slice(&s.to_le_bytes());
        dst[o + 8..o + 16].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

/// Windows PE32+ `.pdata` v3 codec:
/// - `gap` (`begin[i] - end[i-1]`) + `flen` (`end[i] - begin[i]`) stored as 4 byte-planes
/// - `unwind_rva` stored via `encode_hot_u32_stream` (`>> 2` when all 4B-aligned!)
///
/// Zeroes `.pdata` in `body` so Zone 3 compresses cleanly!
fn encode_pe_pdata_v3(slice: &[u8]) -> Option<Vec<u8>> {
    let n = slice.len() / 12;
    if n < 64 || !slice.len().is_multiple_of(12) {
        return None;
    }
    let mut gaps = Vec::with_capacity(n);
    let mut flens = Vec::with_capacity(n);
    let mut uws = Vec::with_capacity(n);
    let mut pe = 0u32;
    let mut all_al4 = true;
    for i in 0..n {
        let o = i * 12;
        let b = u32::from_le_bytes(slice[o..o + 4].try_into().unwrap());
        let e = u32::from_le_bytes(slice[o + 4..o + 8].try_into().unwrap());
        let u = u32::from_le_bytes(slice[o + 8..o + 12].try_into().unwrap());
        gaps.push(b.wrapping_sub(pe) as i32);
        flens.push(e.wrapping_sub(b));
        if (u & 3) != 0 {
            all_al4 = false;
        }
        uws.push(u);
        pe = e;
    }
    if all_al4 {
        for u in &mut uws {
            *u >>= 2;
        }
    }
    let mut payload = Vec::with_capacity(1 + n * 10);
    payload.push(u8::from(all_al4));
    push_zigzag_byte_planes(&mut payload, &gaps);
    let base = payload.len();
    payload.resize(base + n * 4, 0);
    for (i, &fl) in flens.iter().enumerate() {
        let fb = fl.to_le_bytes();
        payload[base + i] = fb[0];
        payload[base + n + i] = fb[1];
        payload[base + 2 * n + i] = fb[2];
        payload[base + 3 * n + i] = fb[3];
    }
    encode_hot_u32_stream(&mut payload, &uws, 3);
    Some(payload)
}

fn decode_pe_pdata_v3(dst: &mut [u8], payload: &[u8]) -> Result<()> {
    let n = dst.len() / 12;
    if !dst.len().is_multiple_of(12) || payload.len() < 1 + n * 8 {
        bail!("LKM1 PE_PDATA_V3 invalid size");
    }
    let shift2 = payload[0] != 0;
    let gap_planes = &payload[1..1 + n * 4];
    let fl_planes = &payload[1 + n * 4..1 + n * 8];
    let mut pos = 1 + n * 8;
    let uws = decode_hot_u32_stream(payload, &mut pos, n)?;
    if pos != payload.len() {
        bail!("LKM1 PE_PDATA_V3 trailing bytes");
    }
    let mut pe = 0u32;
    for i in 0..n {
        let gap = read_zigzag_byte_plane(gap_planes, n, i) as u32;
        let fl = u32::from_le_bytes([fl_planes[i], fl_planes[n + i], fl_planes[2 * n + i], fl_planes[3 * n + i]]);
        let b = pe.wrapping_add(gap);
        let e = b.wrapping_add(fl);
        pe = e;
        let u = if shift2 { uws[i] << 2 } else { uws[i] };
        let o = i * 12;
        dst[o..o + 4].copy_from_slice(&b.to_le_bytes());
        dst[o + 4..o + 8].copy_from_slice(&e.to_le_bytes());
        dst[o + 8..o + 12].copy_from_slice(&u.to_le_bytes());
    }
    Ok(())
}

/// Apply `LKM1` (zero-byte derived `.eh_frame_hdr`, `.gnu.hash`, Mach-O export trie, Mach-O `LC_FUNCTION_STARTS`,
/// Mach-O `__DATA_CONST.__const` pointers, PE Export AON/AOO, PE `UNWIND_INFO`, PE `.reloc`, ELF `.rela.dyn` v2,
/// Mach-O `nlist_64` v3, PE `.pdata` v3, and Mach-O `LC_CODE_SIGNATURE` SHA-256 CodeDirectory synthesis)!
#[allow(clippy::too_many_arguments)]
fn apply_lkm_in_place(
    body: &mut [u8],
    raw_orig: Option<&[u8]>,
    eh_opt: Option<BinSec>,
    eh_hdr_opt: Option<BinSec>,
    gnu_hash_opt: Option<(BinSec, BinSec, BinSec)>,
    macho_export_opt: Option<(usize, usize, usize, usize, usize, usize, u64)>,
    macho_fstarts_opt: Option<(usize, usize, usize, usize, u64)>,
    macho_data_const_opt: Option<(usize, usize, u64, u64)>,
    macho_nlist_v3_opt: Option<(usize, usize, usize, usize)>,
    pe_pdata_v3_opt: Option<(usize, usize)>,
    pe_text_opt: Option<(u32, usize, usize)>,
    pe_unwind_opt: Option<(u32, usize, usize, usize, usize)>,
    pe_export_opt: Option<(usize, usize, usize, u32, usize, usize)>,
    elf_rela_v2_opt: Option<(usize, usize)>,
    macho_codesig_opt: Option<(usize, usize)>,
    tables: &[(u8, usize, usize, usize, usize)],
) -> Option<Vec<u8>> {
    let mut rec_bytes = Vec::new();
    let mut n_recs = 0u32;

    if let (Some(eh), Some(eh_hdr)) = (eh_opt, eh_hdr_opt) {
        let eo = eh.off as usize;
        let es = eh.size as usize;
        let ho = eh_hdr.off as usize;
        let hs = eh_hdr.size as usize;
        if eo.saturating_add(es) <= body.len() && ho.saturating_add(hs) <= body.len() && hs >= 12 {
            let prefix: [u8; 4] = body[ho..ho + 4].try_into().unwrap();
            if let Some(rebuilt) = synthesize_eh_frame_hdr(&body[eo..eo + es], eh.addr, eh_hdr.addr, prefix) {
                if rebuilt.len() == hs && rebuilt.as_slice() == &body[ho..ho + hs] {
                    body[ho..ho + hs].fill(0);
                    rec_bytes.push(LKM_KIND_EH_HDR);
                    for v in [eh.addr, eh.off, eh.size, eh_hdr.addr, eh_hdr.off, eh_hdr.size] {
                        rec_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    rec_bytes.extend_from_slice(&prefix);
                    n_recs += 1;
                }
            }
        }
    }

    // Zero-byte `.gnu.hash` synthesis (check BEFORE `.dynsym` gets columnar-transformed!)
    if let Some((gh, ds, st)) = gnu_hash_opt {
        let (go, gs) = (gh.off as usize, gh.size as usize);
        let (doff, dsz) = (ds.off as usize, ds.size as usize);
        let (soff, ssz) = (st.off as usize, st.size as usize);
        if go.saturating_add(gs) <= body.len()
            && doff.saturating_add(dsz) <= body.len()
            && soff.saturating_add(ssz) <= body.len()
            && gs >= 16
        {
            let hdr16: [u8; 16] = body[go..go + 16].try_into().unwrap();
            if let Some(rebuilt) = synthesize_gnu_hash(&body[doff..doff + dsz], &body[soff..soff + ssz], hdr16) {
                if rebuilt.len() == gs && rebuilt.as_slice() == &body[go..go + gs] {
                    body[go..go + gs].fill(0);
                    rec_bytes.push(LKM_KIND_GNU_HASH);
                    for v in [gh.off, gh.size, ds.off, ds.size, st.off, st.size] {
                        rec_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    rec_bytes.extend_from_slice(&hdr16);
                    n_recs += 1;
                }
            }
        }
    }

    // Zero-byte Mach-O Export Trie synthesis (check BEFORE `nlist_64` gets columnar-transformed!)
    if let Some((eo, es, syo, sys, sto, sts, text_vm)) = macho_export_opt {
        if eo.saturating_add(es) <= body.len()
            && syo.saturating_add(sys) <= body.len()
            && sto.saturating_add(sts) <= body.len()
        {
            for root_pad in [2u8, 3u8, 0u8, 1u8, 4u8] {
                if let Some(rebuilt) = synthesize_macho_export_trie(
                    &body[syo..syo + sys],
                    &body[sto..sto + sts],
                    text_vm,
                    es,
                    root_pad,
                ) {
                    if rebuilt.as_slice() == &body[eo..eo + es] {
                        body[eo..eo + es].fill(0);
                        rec_bytes.push(LKM_KIND_MACHO_EXPORT_TRIE);
                        for v in [eo as u64, es as u64, syo as u64, sys as u64, sto as u64, sts as u64, text_vm] {
                            rec_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        rec_bytes.push(root_pad);
                        n_recs += 1;
                        break;
                    }
                }
            }
        }
    }

    // Zero-byte/tiny-patch Mach-O `LC_FUNCTION_STARTS` synthesis (check BEFORE `nlist_64` transforms!)
    if let Some((fo, fs, syo, sys, text_vm)) = macho_fstarts_opt {
        if fo.saturating_add(fs) <= body.len()
            && syo.saturating_add(sys) <= body.len()
            && !(fo < syo + sys && syo < fo + fs)
        {
            if let Some(payload) = encode_macho_func_starts_patch(&body[fo..fo + fs], &body[syo..syo + sys], text_vm) {
                body[fo..fo + fs].fill(0);
                rec_bytes.push(LKM_KIND_MACHO_FUNC_STARTS);
                for v in [fo as u64, fs as u64, syo as u64, sys as u64, text_vm] {
                    rec_bytes.extend_from_slice(&v.to_le_bytes());
                }
                rec_bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                rec_bytes.extend_from_slice(&payload);
                n_recs += 1;
            }
        }
    }

    // Mach-O `__DATA_CONST.__const` 64-bit pointer canonicalization via `ABS_SENTINEL64` + `encode_hot_u64_stream`!
    if let Some((dc_off, dc_sz, va_lo, va_hi)) = macho_data_const_opt {
        if dc_off.saturating_add(dc_sz) <= body.len() && va_lo < va_hi && dc_sz >= 8 {
            let mut ptrs: Vec<u64> = Vec::new();
            {
                let sl = &mut body[dc_off..dc_off + dc_sz];
                let mut i = 0usize;
                while i + 8 <= dc_sz {
                    let v = u64::from_le_bytes(sl[i..i + 8].try_into().unwrap());
                    if (v >= va_lo && v < va_hi) || v == ABS_SENTINEL64 {
                        ptrs.push(v);
                        sl[i..i + 8].copy_from_slice(&ABS_SENTINEL64.to_le_bytes());
                    }
                    i += 8;
                }
            }
            if !ptrs.is_empty() {
                let mut payload = Vec::with_capacity(4 + ptrs.len() * 2);
                payload.extend_from_slice(&(ptrs.len() as u32).to_le_bytes());
                encode_hot_u64_stream(&mut payload, &ptrs);
                rec_bytes.push(LKM_KIND_MACHO_DATA_CONST_PTRS);
                rec_bytes.extend_from_slice(&(dc_off as u64).to_le_bytes());
                rec_bytes.extend_from_slice(&(dc_sz as u64).to_le_bytes());
                rec_bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                rec_bytes.extend_from_slice(&payload);
                n_recs += 1;
            }
        }
    }

    // PE32+ UNWIND_INFO canonicalization (MUST run BEFORE `.pdata` gets columnar-transformed!)
    if let Some((rdata_rva, rdata_off, rdata_sz, pdata_off, pdata_sz)) = pe_unwind_opt {
        if let Some(payload) = encode_pe_unwind_in_place(body, rdata_rva, rdata_off, rdata_sz, pdata_off, pdata_sz) {
            rec_bytes.push(LKM_KIND_PE_UNWIND);
            rec_bytes.extend_from_slice(&rdata_rva.to_le_bytes());
            for v in [rdata_off as u64, rdata_sz as u64, pdata_off as u64, pdata_sz as u64] {
                rec_bytes.extend_from_slice(&v.to_le_bytes());
            }
            rec_bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            rec_bytes.extend_from_slice(&payload);
            n_recs += 1;
        }
    }

    // Zero-byte PE32+ Export Directory AON (sequential next-NUL strings) & AOO (0..n-1) synthesis!
    if let Some((aon_off, aoo_off, n_names, rdata_rva, rdata_off, rdata_sz)) = pe_export_opt {
        let sent64 = ABS_SENTINEL64.to_le_bytes();
        let no_sent = |buf: &[u8], off: usize, len: usize| -> bool {
            let rel_s = off.saturating_sub(rdata_off);
            let rel_e = rel_s + len;
            let mut p = rel_s & !7;
            let a1 = (rel_e + 7) & !7;
            while p + 8 <= a1 && p + 8 <= rdata_sz {
                if buf[rdata_off + p..rdata_off + p + 8] == sent64 {
                    return false;
                }
                p += 8;
            }
            true
        };
        if aon_off >= rdata_off && aon_off + n_names * 4 <= rdata_off + rdata_sz && no_sent(body, aon_off, n_names * 4) {
            let rva0 = u32::from_le_bytes(body[aon_off..aon_off + 4].try_into().unwrap());
            let mut ok = rva0 >= rdata_rva && ((rva0 - rdata_rva) as usize) < rdata_sz;
            let mut cur_rva = rva0;
            for i in 1..n_names {
                if !ok { break; }
                let str_off = rdata_off + (cur_rva - rdata_rva) as usize;
                let Some(rel_nul) = body[str_off..rdata_off + rdata_sz].iter().position(|&b| b == 0) else {
                    ok = false; break;
                };
                let pred = cur_rva.wrapping_add((rel_nul + 1) as u32);
                let got = u32::from_le_bytes(body[aon_off + i * 4..aon_off + (i + 1) * 4].try_into().unwrap());
                if got != pred {
                    ok = false; break;
                }
                cur_rva = pred;
            }
            if ok {
                body[aon_off..aon_off + n_names * 4].fill(0);
                rec_bytes.push(LKM_KIND_PE_EXPORT_AON);
                for v in [aon_off as u64, rdata_off as u64, rdata_sz as u64] {
                    rec_bytes.extend_from_slice(&v.to_le_bytes());
                }
                rec_bytes.extend_from_slice(&(n_names as u32).to_le_bytes());
                rec_bytes.extend_from_slice(&rdata_rva.to_le_bytes());
                rec_bytes.extend_from_slice(&rva0.to_le_bytes());
                n_recs += 1;
            }
        }
        if aoo_off >= rdata_off
            && aoo_off + n_names * 2 <= rdata_off + rdata_sz
            && n_names <= u16::MAX as usize
            && no_sent(body, aoo_off, n_names * 2)
        {
            let ok = (0..n_names).all(|i| {
                u16::from_le_bytes(body[aoo_off + i * 2..aoo_off + (i + 1) * 2].try_into().unwrap()) == i as u16
            });
            if ok {
                body[aoo_off..aoo_off + n_names * 2].fill(0);
                rec_bytes.push(LKM_KIND_PE_EXPORT_AOO);
                rec_bytes.extend_from_slice(&(aoo_off as u64).to_le_bytes());
                rec_bytes.extend_from_slice(&(n_names as u32).to_le_bytes());
                n_recs += 1;
            }
        }
    }

    // ELF64 `.rela.dyn` v2 hot-target-dictionary codec (zeroes `.rela.dyn` in place!)
    if let Some((ro, rs)) = elf_rela_v2_opt {
        if ro.saturating_add(rs) <= body.len() {
            if let Some(payload) = encode_elf_rela_v2(&body[ro..ro + rs]) {
                body[ro..ro + rs].fill(0);
                rec_bytes.push(LKM_KIND_ELF_RELA_V2);
                rec_bytes.extend_from_slice(&(ro as u64).to_le_bytes());
                rec_bytes.extend_from_slice(&(rs as u64).to_le_bytes());
                rec_bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                rec_bytes.extend_from_slice(&payload);
                n_recs += 1;
            }
        }
    }

    // Mach-O `nlist_64` v3 2-pass cross-predictive codec (runs AFTER export trie + function starts read `nlist_64`!)
    if let Some((syo, sys, sto, sts)) = macho_nlist_v3_opt {
        if syo.saturating_add(sys) <= body.len()
            && sto.saturating_add(sts) <= body.len()
            && !(syo < sto + sts && sto < syo + sys)
        {
            if let Some(payload) = encode_macho_nlist_v3(&body[syo..syo + sys], &body[sto..sto + sts]) {
                body[syo..syo + sys].fill(0);
                rec_bytes.push(LKM_KIND_MACHO_NLIST_V3);
                for v in [syo as u64, sys as u64, sto as u64, sts as u64] {
                    rec_bytes.extend_from_slice(&v.to_le_bytes());
                }
                rec_bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                rec_bytes.extend_from_slice(&payload);
                n_recs += 1;
            }
        }
    }

    // Windows PE32+ `.pdata` v4 (`LKM_KIND_PE_PDATA_V4`): 0xCC-padding anchor bitmap + local-delta
    // `begin_rva` + 0xCC-predicted `end_rva` error planes + hot-unwind `unwind_rva`!
    // Uses ONLY `0xCC` byte positions in `.text` (which ECX4 NEVER modifies!) so Phase A decode
    // works before ECX4 restores `.text` (and BEFORE `PE_UNWIND` reads `.pdata`!).
    let encode_pe_pdata_v4 = |pd_slice: &[u8], tx_slice: &[u8], tx_rva: u32| -> Option<Vec<u8>> {
        let n = pd_slice.len() / 12;
        if n < 64 || !pd_slice.len().is_multiple_of(12) || tx_slice.len() < 32 {
            return None;
        }
        let mut begs = Vec::with_capacity(n);
        let mut ends = Vec::with_capacity(n);
        let mut uws = Vec::with_capacity(n);
        let mut all_al4 = true;
        for i in 0..n {
            let o = i * 12;
            let b = u32::from_le_bytes(pd_slice[o..o + 4].try_into().unwrap());
            let e = u32::from_le_bytes(pd_slice[o + 4..o + 8].try_into().unwrap());
            let u = u32::from_le_bytes(pd_slice[o + 8..o + 12].try_into().unwrap());
            if i > 0 && b < begs[i - 1] {
                return None; // require non-decreasing begin_rva (true for all valid PE `.pdata`!)
            }
            if (u & 3) != 0 {
                all_al4 = false;
            }
            begs.push(b);
            ends.push(e);
            uws.push(u);
        }
        if all_al4 {
            for u in &mut uws {
                *u >>= 2;
            }
        }
        // Build deterministic 16B-aligned `0xCC`-preceded candidate starts from `.text`
        let mut cc_cands: Vec<u32> = Vec::with_capacity(tx_slice.len() / 256);
        let mut o = 16usize;
        while o < tx_slice.len() {
            if tx_slice[o - 1] == 0xCC && tx_slice[o] != 0xCC {
                cc_cands.push(tx_rva.wrapping_add(o as u32));
            }
            o += 16;
        }
        // Two-pointer intersection of sorted `cc_cands` and non-decreasing `begs`!
        let mut bm = vec![0u8; cc_cands.len().div_ceil(8)];
        let mut cc_hits: Vec<u32> = Vec::new();
        let mut bi = 0usize;
        for (ci, &cv) in cc_cands.iter().enumerate() {
            while bi < n && begs[bi] < cv {
                bi += 1;
            }
            if bi < n && begs[bi] == cv {
                bm[ci >> 3] |= 1u8 << (ci & 7);
                cc_hits.push(cv);
            }
        }
        if cc_hits.len() < n / 8 {
            return None; // fall back to v3 if binary doesn't use 0xCC alignment padding
        }
        // Encode non-hit `begs` as `(cnt_between_hits, local_delta_from_prev_beg)`
        let mut cnts: Vec<u8> = Vec::with_capacity(cc_hits.len() + 16);
        let mut deltas: Vec<u32> = Vec::with_capacity(n - cc_hits.len());
        let mut bi2 = 0usize;
        let mut prev_b = 0u32;
        let mut c0 = 0u64;
        while bi2 < n && begs[bi2] < cc_hits[0] {
            deltas.push(begs[bi2].wrapping_sub(prev_b));
            prev_b = begs[bi2];
            bi2 += 1;
            c0 += 1;
        }
        push_uleb64(&mut cnts, c0);
        for (hi, &h) in cc_hits.iter().enumerate() {
            if bi2 >= n || begs[bi2] != h {
                return None;
            }
            bi2 += 1;
            prev_b = h;
            let nxt = if hi + 1 < cc_hits.len() { cc_hits[hi + 1] } else { u32::MAX };
            let mut c = 0u64;
            while bi2 < n && (hi + 1 == cc_hits.len() || begs[bi2] < nxt) {
                deltas.push(begs[bi2].wrapping_sub(prev_b));
                prev_b = begs[bi2];
                bi2 += 1;
                c += 1;
            }
            push_uleb64(&mut cnts, c);
        }
        if bi2 != n {
            return None;
        }
        // Predict `end[i]` from `beg[i+1]` minus trailing `0xCC` padding (max 16 bytes) in `.text`!
        let mut end_errs: Vec<i32> = Vec::with_capacity(n);
        for i in 0..n {
            let pred = if i + 1 < n
                && begs[i + 1] > begs[i]
                && begs[i + 1] >= tx_rva
                && ((begs[i + 1] - tx_rva) as usize) <= tx_slice.len()
            {
                let nxt = (begs[i + 1] - tx_rva) as usize;
                let lim = begs[i].saturating_sub(tx_rva) as usize;
                let lim = lim.max(nxt.saturating_sub(16));
                let mut p = nxt;
                while p > lim && tx_slice[p - 1] == 0xCC {
                    p -= 1;
                }
                tx_rva.wrapping_add(p as u32)
            } else {
                begs[i]
            };
            end_errs.push(ends[i].wrapping_sub(pred) as i32);
        }
        let mut payload = Vec::with_capacity(1 + 12 + bm.len() + cnts.len() + deltas.len() * 4 + n * 6);
        payload.push(u8::from(all_al4));
        payload.extend_from_slice(&(bm.len() as u32).to_le_bytes());
        payload.extend_from_slice(&(cnts.len() as u32).to_le_bytes());
        payload.extend_from_slice(&(deltas.len() as u32).to_le_bytes());
        payload.extend_from_slice(&bm);
        payload.extend_from_slice(&cnts);
        let base = payload.len();
        payload.resize(base + deltas.len() * 4, 0);
        let nd = deltas.len();
        for (i, &dv) in deltas.iter().enumerate() {
            let db = dv.to_le_bytes();
            payload[base + i] = db[0];
            payload[base + nd + i] = db[1];
            payload[base + 2 * nd + i] = db[2];
            payload[base + 3 * nd + i] = db[3];
        }
        push_zigzag_byte_planes(&mut payload, &end_errs);
        encode_hot_u32_stream(&mut payload, &uws, 3);
        Some(payload)
    };

    // PE32+ `.pdata` v4 (0xCC-assisted) or v3 fallback (runs AFTER `PE_UNWIND` reads `.pdata`!)
    if let Some((po, ps)) = pe_pdata_v3_opt {
        if po.saturating_add(ps) <= body.len() {
            let mut done_v4 = false;
            if let Some((tx_rva, tx_off, tx_sz)) = pe_text_opt {
                if tx_off.saturating_add(tx_sz) <= body.len() && !(po < tx_off + tx_sz && tx_off < po + ps) {
                    if let Some(payload) = encode_pe_pdata_v4(&body[po..po + ps], &body[tx_off..tx_off + tx_sz], tx_rva) {
                        body[po..po + ps].fill(0);
                        rec_bytes.push(LKM_KIND_PE_PDATA_V4);
                        rec_bytes.extend_from_slice(&(po as u64).to_le_bytes());
                        rec_bytes.extend_from_slice(&(ps as u64).to_le_bytes());
                        rec_bytes.extend_from_slice(&tx_rva.to_le_bytes());
                        rec_bytes.extend_from_slice(&(tx_off as u64).to_le_bytes());
                        rec_bytes.extend_from_slice(&(tx_sz as u64).to_le_bytes());
                        rec_bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                        rec_bytes.extend_from_slice(&payload);
                        n_recs += 1;
                        done_v4 = true;
                    }
                }
            }
            if !done_v4 {
                if let Some(payload) = encode_pe_pdata_v3(&body[po..po + ps]) {
                    body[po..po + ps].fill(0);
                    rec_bytes.push(LKM_KIND_PE_PDATA_V3);
                    rec_bytes.extend_from_slice(&(po as u64).to_le_bytes());
                    rec_bytes.extend_from_slice(&(ps as u64).to_le_bytes());
                    rec_bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                    rec_bytes.extend_from_slice(&payload);
                    n_recs += 1;
                }
            }
        }
    }

    // Zero-byte Mach-O `LC_CODE_SIGNATURE` CodeDirectory SHA-256 page hash recomputation!
    if let (Some(orig), Some((cs_off, cs_sz))) = (raw_orig, macho_codesig_opt) {
        for (arr_off, code_lim, page_sz, n_code) in find_macho_codesig_sha256_slots(orig, cs_off, cs_sz) {
            let ao = arr_off as usize;
            let alen = (n_code as usize) * 32;
            if ao.saturating_add(alen) <= body.len() {
                body[ao..ao + alen].fill(0);
                rec_bytes.push(LKM_KIND_MACHO_CODESIG);
                rec_bytes.extend_from_slice(&arr_off.to_le_bytes());
                rec_bytes.extend_from_slice(&code_lim.to_le_bytes());
                rec_bytes.extend_from_slice(&page_sz.to_le_bytes());
                rec_bytes.extend_from_slice(&n_code.to_le_bytes());
                n_recs += 1;
            }
        }
    }

    for &(kind, off, sz, str_off, str_sz) in tables {
        if off.saturating_add(sz) > body.len() {
            continue;
        }
        let needs_str = kind == LKM_KIND_MACHO_NLIST_V2 || kind == LKM_KIND_ELF_SYM_V2;
        if needs_str {
            if str_off.saturating_add(str_sz) > body.len()
                || (off < str_off + str_sz && str_off < off + sz)
            {
                continue;
            }
            let st_copy = body[str_off..str_off + str_sz].to_vec();
            if transform_lkm_table_in_place(&mut body[off..off + sz], Some(&st_copy), kind, true).is_ok() {
                rec_bytes.push(kind);
                for v in [off as u64, sz as u64, str_off as u64, str_sz as u64] {
                    rec_bytes.extend_from_slice(&v.to_le_bytes());
                }
                n_recs += 1;
            }
        } else if transform_lkm_table_in_place(&mut body[off..off + sz], None, kind, true).is_ok() {
            rec_bytes.push(kind);
            rec_bytes.extend_from_slice(&(off as u64).to_le_bytes());
            rec_bytes.extend_from_slice(&(sz as u64).to_le_bytes());
            n_recs += 1;
        }
    }

    if n_recs == 0 {
        return None;
    }
    let total_len = 8 + rec_bytes.len() + 8;
    let mut tr = Vec::with_capacity(total_len);
    tr.extend_from_slice(MAGIC_LKM_TRAILER);
    tr.extend_from_slice(&n_recs.to_le_bytes());
    tr.extend_from_slice(&rec_bytes);
    tr.extend_from_slice(&(total_len as u32).to_le_bytes());
    tr.extend_from_slice(MAGIC_LKM_TRAILER);
    Some(tr)
}

fn peel_lkm_trailer(sideband: &[u8]) -> (&[u8], Option<&[u8]>) {
    if sideband.len() < 16 || &sideband[sideband.len() - 4..] != MAGIC_LKM_TRAILER {
        return (sideband, None);
    }
    let total_len = u32::from_le_bytes(sideband[sideband.len() - 8..sideband.len() - 4].try_into().unwrap()) as usize;
    if total_len < 16 || total_len > sideband.len() {
        return (sideband, None);
    }
    let tr_start = sideband.len() - total_len;
    let tr = &sideband[tr_start..];
    if &tr[0..4] != MAGIC_LKM_TRAILER {
        return (sideband, None);
    }
    (&sideband[..tr_start], Some(tr))
}

/// Fast 256-entry lookup table for standard RFC 4648 Base64 alphabet (`A-Z`, `a-z`, `0-9`, `+`, `/`).
/// `0xFF` marks non-Base64 bytes; `0xFE` marks `'='` padding.
const B64_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0u8;
    while i < 26 {
        t[(b'A' + i) as usize] = i;
        t[(b'a' + i) as usize] = i + 26;
        i += 1;
    }
    let mut d = 0u8;
    while d < 10 {
        t[(b'0' + d) as usize] = d + 52;
        d += 1;
    }
    t[b'+' as usize] = 62;
    t[b'/' as usize] = 63;
    t[b'=' as usize] = 0xFE;
    t
};

const B64_ENC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Decode valid RFC 4648 Base64 `src` (length divisible by 4, canonical zero pad bits) into a
/// newly allocated `Vec<u8>`. Returns `None` if `src` is not strictly canonical Base64 (i.e. if
/// re-encoding would not reproduce `src` bit-for-bit!).
fn b64_decode_strict(src: &[u8]) -> Option<Vec<u8>> {
    let n = src.len();
    if n < 4 || !n.is_multiple_of(4) {
        return None;
    }
    let pad = if src[n - 1] == b'=' {
        if src[n - 2] == b'=' { 2usize } else { 1usize }
    } else {
        0usize
    };
    let dec_len = (n / 4) * 3 - pad;
    let mut out = Vec::with_capacity(dec_len);
    let full_quads = if pad > 0 { n / 4 - 1 } else { n / 4 };
    for q in 0..full_quads {
        let p = q * 4;
        let a = B64_LUT[src[p] as usize];
        let b = B64_LUT[src[p + 1] as usize];
        let c = B64_LUT[src[p + 2] as usize];
        let d = B64_LUT[src[p + 3] as usize];
        if (a | b | c | d) >= 64 {
            return None;
        }
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        out.push((c << 6) | d);
    }
    if pad == 1 {
        let p = n - 4;
        let a = B64_LUT[src[p] as usize];
        let b = B64_LUT[src[p + 1] as usize];
        let c = B64_LUT[src[p + 2] as usize];
        if (a | b | c) >= 64 || (c & 0x03) != 0 {
            return None;
        }
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
    } else if pad == 2 {
        let p = n - 4;
        let a = B64_LUT[src[p] as usize];
        let b = B64_LUT[src[p + 1] as usize];
        if (a | b) >= 64 || (b & 0x0F) != 0 {
            return None;
        }
        out.push((a << 2) | (b >> 4));
    }
    Some(out)
}

/// Re-encode `src` into exact RFC 4648 Base64 inside `dst` (which MUST have length `((src.len()+2)/3)*4`).
fn b64_encode_into(src: &[u8], dst: &mut [u8]) -> Result<()> {
    let expected = src.len().div_ceil(3) * 4;
    if dst.len() != expected {
        bail!("LKM1 B64_INPLACE length mismatch (dst={} != expected={expected})", dst.len());
    }
    let full = src.len() / 3;
    for i in 0..full {
        let b0 = src[i * 3] as usize;
        let b1 = src[i * 3 + 1] as usize;
        let b2 = src[i * 3 + 2] as usize;
        let o = i * 4;
        dst[o] = B64_ENC[b0 >> 2];
        dst[o + 1] = B64_ENC[((b0 & 3) << 4) | (b1 >> 4)];
        dst[o + 2] = B64_ENC[((b1 & 0x0F) << 2) | (b2 >> 6)];
        dst[o + 3] = B64_ENC[b2 & 0x3F];
    }
    let rem = src.len() % 3;
    if rem == 1 {
        let b0 = src[full * 3] as usize;
        let o = full * 4;
        dst[o] = B64_ENC[b0 >> 2];
        dst[o + 1] = B64_ENC[(b0 & 3) << 4];
        dst[o + 2] = b'=';
        dst[o + 3] = b'=';
    } else if rem == 2 {
        let b0 = src[full * 3] as usize;
        let b1 = src[full * 3 + 1] as usize;
        let o = full * 4;
        dst[o] = B64_ENC[b0 >> 2];
        dst[o + 1] = B64_ENC[((b0 & 3) << 4) | (b1 >> 4)];
        dst[o + 2] = B64_ENC[(b1 & 0x0F) << 2];
        dst[o + 3] = b'=';
    }
    Ok(())
}

/// Scan read-only / string ranges `[start..end)` of `body` for large (`>= 16 KiB`) strictly
/// canonical RFC 4648 Base64 runs, decode them in-place to `[decoded || zeros]`, and return
/// `Vec<(off, b64_len, dec_len)>`. Uses a 512-byte stride pre-filter so scanning 50 MiB takes <2 ms!
fn apply_b64_inplace_on_ranges(body: &mut [u8], ranges: &[(usize, usize)]) -> Vec<(u64, u32, u32)> {
    const MIN_B64_LEN: usize = 16 * 1024;
    let mut hits: Vec<(u64, u32, u32)> = Vec::new();
    let mut seen_ranges: Vec<(usize, usize)> = Vec::new();
    for &(r_start, r_end) in ranges {
        if r_end <= r_start || r_end > body.len() || (r_end - r_start) < MIN_B64_LEN {
            continue;
        }
        if seen_ranges.iter().any(|&(a, b)| r_start < b && a < r_end) {
            continue;
        }
        seen_ranges.push((r_start, r_end));
        let mut p = r_start;
        while p + MIN_B64_LEN <= r_end {
            if B64_LUT[body[p] as usize] >= 64 {
                p += 1;
                while p + MIN_B64_LEN <= r_end && B64_LUT[body[p] as usize] >= 64 {
                    p += 512.min(r_end - p);
                }
                if p < r_end && B64_LUT[body[p] as usize] < 64 {
                    while p > r_start && B64_LUT[body[p - 1] as usize] < 64 {
                        p -= 1;
                    }
                }
                continue;
            }
            let run_start = p;
            while p < r_end && B64_LUT[body[p] as usize] < 64 {
                p += 1;
            }
            let mut run_end = p;
            if run_end < r_end && body[run_end] == b'=' {
                run_end += 1;
                if run_end < r_end && body[run_end] == b'=' {
                    run_end += 1;
                }
            }
            let rlen = run_end - run_start;
            if rlen >= MIN_B64_LEN && rlen.is_multiple_of(4) {
                if let Some(dec) = b64_decode_strict(&body[run_start..run_end]) {
                    let dec_len = dec.len();
                    let non_ascii = dec.iter().take(4096).filter(|&&b| !(32..127).contains(&b)).count();
                    if non_ascii >= 256 {
                        body[run_start..run_start + dec_len].copy_from_slice(&dec);
                        body[run_start + dec_len..run_end].fill(0);
                        hits.push((run_start as u64, rlen as u32, dec_len as u32));
                    }
                }
            }
            p = run_end.max(p + 1);
        }
    }
    hits
}

/// General-purpose In-Place Monotonic Integer Table Delta-Planing (`LKM_KIND_MONO_DELTA_INPLACE`).
/// Modes:
///   0 = `u32[]` delta-planed `[b0..][b1..][b2..][b3..]`
///   1 = `u16[]` delta-planed `[b0..][b1..]`
///   2 = `(u32_key, u32_val)[]` delta-planed keys `[k0..k3]` + byte-planed vals `[v0..v3]`
///   3 = `(u16_key, u16_val)[]` delta-planed keys `[k0..k1]` + byte-planed vals `[v0..v1]`
///
/// Strictly avoids any 8-byte aligned `ABS_SENTINEL64` slot (and `b64_excl` decoded Base64 spans)
/// so Phase B inverse runs cleanly before `PE_RELOC`/`MACHO_CODESIG` without ever interfering with
/// `ptr64` sentinels!
fn apply_mono_delta_inplace_on_range(
    body: &mut [u8],
    r_start: usize,
    r_end: usize,
    excl: &[(usize, usize)],
) -> Option<Vec<u8>> {
    if r_end <= r_start || r_end > body.len() || (r_end - r_start) < 256 {
        return None;
    }
    let slen = r_end - r_start;
    let mut used = vec![0u8; slen];
    // Mark excluded ranges (e.g. Base64 decoded regions) and any 8-byte `ABS_SENTINEL64` slots!
    for &(ea, eb) in excl {
        let a = ea.max(r_start).saturating_sub(r_start);
        let b = eb.min(r_end).saturating_sub(r_start);
        if a < b {
            used[a..b].fill(1);
        }
    }
    let sent64 = ABS_SENTINEL64.to_le_bytes();
    let mut s_off = 0usize;
    while s_off + 8 <= slen {
        if body[r_start + s_off..r_start + s_off + 8] == sent64 {
            used[s_off..s_off + 8].fill(1);
        }
        s_off += 8;
    }

    let mut runs: Vec<(u64, u32, u8)> = Vec::new();
    // Run strict O(N) non-overlapping linear scans (two phases `0` and `w` for `stride == 2*w`
    // so both parities are covered with zero O(N^2) backtracking on zero-filled regions!).
    let specs: [(usize, usize, usize, usize, u32, u8); 6] = [
        (4, 4, 0, 64, 0x0010_0000, 0), // u32[]
        (2, 2, 0, 64, 0x1000, 1),      // u16[]
        (8, 4, 0, 64, 0x0010_0000, 2), // (u32, u32)[] phase 0
        (8, 4, 4, 64, 0x0010_0000, 2), // (u32, u32)[] phase 4
        (4, 2, 0, 64, 0x1000, 3),      // (u16, u16)[] phase 0
        (4, 2, 2, 64, 0x1000, 3),      // (u16, u16)[] phase 2
    ];
    let mut scratch: Vec<u8> = Vec::new();
    for (stride, w, phase, min_n, max_d, mode) in specs {
        let lim = slen.saturating_sub(stride);
        let mut o = phase;
        while o <= lim {
            if used[o] != 0 || (stride > 1 && used[o + stride - 1] != 0) {
                o += stride;
                continue;
            }
            let read_k = |b: &[u8], off: usize| -> u32 {
                if w == 4 {
                    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
                } else {
                    u16::from_le_bytes(b[off..off + 2].try_into().unwrap()) as u32
                }
            };
            let k0 = read_k(body, r_start + o);
            let mut j = 1usize;
            let mut prev = k0;
            let mut strict = 0usize;
            let mut p = o + stride;
            while p <= lim {
                if used[p..p + stride].iter().any(|&u| u != 0) {
                    break;
                }
                let kv = read_k(body, r_start + p);
                if kv >= prev && (kv - prev) < max_d {
                    if kv > prev {
                        strict += 1;
                    }
                    prev = kv;
                    j += 1;
                    p += stride;
                } else {
                    break;
                }
            }
            if j >= min_n && strict * 2 >= j {
                let small_thresh = if w == 2 { 256u32 } else { 65536u32 };
                let mut small = 0usize;
                let mut pk = k0;
                for idx in 1..j {
                    let kv = read_k(body, r_start + o + idx * stride);
                    if kv - pk < small_thresh {
                        small += 1;
                    }
                    pk = kv;
                }
                if small * 4 >= (j - 1) * 3 {
                    let byte_len = j * stride;
                    scratch.clear();
                    scratch.resize(byte_len, 0);
                    let src = &body[r_start + o..r_start + o + byte_len];
                    match mode {
                        0 => {
                            let mut prev_v = 0u32;
                            for i in 0..j {
                                let v = u32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
                                let d = if i == 0 { v } else { v.wrapping_sub(prev_v) };
                                prev_v = v;
                                let b = d.to_le_bytes();
                                scratch[i] = b[0];
                                scratch[j + i] = b[1];
                                scratch[2 * j + i] = b[2];
                                scratch[3 * j + i] = b[3];
                            }
                        }
                        1 => {
                            let mut prev_v = 0u16;
                            for i in 0..j {
                                let v = u16::from_le_bytes(src[i * 2..i * 2 + 2].try_into().unwrap());
                                let d = if i == 0 { v } else { v.wrapping_sub(prev_v) };
                                prev_v = v;
                                let b = d.to_le_bytes();
                                scratch[i] = b[0];
                                scratch[j + i] = b[1];
                            }
                        }
                        2 => {
                            let mut prev_k = 0u32;
                            let vbase = 4 * j;
                            for i in 0..j {
                                let k = u32::from_le_bytes(src[i * 8..i * 8 + 4].try_into().unwrap());
                                let v = u32::from_le_bytes(src[i * 8 + 4..i * 8 + 8].try_into().unwrap());
                                let dk = if i == 0 { k } else { k.wrapping_sub(prev_k) };
                                prev_k = k;
                                let kb = dk.to_le_bytes();
                                let vb = v.to_le_bytes();
                                scratch[i] = kb[0];
                                scratch[j + i] = kb[1];
                                scratch[2 * j + i] = kb[2];
                                scratch[3 * j + i] = kb[3];
                                scratch[vbase + i] = vb[0];
                                scratch[vbase + j + i] = vb[1];
                                scratch[vbase + 2 * j + i] = vb[2];
                                scratch[vbase + 3 * j + i] = vb[3];
                            }
                        }
                        3 => {
                            let mut prev_k = 0u16;
                            let vbase = 2 * j;
                            for i in 0..j {
                                let k = u16::from_le_bytes(src[i * 4..i * 4 + 2].try_into().unwrap());
                                let v = u16::from_le_bytes(src[i * 4 + 2..i * 4 + 4].try_into().unwrap());
                                let dk = if i == 0 { k } else { k.wrapping_sub(prev_k) };
                                prev_k = k;
                                let kb = dk.to_le_bytes();
                                let vb = v.to_le_bytes();
                                scratch[i] = kb[0];
                                scratch[j + i] = kb[1];
                                scratch[vbase + i] = vb[0];
                                scratch[vbase + j + i] = vb[1];
                            }
                        }
                        _ => unreachable!(),
                    }
                    body[r_start + o..r_start + o + byte_len].copy_from_slice(&scratch);
                    used[o..o + byte_len].fill(1);
                    runs.push(((r_start + o) as u64, j as u32, mode));
                    o += byte_len;
                    continue;
                }
            }
            // For `stride == 2 * w`, scanning at `o` (`0 mod 2w`) and `o + w` (`w mod 2w`) are
            // independent parities, so advance by `j * stride` along this parity or `step` cleanly!
            // Better: run TWO non-overlapping linear passes per `(stride == 2*w)` — one per parity
            // (`phase = 0` and `phase = w`) — so EVERY byte is visited at most ONCE (strict $O(N)$!).
            o += j * stride;
        }
    }
    if runs.is_empty() {
        return None;
    }
    // Sort runs by ascending file offset so delta-encoded offsets are tiny (~3 bytes per run!)
    runs.sort_unstable_by_key(|&(off, _, _)| off);
    let mut payload = Vec::with_capacity(8 + runs.len() * 6);
    push_uleb64(&mut payload, runs.len() as u64);
    let mut prev_end = 0u64;
    for (off, cnt, mode) in runs {
        let stride = match mode {
            0 | 3 => 4u64,
            1 => 2u64,
            2 => 8u64,
            _ => unreachable!(),
        };
        let gap = off.checked_sub(prev_end)?;
        push_uleb64(&mut payload, (gap << 2) | (mode as u64));
        push_uleb64(&mut payload, cnt as u64);
        prev_end = off + (cnt as u64) * stride;
    }
    Some(payload)
}

fn restore_mono_delta_inplace(body: &mut [u8], payload: &[u8]) -> Result<()> {
    let mut p = 0usize;
    let n_runs = read_uleb64(payload, &mut p)? as usize;
    let mut prev_end = 0usize;
    let mut tmp: Vec<u8> = Vec::new();
    for _ in 0..n_runs {
        let tag = read_uleb64(payload, &mut p)?;
        let mode = (tag & 3) as u8;
        let gap = (tag >> 2) as usize;
        let cnt = read_uleb64(payload, &mut p)? as usize;
        let stride = match mode {
            0 | 3 => 4usize,
            1 => 2usize,
            2 => 8usize,
            _ => bail!("LKM1 MONO_DELTA invalid mode {mode}"),
        };
        let off = prev_end.checked_add(gap).ok_or_else(|| anyhow::anyhow!("LKM1 MONO_DELTA off overflow"))?;
        let byte_len = cnt.checked_mul(stride).ok_or_else(|| anyhow::anyhow!("LKM1 MONO_DELTA len overflow"))?;
        if off.saturating_add(byte_len) > body.len() {
            bail!("LKM1 MONO_DELTA bounds exceed body");
        }
        tmp.clear();
        tmp.extend_from_slice(&body[off..off + byte_len]);
        let dst = &mut body[off..off + byte_len];
        match mode {
            0 => {
                let mut acc = 0u32;
                for i in 0..cnt {
                    let d = u32::from_le_bytes([tmp[i], tmp[cnt + i], tmp[2 * cnt + i], tmp[3 * cnt + i]]);
                    acc = if i == 0 { d } else { acc.wrapping_add(d) };
                    dst[i * 4..i * 4 + 4].copy_from_slice(&acc.to_le_bytes());
                }
            }
            1 => {
                let mut acc = 0u16;
                for i in 0..cnt {
                    let d = u16::from_le_bytes([tmp[i], tmp[cnt + i]]);
                    acc = if i == 0 { d } else { acc.wrapping_add(d) };
                    dst[i * 2..i * 2 + 2].copy_from_slice(&acc.to_le_bytes());
                }
            }
            2 => {
                let mut acc = 0u32;
                let vbase = 4 * cnt;
                for i in 0..cnt {
                    let dk = u32::from_le_bytes([tmp[i], tmp[cnt + i], tmp[2 * cnt + i], tmp[3 * cnt + i]]);
                    acc = if i == 0 { dk } else { acc.wrapping_add(dk) };
                    let v = u32::from_le_bytes([
                        tmp[vbase + i],
                        tmp[vbase + cnt + i],
                        tmp[vbase + 2 * cnt + i],
                        tmp[vbase + 3 * cnt + i],
                    ]);
                    dst[i * 8..i * 8 + 4].copy_from_slice(&acc.to_le_bytes());
                    dst[i * 8 + 4..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
                }
            }
            3 => {
                let mut acc = 0u16;
                let vbase = 2 * cnt;
                for i in 0..cnt {
                    let dk = u16::from_le_bytes([tmp[i], tmp[cnt + i]]);
                    acc = if i == 0 { dk } else { acc.wrapping_add(dk) };
                    let v = u16::from_le_bytes([tmp[vbase + i], tmp[vbase + cnt + i]]);
                    dst[i * 4..i * 4 + 2].copy_from_slice(&acc.to_le_bytes());
                    dst[i * 4 + 2..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            _ => unreachable!(),
        }
        prev_end = off + byte_len;
    }
    if p != payload.len() {
        bail!("LKM1 MONO_DELTA trailing bytes");
    }
    Ok(())
}

/// Restore LKM1 records:
/// - Phase A (`post_core == false`): restore columnar tables + `.eh_frame_hdr` + `.gnu.hash` + Mach-O export trie
///   (ordered so columnar `.dynsym` / `nlist_64` are restored BEFORE derived sections synthesize from them!)
/// - Phase B (`post_core == true`): recompute Mach-O `LC_CODE_SIGNATURE` CodeDirectory SHA-256
///   page hashes AFTER core `ECA2`/`ECX3` has fully restored `[0..code_limit)`!
fn apply_lkm_restore(body: &mut [u8], tr: &[u8], post_core: bool) -> Result<()> {
    let n_recs = u32::from_le_bytes(tr[4..8].try_into().unwrap()) as usize;
    let mut pos = 8usize;
    let end = tr.len() - 8;
    // Collect records so we can run columnar tables before derived sections (`gnu.hash` / export trie depend on symtab!)
    type EhHdrRec = (u64, usize, usize, u64, usize, usize, [u8; 4]);
    type GnuHashRec = (usize, usize, usize, usize, usize, usize, [u8; 16]);
    type ExportTrieRec = (usize, usize, usize, usize, usize, usize, u64, u8);
    type FuncStartsRec<'a> = (usize, usize, usize, usize, u64, &'a [u8]);
    type DataConstPtrRec<'a> = (usize, usize, &'a [u8]);
    type PeUnwindRec<'a> = (u32, usize, usize, usize, usize, &'a [u8]);
    type PeAonRec = (usize, usize, usize, usize, u32, u32);
    type PeRelocRec<'a> = (usize, usize, u64, u64, Vec<(u32, usize, usize)>, &'a [u8]);
    type ElfRelaV2Rec<'a> = (usize, usize, &'a [u8]);
    type MachoNlistV3Rec<'a> = (usize, usize, usize, usize, &'a [u8]);
    type PePdataV3Rec<'a> = (usize, usize, &'a [u8]);
    type PePdataV4Rec<'a> = (usize, usize, u32, usize, usize, &'a [u8]);
    type B64Rec = (usize, usize, usize);
    let mut table_recs: Vec<(u8, usize, usize, usize, usize)> = Vec::new();
    let mut nlist_v3_recs: Vec<MachoNlistV3Rec<'_>> = Vec::new();
    let mut pdata_v4_recs: Vec<PePdataV4Rec<'_>> = Vec::new();
    let mut b64_recs: Vec<B64Rec> = Vec::new();
    let mut mono_recs: Vec<&[u8]> = Vec::new();
    let mut pdata_v3_recs: Vec<PePdataV3Rec<'_>> = Vec::new();
    let mut eh_hdr_recs: Vec<EhHdrRec> = Vec::new();
    let mut gnu_hash_recs: Vec<GnuHashRec> = Vec::new();
    let mut export_trie_recs: Vec<ExportTrieRec> = Vec::new();
    let mut func_starts_recs: Vec<FuncStartsRec<'_>> = Vec::new();
    let mut data_const_recs: Vec<DataConstPtrRec<'_>> = Vec::new();
    let mut pe_unwind_recs: Vec<PeUnwindRec<'_>> = Vec::new();
    let mut pe_aon_recs: Vec<PeAonRec> = Vec::new();
    let mut pe_aoo_recs: Vec<(usize, usize)> = Vec::new();
    let mut pe_reloc_recs: Vec<PeRelocRec<'_>> = Vec::new();
    let mut elf_rela_v2_recs: Vec<ElfRelaV2Rec<'_>> = Vec::new();
    let mut codesig_recs: Vec<(usize, usize, usize, usize)> = Vec::new();

    for _ in 0..n_recs {
        if pos >= end {
            bail!("truncated LKM1 record");
        }
        let kind = tr[pos];
        pos += 1;
        let u64_at = |o: usize| u64::from_le_bytes(tr[o..o + 8].try_into().unwrap());
        let u32_at = |o: usize| u32::from_le_bytes(tr[o..o + 4].try_into().unwrap());
        match kind {
            LKM_KIND_EH_HDR => {
                if pos + 52 > end { bail!("truncated LKM1 EH_HDR record"); }
                let prefix: [u8; 4] = tr[pos + 48..pos + 52].try_into().unwrap();
                eh_hdr_recs.push((
                    u64_at(pos),
                    u64_at(pos + 8) as usize,
                    u64_at(pos + 16) as usize,
                    u64_at(pos + 24),
                    u64_at(pos + 32) as usize,
                    u64_at(pos + 40) as usize,
                    prefix,
                ));
                pos += 52;
            }
            LKM_KIND_GNU_HASH => {
                if pos + 64 > end { bail!("truncated LKM1 GNU_HASH record"); }
                let hdr16: [u8; 16] = tr[pos + 48..pos + 64].try_into().unwrap();
                gnu_hash_recs.push((
                    u64_at(pos) as usize,
                    u64_at(pos + 8) as usize,
                    u64_at(pos + 16) as usize,
                    u64_at(pos + 24) as usize,
                    u64_at(pos + 32) as usize,
                    u64_at(pos + 40) as usize,
                    hdr16,
                ));
                pos += 64;
            }
            LKM_KIND_MACHO_EXPORT_TRIE => {
                if pos + 57 > end { bail!("truncated LKM1 EXPORT_TRIE record"); }
                export_trie_recs.push((
                    u64_at(pos) as usize,
                    u64_at(pos + 8) as usize,
                    u64_at(pos + 16) as usize,
                    u64_at(pos + 24) as usize,
                    u64_at(pos + 32) as usize,
                    u64_at(pos + 40) as usize,
                    u64_at(pos + 48),
                    tr[pos + 56],
                ));
                pos += 57;
            }
            LKM_KIND_MACHO_FUNC_STARTS => {
                if pos + 44 > end { bail!("truncated LKM1 FUNC_STARTS record"); }
                let fo = u64_at(pos) as usize;
                let fs = u64_at(pos + 8) as usize;
                let syo = u64_at(pos + 16) as usize;
                let sys = u64_at(pos + 24) as usize;
                let text_vm = u64_at(pos + 32);
                let plen = u32_at(pos + 40) as usize;
                pos += 44;
                if pos + plen > end { bail!("truncated LKM1 FUNC_STARTS payload"); }
                func_starts_recs.push((fo, fs, syo, sys, text_vm, &tr[pos..pos + plen]));
                pos += plen;
            }
            LKM_KIND_MACHO_DATA_CONST_PTRS => {
                if pos + 20 > end { bail!("truncated LKM1 DATA_CONST_PTRS record"); }
                let dc_off = u64_at(pos) as usize;
                let dc_sz = u64_at(pos + 8) as usize;
                let plen = u32_at(pos + 16) as usize;
                pos += 20;
                if pos + plen > end { bail!("truncated LKM1 DATA_CONST_PTRS payload"); }
                data_const_recs.push((dc_off, dc_sz, &tr[pos..pos + plen]));
                pos += plen;
            }
            LKM_KIND_PE_UNWIND => {
                if pos + 40 > end { bail!("truncated LKM1 PE_UNWIND record"); }
                let rdata_rva = u32_at(pos);
                let rdata_off = u64_at(pos + 4) as usize;
                let rdata_sz = u64_at(pos + 12) as usize;
                let pdata_off = u64_at(pos + 20) as usize;
                let pdata_sz = u64_at(pos + 28) as usize;
                let plen = u32_at(pos + 36) as usize;
                pos += 40;
                if pos + plen > end { bail!("truncated LKM1 PE_UNWIND payload"); }
                pe_unwind_recs.push((rdata_rva, rdata_off, rdata_sz, pdata_off, pdata_sz, &tr[pos..pos + plen]));
                pos += plen;
            }
            LKM_KIND_PE_EXPORT_AON => {
                if pos + 36 > end { bail!("truncated LKM1 PE_EXPORT_AON record"); }
                pe_aon_recs.push((
                    u64_at(pos) as usize,
                    u64_at(pos + 8) as usize,
                    u64_at(pos + 16) as usize,
                    u32_at(pos + 24) as usize,
                    u32_at(pos + 28),
                    u32_at(pos + 32),
                ));
                pos += 36;
            }
            LKM_KIND_PE_EXPORT_AOO => {
                if pos + 12 > end { bail!("truncated LKM1 PE_EXPORT_AOO record"); }
                pe_aoo_recs.push((u64_at(pos) as usize, u32_at(pos + 8) as usize));
                pos += 12;
            }
            LKM_KIND_PE_RELOC => {
                if pos + 36 > end { bail!("truncated LKM1 PE_RELOC record"); }
                let roff = u64_at(pos) as usize;
                let rsz = u64_at(pos + 8) as usize;
                let ib = u64_at(pos + 16);
                let soi = u64_at(pos + 24);
                let nsec = u32_at(pos + 32) as usize;
                pos += 36;
                if pos + nsec * 20 + 4 > end { bail!("truncated LKM1 PE_RELOC secs"); }
                let mut scan_secs = Vec::with_capacity(nsec);
                for _ in 0..nsec {
                    let srva = u32_at(pos);
                    let soff = u64_at(pos + 4) as usize;
                    let ssz = u64_at(pos + 12) as usize;
                    scan_secs.push((srva, soff, ssz));
                    pos += 20;
                }
                let plen = u32_at(pos) as usize;
                pos += 4;
                if pos + plen > end { bail!("truncated LKM1 PE_RELOC payload"); }
                pe_reloc_recs.push((roff, rsz, ib, soi, scan_secs, &tr[pos..pos + plen]));
                pos += plen;
            }
            LKM_KIND_ELF_RELA_V2 => {
                if pos + 20 > end { bail!("truncated LKM1 ELF_RELA_V2 record"); }
                let ro = u64_at(pos) as usize;
                let rs = u64_at(pos + 8) as usize;
                let plen = u32_at(pos + 16) as usize;
                pos += 20;
                if pos + plen > end { bail!("truncated LKM1 ELF_RELA_V2 payload"); }
                elf_rela_v2_recs.push((ro, rs, &tr[pos..pos + plen]));
                pos += plen;
            }
            LKM_KIND_MACHO_NLIST_V3 => {
                if pos + 36 > end { bail!("truncated LKM1 MACHO_NLIST_V3 record"); }
                let syo = u64_at(pos) as usize;
                let sys = u64_at(pos + 8) as usize;
                let sto = u64_at(pos + 16) as usize;
                let sts = u64_at(pos + 24) as usize;
                let plen = u32_at(pos + 32) as usize;
                pos += 36;
                if pos + plen > end { bail!("truncated LKM1 MACHO_NLIST_V3 payload"); }
                nlist_v3_recs.push((syo, sys, sto, sts, &tr[pos..pos + plen]));
                pos += plen;
            }
            LKM_KIND_PE_PDATA_V3 => {
                if pos + 20 > end { bail!("truncated LKM1 PE_PDATA_V3 record"); }
                let po = u64_at(pos) as usize;
                let ps = u64_at(pos + 8) as usize;
                let plen = u32_at(pos + 16) as usize;
                pos += 20;
                if pos + plen > end { bail!("truncated LKM1 PE_PDATA_V3 payload"); }
                pdata_v3_recs.push((po, ps, &tr[pos..pos + plen]));
                pos += plen;
            }
            LKM_KIND_PE_PDATA_V4 => {
                if pos + 40 > end { bail!("truncated LKM1 PE_PDATA_V4 record"); }
                let po = u64_at(pos) as usize;
                let ps = u64_at(pos + 8) as usize;
                let tx_rva = u32_at(pos + 16);
                let tx_off = u64_at(pos + 20) as usize;
                let tx_sz = u64_at(pos + 28) as usize;
                let plen = u32_at(pos + 36) as usize;
                pos += 40;
                if pos + plen > end { bail!("truncated LKM1 PE_PDATA_V4 payload"); }
                pdata_v4_recs.push((po, ps, tx_rva, tx_off, tx_sz, &tr[pos..pos + plen]));
                pos += plen;
            }
            LKM_KIND_B64_INPLACE => {
                if pos + 16 > end { bail!("truncated LKM1 B64_INPLACE record"); }
                b64_recs.push((
                    u64_at(pos) as usize,
                    u32_at(pos + 8) as usize,
                    u32_at(pos + 12) as usize,
                ));
                pos += 16;
            }
            LKM_KIND_MONO_DELTA_INPLACE => {
                if pos + 4 > end { bail!("truncated LKM1 MONO_DELTA record"); }
                let plen = u32_at(pos) as usize;
                pos += 4;
                if pos + plen > end { bail!("truncated LKM1 MONO_DELTA payload"); }
                mono_recs.push(&tr[pos..pos + plen]);
                pos += plen;
            }
            LKM_KIND_MACHO_CODESIG => {
                if pos + 24 > end { bail!("truncated LKM1 CODESIG record"); }
                codesig_recs.push((
                    u64_at(pos) as usize,
                    u64_at(pos + 8) as usize,
                    u32_at(pos + 16) as usize,
                    u32_at(pos + 20) as usize,
                ));
                pos += 24;
            }
            LKM_KIND_MACHO_NLIST_V2 | LKM_KIND_ELF_SYM_V2 => {
                if pos + 32 > end { bail!("truncated LKM1 V2 table record"); }
                table_recs.push((
                    kind,
                    u64_at(pos) as usize,
                    u64_at(pos + 8) as usize,
                    u64_at(pos + 16) as usize,
                    u64_at(pos + 24) as usize,
                ));
                pos += 32;
            }
            _ => {
                if pos + 16 > end { bail!("truncated LKM1 table record"); }
                table_recs.push((kind, u64_at(pos) as usize, u64_at(pos + 8) as usize, 0, 0));
                pos += 16;
            }
        }
    }
    if pos != end {
        bail!("LKM1 trailing bytes ({pos} != {end})");
    }

    if !post_core {
        for (kind, off, sz, str_off, str_sz) in table_recs {
            if off.saturating_add(sz) > body.len() {
                bail!("LKM1 table bounds exceed body");
            }
            if kind == LKM_KIND_MACHO_NLIST_V2 || kind == LKM_KIND_ELF_SYM_V2 {
                if str_off.saturating_add(str_sz) > body.len()
                    || (off < str_off + str_sz && str_off < off + sz)
                {
                    bail!("LKM1 V2 strtab bounds invalid");
                }
                let st_copy = body[str_off..str_off + str_sz].to_vec();
                transform_lkm_table_in_place(&mut body[off..off + sz], Some(&st_copy), kind, false)?;
            } else {
                transform_lkm_table_in_place(&mut body[off..off + sz], None, kind, false)?;
            }
        }
        // Restore `nlist_64` v3 and `.pdata` v3 BEFORE export trie / func_starts / PE_UNWIND depend on them!
        for (syo, sys, sto, sts, payload) in nlist_v3_recs {
            if syo.saturating_add(sys) > body.len()
                || sto.saturating_add(sts) > body.len()
                || (syo < sto + sts && sto < syo + sys)
            {
                bail!("LKM1 MACHO_NLIST_V3 bounds invalid");
            }
            let st_copy = body[sto..sto + sts].to_vec();
            decode_macho_nlist_v3(&mut body[syo..syo + sys], &st_copy, payload)?;
        }
        for (po, ps, payload) in pdata_v3_recs {
            if po.saturating_add(ps) > body.len() {
                bail!("LKM1 PE_PDATA_V3 bounds invalid");
            }
            decode_pe_pdata_v3(&mut body[po..po + ps], payload)?;
        }
        for (po, ps, tx_rva, tx_off, tx_sz, payload) in pdata_v4_recs {
            if po.saturating_add(ps) > body.len()
                || tx_off.saturating_add(tx_sz) > body.len()
                || (po < tx_off + tx_sz && tx_off < po + ps)
            {
                bail!("LKM1 PE_PDATA_V4 bounds invalid");
            }
            let n = ps / 12;
            if !ps.is_multiple_of(12) || payload.len() < 13 {
                bail!("LKM1 PE_PDATA_V4 invalid size");
            }
            let shift2 = payload[0] != 0;
            let bm_len = u32::from_le_bytes(payload[1..5].try_into().unwrap()) as usize;
            let cnt_len = u32::from_le_bytes(payload[5..9].try_into().unwrap()) as usize;
            let n_deltas = u32::from_le_bytes(payload[9..13].try_into().unwrap()) as usize;
            let o_bm = 13usize;
            let o_cnt = o_bm + bm_len;
            let o_del = o_cnt + cnt_len;
            let o_err = o_del + n_deltas * 4;
            let o_uws = o_err + n * 4;
            if o_uws > payload.len() {
                bail!("LKM1 PE_PDATA_V4 truncated");
            }
            let bm = &payload[o_bm..o_cnt];
            let cnts = &payload[o_cnt..o_del];
            let del_planes = &payload[o_del..o_err];
            let err_planes = &payload[o_err..o_uws];
            let mut upos = o_uws;
            let uws = decode_hot_u32_stream(payload, &mut upos, n)?;
            if upos != payload.len() {
                bail!("LKM1 PE_PDATA_V4 trailing bytes");
            }
            // Rebuild 0xCC-aligned anchors from `.text`
            let mut cc_hits: Vec<u32> = Vec::new();
            let mut ci = 0usize;
            let mut to = 16usize;
            while to < tx_sz {
                if body[tx_off + to - 1] == 0xCC && body[tx_off + to] != 0xCC {
                    if (ci >> 3) >= bm.len() {
                        bail!("LKM1 PE_PDATA_V4 bitmap underrun");
                    }
                    if ((bm[ci >> 3] >> (ci & 7)) & 1) != 0 {
                        cc_hits.push(tx_rva.wrapping_add(to as u32));
                    }
                    ci += 1;
                }
                to += 16;
            }
            let mut begs: Vec<u32> = Vec::with_capacity(n);
            let mut cp = 0usize;
            let mut di = 0usize;
            let mut prev_b = 0u32;
            let c0 = read_uleb64(cnts, &mut cp)? as usize;
            for _ in 0..c0 {
                if di >= n_deltas { bail!("LKM1 PE_PDATA_V4 delta underrun"); }
                let dv = u32::from_le_bytes([
                    del_planes[di],
                    del_planes[n_deltas + di],
                    del_planes[2 * n_deltas + di],
                    del_planes[3 * n_deltas + di],
                ]);
                di += 1;
                prev_b = prev_b.wrapping_add(dv);
                begs.push(prev_b);
            }
            for &h in &cc_hits {
                begs.push(h);
                prev_b = h;
                let c = read_uleb64(cnts, &mut cp)? as usize;
                for _ in 0..c {
                    if di >= n_deltas { bail!("LKM1 PE_PDATA_V4 delta underrun"); }
                    let dv = u32::from_le_bytes([
                        del_planes[di],
                        del_planes[n_deltas + di],
                        del_planes[2 * n_deltas + di],
                        del_planes[3 * n_deltas + di],
                    ]);
                    di += 1;
                    prev_b = prev_b.wrapping_add(dv);
                    begs.push(prev_b);
                }
            }
            if begs.len() != n || di != n_deltas || cp != cnts.len() {
                bail!("LKM1 PE_PDATA_V4 beg count mismatch ({}/{n})", begs.len());
            }
            // Reconstruct `ends` via 0xCC backward scan + `end_errs`, and write `.pdata`
            for i in 0..n {
                let pred = if i + 1 < n
                    && begs[i + 1] > begs[i]
                    && begs[i + 1] >= tx_rva
                    && ((begs[i + 1] - tx_rva) as usize) <= tx_sz
                {
                    let nxt = (begs[i + 1] - tx_rva) as usize;
                    let lim = (begs[i].saturating_sub(tx_rva) as usize).max(nxt.saturating_sub(16));
                    let mut p = nxt;
                    while p > lim && body[tx_off + p - 1] == 0xCC {
                        p -= 1;
                    }
                    tx_rva.wrapping_add(p as u32)
                } else {
                    begs[i]
                };
                let err = read_zigzag_byte_plane(err_planes, n, i) as u32;
                let e = pred.wrapping_add(err);
                let u = if shift2 { uws[i] << 2 } else { uws[i] };
                let o = po + i * 12;
                body[o..o + 4].copy_from_slice(&begs[i].to_le_bytes());
                body[o + 4..o + 8].copy_from_slice(&e.to_le_bytes());
                body[o + 8..o + 12].copy_from_slice(&u.to_le_bytes());
            }
        }
        for (eh_addr, eh_off, eh_sz, hdr_addr, hdr_off, hdr_sz, prefix) in eh_hdr_recs {
            if eh_off.saturating_add(eh_sz) > body.len() || hdr_off.saturating_add(hdr_sz) > body.len() {
                bail!("LKM1 EH_HDR bounds exceed body");
            }
            let rebuilt = synthesize_eh_frame_hdr(&body[eh_off..eh_off + eh_sz], eh_addr, hdr_addr, prefix)
                .ok_or_else(|| anyhow::anyhow!("LKM1 failed to synthesize .eh_frame_hdr"))?;
            if rebuilt.len() != hdr_sz {
                bail!("LKM1 synthesized .eh_frame_hdr len {} != {hdr_sz}", rebuilt.len());
            }
            body[hdr_off..hdr_off + hdr_sz].copy_from_slice(&rebuilt);
        }
        for (go, gs, doff, dsz, soff, ssz, hdr16) in gnu_hash_recs {
            if go.saturating_add(gs) > body.len()
                || doff.saturating_add(dsz) > body.len()
                || soff.saturating_add(ssz) > body.len()
            {
                bail!("LKM1 GNU_HASH bounds exceed body");
            }
            let rebuilt = synthesize_gnu_hash(&body[doff..doff + dsz], &body[soff..soff + ssz], hdr16)
                .ok_or_else(|| anyhow::anyhow!("LKM1 failed to synthesize .gnu.hash"))?;
            if rebuilt.len() != gs {
                bail!("LKM1 synthesized .gnu.hash len {} != {gs}", rebuilt.len());
            }
            body[go..go + gs].copy_from_slice(&rebuilt);
        }
        for (eo, es, syo, sys, sto, sts, text_vm, root_pad) in export_trie_recs {
            if eo.saturating_add(es) > body.len()
                || syo.saturating_add(sys) > body.len()
                || sto.saturating_add(sts) > body.len()
            {
                bail!("LKM1 EXPORT_TRIE bounds exceed body");
            }
            let rebuilt = synthesize_macho_export_trie(
                &body[syo..syo + sys],
                &body[sto..sto + sts],
                text_vm,
                es,
                root_pad,
            )
            .ok_or_else(|| anyhow::anyhow!("LKM1 failed to synthesize Mach-O export trie"))?;
            if rebuilt.len() != es {
                bail!("LKM1 synthesized export trie len {} != {es}", rebuilt.len());
            }
            body[eo..eo + es].copy_from_slice(&rebuilt);
        }
        for (fo, fs, syo, sys, text_vm, payload) in func_starts_recs {
            if fo.saturating_add(fs) > body.len() || syo.saturating_add(sys) > body.len() {
                bail!("LKM1 FUNC_STARTS bounds exceed body");
            }
            let mut p = 0usize;
            let n_add = read_uleb64(payload, &mut p)? as usize;
            let mut add = Vec::with_capacity(n_add);
            let mut pv = 0u64;
            for _ in 0..n_add {
                pv = pv.wrapping_add(read_uleb64(payload, &mut p)?);
                add.push(pv);
            }
            let n_rem = read_uleb64(payload, &mut p)? as usize;
            let mut rem = Vec::with_capacity(n_rem);
            pv = 0;
            for _ in 0..n_rem {
                pv = pv.wrapping_add(read_uleb64(payload, &mut p)?);
                rem.push(pv);
            }
            if p != payload.len() {
                bail!("LKM1 FUNC_STARTS trailing bytes");
            }
            let rebuilt = build_macho_func_starts_bytes(&body[syo..syo + sys], text_vm, &add, &rem, fs)
                .ok_or_else(|| anyhow::anyhow!("LKM1 failed to synthesize LC_FUNCTION_STARTS"))?;
            body[fo..fo + fs].copy_from_slice(&rebuilt);
        }
        for (dc_off, dc_sz, payload) in data_const_recs {
            if payload.len() < 4 || dc_off.saturating_add(dc_sz) > body.len() {
                bail!("LKM1 DATA_CONST_PTRS bounds invalid");
            }
            let n_ptr = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
            let mut p = 4usize;
            let ptrs = decode_hot_u64_stream(payload, &mut p, n_ptr)?;
            if p != payload.len() {
                bail!("LKM1 DATA_CONST_PTRS trailing bytes");
            }
            let sl = &mut body[dc_off..dc_off + dc_sz];
            let mut ip = 0usize;
            let mut i = 0usize;
            while i + 8 <= dc_sz {
                let cur = u64::from_le_bytes(sl[i..i + 8].try_into().unwrap());
                if cur == ABS_SENTINEL64 {
                    if ip >= n_ptr { bail!("LKM1 DATA_CONST_PTRS underrun"); }
                    sl[i..i + 8].copy_from_slice(&ptrs[ip].to_le_bytes());
                    ip += 1;
                }
                i += 8;
            }
            if ip != n_ptr {
                bail!("LKM1 DATA_CONST_PTRS count mismatch ({ip}/{n_ptr})");
            }
        }
        for (rdata_rva, rdata_off, rdata_sz, pdata_off, pdata_sz, payload) in pe_unwind_recs {
            restore_pe_unwind_in_place(body, rdata_rva, rdata_off, rdata_sz, pdata_off, pdata_sz, payload)?;
        }
        for (aon_off, rdata_off, rdata_sz, n_names, rdata_rva, rva0) in pe_aon_recs {
            if aon_off < rdata_off || aon_off + n_names * 4 > rdata_off + rdata_sz || rdata_off + rdata_sz > body.len() {
                bail!("LKM1 PE_EXPORT_AON bounds invalid");
            }
            let mut cur_rva = rva0;
            for i in 0..n_names {
                body[aon_off + i * 4..aon_off + (i + 1) * 4].copy_from_slice(&cur_rva.to_le_bytes());
                if i + 1 < n_names {
                    if cur_rva < rdata_rva {
                        bail!("LKM1 PE_EXPORT_AON RVA underflow");
                    }
                    let str_off = rdata_off + (cur_rva - rdata_rva) as usize;
                    let rel_nul = body[str_off..rdata_off + rdata_sz]
                        .iter()
                        .position(|&b| b == 0)
                        .ok_or_else(|| anyhow::anyhow!("LKM1 PE_EXPORT_AON missing NUL"))?;
                    cur_rva = cur_rva.wrapping_add((rel_nul + 1) as u32);
                }
            }
        }
        for (aoo_off, n_names) in pe_aoo_recs {
            if aoo_off.saturating_add(n_names * 2) > body.len() {
                bail!("LKM1 PE_EXPORT_AOO bounds invalid");
            }
            for i in 0..n_names {
                body[aoo_off + i * 2..aoo_off + (i + 1) * 2].copy_from_slice(&(i as u16).to_le_bytes());
            }
        }
        for (ro, rs, payload) in elf_rela_v2_recs {
            if ro.saturating_add(rs) > body.len() {
                bail!("LKM1 ELF_RELA_V2 bounds invalid");
            }
            decode_elf_rela_v2(&mut body[ro..ro + rs], payload)?;
        }
    } else {
        // Restore in-place Monotonic Integer Tables & Base64 blobs BEFORE `PE_RELOC` / `MACHO_CODESIG`
        // (so SHA-256 hashes exact bytes and PE_RELOC scans original `.rdata`!).
        for payload in mono_recs {
            restore_mono_delta_inplace(body, payload)?;
        }
        for (off, b64_len, dec_len) in b64_recs {
            if off.saturating_add(b64_len) > body.len() || dec_len > b64_len {
                bail!("LKM1 B64_INPLACE bounds exceed body");
            }
            let dec = body[off..off + dec_len].to_vec();
            b64_encode_into(&dec, &mut body[off..off + b64_len])?;
        }
        for (roff, rsz, ib, soi, scan_secs, payload) in pe_reloc_recs {
            if roff.saturating_add(rsz) > body.len() {
                bail!("LKM1 PE_RELOC bounds invalid");
            }
            let mut p = 0usize;
            let n_add = read_uleb64(payload, &mut p)? as usize;
            let mut add = Vec::with_capacity(n_add);
            let mut pv = 0u32;
            for _ in 0..n_add {
                pv = pv.wrapping_add(read_uleb64(payload, &mut p)? as u32);
                add.push(pv);
            }
            let n_rem = read_uleb64(payload, &mut p)? as usize;
            let mut rem = Vec::with_capacity(n_rem);
            pv = 0;
            for _ in 0..n_rem {
                pv = pv.wrapping_add(read_uleb64(payload, &mut p)? as u32);
                rem.push(pv);
            }
            if p != payload.len() {
                bail!("LKM1 PE_RELOC trailing bytes");
            }
            let rebuilt = build_pe_reloc_bytes(body, ib, soi, &scan_secs, &add, &rem, rsz)
                .ok_or_else(|| anyhow::anyhow!("LKM1 failed to synthesize PE .reloc"))?;
            body[roff..roff + rsz].copy_from_slice(&rebuilt);
        }
        for (arr_off, code_lim, page_sz, n_code) in codesig_recs {
            let arr_len = n_code.saturating_mul(32);
            if arr_off.saturating_add(arr_len) > body.len() || code_lim > arr_off || page_sz == 0 {
                bail!("LKM1 CODESIG bounds exceed body");
            }
            let hashes: Vec<[u8; 32]> = (0..n_code)
                .into_par_iter()
                .map(|slot| {
                    let ps = slot * page_sz;
                    let pe = (ps + page_sz).min(code_lim);
                    sha256_bytes(&body[ps..pe])
                })
                .collect();
            for (slot, h) in hashes.iter().enumerate() {
                body[arr_off + slot * 32..arr_off + (slot + 1) * 32].copy_from_slice(h);
            }
        }
    }
    Ok(())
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

#[inline]
fn read_uleb64(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() || shift > 63 {
            bail!("truncated uleb64 in sideband");
        }
        let b = buf[*pos];
        *pos += 1;
        v |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(v);
        }
        shift += 7;
    }
}

/// Frequency-ranked target-dictionary codec for high-repetition u32 address streams (`call`, `rip`, `bl`, `adrp`, `ptr`):
/// - `top127` (frequency >= `min_count`, sorted by address for compact delta-varint) -> 1-byte rank `1..=127`
/// - `rest` (other targets with frequency >= `min_count`, sorted by address) -> 2/3-byte varint rank `128..`
/// - cold targets (frequency < `min_count`) -> rank `0` + delta-zigzag varint stream
///
/// Falls back to raw u32 (`mode = 0`) for tiny streams (`< 512` items).
fn encode_hot_u32_stream(out: &mut Vec<u8>, vals: &[u32], min_count: u32) {
    if vals.len() < 512 {
        out.push(0); // mode 0: raw u32[]
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return;
    }
    let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::with_capacity(vals.len() / 4);
    for &v in vals {
        *counts.entry(v).or_insert(0) += 1;
    }
    let mut multi: Vec<(u32, u32)> = counts
        .into_iter()
        .filter(|&(_, c)| c >= min_count)
        .collect();
    if multi.is_empty() {
        out.push(0);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return;
    }
    multi.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let n_top = multi.len().min(127);
    let mut top: Vec<u32> = multi[..n_top].iter().map(|&(k, _)| k).collect();
    top.sort_unstable();
    let mut rest: Vec<u32> = multi[n_top..].iter().map(|&(k, _)| k).collect();
    rest.sort_unstable();

    let mut rmap: std::collections::HashMap<u32, u32> = std::collections::HashMap::with_capacity(top.len() + rest.len());
    for (i, &k) in top.iter().enumerate() {
        rmap.insert(k, (i + 1) as u32);
    }
    for (i, &k) in rest.iter().enumerate() {
        rmap.insert(k, (128 + i) as u32);
    }

    out.push(2); // mode 2: top127 + sorted rest + 4-bank closest-predictor byte-planed cold
    push_uleb64(out, top.len() as u64);
    push_uleb64(out, rest.len() as u64);
    let mut pv = 0u32;
    for &k in &top {
        push_uleb64(out, k.wrapping_sub(pv) as u64);
        pv = k;
    }
    pv = 0;
    for &k in &rest {
        push_uleb64(out, k.wrapping_sub(pv) as u64);
        pv = k;
    }
    let mut cold_diffs: Vec<i32> = Vec::new();
    let mut bank_sels: Vec<u8> = Vec::new();
    let mut bank = [0u32; 4];
    for &v in vals {
        let r = rmap.get(&v).copied().unwrap_or(0);
        push_uleb64(out, r as u64);
        if r == 0 {
            let mut best_j = 0usize;
            let mut best_abs = u64::MAX;
            let mut best_d = 0i32;
            for (j, &bv) in bank.iter().enumerate() {
                let d = v.wrapping_sub(bv) as i32;
                let a = (d as i64).unsigned_abs();
                if a < best_abs {
                    best_abs = a;
                    best_j = j;
                    best_d = d;
                }
            }
            bank[best_j] = v;
            bank_sels.push(best_j as u8);
            cold_diffs.push(best_d);
        }
    }
    // Pack 2-bit bank selectors tightly (4 per byte), then 4 zigzag byte-planes of `cold_diffs`!
    let sel_bytes = bank_sels.len().div_ceil(4);
    let sel_base = out.len();
    out.resize(sel_base + sel_bytes, 0);
    for (i, &b) in bank_sels.iter().enumerate() {
        out[sel_base + (i >> 2)] |= (b & 3) << ((i & 3) * 2);
    }
    push_zigzag_byte_planes(out, &cold_diffs);
}

fn decode_hot_u32_stream(buf: &[u8], pos: &mut usize, n: usize) -> Result<Vec<u32>> {
    if *pos >= buf.len() {
        bail!("truncated hot u32 stream mode");
    }
    let mode = buf[*pos];
    *pos += 1;
    let mut out = Vec::with_capacity(n);
    if mode == 0 {
        let need = n.checked_mul(4).ok_or_else(|| anyhow::anyhow!("hot u32 overflow"))?;
        if *pos + need > buf.len() {
            bail!("truncated raw u32 stream");
        }
        for i in 0..n {
            let o = *pos + i * 4;
            out.push(u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()));
        }
        *pos += need;
        return Ok(out);
    }
    if mode != 1 && mode != 2 {
        bail!("unknown hot u32 stream mode {mode}");
    }
    let n_top = read_uleb64(buf, pos)? as usize;
    let n_rest = read_uleb64(buf, pos)? as usize;
    if n_top > 127 {
        bail!("invalid n_top {n_top}");
    }
    let mut top = Vec::with_capacity(n_top);
    let mut pv = 0u32;
    for _ in 0..n_top {
        pv = pv.wrapping_add(read_uleb64(buf, pos)? as u32);
        top.push(pv);
    }
    let mut rest = Vec::with_capacity(n_rest);
    pv = 0;
    for _ in 0..n_rest {
        pv = pv.wrapping_add(read_uleb64(buf, pos)? as u32);
        rest.push(pv);
    }
    let mut ranks = Vec::with_capacity(n);
    let mut n_cold = 0usize;
    for _ in 0..n {
        let r = read_uleb64(buf, pos)? as u32;
        if r == 0 {
            n_cold += 1;
        }
        ranks.push(r);
    }
    if mode == 1 {
        let mut ps = 0u32;
        for r in ranks {
            if r == 0 {
                let d = unzz32(read_uleb64(buf, pos)? as u32) as u32;
                ps = ps.wrapping_add(d);
                out.push(ps);
            } else if r <= 127 {
                let idx = (r - 1) as usize;
                if idx >= top.len() { bail!("hot u32 top index OOB"); }
                out.push(top[idx]);
            } else {
                let idx = (r - 128) as usize;
                if idx >= rest.len() { bail!("hot u32 rest index OOB"); }
                out.push(rest[idx]);
            }
        }
    } else {
        let sel_bytes = n_cold.div_ceil(4);
        let planes_bytes = n_cold.checked_mul(4).ok_or_else(|| anyhow::anyhow!("hot u32 cold overflow"))?;
        if *pos + sel_bytes + planes_bytes > buf.len() {
            bail!("truncated hot u32 mode-2 cold payload");
        }
        let sel = &buf[*pos..*pos + sel_bytes];
        let planes = &buf[*pos + sel_bytes..*pos + sel_bytes + planes_bytes];
        *pos += sel_bytes + planes_bytes;
        let mut bank = [0u32; 4];
        let mut ic = 0usize;
        for r in ranks {
            if r == 0 {
                let b = ((sel[ic >> 2] >> ((ic & 3) * 2)) & 3) as usize;
                let d = read_zigzag_byte_plane(planes, n_cold, ic) as u32;
                ic += 1;
                let v = bank[b].wrapping_add(d);
                bank[b] = v;
                out.push(v);
            } else if r <= 127 {
                let idx = (r - 1) as usize;
                if idx >= top.len() { bail!("hot u32 top index OOB"); }
                out.push(top[idx]);
            } else {
                let idx = (r - 128) as usize;
                if idx >= rest.len() { bail!("hot u32 rest index OOB"); }
                out.push(rest[idx]);
            }
        }
    }
    Ok(out)
}

/// Encode `u64` pointer stream: if all values fit within a 32-bit span from `min_v`, encode `(v - min_v) as u32`
/// via `encode_hot_u32_stream`; otherwise emit raw `u64[]`.
fn encode_hot_u64_stream(out: &mut Vec<u8>, vals: &[u64]) {
    if vals.len() >= 512 {
        let min_v = vals.iter().copied().min().unwrap();
        let max_v = vals.iter().copied().max().unwrap();
        if max_v.wrapping_sub(min_v) <= u32::MAX as u64 {
            out.push(1);
            out.extend_from_slice(&min_v.to_le_bytes());
            let rel: Vec<u32> = vals.iter().map(|&v| (v - min_v) as u32).collect();
            encode_hot_u32_stream(out, &rel, 3);
            return;
        }
    }
    out.push(0);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn decode_hot_u64_stream(buf: &[u8], pos: &mut usize, n: usize) -> Result<Vec<u64>> {
    if *pos >= buf.len() {
        bail!("truncated hot u64 stream mode");
    }
    let mode = buf[*pos];
    *pos += 1;
    if mode == 0 {
        let need = n.checked_mul(8).ok_or_else(|| anyhow::anyhow!("hot u64 overflow"))?;
        if *pos + need > buf.len() {
            bail!("truncated raw u64 stream");
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let o = *pos + i * 8;
            out.push(u64::from_le_bytes(buf[o..o + 8].try_into().unwrap()));
        }
        *pos += need;
        return Ok(out);
    }
    if mode != 1 {
        bail!("unknown hot u64 stream mode {mode}");
    }
    if *pos + 8 > buf.len() {
        bail!("truncated hot u64 base");
    }
    let base = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    let rel = decode_hot_u32_stream(buf, pos, n)?;
    Ok(rel.into_iter().map(|d| base.wrapping_add(d as u64)).collect())
}

fn push_zigzag_byte_planes(out: &mut Vec<u8>, vals: &[i32]) {
    let n = vals.len();
    let base = out.len();
    out.resize(base + n * 4, 0);
    for (idx, &v) in vals.iter().enumerate() {
        let z = ((v << 1) ^ (v >> 31)) as u32;
        let b = z.to_le_bytes();
        out[base + idx] = b[0];
        out[base + n + idx] = b[1];
        out[base + 2 * n + idx] = b[2];
        out[base + 3 * n + idx] = b[3];
    }
}

#[inline]
fn read_zigzag_byte_plane(buf: &[u8], n: usize, idx: usize) -> i32 {
    let z = u32::from_le_bytes([buf[idx], buf[n + idx], buf[2 * n + idx], buf[3 * n + idx]]);
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

fn canonicalize_x64_in_place(
    mut body: Vec<u8>,
    va_lo: u64,
    va_hi: u64,
    abs32_lo: u64,
    abs32_hi: u64,
    tx: BinSec,
    ro_opt: Option<BinSec>,
) -> Option<CanonicalElf> {
    let tx_off = tx.off as usize;
    let tx_sz = tx.size as usize;
    let tc = &mut body[tx_off..tx_off + tx_sz];

    let mut call_sb: Vec<u32> = Vec::with_capacity(tx_sz / 64);
    let mut rip_sb: Vec<u32> = Vec::with_capacity(tx_sz / 64);
    let mut far_jmp_sb: Vec<u32> = Vec::with_capacity(tx_sz / 256);
    let mut far_jcc_sb: Vec<u32> = Vec::with_capacity(tx_sz / 256);
    let mut abs_sb: Vec<u32> = Vec::with_capacity(tx_sz / 128);
    // Record instruction-aligned checkpoints every `X64_CKPT_STRIDE` bytes so `reconstruct_x64_v3`
    // can reconstruct `.text` in parallel across all CPU cores!
    let mut ckpts: Vec<[u32; 6]> = Vec::with_capacity((tx_sz / X64_CKPT_STRIDE) + 2);
    ckpts.push([0, 0, 0, 0, 0, 0]);
    let mut next_ckpt = X64_CKPT_STRIDE;
    let mut pos = 0usize;
    while pos < tx_sz {
        if pos >= next_ckpt && pos <= u32::MAX as usize {
            ckpts.push([
                pos as u32,
                call_sb.len() as u32,
                rip_sb.len() as u32,
                far_jmp_sb.len() as u32,
                far_jcc_sb.len() as u32,
                abs_sb.len() as u32,
            ]);
            while next_ckpt <= pos {
                next_ckpt += X64_CKPT_STRIDE;
            }
        }
        let (len, rof, a1, a2) = x64_inst_fields(&tc[pos..]);
        let step = len.max(1);
        if let Some((r, kind)) = rof {
            if pos + r + 4 <= tx_sz {
                let rel = i32::from_le_bytes(tc[pos + r..pos + r + 4].try_into().unwrap());
                match kind {
                    RelKind::Call => {
                        let tgt = (tx.addr as i64).wrapping_add((pos + step) as i64).wrapping_add(rel as i64) as u32;
                        call_sb.push(tgt);
                        tc[pos + r..pos + r + 4].fill(0);
                    }
                    RelKind::Rip => {
                        let tgt = (tx.addr as i64).wrapping_add((pos + step) as i64).wrapping_add(rel as i64) as u32;
                        rip_sb.push(tgt);
                        tc[pos + r..pos + r + 4].fill(0);
                    }
                    RelKind::Jmp => {
                        // Keep intra-function JMPs (|rel32| < 32 KiB) verbatim in `.text` (0 sideband bytes!);
                        // sentinel-mask only far/tail-call JMPs (or literal sentinel value) as absolute targets.
                        if rel.saturating_abs() >= FAR_BR_THRESH || rel == FAR_BR_SENTINEL32 {
                            let tgt = (tx.addr as i64).wrapping_add((pos + step) as i64).wrapping_add(rel as i64) as u32;
                            far_jmp_sb.push(tgt);
                            tc[pos + r..pos + r + 4].copy_from_slice(&FAR_BR_SENTINEL32.to_le_bytes());
                        }
                    }
                    RelKind::Jcc => {
                        // Keep intra-function Jcc (|rel32| < 32 KiB) verbatim in `.text`;
                        // sentinel-mask only far/cold-split Jcc (e.g. `.text.unlikely` jumps) as absolute targets.
                        if rel.saturating_abs() >= FAR_BR_THRESH || rel == FAR_BR_SENTINEL32 {
                            let tgt = (tx.addr as i64).wrapping_add((pos + step) as i64).wrapping_add(rel as i64) as u32;
                            far_jcc_sb.push(tgt);
                            tc[pos + r..pos + r + 4].copy_from_slice(&FAR_BR_SENTINEL32.to_le_bytes());
                        }
                    }
                }
            }
        }
        if abs32_lo < abs32_hi {
            for ao in [a1, a2].into_iter().flatten() {
                if pos + ao + 4 <= tx_sz {
                    let val = u32::from_le_bytes(tc[pos + ao..pos + ao + 4].try_into().unwrap());
                    let in_va = abs32_hi <= 0x1_0000_0000 && (val as u64) >= abs32_lo && (val as u64) < abs32_hi;
                    if in_va || val == ABS_SENTINEL32 {
                        abs_sb.push(val);
                        tc[pos + ao..pos + ao + 4].copy_from_slice(&ABS_SENTINEL32.to_le_bytes());
                    }
                }
            }
        }
        pos += step;
    }

    let mut ptr_sb: Vec<u64> = Vec::new();
    let (ro_off, ro_sz) = if let Some(ro) = ro_opt {
        let roff = ro.off as usize;
        let rsz = ro.size as usize;
        if va_lo < va_hi {
            let rc = &mut body[roff..roff + rsz];
            let mut i = 0usize;
            while i + 8 <= rsz {
                let v = u64::from_le_bytes(rc[i..i + 8].try_into().unwrap());
                if (v >= va_lo && v < va_hi) || v == ABS_SENTINEL64 {
                    ptr_sb.push(v);
                    rc[i..i + 8].copy_from_slice(&ABS_SENTINEL64.to_le_bytes());
                }
                i += 8;
            }
        }
        (ro.off, ro.size)
    } else {
        (0, 0)
    };

    // ECX4 sideband header (72 bytes):
    //   magic="ECX4"(4B), n_ckpts(4B), tx_addr(8B), tx_off(8B), tx_size(8B), ro_off(8B), ro_size(8B),
    //   n_call(4B), n_rip(4B), n_far_jmp(4B), n_far_jcc(4B), n_abs(4B), n_ptr(4B)
    // Followed by:
    //   hot_u32(call), hot_u32(rip), hot_u32(far_jmp), raw(far_jcc), hot_u32(abs), hot_u64(ptr), ckpts([u32; 6][n_ckpts])
    let n_ckpts = if ckpts.len() >= 2 && tx_sz <= u32::MAX as usize {
        ckpts.len() as u32
    } else {
        0u32
    };
    let mut sb = Vec::with_capacity(
        72 + (call_sb.len() + rip_sb.len()) * 2
            + (far_jmp_sb.len() + far_jcc_sb.len() + abs_sb.len()) * 4
            + ptr_sb.len() * 4
            + (n_ckpts as usize) * 24,
    );
    let use_v5 = far_jcc_sb.len() >= 512;
    sb.extend_from_slice(if use_v5 { MAGIC_X64_V5_SB } else { MAGIC_X64_V4_SB });
    sb.extend_from_slice(&n_ckpts.to_le_bytes());
    for v in [tx.addr, tx.off, tx.size, ro_off, ro_sz] {
        sb.extend_from_slice(&v.to_le_bytes());
    }
    for v in [
        call_sb.len() as u32,
        rip_sb.len() as u32,
        far_jmp_sb.len() as u32,
        far_jcc_sb.len() as u32,
        abs_sb.len() as u32,
        ptr_sb.len() as u32,
    ] {
        sb.extend_from_slice(&v.to_le_bytes());
    }
    encode_hot_u32_stream(&mut sb, &call_sb, 3);
    encode_hot_u32_stream(&mut sb, &rip_sb, 3);
    encode_hot_u32_stream(&mut sb, &far_jmp_sb, 3);
    if use_v5 {
        encode_hot_u32_stream(&mut sb, &far_jcc_sb, 6);
    } else {
        for v in far_jcc_sb { sb.extend_from_slice(&v.to_le_bytes()); }
    }
    encode_hot_u32_stream(&mut sb, &abs_sb, 3);
    encode_hot_u64_stream(&mut sb, &ptr_sb);
    if n_ckpts > 0 {
        for ck in &ckpts {
            for &v in ck {
                sb.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    Some(CanonicalElf {
        body,
        sideband: sb,
        tx_off,
        tx_size: tx_sz,
        ro_off: ro_off as usize,
        ro_size: ro_sz as usize,
        extra_cdc: Vec::new(),
        oifs_fn_spans: Vec::new(),
    })
}

fn canonicalize_arm64_in_place(mut body: Vec<u8>, va_lo: u64, va_hi: u64, tx: BinSec, ro_opt: Option<BinSec>) -> Option<CanonicalElf> {
    let tx_off = tx.off as usize;
    let tx_sz = tx.size as usize;
    let tc = &mut body[tx_off..tx_off + tx_sz];

    let mut bl_sb: Vec<u32> = Vec::with_capacity(tx_sz / 48);
    let mut far_b_sb: Vec<u32> = Vec::with_capacity(tx_sz / 256);
    let mut adrp_sb: Vec<u32> = Vec::with_capacity(tx_sz / 32);
    let mut lo12_sb: Vec<u16> = Vec::with_capacity(tx_sz / 32);

    let mut adrp_age = [0u8; 32];
    let n_ins = tx_sz / 4;
    for idx in 0..n_ins {
        let o = idx * 4;
        let ins = u32::from_le_bytes(tc[o..o + 4].try_into().unwrap());
        let pc = tx.addr.wrapping_add(o as u64);

        for a in &mut adrp_age {
            if *a > 0 { *a -= 1; }
        }

        if (ins & 0x7C00_0000) == 0x1400_0000 {
            let imm26_raw = ins & 0x03FF_FFFF;
            let imm26 = ((imm26_raw as i32) << 6) >> 6;
            if (ins & 0x8000_0000) != 0 {
                // BL (call): store absolute target word address (already 4B-aligned!)
                let tgt_word = ((pc >> 2) as i64).wrapping_add(imm26 as i64) as u32;
                bl_sb.push(tgt_word);
                let masked = ins & 0xFC00_0000;
                tc[o..o + 4].copy_from_slice(&masked.to_le_bytes());
            } else {
                // B (branch/tail-call): keep intra-function near branches (|imm26| < 32 KiB) verbatim in __text
                // (0 sideband bytes!); sentinel-mask only far/tail-call B as absolute target word!
                if imm26.saturating_abs() >= ARM64_FAR_B_THRESH || imm26_raw == ARM64_FAR_B_SENTINEL {
                    let tgt_word = ((pc >> 2) as i64).wrapping_add(imm26 as i64) as u32;
                    far_b_sb.push(tgt_word);
                    let masked = (ins & 0xFC00_0000) | ARM64_FAR_B_SENTINEL;
                    tc[o..o + 4].copy_from_slice(&masked.to_le_bytes());
                }
            }
        } else if let Some(rd) = arm64_adrp_rd(ins) {
            let immlo = (ins >> 29) & 3;
            let immhi = (ins >> 5) & 0x7FFFF;
            let imm21 = ((((immhi << 2) | immlo) as i32) << 11) >> 11;
            let tgt_page = ((pc >> 12) as i64).wrapping_add(imm21 as i64) as u32;
            adrp_sb.push(tgt_page);
            let masked = ins & 0x9F00_001F;
            tc[o..o + 4].copy_from_slice(&masked.to_le_bytes());
            if rd < 31 {
                adrp_age[rd as usize] = ARM64_V2_ADRP_WIN;
            }
        } else if let Some((rn, imm12)) = arm64_is_page_lo12(ins) {
            if rn < 31 && adrp_age[rn as usize] > 0 {
                lo12_sb.push(imm12);
                let masked = ins & !(0xFFF << 10);
                tc[o..o + 4].copy_from_slice(&masked.to_le_bytes());
                let is_simd = (ins & 0x0400_0000) != 0;
                let rd = (ins & 31) as u8;
                if !is_simd && rd == rn {
                    adrp_age[rn as usize] = 0;
                }
            }
        }
    }

    let mut ptr_sb: Vec<u64> = Vec::new();
    let (ro_off, ro_sz) = if let Some(ro) = ro_opt {
        let roff = ro.off as usize;
        let rsz = ro.size as usize;
        if va_lo < va_hi {
            let rc = &mut body[roff..roff + rsz];
            let mut i = 0usize;
            while i + 8 <= rsz {
                let v = u64::from_le_bytes(rc[i..i + 8].try_into().unwrap());
                if (v >= va_lo && v < va_hi) || v == ABS_SENTINEL64 {
                    ptr_sb.push(v);
                    rc[i..i + 8].copy_from_slice(&ABS_SENTINEL64.to_le_bytes());
                }
                i += 8;
            }
        }
        (ro.off, ro.size)
    } else {
        (0, 0)
    };

    // ECA3 sideband header (68 bytes):
    //   magic="ECA3"(4B), flags=0(4B), tx_addr(8B), tx_off(8B), tx_size(8B), ro_off(8B), ro_size(8B),
    //   n_bl(4B), n_far_b(4B), n_adrp(4B), n_lo12(4B), n_ptr(4B)
    // Followed by:
    //   hot_u32(bl), hot_u32(far_b), hot_u32(adrp), byte_planed_u16(lo12), hot_u64(ptr)
    let mut sb = Vec::with_capacity(
        68 + (bl_sb.len() + far_b_sb.len() + adrp_sb.len()) * 2 + lo12_sb.len() * 2 + ptr_sb.len() * 4,
    );
    sb.extend_from_slice(MAGIC_ARM64_V3_SB);
    sb.extend_from_slice(&0u32.to_le_bytes());
    for v in [tx.addr, tx.off, tx.size, ro_off, ro_sz] {
        sb.extend_from_slice(&v.to_le_bytes());
    }
    for v in [
        bl_sb.len() as u32,
        far_b_sb.len() as u32,
        adrp_sb.len() as u32,
        lo12_sb.len() as u32,
        ptr_sb.len() as u32,
    ] {
        sb.extend_from_slice(&v.to_le_bytes());
    }
    encode_hot_u32_stream(&mut sb, &bl_sb, 3);
    encode_hot_u32_stream(&mut sb, &far_b_sb, 3);
    encode_hot_u32_stream(&mut sb, &adrp_sb, 3);
    for &v in &lo12_sb { sb.push((v & 0xFF) as u8); }
    for &v in &lo12_sb { sb.push((v >> 8) as u8); }
    encode_hot_u64_stream(&mut sb, &ptr_sb);

    Some(CanonicalElf {
        body,
        sideband: sb,
        tx_off,
        tx_size: tx_sz,
        ro_off: ro_off as usize,
        ro_size: ro_sz as usize,
        extra_cdc: Vec::new(),
        oifs_fn_spans: Vec::new(),
    })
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

#[allow(clippy::too_many_arguments)]
fn reconstruct_x64_v3_range(
    seg: &mut [u8],
    base_pos: usize,
    tx_addr: u64,
    call_bytes: &[u8],
    rip_bytes: &[u8],
    jmp_bytes: &[u8],
    jcc_bytes: &[u8],
    abs_bytes: &[u8],
    ic_end: usize,
    irip_end: usize,
    ijmp_end: usize,
    ijcc_end: usize,
    ia_end: usize,
    mut ic: usize,
    mut irip: usize,
    mut ijmp: usize,
    mut ijcc: usize,
    mut ia: usize,
) -> Result<()> {
    let seg_len = seg.len();
    let mut pos = 0usize;
    while pos < seg_len {
        let (len, rof, a1, a2) = x64_inst_fields(&seg[pos..]);
        let step = len.max(1);
        let abs_pos = base_pos + pos;
        if let Some((r, kind)) = rof {
            if pos + r + 4 <= seg_len {
                match kind {
                    RelKind::Call => {
                        if ic >= ic_end { bail!("ECX3 call underrun"); }
                        let tgt = u32::from_le_bytes(call_bytes[ic * 4..ic * 4 + 4].try_into().unwrap());
                        ic += 1;
                        let rel = (tgt as i64).wrapping_sub((tx_addr as i64).wrapping_add((abs_pos + step) as i64)) as i32;
                        seg[pos + r..pos + r + 4].copy_from_slice(&rel.to_le_bytes());
                    }
                    RelKind::Rip => {
                        if irip >= irip_end { bail!("ECX3 rip underrun"); }
                        let tgt = u32::from_le_bytes(rip_bytes[irip * 4..irip * 4 + 4].try_into().unwrap());
                        irip += 1;
                        let rel = (tgt as i64).wrapping_sub((tx_addr as i64).wrapping_add((abs_pos + step) as i64)) as i32;
                        seg[pos + r..pos + r + 4].copy_from_slice(&rel.to_le_bytes());
                    }
                    RelKind::Jmp => {
                        let cur = i32::from_le_bytes(seg[pos + r..pos + r + 4].try_into().unwrap());
                        if cur == FAR_BR_SENTINEL32 {
                            if ijmp >= ijmp_end { bail!("ECX3 far_jmp underrun"); }
                            let tgt = u32::from_le_bytes(jmp_bytes[ijmp * 4..ijmp * 4 + 4].try_into().unwrap());
                            ijmp += 1;
                            let rel = (tgt as i64).wrapping_sub((tx_addr as i64).wrapping_add((abs_pos + step) as i64)) as i32;
                            seg[pos + r..pos + r + 4].copy_from_slice(&rel.to_le_bytes());
                        }
                    }
                    RelKind::Jcc => {
                        let cur = i32::from_le_bytes(seg[pos + r..pos + r + 4].try_into().unwrap());
                        if cur == FAR_BR_SENTINEL32 {
                            if ijcc >= ijcc_end { bail!("ECX3 far_jcc underrun"); }
                            let tgt = u32::from_le_bytes(jcc_bytes[ijcc * 4..ijcc * 4 + 4].try_into().unwrap());
                            ijcc += 1;
                            let rel = (tgt as i64).wrapping_sub((tx_addr as i64).wrapping_add((abs_pos + step) as i64)) as i32;
                            seg[pos + r..pos + r + 4].copy_from_slice(&rel.to_le_bytes());
                        }
                    }
                }
            }
        }
        for ao in [a1, a2].into_iter().flatten() {
            if pos + ao + 4 <= seg_len {
                let cur = u32::from_le_bytes(seg[pos + ao..pos + ao + 4].try_into().unwrap());
                if cur == ABS_SENTINEL32 {
                    if ia >= ia_end { bail!("ECX3 abs32 underrun"); }
                    seg[pos + ao..pos + ao + 4].copy_from_slice(&abs_bytes[ia * 4..ia * 4 + 4]);
                    ia += 1;
                }
            }
        }
        pos += step;
    }
    if ic != ic_end || irip != irip_end || ijmp != ijmp_end || ijcc != ijcc_end || ia != ia_end {
        bail!("ECX3 sideband count mismatch");
    }
    Ok(())
}

fn reconstruct_x64_v3(body: &mut [u8], sideband: &[u8]) -> Result<()> {
    if sideband.len() < 72 {
        bail!("truncated ECX3 sideband");
    }
    let u64_at = |o: usize| u64::from_le_bytes(sideband[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(sideband[o..o + 4].try_into().unwrap()) as usize;
    let n_ckpts = u32_at(4);
    let tx_addr = u64_at(8);
    let tx_off = u64_at(16) as usize;
    let tx_sz = u64_at(24) as usize;
    let ro_off = u64_at(32) as usize;
    let ro_sz = u64_at(40) as usize;
    let n_call = u32_at(48);
    let n_rip = u32_at(52);
    let n_jmp = u32_at(56);
    let n_jcc = u32_at(60);
    let n_abs = u32_at(64);
    let n_ptr = u32_at(68);

    let o_call = 72usize;
    let o_rip = o_call.checked_add(n_call.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?;
    let o_jmp = o_rip.checked_add(n_rip.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?;
    let o_jcc = o_jmp.checked_add(n_jmp.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?;
    let o_abs = o_jcc.checked_add(n_jcc.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?;
    let o_ptr = o_abs.checked_add(n_abs.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?;
    let o_ckpt = o_ptr.checked_add(n_ptr.checked_mul(8).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?;
    let expected_len = o_ckpt.checked_add(n_ckpts.checked_mul(24).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX3 overflow"))?;
    if sideband.len() != expected_len {
        bail!("ECX3 sideband length mismatch ({} != {expected_len})", sideband.len());
    }
    if tx_off.saturating_add(tx_sz) > body.len() || ro_off.saturating_add(ro_sz) > body.len() {
        bail!("ECX3 section bounds exceed canonical body");
    }

    let call_bytes = &sideband[o_call..o_rip];
    let rip_bytes = &sideband[o_rip..o_jmp];
    let jmp_bytes = &sideband[o_jmp..o_jcc];
    let jcc_bytes = &sideband[o_jcc..o_abs];
    let abs_bytes = &sideband[o_abs..o_ptr];
    let ptr_bytes = &sideband[o_ptr..o_ckpt];

    let tc = &mut body[tx_off..tx_off + tx_sz];
    if n_ckpts >= 2 {
        let mut cks: Vec<[usize; 6]> = Vec::with_capacity(n_ckpts + 1);
        for k in 0..n_ckpts {
            let co = o_ckpt + k * 24;
            cks.push([
                u32_at(co),
                u32_at(co + 4),
                u32_at(co + 8),
                u32_at(co + 12),
                u32_at(co + 16),
                u32_at(co + 20),
            ]);
        }
        cks.push([tx_sz, n_call, n_rip, n_jmp, n_jcc, n_abs]);
        if cks[0][0] != 0 {
            bail!("ECX3 invalid initial checkpoint");
        }
        // Split `tc` into disjoint mutable segments for zero-lock parallel reconstruction across all CPU cores!
        type X64ReconJob<'a> = (usize, &'a mut [u8], [usize; 6], [usize; 6]);
        let mut jobs: Vec<X64ReconJob<'_>> = Vec::with_capacity(n_ckpts);
        let mut rest = tc;
        let mut cur_off = 0usize;
        for w in cks.windows(2) {
            let s = w[0][0];
            let e = w[1][0];
            if s != cur_off || e < s || e > tx_sz {
                bail!("ECX3 non-monotonic checkpoints");
            }
            let (seg, tail) = rest.split_at_mut(e - s);
            rest = tail;
            cur_off = e;
            jobs.push((s, seg, w[0], w[1]));
        }
        jobs.into_par_iter().try_for_each(|(base_pos, seg, a, b)| {
            reconstruct_x64_v3_range(
                seg, base_pos, tx_addr, call_bytes, rip_bytes, jmp_bytes, jcc_bytes, abs_bytes,
                b[1], b[2], b[3], b[4], b[5], a[1], a[2], a[3], a[4], a[5],
            )
        })?;
    } else {
        reconstruct_x64_v3_range(
            tc, 0, tx_addr, call_bytes, rip_bytes, jmp_bytes, jcc_bytes, abs_bytes,
            n_call, n_rip, n_jmp, n_jcc, n_abs, 0, 0, 0, 0, 0,
        )?;
    }

    if n_ptr > 0 && ro_sz >= 8 {
        let rc = &mut body[ro_off..ro_off + ro_sz];
        let mut ip = 0usize;
        let mut i = 0usize;
        while i + 8 <= ro_sz {
            let cur = u64::from_le_bytes(rc[i..i + 8].try_into().unwrap());
            if cur == ABS_SENTINEL64 {
                if ip >= n_ptr { bail!("ECX3 ptr64 underrun"); }
                rc[i..i + 8].copy_from_slice(&ptr_bytes[ip * 8..ip * 8 + 8]);
                ip += 1;
            }
            i += 8;
        }
        if ip != n_ptr {
            bail!("ECX3 ptr64 count mismatch ({ip}/{n_ptr})");
        }
    }
    Ok(())
}

fn reconstruct_x64_v2(body: &mut [u8], sideband: &[u8]) -> Result<()> {
    if sideband.len() < 72 {
        bail!("truncated ECX2 sideband");
    }
    let u64_at = |o: usize| u64::from_le_bytes(sideband[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(sideband[o..o + 4].try_into().unwrap()) as usize;
    let tx_addr = u64_at(8);
    let tx_off = u64_at(16) as usize;
    let tx_sz = u64_at(24) as usize;
    let ro_off = u64_at(32) as usize;
    let ro_sz = u64_at(40) as usize;
    let n_call = u32_at(48);
    let n_rip = u32_at(52);
    let n_jmp = u32_at(56);
    let n_jcc = u32_at(60);
    let n_abs = u32_at(64);
    let n_ptr = u32_at(68);

    let o_call = 72usize;
    let o_rip = o_call.checked_add(n_call.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?;
    let o_jmp = o_rip.checked_add(n_rip.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?;
    let o_jcc = o_jmp.checked_add(n_jmp.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?;
    let o_abs = o_jcc.checked_add(n_jcc.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?;
    let o_ptr = o_abs.checked_add(n_abs.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?;
    let expected_len = o_ptr.checked_add(n_ptr.checked_mul(8).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECX2 overflow"))?;
    if sideband.len() != expected_len {
        bail!("ECX2 sideband length mismatch ({} != {expected_len})", sideband.len());
    }
    if tx_off.saturating_add(tx_sz) > body.len() || ro_off.saturating_add(ro_sz) > body.len() {
        bail!("ECX2 section bounds exceed canonical body");
    }

    let call_bytes = &sideband[o_call..o_rip];
    let rip_bytes = &sideband[o_rip..o_jmp];
    let jmp_planes = &sideband[o_jmp..o_jcc];
    let jcc_planes = &sideband[o_jcc..o_abs];
    let abs_bytes = &sideband[o_abs..o_ptr];
    let ptr_bytes = &sideband[o_ptr..expected_len];

    let tc = &mut body[tx_off..tx_off + tx_sz];
    let (mut ic, mut irip, mut ijmp, mut ijcc, mut ia) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut pos = 0usize;
    while pos < tx_sz {
        let (len, rof, a1, a2) = x64_inst_fields(&tc[pos..]);
        let step = len.max(1);
        if let Some((r, kind)) = rof {
            if pos + r + 4 <= tx_sz {
                let rel = match kind {
                    RelKind::Call => {
                        if ic >= n_call { bail!("ECX2 call underrun"); }
                        let tgt = u32::from_le_bytes(call_bytes[ic * 4..ic * 4 + 4].try_into().unwrap());
                        ic += 1;
                        (tgt as i64).wrapping_sub((tx_addr as i64).wrapping_add((pos + step) as i64)) as i32
                    }
                    RelKind::Rip => {
                        if irip >= n_rip { bail!("ECX2 rip underrun"); }
                        let tgt = u32::from_le_bytes(rip_bytes[irip * 4..irip * 4 + 4].try_into().unwrap());
                        irip += 1;
                        (tgt as i64).wrapping_sub((tx_addr as i64).wrapping_add((pos + step) as i64)) as i32
                    }
                    RelKind::Jmp => {
                        if ijmp >= n_jmp { bail!("ECX2 jmp underrun"); }
                        let v = read_zigzag_byte_plane(jmp_planes, n_jmp, ijmp);
                        ijmp += 1;
                        v
                    }
                    RelKind::Jcc => {
                        if ijcc >= n_jcc { bail!("ECX2 jcc underrun"); }
                        let v = read_zigzag_byte_plane(jcc_planes, n_jcc, ijcc);
                        ijcc += 1;
                        v
                    }
                };
                tc[pos + r..pos + r + 4].copy_from_slice(&rel.to_le_bytes());
            }
        }
        for ao in [a1, a2].into_iter().flatten() {
            if pos + ao + 4 <= tx_sz {
                let cur = u32::from_le_bytes(tc[pos + ao..pos + ao + 4].try_into().unwrap());
                if cur == ABS_SENTINEL32 {
                    if ia >= n_abs { bail!("ECX2 abs32 underrun"); }
                    tc[pos + ao..pos + ao + 4].copy_from_slice(&abs_bytes[ia * 4..ia * 4 + 4]);
                    ia += 1;
                }
            }
        }
        pos += step;
    }
    if ic != n_call || irip != n_rip || ijmp != n_jmp || ijcc != n_jcc || ia != n_abs {
        bail!("ECX2 sideband count mismatch");
    }

    if n_ptr > 0 && ro_sz >= 8 {
        let rc = &mut body[ro_off..ro_off + ro_sz];
        let mut ip = 0usize;
        let mut i = 0usize;
        while i + 8 <= ro_sz {
            let cur = u64::from_le_bytes(rc[i..i + 8].try_into().unwrap());
            if cur == ABS_SENTINEL64 {
                if ip >= n_ptr { bail!("ECX2 ptr64 underrun"); }
                rc[i..i + 8].copy_from_slice(&ptr_bytes[ip * 8..ip * 8 + 8]);
                ip += 1;
            }
            i += 8;
        }
        if ip != n_ptr {
            bail!("ECX2 ptr64 count mismatch ({ip}/{n_ptr})");
        }
    }
    Ok(())
}

fn reconstruct_x64(body: &mut [u8], sideband: &[u8]) -> Result<()> {
    let u64_at = |o: usize| u64::from_le_bytes(sideband[o..o + 8].try_into().unwrap());
    let tx_addr = u64_at(0);
    let tx_off = u64_at(8) as usize;
    let tx_sz = u64_at(16) as usize;
    let ro_off = u64_at(24) as usize;
    let ro_sz = u64_at(32) as usize;
    let nr = u64_at(40) as usize;
    let na = u64_at(48) as usize;
    let np = u64_at(56) as usize;

    let expected_len = 64usize
        .checked_add(nr.checked_mul(4).ok_or_else(|| anyhow::anyhow!("sideband overflow"))?)
        .and_then(|v| v.checked_add(na.checked_mul(4)?))
        .and_then(|v| v.checked_add(np.checked_mul(8)?))
        .ok_or_else(|| anyhow::anyhow!("sideband overflow"))?;
    if sideband.len() != expected_len {
        bail!("x86-64 sideband length mismatch ({} != {expected_len})", sideband.len());
    }
    if tx_off.saturating_add(tx_sz) > body.len() || ro_off.saturating_add(ro_sz) > body.len() {
        bail!("x86-64 section bounds exceed canonical body");
    }

    let rel_bytes = &sideband[64..64 + nr * 4];
    let abs_bytes = &sideband[64 + nr * 4..64 + nr * 4 + na * 4];
    let ptr_bytes = &sideband[64 + nr * 4 + na * 4..expected_len];

    let tc = &mut body[tx_off..tx_off + tx_sz];
    let mut ir = 0usize;
    let mut ia = 0usize;
    let mut pos = 0usize;
    while pos < tx_sz {
        let (len, rof, a1, a2) = x64_inst_fields(&tc[pos..]);
        let step = len.max(1);
        if let Some((r, _)) = rof {
            if pos + r + 4 <= tx_sz {
                if ir >= nr { bail!("x86-64 sideband rel32 underrun"); }
                let tgt = u32::from_le_bytes(rel_bytes[ir * 4..ir * 4 + 4].try_into().unwrap());
                ir += 1;
                let rel = (tgt as i64).wrapping_sub((tx_addr as i64).wrapping_add((pos + step) as i64)) as i32;
                tc[pos + r..pos + r + 4].copy_from_slice(&rel.to_le_bytes());
            }
        }
        for ao in [a1, a2].into_iter().flatten() {
            if pos + ao + 4 <= tx_sz {
                let cur = u32::from_le_bytes(tc[pos + ao..pos + ao + 4].try_into().unwrap());
                if cur == ABS_SENTINEL32 {
                    if ia >= na { bail!("x86-64 sideband abs32 underrun"); }
                    tc[pos + ao..pos + ao + 4].copy_from_slice(&abs_bytes[ia * 4..ia * 4 + 4]);
                    ia += 1;
                }
            }
        }
        pos += step;
    }
    if ir != nr || ia != na {
        bail!("x86-64 sideband count mismatch (rel {ir}/{nr}, abs {ia}/{na})");
    }

    if np > 0 && ro_sz >= 8 {
        let rc = &mut body[ro_off..ro_off + ro_sz];
        let mut ip = 0usize;
        let mut i = 0usize;
        while i + 8 <= ro_sz {
            let cur = u64::from_le_bytes(rc[i..i + 8].try_into().unwrap());
            if cur == ABS_SENTINEL64 {
                if ip >= np { bail!("x86-64 sideband ptr64 underrun"); }
                rc[i..i + 8].copy_from_slice(&ptr_bytes[ip * 8..ip * 8 + 8]);
                ip += 1;
            }
            i += 8;
        }
        if ip != np {
            bail!("x86-64 sideband ptr64 count mismatch ({ip}/{np})");
        }
    }
    Ok(())
}

fn reconstruct_arm64(body: &mut [u8], sideband: &[u8]) -> Result<()> {
    let u64_at = |o: usize| u64::from_le_bytes(sideband[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(sideband[o..o + 4].try_into().unwrap());
    let tx_addr = u64_at(8);
    let tx_off = u64_at(16) as usize;
    let tx_sz = u64_at(24) as usize;
    let ro_off = u64_at(32) as usize;
    let ro_sz = u64_at(40) as usize;
    let n_bl = u32_at(48) as usize;
    let n_adrp = u32_at(52) as usize;
    let n_lo12 = u32_at(56) as usize;
    let n_ptr = u32_at(60) as usize;

    let off_bl = 64usize;
    let off_adrp = off_bl.checked_add(n_bl.checked_mul(4).ok_or_else(|| anyhow::anyhow!("overflow"))?).ok_or_else(|| anyhow::anyhow!("overflow"))?;
    let off_lo12 = off_adrp.checked_add(n_adrp.checked_mul(4).ok_or_else(|| anyhow::anyhow!("overflow"))?).ok_or_else(|| anyhow::anyhow!("overflow"))?;
    let off_ptr = off_lo12.checked_add(n_lo12.checked_mul(2).ok_or_else(|| anyhow::anyhow!("overflow"))?).ok_or_else(|| anyhow::anyhow!("overflow"))?;
    let expected = off_ptr.checked_add(n_ptr.checked_mul(8).ok_or_else(|| anyhow::anyhow!("overflow"))?).ok_or_else(|| anyhow::anyhow!("overflow"))?;
    if sideband.len() != expected {
        bail!("ARM64 sideband length mismatch ({} != {expected})", sideband.len());
    }
    if tx_off.saturating_add(tx_sz) > body.len() || ro_off.saturating_add(ro_sz) > body.len() {
        bail!("ARM64 section bounds exceed canonical body");
    }

    let bl_b = &sideband[off_bl..off_adrp];
    let adrp_b = &sideband[off_adrp..off_lo12];
    let lo12_b = &sideband[off_lo12..off_ptr];
    let ptr_b = &sideband[off_ptr..expected];

    let tc = &mut body[tx_off..tx_off + tx_sz];
    let mut ibl = 0usize;
    let mut iad = 0usize;
    let mut ilo = 0usize;
    let mut adrp_age = [0u8; 32];
    let n_ins = tx_sz / 4;

    for idx in 0..n_ins {
        let o = idx * 4;
        let ins = u32::from_le_bytes(tc[o..o + 4].try_into().unwrap());
        let pc = tx_addr.wrapping_add(o as u64);

        for a in &mut adrp_age {
            if *a > 0 { *a -= 1; }
        }

        if (ins & 0x7C00_0000) == 0x1400_0000 {
            if ibl >= n_bl { bail!("ARM64 bl sideband underrun"); }
            let tgt_word = u32::from_le_bytes(bl_b[ibl * 4..ibl * 4 + 4].try_into().unwrap());
            ibl += 1;
            let imm26 = ((tgt_word as i64).wrapping_sub((pc >> 2) as i64) as u32) & 0x03FF_FFFF;
            let orig = (ins & 0xFC00_0000) | imm26;
            tc[o..o + 4].copy_from_slice(&orig.to_le_bytes());
        } else if let Some(rd) = arm64_adrp_rd(ins) {
            if iad >= n_adrp { bail!("ARM64 adrp sideband underrun"); }
            let tgt_page = u32::from_le_bytes(adrp_b[iad * 4..iad * 4 + 4].try_into().unwrap());
            iad += 1;
            let imm21 = ((tgt_page as i64).wrapping_sub((pc >> 12) as i64) as u32) & 0x001F_FFFF;
            let immlo = (imm21 & 3) << 29;
            let immhi = ((imm21 >> 2) & 0x7FFFF) << 5;
            let orig = (ins & 0x9F00_001F) | immlo | immhi;
            tc[o..o + 4].copy_from_slice(&orig.to_le_bytes());
            if rd < 31 {
                adrp_age[rd as usize] = 16;
            }
        } else if let Some((rn, _)) = arm64_is_page_lo12(ins) {
            if rn < 31 && adrp_age[rn as usize] > 0 {
                if ilo >= n_lo12 { bail!("ARM64 lo12 sideband underrun"); }
                let imm12 = u16::from_le_bytes(lo12_b[ilo * 2..ilo * 2 + 2].try_into().unwrap()) as u32;
                ilo += 1;
                let orig = (ins & !(0xFFF << 10)) | ((imm12 & 0xFFF) << 10);
                tc[o..o + 4].copy_from_slice(&orig.to_le_bytes());
                let rd = (ins & 31) as u8;
                if rd == rn {
                    adrp_age[rn as usize] = 0;
                }
            }
        }
    }
    if ibl != n_bl || iad != n_adrp || ilo != n_lo12 {
        bail!("ARM64 sideband count mismatch (bl {ibl}/{n_bl}, adrp {iad}/{n_adrp}, lo12 {ilo}/{n_lo12})");
    }

    if n_ptr > 0 && ro_sz >= 8 {
        let rc = &mut body[ro_off..ro_off + ro_sz];
        let mut ip = 0usize;
        let mut i = 0usize;
        while i + 8 <= ro_sz {
            let cur = u64::from_le_bytes(rc[i..i + 8].try_into().unwrap());
            if cur == ABS_SENTINEL64 {
                if ip >= n_ptr { bail!("ARM64 ptr64 sideband underrun"); }
                rc[i..i + 8].copy_from_slice(&ptr_b[ip * 8..ip * 8 + 8]);
                ip += 1;
            }
            i += 8;
        }
        if ip != n_ptr {
            bail!("ARM64 ptr64 count mismatch ({ip}/{n_ptr})");
        }
    }
    Ok(())
}

fn reconstruct_arm64_v2(body: &mut [u8], sideband: &[u8]) -> Result<()> {
    if sideband.len() < 68 {
        bail!("truncated ECA2 sideband");
    }
    let u64_at = |o: usize| u64::from_le_bytes(sideband[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(sideband[o..o + 4].try_into().unwrap()) as usize;
    let tx_addr = u64_at(8);
    let tx_off = u64_at(16) as usize;
    let tx_sz = u64_at(24) as usize;
    let ro_off = u64_at(32) as usize;
    let ro_sz = u64_at(40) as usize;
    let n_bl = u32_at(48);
    let n_b = u32_at(52);
    let n_adrp = u32_at(56);
    let n_lo12 = u32_at(60);
    let n_ptr = u32_at(64);

    let off_bl = 68usize;
    let off_b = off_bl.checked_add(n_bl.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECA2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECA2 overflow"))?;
    let off_adrp = off_b.checked_add(n_b.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECA2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECA2 overflow"))?;
    let off_lo12 = off_adrp.checked_add(n_adrp.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECA2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECA2 overflow"))?;
    let off_ptr = off_lo12.checked_add(n_lo12.checked_mul(2).ok_or_else(|| anyhow::anyhow!("ECA2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECA2 overflow"))?;
    let expected = off_ptr.checked_add(n_ptr.checked_mul(8).ok_or_else(|| anyhow::anyhow!("ECA2 overflow"))?).ok_or_else(|| anyhow::anyhow!("ECA2 overflow"))?;
    if sideband.len() != expected {
        bail!("ECA2 sideband length mismatch ({} != {expected})", sideband.len());
    }
    if tx_off.saturating_add(tx_sz) > body.len() || ro_off.saturating_add(ro_sz) > body.len() {
        bail!("ECA2 section bounds exceed canonical body");
    }

    let bl_b = &sideband[off_bl..off_b];
    let b_planes = &sideband[off_b..off_adrp];
    let adrp_b = &sideband[off_adrp..off_lo12];
    let lo12_b = &sideband[off_lo12..off_ptr];
    let ptr_b = &sideband[off_ptr..expected];

    let tc = &mut body[tx_off..tx_off + tx_sz];
    let (mut ibl, mut ib, mut iad, mut ilo) = (0usize, 0usize, 0usize, 0usize);
    let mut adrp_age = [0u8; 32];
    let n_ins = tx_sz / 4;

    for idx in 0..n_ins {
        let o = idx * 4;
        let ins = u32::from_le_bytes(tc[o..o + 4].try_into().unwrap());
        let pc = tx_addr.wrapping_add(o as u64);

        for a in &mut adrp_age {
            if *a > 0 { *a -= 1; }
        }

        if (ins & 0x7C00_0000) == 0x1400_0000 {
            let imm26 = if (ins & 0x8000_0000) != 0 {
                if ibl >= n_bl { bail!("ECA2 bl sideband underrun"); }
                let tgt_word = u32::from_le_bytes(bl_b[ibl * 4..ibl * 4 + 4].try_into().unwrap());
                ibl += 1;
                ((tgt_word as i64).wrapping_sub((pc >> 2) as i64) as u32) & 0x03FF_FFFF
            } else {
                if ib >= n_b { bail!("ECA2 b sideband underrun"); }
                let rel = read_zigzag_byte_plane(b_planes, n_b, ib);
                ib += 1;
                (rel as u32) & 0x03FF_FFFF
            };
            let orig = (ins & 0xFC00_0000) | imm26;
            tc[o..o + 4].copy_from_slice(&orig.to_le_bytes());
        } else if let Some(rd) = arm64_adrp_rd(ins) {
            if iad >= n_adrp { bail!("ECA2 adrp sideband underrun"); }
            let tgt_page = u32::from_le_bytes(adrp_b[iad * 4..iad * 4 + 4].try_into().unwrap());
            iad += 1;
            let imm21 = ((tgt_page as i64).wrapping_sub((pc >> 12) as i64) as u32) & 0x001F_FFFF;
            let immlo = (imm21 & 3) << 29;
            let immhi = ((imm21 >> 2) & 0x7FFFF) << 5;
            let orig = (ins & 0x9F00_001F) | immlo | immhi;
            tc[o..o + 4].copy_from_slice(&orig.to_le_bytes());
            if rd < 31 {
                adrp_age[rd as usize] = ARM64_V2_ADRP_WIN;
            }
        } else if let Some((rn, _)) = arm64_is_page_lo12(ins) {
            if rn < 31 && adrp_age[rn as usize] > 0 {
                if ilo >= n_lo12 { bail!("ECA2 lo12 sideband underrun"); }
                let imm12 = u16::from_le_bytes(lo12_b[ilo * 2..ilo * 2 + 2].try_into().unwrap()) as u32;
                ilo += 1;
                let orig = (ins & !(0xFFF << 10)) | ((imm12 & 0xFFF) << 10);
                tc[o..o + 4].copy_from_slice(&orig.to_le_bytes());
                let is_simd = (ins & 0x0400_0000) != 0;
                let rd = (ins & 31) as u8;
                if !is_simd && rd == rn {
                    adrp_age[rn as usize] = 0;
                }
            }
        }
    }
    if ibl != n_bl || ib != n_b || iad != n_adrp || ilo != n_lo12 {
        bail!("ECA2 sideband count mismatch (bl {ibl}/{n_bl}, b {ib}/{n_b}, adrp {iad}/{n_adrp}, lo12 {ilo}/{n_lo12})");
    }

    if n_ptr > 0 && ro_sz >= 8 {
        let rc = &mut body[ro_off..ro_off + ro_sz];
        let mut ip = 0usize;
        let mut i = 0usize;
        while i + 8 <= ro_sz {
            let cur = u64::from_le_bytes(rc[i..i + 8].try_into().unwrap());
            if cur == ABS_SENTINEL64 {
                if ip >= n_ptr { bail!("ECA2 ptr64 sideband underrun"); }
                rc[i..i + 8].copy_from_slice(&ptr_b[ip * 8..ip * 8 + 8]);
                ip += 1;
            }
            i += 8;
        }
        if ip != n_ptr {
            bail!("ECA2 ptr64 count mismatch ({ip}/{n_ptr})");
        }
    }
    Ok(())
}

fn reconstruct_x64_v4(body: &mut [u8], sideband: &[u8], hot_jcc: bool) -> Result<()> {
    if sideband.len() < 72 {
        bail!("truncated ECX4/5 sideband");
    }
    let u64_at = |o: usize| u64::from_le_bytes(sideband[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(sideband[o..o + 4].try_into().unwrap()) as usize;
    let n_ckpts = u32_at(4);
    let tx_addr = u64_at(8);
    let tx_off = u64_at(16) as usize;
    let tx_sz = u64_at(24) as usize;
    let ro_off = u64_at(32) as usize;
    let ro_sz = u64_at(40) as usize;
    let n_call = u32_at(48);
    let n_rip = u32_at(52);
    let n_jmp = u32_at(56);
    let n_jcc = u32_at(60);
    let n_abs = u32_at(64);
    let n_ptr = u32_at(68);
    if tx_off.saturating_add(tx_sz) > body.len() || ro_off.saturating_add(ro_sz) > body.len() {
        bail!("ECX4/5 section bounds exceed canonical body");
    }

    let mut pos = 72usize;
    let call_v = decode_hot_u32_stream(sideband, &mut pos, n_call)?;
    let rip_v = decode_hot_u32_stream(sideband, &mut pos, n_rip)?;
    let jmp_v = decode_hot_u32_stream(sideband, &mut pos, n_jmp)?;
    let jcc_owned: Vec<u8>;
    let jcc_bytes: &[u8] = if hot_jcc {
        let jcc_v = decode_hot_u32_stream(sideband, &mut pos, n_jcc)?;
        let mut b = Vec::with_capacity(jcc_v.len() * 4);
        for &x in &jcc_v { b.extend_from_slice(&x.to_le_bytes()); }
        jcc_owned = b;
        &jcc_owned
    } else {
        let jcc_len = n_jcc.checked_mul(4).ok_or_else(|| anyhow::anyhow!("ECX4 jcc overflow"))?;
        if pos + jcc_len > sideband.len() {
            bail!("ECX4 truncated far_jcc");
        }
        let sl = &sideband[pos..pos + jcc_len];
        pos += jcc_len;
        sl
    };
    let abs_v = decode_hot_u32_stream(sideband, &mut pos, n_abs)?;
    let ptr_v = decode_hot_u64_stream(sideband, &mut pos, n_ptr)?;
    let ckpt_len = n_ckpts.checked_mul(24).ok_or_else(|| anyhow::anyhow!("ECX4 ckpt overflow"))?;
    if pos + ckpt_len != sideband.len() {
        bail!("ECX4 sideband length mismatch ({} != {})", pos + ckpt_len, sideband.len());
    }
    let o_ckpt = pos;

    // Convert decoded u32 arrays to flat LE bytes once so we reuse the fast parallel `reconstruct_x64_v3_range`!
    let to_le = |v: &[u32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v { b.extend_from_slice(&x.to_le_bytes()); }
        b
    };
    let call_bytes = to_le(&call_v);
    let rip_bytes = to_le(&rip_v);
    let jmp_bytes = to_le(&jmp_v);
    let abs_bytes = to_le(&abs_v);

    let tc = &mut body[tx_off..tx_off + tx_sz];
    if n_ckpts >= 2 {
        let mut cks: Vec<[usize; 6]> = Vec::with_capacity(n_ckpts + 1);
        for k in 0..n_ckpts {
            let co = o_ckpt + k * 24;
            cks.push([
                u32_at(co), u32_at(co + 4), u32_at(co + 8),
                u32_at(co + 12), u32_at(co + 16), u32_at(co + 20),
            ]);
        }
        cks.push([tx_sz, n_call, n_rip, n_jmp, n_jcc, n_abs]);
        if cks[0][0] != 0 {
            bail!("ECX4 invalid initial checkpoint");
        }
        type X64ReconJob<'a> = (usize, &'a mut [u8], [usize; 6], [usize; 6]);
        let mut jobs: Vec<X64ReconJob<'_>> = Vec::with_capacity(n_ckpts);
        let mut rest = tc;
        let mut cur_off = 0usize;
        for w in cks.windows(2) {
            let s = w[0][0];
            let e = w[1][0];
            if s != cur_off || e < s || e > tx_sz {
                bail!("ECX4 non-monotonic checkpoints");
            }
            let (seg, tail) = rest.split_at_mut(e - s);
            rest = tail;
            cur_off = e;
            jobs.push((s, seg, w[0], w[1]));
        }
        jobs.into_par_iter().try_for_each(|(base_pos, seg, a, b)| {
            reconstruct_x64_v3_range(
                seg, base_pos, tx_addr, &call_bytes, &rip_bytes, &jmp_bytes, jcc_bytes, &abs_bytes,
                b[1], b[2], b[3], b[4], b[5], a[1], a[2], a[3], a[4], a[5],
            )
        })?;
    } else {
        reconstruct_x64_v3_range(
            tc, 0, tx_addr, &call_bytes, &rip_bytes, &jmp_bytes, jcc_bytes, &abs_bytes,
            n_call, n_rip, n_jmp, n_jcc, n_abs, 0, 0, 0, 0, 0,
        )?;
    }

    if n_ptr > 0 && ro_sz >= 8 {
        let rc = &mut body[ro_off..ro_off + ro_sz];
        let mut ip = 0usize;
        let mut i = 0usize;
        while i + 8 <= ro_sz {
            let cur = u64::from_le_bytes(rc[i..i + 8].try_into().unwrap());
            if cur == ABS_SENTINEL64 {
                if ip >= n_ptr { bail!("ECX4 ptr64 underrun"); }
                rc[i..i + 8].copy_from_slice(&ptr_v[ip].to_le_bytes());
                ip += 1;
            }
            i += 8;
        }
        if ip != n_ptr {
            bail!("ECX4 ptr64 count mismatch ({ip}/{n_ptr})");
        }
    }
    Ok(())
}

fn reconstruct_arm64_v3(body: &mut [u8], sideband: &[u8]) -> Result<()> {
    if sideband.len() < 68 {
        bail!("truncated ECA3 sideband");
    }
    let u64_at = |o: usize| u64::from_le_bytes(sideband[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(sideband[o..o + 4].try_into().unwrap()) as usize;
    let tx_addr = u64_at(8);
    let tx_off = u64_at(16) as usize;
    let tx_sz = u64_at(24) as usize;
    let ro_off = u64_at(32) as usize;
    let ro_sz = u64_at(40) as usize;
    let n_bl = u32_at(48);
    let n_far_b = u32_at(52);
    let n_adrp = u32_at(56);
    let n_lo12 = u32_at(60);
    let n_ptr = u32_at(64);
    if tx_off.saturating_add(tx_sz) > body.len() || ro_off.saturating_add(ro_sz) > body.len() {
        bail!("ECA3 section bounds exceed canonical body");
    }

    let mut pos = 68usize;
    let bl_v = decode_hot_u32_stream(sideband, &mut pos, n_bl)?;
    let far_b_v = decode_hot_u32_stream(sideband, &mut pos, n_far_b)?;
    let adrp_v = decode_hot_u32_stream(sideband, &mut pos, n_adrp)?;
    let lo12_len = n_lo12.checked_mul(2).ok_or_else(|| anyhow::anyhow!("ECA3 lo12 overflow"))?;
    if pos + lo12_len > sideband.len() {
        bail!("ECA3 truncated lo12");
    }
    let lo12_b0 = &sideband[pos..pos + n_lo12];
    let lo12_b1 = &sideband[pos + n_lo12..pos + lo12_len];
    pos += lo12_len;
    let ptr_v = decode_hot_u64_stream(sideband, &mut pos, n_ptr)?;
    if pos != sideband.len() {
        bail!("ECA3 sideband length mismatch ({pos} != {})", sideband.len());
    }

    let tc = &mut body[tx_off..tx_off + tx_sz];
    let (mut ibl, mut ifb, mut iad, mut ilo) = (0usize, 0usize, 0usize, 0usize);
    let mut adrp_age = [0u8; 32];
    let n_ins = tx_sz / 4;

    for idx in 0..n_ins {
        let o = idx * 4;
        let ins = u32::from_le_bytes(tc[o..o + 4].try_into().unwrap());
        let pc = tx_addr.wrapping_add(o as u64);

        for a in &mut adrp_age {
            if *a > 0 { *a -= 1; }
        }

        if (ins & 0x7C00_0000) == 0x1400_0000 {
            if (ins & 0x8000_0000) != 0 {
                if ibl >= n_bl { bail!("ECA3 bl sideband underrun"); }
                let tgt_word = bl_v[ibl];
                ibl += 1;
                let imm26 = ((tgt_word as i64).wrapping_sub((pc >> 2) as i64) as u32) & 0x03FF_FFFF;
                let orig = (ins & 0xFC00_0000) | imm26;
                tc[o..o + 4].copy_from_slice(&orig.to_le_bytes());
            } else if (ins & 0x03FF_FFFF) == ARM64_FAR_B_SENTINEL {
                if ifb >= n_far_b { bail!("ECA3 far_b sideband underrun"); }
                let tgt_word = far_b_v[ifb];
                ifb += 1;
                let imm26 = ((tgt_word as i64).wrapping_sub((pc >> 2) as i64) as u32) & 0x03FF_FFFF;
                let orig = (ins & 0xFC00_0000) | imm26;
                tc[o..o + 4].copy_from_slice(&orig.to_le_bytes());
            }
        } else if let Some(rd) = arm64_adrp_rd(ins) {
            if iad >= n_adrp { bail!("ECA3 adrp sideband underrun"); }
            let tgt_page = adrp_v[iad];
            iad += 1;
            let imm21 = ((tgt_page as i64).wrapping_sub((pc >> 12) as i64) as u32) & 0x001F_FFFF;
            let immlo = (imm21 & 3) << 29;
            let immhi = ((imm21 >> 2) & 0x7FFFF) << 5;
            let orig = (ins & 0x9F00_001F) | immlo | immhi;
            tc[o..o + 4].copy_from_slice(&orig.to_le_bytes());
            if rd < 31 {
                adrp_age[rd as usize] = ARM64_V2_ADRP_WIN;
            }
        } else if let Some((rn, _)) = arm64_is_page_lo12(ins) {
            if rn < 31 && adrp_age[rn as usize] > 0 {
                if ilo >= n_lo12 { bail!("ECA3 lo12 sideband underrun"); }
                let imm12 = u16::from_le_bytes([lo12_b0[ilo], lo12_b1[ilo]]) as u32;
                ilo += 1;
                let orig = (ins & !(0xFFF << 10)) | ((imm12 & 0xFFF) << 10);
                tc[o..o + 4].copy_from_slice(&orig.to_le_bytes());
                let is_simd = (ins & 0x0400_0000) != 0;
                let rd = (ins & 31) as u8;
                if !is_simd && rd == rn {
                    adrp_age[rn as usize] = 0;
                }
            }
        }
    }
    if ibl != n_bl || ifb != n_far_b || iad != n_adrp || ilo != n_lo12 {
        bail!("ECA3 sideband count mismatch (bl {ibl}/{n_bl}, far_b {ifb}/{n_far_b}, adrp {iad}/{n_adrp}, lo12 {ilo}/{n_lo12})");
    }

    if n_ptr > 0 && ro_sz >= 8 {
        let rc = &mut body[ro_off..ro_off + ro_sz];
        let mut ip = 0usize;
        let mut i = 0usize;
        while i + 8 <= ro_sz {
            let cur = u64::from_le_bytes(rc[i..i + 8].try_into().unwrap());
            if cur == ABS_SENTINEL64 {
                if ip >= n_ptr { bail!("ECA3 ptr64 sideband underrun"); }
                rc[i..i + 8].copy_from_slice(&ptr_v[ip].to_le_bytes());
                ip += 1;
            }
            i += 8;
        }
        if ip != n_ptr {
            bail!("ECA3 ptr64 count mismatch ({ip}/{n_ptr})");
        }
    }
    Ok(())
}
