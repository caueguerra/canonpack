//! Executable container parsers for ELF64 (x86-64/ARM64), Mach-O 64-bit ARM64, and Windows PE32+.

use super::*;

pub(super) fn parse_elf64(data: &[u8]) -> Option<ParsedBin> {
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

pub(super) fn parse_macho_arm64(data: &[u8]) -> Option<ParsedBin> {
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
pub(super) fn parse_pe64(data: &[u8]) -> Option<ParsedBin> {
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

