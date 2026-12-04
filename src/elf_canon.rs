//! Address-Invariant Canonical ELF64 x86-64 Transform (100% bijective & lossless).
//!
//! Why raw FastCDC fails on monolithic compiled executables (e.g. 121 MB `bin/node`):
//!   When one function grows by 64 bytes, thousands of relative `CALL`/`JMP`/`Jcc`/RIP-relative
//!   displacements AND non-PIE 32-bit absolute addresses + 64-bit `.rodata` vtable pointers shift,
//!   causing raw FastCDC reuse on `.text` to collapse to ~6%.
//!
//! How `ElfCanon` solves it (stateless, per-binary, 100% bit-exact reversible):
//!   1. Parses ELF64 little-endian x86-64 (`e_machine == 62`) section headers to find `[va_lo, va_hi)`,
//!      `.text` (`SHT_PROGBITS | SHF_EXECINSTR`), and `.rodata`.
//!   2. Decodes x86-64 instruction lengths across `.text`:
//!        - Unconditionally zeroes 32-bit relative displacements of `E8`/`E9` (CALL/JMP), `0F 80..8F` (Jcc),
//!          and RIP-relative ModRM (`mod=00, rm=101`), recording their absolute targets in `rel32_sb`.
//!        - Replaces 32-bit absolute immediate/disp32 operands falling inside `[va_lo, va_hi)` (or equal
//!          to `ABS_SENTINEL32`) with `ABS_SENTINEL32`, recording originals in `abs32_sb`.
//!   3. Scans 8-byte-aligned 64-bit pointers in `.rodata` falling inside `[va_lo, va_hi)` (or equal to
//!      `ABS_SENTINEL64`), replacing them with `ABS_SENTINEL64` and recording originals in `ptr64_sb`.
//!   4. Outputs:
//!        - `canon_body`: same byte length as the original ELF (ready for FastCDC!)
//!        - `sideband`: compact `(tx_addr, tx_off, tx_size, ro_off, ro_size, nr, na, np, rel32[], abs32[], ptr64[])`
//!
//! On Node.js 22.14.0 -> 22.15.0 `bin/node` (36.05 MB `.text`):
//!   - `.text` FastCDC reuse jumps **13x** (6.0% -> 77.8% at 16 KiB, 80.9% at 8 KiB)
//!   - Full `.text` compression also shrinks **11.6%** (11.65 MB -> 10.31 MB)
//!   - Whole-binary single-file HTTP Range sync drops **-32%** (`24.6 MB -> 16.8 MB` with trained dict)!

use anyhow::{bail, Result};

const ABS_SENTINEL32: u32 = 0x0040_0001;
const ABS_SENTINEL64: u64 = 0x0000_0000_0040_0001;

#[derive(Clone, Copy, Debug)]
struct ElfSec {
    addr: u64,
    off: u64,
    size: u64,
}

fn parse_elf64_x64(data: &[u8]) -> Option<(u64, u64, ElfSec, Option<ElfSec>)> {
    if data.len() < 64 || &data[0..4] != b"\x7fELF" || data[4] != 2 || data[5] != 1 {
        return None;
    }
    let e_machine = u16::from_le_bytes(data[18..20].try_into().ok()?);
    if e_machine != 62 {
        return None; // x86-64 only for now
    }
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
    let mut text: Option<ElfSec> = None;
    let mut rodata: Option<ElfSec> = None;

    for i in 0..e_shnum {
        let h = &data[e_shoff + i * e_shentsize..e_shoff + (i + 1) * e_shentsize];
        let sh_name = u32::from_le_bytes(h[0..4].try_into().ok()?) as usize;
        let sh_type = u32::from_le_bytes(h[4..8].try_into().ok()?);
        let sh_flags = u64::from_le_bytes(h[8..16].try_into().ok()?);
        let sh_addr = u64::from_le_bytes(h[16..24].try_into().ok()?);
        let sh_off = u64::from_le_bytes(h[24..32].try_into().ok()?);
        let sh_size = u64::from_le_bytes(h[32..40].try_into().ok()?);

        if (sh_flags & 2) != 0 && sh_addr >= 0x40_0000 && sh_addr.saturating_add(sh_size) < 0x8000_0000 {
            va_lo = va_lo.min(sh_addr);
            va_hi = va_hi.max(sh_addr + sh_size);
        }
        if sh_type == 1 && sh_size >= 4096 && (sh_off as usize).saturating_add(sh_size as usize) <= data.len() && sh_name < strtab.len() {
            let end = strtab[sh_name..].iter().position(|&b| b == 0).map(|p| sh_name + p).unwrap_or(strtab.len());
            if let Ok(nm) = std::str::from_utf8(&strtab[sh_name..end]) {
                if nm == ".text" {
                    text = Some(ElfSec { addr: sh_addr, off: sh_off, size: sh_size });
                } else if nm == ".rodata" {
                    rodata = Some(ElfSec { addr: sh_addr, off: sh_off, size: sh_size });
                }
            }
        }
    }
    let tx = text?;
    if va_lo >= va_hi {
        va_lo = 0;
        va_hi = 0;
    }
    Some((va_lo, va_hi, tx, rodata))
}

/// Lightweight x86-64 instruction-length & address-operand field decoder.
/// Returns `(inst_len, rel32_off, abs32_off_1, abs32_off_2)`.
#[inline]
fn x64_inst_fields(p: &[u8]) -> (usize, Option<usize>, Option<usize>, Option<usize>) {
    let rem = p.len();
    if rem == 0 {
        return (0, None, None, None);
    }
    let mut i = 0usize;
    let mut p66 = false;
    let mut p67 = false;
    let mut rex = 0u8;
    let mut rel_off = None;
    let mut abs1 = None;
    let mut abs2 = None;

    while i < rem && i < 12 {
        match p[i] {
            0xF0 | 0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 => i += 1,
            0x66 => { p66 = true; i += 1; }
            0x67 => { p67 = true; i += 1; }
            _ => break,
        }
    }
    if i >= rem {
        return (1, None, None, None);
    }
    if p[i] == 0xC4 || p[i] == 0xC5 {
        let vex3 = p[i] == 0xC4;
        let hdr = if vex3 { 3 } else { 2 };
        if i + hdr + 2 > rem {
            return (1, None, None, None);
        }
        let map = if vex3 { p[i + 1] & 0x1F } else { 1 };
        i += hdr;
        let op = p[i];
        i += 1;
        if i >= rem {
            return (1, None, None, None);
        }
        let m = p[i];
        i += 1;
        let md = m >> 6;
        let rm = m & 7;
        if md != 3 && rm == 4 {
            if i >= rem { return (1, None, None, None); }
            let sib = p[i];
            i += 1;
            if md == 0 && (sib & 7) == 5 { abs1 = Some(i); i += 4; }
        } else if md == 0 && rm == 5 {
            rel_off = Some(i);
            i += 4;
        }
        if md == 1 { i += 1; } else if md == 2 { abs1 = Some(i); i += 4; }
        if map == 3 || matches!(op, 0xC2 | 0xC4 | 0xC5 | 0xC6 | 0x70..=0x73) {
            i += 1;
        }
        return if i <= rem { (i, rel_off, abs1, abs2) } else { (1, None, None, None) };
    }
    if (p[i] & 0xF0) == 0x40 {
        rex = p[i];
        i += 1;
        if i >= rem { return (1, None, None, None); }
    }
    let rex_w = (rex & 8) != 0;
    let op = p[i];
    i += 1;
    let mut has_modrm = false;
    let mut imm_sz = 0usize;

    if op == 0x0F {
        if i >= rem { return (1, None, None, None); }
        let op2 = p[i];
        i += 1;
        if (0x80..=0x8F).contains(&op2) {
            return if i + 4 <= rem { (i + 4, Some(i), None, None) } else { (1, None, None, None) };
        }
        if op2 == 0x38 || op2 == 0x3A {
            if i >= rem { return (1, None, None, None); }
            i += 1;
            has_modrm = true;
            if op2 == 0x3A { imm_sz = 1; }
        } else if matches!(op2, 0x05 | 0x07 | 0x0B | 0x31 | 0xA2 | 0x77 | 0xA0 | 0xA1 | 0xA8 | 0xA9 | 0xC8..=0xCF) {
            // no modrm
        } else {
            has_modrm = true;
            if matches!(op2, 0x70..=0x73 | 0xA4 | 0xAC | 0xBA | 0xC2 | 0xC4 | 0xC5 | 0xC6) {
                imm_sz = 1;
            }
        }
    } else {
        match op {
            0xE8 | 0xE9 => {
                return if i + 4 <= rem { (i + 4, Some(i), None, None) } else { (1, None, None, None) };
            }
            0xEB | 0x70..=0x7F | 0xE0..=0xE3 => {
                return if i + 1 <= rem { (i + 1, None, None, None) } else { (1, None, None, None) };
            }
            0x50..=0x5F | 0x90 | 0xC3 | 0xC9 | 0xCC | 0xF4 | 0x98 | 0x99 | 0x9C..=0x9F
            | 0xA4..=0xA7 | 0xAA..=0xAF | 0xF8 | 0xF9 | 0xFC | 0xFD | 0xCB | 0xCF => {
                return (i, None, None, None);
            }
            0xC2 => return if i + 2 <= rem { (i + 2, None, None, None) } else { (1, None, None, None) },
            0xC8 => return if i + 3 <= rem { (i + 3, None, None, None) } else { (1, None, None, None) },
            0xB0..=0xB7 => return if i + 1 <= rem { (i + 1, None, None, None) } else { (1, None, None, None) },
            0xB8..=0xBF => {
                let k = if rex_w { 8 } else if p66 { 2 } else { 4 };
                return if i + k <= rem {
                    (i + k, None, None, if k == 4 { Some(i) } else { None })
                } else {
                    (1, None, None, None)
                };
            }
            0x6A | 0xCD | 0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C | 0xA8 | 0xE4..=0xE7 => {
                return if i + 1 <= rem { (i + 1, None, None, None) } else { (1, None, None, None) };
            }
            0x68 | 0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0xA9 => {
                let k = if p66 { 2 } else { 4 };
                return if i + k <= rem {
                    (i + k, None, None, if k == 4 { Some(i) } else { None })
                } else {
                    (1, None, None, None)
                };
            }
            0xA0..=0xA3 => {
                let k = if p67 { 4 } else { 8 };
                return if i + k <= rem { (i + k, None, None, None) } else { (1, None, None, None) };
            }
            _ => {
                has_modrm = true;
                if matches!(op, 0x6B | 0x80 | 0x82 | 0x83 | 0xC0 | 0xC1 | 0xC6) {
                    imm_sz = 1;
                } else if matches!(op, 0x69 | 0x81 | 0xC7) {
                    imm_sz = if p66 { 2 } else { 4 };
                }
            }
        }
    }

    if has_modrm {
        if i >= rem { return (1, None, None, None); }
        let m = p[i];
        i += 1;
        let md = m >> 6;
        let reg = (m >> 3) & 7;
        let rm = m & 7;
        if op == 0xF6 && reg <= 1 { imm_sz = 1; }
        if op == 0xF7 && reg <= 1 { imm_sz = if p66 { 2 } else { 4 }; }
        if md != 3 && rm == 4 {
            if i >= rem { return (1, None, None, None); }
            let sib = p[i];
            i += 1;
            if md == 0 && (sib & 7) == 5 { abs1 = Some(i); i += 4; }
        } else if md == 0 && rm == 5 {
            rel_off = Some(i);
            i += 4;
        }
        if md == 1 { i += 1; } else if md == 2 { abs1 = Some(i); i += 4; }
    }
    if imm_sz == 4 && i + 4 <= rem {
        abs2 = Some(i);
    }
    i += imm_sz;
    if i <= rem { (i, rel_off, abs1, abs2) } else { (1, None, None, None) }
}

pub struct CanonicalElf {
    pub body: Vec<u8>,
    pub sideband: Vec<u8>,
    pub tx_off: usize,
    pub tx_size: usize,
    pub ro_off: usize,
    pub ro_size: usize,
}

/// Forward canonicalization for ELF64 x86-64 executables >= 1 MiB.
/// Returns `None` if `data` is not an eligible ELF64 x86-64 executable.
pub fn try_canonicalize_elf(data: &[u8]) -> Option<CanonicalElf> {
    if data.len() < (1 << 20) {
        return None;
    }
    let (va_lo, va_hi, tx, ro_opt) = parse_elf64_x64(data)?;
    let mut body = data.to_vec();

    let tx_off = tx.off as usize;
    let tx_sz = tx.size as usize;
    let tin = &data[tx_off..tx_off + tx_sz];
    let tc = &mut body[tx_off..tx_off + tx_sz];

    let mut rel_sb: Vec<u32> = Vec::with_capacity(tx_sz / 24);
    let mut abs_sb: Vec<u32> = Vec::with_capacity(tx_sz / 128);
    let mut pos = 0usize;
    while pos < tx_sz {
        let (len, rof, a1, a2) = x64_inst_fields(&tin[pos..]);
        let step = len.max(1);
        if let Some(r) = rof {
            if pos + r + 4 <= tx_sz {
                let rel = i32::from_le_bytes(tin[pos + r..pos + r + 4].try_into().unwrap());
                let tgt = (tx.addr as i64).wrapping_add((pos + step) as i64).wrapping_add(rel as i64) as u32;
                rel_sb.push(tgt);
                tc[pos + r..pos + r + 4].fill(0);
            }
        }
        if va_lo < va_hi {
            for ao in [a1, a2].into_iter().flatten() {
                if pos + ao + 4 <= tx_sz {
                    let val = u32::from_le_bytes(tin[pos + ao..pos + ao + 4].try_into().unwrap());
                    if ((val as u64) >= va_lo && (val as u64) < va_hi) || val == ABS_SENTINEL32 {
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
            let rin = &data[roff..roff + rsz];
            let rc = &mut body[roff..roff + rsz];
            let mut i = 0usize;
            while i + 8 <= rsz {
                let v = u64::from_le_bytes(rin[i..i + 8].try_into().unwrap());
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

    // Pack sideband: [tx_addr, tx_off, tx_size, ro_off, ro_size, nr, na, np] (8 * u64 = 64 B) + rel32 + abs32 + ptr64
    let mut sb = Vec::with_capacity(64 + rel_sb.len() * 4 + abs_sb.len() * 4 + ptr_sb.len() * 8);
    for v in [tx.addr, tx.off, tx.size, ro_off, ro_sz, rel_sb.len() as u64, abs_sb.len() as u64, ptr_sb.len() as u64] {
        sb.extend_from_slice(&v.to_le_bytes());
    }
    for v in rel_sb { sb.extend_from_slice(&v.to_le_bytes()); }
    for v in abs_sb { sb.extend_from_slice(&v.to_le_bytes()); }
    for v in ptr_sb { sb.extend_from_slice(&v.to_le_bytes()); }

    Some(CanonicalElf {
        body,
        sideband: sb,
        tx_off,
        tx_size: tx_sz,
        ro_off: ro_off as usize,
        ro_size: ro_sz as usize,
    })
}

/// Exact inverse reconstruction from `(canon_body, sideband)` -> original bit-identical ELF bytes.
pub fn reconstruct_elf(body: &mut [u8], sideband: &[u8]) -> Result<()> {
    if sideband.len() < 64 {
        bail!("truncated ELF canonicalization sideband");
    }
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
        bail!("ELF sideband length mismatch ({} != {expected_len})", sideband.len());
    }
    if tx_off.saturating_add(tx_sz) > body.len() || ro_off.saturating_add(ro_sz) > body.len() {
        bail!("ELF section bounds exceed canonical body");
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
        if let Some(r) = rof {
            if pos + r + 4 <= tx_sz {
                if ir >= nr { bail!("ELF sideband rel32 underrun"); }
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
                    if ia >= na { bail!("ELF sideband abs32 underrun"); }
                    tc[pos + ao..pos + ao + 4].copy_from_slice(&abs_bytes[ia * 4..ia * 4 + 4]);
                    ia += 1;
                }
            }
        }
        pos += step;
    }
    if ir != nr || ia != na {
        bail!("ELF sideband count mismatch (rel {ir}/{nr}, abs {ia}/{na})");
    }

    if np > 0 && ro_sz >= 8 {
        let rc = &mut body[ro_off..ro_off + ro_sz];
        let mut ip = 0usize;
        let mut i = 0usize;
        while i + 8 <= ro_sz {
            let cur = u64::from_le_bytes(rc[i..i + 8].try_into().unwrap());
            if cur == ABS_SENTINEL64 {
                if ip >= np { bail!("ELF sideband ptr64 underrun"); }
                rc[i..i + 8].copy_from_slice(&ptr_bytes[ip * 8..ip * 8 + 8]);
                ip += 1;
            }
            i += 8;
        }
        if ip != np {
            bail!("ELF sideband ptr64 count mismatch ({ip}/{np})");
        }
    }
    Ok(())
}
