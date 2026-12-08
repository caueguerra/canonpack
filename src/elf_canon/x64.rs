//! x86-64 instruction-length scanner, address-invariant canonicalizer (ECX5), and legacy ECX1–ECX4 decoders.

use super::*;
use anyhow::{bail, Result};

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
pub(super) fn canonicalize_x64_in_place(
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

pub(super) fn reconstruct_x64_v3(body: &mut [u8], sideband: &[u8]) -> Result<()> {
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

pub(super) fn reconstruct_x64_v2(body: &mut [u8], sideband: &[u8]) -> Result<()> {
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

pub(super) fn reconstruct_x64(body: &mut [u8], sideband: &[u8]) -> Result<()> {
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

pub(super) fn reconstruct_x64_v4(body: &mut [u8], sideband: &[u8], hot_jcc: bool) -> Result<()> {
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

