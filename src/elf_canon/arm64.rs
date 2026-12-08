//! ARM64 instruction canonicalizer (ECA3) and legacy ECA1–ECA2 decoders.

use super::*;
use anyhow::{bail, Result};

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

pub(super) fn canonicalize_arm64_in_place(mut body: Vec<u8>, va_lo: u64, va_hi: u64, tx: BinSec, ro_opt: Option<BinSec>) -> Option<CanonicalElf> {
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

pub(super) fn reconstruct_arm64(body: &mut [u8], sideband: &[u8]) -> Result<()> {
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

pub(super) fn reconstruct_arm64_v2(body: &mut [u8], sideband: &[u8]) -> Result<()> {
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

pub(super) fn reconstruct_arm64_v3(body: &mut [u8], sideband: &[u8]) -> Result<()> {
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
