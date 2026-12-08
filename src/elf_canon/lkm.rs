//! Derived linker-table zero-byte synthesis & columnar linker metadata codecs (`LKM1`).

use super::*;
use anyhow::{bail, Result};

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
pub(super) fn find_macho_codesig_sha256_slots(raw: &[u8], cs_off: usize, cs_sz: usize) -> Vec<(u64, u64, u32, u32)> {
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
    if n_chain > payload.len().saturating_sub(pos) {
        bail!("LKM1 PE_UNWIND n_chain {n_chain} exceeds payload");
    }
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

pub(super) fn encode_pe_reloc_patch(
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
pub(super) fn apply_lkm_in_place(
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

pub(super) fn peel_lkm_trailer(sideband: &[u8]) -> (&[u8], Option<&[u8]>) {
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

/// Restore LKM1 records:
/// - Phase A (`post_core == false`): restore columnar tables + `.eh_frame_hdr` + `.gnu.hash` + Mach-O export trie
///   (ordered so columnar `.dynsym` / `nlist_64` are restored BEFORE derived sections synthesize from them!)
/// - Phase B (`post_core == true`): recompute Mach-O `LC_CODE_SIGNATURE` CodeDirectory SHA-256
///   page hashes AFTER core `ECA2`/`ECX3` has fully restored `[0..code_limit)`!
pub(super) fn apply_lkm_restore(body: &mut [u8], tr: &[u8], post_core: bool) -> Result<()> {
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
            if n_add > payload.len().saturating_sub(p) {
                bail!("LKM1 FUNC_STARTS n_add {n_add} exceeds payload");
            }
            let mut add = Vec::with_capacity(n_add);
            let mut pv = 0u64;
            for _ in 0..n_add {
                pv = pv.wrapping_add(read_uleb64(payload, &mut p)?);
                add.push(pv);
            }
            let n_rem = read_uleb64(payload, &mut p)? as usize;
            if n_rem > payload.len().saturating_sub(p) {
                bail!("LKM1 FUNC_STARTS n_rem {n_rem} exceeds payload");
            }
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
            if n_add > payload.len().saturating_sub(p) {
                bail!("LKM1 PE_RELOC n_add {n_add} exceeds payload");
            }
            let mut add = Vec::with_capacity(n_add);
            let mut pv = 0u32;
            for _ in 0..n_add {
                pv = pv.wrapping_add(read_uleb64(payload, &mut p)? as u32);
                add.push(pv);
            }
            let n_rem = read_uleb64(payload, &mut p)? as usize;
            if n_rem > payload.len().saturating_sub(p) {
                bail!("LKM1 PE_RELOC n_rem {n_rem} exceeds payload");
            }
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
