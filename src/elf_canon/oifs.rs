//! Order-invariant lexicographic function, FDE, and LSDA stream sorting (OFS3 + legacy OFS1/OFS2).

use super::*;
use anyhow::{bail, Result};

pub(super) type OifsResult = (usize, Vec<(usize, usize)>, Vec<u8>);

/// Extract sorted, non-overlapping `(off_in_text, len)` function spans from ELF64 `.eh_frame` FDE records.
pub(super) fn extract_elf_eh_funcs(data: &[u8], eh: BinSec, tx: BinSec) -> Option<Vec<(usize, usize)>> {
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
pub(super) fn extract_elf_lsda_spans(data: &[u8], eh: BinSec, ge: BinSec) -> Option<Vec<(usize, usize)>> {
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
pub(super) fn extract_elf_fde_spans(body: &[u8], eh: BinSec) -> Option<Vec<(usize, usize)>> {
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
pub(super) fn extract_pe_pdata_funcs(data: &[u8], pdata: BinSec, tx: BinSec) -> Option<Vec<(usize, usize)>> {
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

/// compression via BWT-like lexicographic grouping and identical-function deduplication!
pub(super) fn apply_oifs_in_place(body: &mut [u8], tx: BinSec, funcs: &[(usize, usize)]) -> Option<OifsResult> {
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
pub(super) fn reconstruct_oifs_trailer<'a>(body: &mut [u8], mut sideband: &'a [u8]) -> Result<&'a [u8]> {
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
        if n_uniq > tr.len().saturating_sub(p) {
            bail!("OFS n_uniq {n_uniq} exceeds trailer length");
        }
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

        if n_funcs.saturating_add(1) > tr.len().saturating_sub(p) {
            bail!("OFS n_funcs {n_funcs} exceeds remaining trailer");
        }
        let mut gap_lens: Vec<usize> = Vec::with_capacity(n_funcs + 1);
        let cc_bm: &[u8];
        if ver_ofs == 3 {
            let g0 = read_uvar(tr, &mut p)? as usize;
            if g0 > tx_sz {
                bail!("OFS3 initial gap overflow");
            }
            gap_lens.push(g0);
            let mut pos_acc = g0;
            for fi in 0..n_funcs {
                let uid = u16::from_le_bytes([perm_slice[fi], perm_slice[n_funcs + fi]]) as usize;
                if uid >= n_uniq {
                    bail!("OFS3 function index {uid} out of bounds");
                }
                pos_acc = pos_acc
                    .checked_add(uniq_spans[uid].1)
                    .ok_or_else(|| anyhow::anyhow!("OFS3 pos_acc overflow"))?;
                let pred_g = ((pos_acc.saturating_add(15)) & !15).saturating_sub(pos_acc);
                let err = unzz32(read_uvar(tr, &mut p)?);
                let ag_i64 = (pred_g as i64).checked_add(err as i64).unwrap_or(-1);
                if ag_i64 < 0 || (ag_i64 as usize) > tx_sz {
                    bail!("OFS3 invalid gap length {ag_i64}");
                }
                let ag = ag_i64 as usize;
                gap_lens.push(ag);
                pos_acc = pos_acc
                    .checked_add(ag)
                    .ok_or_else(|| anyhow::anyhow!("OFS3 pos_acc overflow"))?;
            }
            let bm_len = (n_funcs + 1).div_ceil(8);
            if p.checked_add(bm_len).map(|e| e > tr.len()).unwrap_or(true) {
                bail!("OFS3 truncated 0xCC bitmap");
            }
            cc_bm = &tr[p..p + bm_len];
            p += bm_len;
        } else {
            for _ in 0..=n_funcs {
                let gl = read_uvar(tr, &mut p)? as usize;
                if gl > tx_sz {
                    bail!("OFS gap length overflow");
                }
                gap_lens.push(gl);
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
            if out_pos.checked_add(gl).map(|e| e > tx_sz).unwrap_or(true) {
                bail!("OFS gap overflow at function {fi}");
            }
            if ver_ofs == 3 && ((cc_bm[fi >> 3] >> (fi & 7)) & 1) != 0 {
                dst[out_pos..out_pos + gl].fill(0xCC);
            } else {
                if g_pos.checked_add(gl).map(|e| e > gap_bytes.len()).unwrap_or(true) {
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
            if out_pos.checked_add(sl).map(|e| e > tx_sz).unwrap_or(true) {
                bail!("OFS reconstructed section overflow");
            }
            dst[out_pos..out_pos + sl].copy_from_slice(&sorted_copy[so..so + sl]);
            out_pos += sl;
        }
        let tail_gl = gap_lens[n_funcs];
        if out_pos.checked_add(tail_gl) != Some(tx_sz) {
            bail!("OFS tail length mismatch (out={out_pos}+{tail_gl} vs {tx_sz})");
        }
        if ver_ofs == 3 && ((cc_bm[n_funcs >> 3] >> (n_funcs & 7)) & 1) != 0 {
            dst[out_pos..out_pos + tail_gl].fill(0xCC);
        } else {
            if g_pos.checked_add(tail_gl) != Some(gap_bytes.len()) {
                bail!("OFS tail gap bytes mismatch");
            }
            dst[out_pos..out_pos + tail_gl].copy_from_slice(&gap_bytes[g_pos..g_pos + tail_gl]);
        }
        sideband = &sideband[..tr_start];
    }
    Ok(sideband)
}
