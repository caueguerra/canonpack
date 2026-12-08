//! Shared sideband primitives: LEB128/varint, zigzag, byte-planes, and frequency-ranked target-dict codecs.

use anyhow::{bail, Result};

pub(super) fn push_uvar(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub(super) fn read_uvar(buf: &[u8], pos: &mut usize) -> Result<u32> {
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
#[inline]
pub(super) fn zz32(d: i32) -> u32 {
    ((d << 1) ^ (d >> 31)) as u32
}

#[inline]
pub(super) fn unzz32(z: u32) -> i32 {
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

#[inline]
pub(super) fn zz64(d: i64) -> u64 {
    ((d << 1) ^ (d >> 63)) as u64
}

#[inline]
pub(super) fn unzz64(z: u64) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

#[inline]
pub(super) fn uleb64_len(mut v: u64) -> usize {
    let mut n = 1usize;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

#[inline]
pub(super) fn push_uleb64(out: &mut Vec<u8>, mut v: u64) {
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
#[inline]
pub(super) fn read_uleb64(buf: &[u8], pos: &mut usize) -> Result<u64> {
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
pub(super) fn encode_hot_u32_stream(out: &mut Vec<u8>, vals: &[u32], min_count: u32) {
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

pub(super) fn decode_hot_u32_stream(buf: &[u8], pos: &mut usize, n: usize) -> Result<Vec<u32>> {
    if *pos >= buf.len() {
        bail!("truncated hot u32 stream mode");
    }
    let mode = buf[*pos];
    *pos += 1;
    let rem = buf.len().saturating_sub(*pos);
    if n > rem {
        bail!("hot u32 stream count {n} exceeds remaining {rem} bytes");
    }
    let mut out = Vec::with_capacity(n);
    if mode == 0 {
        let need = n.checked_mul(4).ok_or_else(|| anyhow::anyhow!("hot u32 overflow"))?;
        if pos.checked_add(need).map(|e| e > buf.len()).unwrap_or(true) {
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
    let n_top_u64 = read_uleb64(buf, pos)?;
    let n_rest_u64 = read_uleb64(buf, pos)?;
    if n_top_u64 > 127 {
        bail!("invalid n_top {n_top_u64}");
    }
    let n_top = n_top_u64 as usize;
    let rem2 = buf.len().saturating_sub(*pos);
    let n_rest = usize::try_from(n_rest_u64).map_err(|_| anyhow::anyhow!("hot u32 n_rest overflow"))?;
    if n_top.saturating_add(n_rest) > rem2 {
        bail!("hot u32 table counts ({n_top}+{n_rest}) exceed remaining {rem2} bytes");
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
        let need = sel_bytes.checked_add(planes_bytes).ok_or_else(|| anyhow::anyhow!("hot u32 cold overflow"))?;
        if pos.checked_add(need).map(|e| e > buf.len()).unwrap_or(true) {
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
pub(super) fn encode_hot_u64_stream(out: &mut Vec<u8>, vals: &[u64]) {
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

pub(super) fn decode_hot_u64_stream(buf: &[u8], pos: &mut usize, n: usize) -> Result<Vec<u64>> {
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

pub(super) fn push_zigzag_byte_planes(out: &mut Vec<u8>, vals: &[i32]) {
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
pub(super) fn read_zigzag_byte_plane(buf: &[u8], n: usize, idx: usize) -> i32 {
    let z = u32::from_le_bytes([buf[idx], buf[n + idx], buf[2 * n + idx], buf[3 * n + idx]]);
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}
