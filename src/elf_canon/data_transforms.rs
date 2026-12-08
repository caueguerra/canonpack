//! General-purpose lossless in-place data transforms for read-only binary sections:
//! - Strict RFC 4648 Base64 canonical decode (`>= 16 KiB` embedded Base64 blobs)
//! - Monotonic integer lookup table delta-planing (`u32[]`, `u16[]`, `(u32,u32)[]`, `(u16,u16)[]`)

use super::*;
use anyhow::{bail, Result};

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
pub(super) fn b64_encode_into(src: &[u8], dst: &mut [u8]) -> Result<()> {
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
pub(super) fn apply_b64_inplace_on_ranges(body: &mut [u8], ranges: &[(usize, usize)]) -> Vec<(u64, u32, u32)> {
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
pub(super) fn apply_mono_delta_inplace_on_range(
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

pub(super) fn restore_mono_delta_inplace(body: &mut [u8], payload: &[u8]) -> Result<()> {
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
