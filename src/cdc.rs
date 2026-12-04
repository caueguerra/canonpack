//! FastCDC (normalized content-defined chunking) with deterministic Gear table.
//!
//! Files <= `min_size` stay as a single chunk; larger files are cut cleanly using
//! normalized masks (`mask_s` before `avg_size`, `mask_l` after `avg_size`) so
//! insertions/deletions resynchronize locally across versions.

use std::sync::OnceLock;

static GEAR: OnceLock<[u64; 256]> = OnceLock::new();

fn gear_table() -> &'static [u64; 256] {
    GEAR.get_or_init(|| {
        let mut t = [0u64; 256];
        let mut x = 0x243f_6a88_85a3_08d3u64;
        for slot in &mut t {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *slot = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        }
        t
    })
}

#[derive(Clone, Copy, Debug)]
pub struct CdcConfig {
    pub min_size: usize,
    pub avg_size: usize,
    pub max_size: usize,
    mask_s: u64,
    mask_l: u64,
}

impl CdcConfig {
    pub fn from_avg_kb(avg_kb: usize) -> Self {
        let avg = avg_kb.max(4) << 10;
        let min_size = avg / 4;
        let max_size = avg * 4;
        let mut bits = 0u32;
        while (1usize << bits) < avg {
            bits += 1;
        }
        let mut mask_s = 0u64;
        let mut mask_l = 0u64;
        for i in 0..(bits + 1) {
            mask_s |= 1u64 << (i * 2 + 1);
        }
        for i in 0..(bits.saturating_sub(1)) {
            mask_l |= 1u64 << (i * 2 + 1);
        }
        Self {
            min_size,
            avg_size: avg,
            max_size,
            mask_s,
            mask_l,
        }
    }

    /// Return the next chunk length in `buf` (1..=buf.len()).
    #[inline]
    pub fn cut(&self, buf: &[u8]) -> usize {
        let len = buf.len();
        if len <= self.min_size {
            return len;
        }
        let limit = len.min(self.max_size);
        let norm = self.avg_size.min(limit);
        let gear = gear_table();
        let mut fp = 0u64;
        let mut i = self.min_size;
        while i < norm {
            fp = (fp << 1).wrapping_add(gear[buf[i] as usize]);
            if (fp & self.mask_s) == 0 {
                return i + 1;
            }
            i += 1;
        }
        while i < limit {
            fp = (fp << 1).wrapping_add(gear[buf[i] as usize]);
            if (fp & self.mask_l) == 0 {
                return i + 1;
            }
            i += 1;
        }
        limit
    }
}

/// Iterator over FastCDC `(offset, len)` slices inside a byte buffer.
pub fn chunk_ranges(data: &[u8], cfg: CdcConfig) -> Vec<(usize, usize)> {
    if data.is_empty() {
        return Vec::new();
    }
    if data.len() <= cfg.min_size {
        return vec![(0, data.len())];
    }
    let mut out = Vec::with_capacity(data.len() / cfg.avg_size + 2);
    let mut off = 0;
    while off < data.len() {
        let c = cfg.cut(&data[off..]);
        out.push((off, c));
        off += c;
    }
    out
}
