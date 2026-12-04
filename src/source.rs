//! Byte-range data sources for CPX5: supports local files AND remote HTTP/HTTPS URLs
//! via `Range: bytes=start-end` requests with automatic range coalescing and transfer accounting.

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub trait RangeSource: Sync {
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>>;
    fn total_bytes_read(&self) -> u64;
    fn total_requests(&self) -> u64;
}

pub struct FileRangeSource {
    file: File,
    bytes: AtomicU64,
    reqs: AtomicU64,
}

impl FileRangeSource {
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            file: File::open(path).with_context(|| format!("open {}", path.display()))?,
            bytes: AtomicU64::new(0),
            reqs: AtomicU64::new(0),
        })
    }
}

#[cfg(unix)]
impl RangeSource for FileRangeSource {
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        use std::os::unix::fs::FileExt;
        let mut buf = vec![0u8; len];
        let mut done = 0;
        while done < len {
            let n = self.file.read_at(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                bail!("unexpected EOF reading archive at offset {}", offset + done as u64);
            }
            done += n;
        }
        self.bytes.fetch_add(len as u64, Ordering::Relaxed);
        self.reqs.fetch_add(1, Ordering::Relaxed);
        Ok(buf)
    }
    fn total_bytes_read(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
    fn total_requests(&self) -> u64 {
        self.reqs.load(Ordering::Relaxed)
    }
}

#[cfg(not(unix))]
impl RangeSource for FileRangeSource {
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut f = self.file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        self.bytes.fetch_add(len as u64, Ordering::Relaxed);
        self.reqs.fetch_add(1, Ordering::Relaxed);
        Ok(buf)
    }
    fn total_bytes_read(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
    fn total_requests(&self) -> u64 {
        self.reqs.load(Ordering::Relaxed)
    }
}

pub struct HttpRangeSource {
    url: String,
    agent: ureq::Agent,
    bytes: AtomicU64,
    reqs: AtomicU64,
}

impl HttpRangeSource {
    pub fn new(url: &str) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_read(std::time::Duration::from_secs(60))
            .timeout_connect(std::time::Duration::from_secs(15))
            .build();
        Self {
            url: url.to_owned(),
            agent,
            bytes: AtomicU64::new(0),
            reqs: AtomicU64::new(0),
        }
    }
}

impl RangeSource for HttpRangeSource {
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let end = offset + (len as u64) - 1;
        let range_hdr = format!("bytes={offset}-{end}");
        let resp = self
            .agent
            .get(&self.url)
            .set("Range", &range_hdr)
            .call()
            .with_context(|| format!("HTTP Range GET {} ({})", self.url, range_hdr))?;
        let status = resp.status();
        if status != 206 && status != 200 {
            bail!("unexpected HTTP status {status} for Range request");
        }
        let mut buf = Vec::with_capacity(len);
        resp.into_reader().read_to_end(&mut buf)?;
        if status == 200 {
            // Server ignored Range header and sent full body; slice out the requested range
            let s = offset as usize;
            if s + len > buf.len() {
                bail!("HTTP 200 response shorter than requested range");
            }
            self.bytes.fetch_add(buf.len() as u64, Ordering::Relaxed);
            self.reqs.fetch_add(1, Ordering::Relaxed);
            return Ok(buf[s..s + len].to_vec());
        }
        if buf.len() != len {
            bail!("HTTP 206 returned {} bytes, expected {len}", buf.len());
        }
        self.bytes.fetch_add(len as u64, Ordering::Relaxed);
        self.reqs.fetch_add(1, Ordering::Relaxed);
        Ok(buf)
    }
    fn total_bytes_read(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
    fn total_requests(&self) -> u64 {
        self.reqs.load(Ordering::Relaxed)
    }
}

/// Coalesce sorted block `(block_id, file_off, comp_size)` runs into contiguous HTTP Range spans
/// (merging tiny gaps <= `max_gap` bytes to minimize round-trips).
#[derive(Clone, Debug)]
pub struct RangeSpan {
    pub file_off: u64,
    pub total_len: usize,
    /// `(block_id, offset_within_span, comp_size)`
    pub items: Vec<(u32, usize, usize)>,
}

pub fn coalesce_ranges(blocks: &[(u32, u64, u64)], max_gap: u64, max_span: usize) -> Vec<RangeSpan> {
    let mut sorted = blocks.to_vec();
    sorted.sort_by_key(|x| x.1);
    let mut out: Vec<RangeSpan> = Vec::new();
    for (bid, off, len) in sorted {
        let len_u = len as usize;
        if let Some(last) = out.last_mut() {
            let last_end = last.file_off + last.total_len as u64;
            let new_end = off + len;
            let new_tot = (new_end - last.file_off) as usize;
            if off >= last_end && (off - last_end) <= max_gap && new_tot <= max_span {
                let rel = (off - last.file_off) as usize;
                last.items.push((bid, rel, len_u));
                last.total_len = new_tot;
                continue;
            }
        }
        out.push(RangeSpan {
            file_off: off,
            total_len: len_u,
            items: vec![(bid, 0, len_u)],
        });
    }
    out
}
