//! Byte-range data sources for CPX5: supports local files AND remote HTTP/HTTPS URLs
//! with keep-alive connection pooling, RFC 9110 `multipart/byteranges` batching (with automatic
//! fallback to concurrent single-range keep-alive GETs for S3/CDNs that only accept single ranges),
//! and range coalescing.

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub trait RangeSource: Sync {
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>>;

    /// Read a prefix starting at `offset` up to `max_len` bytes (may return fewer bytes at EOF).
    fn read_prefix(&self, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        self.read_range(offset, max_len)
    }

    /// Read multiple disjoint `(offset, len)` ranges, optionally batching them into a single
    /// HTTP multi-range request (`Range: bytes=a-b, c-d, ...`).
    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::with_capacity(ranges.len());
        for &(off, len) in ranges {
            out.push(self.read_range(off, len)?);
        }
        Ok(out)
    }

    fn total_bytes_read(&self) -> u64;
    fn total_requests(&self) -> u64;
}

pub struct FileRangeSource {
    file: File,
    file_len: u64,
    bytes: AtomicU64,
    reqs: AtomicU64,
}

impl FileRangeSource {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let file_len = file.metadata()?.len();
        Ok(Self {
            file,
            file_len,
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
    fn read_prefix(&self, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        let avail = self.file_len.saturating_sub(offset) as usize;
        self.read_range(offset, max_len.min(avail))
    }
    fn total_bytes_read(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
    fn total_requests(&self) -> u64 {
        self.reqs.load(Ordering::Relaxed)
    }
}

#[cfg(windows)]
impl RangeSource for FileRangeSource {
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        use std::os::windows::fs::FileExt;
        let mut buf = vec![0u8; len];
        let mut done = 0;
        while done < len {
            let n = self.file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                bail!("unexpected EOF reading archive at offset {}", offset + done as u64);
            }
            done += n;
        }
        self.bytes.fetch_add(len as u64, Ordering::Relaxed);
        self.reqs.fetch_add(1, Ordering::Relaxed);
        Ok(buf)
    }
    fn read_prefix(&self, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        let avail = self.file_len.saturating_sub(offset) as usize;
        self.read_range(offset, max_len.min(avail))
    }
    fn total_bytes_read(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
    fn total_requests(&self) -> u64 {
        self.reqs.load(Ordering::Relaxed)
    }
}

#[cfg(not(any(unix, windows)))]
impl RangeSource for FileRangeSource {
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        use std::io::{Seek, SeekFrom};
        let mut f = self.file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        self.bytes.fetch_add(len as u64, Ordering::Relaxed);
        self.reqs.fetch_add(1, Ordering::Relaxed);
        Ok(buf)
    }
    fn read_prefix(&self, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        let avail = self.file_len.saturating_sub(offset) as usize;
        self.read_range(offset, max_len.min(avail))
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
    /// Resolved final URL after following any initial redirect (e.g. GitHub Releases 302 → Azure/S3 CDN).
    /// Pinning the resolved URL avoids paying a `302` round-trip on every subsequent Range request,
    /// while falling back to `url` if a signed CDN URL ever expires (`401`/`403`).
    resolved_url: std::sync::RwLock<Option<String>>,
    agent: ureq::Agent,
    bytes: AtomicU64,
    reqs: AtomicU64,
    multi_range_ok: AtomicBool,
    /// Strong HTTP `ETag` (or `Last-Modified` fallback) pinned on the first response.
    /// Every subsequent Range request verifies `If-Match` / response header consistency so a
    /// mid-sync file overwrite on a CDN/S3 bucket fails cleanly instead of mixing two releases!
    pinned_etag: std::sync::RwLock<Option<String>>,
    pinned_last_mod: std::sync::RwLock<Option<String>>,
    pinned_total_len: AtomicU64,
}

impl HttpRangeSource {
    pub fn new(url: &str) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_read(std::time::Duration::from_secs(60))
            .timeout_connect(std::time::Duration::from_secs(15))
            .max_idle_connections(32)
            .max_idle_connections_per_host(16)
            .build();
        Self {
            url: url.to_owned(),
            resolved_url: std::sync::RwLock::new(None),
            agent,
            bytes: AtomicU64::new(0),
            reqs: AtomicU64::new(0),
            multi_range_ok: AtomicBool::new(true),
            pinned_etag: std::sync::RwLock::new(None),
            pinned_last_mod: std::sync::RwLock::new(None),
            pinned_total_len: AtomicU64::new(u64::MAX),
        }
    }

    fn effective_url(&self) -> String {
        if let Ok(g) = self.resolved_url.read() {
            if let Some(ref u) = *g {
                return u.clone();
            }
        }
        self.url.clone()
    }

    fn cache_resolved_url(&self, final_url: &str) {
        if !final_url.is_empty() && final_url != self.url {
            if let Ok(mut g) = self.resolved_url.write() {
                if g.is_none() {
                    *g = Some(final_url.to_owned());
                }
            }
        }
    }

    /// Return the pinned `ETag` observed on the remote archive, if the server provided one.
    pub fn pinned_etag(&self) -> Option<String> {
        self.pinned_etag.read().ok().and_then(|g| g.clone())
    }

    fn apply_conditional(&self, req: ureq::Request) -> ureq::Request {
        if let Ok(guard) = self.pinned_etag.read() {
            if let Some(ref etag) = *guard {
                // RFC 9110: strong ETags (not starting with "W/") can be enforced via `If-Match`!
                if !etag.starts_with("W/") && !etag.starts_with("w/") {
                    return req.set("If-Match", etag);
                }
            }
        }
        req
    }

    fn check_and_pin_headers(&self, resp: &ureq::Response) -> Result<()> {
        if let Some(etag) = resp.header("ETag").map(|s| s.trim().to_owned()) {
            if !etag.is_empty() {
                let mut g = self.pinned_etag.write().unwrap();
                match &*g {
                    None => *g = Some(etag),
                    Some(prev) if prev != &etag => {
                        bail!("remote archive changed mid-sync (ETag changed from {prev} to {etag})");
                    }
                    _ => {}
                }
            }
        }
        if let Some(lm) = resp.header("Last-Modified").map(|s| s.trim().to_owned()) {
            if !lm.is_empty() {
                let mut g = self.pinned_last_mod.write().unwrap();
                match &*g {
                    None => *g = Some(lm),
                    Some(prev) if prev != &lm => {
                        bail!("remote archive changed mid-sync (Last-Modified changed from {prev} to {lm})");
                    }
                    _ => {}
                }
            }
        }
        if let Some(cr) = resp.header("Content-Range") {
            if let Some(tot_str) = cr.rsplit('/').next() {
                if let Ok(tot) = tot_str.trim().parse::<u64>() {
                    let prev = self.pinned_total_len.compare_exchange(
                        u64::MAX,
                        tot,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                    if let Err(existing) = prev {
                        if existing != tot {
                            bail!("remote archive changed mid-sync (total length changed from {existing} to {tot})");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn call_with_retry(&self, range_hdr: &str, multi: bool) -> Result<Option<ureq::Response>> {
        const MAX_ATTEMPTS: usize = 4; // 1 initial + 3 retries
        let mut backoff_ms = 150u64;
        for attempt in 0..MAX_ATTEMPTS {
            let target_url = self.effective_url();
            let req = self.apply_conditional(self.agent.get(&target_url).set("Range", range_hdr));
            match req.call() {
                Ok(r) => {
                    self.cache_resolved_url(r.get_url());
                    return Ok(Some(r));
                }
                Err(ureq::Error::Status(412, _)) => {
                    bail!("remote archive changed mid-sync (HTTP 412 Precondition Failed on If-Match)");
                }
                Err(ureq::Error::Status(400 | 416 | 501, _)) if multi => {
                    self.multi_range_ok.store(false, Ordering::Relaxed);
                    return Ok(None);
                }
                Err(ureq::Error::Status(401 | 403, _)) if target_url != self.url => {
                    // Presigned redirect URL may have expired; clear cache and re-resolve via original URL.
                    if let Ok(mut g) = self.resolved_url.write() {
                        *g = None;
                    }
                    if attempt + 1 == MAX_ATTEMPTS {
                        bail!("HTTP Range GET {} failed after {} attempts (redirect URL expired)", self.url, MAX_ATTEMPTS);
                    }
                    continue;
                }
                Err(ureq::Error::Status(429 | 500 | 502 | 503 | 504, resp)) => {
                    let st = resp.status();
                    if attempt + 1 == MAX_ATTEMPTS {
                        bail!("HTTP Range GET {} failed after {} attempts (last status {})", self.url, MAX_ATTEMPTS, st);
                    }
                }
                Err(ureq::Error::Transport(e)) => {
                    if attempt + 1 == MAX_ATTEMPTS {
                        return Err(anyhow::Error::new(ureq::Error::Transport(e)))
                            .with_context(|| format!("HTTP Range GET {} ({}) failed after {} attempts", self.url, range_hdr, MAX_ATTEMPTS));
                    }
                }
                Err(e) => {
                    return Err(e).with_context(|| format!("HTTP Range GET {} ({})", self.url, range_hdr));
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
            backoff_ms = (backoff_ms * 2).min(2000);
        }
        unreachable!()
    }

    fn fetch_single(&self, offset: u64, len: usize, allow_short: bool) -> Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let end = offset + (len as u64) - 1;
        let range_hdr = format!("bytes={offset}-{end}");
        const MAX_BODY_ATTEMPTS: usize = 4;
        let mut backoff_ms = 150u64;
        for attempt in 0..MAX_BODY_ATTEMPTS {
            let resp = self
                .call_with_retry(&range_hdr, false)?
                .context("unexpected None on single-range request")?;
            let status = resp.status();
            if status != 206 && status != 200 {
                bail!("unexpected HTTP status {status} for Range request");
            }
            self.check_and_pin_headers(&resp)?;
            let mut buf = Vec::with_capacity(len);
            if let Err(io_err) = resp.into_reader().read_to_end(&mut buf) {
                if attempt + 1 < MAX_BODY_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                    backoff_ms = (backoff_ms * 2).min(2000);
                    continue;
                }
                return Err(io_err).with_context(|| format!("read HTTP body {} ({})", self.url, range_hdr));
            }
            self.bytes.fetch_add(buf.len() as u64, Ordering::Relaxed);
            self.reqs.fetch_add(1, Ordering::Relaxed);
            if status == 200 {
                let s = offset as usize;
                if s > buf.len() || (!allow_short && s + len > buf.len()) {
                    bail!("HTTP 200 response shorter than requested range");
                }
                let e = (s + len).min(buf.len());
                return Ok(buf[s..e].to_vec());
            }
            if !allow_short && buf.len() != len {
                if attempt + 1 < MAX_BODY_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                    backoff_ms = (backoff_ms * 2).min(2000);
                    continue;
                }
                bail!("HTTP 206 returned {} bytes, expected {len}", buf.len());
            }
            return Ok(buf);
        }
        unreachable!()
    }

    fn try_fetch_multi(&self, ranges: &[(u64, usize)]) -> Result<Option<Vec<Vec<u8>>>> {
        let mut hdr = String::from("bytes=");
        for (idx, &(off, len)) in ranges.iter().enumerate() {
            if idx > 0 {
                hdr.push_str(", ");
            }
            let end = off + (len as u64) - 1;
            hdr.push_str(&format!("{off}-{end}"));
        }
        const MAX_BODY_ATTEMPTS: usize = 4;
        let mut backoff_ms = 150u64;
        for attempt in 0..MAX_BODY_ATTEMPTS {
            let resp = match self.call_with_retry(&hdr, true)? {
                Some(r) => r,
                None => return Ok(None),
            };
            let status = resp.status();
            let ct = resp.header("Content-Type").unwrap_or("").to_owned();
            if status != 206 {
                // Some servers (e.g. S3) reply 200 OK to multi-range; don't read a huge 200 body blindly—
                // disable multi-range and let caller fall back cleanly to single-range keep-alive!
                self.multi_range_ok.store(false, Ordering::Relaxed);
                return Ok(None);
            }
            self.check_and_pin_headers(&resp)?;

            let boundary = match extract_boundary(&ct) {
                Some(b) => b,
                None => {
                    // Server ignored extra ranges or returned single-part 206; disable multi-range and fall back.
                    self.multi_range_ok.store(false, Ordering::Relaxed);
                    return Ok(None);
                }
            };

            let mut body = Vec::new();
            if let Err(io_err) = resp.into_reader().read_to_end(&mut body) {
                if attempt + 1 < MAX_BODY_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                    backoff_ms = (backoff_ms * 2).min(2000);
                    continue;
                }
                return Err(io_err).with_context(|| format!("read HTTP multi-range body {}", self.url));
            }
            self.bytes.fetch_add(body.len() as u64, Ordering::Relaxed);
            self.reqs.fetch_add(1, Ordering::Relaxed);

            match parse_multipart_byteranges(&body, &boundary, ranges) {
                Ok(parts) => return Ok(Some(parts)),
                Err(e) => {
                    if attempt + 1 < MAX_BODY_ATTEMPTS {
                        std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                        backoff_ms = (backoff_ms * 2).min(2000);
                        continue;
                    }
                    return Err(e);
                }
            }
        }
        unreachable!()
    }
}

impl RangeSource for HttpRangeSource {
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        self.fetch_single(offset, len, false)
    }

    fn read_prefix(&self, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        self.fetch_single(offset, max_len, true)
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        if ranges.len() == 1 {
            return Ok(vec![self.fetch_single(ranges[0].0, ranges[0].1, false)?]);
        }
        if self.multi_range_ok.load(Ordering::Relaxed) {
            if let Some(parts) = self.try_fetch_multi(ranges)? {
                return Ok(parts);
            }
        }
        // Fallback: sequential/keep-alive single-range GETs (called inside Rayon par_iter across batches!)
        let mut out = Vec::with_capacity(ranges.len());
        for &(off, len) in ranges {
            out.push(self.fetch_single(off, len, false)?);
        }
        Ok(out)
    }

    fn total_bytes_read(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
    fn total_requests(&self) -> u64 {
        self.reqs.load(Ordering::Relaxed)
    }
}

fn extract_boundary(content_type: &str) -> Option<String> {
    let lower = content_type.to_ascii_lowercase();
    if !lower.contains("multipart/byteranges") {
        return None;
    }
    for part in content_type.split(';') {
        let p = part.trim();
        if let Some(rest) = p.strip_prefix("boundary=").or_else(|| p.strip_prefix("BOUNDARY=")) {
            let trimmed = rest.trim().trim_matches('"');
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn parse_multipart_byteranges(body: &[u8], boundary: &str, expected: &[(u64, usize)]) -> Result<Vec<Vec<u8>>> {
    let delim = format!("--{boundary}");
    let delim_b = delim.as_bytes();
    let mut parts: Vec<Vec<u8>> = Vec::with_capacity(expected.len());
    let mut pos = match find_bytes(body, delim_b) {
        Some(p) => p,
        None => bail!("multipart/byteranges missing initial boundary"),
    };

    for &(exp_off, exp_len) in expected {
        if !body[pos..].starts_with(delim_b) {
            bail!("multipart/byteranges boundary alignment error");
        }
        pos += delim_b.len();
        if body[pos..].starts_with(b"--") {
            bail!("multipart/byteranges ended early (got {} of {} parts)", parts.len(), expected.len());
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if body[pos..].starts_with(b"\n") {
            pos += 1;
        }
        let (hdr_end, sep_len) = if let Some(p) = find_bytes(&body[pos..], b"\r\n\r\n") {
            (pos + p, 4)
        } else if let Some(p) = find_bytes(&body[pos..], b"\n\n") {
            (pos + p, 2)
        } else {
            bail!("multipart/byteranges missing part header terminator");
        };
        let hdr_str = std::str::from_utf8(&body[pos..hdr_end]).context("non-UTF8 multipart header")?;
        // Verify Content-Range matches expected (start, end)
        let mut verified_range = false;
        for line in hdr_str.lines() {
            let l = line.trim();
            if l.len() > 14 && l[..14].eq_ignore_ascii_case("content-range:") {
                let rest = l[14..].trim();
                if let Some(after_bytes) = rest.strip_prefix("bytes ") {
                    if let Some((span_s, _total)) = after_bytes.split_once('/') {
                        if let Some((s_str, e_str)) = span_s.split_once('-') {
                            let s: u64 = s_str.trim().parse()?;
                            let e: u64 = e_str.trim().parse()?;
                            if s != exp_off || e != exp_off + (exp_len as u64) - 1 {
                                bail!("multipart Content-Range {s}-{e} != expected {exp_off}-{}", exp_off + exp_len as u64 - 1);
                            }
                            verified_range = true;
                        }
                    }
                }
            }
        }
        if !verified_range {
            bail!("multipart/byteranges part missing Content-Range header");
        }
        let data_start = hdr_end + sep_len;
        let data_end = data_start + exp_len;
        if data_end > body.len() {
            bail!("multipart/byteranges part truncated");
        }
        parts.push(body[data_start..data_end].to_vec());
        pos = data_end;
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if body[pos..].starts_with(b"\n") {
            pos += 1;
        }
    }
    Ok(parts)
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

/// Group coalesced `RangeSpan`s into multi-range HTTP batches (at most `max_ranges` per request and
/// `max_bytes` total payload per batch) to slash WAN round-trips while keeping memory bounded.
pub fn batch_spans<'a>(spans: &'a [RangeSpan], max_ranges: usize, max_bytes: usize) -> Vec<&'a [RangeSpan]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < spans.len() {
        let start = i;
        let mut sum = 0usize;
        while i < spans.len() && (i - start) < max_ranges {
            if i > start && sum + spans[i].total_len > max_bytes {
                break;
            }
            sum += spans[i].total_len;
            i += 1;
        }
        out.push(&spans[start..i]);
    }
    out
}
