//! Ed25519 manifest & archive-table signing (`CPX5` detached/inline 96-byte footer)
//! and OS copy-on-write (CoW) reflink helpers (`clonefile` on macOS APFS, `FICLONE` on Linux Btrfs/XFS).

use anyhow::{bail, Context, Result};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Query modification time as whole Unix seconds (`i64`, seconds since 1970-01-01T00:00:00Z).
pub fn file_mtime_secs(meta: &fs::Metadata) -> i64 {
    match meta.modified() {
        Ok(t) => match t.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_secs() as i64,
            Err(e) => -(e.duration().as_secs() as i64),
        },
        Err(_) => 0,
    }
}

/// Convert Unix seconds (`i64`) to `SystemTime`.
fn system_time_from_secs(secs: i64) -> SystemTime {
    if secs >= 0 {
        UNIX_EPOCH + Duration::from_secs(secs as u64)
    } else {
        UNIX_EPOCH
            .checked_sub(Duration::from_secs(secs.unsigned_abs()))
            .unwrap_or(UNIX_EPOCH)
    }
}

/// Set modification time on a regular file, symlink, or directory path.
/// - Unix uses `utimensat` with `AT_SYMLINK_NOFOLLOW`.
/// - Windows opens files AND directories (via `FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT`)
///   and calls `File::set_modified`, which invokes `SetFileTime` on the handle.
pub fn set_path_mtime(path: &Path, mtime_secs: i64) -> Result<()> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c_path = CString::new(path.as_os_str().as_bytes())
            .with_context(|| format!("invalid path for utimensat: {}", path.display()))?;
        let ts = [
            libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT },
            libc::timespec { tv_sec: mtime_secs as libc::time_t, tv_nsec: 0 },
        ];
        let rc = unsafe { libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), ts.as_ptr(), libc::AT_SYMLINK_NOFOLLOW) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            bail!("utimensat {}: {err}", path.display());
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x0000_0100;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        if let Ok(f) = fs::OpenOptions::new()
            .access_mode(FILE_WRITE_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
        {
            let _ = f.set_modified(system_time_from_secs(mtime_secs));
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        if let Ok(meta) = fs::symlink_metadata(path) {
            if meta.is_file() {
                if let Ok(f) = fs::OpenOptions::new().write(true).open(path) {
                    let _ = f.set_modified(system_time_from_secs(mtime_secs));
                }
            }
        }
        Ok(())
    }
}

/// Set modification time on an already-open regular `File`.
pub fn set_file_mtime(f: &File, mtime_secs: i64) -> Result<()> {
    f.set_modified(system_time_from_secs(mtime_secs))?;
    Ok(())
}

/// Cross-platform POSIX permission mode query (returns `0755` for dirs / `0644` for files on Windows).
pub fn file_mode(meta: &fs::Metadata) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o7777
    }
    #[cfg(not(unix))]
    {
        if meta.is_dir() { 0o755 } else { 0o644 }
    }
}

/// Cross-platform permission setter on a path (no-op on Windows except read-only bit if needed).
pub fn set_path_mode(path: &Path, mode: u32) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    }
    #[cfg(not(unix))]
    {
        let _ = (path, mode);
    }
    Ok(())
}

/// Cross-platform permission setter on an open `File` handle.
pub fn set_file_mode(f: &File, mode: u32) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(fs::Permissions::from_mode(mode))?;
    }
    #[cfg(not(unix))]
    {
        let _ = (f, mode);
    }
    Ok(())
}

/// Cross-platform positioned exact read (`pread` on Unix, `seek_read` on Windows).
pub fn file_read_exact_at(f: &File, mut buf: &mut [u8], mut offset: u64) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.read_exact_at(buf, offset)?;
        let _ = (&mut buf, &mut offset);
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = f.seek_read(buf, offset)?;
            if n == 0 {
                bail!("unexpected EOF reading at offset {offset}");
            }
            let tmp = buf;
            buf = &mut tmp[n..];
            offset += n as u64;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut fc = f.try_clone()?;
        fc.seek(SeekFrom::Start(offset))?;
        fc.read_exact(buf)?;
        Ok(())
    }
}

/// Cross-platform positioned exact write (`pwrite` on Unix, `seek_write` on Windows).
pub fn file_write_all_at(f: &File, mut buf: &[u8], mut offset: u64) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.write_all_at(buf, offset)?;
        let _ = (&mut buf, &mut offset);
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = f.seek_write(buf, offset)?;
            if n == 0 {
                bail!("failed to write at offset {offset}");
            }
            buf = &buf[n..];
            offset += n as u64;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Seek, SeekFrom};
        let mut fc = f.try_clone()?;
        fc.seek(SeekFrom::Start(offset))?;
        fc.write_all(buf)?;
        Ok(())
    }
}

/// Cross-platform symlink creation (Unix `symlink`, Windows `symlink_file` / `symlink_dir` fallback).
pub fn create_symlink(target: &str, dst: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, dst)?;
        Ok(())
    }
    #[cfg(windows)]
    {
        let target_p = Path::new(target);
        let is_dir = dst.parent().map(|p| p.join(target_p).is_dir()).unwrap_or(false);
        if is_dir {
            std::os::windows::fs::symlink_dir(target_p, dst)?;
        } else {
            std::os::windows::fs::symlink_file(target_p, dst)?;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (target, dst);
        bail!("symlinks are not supported on this platform");
    }
}

pub const SIG_MAGIC: &[u8; 4] = b"SIG1";
pub const SIG_BLOCK_LEN: usize = 100; // 4B magic + 32B pubkey + 64B Ed25519 signature

/// Canonical signed payload: BLAKE3 over `(header_bytes || man_comp || dtab_comp || btab_bytes)`.
/// Binds every header flag, chunk hash, file hash, symlink, permission mode, AND block offset/size!
pub fn signing_digest(hdr: &[u8], meta_and_btab: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"CPX5-ED25519-V1\0");
    h.update(hdr);
    h.update(meta_and_btab);
    *h.finalize().as_bytes()
}

pub fn generate_keypair(priv_path: &Path, pub_path: &Path) -> Result<()> {
    let mut csprng = rand_core::OsRng;
    let sk = SigningKey::generate(&mut csprng);
    let vk = sk.verifying_key();

    let priv_hex = hex_encode(sk.as_bytes());
    let pub_hex = hex_encode(vk.as_bytes());

    let mut pf = File::create(priv_path).with_context(|| format!("create {}", priv_path.display()))?;
    pf.write_all(format!("cpx5-ed25519-secret-v1:{priv_hex}\n").as_bytes())?;
    set_file_mode(&pf, 0o600)?;

    fs::write(pub_path, format!("cpx5-ed25519-public-v1:{pub_hex}\n"))
        .with_context(|| format!("write {}", pub_path.display()))?;
    Ok(())
}

pub fn load_signing_key(path: &Path) -> Result<SigningKey> {
    let text = fs::read_to_string(path).with_context(|| format!("read secret key {}", path.display()))?;
    let hex = text
        .trim()
        .strip_prefix("cpx5-ed25519-secret-v1:")
        .context("invalid secret key header (expected cpx5-ed25519-secret-v1:...)")?;
    let bytes = hex_decode_32(hex)?;
    Ok(SigningKey::from_bytes(&bytes))
}

pub fn load_verifying_key(path: &Path) -> Result<VerifyingKey> {
    let text = fs::read_to_string(path).with_context(|| format!("read public key {}", path.display()))?;
    let hex = text
        .trim()
        .strip_prefix("cpx5-ed25519-public-v1:")
        .context("invalid public key header (expected cpx5-ed25519-public-v1:...)")?;
    let bytes = hex_decode_32(hex)?;
    VerifyingKey::from_bytes(&bytes).map_err(|e| anyhow::anyhow!("invalid Ed25519 public key: {e}"))
}

pub fn sign_block(sk: &SigningKey, digest: &[u8; 32]) -> [u8; SIG_BLOCK_LEN] {
    let vk = sk.verifying_key();
    let sig: Signature = sk.sign(digest);
    let mut out = [0u8; SIG_BLOCK_LEN];
    out[0..4].copy_from_slice(SIG_MAGIC);
    out[4..36].copy_from_slice(vk.as_bytes());
    out[36..100].copy_from_slice(&sig.to_bytes());
    out
}

pub fn verify_block(expected_vk: &VerifyingKey, sig_block: &[u8], digest: &[u8; 32]) -> Result<()> {
    if sig_block.len() != SIG_BLOCK_LEN || &sig_block[0..4] != SIG_MAGIC {
        bail!("archive is missing valid Ed25519 signature block");
    }
    let embedded_pk: [u8; 32] = sig_block[4..36].try_into()?;
    if embedded_pk != expected_vk.to_bytes() {
        bail!("archive was signed by a different Ed25519 public key");
    }
    let sig_bytes: [u8; 64] = sig_block[36..100].try_into()?;
    let sig = Signature::from_bytes(&sig_bytes);
    expected_vk
        .verify(digest, &sig)
        .map_err(|_| anyhow::anyhow!("Ed25519 signature verification FAILED (archive header/manifest tampered!)"))?;
    Ok(())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

fn hex_decode_32(s: &str) -> Result<[u8; 32]> {
    if s.len() != 64 {
        bail!("expected 64 hex chars, got {}", s.len());
    }
    let mut out = [0u8; 32];
    let b = s.as_bytes();
    for i in 0..32 {
        let hi = hex_val(b[i * 2])?;
        let lo = hex_val(b[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_val(c: u8) -> Result<u8> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => bail!("invalid hex character"),
    }
}

/// Attempt zero-copy Copy-on-Write file clone (`clonefile` on macOS APFS, `FICLONE` on Linux Btrfs/XFS).
/// Returns `Ok(true)` if CoW clone succeeded, `Ok(false)` if unsupported on this filesystem (caller falls back to copy).
#[cfg(target_os = "macos")]
pub fn try_reflink_file(src: &Path, dst: &Path) -> Result<bool> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    extern "C" {
        fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32) -> libc::c_int;
    }
    let _ = fs::remove_file(dst);
    let c_src = CString::new(src.as_os_str().as_bytes())?;
    let c_dst = CString::new(dst.as_os_str().as_bytes())?;
    let rc = unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) };
    if rc == 0 {
        Ok(true)
    } else {
        Ok(false)
    }
}

#[cfg(target_os = "linux")]
pub fn try_reflink_file(src: &Path, dst: &Path) -> Result<bool> {
    use std::os::unix::io::AsRawFd;
    const FICLONE: libc::c_ulong = 0x4004_9409;
    let sf = File::open(src)?;
    let df = File::create(dst)?;
    let rc = unsafe { libc::ioctl(df.as_raw_fd(), FICLONE as _, sf.as_raw_fd()) };
    if rc == 0 {
        Ok(true)
    } else {
        let _ = fs::remove_file(dst);
        Ok(false)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn try_reflink_file(_src: &Path, _dst: &Path) -> Result<bool> {
    Ok(false)
}
