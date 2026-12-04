//! Ed25519 manifest & archive-table signing (`CPX5` detached/inline 96-byte footer)
//! and OS copy-on-write (CoW) reflink helpers (`clonefile` on macOS APFS, `FICLONE` on Linux Btrfs/XFS).

use anyhow::{bail, Context, Result};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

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
    pf.set_permissions(fs::Permissions::from_mode(0o600))?;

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
