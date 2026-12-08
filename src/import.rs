//! Zero-friction archive importer: convert existing `.tar`, `.tar.gz`/`.tgz`, `.tar.zst`/`.tzst`,
//! or `.zip` release archives directly into canonical `CPX5` `.cpk` archives without changing build scripts!
//!
//! Uses pure-Rust decoders (`tar`, `flate2`, `zstd`, `zip`) with strict path-traversal rejection
//! (`..`, leading `/`, Windows prefixes) before staging into a temporary directory and delegating
//! to `create_full`.

use anyhow::{bail, Context, Result};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use crate::archive::{create_full, CreateOpts};
use crate::crypto_fs::{create_symlink, set_path_mode, set_path_mtime};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportFormat {
    Tar,
    TarGz,
    TarZst,
    Zip,
}

fn detect_format(path: &Path) -> Result<ImportFormat> {
    let lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        return Ok(ImportFormat::TarGz);
    }
    if lower.ends_with(".tar.zst") || lower.ends_with(".tzst") || lower.ends_with(".pkg.tar.zst") {
        return Ok(ImportFormat::TarZst);
    }
    if lower.ends_with(".tar") {
        return Ok(ImportFormat::Tar);
    }
    if lower.ends_with(".zip") {
        return Ok(ImportFormat::Zip);
    }
    // Fallback: sniff magic bytes
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut magic = [0u8; 6];
    let n = f.read(&mut magic)?;
    if n >= 4 && &magic[..4] == b"PK\x03\x04" {
        return Ok(ImportFormat::Zip);
    }
    if n >= 2 && magic[0] == 0x1F && magic[1] == 0x8B {
        return Ok(ImportFormat::TarGz);
    }
    if n >= 4 && magic[..4] == [0x28, 0xB5, 0x2F, 0xFD] {
        return Ok(ImportFormat::TarZst);
    }
    bail!(
        "unsupported import archive format for {} (supported: .tar, .tar.gz, .tgz, .tar.zst, .tzst, .zip)",
        path.display()
    );
}

fn sanitize_rel_path(raw: &Path) -> Result<Option<PathBuf>> {
    let mut clean = PathBuf::new();
    for comp in raw.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(p) => {
                if p.to_string_lossy().contains('\0') {
                    bail!("NUL byte in archive entry path");
                }
                clean.push(p);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("unsafe path in input archive: {}", raw.display());
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Ok(None);
    }
    Ok(Some(clean))
}

fn unpack_tar_reader<R: Read>(reader: R, dst_dir: &Path) -> Result<usize> {
    let mut ar = tar::Archive::new(reader);
    ar.set_preserve_permissions(false);
    let mut count = 0usize;
    let mut deferred_dirs: Vec<(PathBuf, u32, Option<i64>)> = Vec::new();

    for entry in ar.entries().context("read tar entries")? {
        let mut entry = entry.context("read tar entry")?;
        let raw_path = entry.path().context("read tar entry path")?.into_owned();
        let Some(rel) = sanitize_rel_path(&raw_path)? else {
            continue;
        };
        let dst = dst_dir.join(&rel);
        let etype = entry.header().entry_type();
        let mode = entry.header().mode().unwrap_or(0o644) & 0o7777;
        let mtime = entry.header().mtime().ok().map(|t| t as i64);

        if etype.is_dir() {
            fs::create_dir_all(&dst)?;
            deferred_dirs.push((dst, mode, mtime));
            count += 1;
        } else if etype.is_symlink() {
            let target = entry
                .link_name()
                .context("read tar symlink target")?
                .context("tar symlink missing target")?;
            if let Some(p) = dst.parent() {
                fs::create_dir_all(p)?;
            }
            let _ = fs::remove_file(&dst);
            create_symlink(&target.to_string_lossy(), &dst)?;
            if let Some(mt) = mtime {
                let _ = set_path_mtime(&dst, mt);
            }
            count += 1;
        } else if etype.is_file() {
            if let Some(p) = dst.parent() {
                fs::create_dir_all(p)?;
            }
            let mut out = File::create(&dst).with_context(|| format!("create {}", dst.display()))?;
            io::copy(&mut entry, &mut out)?;
            drop(out);
            let _ = set_path_mode(&dst, mode);
            if let Some(mt) = mtime {
                let _ = set_path_mtime(&dst, mt);
            }
            count += 1;
        } else if etype.is_hard_link() {
            let target_raw = entry
                .link_name()
                .context("read tar hardlink target")?
                .context("tar hardlink missing target")?;
            if let Some(target_rel) = sanitize_rel_path(&target_raw)? {
                let src_p = dst_dir.join(target_rel);
                if src_p.is_file() {
                    if let Some(p) = dst.parent() {
                        fs::create_dir_all(p)?;
                    }
                    fs::copy(&src_p, &dst)?;
                    let _ = set_path_mode(&dst, mode);
                    if let Some(mt) = mtime {
                        let _ = set_path_mtime(&dst, mt);
                    }
                    count += 1;
                }
            }
        }
    }
    for (d, m, mt_opt) in deferred_dirs.into_iter().rev() {
        let _ = set_path_mode(&d, m);
        if let Some(mt) = mt_opt {
            let _ = set_path_mtime(&d, mt);
        }
    }
    Ok(count)
}

fn unpack_zip_file(src_path: &Path, dst_dir: &Path) -> Result<usize> {
    let f = File::open(src_path).with_context(|| format!("open {}", src_path.display()))?;
    let mut za = zip::ZipArchive::new(f).context("open zip archive")?;
    let mut count = 0usize;
    let mut deferred_dirs: Vec<(PathBuf, u32)> = Vec::new();

    for i in 0..za.len() {
        let mut zf = za.by_index(i).context("read zip entry")?;
        let raw_name = zf.name().to_owned();
        let Some(rel) = sanitize_rel_path(Path::new(&raw_name))? else {
            continue;
        };
        let dst = dst_dir.join(&rel);
        let unix_mode = zf.unix_mode();
        let is_symlink = unix_mode.map(|m| (m & 0o170000) == 0o120000).unwrap_or(false);

        if zf.is_dir() {
            fs::create_dir_all(&dst)?;
            if let Some(m) = unix_mode {
                deferred_dirs.push((dst, m & 0o7777));
            }
            count += 1;
        } else if is_symlink {
            let mut target_s = String::new();
            zf.read_to_string(&mut target_s)?;
            if let Some(p) = dst.parent() {
                fs::create_dir_all(p)?;
            }
            let _ = fs::remove_file(&dst);
            create_symlink(&target_s, &dst)?;
            count += 1;
        } else {
            if let Some(p) = dst.parent() {
                fs::create_dir_all(p)?;
            }
            let mut out = File::create(&dst).with_context(|| format!("create {}", dst.display()))?;
            io::copy(&mut zf, &mut out)?;
            drop(out);
            if let Some(m) = unix_mode {
                let perm = m & 0o7777;
                if perm != 0 {
                    let _ = set_path_mode(&dst, perm);
                }
            }
            count += 1;
        }
    }
    for (d, m) in deferred_dirs.into_iter().rev() {
        if m != 0 {
            let _ = set_path_mode(&d, m);
        }
    }
    Ok(count)
}

/// Import an existing `.tar`, `.tar.gz`/`.tgz`, `.tar.zst`/`.tzst`, or `.zip` archive directly into a
/// canonical `CPX5` `.cpk` archive.
///
/// If `strip_components > 0`, strips leading directory components when unpacking (useful when importing
/// GitHub/upstream release tarballs that wrap files inside a single `foo-1.2.3/` top-level directory).
pub fn import_archive(
    src_archive: &Path,
    out_cpk: &Path,
    opts: CreateOpts,
    strip_top_dir: bool,
) -> Result<(ImportFormat, usize)> {
    let fmt = detect_format(src_archive)?;
    let pid = std::process::id();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let stage_dir = std::env::temp_dir().join(format!("canonpack-import-{pid}-{nonce}"));
    fs::create_dir_all(&stage_dir)?;

    let res = (|| -> Result<(ImportFormat, usize)> {
        let n = match fmt {
            ImportFormat::Tar => {
                let f = File::open(src_archive)?;
                unpack_tar_reader(f, &stage_dir)?
            }
            ImportFormat::TarGz => {
                let f = File::open(src_archive)?;
                let gz = flate2::read::GzDecoder::new(f);
                unpack_tar_reader(gz, &stage_dir)?
            }
            ImportFormat::TarZst => {
                let f = File::open(src_archive)?;
                let zd = zstd::stream::read::Decoder::new(f)?;
                unpack_tar_reader(zd, &stage_dir)?
            }
            ImportFormat::Zip => unpack_zip_file(src_archive, &stage_dir)?,
        };
        let pack_root = if strip_top_dir {
            let entries: Vec<PathBuf> = fs::read_dir(&stage_dir)?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .collect();
            if entries.len() == 1 && entries[0].is_dir() {
                entries[0].clone()
            } else {
                stage_dir.clone()
            }
        } else {
            stage_dir.clone()
        };
        create_full(&pack_root, out_cpk, opts)?;
        Ok((fmt, n))
    })();

    let _ = fs::remove_dir_all(&stage_dir);
    res
}
