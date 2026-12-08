use anyhow::{bail, Result};
use canonpack::{
    apply_diff, create_diff_with_opts, create_full, extract_full, generate_keypair, import_archive,
    sync_from_source, verify_archive, CreateOpts, ExtractOpts,
};
use std::path::{Path, PathBuf};

fn usage(bin: &str) -> ! {
    eprintln!(
        "canonpack — Address-Invariant Canonical Binary Archiver, FastCDC HTTP Range Sync & Signed Delta Distributor\n\n\
         Usage:\n\
         \x20 {bin} keygen                                                                <secret.key> <public.pub>\n\
         \x20 {bin} [-lN] [-tN] [-bN] [--cdc[=KB]] [--elf-canon] [--dict-chunks] [--sign KEY] c <src_dir> <arc.cpk>\n\
         \x20 {bin} [-lN] [-tN] [-bN] [--cdc[=KB]] [--dict-chunks] [--fn-order] [--strip-top] [--sign KEY] import <in.tar.gz|tar.zst|zip> <out.cpk>\n\
         \x20 {bin} [-tN] [--pubkey PUB] [--prefix DIR] [--reflink] [--atomic]              d      <arc.cpk> <out_dir>\n\
         \x20 {bin} [-tN] [--base DIR] [--prefix DIR] [--pubkey PUB] [--reflink] [--atomic] sync   <url_or_path.cpk> <out_dir>\n\
         \x20 {bin} [-lN] [-tN] [--sign KEY]                                              diff   <old_dir> <new_dir> <upd.cpk>\n\
         \x20 {bin} [-tN] [--pubkey PUB] [--reflink] [--atomic]                           apply  <old_dir> <upd.cpk> <out_dir>\n\
         \x20 {bin} [-tN] [--pubkey PUB]                                                  verify <arc.cpk>\n\
         \x20 {bin} [-tN] [--pubkey PUB] [--reflink]                                      self-update [url_or_path.cpk]\n\
         \x20 {bin} --version\n\n\
         Options:\n\
         \x20 -lN           zstd compression level (default 19 for c, 9 for diff)\n\
         \x20 -tN           worker threads (default 4)\n\
         \x20 -bN           block size in KiB if >= 64 (e.g. -b1024 = 1 MiB) or MiB if < 64 (e.g. -b8 = 8 MiB)\n\
         \x20 --cdc[=KB]    enable FastCDC content-defined chunking (default 32 KiB avg, 1 MiB blocks)\n\
         \x20 --elf-canon   address-invariant ELF64 (x86-64/ARM64), Mach-O ARM64 & PE32+ canonicalization before chunking\n\
         \x20 --dict-chunks hybrid zone layout: per-stripe predecessor self-dicts for .text/.rodata/.eh_frame + solid metadata\n\
         \x20 --fn-order       order-invariant lexicographic function & unwind sorting (survives LTO/PGO/BOLT/CGU reordering)\n\
         \x20 --preserve-mtime preserve file & directory modification timestamps (`mtime`, opt-in so default archives stay deterministic)\n\
         \x20 --strip-top      strip single top-level wrapper directory during `import`\n\
         \x20 --base DIR    existing installed directory to reuse chunks from during `sync`\n\
         \x20 --prefix DIR  extract/sync ONLY entries under subtree DIR (stripping DIR/ prefix; enables universal multi-OS .cpk!)\n\
         \x20 --sign KEY    sign archive header + manifest + block table with Ed25519 secret key\n\
         \x20 --pubkey PUB  require & verify Ed25519 signature against public key before extracting/syncing\n\
         \x20 --reflink     use zero-copy CoW clones (clonefile on APFS, FICLONE on Btrfs/XFS) with automatic copy fallback\n\
         \x20 --atomic      stage into sibling temp dir, verify completely, then atomically swap into <out_dir>"
    );
    std::process::exit(1);
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let bin = args.first().map(String::as_str).unwrap_or("canonpack");
    let mut level: Option<i32> = None;
    let mut threads: usize = 4;
    let mut block_bytes: Option<usize> = None;
    let mut cdc_avg_kb: usize = 0;
    let mut elf_canon = false;
    let mut dict_chunks = false;
    let mut order_invariant = false;
    let mut preserve_mtime = false;
    let mut strip_top = false;
    let mut base_dir: Option<PathBuf> = None;
    let mut prefix: Option<String> = None;
    let mut sign_key: Option<PathBuf> = None;
    let mut pubkey: Option<PathBuf> = None;
    let mut reflink = false;
    let mut atomic = false;

    let mut i = 1;
    while i < args.len() && args[i].starts_with('-') {
        let a = args[i].as_str();
        if let Some(v) = a.strip_prefix("-l") {
            level = Some(v.parse()?);
            i += 1;
        } else if let Some(v) = a.strip_prefix("-t") {
            threads = v.parse()?;
            i += 1;
        } else if let Some(v) = a.strip_prefix("-b") {
            let n: usize = v.parse()?;
            block_bytes = Some(if n >= 64 { n << 10 } else { n << 20 });
            i += 1;
        } else if a == "--cdc" {
            cdc_avg_kb = 32;
            i += 1;
        } else if let Some(v) = a.strip_prefix("--cdc=") {
            cdc_avg_kb = v.parse()?;
            i += 1;
        } else if a == "--elf-canon" {
            elf_canon = true;
            i += 1;
        } else if a == "--dict-chunks" {
            dict_chunks = true;
            elf_canon = true;
            if cdc_avg_kb == 0 {
                cdc_avg_kb = 16;
            }
            i += 1;
        } else if a == "--fn-order" || a == "--order-invariant" {
            order_invariant = true;
            dict_chunks = true;
            elf_canon = true;
            if cdc_avg_kb == 0 {
                cdc_avg_kb = 8;
            }
            i += 1;
        } else if a == "--preserve-mtime" {
            preserve_mtime = true;
            i += 1;
        } else if a == "--strip-top" {
            strip_top = true;
            i += 1;
        } else if a == "--base" {
            if i + 1 >= args.len() { usage(bin); }
            base_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else if a == "--prefix" {
            if i + 1 >= args.len() { usage(bin); }
            prefix = Some(args[i + 1].clone());
            i += 2;
        } else if a == "--sign" {
            if i + 1 >= args.len() { usage(bin); }
            sign_key = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else if a == "--pubkey" {
            if i + 1 >= args.len() { usage(bin); }
            pubkey = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else if a == "--reflink" || a == "--reflink=auto" {
            reflink = true;
            i += 1;
        } else if a == "--atomic" {
            atomic = true;
            i += 1;
        } else if a == "--version" || a == "-V" {
            println!("canonpack {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        } else {
            usage(bin);
        }
    }

    if i >= args.len() {
        usage(bin);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build_global()
        .ok();

    let extract_opts = ExtractOpts { pubkey: pubkey.clone(), reflink, atomic, prefix, progress: None };
    let cmd = args[i].as_str();
    let rest = &args[i + 1..];

    match (cmd, rest) {
        ("keygen", [sk, pk]) => {
            generate_keypair(Path::new(sk), Path::new(pk))?;
            println!("Generated Ed25519 keypair: secret={sk} (0600), public={pk}");
        }
        ("c", [src, out]) => {
            let def_blk = if cdc_avg_kb > 0 { 1 << 20 } else { 8 << 20 };
            let opts = CreateOpts {
                level: level.unwrap_or(19),
                block_bytes: block_bytes.unwrap_or(def_blk),
                cdc_avg_kb,
                elf_canon,
                dict_chunks,
                order_invariant,
                preserve_mtime,
                sign_key,
            };
            create_full(Path::new(src), Path::new(out), opts)?;
        }
        ("import", [src_arc, out]) => {
            let def_blk = if cdc_avg_kb > 0 { 1 << 20 } else { 8 << 20 };
            let opts = CreateOpts {
                level: level.unwrap_or(19),
                block_bytes: block_bytes.unwrap_or(def_blk),
                cdc_avg_kb,
                elf_canon,
                dict_chunks,
                order_invariant,
                preserve_mtime,
                sign_key,
            };
            let (fmt, count) = import_archive(Path::new(src_arc), Path::new(out), opts, strip_top)?;
            let out_sz = std::fs::metadata(out).map(|m| m.len()).unwrap_or(0);
            println!(
                "IMPORT OK ({fmt:?}, {count} entries) -> {out} ({out_sz} B, {:.2} MB)",
                out_sz as f64 / 1e6
            );
        }
        ("d", [arc, out]) => {
            extract_full(Path::new(arc), Path::new(out), &extract_opts)?;
        }
        ("sync", [src, out]) => {
            let stats = sync_from_source(src, base_dir.as_deref(), Path::new(out), &extract_opts)?;
            println!(
                "SYNC OK{}: downloaded={} B ({:.2} MB) in {} reqs | reused={}/{} chunks ({:.2} MB raw, {} reflinks) | fetched={}/{} blocks",
                if stats.sig_verified { " [ED25519 VERIFIED]" } else { "" },
                stats.archive_bytes_downloaded,
                stats.archive_bytes_downloaded as f64 / 1e6,
                stats.http_requests,
                stats.reused_chunks,
                stats.total_chunks,
                stats.reused_raw_bytes as f64 / 1e6,
                stats.reflinked_files,
                stats.fetched_blocks,
                stats.total_blocks
            );
        }
        ("diff", [old, new, out]) => {
            create_diff_with_opts(
                Path::new(old),
                Path::new(new),
                Path::new(out),
                level.unwrap_or(9),
                sign_key.as_deref(),
                preserve_mtime,
            )?;
        }
        ("apply", [old, upd, out]) => {
            apply_diff(Path::new(old), Path::new(upd), Path::new(out), &extract_opts)?;
        }
        ("verify", [arc]) => {
            let msg = verify_archive(Path::new(arc), pubkey.as_deref())?;
            println!("{msg}");
        }
        ("self-update", []) => {
            let url = default_self_update_url()?;
            run_self_update(&url, &extract_opts, true)?;
        }
        ("self-update", [src]) => {
            run_self_update(src, &extract_opts, false)?;
        }
        _ => bail!("invalid command or arguments; run `{bin}` with no args for usage"),
    }
    Ok(())
}

/// Official `canonpack` release Ed25519 public key (embedded at compile time from `release.pub`).
/// Default `canonpack self-update` verifies official GitHub Releases against this key automatically!
const OFFICIAL_RELEASE_PUBKEY: &[u8] = include_bytes!("../release.pub");

fn self_update_platform_prefix() -> Result<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Ok("linux-x86_64"),
        ("linux", "aarch64") => Ok("linux-aarch64"),
        ("macos", "aarch64") => Ok("darwin-arm64"),
        ("windows", "x86_64") => Ok("windows-x86_64"),
        (os, arch) => bail!("no prebuilt self-update platform prefix for {os}/{arch}"),
    }
}

fn default_self_update_url() -> Result<String> {
    let _ = self_update_platform_prefix()?;
    Ok("https://github.com/caueguerra/canonpack/releases/latest/download/canonpack.cpk".to_owned())
}

fn run_self_update(src: &str, opts: &ExtractOpts, use_default_pubkey: bool) -> Result<()> {
    use anyhow::Context;
    let exe_path = std::env::current_exe().context("resolve current executable path")?;
    let exe_canon = exe_path.canonicalize().unwrap_or_else(|_| exe_path.clone());
    let parent = exe_canon
        .parent()
        .context("current executable has no parent directory")?;
    let bin_name = if cfg!(windows) { "canonpack.exe" } else { "canonpack" };
    let platform_prefix = match opts.prefix.as_deref() {
        Some(p) => p.to_owned(),
        None => self_update_platform_prefix()?.to_owned(),
    };

    // Build a tiny isolated base dir containing only our current binary under its canonical name
    // so `sync` indexes just the executable (fast, never scans the whole /usr/local/bin!).
    let pid = std::process::id();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let stage_root = parent.join(format!(".canonpack-self-update-{pid}-{nonce}"));
    let base_dir = stage_root.join("base");
    let out_dir = stage_root.join("new");
    std::fs::create_dir_all(&base_dir)
        .with_context(|| format!("create self-update staging dir in {}", parent.display()))?;

    let cleanup = || {
        let _ = std::fs::remove_dir_all(&stage_root);
    };

    let res: Result<()> = (|| {
        // Hardlink (zero-copy) or copy current executable into base_dir/canonpack
        let base_bin = base_dir.join(bin_name);
        if std::fs::hard_link(&exe_canon, &base_bin).is_err() {
            std::fs::copy(&exe_canon, &base_bin).context("copy current binary to staging base")?;
        }

        // If updating from official GitHub Releases without an explicit `--pubkey`, verify against
        // the embedded official Ed25519 release public key automatically!
        let effective_pubkey = match opts.pubkey.clone() {
            Some(p) => Some(p),
            None if use_default_pubkey => {
                let pk_path = stage_root.join("official-release.pub");
                std::fs::write(&pk_path, OFFICIAL_RELEASE_PUBKEY)
                    .context("stage embedded release public key")?;
                Some(pk_path)
            }
            None => None,
        };

        // Always enable whole-file short-circuit reuse (`reflink: true`, falls back to fs::copy)
        // so running `canonpack self-update` when already up to date fetches 0 payload blocks!
        let sync_opts = ExtractOpts {
            pubkey: effective_pubkey,
            reflink: true,
            atomic: false,
            prefix: Some(platform_prefix.clone()),
            progress: None,
        };
        let stats = sync_from_source(src, Some(&base_dir), &out_dir, &sync_opts).map_err(|e| {
            let msg = format!("{e:#}");
            if msg.contains("unsupported CPX5 feature flags")
                || msg.contains("unsupported CPX5 version")
                || msg.contains("requires a newer canonpack version")
            {
                anyhow::anyhow!(
                    "{e}\n\nhint: the latest release uses a newer CPX5 archive format than this binary (v{}).\n      Upgrade directly via `cargo install canonpack --force` or download the latest release from:\n      https://github.com/caueguerra/canonpack/releases/latest",
                    env!("CARGO_PKG_VERSION")
                )
            } else {
                e
            }
        })?;
        let new_bin = out_dir.join(bin_name);
        if !new_bin.is_file() {
            bail!("self-update archive did not contain `{platform_prefix}/{bin_name}`");
        }

        if stats.fetched_blocks == 0 {
            println!(
                "SELF-UPDATE: already up to date{} ({}) | verified manifest in {} reqs ({:.2} MB), 0 payload blocks fetched",
                if stats.sig_verified { " [ED25519 VERIFIED]" } else { "" },
                exe_canon.display(),
                stats.http_requests,
                stats.archive_bytes_downloaded as f64 / 1e6,
            );
            return Ok(());
        }

        // Atomic replace of the running executable (Unix rename replaces inode cleanly; Windows moves old aside first).
        #[cfg(unix)]
        {
            std::fs::rename(&new_bin, &exe_canon)
                .with_context(|| format!("replace {}", exe_canon.display()))?;
        }
        #[cfg(windows)]
        {
            let old_backup = parent.join(format!(".canonpack-old-{pid}-{nonce}.exe"));
            std::fs::rename(&exe_canon, &old_backup)
                .with_context(|| format!("move old executable aside at {}", exe_canon.display()))?;
            if let Err(e) = std::fs::rename(&new_bin, &exe_canon) {
                let _ = std::fs::rename(&old_backup, &exe_canon);
                return Err(e).with_context(|| format!("install new executable at {}", exe_canon.display()));
            }
            let _ = std::fs::remove_file(&old_backup);
        }

        println!(
            "SELF-UPDATE OK{}: {} | downloaded={} B ({:.2} MB) in {} reqs | reused={}/{} chunks ({:.2} MB raw)",
            if stats.sig_verified { " [ED25519 VERIFIED]" } else { "" },
            exe_canon.display(),
            stats.archive_bytes_downloaded,
            stats.archive_bytes_downloaded as f64 / 1e6,
            stats.http_requests,
            stats.reused_chunks,
            stats.total_chunks,
            stats.reused_raw_bytes as f64 / 1e6,
        );
        Ok(())
    })();

    cleanup();
    res
}
