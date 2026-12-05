use anyhow::{bail, Result};
use canonpack::{
    apply_diff, create_diff, create_full, extract_full, generate_keypair, sync_from_source,
    verify_archive, CreateOpts, ExtractOpts,
};
use std::path::{Path, PathBuf};

fn usage(bin: &str) -> ! {
    eprintln!(
        "canonpack — Address-Invariant Canonical Binary Archiver, FastCDC HTTP Range Sync & Signed Delta Distributor\n\n\
         Usage:\n\
         \x20 {bin} keygen                                                                <secret.key> <public.pub>\n\
         \x20 {bin} [-lN] [-tN] [-bN] [--cdc[=KB]] [--elf-canon] [--dict-chunks] [--sign KEY] c <src_dir> <arc.cpk>\n\
         \x20 {bin} [-tN] [--pubkey PUB] [--reflink] [--atomic]                           d      <arc.cpk> <out_dir>\n\
         \x20 {bin} [-tN] [--base DIR] [--pubkey PUB] [--reflink] [--atomic]              sync   <url_or_path.cpk> <out_dir>\n\
         \x20 {bin} [-lN] [-tN] [--sign KEY]                                              diff   <old_dir> <new_dir> <upd.cpk>\n\
         \x20 {bin} [-tN] [--pubkey PUB] [--reflink] [--atomic]                           apply  <old_dir> <upd.cpk> <out_dir>\n\
         \x20 {bin} [-tN] [--pubkey PUB]                                                  verify <arc.cpk>\n\n\
         Options:\n\
         \x20 -lN           zstd compression level (default 19 for c, 9 for diff)\n\
         \x20 -tN           worker threads (default 4)\n\
         \x20 -bN           block size in KiB if >= 64 (e.g. -b1024 = 1 MiB) or MiB if < 64 (e.g. -b8 = 8 MiB)\n\
         \x20 --cdc[=KB]    enable FastCDC content-defined chunking (default 32 KiB avg, 1 MiB blocks)\n\
         \x20 --elf-canon   address-invariant ELF64 (x86-64/ARM64), Mach-O ARM64 & PE32+ canonicalization before chunking\n\
         \x20 --dict-chunks hybrid zone layout: per-stripe predecessor self-dicts for .text/.rodata/.eh_frame + solid metadata\n\
         \x20 --fn-order    order-invariant BWT-style function-level .text sorting (OFS1; survives LTO/PGO/BOLT/CGU reordering)\n\
         \x20 --base DIR    existing installed directory to reuse chunks from during `sync`\n\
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
    let mut base_dir: Option<PathBuf> = None;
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
        } else if a == "--base" {
            if i + 1 >= args.len() { usage(bin); }
            base_dir = Some(PathBuf::from(&args[i + 1]));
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

    let extract_opts = ExtractOpts { pubkey: pubkey.clone(), reflink, atomic, progress: None };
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
                sign_key,
            };
            create_full(Path::new(src), Path::new(out), opts)?;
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
            create_diff(Path::new(old), Path::new(new), Path::new(out), level.unwrap_or(9), sign_key.as_deref())?;
        }
        ("apply", [old, upd, out]) => {
            apply_diff(Path::new(old), Path::new(upd), Path::new(out), &extract_opts)?;
        }
        ("verify", [arc]) => {
            let msg = verify_archive(Path::new(arc), pubkey.as_deref())?;
            println!("{msg}");
        }
        _ => bail!("invalid command or arguments; run `{bin}` with no args for usage"),
    }
    Ok(())
}
