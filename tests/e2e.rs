//! Integration tests for `canonpack` (`CPX5`):
//!   - Full archive create / verify / extract (multi-chunk ELF BCJ, dedup, symlinks, empty dirs/files)
//!   - FastCDC `--cdc=32` archive + real local HTTP/1.1 Range `sync` from an older installed directory
//!     (including skipped-version sync v1 -> v3 and zero-base fresh HTTP install!)
//!   - Explicit zero-cache `diff` / `apply` + wrong-base rejection before creating target dir
//!   - Corruption detection on `verify` and `d`

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

fn test_file_mode(m: &fs::Metadata) -> u32 {
    canonpack::crypto_fs::file_mode(m)
}

#[cfg(unix)]
fn test_symlink(target: &str, dst: &Path) {
    canonpack::crypto_fs::create_symlink(target, dst).unwrap();
}

fn test_set_mode(p: &Path, mode: u32) {
    canonpack::crypto_fs::set_path_mode(p, mode).unwrap();
}

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_canonpack"))
}

fn temp_dir(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("canonpack_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn make_fake_elf(seed: u8, size: usize) -> Vec<u8> {
    let mut b = vec![0u8; size];
    b[..4].copy_from_slice(b"\x7fELF");
    let mut x = 0x1234_5678u32 ^ (seed as u32);
    for i in (32..size - 16).step_by(19) {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        b[i] = if (i & 1) == 0 { 0xe8 } else { 0xe9 };
        let rel = (-(i as i32) + 64) as u32;
        b[i + 1..i + 5].copy_from_slice(&rel.to_le_bytes());
        b[i + 5..i + 9].copy_from_slice(&x.to_le_bytes());
    }
    b
}

/// Minimal threaded HTTP/1.1 Range server for testing real `canonpack sync http://...`.
/// When `support_multipart == true`, responds to multi-range requests with RFC 9110 `multipart/byteranges`;
/// when `false`, returns 200/single-range fallback behavior (like S3).
fn start_range_server_mode(
    file_path: PathBuf,
    support_multipart: bool,
) -> (u16, Arc<AtomicU64>, Arc<AtomicU64>, Arc<AtomicBool>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let bytes_sent = Arc::new(AtomicU64::new(0));
    let reqs = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));

    let bs = bytes_sent.clone();
    let rq = reqs.clone();
    let st = stop.clone();
    thread::spawn(move || {
        let data = fs::read(&file_path).unwrap();
        let total = data.len();
        while !st.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    let mut req_buf = [0u8; 8192];
                    let n = stream.read(&mut req_buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&req_buf[..n]);
                    let mut ranges: Vec<(usize, usize)> = Vec::new();
                    for line in req.lines() {
                        if let Some(rest) = line.strip_prefix("Range: bytes=").or_else(|| line.strip_prefix("range: bytes=")) {
                            for spec in rest.trim().split(',') {
                                let parts: Vec<&str> = spec.trim().split('-').collect();
                                if parts.len() == 2 {
                                    let s = parts[0].parse().unwrap_or(0);
                                    let e = if !parts[1].is_empty() {
                                        parts[1].parse().unwrap_or(total - 1)
                                    } else {
                                        total - 1
                                    };
                                    ranges.push((s, e.min(total - 1)));
                                }
                            }
                        }
                    }
                    if ranges.len() > 1 && support_multipart {
                        let boundary = "CANONPACKBOUNDARY";
                        let mut body = Vec::new();
                        for &(s, e) in &ranges {
                            let part_hdr = format!(
                                "--{boundary}\r\nContent-Type: application/octet-stream\r\nContent-Range: bytes {s}-{e}/{total}\r\n\r\n"
                            );
                            body.extend_from_slice(part_hdr.as_bytes());
                            body.extend_from_slice(&data[s..=e]);
                            body.extend_from_slice(b"\r\n");
                        }
                        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Type: multipart/byteranges; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&body);
                        bs.fetch_add(body.len() as u64, Ordering::Relaxed);
                        rq.fetch_add(1, Ordering::Relaxed);
                    } else if ranges.len() == 1 {
                        let (s, e) = ranges[0];
                        let slice = &data[s..=e];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            slice.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(slice);
                        bs.fetch_add(slice.len() as u64, Ordering::Relaxed);
                        rq.fetch_add(1, Ordering::Relaxed);
                    } else {
                        // Single-range-only server rejecting multi-range with 501 (or non-range 200)
                        if ranges.len() > 1 {
                            let _ = stream.write_all(b"HTTP/1.1 501 Not Implemented\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        } else {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&data);
                            bs.fetch_add(total as u64, Ordering::Relaxed);
                        }
                        rq.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(std::time::Duration::from_millis(2));
                }
                Err(_) => break,
            }
        }
    });
    (port, bytes_sent, reqs, stop)
}

fn start_range_server(file_path: PathBuf) -> (u16, Arc<AtomicU64>, Arc<AtomicU64>, Arc<AtomicBool>) {
    start_range_server_mode(file_path, true)
}

fn dir_snapshot(root: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    fn rec(root: &Path, cur: &Path, out: &mut Vec<(String, String)>) {
        for e in fs::read_dir(cur).unwrap() {
            let e = e.unwrap();
            let p = e.path();
            let rel = p.strip_prefix(root).unwrap().to_string_lossy().into_owned();
            let m = fs::symlink_metadata(&p).unwrap();
            if m.file_type().is_symlink() {
                out.push((rel, format!("L:{}", fs::read_link(&p).unwrap().to_string_lossy())));
            } else if m.is_dir() {
                out.push((rel, format!("D:{:o}", test_file_mode(&m))));
                rec(root, &p, out);
            } else {
                let d = fs::read(&p).unwrap();
                out.push((rel, format!("F:{:o}:{}:{}", test_file_mode(&m), d.len(), blake3::hash(&d).to_hex())));
            }
        }
    }
    rec(root, root, &mut out);
    out.sort();
    out
}

#[test]
fn full_archive_http_range_sync_and_explicit_diff() {
    let td = temp_dir("e2e");
    let v1 = td.join("v1");
    let v2 = td.join("v2");
    fs::create_dir_all(v1.join("sdk/1.0.0")).unwrap();
    fs::create_dir_all(v1.join("empty_dir")).unwrap();
    fs::create_dir_all(v2.join("sdk/1.0.1")).unwrap();
    fs::create_dir_all(v2.join("empty_dir")).unwrap();

    // 1.5 MiB pseudo-random blob (unchanged across versions -> 100% reused!)
    let mut shared = vec![0u8; 1_500_000];
    let mut s = 0x9e37_79b9u32;
    for b in &mut shared {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *b = (s >> 24) as u8;
    }
    let elf1 = make_fake_elf(1, 300_000);
    let mut elf2 = elf1.clone();
    elf2[120_000..120_032].copy_from_slice(b"CPX5_RUST_PATCHED_SECTION_OKAY!!");

    fs::write(v1.join("sdk/1.0.0/shared.bin"), &shared).unwrap();
    fs::write(v1.join("sdk/1.0.0/tool"), &elf1).unwrap();
    test_set_mode(&v1.join("sdk/1.0.0/tool"), 0o751);
    fs::write(v1.join("sdk/1.0.0/empty"), b"").unwrap();
    #[cfg(unix)]
    test_symlink("sdk/1.0.0/tool", &v1.join("current"));

    fs::write(v2.join("sdk/1.0.1/shared.bin"), &shared).unwrap();
    fs::write(v2.join("sdk/1.0.1/shared_dup.bin"), &shared).unwrap();
    fs::write(v2.join("sdk/1.0.1/tool"), &elf2).unwrap();
    test_set_mode(&v2.join("sdk/1.0.1/tool"), 0o751);
    fs::write(v2.join("sdk/1.0.1/empty"), b"").unwrap();
    fs::write(v2.join("sdk/1.0.1/changelog.txt"), b"v1.0.1\n").unwrap();
    #[cfg(unix)]
    test_symlink("sdk/1.0.1/tool", &v2.join("current"));

    // 1. Full archive (non-CDC 1 MiB blocks with ELF BCJ) + verify + extract
    let full_arc = td.join("v2_full.cpx5");
    assert!(Command::new(bin()).args(["-b1", "-l3", "-t2", "c"]).arg(&v2).arg(&full_arc).status().unwrap().success());
    let ver = Command::new(bin()).args(["-t2", "verify"]).arg(&full_arc).output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("CPX5 v5 FULL OK"));

    let out_full = td.join("out_full");
    assert!(Command::new(bin()).args(["-t2", "d"]).arg(&full_arc).arg(&out_full).status().unwrap().success());
    assert_eq!(dir_snapshot(&out_full), dir_snapshot(&v2));

    // Corruption detection
    let mut bad_bytes = fs::read(&full_arc).unwrap();
    let last = bad_bytes.len() - 5;
    bad_bytes[last] ^= 0x01;
    let corrupt = td.join("corrupt.cpx5");
    fs::write(&corrupt, &bad_bytes).unwrap();
    assert!(!Command::new(bin()).args(["-t2", "verify"]).arg(&corrupt).status().unwrap().success());

    // 2. Single-file FastCDC archive + real HTTP Range sync from v1!
    let cdc_arc = td.join("v2_cdc.cpx5");
    assert!(Command::new(bin()).args(["--cdc=32", "-b256", "-l3", "-t2", "c"]).arg(&v2).arg(&cdc_arc).status().unwrap().success());
    let cdc_len = fs::metadata(&cdc_arc).unwrap().len();
    let (port, bytes_sent, reqs, stop) = start_range_server(cdc_arc.clone());
    let url = format!("http://127.0.0.1:{port}/v2_cdc.cpx5");
    let out_sync = td.join("out_sync");
    let st = Command::new(bin()).args(["-t2", "--base"]).arg(&v1).args(["sync", &url]).arg(&out_sync).status().unwrap();
    stop.store(true, Ordering::Relaxed);
    assert!(st.success());
    assert_eq!(dir_snapshot(&out_sync), dir_snapshot(&v2));
    // Must have transferred far less than the full 1.5+ MB archive!
    let xfer = bytes_sent.load(Ordering::Relaxed);
    assert!(xfer < cdc_len / 2, "expected HTTP Range savings: xfer={xfer}, full={cdc_len}");
    assert!(reqs.load(Ordering::Relaxed) >= 1);

    // Also test single-range-only server fallback (e.g. S3 rejecting multi-range)!
    let (port_fb, _bs_fb, _rq_fb, stop_fb) = start_range_server_mode(cdc_arc.clone(), false);
    let out_sync_fb = td.join("out_sync_fb");
    let st_fb = Command::new(bin())
        .args(["-t2", "--base"])
        .arg(&v1)
        .args(["sync", &format!("http://127.0.0.1:{port_fb}/v2_cdc.cpx5")])
        .arg(&out_sync_fb)
        .status()
        .unwrap();
    stop_fb.store(true, Ordering::Relaxed);
    assert!(st_fb.success());
    assert_eq!(dir_snapshot(&out_sync_fb), dir_snapshot(&v2));

    // 3. Explicit zero-cache diff / apply + wrong-base rejection + hex-hash filename normalization (Rust/JS bundles!)
    let mut big_rlib = vec![0u8; 200_000];
    for (idx, b) in big_rlib.iter_mut().enumerate() {
        *b = ((idx.wrapping_mul(31) ^ (idx >> 5)) & 0xff) as u8;
    }
    let mut big_rlib2 = big_rlib.clone();
    big_rlib2[90_000..90_016].copy_from_slice(b"RUST_RLIB_PATCH!");
    fs::write(v1.join("sdk/1.0.0/libcore-5dac9b97830f4695.rmeta"), &big_rlib).unwrap();
    fs::write(v2.join("sdk/1.0.1/libcore-dae1bfd9e20658be.rmeta"), &big_rlib2).unwrap();

    let upd = td.join("v1_to_v2.cpx5");
    assert!(Command::new(bin()).args(["-l3", "-t2", "diff"]).arg(&v1).arg(&v2).arg(&upd).status().unwrap().success());
    assert!(fs::metadata(&upd).unwrap().len() < 35_000);
    let out_bad = td.join("out_bad");
    assert!(!Command::new(bin()).args(["-t2", "apply"]).arg(&v2).arg(&upd).arg(&out_bad).status().unwrap().success());
    assert!(!out_bad.exists(), "wrong base must fail before creating target dir");

    let out_apply = td.join("out_apply");
    assert!(Command::new(bin()).args(["-t2", "apply"]).arg(&v1).arg(&upd).arg(&out_apply).status().unwrap().success());
    assert_eq!(dir_snapshot(&out_apply), dir_snapshot(&v2));

    // 4. Ed25519 signing, verification, tamper rejection, --reflink, and --atomic live swap!
    let sk = td.join("release.key");
    let pk = td.join("release.pub");
    let other_sk = td.join("other.key");
    let other_pk = td.join("other.pub");
    assert!(Command::new(bin()).arg("keygen").arg(&sk).arg(&pk).status().unwrap().success());
    assert!(Command::new(bin()).arg("keygen").arg(&other_sk).arg(&other_pk).status().unwrap().success());

    let signed_arc = td.join("v2_signed.cpx5");
    assert!(Command::new(bin())
        .args(["--cdc=32", "-b256", "-l3", "-t2", "--sign"])
        .arg(&sk)
        .arg("c")
        .arg(&v2)
        .arg(&signed_arc)
        .status()
        .unwrap()
        .success());

    // Valid pubkey verifies cleanly
    let sv = Command::new(bin()).args(["-t2", "--pubkey"]).arg(&pk).arg("verify").arg(&signed_arc).output().unwrap();
    assert!(sv.status.success());
    assert!(String::from_utf8_lossy(&sv.stdout).contains("ED25519_VERIFIED"));

    // Wrong pubkey must be rejected
    assert!(!Command::new(bin()).args(["-t2", "--pubkey"]).arg(&other_pk).arg("verify").arg(&signed_arc).status().unwrap().success());

    // Unsigned archive must be rejected when --pubkey is required
    assert!(!Command::new(bin()).args(["-t2", "--pubkey"]).arg(&pk).arg("verify").arg(&cdc_arc).status().unwrap().success());

    // 1-bit tamper in signed manifest must fail Ed25519 verification BEFORE touching output!
    let mut tampered = fs::read(&signed_arc).unwrap();
    tampered[70] ^= 0x01;
    let tampered_arc = td.join("tampered.cpx5");
    fs::write(&tampered_arc, &tampered).unwrap();
    let live_dir = td.join("live_install");
    fs::create_dir_all(&live_dir).unwrap();
    fs::write(live_dir.join("sentinel.txt"), b"keep-me").unwrap();
    assert!(!Command::new(bin())
        .args(["-t2", "--pubkey"])
        .arg(&pk)
        .args(["--reflink", "--atomic", "d"])
        .arg(&tampered_arc)
        .arg(&live_dir)
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read(live_dir.join("sentinel.txt")).unwrap(), b"keep-me", "failed atomic extract must preserve existing live dir");

    // Signed HTTP Range sync with --reflink --atomic replaces live_dir cleanly!
    let (port2, _bs2, _rq2, stop2) = start_range_server(signed_arc.clone());
    let url2 = format!("http://127.0.0.1:{port2}/v2_signed.cpx5");
    let sync_out = Command::new(bin())
        .args(["-t2", "--base"])
        .arg(&v1)
        .arg("--pubkey")
        .arg(&pk)
        .args(["--reflink", "--atomic", "sync", &url2])
        .arg(&live_dir)
        .output()
        .unwrap();
    stop2.store(true, Ordering::Relaxed);
    assert!(sync_out.status.success(), "signed atomic sync failed: {}", String::from_utf8_lossy(&sync_out.stderr));
    let sync_stdout = String::from_utf8_lossy(&sync_out.stdout);
    assert!(sync_stdout.contains("ED25519 VERIFIED"), "{sync_stdout}");
    assert_eq!(dir_snapshot(&live_dir), dir_snapshot(&v2));
    assert!(!live_dir.join("sentinel.txt").exists());

    // Signed explicit diff + --reflink --atomic apply
    let signed_upd = td.join("v1_to_v2_signed.cpx5");
    assert!(Command::new(bin()).args(["-l3", "-t2", "--sign"]).arg(&sk).arg("diff").arg(&v1).arg(&v2).arg(&signed_upd).status().unwrap().success());
    let apply_live = td.join("apply_live");
    assert!(Command::new(bin())
        .args(["-t2", "--pubkey"])
        .arg(&pk)
        .args(["--reflink", "--atomic", "apply"])
        .arg(&v1)
        .arg(&signed_upd)
        .arg(&apply_live)
        .status()
        .unwrap()
        .success());
    assert_eq!(dir_snapshot(&apply_live), dir_snapshot(&v2));

    // 5. Address-invariant ELF64 x86-64 canonicalization (`--elf-canon`):
    //    Build two 1.2 MiB synthetic ELF64 x86-64 executables where every branch & absolute address shifts!
    let make_real_elf64 = |shift: u32| -> Vec<u8> {
        let tx_off = 0x1000usize;
        let tx_sz = 0x12_0000usize; // 1.125 MiB .text
        let ro_off = tx_off + tx_sz;
        let ro_sz = 0x2_0000usize;  // 128 KiB .rodata
        let shstr_off = ro_off + ro_sz;
        let shstr: &[u8] = b"\0.text\0.rodata\0.shstrtab\0";
        let sh_off = (shstr_off + shstr.len() + 15) & !15;
        let total = sh_off + 4 * 64;
        let mut buf = vec![0u8; total];
        // ELF64 LE x86-64 header
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; buf[5] = 1; buf[6] = 1;
        buf[16..18].copy_from_slice(&2u16.to_le_bytes());   // ET_EXEC
        buf[18..20].copy_from_slice(&62u16.to_le_bytes());  // EM_X86_64
        buf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&4u16.to_le_bytes());
        buf[62..64].copy_from_slice(&3u16.to_le_bytes());

        let tx_addr = 0x40_1000u64 + shift as u64;
        let ro_addr = tx_addr + tx_sz as u64;
        let write_sh = |buf: &mut [u8], idx: usize, name: u32, stype: u32, flags: u64, addr: u64, off: u64, sz: u64| {
            let o = sh_off + idx * 64;
            buf[o..o + 4].copy_from_slice(&name.to_le_bytes());
            buf[o + 4..o + 8].copy_from_slice(&stype.to_le_bytes());
            buf[o + 8..o + 16].copy_from_slice(&flags.to_le_bytes());
            buf[o + 16..o + 24].copy_from_slice(&addr.to_le_bytes());
            buf[o + 24..o + 32].copy_from_slice(&off.to_le_bytes());
            buf[o + 32..o + 40].copy_from_slice(&sz.to_le_bytes());
        };
        write_sh(&mut buf, 1, 1, 1, 6, tx_addr, tx_off as u64, tx_sz as u64);
        write_sh(&mut buf, 2, 7, 1, 2, ro_addr, ro_off as u64, ro_sz as u64);
        write_sh(&mut buf, 3, 15, 3, 0, 0, shstr_off as u64, shstr.len() as u64);
        buf[shstr_off..shstr_off + shstr.len()].copy_from_slice(shstr);

        // Fill .text with realistic high-entropy non-repeating x86-64 code:
        // CALL rel32 + MOV esi, abs32 + varied ALU/MOV immediate instructions so zstd cannot collapse raw `.text`!
        let mut st = 0x5555_1234u32;
        let mut p = tx_off;
        while p + 16 <= tx_off + tx_sz {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let s2 = st.wrapping_mul(2246822519).wrapping_add(3266489917);
            buf[p] = 0xE8; // CALL rel32 -> shifted target!
            let rel = ((st & 0x3FFF) as i32).wrapping_add(shift as i32);
            buf[p + 1..p + 5].copy_from_slice(&rel.to_le_bytes());
            buf[p + 5] = 0xBE; // MOV esi, imm32 (absolute .rodata VA -> shifted!)
            let abs_va = (ro_addr as u32).wrapping_add(s2 & 0x1FFF);
            buf[p + 6..p + 10].copy_from_slice(&abs_va.to_le_bytes());
            // 6-byte non-repeating instruction body: ADD eax, imm32 (05 xx xx xx xx) + RET (C3)
            buf[p + 10] = 0x05;
            let lit = (s2 & 0x000F_FFFF) | 0x8000_0000; // outside [va_lo, va_hi) so literal stays in canonical body!
            buf[p + 11..p + 15].copy_from_slice(&lit.to_le_bytes());
            buf[p + 15] = 0xC3;
            p += 16;
        }
        // Fill .rodata with 64-bit pointers into .text (shifted!)
        for o in (ro_off..ro_off + ro_sz).step_by(8) {
            let ptr = tx_addr + (((o - ro_off) as u64) & 0xFFFF);
            buf[o..o + 8].copy_from_slice(&ptr.to_le_bytes());
        }
        buf
    };

    let elf_dir1 = td.join("elf_v1");
    let elf_dir2 = td.join("elf_v2");
    fs::create_dir_all(&elf_dir1).unwrap();
    fs::create_dir_all(&elf_dir2).unwrap();
    fs::write(elf_dir1.join("prog"), make_real_elf64(0)).unwrap();
    fs::write(elf_dir2.join("prog"), make_real_elf64(0x2000)).unwrap();

    let elf_raw_arc = td.join("elf_raw.cpx5");
    let elf_can_arc = td.join("elf_can.cpx5");
    assert!(Command::new(bin()).args(["--cdc=16", "-b256", "-l3", "-t2", "c"]).arg(&elf_dir2).arg(&elf_raw_arc).status().unwrap().success());
    assert!(Command::new(bin()).args(["--cdc=16", "--elf-canon", "-b256", "-l3", "-t2", "c"]).arg(&elf_dir2).arg(&elf_can_arc).status().unwrap().success());
    let ver_can = Command::new(bin()).args(["-t2", "verify"]).arg(&elf_can_arc).output().unwrap();
    assert!(ver_can.status.success() && String::from_utf8_lossy(&ver_can.stdout).contains("ELF_CANON"));

    let out_can_d = td.join("out_can_d");
    assert!(Command::new(bin()).args(["-t2", "d"]).arg(&elf_can_arc).arg(&out_can_d).status().unwrap().success());
    assert_eq!(dir_snapshot(&out_can_d), dir_snapshot(&elf_dir2));

    let (p_raw, bs_raw, _, stop_r) = start_range_server(elf_raw_arc);
    let (p_can, bs_can, _, stop_c) = start_range_server(elf_can_arc);
    let out_sync_r = td.join("out_sync_raw");
    let out_sync_c = td.join("out_sync_can");
    assert!(Command::new(bin()).args(["-t2", "--base"]).arg(&elf_dir1).args(["sync", &format!("http://127.0.0.1:{p_raw}/raw.cpx5")]).arg(&out_sync_r).status().unwrap().success());
    let sync_can_out = Command::new(bin()).args(["-t2", "--base"]).arg(&elf_dir1).args(["sync", &format!("http://127.0.0.1:{p_can}/can.cpx5")]).arg(&out_sync_c).output().unwrap();
    assert!(sync_can_out.status.success());
    stop_r.store(true, Ordering::Relaxed);
    stop_c.store(true, Ordering::Relaxed);
    assert_eq!(dir_snapshot(&out_sync_c), dir_snapshot(&elf_dir2));
    // Canonical sync must reuse almost the entire shifted `.text` + `.rodata` body and transfer far less than raw!
    let x_raw = bs_raw.load(Ordering::Relaxed);
    let x_can = bs_can.load(Ordering::Relaxed);
    assert!(x_can < x_raw * 7 / 10, "expected --elf-canon to cut shifted-ELF sync bytes: can={x_can}, raw={x_raw} ({})", String::from_utf8_lossy(&sync_can_out.stdout));

    // Test `--dict-chunks` (hybrid trained-dictionary ELF .text/.rodata + solid metadata) round-trip & HTTP Range sync!
    let elf_dict_arc = td.join("elf_dict.cpx5");
    assert!(Command::new(bin()).args(["--cdc=8", "--dict-chunks", "-b256", "-l3", "-t2", "c"]).arg(&elf_dir2).arg(&elf_dict_arc).status().unwrap().success());
    let ver_dict = Command::new(bin()).args(["-t2", "verify"]).arg(&elf_dict_arc).output().unwrap();
    assert!(ver_dict.status.success());
    let out_dict_d = td.join("out_dict_d");
    assert!(Command::new(bin()).args(["-t2", "d"]).arg(&elf_dict_arc).arg(&out_dict_d).status().unwrap().success());
    assert_eq!(dir_snapshot(&out_dict_d), dir_snapshot(&elf_dir2));

    let (p_dict, bs_dict, _, stop_d) = start_range_server(elf_dict_arc);
    let out_sync_d = td.join("out_sync_dict");
    assert!(Command::new(bin()).args(["-t2", "--base"]).arg(&elf_dir1).args(["sync", &format!("http://127.0.0.1:{p_dict}/dict.cpx5")]).arg(&out_sync_d).status().unwrap().success());
    stop_d.store(true, Ordering::Relaxed);
    assert_eq!(dir_snapshot(&out_sync_d), dir_snapshot(&elf_dir2));
    let x_dict = bs_dict.load(Ordering::Relaxed);
    assert!(x_dict < x_raw * 7 / 10, "expected --dict-chunks to cut shifted-ELF sync bytes: dict={x_dict}, raw={x_raw}");

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn golden_v0_1_0_backward_compatibility_and_arm64_roundtrip() {
    let gdir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    let pk = gdir.join("golden.pub");
    let g_full = gdir.join("v1_full_signed.cpk");
    let g_dict = gdir.join("v2_dict_canon_signed.cpk");
    let g_diff = gdir.join("v1_to_v2_signed.cpk");

    // 1. Verify all three committed golden archives against golden.pub
    for arc in [&g_full, &g_dict, &g_diff] {
        let out = Command::new(bin()).args(["-t2", "--pubkey"]).arg(&pk).arg("verify").arg(arc).output().unwrap();
        assert!(out.status.success(), "golden verify failed on {}: {}", arc.display(), String::from_utf8_lossy(&out.stderr));
        assert!(String::from_utf8_lossy(&out.stdout).contains("ED25519_VERIFIED"));
    }

    let td = temp_dir("golden");
    let out_v1 = td.join("v1");
    let out_v2_d = td.join("v2_extract");
    let out_v2_sync = td.join("v2_sync");
    #[cfg(unix)]
    let out_v2_apply = td.join("v2_apply");

    // 2. Extract signed full v1 golden archive (contains both x86-64 and ARM64 ELF binaries!)
    assert!(Command::new(bin()).args(["-t2", "--pubkey"]).arg(&pk).args(["--atomic", "d"]).arg(&g_full).arg(&out_v1).status().unwrap().success());

    // 3. Extract signed v2 --dict-chunks golden archive (reconstructs canonical x86-64 + ARM64 ELFs!)
    assert!(Command::new(bin()).args(["-t2", "--pubkey"]).arg(&pk).args(["--atomic", "d"]).arg(&g_dict).arg(&out_v2_d).status().unwrap().success());

    // 4. Sync v1 -> v2 from the signed v2 --dict-chunks golden archive over HTTP Range!
    let (port, _bs, _rq, stop) = start_range_server(g_dict.clone());
    let sync_st = Command::new(bin())
        .args(["-t2", "--base"]).arg(&out_v1)
        .arg("--pubkey").arg(&pk)
        .args(["--reflink", "--atomic", "sync", &format!("http://127.0.0.1:{port}/v2.cpk")])
        .arg(&out_v2_sync)
        .status().unwrap();
    stop.store(true, Ordering::Relaxed);
    assert!(sync_st.success());

    // 5. Apply signed v1 -> v2 delta golden archive!
    // Note: the v0.1.0 golden delta binds exact POSIX executable modes (`0755` on `app/1.0.0/x64_bin`
    // and `arm_bin`) in `base_fp`, which Windows NTFS cannot store in `Metadata::permissions`.
    #[cfg(unix)]
    {
        assert!(Command::new(bin())
            .args(["-t2", "--pubkey"]).arg(&pk)
            .args(["--reflink", "--atomic", "apply"]).arg(&out_v1).arg(&g_diff).arg(&out_v2_apply)
            .status().unwrap().success());
    }

    // All v2 reconstruction paths (extract, HTTP Range sync, and Unix delta apply) MUST produce identical trees!
    let snap_d = dir_snapshot(&out_v2_d);
    assert_eq!(dir_snapshot(&out_v2_sync), snap_d);
    #[cfg(unix)]
    assert_eq!(dir_snapshot(&out_v2_apply), snap_d);

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn stripe_prefix_and_ecx2_multi_stripe_roundtrip() {
    // Build a >2 MiB synthetic x86-64 ELF64 binary with .text (1.6 MiB) + .rodata (0.8 MiB)
    // so `--dict-chunks` exercises >= 3 stripes of 512 KiB (FLAG_STRIPE_PREFIX) + ECX2 split-plane sidebands
    // across `c`, `verify`, `d`, and HTTP Range `sync` (both multipart and single-range fallback)!
    let td = temp_dir("stripe_ecx2");
    let make_big_x64 = |shift_bytes: usize| -> Vec<u8> {
        let tx_off = 0x1000usize;
        let tx_sz = 1_600_000usize;
        let ro_off = tx_off + tx_sz;
        let ro_sz = 800_000usize;
        let tx_va = 0x40_1000u64;
        let ro_va = tx_va + tx_sz as u64;
        // Populate .eh_frame with a real DWARF CIE (version 1, "zR", enc=0x1B) + 2,500 FDE records (> 64 KiB)
        // so EHF1 canonicalization + Per-Stripe .eh_frame CDC are exercised end-to-end!
        let eh_off = ro_off + ro_sz;
        let eh_va = ro_va + ro_sz as u64;
        let mut eh = Vec::new();
        // CIE (len=20, cie_id=0, ver=1, aug="zR\0", code_align=1, data_align=-8(0x78), ret_reg=16, aug_len=1, R=0x1B, pad)
        let cie_body: [u8; 20] = [0, 0, 0, 0, 1, b'z', b'R', 0, 1, 0x78, 16, 1, 0x1B, 0x0C, 7, 8, 0x90, 1, 0, 0];
        eh.extend_from_slice(&(cie_body.len() as u32).to_le_bytes());
        eh.extend_from_slice(&cie_body);
        for fi in 0..3200u32 {
            let rec_pos = eh.len();
            let cie_id = (rec_pos + 4) as u32;
            let fde_pc = tx_va + (fi as u64) * 320 + shift_bytes as u64;
            let pc_field_va = eh_va + (rec_pos + 8) as u64;
            let pc_rel = (fde_pc as i64 - pc_field_va as i64) as i32;
            eh.extend_from_slice(&20u32.to_le_bytes());
            eh.extend_from_slice(&cie_id.to_le_bytes());
            eh.extend_from_slice(&pc_rel.to_le_bytes());
            eh.extend_from_slice(&320u32.to_le_bytes()); // pc_range
            eh.extend_from_slice(&[0u8; 8]);             // aug_len=0 + CFA ops
        }
        eh.extend_from_slice(&0u32.to_le_bytes()); // terminator
        let eh_sz = eh.len();
        let shstr_off = eh_off + eh_sz;
        let shstr = b"\0.text\0.rodata\0.eh_frame\0.shstrtab\0";
        let shoff = (shstr_off + shstr.len() + 15) & !15;
        let total = shoff + 5 * 64;
        let mut b = vec![0u8; total];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2; b[5] = 1; b[6] = 1;
        b[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        b[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        b[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        b[58..60].copy_from_slice(&64u16.to_le_bytes());
        b[60..62].copy_from_slice(&5u16.to_le_bytes());
        b[62..64].copy_from_slice(&4u16.to_le_bytes());
        b[eh_off..eh_off + eh_sz].copy_from_slice(&eh);
        // Populate .text with CALL (0xE8), JMP (0xE9 near + far), Jcc (0x0F 0x84 near + far), RIP-rel LEA (48 8D 05), and safe ALU ops!
        for k in 0..shift_bytes {
            b[tx_off + k] = 0x90;
        }
        let mut p = tx_off + shift_bytes;
        let mut x = 0x9E37_79B9u32;
        while p + 64 < tx_off + tx_sz {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let cur_va = tx_va + (p - tx_off) as u64;
            // CALL hot target
            let tgt = tx_va + ((x & 0xFF) as u64) * 64 + shift_bytes as u64;
            b[p] = 0xE8;
            let rel = (tgt as i64 - (cur_va + 5) as i64) as i32;
            b[p + 1..p + 5].copy_from_slice(&rel.to_le_bytes());
            // Jcc: alternate near (+48B, stays in .text) and far (+80000B, sentinel-masked in ECX3!)
            b[p + 5] = 0x0F; b[p + 6] = 0x84;
            let jcc_rel = if (x & 7) == 0 { 80_000i32 } else { 48i32 };
            b[p + 7..p + 11].copy_from_slice(&jcc_rel.to_le_bytes());
            // JMP: alternate near (-32B) and far (-90000B)
            b[p + 11] = 0xE9;
            let jmp_rel = if (x & 7) == 1 { -90_000i32 } else { -32i32 };
            b[p + 12..p + 16].copy_from_slice(&jmp_rel.to_le_bytes());
            // RIP-rel LEA rax, [rip + disp] -> .rodata
            b[p + 16..p + 19].copy_from_slice(&[0x48, 0x8D, 0x05]);
            let r_tgt = ro_va + ((x & 0x3FF) as u64) * 8;
            let r_rel = (r_tgt as i64 - (cur_va + 23) as i64) as i32;
            b[p + 19..p + 23].copy_from_slice(&r_rel.to_le_bytes());
            // Fill remaining 41 bytes with safe 1-byte register push/pop/nop instructions (no hidden rel32/modrm!)
            let mut y = x ^ 0xA5A5_5A5A;
            for k in 23..64 {
                y = y.wrapping_mul(1664525).wrapping_add(1013904223);
                b[p + k] = 0x50 + ((y >> 28) as u8 & 0x0F); // push/pop reg (1 byte each!)
            }
            p += 64;
        }
        // Populate .rodata with realistic pseudo-random payload + 64-bit pointers!
        // Note: `0x0000_0000_0001_XXXX` is inside `[tx_va, tx_va + tx_sz + ro_sz)`, so it gets masked to ABS_SENTINEL64;
        // the trailing 24 bytes are invariant across versions so .rodata chunks match 100%!
        let mut rx = 0x517C_C1B7u32;
        for i in (0..ro_sz).step_by(32) {
            rx = rx.wrapping_mul(1664525).wrapping_add(1013904223);
            let ptr = tx_va + ((i as u64) & 0xFFFF) + shift_bytes as u64;
            b[ro_off + i..ro_off + i + 8].copy_from_slice(&ptr.to_le_bytes());
            for j in (8..32).step_by(4) {
                rx = rx.wrapping_mul(1664525).wrapping_add(1013904223);
                b[ro_off + i + j..ro_off + i + j + 4].copy_from_slice(&rx.to_le_bytes());
            }
        }
        // Write 1 PT_LOAD program header (p_offset=0, p_vaddr=tx_va, p_memsz=tx_sz+ro_sz) with p_type=1
        // Note: `parse_elf64` uses section headers (`sh_flags & SHF_ALLOC != 0`) for `[va_lo, va_hi)`!
        // Make sure every chunk in .rodata has valid `[va_lo, va_hi)`:
        // Wait: in `make_big_x64`, `ro_va = tx_va + tx_sz`, and `rx` in `[8..32]` is 24 bytes of 8-byte aligned u64s!
        // Some random u64s? No, high 32 bits are nonzero so they are outside `[tx_va, ro_va + ro_sz)`.
        // Make `.rodata` ALSO slightly compressible (repeating patterns + pseudo-random) so full archive is realistic!
        for i in (0..ro_sz).step_by(64) {
            b[ro_off + i + 8..ro_off + i + 32].copy_from_slice(b"CANONPACK_STRIPE_CONST!!");
        }
        // Write 1 PT_LOAD program header so `parse_elf64` sees a valid `[va_lo, va_hi)`!
        let phoff = 64u64;
        b[32..40].copy_from_slice(&phoff.to_le_bytes());
        b[54..56].copy_from_slice(&56u16.to_le_bytes());
        b[56..58].copy_from_slice(&1u16.to_le_bytes());
        let po = phoff as usize;
        b[po..po + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        b[po + 4..po + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R|PF_X
        b[po + 8..po + 16].copy_from_slice(&(tx_off as u64).to_le_bytes());
        b[po + 16..po + 24].copy_from_slice(&tx_va.to_le_bytes());
        b[po + 32..po + 40].copy_from_slice(&((tx_sz + ro_sz) as u64).to_le_bytes());
        b[po + 40..po + 48].copy_from_slice(&((tx_sz + ro_sz) as u64).to_le_bytes());
        b[shstr_off..shstr_off + shstr.len()].copy_from_slice(shstr);
        // Section headers: 0=NULL, 1=.text, 2=.rodata, 3=.eh_frame, 4=.shstrtab
        let mut put_sh = |idx: usize, name: u32, ty: u32, flags: u64, addr: u64, off: u64, sz: u64| {
            let o = shoff + idx * 64;
            b[o..o + 4].copy_from_slice(&name.to_le_bytes());
            b[o + 4..o + 8].copy_from_slice(&ty.to_le_bytes());
            b[o + 8..o + 16].copy_from_slice(&flags.to_le_bytes());
            b[o + 16..o + 24].copy_from_slice(&addr.to_le_bytes());
            b[o + 24..o + 32].copy_from_slice(&off.to_le_bytes());
            b[o + 32..o + 40].copy_from_slice(&sz.to_le_bytes());
        };
        put_sh(1, 1, 1, 6, tx_va, tx_off as u64, tx_sz as u64);
        put_sh(2, 7, 1, 2, ro_va, ro_off as u64, ro_sz as u64);
        put_sh(3, 15, 1, 2, eh_va, eh_off as u64, eh_sz as u64);
        put_sh(4, 25, 3, 0, 0, shstr_off as u64, shstr.len() as u64);
        b
    };

    let d1 = td.join("v1");
    let d2 = td.join("v2");
    fs::create_dir_all(&d1).unwrap();
    fs::create_dir_all(&d2).unwrap();
    fs::write(d1.join("libbig.so"), make_big_x64(0)).unwrap();
    fs::write(d2.join("libbig.so"), make_big_x64(256)).unwrap();

    let arc = td.join("v2.cpk");
    assert!(Command::new(bin())
        .args(["--cdc=16", "--dict-chunks", "-b512", "-l9", "-t2", "c"])
        .arg(&d2).arg(&arc).status().unwrap().success());

    // Confirm FLAG_STRIPE_PREFIX (bit 5 = 0x20) is set in header flags!
    let hdr = fs::read(&arc).unwrap();
    let flags = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    assert_ne!(flags & (1 << 5), 0, "expected FLAG_STRIPE_PREFIX in header flags (got 0x{flags:x})");

    // Verify, full extract, and HTTP Range sync (multipart AND single-range fallback!)
    assert!(Command::new(bin()).args(["-t2", "verify"]).arg(&arc).status().unwrap().success());
    let out_d = td.join("out_d");
    assert!(Command::new(bin()).args(["-t2", "--atomic", "d"]).arg(&arc).arg(&out_d).status().unwrap().success());
    assert_eq!(dir_snapshot(&out_d), dir_snapshot(&d2));

    for mp in [true, false] {
        let (port, bs, _, stop) = start_range_server_mode(arc.clone(), mp);
        let out_s = td.join(format!("out_s_{mp}"));
        let out = Command::new(bin())
            .args(["-t2", "--base"]).arg(&d1)
            .args(["--atomic", "sync", &format!("http://127.0.0.1:{port}/v2.cpk")])
            .arg(&out_s).output().unwrap();
        stop.store(true, Ordering::Relaxed);
        assert!(out.status.success(), "sync failed: {}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(dir_snapshot(&out_s), dir_snapshot(&d2));
        let stdout = String::from_utf8_lossy(&out.stdout);
        // Shifted binary MUST reuse >90% of canonical chunks -> tiny sync download!
        let dl = bs.load(Ordering::Relaxed);
        let fsz = fs::metadata(&arc).unwrap().len();
        assert!(dl < fsz / 2, "expected stripe-prefixed sync to reuse shifted ELF chunks (dl={dl}, full={fsz}): {stdout}");
    }

    // Also test Canonical ELF `diff` / `apply` (`XFORM_ELF_CANON`) on the same 2.4 MiB shifted ELF64 binary!
    let upd = td.join("v1_to_v2_canon.cpk");
    assert!(Command::new(bin())
        .args(["-l9", "-t2", "diff"])
        .arg(&d1).arg(&d2).arg(&upd).status().unwrap().success());
    let out_a = td.join("out_apply_canon");
    assert!(Command::new(bin())
        .args(["-t2", "--atomic", "apply"])
        .arg(&d1).arg(&upd).arg(&out_a).status().unwrap().success());
    assert_eq!(dir_snapshot(&out_a), dir_snapshot(&d2));
    let upd_sz = fs::metadata(&upd).unwrap().len();
    let fsz = fs::metadata(&arc).unwrap().len();
    assert!(upd_sz < fsz / 2, "expected XFORM_ELF_CANON diff to shrink shifted ELF (upd={upd_sz}, full={fsz})");

    // Also test ECA2 ARM64 ELF64 multi-stripe canonicalization (B + BL + ADRP window=64 + SIMD LDR/STR + .rodata ptr64)
    // across `c`, `verify`, `d`, HTTP Range `sync`, and `XFORM_ELF_CANON` `diff`/`apply`!
    let make_big_arm64 = |shift_ins: usize| -> Vec<u8> {
        let tx_off = 0x1000usize;
        let tx_sz = 1_200_000usize; // > 2 x 512 KiB stripes!
        let ro_off = tx_off + tx_sz;
        let ro_sz = 600_000usize;
        let shstr_off = ro_off + ro_sz;
        let shstr = b"\0.text\0.rodata\0.shstrtab\0";
        let shoff = (shstr_off + shstr.len() + 15) & !15;
        let total = shoff + 4 * 64;
        let mut b = vec![0u8; total];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2; b[5] = 1; b[6] = 1;
        b[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        b[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
        b[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        b[58..60].copy_from_slice(&64u16.to_le_bytes());
        b[60..62].copy_from_slice(&4u16.to_le_bytes());
        b[62..64].copy_from_slice(&3u16.to_le_bytes());
        let tx_va = 0x40_1000u64;
        let ro_va = tx_va + tx_sz as u64;
        let n_ins = tx_sz / 4;
        for k in 0..shift_ins {
            b[tx_off + k * 4..tx_off + k * 4 + 4].copy_from_slice(&0xD503_201Fu32.to_le_bytes()); // NOP
        }
        let mut x = 0x9E37_79B9u32;
        let mut idx = shift_ins;
        while idx + 40 < n_ins {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let put = |buf: &mut [u8], ii: usize, ins: u32| {
                let o = tx_off + ii * 4;
                buf[o..o + 4].copy_from_slice(&ins.to_le_bytes());
            };
            // 0: ADRP x8, target_page (in .rodata)
            let pc0 = tx_va + (idx * 4) as u64;
            let ro_tgt = ro_va + ((x & 0x7FFF) as u64) * 8 + (shift_ins * 4) as u64;
            let imm21 = (((ro_tgt >> 12) as i64 - (pc0 >> 12) as i64) as u32) & 0x001F_FFFF;
            let adrp = 0x9000_0008 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7FFFF) << 5);
            put(&mut b, idx, adrp);
            // 1..30: 29 deterministic ALU instructions (tests ADRP window > 16!)
            for k in 1..30 {
                let alu = 0x9100_0000 | ((x.wrapping_add(k as u32) & 0x7F) << 10) | (1 << 5) | 2; // ADD x2, x1, #imm
                put(&mut b, idx + k, alu);
            }
            // 30: SIMD LDR q8, [x8, #imm12] (Rd==Rn==8, bit26=1 -> MUST NOT invalidate x8!)
            let lo12_a = (((ro_tgt >> 4) & 0xFFF) as u32) << 10;
            put(&mut b, idx + 30, 0x3DC0_0108 | lo12_a);
            // 31: ADD x9, x8, #imm12 (still sees live ADRP x8 after SIMD load!)
            let lo12_b = ((ro_tgt & 0xFFF) as u32) << 10;
            put(&mut b, idx + 31, 0x9100_0109 | lo12_b);
            // 32: BL hot_target (call)
            let pc32 = tx_va + ((idx + 32) * 4) as u64;
            let bl_tgt = tx_va + ((x & 0xFF) as u64) * 160 + (shift_ins * 4) as u64;
            let imm26_bl = (((bl_tgt >> 2) as i64 - (pc32 >> 2) as i64) as u32) & 0x03FF_FFFF;
            put(&mut b, idx + 32, 0x9400_0000 | imm26_bl);
            // 33: B local branch (+4 instructions)
            put(&mut b, idx + 33, 0x1400_0004);
            for k in 34..40 {
                put(&mut b, idx + k, 0xD503_201F);
            }
            idx += 40;
        }
        for i in (0..ro_sz).step_by(32) {
            let ptr = tx_va + ((i as u64) & 0xFFFF) + (shift_ins * 4) as u64;
            b[ro_off + i..ro_off + i + 8].copy_from_slice(&ptr.to_le_bytes());
            b[ro_off + i + 8..ro_off + i + 32].copy_from_slice(b"ARM64_ECA2_RODATA_CONST!");
        }
        b[shstr_off..shstr_off + shstr.len()].copy_from_slice(shstr);
        let mut put_sh = |idx: usize, name: u32, ty: u32, flags: u64, addr: u64, off: u64, sz: u64| {
            let o = shoff + idx * 64;
            b[o..o + 4].copy_from_slice(&name.to_le_bytes());
            b[o + 4..o + 8].copy_from_slice(&ty.to_le_bytes());
            b[o + 8..o + 16].copy_from_slice(&flags.to_le_bytes());
            b[o + 16..o + 24].copy_from_slice(&addr.to_le_bytes());
            b[o + 24..o + 32].copy_from_slice(&off.to_le_bytes());
            b[o + 32..o + 40].copy_from_slice(&sz.to_le_bytes());
        };
        put_sh(1, 1, 1, 6, tx_va, tx_off as u64, tx_sz as u64);
        put_sh(2, 7, 1, 2, ro_va, ro_off as u64, ro_sz as u64);
        put_sh(3, 15, 3, 0, 0, shstr_off as u64, shstr.len() as u64);
        b
    };

    let a1 = td.join("arm64_v1");
    let a2 = td.join("arm64_v2");
    fs::create_dir_all(&a1).unwrap();
    fs::create_dir_all(&a2).unwrap();
    fs::write(a1.join("libarm.so"), make_big_arm64(0)).unwrap();
    fs::write(a2.join("libarm.so"), make_big_arm64(64)).unwrap();

    let arm_arc = td.join("arm64_v2.cpk");
    assert!(Command::new(bin())
        .args(["--cdc=16", "--dict-chunks", "-b512", "-l9", "-t2", "c"])
        .arg(&a2).arg(&arm_arc).status().unwrap().success());
    assert!(Command::new(bin()).args(["-t2", "verify"]).arg(&arm_arc).status().unwrap().success());
    let arm_out_d = td.join("arm_out_d");
    assert!(Command::new(bin()).args(["-t2", "--atomic", "d"]).arg(&arm_arc).arg(&arm_out_d).status().unwrap().success());
    assert_eq!(dir_snapshot(&arm_out_d), dir_snapshot(&a2));

    let (arm_port, _arm_bs, _, arm_stop) = start_range_server(arm_arc.clone());
    let arm_out_s = td.join("arm_out_s");
    assert!(Command::new(bin())
        .args(["-t2", "--base"]).arg(&a1)
        .args(["--atomic", "sync", &format!("http://127.0.0.1:{arm_port}/arm64_v2.cpk")])
        .arg(&arm_out_s).status().unwrap().success());
    arm_stop.store(true, Ordering::Relaxed);
    assert_eq!(dir_snapshot(&arm_out_s), dir_snapshot(&a2));

    let arm_upd = td.join("arm_diff.cpk");
    assert!(Command::new(bin()).args(["-l9", "-t2", "diff"]).arg(&a1).arg(&a2).arg(&arm_upd).status().unwrap().success());
    let arm_out_a = td.join("arm_out_a");
    assert!(Command::new(bin()).args(["-t2", "--atomic", "apply"]).arg(&a1).arg(&arm_upd).arg(&arm_out_a).status().unwrap().success());
    assert_eq!(dir_snapshot(&arm_out_a), dir_snapshot(&a2));

    // Also test Order-Invariant Function-Level Canonicalization (`--fn-order` / `OFS1`, FLAG_ORDER_INVARIANT)!
    // Build a second version where the exact same 3,200 functions are COMPLETELY REVERSED in `.text`
    // (100% function-order permutation — destroys linear FastCDC!), and verify OFS1 reuses >90% of `.text`!
    let make_big_x64_ordered = |reverse_funcs: bool| -> Vec<u8> {
        let tx_off = 0x1000usize;
        let n_funcs = 3200usize;
        let func_sz = 480usize;
        let tx_sz = n_funcs * func_sz;
        let ro_off = tx_off + tx_sz;
        let ro_sz = 200_000usize;
        let tx_va = 0x40_1000u64;
        let ro_va = tx_va + tx_sz as u64;
        let eh_off = ro_off + ro_sz;
        let eh_va = ro_va + ro_sz as u64;
        let mut eh = Vec::new();
        let cie_body: [u8; 20] = [0, 0, 0, 0, 1, b'z', b'R', 0, 1, 0x78, 16, 1, 0x1B, 0x0C, 7, 8, 0x90, 1, 0, 0];
        eh.extend_from_slice(&(cie_body.len() as u32).to_le_bytes());
        eh.extend_from_slice(&cie_body);
        for fi in 0..n_funcs as u32 {
            let rec_pos = eh.len();
            let cie_id = (rec_pos + 4) as u32;
            let fde_pc = tx_va + (fi as u64) * (func_sz as u64);
            let pc_field_va = eh_va + (rec_pos + 8) as u64;
            let pc_rel = (fde_pc as i64 - pc_field_va as i64) as i32;
            eh.extend_from_slice(&20u32.to_le_bytes());
            eh.extend_from_slice(&cie_id.to_le_bytes());
            eh.extend_from_slice(&pc_rel.to_le_bytes());
            eh.extend_from_slice(&(func_sz as u32).to_le_bytes());
            eh.extend_from_slice(&[0u8; 8]);
        }
        eh.extend_from_slice(&0u32.to_le_bytes());
        let eh_sz = eh.len();
        let shstr_off = eh_off + eh_sz;
        let shstr = b"\0.text\0.rodata\0.eh_frame\0.shstrtab\0";
        let shoff = (shstr_off + shstr.len() + 15) & !15;
        let total = shoff + 5 * 64;
        let mut b = vec![0u8; total];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2; b[5] = 1; b[6] = 1;
        b[16..18].copy_from_slice(&3u16.to_le_bytes());
        b[18..20].copy_from_slice(&62u16.to_le_bytes());
        b[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        b[58..60].copy_from_slice(&64u16.to_le_bytes());
        b[60..62].copy_from_slice(&5u16.to_le_bytes());
        b[62..64].copy_from_slice(&4u16.to_le_bytes());
        b[eh_off..eh_off + eh_sz].copy_from_slice(&eh);
        for slot in 0..n_funcs {
            let logical_id = if reverse_funcs { n_funcs - 1 - slot } else { slot };
            let fstart = tx_off + slot * func_sz;
            let cur_va = tx_va + (slot * func_sz) as u64;
            let mut x = 0x9E37_79B9u32.wrapping_mul((logical_id as u32).wrapping_add(1));
            b[fstart] = 0xE8;
            let tgt = tx_va + ((x & 0xFF) as u64) * 64;
            let rel = (tgt as i64 - (cur_va + 5) as i64) as i32;
            b[fstart + 1..fstart + 5].copy_from_slice(&rel.to_le_bytes());
            for k in 5..func_sz {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                b[fstart + k] = 0x50 + ((x >> 28) as u8 & 0x0F);
            }
        }
        b[shstr_off..shstr_off + shstr.len()].copy_from_slice(shstr);
        let mut put_sh = |idx: usize, name: u32, ty: u32, flags: u64, addr: u64, off: u64, sz: u64| {
            let o = shoff + idx * 64;
            b[o..o + 4].copy_from_slice(&name.to_le_bytes());
            b[o + 4..o + 8].copy_from_slice(&ty.to_le_bytes());
            b[o + 8..o + 16].copy_from_slice(&flags.to_le_bytes());
            b[o + 16..o + 24].copy_from_slice(&addr.to_le_bytes());
            b[o + 24..o + 32].copy_from_slice(&off.to_le_bytes());
            b[o + 32..o + 40].copy_from_slice(&sz.to_le_bytes());
        };
        put_sh(1, 1, 1, 6, tx_va, tx_off as u64, tx_sz as u64);
        put_sh(2, 7, 1, 2, ro_va, ro_off as u64, ro_sz as u64);
        put_sh(3, 15, 1, 2, eh_va, eh_off as u64, eh_sz as u64);
        put_sh(4, 25, 3, 0, 0, shstr_off as u64, shstr.len() as u64);
        b
    };

    let o1 = td.join("oifs_v1");
    let o2 = td.join("oifs_v2_reversed");
    fs::create_dir_all(&o1).unwrap();
    fs::create_dir_all(&o2).unwrap();
    fs::write(o1.join("liblto.so"), make_big_x64_ordered(false)).unwrap();
    fs::write(o2.join("liblto.so"), make_big_x64_ordered(true)).unwrap();

    let o_arc = td.join("oifs_v2.cpk");
    assert!(Command::new(bin())
        .args(["--fn-order", "-b512", "-l9", "-t2", "c"])
        .arg(&o2).arg(&o_arc).status().unwrap().success());
    let o_hdr = fs::read(&o_arc).unwrap();
    let o_flags = u32::from_le_bytes(o_hdr[8..12].try_into().unwrap());
    assert_ne!(o_flags & (1 << 6), 0, "expected FLAG_ORDER_INVARIANT in header flags");
    assert!(Command::new(bin()).args(["-t2", "verify"]).arg(&o_arc).status().unwrap().success());
    let o_out_d = td.join("oifs_out_d");
    assert!(Command::new(bin()).args(["-t2", "--atomic", "d"]).arg(&o_arc).arg(&o_out_d).status().unwrap().success());
    assert_eq!(dir_snapshot(&o_out_d), dir_snapshot(&o2));

    let (o_port, o_bs, _, o_stop) = start_range_server(o_arc.clone());
    let o_out_s = td.join("oifs_out_s");
    let o_sync = Command::new(bin())
        .args(["-t2", "--base"]).arg(&o1)
        .args(["--atomic", "sync", &format!("http://127.0.0.1:{o_port}/oifs_v2.cpk")])
        .arg(&o_out_s).output().unwrap();
    o_stop.store(true, Ordering::Relaxed);
    assert!(o_sync.status.success(), "OFS1 sync failed: {}", String::from_utf8_lossy(&o_sync.stderr));
    assert_eq!(dir_snapshot(&o_out_s), dir_snapshot(&o2));
    let o_dl = o_bs.load(Ordering::Relaxed);
    let o_full = fs::metadata(&o_arc).unwrap().len();
    assert!(
        o_dl < o_full / 3,
        "expected OFS1 to survive 100% function reversal (dl={o_dl}, full={o_full}): {}",
        String::from_utf8_lossy(&o_sync.stdout)
    );

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn library_api_progress_etag_and_pe_coff_roundtrip() {
    use canonpack::{apply, diff, generate_keypair, pack, sync, unpack, verify, CreateOpts, ExtractOpts, ProgressEvent};

    let td = temp_dir("lib_pe_etag");
    let sk = td.join("rel.key");
    let pk = td.join("rel.pub");
    generate_keypair(&sk, &pk).unwrap();

    let make_pe64 = |shift_bytes: usize| -> Vec<u8> {
        let pe_off = 0x80usize;
        let opt_sz = 0xF0usize;
        let sec_off = pe_off + 24 + opt_sz;
        let tx_off = 0x1000usize;
        let tx_sz = 1_100_000usize;
        let ro_off = tx_off + tx_sz;
        let ro_sz = 600_000usize;
        let total = ro_off + ro_sz;
        let mut b = vec![0u8; total];
        b[0..2].copy_from_slice(b"MZ");
        b[0x3C..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
        b[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        let coff = pe_off + 4;
        b[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes());
        b[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes());
        b[coff + 16..coff + 18].copy_from_slice(&(opt_sz as u16).to_le_bytes());
        let opt = coff + 20;
        let img_base = 0x0000_0001_4000_0000u64;
        let tx_rva = 0x1000u32;
        let ro_rva = ((tx_rva as usize + tx_sz + 0xFFF) & !0xFFF) as u32;
        let img_sz = ((ro_rva as usize + ro_sz + 0xFFF) & !0xFFF) as u32;
        b[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        b[opt + 24..opt + 32].copy_from_slice(&img_base.to_le_bytes());
        b[opt + 56..opt + 60].copy_from_slice(&img_sz.to_le_bytes());
        let mut put_sec = |idx: usize, nm: &[u8; 8], vsz: u32, rva: u32, rsz: u32, rptr: u32, ch: u32| {
            let o = sec_off + idx * 40;
            b[o..o + 8].copy_from_slice(nm);
            b[o + 8..o + 12].copy_from_slice(&vsz.to_le_bytes());
            b[o + 12..o + 16].copy_from_slice(&rva.to_le_bytes());
            b[o + 16..o + 20].copy_from_slice(&rsz.to_le_bytes());
            b[o + 20..o + 24].copy_from_slice(&rptr.to_le_bytes());
            b[o + 36..o + 40].copy_from_slice(&ch.to_le_bytes());
        };
        put_sec(0, b".text\0\0\0", tx_sz as u32, tx_rva, tx_sz as u32, tx_off as u32, 0x6000_0020);
        put_sec(1, b".rdata\0\0", ro_sz as u32, ro_rva, ro_sz as u32, ro_off as u32, 0x4000_0040);

        let tx_va = img_base + tx_rva as u64;
        let ro_va = img_base + ro_rva as u64;
        for k in 0..shift_bytes { b[tx_off + k] = 0x90; }
        let mut p = tx_off + shift_bytes;
        let mut x = 0x1234_5678u32;
        while p + 48 < tx_off + tx_sz {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let cur_va = tx_va + (p - tx_off) as u64;
            let tgt = tx_va + ((x & 0xFF) as u64) * 64 + shift_bytes as u64;
            b[p] = 0xE8;
            let rel = (tgt as i64 - (cur_va + 5) as i64) as i32;
            b[p + 1..p + 5].copy_from_slice(&rel.to_le_bytes());
            b[p + 5..p + 8].copy_from_slice(&[0x48, 0x8D, 0x05]);
            let r_tgt = ro_va + ((x & 0x3FF) as u64) * 8;
            let r_rel = (r_tgt as i64 - (cur_va + 12) as i64) as i32;
            b[p + 8..p + 12].copy_from_slice(&r_rel.to_le_bytes());
            b[p + 12..p + 15].copy_from_slice(&[0x8B, 0x8C, 0x82]);
            let rva = ro_rva + ((x & 0xFFF) * 4) + shift_bytes as u32;
            b[p + 15..p + 19].copy_from_slice(&rva.to_le_bytes());
            for k in 19..48 {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                b[p + k] = 0x50 + ((x >> 28) as u8 & 0x0F);
            }
            p += 48;
        }
        for i in (0..ro_sz).step_by(32) {
            let ptr = tx_va + ((i as u64) & 0xFFFF) + shift_bytes as u64;
            b[ro_off + i..ro_off + i + 8].copy_from_slice(&ptr.to_le_bytes());
            b[ro_off + i + 8..ro_off + i + 32].copy_from_slice(b"WINDOWS_PE32PLUS_RDATA!!");
        }
        b
    };

    let d1 = td.join("win_v1");
    let d2 = td.join("win_v2");
    fs::create_dir_all(&d1).unwrap();
    fs::create_dir_all(&d2).unwrap();
    fs::write(d1.join("app.exe"), make_pe64(0)).unwrap();
    fs::write(d2.join("app.exe"), make_pe64(256)).unwrap();

    let arc = td.join("win_v2.cpk");
    pack(&d2, &arc, CreateOpts {
        level: 9,
        block_bytes: 512 * 1024,
        cdc_avg_kb: 16,
        elf_canon: true,
        dict_chunks: true,
        order_invariant: false,
        preserve_mtime: false,
        sign_key: Some(sk.clone()),
    }).unwrap();
    assert!(verify(&arc, Some(&pk)).unwrap().contains("ED25519_VERIFIED"));

    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let ev_c = events.clone();
    let opts = ExtractOpts {
        pubkey: Some(pk.clone()),
        reflink: true,
        atomic: true,
        prefix: None,
        progress: Some(Arc::new(move |ev| {
            let tag = match ev {
                ProgressEvent::ManifestLoaded { .. } => "manifest",
                ProgressEvent::BaseIndexed { .. } => "indexed",
                ProgressEvent::BlocksProgress { .. } => "blocks",
                ProgressEvent::Finished => "finished",
            };
            ev_c.lock().unwrap().push(tag.to_string());
        })),
    };

    let out_d = td.join("out_d");
    unpack(&arc, &out_d, &opts).unwrap();
    assert_eq!(dir_snapshot(&out_d), dir_snapshot(&d2));

    events.lock().unwrap().clear();
    let (port, _bs, _rq, stop) = start_range_server(arc.clone());
    let out_s = td.join("out_s");
    let stats = sync(&format!("http://127.0.0.1:{port}/win_v2.cpk"), Some(&d1), &out_s, &opts).unwrap();
    stop.store(true, Ordering::Relaxed);
    assert!(stats.sig_verified);
    assert!(stats.reused_chunks > stats.total_chunks / 2, "expected PE canonical sync reuse, got {stats:?}");
    assert_eq!(dir_snapshot(&out_s), dir_snapshot(&d2));
    {
        let evs = events.lock().unwrap();
        assert!(evs.contains(&"manifest".to_string()));
        assert!(evs.contains(&"indexed".to_string()));
        assert!(evs.contains(&"finished".to_string()));
    }

    let upd = td.join("win_diff.cpk");
    diff(&d1, &d2, &upd, 9, Some(&sk)).unwrap();
    let out_a = td.join("out_a");
    apply(&d1, &upd, &out_a, &opts).unwrap();
    assert_eq!(dir_snapshot(&out_a), dir_snapshot(&d2));

    // Mid-sync ETag mutation detection (server mutates ETag on 2nd request -> sync MUST fail cleanly!)
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let eport = listener.local_addr().unwrap().port();
    let arc_data = fs::read(&arc).unwrap();
    let estop = Arc::new(AtomicBool::new(false));
    let estop_c = estop.clone();
    thread::spawn(move || {
        listener.set_nonblocking(true).unwrap();
        let mut req_no = 0usize;
        while !estop_c.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    req_no += 1;
                    stream.set_nonblocking(false).unwrap();
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf);
                    let etag = if req_no == 1 { "\"v1-etag\"" } else { "\"v2-mutated-etag\"" };
                    let end = 63.min(arc_data.len() - 1);
                    let slice = &arc_data[0..=end];
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes 0-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        arc_data.len(), slice.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(slice);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(std::time::Duration::from_millis(2)),
                Err(_) => break,
            }
        }
    });
    let out_fail = td.join("out_etag_fail");
    let err = sync(&format!("http://127.0.0.1:{eport}/win_v2.cpk"), Some(&d1), &out_fail, &ExtractOpts::default()).unwrap_err();
    estop.store(true, Ordering::Relaxed);
    assert!(err.to_string().contains("ETag") || err.to_string().contains("mid-sync"), "expected ETag error, got: {err}");
    assert!(!out_fail.exists(), "failed sync must not leave partial output dir");

    // 5. Transient HTTP 503 retry recovery (server returns 503 on first 2 requests, then serves 206!)
    let retry_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let rport = retry_listener.local_addr().unwrap().port();
    let rdata = fs::read(&arc).unwrap();
    let rstop = Arc::new(AtomicBool::new(false));
    let rstop_c = rstop.clone();
    let r_attempts = Arc::new(AtomicU64::new(0));
    let r_attempts_c = r_attempts.clone();
    thread::spawn(move || {
        retry_listener.set_nonblocking(true).unwrap();
        while !rstop_c.load(Ordering::Relaxed) {
            match retry_listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    let n_try = r_attempts_c.fetch_add(1, Ordering::Relaxed);
                    let mut req_buf = [0u8; 4096];
                    let rn = stream.read(&mut req_buf).unwrap_or(0);
                    if n_try < 2 {
                        let _ = stream.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    let req = String::from_utf8_lossy(&req_buf[..rn]);
                    let mut s = 0usize;
                    let mut e = rdata.len() - 1;
                    for line in req.lines() {
                        if let Some(rest) = line.strip_prefix("Range: bytes=").or_else(|| line.strip_prefix("range: bytes=")) {
                            let first = rest.trim().split(',').next().unwrap_or("");
                            let parts: Vec<&str> = first.trim().split('-').collect();
                            if parts.len() == 2 {
                                s = parts[0].parse().unwrap_or(0);
                                e = parts[1].parse::<usize>().unwrap_or(rdata.len() - 1).min(rdata.len() - 1);
                            }
                        }
                    }
                    if req.contains(',') {
                        let _ = stream.write_all(b"HTTP/1.1 501 Not Implemented\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    } else {
                        let sl = &rdata[s..=e];
                        let resp = format!(
                            "HTTP/1.1 206 Partial Content\r\nETag: \"retry-ok\"\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            rdata.len(), sl.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.write_all(sl);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(std::time::Duration::from_millis(2)),
                Err(_) => break,
            }
        }
    });
    let out_retry = td.join("out_retry_ok");
    sync(&format!("http://127.0.0.1:{rport}/win_v2.cpk"), Some(&d1), &out_retry, &ExtractOpts { pubkey: Some(pk.clone()), atomic: true, ..Default::default() }).unwrap();
    rstop.store(true, Ordering::Relaxed);
    assert!(r_attempts.load(Ordering::Relaxed) >= 4, "expected retry attempts after initial 503s");
    assert_eq!(dir_snapshot(&out_retry), dir_snapshot(&d2));

    // 6. Lossless BF16 `.safetensors` AI weight full archive (XFORM_TENSOR_BF16) + fine-tune delta (XFORM_TENSOR_BF16_DELTA)!
    let make_bf16_st = |delta_ulp: i16| -> Vec<u8> {
        let hdr_json = br#"{"w":{"dtype":"BF16","shape":[600000],"data_offsets":[0,1200000]}}"#;
        let mut b = Vec::with_capacity(8 + hdr_json.len() + 1_200_000);
        b.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
        b.extend_from_slice(hdr_json);
        let mut x = 0x1357_9BDFu32;
        for _ in 0..600_000 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let sign = ((x >> 31) as u16) << 15;
            let exp = (0x3Bu16 + ((x >> 29) as u16 & 3)) << 7;
            let mant = ((x >> 20) as u16) & 0x7F;
            let base_w = sign | exp | mant;
            let ord = if (base_w & 0x8000) != 0 { !base_w } else { base_w | 0x8000 };
            let adj = ord.wrapping_add(delta_ulp as u16);
            let w = if (adj & 0x8000) != 0 { adj & 0x7FFF } else { !adj };
            b.extend_from_slice(&w.to_le_bytes());
        }
        b
    };
    let st1 = td.join("st_v1");
    let st2 = td.join("st_v2");
    fs::create_dir_all(&st1).unwrap();
    fs::create_dir_all(&st2).unwrap();
    fs::write(st1.join("model.safetensors"), make_bf16_st(0)).unwrap();
    fs::write(st2.join("model.safetensors"), make_bf16_st(2)).unwrap();

    let st_arc = td.join("st_v2.cpk");
    pack(&st2, &st_arc, CreateOpts { level: 3, block_bytes: 8 << 20, ..Default::default() }).unwrap();
    let st_out_d = td.join("st_out_d");
    unpack(&st_arc, &st_out_d, &ExtractOpts { atomic: true, ..Default::default() }).unwrap();
    assert_eq!(dir_snapshot(&st_out_d), dir_snapshot(&st2));

    let st_upd = td.join("st_diff.cpk");
    diff(&st1, &st2, &st_upd, 3, Some(&sk)).unwrap();
    let st_out_a = td.join("st_out_a");
    apply(&st1, &st_upd, &st_out_a, &ExtractOpts { pubkey: Some(pk.clone()), atomic: true, ..Default::default() }).unwrap();
    assert_eq!(dir_snapshot(&st_out_a), dir_snapshot(&st2));
    assert!(
        fs::metadata(&st_upd).unwrap().len() < fs::metadata(&st_arc).unwrap().len() / 5,
        "expected BF16 ordered-sub delta to be << full archive"
    );

    // 7. Universal multi-platform `.cpk` (`--prefix`) + redirect caching + `canonpack self-update`:
    //    Pack BOTH the real compiled binary (under current OS/arch prefix) AND a 4 MiB dummy "other-os"
    //    binary into ONE universal `.cpk`, serve it behind a 302 redirect (like GitHub Releases -> CDN),
    //    and verify:
    //      a) `unpack(..., prefix="other-os")` extracts ONLY `other-os/dummy.bin`
    //      b) `<copied-bin> --pubkey ... self-update <redirect-url>` fetches ONLY its own OS/arch prefix
    //         (never downloading the 4 MiB other-os blob!) and caches the 302 redirect after 1 hit!
    let real_bin = std::env::var("CARGO_BIN_EXE_canonpack")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.is_file());
    if let Some(real_bin) = real_bin {
        let cur_prefix = match (std::env::consts::OS, std::env::consts::ARCH) {
            ("linux", "x86_64") => "linux-x86_64",
            ("linux", "aarch64") => "linux-aarch64",
            ("macos", "aarch64") => "darwin-arm64",
            ("windows", "x86_64") => "windows-x86_64",
            _ => "other-host",
        };
        let su_dir = td.join("self_update_live");
        let su_pkg = td.join("self_update_universal_pkg");
        let su_cur = su_pkg.join(cur_prefix);
        let su_other = su_pkg.join("other-os");
        fs::create_dir_all(&su_dir).unwrap();
        fs::create_dir_all(&su_cur).unwrap();
        fs::create_dir_all(&su_other).unwrap();
        let bin_name = if cfg!(windows) { "canonpack.exe" } else { "canonpack" };
        let installed = su_dir.join(bin_name);
        fs::copy(&real_bin, &installed).unwrap();
        fs::copy(&real_bin, su_cur.join(bin_name)).unwrap();

        // Write a 3 MiB incompressible blob in `other-os/` to prove `--prefix` never downloads it!
        let mut other_blob = vec![0u8; 3 * 1024 * 1024];
        let mut s = 0xDEADBEEFu64;
        for b in &mut other_blob {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 56) as u8;
        }
        fs::write(su_other.join("dummy.bin"), &other_blob).unwrap();

        let su_cpk = td.join("canonpack_universal.cpk");
        pack(
            &su_pkg,
            &su_cpk,
            CreateOpts {
                level: 3,
                block_bytes: 1 << 20,
                cdc_avg_kb: 8,
                elf_canon: true,
                dict_chunks: true,
                order_invariant: true,
                preserve_mtime: false,
                sign_key: Some(sk.clone()),
            },
        )
        .unwrap();

        // Verify local `unpack` with `--prefix other-os` extracts ONLY dummy.bin
        let out_other = td.join("out_prefix_other");
        unpack(
            &su_cpk,
            &out_other,
            &ExtractOpts {
                pubkey: Some(pk.clone()),
                atomic: true,
                prefix: Some("other-os".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fs::read(out_other.join("dummy.bin")).unwrap(), other_blob);
        assert!(!out_other.join(cur_prefix).exists());
        assert!(!out_other.join(bin_name).exists());

        // Start origin Range server + a 302 redirect front server to prove redirect caching + selective fetch!
        let (cdn_port, cdn_bytes, _rq, cdn_stop) = start_range_server(su_cpk.clone());
        let redir_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let redir_port = redir_listener.local_addr().unwrap().port();
        let redir_hits = Arc::new(AtomicU64::new(0));
        let redir_hits_c = redir_hits.clone();
        let redir_stop = Arc::new(AtomicBool::new(false));
        let redir_stop_c = redir_stop.clone();
        thread::spawn(move || {
            redir_listener.set_nonblocking(true).unwrap();
            while !redir_stop_c.load(Ordering::Relaxed) {
                match redir_listener.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).unwrap();
                        redir_hits_c.fetch_add(1, Ordering::Relaxed);
                        let mut buf = [0u8; 4096];
                        let _ = stream.read(&mut buf);
                        let resp = format!(
                            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{cdn_port}/canonpack.cpk\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(2))
                    }
                    Err(_) => break,
                }
            }
        });

        let out = std::process::Command::new(&installed)
            .args([
                "-t2",
                "--pubkey",
                pk.to_str().unwrap(),
                "--prefix",
                cur_prefix,
                "self-update",
                &format!("http://127.0.0.1:{redir_port}/releases/latest/download/canonpack.cpk"),
            ])
            .output()
            .unwrap();
        redir_stop.store(true, Ordering::Relaxed);
        cdn_stop.store(true, Ordering::Relaxed);
        assert!(
            out.status.success(),
            "self-update failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("SELF-UPDATE OK [ED25519 VERIFIED]")
                || stdout.contains("SELF-UPDATE: already up to date [ED25519 VERIFIED]"),
            "unexpected stdout: {stdout}"
        );
        assert_eq!(redir_hits.load(Ordering::Relaxed), 1, "expected 302 redirect to be cached after first request");
        // Must have skipped the 3 MiB other-os blob completely!
        let fetched_b = cdn_bytes.load(Ordering::Relaxed);
        assert!(
            fetched_b < 1_500_000,
            "universal --prefix self-update downloaded {fetched_b} B (should skip 3 MiB other-os blob!)"
        );
        // Verify updated binary still executes cleanly
        let ver = std::process::Command::new(&installed).arg("--version").output().unwrap();
        assert!(ver.status.success());
        assert!(String::from_utf8_lossy(&ver.stdout).contains("canonpack "));
    }

    // 8. Zero-friction `import` bridge (.tar.gz, .tar.zst, .zip -> canonical signed .cpk) + C ABI FFI verification!
    {
        let imp_src = td.join("import_src");
        let imp_wrap = imp_src.join("myapp-1.0");
        fs::create_dir_all(imp_wrap.join("bin")).unwrap();
        fs::write(imp_wrap.join("bin/hello.txt"), b"hello from imported archive!\n".repeat(200)).unwrap();
        fs::write(imp_wrap.join("README.md"), b"# MyApp\n").unwrap();

        // Build a .tar.gz with a single top-level wrapper dir `myapp-1.0/`
        let tgz_path = td.join("myapp-1.0.tar.gz");
        {
            let f = fs::File::create(&tgz_path).unwrap();
            let enc = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            let mut tb = tar::Builder::new(enc);
            tb.append_dir_all("myapp-1.0", &imp_wrap).unwrap();
            let enc = tb.into_inner().unwrap();
            enc.finish().unwrap();
        }
        // Build a .tar.zst
        let tzst_path = td.join("myapp-1.0.tar.zst");
        {
            let f = fs::File::create(&tzst_path).unwrap();
            let enc = zstd::stream::write::Encoder::new(f, 1).unwrap().auto_finish();
            let mut tb = tar::Builder::new(enc);
            tb.append_dir_all("myapp-1.0", &imp_wrap).unwrap();
            tb.finish().unwrap();
        }
        // Build a .zip
        let zip_path = td.join("myapp-1.0.zip");
        {
            let f = fs::File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("myapp-1.0/bin/hello.txt", opts).unwrap();
            zw.write_all(&b"hello from imported archive!\n".repeat(200)).unwrap();
            zw.start_file("myapp-1.0/README.md", opts).unwrap();
            zw.write_all(b"# MyApp\n").unwrap();
            zw.finish().unwrap();
        }

        let imp_opts = CreateOpts {
            level: 3,
            block_bytes: 1 << 20,
            cdc_avg_kb: 16,
            elf_canon: true,
            dict_chunks: true,
            order_invariant: false,
            preserve_mtime: false,
            sign_key: Some(sk.clone()),
        };

        for (label, src_arc) in [("tgz", &tgz_path), ("tzst", &tzst_path), ("zip", &zip_path)] {
            let out_cpk = td.join(format!("imported_{label}.cpk"));
            let (_fmt, cnt) = canonpack::import_archive(src_arc, &out_cpk, imp_opts.clone(), true).unwrap();
            assert!(cnt >= 2, "expected entries imported for {label}");
            let out_dir = td.join(format!("imported_out_{label}"));
            unpack(
                &out_cpk,
                &out_dir,
                &ExtractOpts { pubkey: Some(pk.clone()), atomic: true, ..Default::default() },
            )
            .unwrap();
            assert_eq!(fs::read(out_dir.join("README.md")).unwrap(), b"# MyApp\n");
            assert_eq!(
                fs::read(out_dir.join("bin/hello.txt")).unwrap(),
                b"hello from imported archive!\n".repeat(200)
            );
        }

        // Verify C ABI FFI symbols directly (pack, verify, sync with stats, last_error)
        unsafe {
            let c_src = std::ffi::CString::new(imp_wrap.to_str().unwrap()).unwrap();
            let c_cpk = std::ffi::CString::new(td.join("ffi.cpk").to_str().unwrap()).unwrap();
            let c_sk = std::ffi::CString::new(sk.to_str().unwrap()).unwrap();
            let c_pk = std::ffi::CString::new(pk.to_str().unwrap()).unwrap();
            let c_out = std::ffi::CString::new(td.join("ffi_out").to_str().unwrap()).unwrap();

            assert_eq!(
                canonpack::ffi::canonpack_pack(c_src.as_ptr(), c_cpk.as_ptr(), 3, 16, 1, 0, c_sk.as_ptr()),
                0
            );
            assert_eq!(canonpack::ffi::canonpack_verify(c_cpk.as_ptr(), c_pk.as_ptr()), 0);
            let mut st = canonpack::ffi::CanonpackSyncStats::default();
            assert_eq!(
                canonpack::ffi::canonpack_sync(
                    c_cpk.as_ptr(),
                    c_src.as_ptr(),
                    c_out.as_ptr(),
                    c_pk.as_ptr(),
                    std::ptr::null(),
                    1,
                    1,
                    &mut st
                ),
                0
            );
            assert_eq!(st.sig_verified, 1);
            assert!(st.reused_chunks > 0);
            assert_eq!(fs::read(td.join("ffi_out/README.md")).unwrap(), b"# MyApp\n");

            // Failure path sets non-empty last_error
            let bad = std::ffi::CString::new("/nonexistent/does_not_exist.cpk").unwrap();
            assert_ne!(canonpack::ffi::canonpack_verify(bad.as_ptr(), std::ptr::null()), 0);
            let err_s = std::ffi::CStr::from_ptr(canonpack::ffi::canonpack_last_error()).to_str().unwrap();
            assert!(!err_s.is_empty());
        }
    }

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn security_and_malformed_input_rejection() {
    use canonpack::elf_canon::{reconstruct_elf, try_canonicalize_elf_with_opts};
    use canonpack::format::{validate_rel_path, Header, Manifest};
    use canonpack::tensor_canon::{detect_safetensors_f16_header, detect_safetensors_f16_payload};
    use canonpack::{import_archive, pack, unpack, verify, CreateOpts, ExtractOpts};

    let td = temp_dir("security_malformed");

    // 1. Path traversal / unsafe path rejection in manifest validator
    for bad in [
        "",
        "/",
        "/etc/passwd",
        "../escape",
        "a/../../b",
        "a/./b",
        "a//b",
        "bad\0name",
        ".",
        "..",
    ] {
        assert!(validate_rel_path(bad).is_err(), "expected validate_rel_path to reject {bad:?}");
    }
    assert!(validate_rel_path("usr/lib/libLLVM.so.23.1").is_ok());

    // 2. Hostile ZIP containing `../escape.txt` MUST be rejected by `import_archive`
    let evil_zip = td.join("evil.zip");
    {
        let f = fs::File::create(&evil_zip).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("../escape.txt", opts).unwrap();
        zw.write_all(b"pwned").unwrap();
        zw.finish().unwrap();
    }
    let evil_out = td.join("evil_zip.cpk");
    assert!(
        import_archive(&evil_zip, &evil_out, CreateOpts::default(), false).is_err(),
        "import_archive must reject ../ path traversal in zip"
    );
    assert!(!evil_out.exists());

    // 3. Hostile TAR.GZ containing `a/../../escape.txt` MUST be rejected by `import_archive`
    let evil_tgz = td.join("evil.tar.gz");
    {
        let f = fs::File::create(&evil_tgz).unwrap();
        let enc = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
        let mut tb = tar::Builder::new(enc);
        let mut hdr = tar::Header::new_gnu();
        hdr.set_size(5);
        hdr.set_mode(0o644);
        let path_b = b"a/../../escape.txt";
        hdr.as_gnu_mut().unwrap().name[..path_b.len()].copy_from_slice(path_b);
        hdr.set_cksum();
        tb.append(&hdr, &b"pwned"[..]).unwrap();
        tb.into_inner().unwrap().finish().unwrap();
    }
    assert!(
        import_archive(&evil_tgz, &evil_out, CreateOpts::default(), false).is_err(),
        "import_archive must reject ../ path traversal in tar.gz"
    );

    // 4. Truncated, garbage, & future-version/unknown-flag CPX5 headers / manifests / sidebands must return Err cleanly
    for len in [0usize, 1, 4, 16, 63, 64] {
        let mut raw = vec![0u8; len];
        if len >= 4 {
            raw[0..4].copy_from_slice(b"CPX5");
        }
        assert!(Header::decode(&raw).is_err());
    }
    // Unknown future flag bit (e.g. 1 << 12) must be rejected with an upgrade message
    {
        let mut future_hdr = [0u8; 64];
        future_hdr[0..4].copy_from_slice(b"CPX5");
        future_hdr[4..8].copy_from_slice(&5u32.to_le_bytes());
        future_hdr[8..12].copy_from_slice(&(1u32 << 12).to_le_bytes());
        let err = Header::decode(&future_hdr).unwrap_err().to_string();
        assert!(err.contains("unsupported CPX5 feature flags"), "unexpected err: {err}");
        assert!(err.contains("upgrade"), "expected upgrade hint in err: {err}");

        // Higher version number also gives clear upgrade error
        future_hdr[4..8].copy_from_slice(&6u32.to_le_bytes());
        future_hdr[8..12].copy_from_slice(&0u32.to_le_bytes());
        let verr = Header::decode(&future_hdr).unwrap_err().to_string();
        assert!(verr.contains("unsupported CPX5 version 6"), "unexpected verr: {verr}");
        assert!(verr.contains("upgrade"), "expected upgrade hint in verr: {verr}");
    }
    // Unknown future chunk xform ID in manifest must be rejected cleanly
    {
        let mut m = Manifest {
            root_mode: 0o755,
            base_fp: [0; 32],
            dicts: Vec::new(),
            block_dicts: Vec::new(),
            block_prefixes: Vec::new(),
            mtimes: None,
            chunks: vec![canonpack::format::ChunkMeta {
                blake3: [0; 32],
                len: 16,
                block_id: 0,
                block_off: 0,
                xform: 99,
            }],
            entries: Vec::new(),
        };
        let enc_std = m.encode();
        let e1 = Manifest::decode(&enc_std, 1, 0, false, false, false).unwrap_err().to_string();
        assert!(e1.contains("unsupported chunk transform id 99"), "unexpected e1: {e1}");

        let enc_cmp = m.encode_compact(&[(16, 16)], false);
        let e2 = Manifest::decode_compact(&enc_cmp, 1, 0, false, false, false, false).unwrap_err().to_string();
        assert!(e2.contains("unsupported chunk transform id 99"), "unexpected e2: {e2}");

        // Valid chunk xform, unknown delta xform
        m.chunks[0].xform = 0;
        m.entries.push(canonpack::format::ManifestEntry {
            rel: "a.bin".into(),
            mode: 0o644,
            body: canonpack::format::EntryBody::FileChunkDelta {
                size: 16,
                blake3: [0; 32],
                base_rel: "a.bin".into(),
                base_size: 16,
                xform: 77,
                delta_id: 0,
            },
        });
        let e3 = Manifest::decode(&m.encode(), 1, 1, true, false, false).unwrap_err().to_string();
        assert!(e3.contains("unsupported delta transform id 77"), "unexpected e3: {e3}");
        let e4 = Manifest::decode_compact(&m.encode_compact(&[(16, 16)], false), 1, 1, true, false, false, false)
            .unwrap_err()
            .to_string();
        assert!(e4.contains("unsupported delta transform id 77"), "unexpected e4: {e4}");
    }
    assert!(Manifest::decode(&[0xFF; 12], 1, 0, false, false, false).is_err());

    // Crafted OOM-bomb manifests & headers (huge varint/u32 counts or huge man_comp/man_raw) must
    // return Err cleanly without allocating gigabytes or panicking!
    {
        let mut oom_man = vec![0u8; 48];
        oom_man[36..48].fill(0xFF); // huge u32 / varint counts right after root_mode + base_fp
        assert!(Manifest::decode(&oom_man, 1, 0, false, false, false).is_err());
        assert!(Manifest::decode_compact(&oom_man, 1, 0, false, false, false, true).is_err());
        assert!(Manifest::decode_compact_v2(&oom_man, 1, 0, false, false, false, true, false).is_err());
        assert!(Manifest::decode_compact_v2(&oom_man, 1, 0, false, false, false, true, true).is_err());

        let mut oom_cpk = vec![0u8; 128];
        oom_cpk[0..4].copy_from_slice(b"CPX5");
        oom_cpk[4..8].copy_from_slice(&5u32.to_le_bytes());
        oom_cpk[24..32].copy_from_slice(&(u64::MAX / 2).to_le_bytes()); // man_raw
        oom_cpk[32..40].copy_from_slice(&(u64::MAX / 2).to_le_bytes()); // man_comp
        let oom_path = td.join("oom_hdr.cpk");
        fs::write(&oom_path, &oom_cpk).unwrap();
        assert!(verify(&oom_path, None).is_err());
    }

    // Malformed ELF / Mach-O / PE / sideband inputs must return None/Err without panicking
    let mut dummy_body = vec![0x90u8; 4096];
    for magic in [
        &b"\x7fELF\x02\x01\x01\x00"[..],
        &0xfeed_facfu32.to_le_bytes()[..],
        &b"MZ\x90\x00"[..],
    ] {
        for sz in [magic.len(), 32, 128, 1024] {
            let mut buf = vec![0xAAu8; sz];
            buf[..magic.len()].copy_from_slice(magic);
            let _ = try_canonicalize_elf_with_opts(buf.clone(), false);
            let _ = try_canonicalize_elf_with_opts(buf, true);
        }
    }
    for bad_sb in [
        &b""[..],
        &b"ECX4"[..],
        &b"ECX3"[..],
        &b"ECX2"[..],
        &b"ECA3"[..],
        &b"ECA2"[..],
        &b"ECA1"[..],
        &b"OFS1\x00\x00\x00\x00OFS1"[..],
        &b"OFS2\x00\x00\x00\x00OFS2"[..],
        &b"EHF1\x00\x00\x00\x00EHF1"[..],
        &b"EHF2\x00\x00\x00\x00EHF2"[..],
        &b"LKM1\x00\x00\x00\x00LKM1"[..],
    ] {
        assert!(reconstruct_elf(&mut dummy_body, bad_sb).is_err());
    }

    // 5. Malformed safetensors headers (huge length, invalid UTF-8, F32-only) must return None cleanly
    let mut bad_st = vec![0u8; 2 << 20];
    bad_st[0..8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(detect_safetensors_f16_payload("model.safetensors", &bad_st).is_none());
    assert!(detect_safetensors_f16_header("model.safetensors", &bad_st[..128], bad_st.len() as u64).is_none());
    let f32_hdr = br#"{"w":{"dtype":"F32","shape":[100],"data_offsets":[0,400]}}"#;
    bad_st[0..8].copy_from_slice(&(f32_hdr.len() as u64).to_le_bytes());
    bad_st[8..8 + f32_hdr.len()].copy_from_slice(f32_hdr);
    assert!(detect_safetensors_f16_payload("model.safetensors", &bad_st).is_none());

    // 6. Unsafe or non-matching `--prefix` rejected cleanly; truncated `.cpk` fails `verify` cleanly
    let src = td.join("src");
    fs::create_dir_all(src.join("linux-x86_64")).unwrap();
    fs::write(src.join("linux-x86_64/app"), b"binary-bytes").unwrap();
    let cpk = td.join("good.cpk");
    pack(&src, &cpk, CreateOpts { level: 3, ..Default::default() }).unwrap();
    for bad_pref in ["", "../escape", "nonexistent-os"] {
        let out = td.join("bad_pref_out");
        assert!(
            unpack(&cpk, &out, &ExtractOpts { prefix: Some(bad_pref.into()), atomic: true, ..Default::default() }).is_err(),
            "expected unpack to reject --prefix={bad_pref:?}"
        );
        assert!(!out.exists());
    }
    let full_bytes = fs::read(&cpk).unwrap();
    let trunc_cpk = td.join("trunc.cpk");
    fs::write(&trunc_cpk, &full_bytes[..full_bytes.len() / 2]).unwrap();
    assert!(verify(&trunc_cpk, None).is_err());

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn split_entropy_compact_meta_and_cross_entry_dedup_prefix_roundtrip() {
    use canonpack::{pack, sync, unpack, verify, CreateOpts, ExtractOpts};
    use canonpack::format::{Header, FLAG_COMPACT_META, FLAG_SHORT_CHUNK_HASH, FLAG_SPLIT_ENTROPY, FLAG_STRIPE_PREFIX};

    let td = temp_dir("v060_split_entropy");
    let src_v1 = td.join("v1");
    let src_v2 = td.join("v2");
    fs::create_dir_all(src_v1.join("plat-a")).unwrap();
    fs::create_dir_all(src_v1.join("plat-b")).unwrap();
    fs::create_dir_all(src_v2.join("plat-a")).unwrap();
    fs::create_dir_all(src_v2.join("plat-b")).unwrap();

    // Build two >= 1 MiB synthetic ELF64 x86-64 binaries in separate platform subtrees
    // that intentionally share a large identical `.rodata` chunk (triggering cross-entry dedup!)
    // so we test BOTH `FLAG_SPLIT_ENTROPY` + `FLAG_COMPACT_META` + `FLAG_SHORT_CHUNK_HASH` AND
    // `--prefix` extraction/sync when chunks deduplicate across subtrees!
    let make_elf = |seed: u32, text_shift: usize, shared_rodata: &[u8]| -> Vec<u8> {
        let ehdr_sz = 64usize;
        let text_off = 0x1000usize;
        let text_sz = 1_280 * 1024usize;
        let ro_off = text_off + text_sz;
        let ro_sz = shared_rodata.len();
        let text_va = 0x40_1000u64;
        let ro_va = text_va + text_sz as u64;
        let shstr_off = ro_off + ro_sz;
        let shstr = b"\0.text\0.rodata\0.shstrtab\0";
        let sh_off = (shstr_off + shstr.len() + 15) & !15;
        let total = sh_off + 4 * 64;
        let mut buf = vec![0u8; total];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // 64-bit
        buf[5] = 1; // LE
        buf[6] = 1;
        buf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        buf[20..24].copy_from_slice(&1u32.to_le_bytes());
        let phoff = 64u64;
        buf[32..40].copy_from_slice(&phoff.to_le_bytes());
        buf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        buf[52..54].copy_from_slice(&(ehdr_sz as u16).to_le_bytes());
        buf[54..56].copy_from_slice(&56u16.to_le_bytes());
        buf[56..58].copy_from_slice(&1u16.to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&4u16.to_le_bytes());
        buf[62..64].copy_from_slice(&3u16.to_le_bytes());
        // Write 1 PT_LOAD program header covering [text_va, ro_va + ro_sz)
        let po = phoff as usize;
        buf[po..po + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        buf[po + 4..po + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
        buf[po + 8..po + 16].copy_from_slice(&(text_off as u64).to_le_bytes());
        buf[po + 16..po + 24].copy_from_slice(&text_va.to_le_bytes());
        buf[po + 32..po + 40].copy_from_slice(&((text_sz + ro_sz) as u64).to_le_bytes());
        buf[po + 40..po + 48].copy_from_slice(&((text_sz + ro_sz) as u64).to_le_bytes());

        // Fill .text with realistic repeatable x86-64 instructions + E8 calls shifted by `text_shift`
        // (vary the non-call instruction bytes slightly across chunks so FastCDC produces distinct
        // chunks across plat-a and plat-b while `.rodata` stays 100% deduplicated across both!)
        let mut rng = seed;
        let mut p = 0usize;
        while p + 32 <= text_sz {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let idx = text_off + p;
            let cur_va = text_va + p as u64;
            buf[idx] = 0x55; // push rbp
            buf[idx + 1] = 0x48; buf[idx + 2] = 0x89; buf[idx + 3] = 0xE5; // mov rbp, rsp
            buf[idx + 4] = 0xE8; // call rel32
            let tgt = text_va + ((p / 1024) * 512 + text_shift) as u64;
            let rel = (tgt as i64 - (cur_va + 9) as i64) as i32;
            buf[idx + 5..idx + 9].copy_from_slice(&rel.to_le_bytes());
            buf[idx + 9] = 0x48; buf[idx + 10] = 0x8B; buf[idx + 11] = 0x05; // mov rax, [rip+disp]
            let r_tgt = ro_va + ((rng as usize) % (ro_sz - 16)) as u64;
            let rdisp = (r_tgt as i64 - (cur_va + 16) as i64) as i32;
            buf[idx + 12..idx + 16].copy_from_slice(&rdisp.to_le_bytes());
            // Unique register push/pop sequence per block so plat-a and plat-b `.text` do NOT dedup!
            let mut y = rng ^ (p as u32);
            for k in 16..32 {
                y = y.wrapping_mul(1664525).wrapping_add(1013904223);
                buf[idx + k] = 0x50 + ((y >> 28) as u8 & 0x0F);
            }
            p += 32;
        }
        buf[ro_off..ro_off + ro_sz].copy_from_slice(shared_rodata);
        buf[shstr_off..shstr_off + shstr.len()].copy_from_slice(shstr);

        let write_shdr = |b: &mut [u8], i: usize, name: u32, ty: u32, flags: u64, addr: u64, off: u64, sz: u64| {
            let o = sh_off + i * 64;
            b[o..o + 4].copy_from_slice(&name.to_le_bytes());
            b[o + 4..o + 8].copy_from_slice(&ty.to_le_bytes());
            b[o + 8..o + 16].copy_from_slice(&flags.to_le_bytes());
            b[o + 16..o + 24].copy_from_slice(&addr.to_le_bytes());
            b[o + 24..o + 32].copy_from_slice(&off.to_le_bytes());
            b[o + 32..o + 40].copy_from_slice(&sz.to_le_bytes());
        };
        write_shdr(&mut buf, 1, 1, 1, 0x6, text_va, text_off as u64, text_sz as u64);
        write_shdr(&mut buf, 2, 7, 1, 0x2, ro_va, ro_off as u64, ro_sz as u64);
        write_shdr(&mut buf, 3, 15, 3, 0x0, 0, shstr_off as u64, shstr.len() as u64);
        buf
    };

    // Shared .rodata (512 KiB -> total binary > 1 MiB!) -> forces identical chunks across plat-a and plat-b!
    let mut shared_ro = vec![0u8; 640 * 1024];
    let mut s = 0x9E37_79B9u32;
    for chunk in shared_ro.chunks_mut(4) {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        chunk.copy_from_slice(&(s & 0x00FF_FFFF).to_le_bytes());
    }
    let a_v1 = make_elf(0x1111_2222, 0, &shared_ro);
    let b_v1 = make_elf(0x3333_4444, 0, &shared_ro);
    let mut a_v2 = make_elf(0x1111_2222, 128, &shared_ro);
    // Perturb one small patch inside a_v2
    a_v2[0x5000..0x5040].fill(0x90);
    let b_v2 = make_elf(0x3333_4444, 64, &shared_ro);

    fs::write(src_v1.join("plat-a/app.so"), &a_v1).unwrap();
    fs::write(src_v1.join("plat-b/app.so"), &b_v1).unwrap();
    fs::write(src_v2.join("plat-a/app.so"), &a_v2).unwrap();
    fs::write(src_v2.join("plat-b/app.so"), &b_v2).unwrap();

    let cpk = td.join("v2.cpk");
    let opts = CreateOpts {
        level: 3,
        block_bytes: 1 << 20,
        cdc_avg_kb: 16,
        elf_canon: true,
        dict_chunks: true,
        order_invariant: false,
        preserve_mtime: false,
        sign_key: None,
    };
    pack(&src_v2, &cpk, opts).unwrap();

    // Verify all v0.6.0 header flags are active!
    let raw_cpk = fs::read(&cpk).unwrap();
    let hdr = Header::decode(&raw_cpk[..64]).unwrap();
    assert_ne!(hdr.flags & FLAG_COMPACT_META, 0, "expected FLAG_COMPACT_META");
    assert_ne!(hdr.flags & FLAG_SHORT_CHUNK_HASH, 0, "expected FLAG_SHORT_CHUNK_HASH");
    assert_ne!(hdr.flags & FLAG_STRIPE_PREFIX, 0, "expected FLAG_STRIPE_PREFIX");
    assert_ne!(hdr.flags & FLAG_SPLIT_ENTROPY, 0, "expected FLAG_SPLIT_ENTROPY");

    // Verify full verify + full unpack + selective --prefix unpack & sync for BOTH subtrees
    verify(&cpk, None).unwrap();

    let out_full = td.join("out_full");
    unpack(&cpk, &out_full, &ExtractOpts::default()).unwrap();
    assert_eq!(fs::read(out_full.join("plat-a/app.so")).unwrap(), a_v2);
    assert_eq!(fs::read(out_full.join("plat-b/app.so")).unwrap(), b_v2);

    for (plat, expected) in [("plat-a", &a_v2), ("plat-b", &b_v2)] {
        let out_p = td.join(format!("out_{plat}"));
        unpack(&cpk, &out_p, &ExtractOpts { prefix: Some(plat.into()), ..Default::default() }).unwrap();
        assert_eq!(fs::read(out_p.join("app.so")).unwrap(), *expected);
    }

    let out_sync_a = td.join("out_sync_a");
    let base_a = src_v1.join("plat-a");
    let st = sync(
        cpk.to_str().unwrap(),
        Some(base_a.as_path()),
        &out_sync_a,
        &ExtractOpts {
            prefix: Some("plat-a".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(st.reused_chunks > 0, "expected chunk reuse during --prefix sync");
    assert_eq!(fs::read(out_sync_a.join("app.so")).unwrap(), a_v2);

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn preserve_mtime_opt_in_roundtrip_and_determinism() {
    use canonpack::crypto_fs::{file_mtime_secs, set_path_mtime};
    use canonpack::format::{Header, FLAG_MTIME};
    use canonpack::{pack, sync, unpack, verify, CreateOpts, ExtractOpts};

    let td = std::env::temp_dir().join(format!(
        "canonpack_mtime_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&td);
    let src_v1 = td.join("v1");
    let src_v2 = td.join("v2");
    fs::create_dir_all(src_v1.join("sub")).unwrap();
    fs::create_dir_all(src_v2.join("sub")).unwrap();

    // Create files with distinct timestamps (including an old timestamp like 2021-01-01 and a newer 2025 timestamp)
    let t_old: i64 = 1_609_459_200; // 2021-01-01 00:00:00 UTC
    let t_mid: i64 = 1_700_000_000; // 2023-11-14 22:13:20 UTC
    let t_new: i64 = 1_740_000_000; // 2025-02-19 21:20:00 UTC
    let t_dir: i64 = 1_710_000_000; // 2024-03-09 16:00:00 UTC
    let t_root: i64 = 1_720_000_000; // 2024-07-03 10:40:00 UTC

    let big_body = vec![0x42u8; 40_000]; // multi-chunk in 16 KiB CDC mode
    let mut big_body_v2 = big_body.clone();
    big_body_v2[20_000..20_016].fill(0x99);

    fs::write(src_v1.join("a.txt"), b"hello v1\n").unwrap();
    fs::write(src_v1.join("sub/big.bin"), &big_body).unwrap();
    set_path_mtime(&src_v1.join("a.txt"), t_old).unwrap();
    set_path_mtime(&src_v1.join("sub/big.bin"), t_old).unwrap();
    set_path_mtime(&src_v1.join("sub"), t_dir).unwrap();
    set_path_mtime(&src_v1, t_root).unwrap();

    fs::write(src_v2.join("a.txt"), b"hello v1\n").unwrap(); // identical content, different mtime!
    fs::write(src_v2.join("sub/big.bin"), &big_body_v2).unwrap();
    fs::write(src_v2.join("sub/new.txt"), b"brand new file\n").unwrap();
    set_path_mtime(&src_v2.join("a.txt"), t_mid).unwrap();
    set_path_mtime(&src_v2.join("sub/big.bin"), t_new).unwrap();
    set_path_mtime(&src_v2.join("sub/new.txt"), t_old).unwrap();
    set_path_mtime(&src_v2.join("sub"), t_dir).unwrap();
    set_path_mtime(&src_v2, t_root).unwrap();

    // 1. Default mode (`preserve_mtime = false`) MUST NOT set FLAG_MTIME and MUST stay byte-identical
    //    even if source file mtimes change!
    let det_a = td.join("det_a.cpk");
    let det_b = td.join("det_b.cpk");
    pack(&src_v1, &det_a, CreateOpts { level: 3, cdc_avg_kb: 16, ..Default::default() }).unwrap();
    set_path_mtime(&src_v1.join("a.txt"), t_new).unwrap();
    pack(&src_v1, &det_b, CreateOpts { level: 3, cdc_avg_kb: 16, ..Default::default() }).unwrap();
    assert_eq!(fs::read(&det_a).unwrap(), fs::read(&det_b).unwrap(), "default archives must remain deterministic across mtime changes");
    let hdr_det = Header::decode(&fs::read(&det_a).unwrap()[..64]).unwrap();
    assert_eq!(hdr_det.flags & FLAG_MTIME, 0);
    set_path_mtime(&src_v1.join("a.txt"), t_old).unwrap();

    // 2. Opt-in `--preserve-mtime` sets FLAG_MTIME and round-trips exact mtimes across full extract,
    //    sync (including reused/reflinked unchanged files!), and diff/apply.
    let cpk_v2 = td.join("v2_mtime.cpk");
    pack(
        &src_v2,
        &cpk_v2,
        CreateOpts {
            level: 3,
            cdc_avg_kb: 16,
            dict_chunks: true,
            elf_canon: true,
            preserve_mtime: true,
            ..Default::default()
        },
    )
    .unwrap();
    let hdr_mt = Header::decode(&fs::read(&cpk_v2).unwrap()[..64]).unwrap();
    assert_ne!(hdr_mt.flags & FLAG_MTIME, 0, "expected FLAG_MTIME");
    verify(&cpk_v2, None).unwrap();

    let assert_v2_mtimes = |root: &Path, label: &str| {
        assert_eq!(file_mtime_secs(&fs::symlink_metadata(root.join("a.txt")).unwrap()), t_mid, "{label}: a.txt mtime");
        assert_eq!(file_mtime_secs(&fs::symlink_metadata(root.join("sub/big.bin")).unwrap()), t_new, "{label}: sub/big.bin mtime");
        assert_eq!(file_mtime_secs(&fs::symlink_metadata(root.join("sub/new.txt")).unwrap()), t_old, "{label}: sub/new.txt mtime");
        assert_eq!(file_mtime_secs(&fs::symlink_metadata(root.join("sub")).unwrap()), t_dir, "{label}: sub dir mtime");
        assert_eq!(file_mtime_secs(&fs::symlink_metadata(root).unwrap()), t_root, "{label}: root dir mtime");
    };

    // Full extract (`d`)
    let out_d = td.join("out_d");
    unpack(&cpk_v2, &out_d, &ExtractOpts { atomic: true, ..Default::default() }).unwrap();
    assert_eq!(dir_snapshot(&out_d), dir_snapshot(&src_v2));
    assert_v2_mtimes(&out_d, "unpack");

    // Incremental sync (`sync`) from v1 (where a.txt has identical bytes to v2, only mtime changed!)
    let out_sync = td.join("out_sync");
    let st = sync(
        cpk_v2.to_str().unwrap(),
        Some(src_v1.as_path()),
        &out_sync,
        &ExtractOpts { reflink: true, atomic: true, ..Default::default() },
    )
    .unwrap();
    assert!(st.reused_chunks > 0, "expected chunk reuse in sync");
    assert_eq!(dir_snapshot(&out_sync), dir_snapshot(&src_v2));
    assert_v2_mtimes(&out_sync, "sync");

    // Explicit delta (`diff --preserve-mtime` + `apply`)
    let upd = td.join("v1_to_v2_mtime.cpk");
    canonpack::create_diff_with_opts(&src_v1, &src_v2, &upd, 3, None, true).unwrap();
    let hdr_upd = Header::decode(&fs::read(&upd).unwrap()[..64]).unwrap();
    assert_ne!(hdr_upd.flags & FLAG_MTIME, 0, "expected FLAG_MTIME on delta");
    verify(&upd, None).unwrap();

    let out_apply = td.join("out_apply");
    canonpack::apply_diff(&src_v1, &upd, &out_apply, &ExtractOpts { atomic: true, ..Default::default() }).unwrap();
    assert_eq!(dir_snapshot(&out_apply), dir_snapshot(&src_v2));
    assert_v2_mtimes(&out_apply, "apply");

    // `import --preserve-mtime` from a .tar.gz preserves tar entry timestamps
    let tgz_path = td.join("src.tar.gz");
    {
        let f = fs::File::create(&tgz_path).unwrap();
        let enc = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
        let mut tb = tar::Builder::new(enc);
        let mut h = tar::Header::new_gnu();
        h.set_size(5);
        h.set_mode(0o644);
        h.set_mtime(t_old as u64);
        h.set_cksum();
        tb.append_data(&mut h, "cached.o", &b"hello"[..]).unwrap();
        tb.finish().unwrap();
    }
    let imp_cpk = td.join("imp_mtime.cpk");
    canonpack::import_archive(
        &tgz_path,
        &imp_cpk,
        CreateOpts { level: 3, preserve_mtime: true, ..Default::default() },
        false,
    )
    .unwrap();
    let out_imp = td.join("out_imp");
    unpack(&imp_cpk, &out_imp, &ExtractOpts::default()).unwrap();
    assert_eq!(fs::read(out_imp.join("cached.o")).unwrap(), b"hello");
    assert_eq!(
        file_mtime_secs(&fs::symlink_metadata(out_imp.join("cached.o")).unwrap()),
        t_old,
        "imported tar mtime"
    );

    let _ = fs::remove_dir_all(&td);
}
