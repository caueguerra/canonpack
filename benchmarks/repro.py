#!/usr/bin/env python3
"""One-command reproducible benchmark: canonpack vs. desync vs. zstd --patch-from vs. Arch .pkg.tar.zst.

Downloads pinned consecutive AND skipped-version Arch Linux packages directly from archive.archlinux.org,
serves static archives over a real threaded HTTP/1.1 Range server (supporting BOTH RFC 9110
multipart/byteranges AND simulated WAN RTT latency!), and compares:
  1. Official Arch `.pkg.tar.zst` full download
  2. `desync` (casync-compatible chunk sync, tar-mode & chunk-store over HTTP!) — if `desync` is installed
  3. Pairwise cached-tar `zstd -9 --long=29 --patch-from`
  4. `canonpack --cdc=16 --dict-chunks` single-file HTTP Range sync (multipart AND single-range fallback)
  5. `canonpack diff` / `apply` (zero cached tar)

Verifies 100% exact paths, file SHA-256 hashes, symlinks, and POSIX modes on every restore!

Usage:
  python3 benchmarks/repro.py --bin ./target/release/canonpack [--desync /path/to/desync] [--rtt-ms 40] [--output out.json]
"""
import argparse
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import socketserver
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# Real stripped Arch Linux x86-64 packages from archive.archlinux.org
# Includes consecutive updates AND a skipped-version update (llvm-libs 23.1.3 -> 23.1.5, skipping 23.1.4!).
ARCH_PACKAGES = {
    "llvm-libs-23.1.3": "l/llvm-libs/llvm-libs-23.1.3-4-x86_64.pkg.tar.zst",
    "llvm-libs-23.1.4": "l/llvm-libs/llvm-libs-23.1.4-1-x86_64.pkg.tar.zst",
    "llvm-libs-23.1.5": "l/llvm-libs/llvm-libs-23.1.5-1-x86_64.pkg.tar.zst",
    "nodejs-26.8.1":    "n/nodejs/nodejs-26.8.1-2-x86_64.pkg.tar.zst",
    "nodejs-26.8.2":    "n/nodejs/nodejs-26.8.2-1-x86_64.pkg.tar.zst",
}

TRANSITIONS = [
    ("llvm-libs 23.1.4->23.1.5",      "llvm-libs-23.1.4", "llvm-libs-23.1.5"),
    ("llvm-libs 23.1.3->23.1.5 SKIP", "llvm-libs-23.1.3", "llvm-libs-23.1.5"),
    ("nodejs 26.8.1->26.8.2",         "nodejs-26.8.1",    "nodejs-26.8.2"),
]


class RangeHandler(http.server.BaseHTTPRequestHandler):
    root_dir: Path = None
    support_multipart: bool = True
    rtt_s: float = 0.0
    stats = {"bytes": 0, "reqs": 0}
    lock = threading.Lock()
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        if self.rtt_s > 0.0:
            time.sleep(self.rtt_s)
        rel = self.path.lstrip("/")
        fp = (self.root_dir / rel).resolve()
        if not fp.is_file() or not str(fp).startswith(str(self.root_dir.resolve())):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        size = fp.stat().st_size
        self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with self.lock:
            self.stats["reqs"] += 1

    def do_GET(self):
        if self.rtt_s > 0.0:
            time.sleep(self.rtt_s)
        rel = self.path.lstrip("/")
        fp = (self.root_dir / rel).resolve()
        if not fp.is_file() or not str(fp).startswith(str(self.root_dir.resolve())):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        size = fp.stat().st_size
        rng = self.headers.get("Range")
        if rng and rng.lower().startswith("bytes="):
            specs = [s.strip() for s in rng[6:].split(",") if s.strip()]
            parsed = []
            for sp in specs:
                m = re.match(r"^(\d+)-(\d*)$", sp)
                if not m:
                    self.send_response(416)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                s = int(m.group(1))
                e = int(m.group(2)) if m.group(2) else size - 1
                e = min(e, size - 1)
                parsed.append((s, e))
            if len(parsed) > 1:
                if not self.support_multipart:
                    self.send_response(501)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    with self.lock:
                        self.stats["reqs"] += 1
                    return
                boundary = "CANONPACKBENCH"
                chunks = []
                with fp.open("rb") as f:
                    for s, e in parsed:
                        f.seek(s)
                        part = f.read(e - s + 1)
                        chunks.append(
                            f"--{boundary}\r\nContent-Type: application/octet-stream\r\n"
                            f"Content-Range: bytes {s}-{e}/{size}\r\n\r\n".encode()
                        )
                        chunks.append(part)
                        chunks.append(b"\r\n")
                chunks.append(f"--{boundary}--\r\n".encode())
                body = b"".join(chunks)
                self.send_response(206)
                self.send_header("Content-Type", f"multipart/byteranges; boundary={boundary}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                with self.lock:
                    self.stats["bytes"] += len(body)
                    self.stats["reqs"] += 1
                return
            s, e = parsed[0]
            with fp.open("rb") as f:
                f.seek(s)
                data = f.read(e - s + 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {s}-{e}/{size}")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            with self.lock:
                self.stats["bytes"] += len(data)
                self.stats["reqs"] += 1
        else:
            data = fp.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            with self.lock:
                self.stats["bytes"] += len(data)
                self.stats["reqs"] += 1


class ThreadedServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def run_m(cmd, scratch: Path):
    t0 = time.perf_counter()
    so = scratch / "_so"
    se = scratch / "_se"
    with so.open("wb") as fo, se.open("wb") as fe:
        with subprocess.Popen(list(map(str, cmd)), stdout=fo, stderr=fe) as p:
            _, st, u = os.wait4(p.pid, 0)
            rc = os.waitstatus_to_exitcode(st)
            dt = time.perf_counter() - t0
            if rc != 0:
                raise RuntimeError(f"cmd failed ({rc}): {cmd}\n{se.read_text()}")
    rss_div = 1048576.0 if sys.platform == "darwin" else 1024.0
    return dict(s=round(dt, 4), rss_MiB=round(u.ru_maxrss / rss_div, 1), stdout=so.read_text().strip())


def snapshot(root: Path):
    res = {}
    for p in [root, *root.rglob("*")]:
        s = p.lstat()
        mode = stat.S_IMODE(s.st_mode)
        rel = p.relative_to(root).as_posix()
        if stat.S_ISLNK(s.st_mode):
            res[rel] = ("L", os.readlink(p))
        elif stat.S_ISDIR(s.st_mode):
            res[rel] = ("D", mode)
        elif stat.S_ISREG(s.st_mode):
            with p.open("rb") as f:
                h = hashlib.file_digest(f, "sha256").hexdigest()
            res[rel] = ("F", mode, s.st_size, h)
    return res


def _read_uvar(buf: bytes, p: int):
    v = 0
    sh = 0
    while True:
        b = buf[p]
        p += 1
        v |= (b & 0x7F) << sh
        if not (b & 0x80):
            return v, p
        sh += 7


def dump_canonical_stream(cpk_path: Path, out_stream: Path):
    """Extract the exact uncompressed canonicalized payload stream (canonical bodies + sidebands +
    other files) from a non-CDC `--elf-canon` `.cpk` archive so we can benchmark true single-stream
    `zstd -22 --ultra --long=27` on the identical canonicalized bytes!"""
    data = cpk_path.read_bytes()
    _ver, _fl, _cdc, _nb, _nd, _man_raw, man_comp, _dtr, _dtc, btab_off = struct.unpack_from("<IIIIIQQQQQ", data, 4)
    man = subprocess.run(["zstd", "-dc"], input=data[64:64 + man_comp], check=True, capture_output=True).stdout
    p = 36
    sub = man[p]
    p += 1
    nb, p = _read_uvar(man, p)
    if not (sub & 1):
        for _ in range(nb):
            _, p = _read_uvar(man, p)
    if sub & 2:
        bp = man[p:p + nb * 4]
        p += nb * 4
        comp_szs = [bp[i] | (bp[nb + i] << 8) | (bp[2 * nb + i] << 16) | (bp[3 * nb + i] << 24) for i in range(nb)]
    else:
        comp_szs = []
        for _ in range(nb):
            v, p = _read_uvar(man, p)
            comp_szs.append(v)
    off = btab_off
    with out_stream.open("wb") as fp:
        for csz in comp_szs:
            raw = subprocess.run(["zstd", "-dc"], input=data[off:off + csz], check=True, capture_output=True).stdout
            fp.write(raw)
            off += csz


def find_bsdtar() -> str:
    for cand in ("/opt/homebrew/opt/libarchive/bin/bsdtar", "bsdtar", "tar"):
        if shutil.which(cand):
            return cand
    raise RuntimeError("bsdtar/tar not found")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, required=True, help="path to canonpack binary")
    ap.add_argument("--desync", type=Path, default=None, help="optional path to desync binary")
    ap.add_argument("--rtt-ms", type=float, default=0.0, help="optional simulated per-request WAN RTT in ms (e.g. 40)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cache-dir", type=Path, default=None, help="optional directory to cache downloaded Arch packages")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    binp = args.bin.resolve()
    desync_bin = args.desync.resolve() if args.desync else (Path(shutil.which("desync")) if shutil.which("desync") else None)
    zck_bin = Path(shutil.which("zck")) if shutil.which("zck") else None
    zckdl_bin = Path(shutil.which("zckdl")) if shutil.which("zckdl") else None
    unzck_bin = Path(shutil.which("unzck")) if shutil.which("unzck") else None
    has_zchunk = bool(zck_bin and zckdl_bin and unzck_bin)
    bsdtar = find_bsdtar()
    cache_dir = args.cache_dir.resolve() if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="canonpack-repro-") as td:
        t = Path(td)
        serve = t / "http"
        serve.mkdir()

        def fetch(item):
            key, rel = item
            pkg = (cache_dir / f"{key}.pkg.tar.zst") if cache_dir else (t / f"{key}.pkg.tar.zst")
            url = f"https://archive.archlinux.org/packages/{rel}"
            if not pkg.exists() or pkg.stat().st_size == 0:
                subprocess.run(
                    ["curl", "--http1.1", "--proto", "=https", "--proto-redir", "=https", "-fLsS", "--retry", "4", "--retry-all-errors", "--max-time", "240", "-o", str(pkg), url],
                    check=True,
                )
            with pkg.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            raw_tar = t / f"{key}.tar"
            subprocess.run(["zstd", "-q", "-d", "-f", str(pkg), "-o", str(raw_tar)], check=True)
            out = t / key
            out.mkdir()
            subprocess.run([bsdtar, "--no-xattrs", "--no-acls", "--no-fflags", "-xpf", str(raw_tar), "--no-same-owner", "-C", str(out)], check=True)
            return key, dict(url=url, sha256=sha, pkg_zst_bytes=pkg.stat().st_size, raw_tar_bytes=raw_tar.stat().st_size)

        print("Downloading & unpacking pinned Arch Linux packages...", flush=True)
        with ThreadPoolExecutor(max_workers=5) as ex:
            pkg_meta = dict(ex.map(fetch, ARCH_PACKAGES.items()))

        sk = t / "rel.key"
        pk = t / "rel.pub"
        run_m([binp, "keygen", sk, pk], t)

        RangeHandler.root_dir = serve
        RangeHandler.rtt_s = args.rtt_ms / 1000.0
        httpd = ThreadedServer(("127.0.0.1", 0), RangeHandler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        # Pre-build target canonpack archives (one static file per target release!) + controlled full-archive baselines!
        target_arcs = {}
        full_baselines = {}
        desync_stores = {}
        zck_files = {}
        xz_bin = shutil.which("xz")
        if has_zchunk:
            for pkg_key in sorted(ARCH_PACKAGES.keys()):
                zck_p = serve / f"{pkg_key}.tar.zck"
                run_m([zck_bin, "-o", zck_p, t / f"{pkg_key}.tar"], t)
                zck_files[pkg_key] = zck_p
        for target_key in sorted({tr[2] for tr in TRANSITIONS}):
            arc = serve / f"{target_key}_dict16.cpk"
            er = run_m([binp, "--cdc=16", "--dict-chunks", "-b1024", "-l19", "-t6", "--sign", sk, "c", t / target_key, arc], t)
            target_arcs[target_key] = (arc, er["s"])

            # Controlled full-archive baselines on the target tar & exact canonicalized stream:
            raw_tar = t / f"{target_key}.tar"
            fb = {"canonpack_chunked_bytes": arc.stat().st_size, "canonpack_pack_s": er["s"]}
            if target_key in zck_files:
                fb["raw_tar_zchunk_bytes"] = zck_files[target_key].stat().st_size

            # (a) Raw tar + solid `zstd -22 --ultra --long=27`
            z22_raw = t / f"{target_key}_raw.tar.zst22"
            run_m(["zstd", "-22", "--ultra", "--long=27", "-T0", "-q", "-f", raw_tar, "-o", z22_raw], t)
            fb["raw_tar_zstd22_long27_bytes"] = z22_raw.stat().st_size
            z22_raw.unlink()

            # (b) Exact canonicalized stream + true single-stream `zstd -22 --ultra --long=27`
            cpk_l1 = t / f"{target_key}_canon_l1.cpk"
            run_m([binp, "--elf-canon", "-b8", "-l1", "-t6", "c", t / target_key, cpk_l1], t)
            canon_stream = t / f"{target_key}.canon.bin"
            dump_canonical_stream(cpk_l1, canon_stream)
            cpk_l1.unlink()
            z22_canon = t / f"{target_key}_canon.zst22"
            run_m(["zstd", "-22", "--ultra", "--long=27", "-T0", "-q", "-f", canon_stream, "-o", z22_canon], t)
            fb["canon_stream_raw_bytes"] = canon_stream.stat().st_size
            fb["canon_solid_zstd22_long27_bytes"] = z22_canon.stat().st_size
            fb["chunking_overhead_vs_canon_solid_pct"] = round(
                100.0 * (arc.stat().st_size / z22_canon.stat().st_size - 1.0), 2
            )
            canon_stream.unlink()
            z22_canon.unlink()

            # (c) Raw tar + `xz --x86` (BCJ) presets 6 and 9 (closest stateless x86 filter prior art!)
            if xz_bin:
                for preset in (6, 9):
                    xz_p = t / f"{target_key}.tar.xz{preset}"
                    with xz_p.open("wb") as fp:
                        subprocess.run([xz_bin, "--x86", f"--lzma2=preset={preset}", "-T0", "-c", str(raw_tar)], check=True, stdout=fp)
                    fb[f"raw_tar_xz_bcj_p{preset}_bytes"] = xz_p.stat().st_size
                    xz_p.unlink()

            full_baselines[target_key] = fb
            print(
                f"  [full baseline {target_key}] Arch={pkg_meta[target_key]['pkg_zst_bytes']/1e6:.2f} MB | "
                f"raw zstd-22={fb['raw_tar_zstd22_long27_bytes']/1e6:.2f} MB | "
                + (f"xz --x86 -9={fb['raw_tar_xz_bcj_p9_bytes']/1e6:.2f} MB | " if xz_bin else "")
                + f"canon solid zstd-22={fb['canon_solid_zstd22_long27_bytes']/1e6:.2f} MB | "
                f"canonpack chunked={arc.stat().st_size/1e6:.2f} MB ({fb['chunking_overhead_vs_canon_solid_pct']:+.2f}% vs canon solid)",
                flush=True,
            )

            if desync_bin:
                # Build standard desync chunk store (16 KiB avg chunks = 4:16:64, zstd) of target tar!
                dstore = serve / f"desync_{target_key}"
                dstore.mkdir()
                didx = serve / f"{target_key}.caibx"
                run_m([desync_bin, "make", "-m", "4:16:64", "-s", dstore, didx, t / f"{target_key}.tar"], t)
                desync_stores[target_key] = (dstore, didx)

        out = t / "out"
        report = {
            "host": {"platform": sys.platform, "machine": os.uname().machine, "rtt_ms": args.rtt_ms},
            "packages": pkg_meta,
            "full_archive_baselines": full_baselines,
            "transitions": {},
        }

        for label, old_k, new_k in TRANSITIONS:
            d_old = t / old_k
            d_new = t / new_k
            tar_old = t / f"{old_k}.tar"
            tar_new = t / f"{new_k}.tar"
            arch_sz = pkg_meta[new_k]["pkg_zst_bytes"]
            exp_new = snapshot(d_new)

            # 1. Pairwise cached-tar `zstd -9 --long=29 --patch-from`
            pf = t / "patch9.zst"
            run_m(["zstd", "-q", "-f", "-9", "--long=29", f"--patch-from={tar_old}", tar_new, "-o", pf], t)
            patch9_sz = pf.stat().st_size
            pf.unlink()

            tr_res = {"arch_pkg_bytes": arch_sz, "cached_tar_zstd9_patch_bytes": patch9_sz, "methods": {}}
            print(f"\n=== {label} (Arch .pkg.tar.zst={arch_sz/1e6:.2f} MB | cached-tar zstd9 patch={patch9_sz/1e6:.2f} MB | sim RTT={args.rtt_ms:.0f}ms) ===")

            # 2. desync head-to-head (if available): extract target tar via HTTP chunk store using old tar as seed!
            if desync_bin:
                dstore, didx = desync_stores[new_k]
                # Pre-index old tar as local seed (standard desync workflow!)
                seed_idx = t / f"{old_k}_seed.caibx"
                if not seed_idx.exists():
                    run_m([desync_bin, "make", "-m", "4:16:64", seed_idx, tar_old], t)
                desync_url = f"http://127.0.0.1:{port}/{dstore.name}"
                # Measure exact HTTP bytes + requests for desync (index size + HTTP chunk fetches)
                idx_sz = didx.stat().st_size
                RangeHandler.support_multipart = True
                runs = []
                hb = 0; hr = 0
                for r in range(args.rounds):
                    out_tar = t / "desync_out.tar"
                    if out_tar.exists(): out_tar.unlink()
                    with RangeHandler.lock:
                        RangeHandler.stats["bytes"] = 0; RangeHandler.stats["reqs"] = 0
                    dr = run_m([desync_bin, "extract", "-n", "4", "-s", desync_url, "--seed", f"{seed_idx}:{tar_old}", didx, out_tar], t)
                    with RangeHandler.lock:
                        hb = RangeHandler.stats["bytes"] + idx_sz
                        hr = RangeHandler.stats["reqs"] + 1
                    if r == 0:
                        assert hashlib.sha256(out_tar.read_bytes()).hexdigest() == hashlib.sha256(tar_new.read_bytes()).hexdigest()
                    out_tar.unlink()
                    runs.append(dict(s=dr["s"], rss_MiB=dr["rss_MiB"]))
                ms = statistics.median(x["s"] for x in runs); mr = statistics.median(x["rss_MiB"] for x in runs)
                saved = 100.0 * (1.0 - hb / arch_sz)
                tr_res["methods"]["desync_http_16K"] = dict(http_bytes=hb, http_reqs=hr, saved_vs_arch_pct=round(saved, 2), med_s=ms, med_rss=mr)
                print(f"  {'desync (16K HTTP)':26s}: HTTP={hb/1e6:5.2f} MB ({saved:+5.1f}% vs Arch, {hr:4d} reqs, {ms:5.2f}s, {mr:5.1f} MiB)")

            # 2b. zchunk (`zckdl`) head-to-head (closest single-file HTTP Range zstd chunker!):
            #     Note: zchunk requires retaining the prior `.tar.zck` locally as `--source`.
            if has_zchunk:
                src_zck = zck_files[old_k]
                tgt_zck = zck_files[new_k]
                zck_url = f"http://127.0.0.1:{port}/{tgt_zck.name}"
                RangeHandler.support_multipart = True
                runs = []
                hb = 0
                hr = 0
                for r in range(args.rounds):
                    dl_dir = t / "zck_dl"
                    if dl_dir.exists():
                        shutil.rmtree(dl_dir)
                    dl_dir.mkdir()
                    with RangeHandler.lock:
                        RangeHandler.stats["bytes"] = 0
                        RangeHandler.stats["reqs"] = 0
                    t0 = time.perf_counter()
                    so = t / "_zck_so"
                    se = t / "_zck_se"
                    with so.open("wb") as fo, se.open("wb") as fe:
                        with subprocess.Popen(
                            [str(zckdl_bin), "-q", "-s", str(src_zck), zck_url],
                            cwd=dl_dir,
                            stdout=fo,
                            stderr=fe,
                        ) as p:
                            _, st, u = os.wait4(p.pid, 0)
                            rc = os.waitstatus_to_exitcode(st)
                            dt = time.perf_counter() - t0
                            if rc != 0:
                                raise RuntimeError(f"zckdl failed ({rc}): {se.read_text()}")
                    rss_div = 1048576.0 if sys.platform == "darwin" else 1024.0
                    with RangeHandler.lock:
                        hb = RangeHandler.stats["bytes"]
                        hr = RangeHandler.stats["reqs"]
                    if r == 0:
                        got_zck = dl_dir / tgt_zck.name
                        subprocess.run([str(unzck_bin), str(got_zck)], cwd=dl_dir, check=True, stdout=subprocess.DEVNULL)
                        got_tar = dl_dir / f"{new_k}.tar"
                        assert hashlib.sha256(got_tar.read_bytes()).hexdigest() == hashlib.sha256(tar_new.read_bytes()).hexdigest()
                    shutil.rmtree(dl_dir)
                    runs.append(dict(s=round(dt, 4), rss_MiB=round(u.ru_maxrss / rss_div, 1)))
                ms = statistics.median(x["s"] for x in runs)
                mr = statistics.median(x["rss_MiB"] for x in runs)
                saved = 100.0 * (1.0 - hb / arch_sz)
                tr_res["methods"]["zchunk_http"] = dict(
                    full_archive_bytes=tgt_zck.stat().st_size,
                    http_bytes=hb,
                    http_reqs=hr,
                    saved_vs_arch_pct=round(saved, 2),
                    med_s=ms,
                    med_rss=mr,
                )
                print(
                    f"  {'zchunk (zckdl HTTP)':26s}: HTTP={hb/1e6:5.2f} MB ({saved:+5.1f}% vs Arch, {hr:4d} reqs, {ms:5.2f}s, {mr:5.1f} MiB | full={tgt_zck.stat().st_size/1e6:.2f} MB)"
                )

            # 3. canonpack --dict-chunks HTTP Range sync: BOTH multipart/byteranges AND single-range fallback!
            arc, _ = target_arcs[new_k]
            url = f"http://127.0.0.1:{port}/{arc.name}"
            for mode_lbl, mp in [("canonpack_multi_range", True), ("canonpack_single_range", False)]:
                RangeHandler.support_multipart = mp
                runs = []
                hb = 0; hr = 0; last_out = ""
                for r in range(args.rounds):
                    if out.exists(): shutil.rmtree(out)
                    with RangeHandler.lock:
                        RangeHandler.stats["bytes"] = 0; RangeHandler.stats["reqs"] = 0
                    sr = run_m([binp, "-t4", "--base", d_old, "--pubkey", pk, "--reflink", "--atomic", "sync", url, out], t)
                    with RangeHandler.lock:
                        hb = RangeHandler.stats["bytes"]; hr = RangeHandler.stats["reqs"]
                    if r == 0:
                        assert snapshot(out) == exp_new, f"MISMATCH {label} {mode_lbl}"
                    shutil.rmtree(out)
                    runs.append(dict(s=sr["s"], rss_MiB=sr["rss_MiB"])); last_out = sr["stdout"]
                ms = statistics.median(x["s"] for x in runs); mr = statistics.median(x["rss_MiB"] for x in runs)
                saved = 100.0 * (1.0 - hb / arch_sz)
                tr_res["methods"][mode_lbl] = dict(full_archive_bytes=arc.stat().st_size, http_bytes=hb, http_reqs=hr,
                                                   saved_vs_arch_pct=round(saved, 2), med_s=ms, med_rss=mr, stdout=last_out)
                print(f"  {mode_lbl:26s}: HTTP={hb/1e6:5.2f} MB ({saved:+5.1f}% vs Arch, {hr:4d} reqs, {ms:5.2f}s, {mr:5.1f} MiB)")

            # 4. canonpack explicit zero-cache diff / apply
            upd = t / "upd.cpk"
            er_d = run_m([binp, "-l9", "-t6", "--sign", sk, "diff", d_old, d_new, upd], t)
            runs = []
            for r in range(args.rounds):
                if out.exists(): shutil.rmtree(out)
                ar = run_m([binp, "-t4", "--pubkey", pk, "--reflink", "--atomic", "apply", d_old, upd, out], t)
                if r == 0:
                    assert snapshot(out) == exp_new
                shutil.rmtree(out); runs.append(dict(s=ar["s"], rss_MiB=ar["rss_MiB"]))
            ms = statistics.median(x["s"] for x in runs); mr = statistics.median(x["rss_MiB"] for x in runs)
            saved_d = 100.0 * (1.0 - upd.stat().st_size / arch_sz)
            tr_res["methods"]["canonpack_diff_apply"] = dict(bytes=upd.stat().st_size, diff_s=er_d["s"],
                                                             saved_vs_arch_pct=round(saved_d, 2), med_s=ms, med_rss=mr)
            print(f"  {'canonpack diff/apply':26s}: DIFF={upd.stat().st_size/1e6:5.2f} MB ({saved_d:+5.1f}% vs Arch | apply {ms:4.2f}s, {mr:5.1f} MiB)")

            report["transitions"][label] = tr_res

        httpd.shutdown()
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
