# canonpack

`canonpack` is a Rust archiver and HTTP Range sync engine that lets **one static file on S3, a CDN, or GitHub Releases** serve both full first installs and version-independent incremental binary updates—with no server-side patch matrix and no cached tarballs on the client.

Content-defined chunking tools (`zchunk`, `casync`/`desync`, OCI `zstd:chunked`) work well on modular files, but break down on compiled executables: shifting a single function changes thousands of relative calls, `RIP`-relative references, and unwind pointers, collapsing raw chunk reuse to ~6%. `canonpack` reversibly canonicalizes executables before chunking—covering ELF64 (x86-64/ARM64), Mach-O (ARM64), and Windows PE32+ (x86-64/ARM64), plus lossless BF16/FP16 `.safetensors`—rebuilds derived linker tables at decode time, and verifies every install with Ed25519 + `BLAKE3` (100% SHA-256 bit-exact).

| Update (40 ms WAN RTT, 100% SHA-256 exact) | Official `.pkg.tar.zst` | `zchunk` 1.5.5 (`zckdl` HTTP) | `canonpack` full `.cpk` | `canonpack` HTTP `sync` (1 file) | `canonpack diff -l19` (0 cache) |
|---|---:|---:|---:|---:|---:|
| `llvm-libs 23.1.4 → 23.1.5` (173 MB, 4 ELFs) | 43.46 MB | 51.38 MB (3 reqs) | **37.30 MB** (-14.2%) | **5.84 MB** (-86.6%, 6 reqs) | **1.33 MB** (-96.9%) |
| `llvm-libs 23.1.3 → 23.1.5` (skipped `23.1.4`) | 43.46 MB | 51.52 MB (3 reqs) | **37.30 MB** (-14.2%) | **6.88 MB** (-84.2%, 7 reqs) | **1.43 MB** (-96.7%) |
| `nodejs 26.8.1 → 26.8.2` (65 MB, 63 MB ELF) | 17.08 MB | 16.63 MB (3 reqs) | **14.32 MB** (-16.2%) | **1.52 MB** (-91.1%, 2 reqs) | **0.21 MB** (-98.8%) |

- **Controlled baseline:** Canonicalizing `llvm-libs` / `nodejs` into a single solid `zstd -22 --ultra --long=27` stream yields `36.85` / `14.09 MB`—beating `tar | xz --x86 -9` (BCJ + LZMA2: `39.23` / `15.23 MB`) by 6.1–7.5% before chunking; chunking for HTTP Range sync adds only `+1.23%` / `+1.67%` overhead.
- **Technical report & ablations (including rejected approaches):** [`docs/PAPER.md`](docs/PAPER.md)
- **Wire format specification:** [`docs/FORMAT.md`](docs/FORMAT.md)
- **Reproduce locally:** `python3 benchmarks/repro.py --bin ./target/release/canonpack --rtt-ms 40`

<p align="center">
  <img src="docs/assets/demo.gif" alt="canonpack syncing Arch Linux llvm-libs 23.1.4 to 23.1.5 in 5.84 MB over 6 HTTP Range requests" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/benchmarks.svg" alt="Update wire sizes across Linux ELF, Rust LTO, OCI Docker, and BF16 checkpoints" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/how-it-works.svg" alt="Pointer-shift cascade vs stateless canonicalization and single-file HTTP Range sync" width="100%"/>
</p>

---

## Benchmarks

### 1. Stripped Arch Linux packages vs. `zchunk`, `desync`, and `zstd --patch-from`

Reproducible via `benchmarks/repro.py` over a real HTTP/1.1 Range server (`40 ms` simulated WAN RTT, Ed25519 verified, `--reflink --atomic`, exact `SHA-256`, symlink, and mode check). Raw `v0.7.0` results are checked into [`benchmarks/data/repro_v0_7_0_rtt40.json`](benchmarks/data/repro_v0_7_0_rtt40.json) (macOS arm64) and [`benchmarks/data/linux_x86_64_rtt40.json`](benchmarks/data/linux_x86_64_rtt40.json) (native Linux x86-64 CI, matching to the exact byte).

| Package transition | Official `.pkg.tar.zst` | `canonpack` full `.cpk` | `zchunk` 1.5.5 (`zckdl` HTTP) | `desync` v1.1.5 (16K HTTP) | Cached-tar `zstd -9 --patch-from` | `canonpack` multi-range HTTP `sync` | `canonpack diff`/`apply` (`-l9` / `-l19`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llvm-libs 23.1.4 → 23.1.5` (173 MB, 4 ELFs) | 43.46 MB | **37.30 MB** (-14.2%) | 51.38 MB (3 reqs, full 58.90 MB) | 57.21 MB (6,780 reqs, 75.7 s) | 21.09 MB | **5.84 MB** (-86.6%, 6 reqs, 1.66 s) | **1.64 MB** (-96.2%) / **1.33 MB** (-96.9%) |
| `llvm-libs 23.1.3 → 23.1.5` (skipped `23.1.4`) | 43.46 MB | **37.30 MB** (-14.2%) | 51.52 MB (3 reqs, full 58.90 MB) | 57.40 MB (6,815 reqs, 75.9 s) | 21.93 MB | **6.88 MB** (-84.2%, 7 reqs, 1.65 s) | **1.75 MB** (-96.0%) / **1.43 MB** (-96.7%) |
| `nodejs 26.8.1 → 26.8.2` (65 MB, 63 MB ELF) | 17.08 MB | **14.32 MB** (-16.2%) | 16.63 MB (3 reqs, full 23.34 MB) | 18.70 MB (2,299 reqs, 25.7 s) | 5.02 MB | **1.52 MB** (-91.1%, 2 reqs, 0.69 s) | **0.27 MB** (-98.4%) / **0.21 MB** (-98.8%) |
| `rust 1.99.0 → 1.99.1` (324 MB, ELFs + `.rmeta`/`.rlib`) | 83.84 MB | 86.84 MB | — | — (raw CDC: 96.4 MB) | 58.23 MB | 74.76 MB (-10.8%; see notes below) | **22.58 MB** (-73.1%) / **16.15 MB** (-80.7%) |

- **Controlled full-archive ablation:** Canonicalizing `llvm-libs 23.1.5` and `nodejs 26.8.2` into a single uncompressed stream and running `zstd -22 --ultra --long=27` directly yields **`36.85 MB` / `14.09 MB`**—beating raw `tar | zstd -22 --long=27` (`42.87` / `17.06 MB`) by **14.0–17.4%** and `tar | xz --x86 -9` (`39.23` / `15.23 MB`, BCJ + LZMA2) by **6.1–7.5%** before chunking even enters. Adding chunking + split-entropy framing for HTTP Range sync adds **`+1.23%` to `+1.67%`** overhead (`37.30` / `14.32 MB`), while transferring **8.8× less wire than `zchunk`** on `llvm-libs` and **10.9× less than `zchunk`** on `nodejs` (even though `zchunk` already batches into 3 HTTP requests).
- RFC 9110 `multipart/byteranges` batches `llvm-libs` from `241 → 6` HTTP requests (`nodejs`: `37 → 2`), with automatic fallback to keep-alive single-range GETs on servers that return `400`/`416`/`501` (such as S3 and GitHub Releases CDN).
- On Arch `rust`, `.rmeta` internal `LazyValue` offsets and bit-packed `.llvmbc` inside `.rlib` archives resist stateless CDC; `canonpack diff`/`apply` (a zero-cache pairwise delta mode, analogous to `zstd --patch-from` or `Zucchini` without requiring a retained base tarball) reduces the update to **`16.15 MB` (-80.7%)**.

### 2. Order-invariant function & unwind chunking (`--fn-order`) on LTO / Rust CGU builds

ThinLTO, PGO, BOLT, and Rust parallel-CGU builds shuffle function layout across releases, breaking linear chunking even after address canonicalization. `--fn-order` extracts function spans from `.eh_frame` FDEs (ELF64) or `.pdata` (PE32+), deduplicates and lexicographically sorts functions, FDEs, and `.gcc_except_table` LSDAs before 2-tier function-aligned chunking, and appends a compact permutation table. Measured on Arch `rust 1.99.0 → 1.99.1`:

| Binary (`1.99.0 → 1.99.1`) | Raw | `zstd -19` | Raw FastCDC 16K | Linear canonical sync | `--fn-order` full / sync |
|---|---:|---:|---:|---:|---:|
| `cargo` (34,913 funcs, 98.6% exact) | 26.7 MB | 7.89 MB | 9.36 MB (+18.7%) | 5.25 MB (-33.5%) | **6.31 MB** (-20.0%, 69 ms) / **2.09 MB** (-73.5%) |
| `clippy-driver` (14,000 funcs, 99.1% exact) | 12.3 MB | 3.31 MB | 3.77 MB (+13.7%) | 1.99 MB (-40.1%) | **2.73 MB** (-17.5%, 43 ms) / **0.96 MB** (-71.0%) |
| `rustdoc` (10,830 funcs, 97.3% exact) | 11.4 MB | 4.31 MB | 3.27 MB (-24.3%) | 1.91 MB (-55.8%) | **3.87 MB** (-10.2%, 41 ms) / **0.71 MB** (-83.5%) |
| `librustc_driver.so` (173,574 funcs, 80.6% exact) | 97.8 MB | 29.21 MB | 35.46 MB (+21.4%) | 22.92 MB (-21.5%) | **22.61 MB** (-22.6%, 234 ms) / **14.56 MB** (-50.2%) |

### 3. Cross-platform binaries, OCI images, and BF16 `.safetensors`

| Workload (100% SHA-256 bit-exact) | Baseline | Intermediate baseline | `canonpack` full | `canonpack` update (`sync` / `diff`) |
|---|---:|---:|---:|---:|
| `Node.js 22.14 → 22.15` Linux ARM64 (unstripped, 118.3 MB) | `zstd -19`: 30.50 MB | Raw FastCDC: 24–25 MB | **26.86 MB** (-11.9%) | `sync` **10.94 MB** (-64.1%) / `diff -l19` **5.18 MB** (-83.0%) |
| `Node.js 22.14 → 22.15` macOS ARM64 (Mach-O, 109.4 MB) | `zstd -19`: 25.77 MB | Raw FastCDC: ~23 MB | **21.32 MB** (-17.3%) | `sync` **6.40 MB** (-75.2%) / `diff -l19` **4.22 MB** (-83.6%) |
| `Node.js 22.14 → 22.15` Windows x86-64 (`node.exe`, 84.5 MB) | `zstd -19`: 24.08 MB | Raw FastCDC: 17.02 MB | **21.23 MB** (-11.8%) | `sync` **10.99 MB** (-54.4%) / `diff -l19` **5.38 MB** (-77.7%) |
| OCI `node:22.14 → 22.15-bookworm-slim` (224.2 MB, 6,152 files) | `tar.gz`: 76.35 MB | `zstd:chunked`: 33.53 MB | 57.27 MB | `sync` **13.40 MB** (-82.4%) / `diff -l9` **6.89 MB** (-91.0%) |
| HuggingFace `SmolLM2-135M` BF16 Base → Instruct (269.06 MB) | Raw: 269.06 MB | `zstd --patch-from`: 208.54 MB (0% delta) | **186.96 MB** (-30.5%, 1.52 GB/s) | `diff` **138.05 MB** (-48.7% vs raw, 849 MB/s apply) |
| `.NET 8.0.400 → 8.0.401` SDK (579.2 MB, 4,631 files) | `tar.zst -19`: 153.40 MB | — | **135.32 MB** (0.41 s, 2.4× faster) | `sync` **14.34 MB** (-90.6%, 19 reqs) / `diff` **1.61 MB** (-98.9%) |

---

## How it works

1. **Stateless binary canonicalization, derived-table synthesis & in-place data transforms (`src/elf_canon/`):**
   - **x86-64 (ELF64 & PE32+):** An instruction-length scanner walks `.text`, zeroes `CALL` and `RIP`-relative displacements into compact target sidebands, keeps intra-function near branches (`|rel32| < 32 KiB`) verbatim in `.text`, masks far branches (`>= 32 KiB`), in-range 32-bit addresses / MSVC jump-table RVAs, and aligned 64-bit pointers in `.rodata`/`.rdata`/`.data.rel.ro`, and embeds 4 MiB checkpoints for parallel decode.
   - **ARM64 (ELF64, Mach-O, PE32+):** Keeps intra-function near `B` branches (`|imm26| < 32 KiB`) verbatim, masks `BL` and far `B` branches, `ADRP` 21-bit page loads (with a 64-instruction SIMD-safe register window), paired `ADD`/`LDR`/`STR` 12-bit offsets, and 64-bit constant pointers (including Mach-O `__DATA_CONST.__const`).
   - **Unwind tables, order-invariant function sorting, derived linker tables & in-place data transforms:** Canonicalizes DWARF `.eh_frame` FDEs and LSDAs (optionally lexicographically sorting and deduplicating functions, FDEs, and LSDAs under `--fn-order` to survive LTO/CGU reordering); rebuilds derived linker tables at decode with 0 bytes stored (ELF `.eh_frame_hdr`, `.gnu.hash`, Mach-O `LC_CODE_SIGNATURE` CodeDirectory SHA-256 hashes, Mach-O dyld export trie, `LC_FUNCTION_STARTS`, PE Export AON/AOO, PE `.reloc`); columnar-compresses Mach-O `nlist_64`, PE `.pdata`/`UNWIND_INFO`, and ELF `.rela.dyn`/`.symtab`/`.dynsym`; and applies in-place RFC 4648 Base64 decode (`>= 16 KiB` blobs) + monotonic integer lookup-table delta-planing inside read-only sections.
2. **Single-pass Zstd sequence splitting & clustered shared entropy tables (`--dict-chunks`, `src/seq_split.rs`):**
   - Canonical `.text`, `.rodata`, `.eh_frame`, `.data.rel.ro`, and large string sections are cut with normalized FastCDC (`src/cdc.rs`) into 1-chunk blocks (avoiding block amplification during Range sync).
   - Runs `ZSTD_generateSequences` once per section (up to a 64 MiB sliding window, eliminating the intra-stripe blind gap), clusters per-chunk histograms via k-means into tiny (~150 B) exact-alphabet Huffman+FSE entropy dictionaries (similar in spirit to Brotli's histogram clustering), and stores each chunk as a 1-byte-tagged raw Zstd block decoded against its reconstructed preceding section bytes via `ZSTD_insertBlock`. *(Note: chunks within a canonical section depend on preceding section bytes — locally reused or fetched — so partial sync works cleanly while arbitrary single-chunk random access does not.)*
3. **Self-describing `CPX5` container (`src/format.rs`, `src/source.rs`):**
   - The `64 B` header, predictive columnar manifest (128-bit chunk IDs + full 256-bit whole-file `BLAKE3` verification, embedded block table, recurrence-coded prefix refs), and optional `100 B` Ed25519 signature sit contiguously at byte `0` (backward-compatible with `v0.1.0`–`v0.6.1` `.cpk` archives; unknown future header flags and transform IDs fail cleanly with an upgrade hint).
   - Remote `sync` verifies the Ed25519 signature before trusting any path or offset, pins the HTTP `ETag`/`Last-Modified`/`Content-Range` total length (`If-Match` fails fast with HTTP `412` on mid-sync file overwrites), caches redirect targets (e.g. GitHub Releases `302` → CDN), retries transient `429`/`5xx`/transport failures with exponential backoff, and swaps into place with `--atomic`.
4. **Universal multi-platform archives (`--prefix`):**
   - Because the manifest sits at byte `0` and entries map to independent blocks, one `.cpk` can hold multiple OS/architecture subdirectories (`linux-x86_64/`, `darwin-arm64/`, `windows-x86_64/`, shared assets). Passing `--prefix darwin-arm64` reads only the manifest and fetches only the ranges needed for that subtree.
5. **Lossless BF16/FP16 `.safetensors` (`src/tensor_canon.rs`):**
   - Full archives apply `rol16(w, 1)` byte-plane separation (isolating high-predictability exponent bytes); `diff`/`apply` uses monotonic Ordered-BF16 zigzag subtraction across base and fine-tuned tensors.

---

## Install & Usage

### Prebuilt binaries, Cargo, and live self-update

Download prebuilt static binaries, shared libraries (`libcanonpack.so`, `libcanonpack.dylib`, `canonpack.dll`), or the single universal multi-platform `canonpack.cpk` from [GitHub Releases](https://github.com/caueguerra/canonpack/releases), or install via Cargo:

```sh
cargo install canonpack
```

Every GitHub Release packs all 4 platforms (Linux x86-64/aarch64, macOS ARM64, Windows x86-64) into one Ed25519-signed universal `canonpack.cpk` (`6.21 MB` for `v0.7.0`; `release.pub` is committed in this repository and embedded in the binary). `canonpack self-update` verifies the Ed25519 signature before fetching any data ranges, then uses `--prefix <os>-<arch>` to Range-fetch only the missing chunks for the host OS directly from GitHub Releases (or exits immediately with `0` payload blocks fetched when already up to date):

```sh
# Check for updates / update in-place from the signed universal release:
canonpack self-update

# Or test selective platform fetch directly from the 6.21 MB universal v0.7.0 archive
# (downloads only ~1.64 MB for macOS ARM64, skipping the Linux & Windows binaries):
canonpack --prefix darwin-arm64 --pubkey release.pub sync \
  https://github.com/caueguerra/canonpack/releases/download/v0.7.0/canonpack.cpk ./out
```

Measured live against the `v0.7.0` universal `canonpack.cpk` (`6.21 MB`, all 4 platforms, 100% SHA-256 bit-exact):

| Platform (`v0.7.0` universal `.cpk` = 6.21 MB) | Raw binary | Cold `--prefix` sync (0 base) | Same-version re-sync (`--reflink`) |
|---|---:|---:|---:|
| macOS ARM64 (`--prefix darwin-arm64`) | 4.11 MB | **1.64 MB** (3 reqs, 317 / 2,425 blocks) | **0.08 MB** (manifest only, 0 blocks) |
| Linux x86-64 (`--prefix linux-x86_64`) | 5.11 MB | **2.15 MB** (11 reqs, 786 / 2,425 blocks) | **0.08 MB** (manifest only, 0 blocks) |
| Linux ARM64 (`--prefix linux-aarch64`) | 4.33 MB | **2.05 MB** (7 reqs, 708 / 2,425 blocks) | **0.08 MB** (manifest only, 0 blocks) |
| Windows x86-64 (`--prefix windows-x86_64`) | 4.81 MB | **1.90 MB** (10 reqs, 702 / 2,425 blocks) | **0.08 MB** (manifest only, 0 blocks) |

*(Across consecutive releases of `canonpack` itself, incremental `--prefix` sync over GitHub CDN fetched **0.71–0.85 MB**—reusing 83–95% of chunks from the prior binary.)*

### CLI examples

```sh
# 1. Generate an Ed25519 signing keypair
canonpack keygen release.key release.pub

# 2. Pack a single static HTTP-Range-syncable archive (S3 / CDN / GitHub Releases)
#    Use --cdc=16 --dict-chunks for executables, --fn-order for LTO/Rust CGU builds, or --cdc=32 for modular trees
canonpack --cdc=16 --dict-chunks -b1024 -l19 -t6 --sign release.key c ./llvm-23.1.5 ./llvm-23.1.5.cpk

# 3. Or convert an existing .tar.gz / .tar.zst / .zip directly without changing build scripts
canonpack --cdc=16 --dict-chunks --strip-top --sign release.key import ./app-v2.tar.gz ./app-v2.cpk

# 4. Sync atomically over HTTP Range from any prior installed release
canonpack -t4 --base ./llvm-23.1.4 --pubkey release.pub --reflink --atomic \
  sync https://cdn.example.com/llvm-23.1.5.cpk ./llvm-live

# 5. Selectively sync one platform subtree from the signed universal v0.7.0 .cpk
canonpack -t4 --base ./installed --prefix darwin-arm64 --pubkey release.pub --reflink --atomic \
  sync https://github.com/caueguerra/canonpack/releases/latest/download/canonpack.cpk ./out

# 6. Explicit zero-cache installed-tree delta (smallest patch; also handles .rmeta/.rlib and BF16 fine-tunes)
canonpack -l9 -t6 --sign release.key diff ./old-dir ./new-dir ./update.cpk
canonpack -t4 --pubkey release.pub --reflink --atomic apply ./old-dir ./update.cpk ./out-dir
```

### GitHub Action, Rust crate, and C / Python / Node bindings

- **GitHub Action (`action.yml`):** Dual-publish `.cpk` alongside existing `.tar.gz`/`.zip` releases:
  ```yaml
  - uses: caueguerra/canonpack@v0.7.2
    with:
      mode: import          # or "pack" for a directory
      source: dist/myapp-v2.tar.gz
      output: dist/myapp-v2.cpk
      strip-top: "true"
      sign-key-b64: ${{ secrets.CANONPACK_SIGN_KEY_B64 }}
  ```
- **Rust library (`src/lib.rs`):**
  ```rust
  use std::path::Path;
  use canonpack::{sync, ExtractOpts};

  let opts = ExtractOpts {
      pubkey: Some("release.pub".into()),
      reflink: true,
      atomic: true,
      prefix: Some("darwin-arm64".into()),
      progress: None,
  };
  let stats = sync("https://releases.example.com/app.cpk", Some(Path::new("/opt/app")), Path::new("/opt/app-new"), &opts)?;
  ```
- **C ABI (`bindings/c/canonpack.h`):** Panic-guarded `extern "C"` API (`libcanonpack.so` / `libcanonpack.dylib` / `canonpack.dll`) with `canonpack_pack`, `canonpack_unpack`, `canonpack_sync`, `canonpack_diff`, `canonpack_apply`, `canonpack_verify`, and thread-local `canonpack_last_error()`.
- **Python (`bindings/python/canonpack.py`):** Zero-dependency `ctypes` wrapper around `libcanonpack`.
- **Node.js / Electron (`bindings/node/canonpack.mjs`):** Zero-dependency ESM wrapper invoking the static `canonpack` binary (no `node-gyp` required).

### Build & test from source

```sh
cargo test --release --locked
cargo build --release --locked
```

---

## Limitations & Tradeoffs

- **Status:** Early release (`v0.7`). The `CPX5` format is guarded by committed golden compatibility tests (`tests/golden/`), but external APIs and CLI flags may still evolve before `v1.0`.
- **Where stateless HTTP sync has lower gains:** Unstripped binaries with large `.symtab`/`.debug_*` sections, ARM64 builds with heavy compiler codegen churn (e.g. Homebrew `libLLVM.23.1.dylib`, where single-file sync saves 23% while `diff -l19` still reaches -86.5%), and non-ELF opaque binary blobs like Rust `.rmeta`/`.rlib` or fine-tuned BF16 weights where every value shifts by a few ULPs (use `diff`/`apply` for those).
- **Peak sync memory:** Streaming canonicalization holds roughly 1× the largest canonicalized binary in RAM (`~200 MiB` on 173 MB `llvm-libs`, `~83 MiB` on 65 MB `nodejs`).
- **Metadata scope:** Preserves regular files, directories, symlinks, and POSIX permission bits (`07777` on Unix). Timestamps (`mtime`), UID/GID ownership, hardlinks, ACLs, and xattrs are not stored.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT License ([`LICENSE-MIT`](LICENSE-MIT))

at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work shall be dual-licensed as above, without any additional terms or conditions.
