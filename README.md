# canonpack

A Rust archiver and HTTP Range sync engine (`BLAKE3` + `zstd` + `Ed25519` + CoW reflinks) that lets **one static file on S3, a CDN, or GitHub Releases** serve both full first installs and version-independent incremental binary updates—without server-side patch matrices or cached tarballs.

## Why this exists

Content-defined chunking tools (`casync`, `desync`, OCI `zstd:chunked`) work well on modular files, but break down on compiled executables: editing a few lines shifts thousands of relative calls, `RIP`-relative references, and `.eh_frame` unwind pointers, collapsing raw FastCDC chunk reuse to ~6%. On Arch Linux's `llvm-libs 23.1.4 → 23.1.5` (173 MB raw), `desync` transfers **57.21 MB across 6,780 HTTP requests**—more than redownloading the full `43.46 MB` `.pkg.tar.zst`.

`canonpack` reversibly canonicalizes executables before chunking—covering ELF64 (x86-64/ARM64), Mach-O (ARM64), and Windows PE32+ (x86-64/ARM64), plus lossless BF16/FP16 `.safetensors` checkpoints—and compresses chunks with per-stripe predecessor self-dictionaries. Every transform is stateless and 100% bit-exact reversible (verified via `BLAKE3` and `SHA-256`).

- **Technical write-up & ablations (including rejected approaches):** [`docs/PAPER.md`](docs/PAPER.md)
- **Container & sideband specification (`CPX5`):** [`docs/FORMAT.md`](docs/FORMAT.md)
- **One-command benchmark reproducer:** `python3 benchmarks/repro.py --bin ./target/release/canonpack --rtt-ms 40`

<p align="center">
  <img src="docs/assets/benchmarks.svg" alt="Update wire sizes across Linux ELF, Rust LTO, OCI Docker, and BF16 checkpoints" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/demo.gif" alt="canonpack syncing Arch Linux llvm-libs 23.1.4 to 23.1.5 in 5.84 MB over 6 HTTP Range requests" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/how-it-works.svg" alt="Pointer-shift cascade vs stateless canonicalization and single-file HTTP Range sync" width="100%"/>
</p>

---

## Benchmarks

### 1. Stripped Arch Linux packages vs. `desync` (`casync`) and `zstd --patch-from`

Reproducible via `benchmarks/repro.py` over a real HTTP/1.1 Range server (`40 ms` simulated WAN RTT, Ed25519 verified, `--reflink --atomic`, exact `SHA-256`, symlink, and mode check). Raw `v0.7.0` results are checked into [`benchmarks/data/repro_v0_7_0_rtt40.json`](benchmarks/data/repro_v0_7_0_rtt40.json) (prior `v0.6.0` and `v0.5.0` runs in [`benchmarks/data/`](benchmarks/data/)).

| Package transition | Official `.pkg.tar.zst` | `canonpack` full `.cpk` | `desync` v1.1.5 (16K HTTP) | Cached-tar `zstd -9 --patch-from` | `canonpack` multi-range HTTP `sync` | `canonpack diff`/`apply` (`-l9` / `-l19`) |
|---|---:|---:|---:|---:|---:|---:|
| `llvm-libs 23.1.4 → 23.1.5` (173 MB, 4 ELFs) | 43.46 MB | **37.30 MB** (-14.2%) | 57.21 MB (6,780 reqs, 75.7 s) | 21.09 MB | **5.84 MB** (-86.6%, 6 reqs, 1.68 s) | **1.64 MB** (-96.2%) / **1.33 MB** (-96.9%) |
| `llvm-libs 23.1.3 → 23.1.5` (skipped `23.1.4`) | 43.46 MB | **37.30 MB** (-14.2%) | 57.40 MB (6,815 reqs, 75.9 s) | 21.93 MB | **6.88 MB** (-84.2%, 7 reqs, 1.70 s) | **1.75 MB** (-96.0%) / **1.43 MB** (-96.7%) |
| `nodejs 26.8.1 → 26.8.2` (65 MB, 63 MB ELF) | 17.08 MB | **14.32 MB** (-16.2%) | 18.70 MB (2,299 reqs, 25.7 s) | 5.02 MB | **1.52 MB** (-91.1%, 2 reqs, 0.72 s) | **0.27 MB** (-98.4%) / **0.21 MB** (-98.8%) |
| `rust 1.99.0 → 1.99.1` (324 MB, ELFs + `.rmeta`/`.rlib`) | 83.84 MB | 86.84 MB | — (raw CDC: 96.4 MB) | 58.23 MB | 74.76 MB (-10.8%; see notes below) | **22.58 MB** (-73.1%) / **16.15 MB** (-80.7%) |

- On `llvm-libs` and `nodejs`, the same single static `.cpk` file now **beats `.pkg.tar.zst` on first-install size by 14.2–16.2%** (`37.30` vs `43.46 MB`; `14.32` vs `17.08 MB`), while cutting incremental HTTP updates by **86.6–91.1%**.
- RFC 9110 `multipart/byteranges` batches `llvm-libs` from `241 → 6` HTTP requests (`nodejs`: `37 → 2`), with automatic fallback to keep-alive single-range GETs on servers that return `400`/`416`/`501` (such as S3 and GitHub Releases CDN).
- On Arch `rust`, `.rmeta` internal `LazyValue` offsets and bit-packed `.llvmbc` inside `.rlib` archives resist stateless CDC; `canonpack diff`/`apply` (operating directly on installed trees without cached tarballs) reduces the update to **`16.15 MB` (-80.7%)**.

### 2. Order-invariant function & unwind chunking (`--fn-order` / `OFS3`) on LTO / Rust CGU builds

ThinLTO, PGO, BOLT, and Rust parallel-CGU builds shuffle function layout across releases, breaking linear CDC even after address canonicalization. `--fn-order` extracts function spans from `.eh_frame` FDEs (ELF64) or `.pdata` (PE32+), deduplicates and lexicographically sorts functions, FDEs, and `.gcc_except_table` LSDAs before 2-tier function-aligned chunking, and appends a compact permutation table (`OFS3`). Measured on Arch `rust 1.99.0 → 1.99.1`:

| Binary (`1.99.0 → 1.99.1`) | Raw | `zstd -19` | Raw FastCDC 16K | Linear `ECX3` sync | `--fn-order` (`OFS3`) full / sync |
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

1. **Address-invariant canonicalization, derived-table synthesis & in-place data transforms (`src/elf_canon.rs`):**
   - **ELF64 x86-64 & PE32+ x86-64 (`ECX5`):** A 256-entry LUT instruction-length scanner walks `.text`, zeroes `CALL`/`RIP`-relative displacements, leaves intra-function `JMP`/`Jcc` (`|rel32| < 32 KiB`) verbatim in `.text`, masks far branches (`>= 32 KiB`) and in-range 32-bit addresses / MSVC jump-table RVAs, masks aligned 64-bit pointers in `.rodata`/`.rdata`/`.data.rel.ro`, encodes all target sidebands (including `far_jcc`) with frequency-ranked hot dictionaries + 4-bank closest-predictor byte planes, and embeds 4 MiB checkpoints for parallel decode.
   - **ELF64 ARM64, Mach-O ARM64, & PE32+ ARM64 (`ECA3`):** Preserves intra-function near `B` branches (`|imm26| < 32 KiB`) verbatim, masks `BL` and far `B` branches with hot-dict + 4-bank cold target predictors, masks `ADRP` 21-bit page-relative loads with a 64-instruction SIMD-safe register window, paired `ADD`/`LDR`/`STR` 12-bit offsets, and 64-bit constant pointers (including Mach-O `__DATA_CONST.__const`).
   - **DWARF `.eh_frame` (`EHF3`), Order-Invariant `OFS3`, and Linker/Data Transforms (`LKM1`):** `EHF3` predicts FDE `pc_begin` via 2-bank hot/cold `align16(prev_end)` (with BWT-sorted FDEs/LSDAs and `align16`/`0xCC` gap coding in `--fn-order` / `OFS3`), synthesizes derived linker tables at decode with 0 bytes stored (ELF `.eh_frame_hdr`, `.gnu.hash`, Mach-O `LC_CODE_SIGNATURE` CodeDirectory SHA-256 hashes, Mach-O dyld export trie, `LC_FUNCTION_STARTS`, PE Export AON/AOO, PE `.reloc`), columnar-compresses Mach-O `nlist_64`, PE `.pdata` v4 (`0xCC`-anchor bitmap) / `UNWIND_INFO`, and ELF `.rela.dyn`/`.symtab`/`.dynsym`, and applies general-purpose in-place RFC 4648 Base64 decode (`>= 16 KiB` blobs) + monotonic integer table delta-planing (`u32[]`/`u16[]`/paired lookup tables) inside read-only data sections.
2. **Single-Pass Zero-Blind-Gap Zstd Sequence Splitter + K-Means Split-Entropy Codec (`--dict-chunks`, `src/seq_split.rs`):**
   - Canonical `.text`, `.rodata`, `.eh_frame`, `.data.rel.ro`, and large string sections (`.dynstr`, `.strtab`, Mach-O `LC_SYMTAB` strtab / `__cstring` / `__ustring`, `.rsrc`) are cut with normalized FastCDC (`src/cdc.rs`) and stored as independent 1-chunk blocks (zero block amplification on Range sync).
   - Runs `ZSTD_generateSequences` **once** per section with up to a `64 MiB` sliding window (`WindowLog=26`, zero blind gap between adjacent chunks), clusters per-chunk histograms via KL-divergence k-means into up to 24 tiny `~150 B` exact-alphabet Huffman+FSE entropy dictionaries (`FLAG_SPLIT_ENTROPY`), and emits 1-byte-tagged raw Zstd blocks decoded zero-copy directly into memory.
3. **Compact self-describing `CPX5` container (`src/format.rs`, `src/source.rs`):**
   - The `64 B` header, predictive columnar manifest (`FLAG_COMPACT_META_V2` + 128-bit chunk IDs `FLAG_SHORT_CHUNK_HASH`, derived `raw_sizes`/`block_offs`, 4-mode predictive recurrence `block_prefixes`), and optional `100 B` Ed25519 signature sit contiguously at byte `0` (while keeping 100% backward compatibility with `v0.1.0`–`v0.6.1` `.cpk` archives and rejecting unknown future flags cleanly).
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

Every GitHub Release packs all 4 platforms (Linux x86-64/aarch64, macOS ARM64, Windows x86-64) into one Ed25519-signed universal `canonpack.cpk` (`6.08 MB` for `v0.6.0`; `release.pub` is committed in this repository and embedded in the binary). `canonpack self-update` verifies the Ed25519 signature before fetching any data ranges, then uses `--prefix <os>-<arch>` to Range-fetch only the missing chunks for the host OS directly from GitHub Releases (or exits immediately with `0` payload blocks fetched when already up to date):

```sh
# Check for updates / update in-place from the signed universal release:
canonpack self-update

# Or test selective platform fetch directly from the 6.08 MB universal v0.6.0 archive
# (downloads only ~1.61 MB for macOS ARM64, skipping the Linux & Windows binaries):
canonpack --prefix darwin-arm64 --pubkey release.pub sync \
  https://github.com/caueguerra/canonpack/releases/download/v0.6.0/canonpack.cpk ./out
```

Measured live against the `v0.6.0` universal `canonpack.cpk` (`6.08 MB`, all 4 platforms, 100% SHA-256 bit-exact):

| Platform (`v0.6.0` universal `.cpk` = 6.08 MB) | Raw binary | Cold `--prefix` sync (0 base) | Same-version re-sync (`--reflink`) |
|---|---:|---:|---:|
| macOS ARM64 (`--prefix darwin-arm64`) | 4.04 MB | **1.61 MB** (3 reqs, 311 / 2,387 blocks) | **0.09 MB** (manifest only, 0 blocks) |
| Linux x86-64 (`--prefix linux-x86_64`) | 5.00 MB | **2.13 MB** (10 reqs, 774 / 2,387 blocks) | **0.09 MB** (manifest only, 0 blocks) |
| Linux ARM64 (`--prefix linux-aarch64`) | 4.27 MB | **2.02 MB** (7 reqs, 703 / 2,387 blocks) | **0.09 MB** (manifest only, 0 blocks) |
| Windows x86-64 (`--prefix windows-x86_64`) | 4.68 MB | **1.87 MB** (9 reqs, 690 / 2,387 blocks) | **0.09 MB** (manifest only, 0 blocks) |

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

# 5. Selectively sync one platform subtree from the signed universal v0.6.0 .cpk
canonpack -t4 --base ./installed --prefix darwin-arm64 --pubkey release.pub --reflink --atomic \
  sync https://github.com/caueguerra/canonpack/releases/latest/download/canonpack.cpk ./out

# 6. Explicit zero-cache installed-tree delta (smallest patch; also handles .rmeta/.rlib and BF16 fine-tunes)
canonpack -l9 -t6 --sign release.key diff ./old-dir ./new-dir ./update.cpk
canonpack -t4 --pubkey release.pub --reflink --atomic apply ./old-dir ./update.cpk ./out-dir
```

### GitHub Action, Rust crate, and C / Python / Node bindings

- **GitHub Action (`action.yml`):** Dual-publish `.cpk` alongside existing `.tar.gz`/`.zip` releases:
  ```yaml
  - uses: caueguerra/canonpack@v0.7.0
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
