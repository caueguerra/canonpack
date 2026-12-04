# `cpx-rs` (`CPX5`): Rust Content-Addressed Archiver, FastCDC HTTP Range Sync & Delta Distributor

Replaces C boilerplate (`CommonCrypto` / `OpenSSL` / raw `pthreads` / `libcurl`) with a memory-safe, single-binary Rust implementation (`cpx-rs/`, stripped binary = `2.8 MB`) featuring:

- **`BLAKE3`** everywhere (hardware-accelerated SIMD across macOS, Linux arm64/x86-64, and Windows; zero OpenSSL dependency).
- **Single-file remote HTTP Range sync (`sync`):** Publish **one static `--cdc=32` `.cpx5` archive** to any HTTP server / S3 / CDN / GitHub Release. New users download it like a fast archive; existing users on **any** prior version fetch only the manifest + missing coalesced HTTP Range spans.
- **Explicit zero-cache delta updates (`diff` / `apply`):** For monolithic shifted binaries (like 121 MB `bin/node`) or ultra-tight patch releases, `diff` + `apply` adds chunked 8 MiB zstd prefix-deltas with base-tree BLAKE3 verification.
- **Full archive mode (`c` / `d` / `verify`):** Multi-core streaming decode, exact dedup, locality ordering, bijective x86-64 BCJ on ELF binaries, symlink & POSIX mode preservation.

## Verified End-to-End Results (Apple M5 Pro, macOS arm64, 3 rounds each, exact SHA-256 + symlink + mode verification)

### 1. First Installs (`cpx-rs` vs C `cpx4` vs `tar.zst -19`)

| Workload | Mode | Size | Extract (med) | Extract RSS |
|---|---|---:|---:|---:|
| **`.NET 8.0.400`** (579.2 MB, 4,631 files) | `tar.zst -19` (`bsdtar`, prior run) | 153.40 MB | 2.63 s | 11.6 MiB |
| | C `cpx4 -b8 -l19` (`-t4`) | 135.01 MB | 0.825 s | 97.9 MiB |
| | **Rust `cpx-rs -b8 -l19` (`-t4`)** | **135.32 MB** | **0.790 s** | 113.4 MiB |
| | **Rust `cpx-rs --cdc=32 -b1024 -l19` (`-t4`)** *(single-file HTTP-syncable!)* | **151.59 MB** *(still < `tar.zst -19`!)* | **1.246 s** | **22.6 MiB** |
| **`Node.js v22.14.0`** (184.7 MB, 4,808 files + 3 symlinks) | `tar.zst -19` (`bsdtar`, prior run) | 33.41 MB | 2.27 s | 11.6 MiB |
| | C `cpx4 -b8 -l19` (`-t4`) | 33.30 MB | 1.163 s | 35.1 MiB |
| | **Rust `cpx-rs -b8 -l19` (`-t4`)** | **33.21 MB** | **0.800 s** | 69.3 MiB |
| | **Rust `cpx-rs --cdc=32 -b1024 -l19` (`-t4`)** | **37.40 MB** | **0.735 s** | **19.7 MiB** |

### 2. Real HTTP/1.1 Range Single-File Sync (`cpx-rs --base <old_dir> sync http://...`)
**Zero server-side diff files.** One static `--cdc=32 -b1024 -l19` archive served over a local HTTP/1.1 Range server:

| Transition | Static archive size | HTTP bytes transferred | Bandwidth saved | HTTP Range reqs | Sync wall time (med) |
|---|---:|---:|---:|---:|---:|
| **`.NET 8.0.400 → 8.0.401`** | 151.74 MB | **14.34 MB** | **-90.6%** | 19 | 1.59 s |
| **`.NET 8.0.401 → 8.0.402`** | 151.74 MB | **24.17 MB** | **-84.1%** | 24 | 1.99 s |
| **`.NET 8.0.400 → 8.0.402` (SKIPPED `.401`!)** | 151.74 MB | **28.86 MB** | **-81.0%** | 25 | 1.59 s |
| **`Node.js 22.14.0 → 22.15.0`** | 37.65 MB | **27.24 MB** | **-27.6%** | 8 | 1.14 s |

### 3. Explicit Zero-Cache Installed-Tree Delta (`cpx-rs diff` / `apply`)
When you also want maximum savings on monolithic C++ binaries or minimum patch bytes:

| Transition | Delta archive size | Apply (med) | Apply RSS |
|---|---:|---:|---:|
| **`.NET 8.0.400 → 8.0.401`** | **1.61 MB** (`-98.9%`) | 1.02 s | 38.3 MiB |
| **`.NET 8.0.401 → 8.0.402`** | **5.36 MB** (`-96.5%`) | 1.26 s | 58.1 MiB |
| **`Node.js 22.14.0 → 22.15.0`** | **13.18 MB** (`-60.5%`) | 1.06 s | 38.1 MiB |

### 4. Ed25519 Signing, CoW Reflinks (`--reflink`), Atomic Swaps (`--atomic`), & Static Linux Musl Binaries

Built and verified three standalone stripped binaries (zero dynamic library dependencies on Linux):
- `cpx-rs-darwin-arm64` (**3.0 MB**)
- `cpx-rs-linux-aarch64-musl` (**3.4 MB**, static musl ELF, `cargo test --release` passed)
- `cpx-rs-linux-x86_64-musl` (**3.7 MB**, static musl ELF, `cargo test --release` passed)

#### Linux aarch64 Static Musl Benchmark (`.NET 8.0.400 → 8.0.401`, 579.2 MB, 4,631 files, Ed25519 verified + `--reflink --atomic`, 3 rounds)

| Operation | Archive / Transfer | Wall time (med) | Peak RSS | Notes |
|---|---:|---:|---:|---|
| `tar.zst -19` (`bsdtar`) | 153.40 MB | 0.996 s | 33.2 MiB | Full extract, no signature or per-file hash |
| **`cpx-rs` signed full `-b8 -l19` (`-t4`)** | **135.32 MB** (`-11.8%`) | **0.414 s** (**2.4× faster**, **1.40 GB/s**) | **49.7 MiB** | Ed25519 + BLAKE3 + atomic swap |
| **`cpx-rs` signed HTTP Range `sync` (`-t4`)** | **14.34 MB** (`-90.6%`, 19 reqs) | **0.590 s** | **70.8 MiB** | Single static 151.74 MB file, **4,130 CoW reflinks** |
| **`cpx-rs` signed `diff` + `apply` (`-t4`)** | **1.61 MB** (`-98.9%`) | **0.301 s** (**3.3× faster than `tar`**) | **37.1 MiB** | Zero cached tar, base-tree BLAKE3 + Ed25519 + CoW |

#### macOS arm64 APFS Reflink Impact (`.NET 8.0.400 → 8.0.401`, Ed25519 verified, 3 rounds)
- Signed HTTP Range `sync` (`14.34 MB`): `1.503 s` (copy) → **`1.228 s`** (**4,130 APFS `clonefile` CoW clones**, `-18%` wall time, zero disk bloat for reused files).
- Signed `diff` + `apply` (`1.61 MB`): `1.341 s` (copy) → **`1.042 s`** (`-22%` wall time, `39.9 MiB` RSS).

### 5. Address-Invariant Canonical ELF64 x86-64 (`--elf-canon` in `cpx-rs`)

Stateless, 100% bijective ELF64 x86-64 canonicalizer (`cpx-rs/src/elf_canon.rs`) that zeroes `CALL`/`JMP`/`Jcc`/RIP-relative `rel32` displacements, sentinel-masks in-range `abs32` instruction operands in `.text`, and sentinel-masks 64-bit pointers in `.rodata`, emitting exact recovery sidebands into the same content-addressed `CPX5` container.

#### Mechanism Diagnostics on `Node.js 22.14.0 → 22.15.0` `bin/node` (121.2 MB monolithic C++ binary)
- **`.text` (36.05 MB) FastCDC reuse jumped 13×:** `6.02% → 77.78%` at 16 KiB (`80.93%` at 8 KiB); compressed `.text` miss dropped from **`11.06 MB → 2.02 MB` (`-81.7%`)**.
- **Full `.text` compression also improved `-11.6%`:** `11.65 MB → 10.31 MB` (`8.23 MB` canonical + `1.86 MB` rel32 + `0.22 MB` abs32).
- **`.rodata` (52.69 MB) 64-bit pointer masking:** reuse rose `68.2% → 71.7%` (`3.73 MB → 3.29 MB` miss).
- **Independent trained-dictionary chunks (112–256 KiB zstd dict per zone):** Eliminates block amplification, cutting whole-binary `bin/node` single-file sync from `24.62 MB → 16.54 MB` (`-32.8%`).

#### End-to-End `cpx-rs` HTTP/1.1 Range Sync on Full `Node.js v22.14.0 → v22.15.0` (4,807 files + 121.2 MB `bin/node`, Ed25519 + `--reflink --atomic`, macOS arm64, 3 rounds)

| Mode (single static CDN archive, ZERO server-side diffs) | Full archive | Extract | HTTP Range sync | Reqs | Sync time (med) |
|---|---:|---:|---:|---:|---:|
| `raw --cdc=32 -b1024 -l19` | 37.65 MB | 0.81 s | 27.24 MB | 8 | 2.11 s |
| **`--elf-canon -b8 -l19`** *(best first-install size!)* | **33.07 MB** *(beats `tar.zst -19` 33.41 MB)* | 1.17 s | 33.07 MB | 7 | 1.33 s |
| **`--cdc=32 --elf-canon -b1024 -l19`** | **36.30 MB** (`-1.35 MB` vs raw CDC!) | 1.27 s | **22.76 MB** (`-4.48 MB`) | 14 | 1.75 s |
| **`--cdc=16 --elf-canon -b256 -l19`** | 39.16 MB | 0.97 s | **20.06 MB** (`-7.18 MB`, `-26.4%`) | 32 | **1.70 s** |
| **`--cdc=8 --elf-canon -b128 -l19`** | 40.84 MB | 1.48 s | **19.56 MB** (`-7.68 MB`, `-28.2%`) | 44 | 1.91 s |

#### Hybrid Trained-Dictionary Zone Sync (`--dict-chunks`, prepared `EncoderDictionary`/`DecoderDictionary`)
Splits canonical ELF binaries into two zones: **per-section 112 KiB trained-dictionary independent FastCDC chunks** for `.text` and `.rodata` (eliminating block amplification!) + **solid 8 MiB blocks** for low-reuse linker metadata (`.strtab`, `.dynstr`, `.symtab`, `.dynsym`, `.eh_frame`) and sidebands, while keeping regular files on standard blocks.

| Single static CDN archive (4,807 files + 121.2 MB `bin/node`, Ed25519 + `--reflink --atomic`, 3 rounds) | Full archive | Encode | Extract | HTTP Range sync | Reqs | Sync time (med) |
|---|---:|---:|---:|---:|---:|---:|
| `raw --cdc=32 -b1024 -l19` | 37.65 MB | 3.6 s | 0.80 s | 27.24 MB | 8 | 1.26 s |
| `--cdc=16 --elf-canon -b256 -l19` | 39.16 MB | 4.0 s | 0.97 s | 20.06 MB (`-26.4%`) | 32 | 1.70 s |
| **`--cdc=32 --dict-chunks -b1024 -l19`** | **38.80 MB** | 7.3 s | 1.52 s | **18.44 MB** (**-32.3%**) | 63 | 1.53 s |
| **`--cdc=16 --dict-chunks -b1024 -l19`** | **39.74 MB** | **6.9 s** | **1.41 s** | **17.88 MB** (**-34.4%**) | 86 | 1.55 s |
| **`--cdc=8  --dict-chunks -b1024 -l19`** | 40.96 MB | 7.6 s | 2.01 s | **17.75 MB** (**-34.8%**) | 109 | 1.59 s |

*Note on the remaining gap vs pairwise `zstd --patch-from` (`12.54 MB` on `bin/node` alone + ~1.7 MB changed npm/corepack files ≈ `~14.2 MB` total):*
With `--dict-chunks`, single-file `bin/node` alone drops to **~14.8–15.5 MB** (whole 4,807-file Node release = **`17.75–17.88 MB`**, down **`-9.5 MB` / `-34.8%`** from raw FastCDC `27.24 MB`)—with **zero server-side diff files**, **arbitrary skipped-version support**, and **100% bit-exact recovery**. The remaining ~2.5–3 MB gap to a pairwise binary diff is almost entirely the non-reusable `other` linker metadata sections (`5.80 MB`) + `2.33 MB` address sideband (which can only shrink further by canonicalizing `.strtab`/`.dynstr`/`.eh_frame` or using LZMA2 on metadata blocks).

Raw benchmark JSON: `src/tests/sdk_trial/cpx_rs_sync_results.json`, `cpx_rs_reflink_results.json`, `cpx_rs_linux_arm64_results.json`, `cpx_rs_elf_canon_results.json`, `cpx_rs_hybrid_dict_results.json`.
Integration tests: `cargo test --manifest-path cpx-rs/Cargo.toml --release` (covers full, HTTP/1.1 Range sync, `--elf-canon` and `--dict-chunks` shifted-ELF sync & exact round-trip, diff/apply, Ed25519 signing/tamper rejection, `--reflink`, `--atomic`, and wrong-base refusal).
