# canonpack

**Address-invariant canonical binary archiver, single-file FastCDC HTTP Range sync engine, and signed zero-cache delta distributor.**

`canonpack` is a single ~3 MB static Rust binary (`BLAKE3` + `zstd` + `Ed25519` + CoW reflinks) designed to solve a core failure mode of existing content-defined chunking distributors (`casync`, `desync`, OCI `zstd:chunked`): **when a compiled ELF binary changes by a few lines, thousands of relative branches and pointers shift, collapsing raw FastCDC chunk reuse to ~6%.**

By reversibly canonicalizing ELF64 x86-64 code/pointers *before* chunking and pairing per-section trained Zstd dictionaries with a self-describing archive header, **one single static file on a plain HTTP/S3/CDN server** serves both fast multi-core first installs *and* version-independent incremental HTTP Range updates—with **zero server-side diff files**, **zero cached tarballs**, and **100% bit-exact recovery**.

---

## Headline Results

### 1. Real Stripped Arch Linux Packages (`.pkg.tar.zst`, `archive.archlinux.org`)

Measured over a real HTTP/1.1 `206 Partial Content` Range server (Ed25519 signed + `--reflink --atomic`, 3 rounds each, exact SHA-256 + symlink + POSIX mode verified; full report in [`benchmarks/ARCH_PACKAGES.md`](benchmarks/ARCH_PACKAGES.md)):

| Arch Package (Update) | Official `.pkg.tar.zst` | Pairwise cached-tar `zstd -9 --patch-from` | Raw FastCDC HTTP Range Sync (1 static file) | **`canonpack --dict-chunks` HTTP Range Sync (1 static file, ZERO server diffs)** | **`canonpack diff`/`apply` (zero cached tar)** |
|---|---:|---:|---:|---:|---:|
| **`llvm-libs`** `23.1.4 → 23.1.5` *(173 MB raw, 4 stripped ELFs)* | 43.46 MB | 21.09 MB | 46.98 MB *(+8.1% worse)* | **13.78 MB** (**-68.3% vs Arch**, **-34.7% vs cached-tar patch**) | **11.00 MB** (**-74.7%**, `0.33 s`, `20 MiB`) |
| **`nodejs`** `26.8.1 → 26.8.2` *(65 MB raw, 63 MB stripped ELF)* | 17.08 MB | 5.02 MB | 15.20 MB *(-11.0%)* | **4.74 MB** (**-72.3% vs Arch**, **-5.6% vs cached-tar patch**) | **1.87 MB** (**-89.1%**, `0.14 s`, `20 MiB`) |
| **`rust`** `1.99.0 → 1.99.1` *(324 MB raw, ELFs + `.rmeta`/`.rlib`)* | 83.84 MB | 58.23 MB | 96.37 MB *(+14.9% worse)* | 85.61 MB *(+2.1%)* | **39.48 MB** (**-52.9% vs Arch**, **-32.2% vs cached-tar patch**, `0.29 s`) |

On both `llvm-libs` and `nodejs`, **single-file HTTP Range sync beat pairwise cached-tar `zstd -9 --patch-from`** while requiring zero server-side diff matrix and zero client archive cache.

### 2. Modular Multi-File SDKs (`.NET 8.0.400 → 8.0.401 → 8.0.402`, 579.2 MB, 4,631 files)

Measured on Linux aarch64 static musl (7 vCPU VM) and macOS arm64 (full report in [`benchmarks/SDK_BENCHMARKS.md`](benchmarks/SDK_BENCHMARKS.md)):

| Operation (`.NET 8.0.x`, 579.2 MB raw, Ed25519 verified + `--reflink --atomic`) | Download / Archive | Linux Wall Time (med) | Linux Peak RSS |
|---|---:|---:|---:|
| `tar.zst -19` (`bsdtar`, unsigned) | 153.40 MB | 0.996 s | 33.2 MiB |
| **`canonpack -b8 -l19` full install** | **135.32 MB** (`-11.8%`) | **0.414 s** (**2.4× faster**, **1.40 GB/s**) | **49.7 MiB** |
| **`canonpack --cdc=32` HTTP Range sync (`.400 → .401`)** | **14.34 MB** (`-90.6%`, 19 reqs) | **0.590 s** *(4,130 CoW reflinks)* | 70.8 MiB |
| **`canonpack --cdc=32` HTTP Range sync (`.400 → .402` SKIPPED `.401`!)** | **28.86 MB** (`-81.0%`, 25 reqs) | *(macOS: 1.59 s)* | — |
| **`canonpack diff` / `apply` (`.400 → .401`, zero cached tar)** | **1.61 MB** (`-98.9%`) | **0.301 s** (**3.3× faster than `tar`**) | **37.1 MiB** |

---

## How It Works

1. **Address-Invariant ELF64 x86-64 Canonicalization (`src/elf_canon.rs`):**
   - Lightweight x86-64 instruction-length decoder scans `.text`, unconditionally zeroes 32-bit relative displacements (`CALL`/`JMP`/`Jcc`/RIP-relative `ModRM`), sentinel-masks in-range 32-bit absolute operands (`[va_lo, va_hi)`), and sentinel-masks aligned 64-bit pointers in `.rodata`.
   - Emits exact recovery sidebands into the same content-addressed container. On Node.js `bin/node`, `.text` FastCDC reuse jumps **13×** (`6.0% → 77.8%`) and full `.text` compression shrinks **11.6%** simultaneously—with **100% bit-exact recovery**.
2. **Hybrid Per-Section Trained Dictionary Zones (`--dict-chunks`):**
   - Canonical `.text` and `.rodata` are cut with normalized FastCDC (`src/cdc.rs`) and stored as independent 1-chunk blocks compressed with per-section `112 KiB` trained Zstd dictionaries (`EncoderDictionary`/`DecoderDictionary`)—eliminating block amplification on HTTP Range sync.
   - Low-reuse ELF linker sections (`.strtab`/`.dynstr`/`.eh_frame`/sidebands) pack into solid `8 MiB` blocks.
3. **Zero-Cache Content-Addressed Container (`CPX5`, `src/format.rs`):**
   - Header (`64 B`) + compressed manifest + block table + optional Ed25519 signature (`100 B`) sit contiguously at byte `0`.
   - A remote client fetches the manifest in 1–2 small Range requests, verifies the Ed25519 signature before trusting any offset or hash, indexes any existing installed directory locally (reusing whole files via CoW `--reflink` and partial files via canonical FastCDC), and fetches only missing coalesced HTTP Range spans.
4. **Explicit Zero-Cache Delta Mode (`diff` / `apply`):**
   - For workloads dominated by non-ELF serialized formats (like Rust `.rmeta`/`.rlib`) or when minimum patch size matters most, `diff` matches files across versioned paths and hex-hash suffixes (`librustc_driver-<hex>.so`) and emits bounded `8 MiB` chunked zstd prefix-deltas with full base-tree `BLAKE3` fingerprint verification.

---

## Build & Usage

### Build & Test
```sh
cargo build --release
cargo test  --release
```

### Static Linux Musl Binary (zero dynamic dependencies, ~3.4–3.7 MB)
```sh
RUSTFLAGS="-C target-feature=+crt-static -C relocation-model=static" \
  cargo build --release --target x86_64-unknown-linux-musl
```

### CLI Examples
```sh
# 1. Generate an Ed25519 signing keypair
canonpack keygen release.key release.pub

# 2. Pack a first-install-optimized archive (8 MiB blocks, exact dedup, ELF BCJ, signed)
canonpack -b8 -l19 -t6 --sign release.key c ./my-sdk ./my-sdk.cpk
canonpack --pubkey release.pub verify ./my-sdk.cpk
canonpack -t4 --pubkey release.pub --reflink --atomic d ./my-sdk.cpk ./installed-sdk

# 3. Pack a single static HTTP-Range-syncable archive (ideal for CDN / S3 / GitHub Releases)
#    Use --cdc=32 for modular trees (.NET, JS, Python) or --cdc=16 --dict-chunks for stripped ELF packages:
canonpack --cdc=16 --dict-chunks -b1024 -l19 -t6 --sign release.key c ./llvm-23.1.5 ./llvm-23.1.5.cpk

# 4. Sync atomically over HTTP Range from ANY prior installed release (zero server-side diffs!)
canonpack -t4 --base ./llvm-23.1.4 --pubkey release.pub --reflink --atomic \
  sync https://cdn.example.com/llvm-23.1.5.cpk ./llvm-live

# 5. Optional explicit zero-cache installed-tree delta (smallest patch, works on .rmeta/.rlib/monolithic binaries)
canonpack -l9 -t6 --sign release.key diff ./rust-1.99.0 ./rust-1.99.1 ./rust-update.cpk
canonpack -t4 --pubkey release.pub --reflink --atomic apply ./rust-1.99.0 ./rust-update.cpk ./rust-live
```

---

## Current Limitations & Roadmap
- **ELF architectures:** `--elf-canon` currently targets **ELF64 little-endian x86-64** (`e_machine == 62`). ELF64 ARM64 (`ADRP`/`ADD`/`BL`) and Mach-O ARM64 canonicalizers are next.
- **Metadata:** Preserves regular files, directories, symlinks, and POSIX permission bits (`07777`). Timestamps, ownership, hardlinks, ACLs, and xattrs are not stored.
- **Full `--dict-chunks` vs solid size:** Independent `16 KiB` dictionary chunks trade ~`8–12%` larger full archives for `68–72%` update savings on stripped ELF packages.
- **Non-ELF binary formats:** Serialized compiler metadata (e.g. Rust `.rmeta`/`.rlib`) still benefits most from explicit `diff`/`apply` (`-52.9%`) rather than single-file FastCDC sync.
- **Bare-metal x86-64 timing:** Linux static musl x86-64 binaries pass the full e2e suite; reported Linux timings are from a 7-vCPU Linux aarch64 VM, with bare-metal Linux x86-64 + cold-cache benchmarks next.

## License
Licensed under the [MIT License](LICENSE-MIT).
