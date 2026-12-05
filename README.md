# canonpack

**Address-invariant canonical binary archiver, single-file FastCDC HTTP Range sync engine, and signed zero-cache delta distributor.**

`canonpack` is a single ~3 MB static Rust binary (`BLAKE3` + `zstd` + `Ed25519` + CoW reflinks) designed to solve a core failure mode of existing content-defined chunking distributors (`casync`, `desync`, OCI `zstd:chunked`): **when a compiled ELF binary changes by a few lines, thousands of relative branches and pointers shift, collapsing raw FastCDC chunk reuse to ~6%.**

By reversibly canonicalizing ELF64 (x86-64/ARM64) and Mach-O ARM64 code/pointers *before* chunking and pairing per-section trained Zstd dictionaries with a self-describing archive header, **one single static file on a plain HTTP/S3/CDN server** serves both fast multi-core first installs *and* version-independent incremental HTTP Range updates—with **zero server-side diff files**, **zero cached tarballs**, and **100% bit-exact recovery**.

- **Technical paper:** [`docs/PAPER.md`](docs/PAPER.md) — design, canonicalization algorithms, full evaluation, and honest failure modes.
- **Wire format specification:** [`docs/FORMAT.md`](docs/FORMAT.md) — exact byte-level `CPX5` container, signature, and sideband spec.

---

## Headline Results

### 1. Real Stripped Arch Linux Packages — Head-to-Head vs. `desync` (`casync`) & `zstd --patch-from`

Reproducible in one command (`python3 benchmarks/repro.py --bin ./target/release/canonpack --desync desync --rtt-ms 40`). Includes consecutive updates **and a skipped-version upgrade** (`llvm-libs 23.1.3 → 23.1.5`, skipping `23.1.4`) over a real HTTP/1.1 Range server (40 ms simulated WAN RTT, Ed25519 signed + `--reflink --atomic`, exact SHA-256 + symlink + mode verified; full reports in [`benchmarks/ARCH_PACKAGES.md`](benchmarks/ARCH_PACKAGES.md) and `benchmarks/data/desync_head_to_head_*.json`):

| Arch Package (Update) | Official `.pkg.tar.zst` | **`canonpack --dict-chunks` Full Archive (1 static file)** | `desync` v1.1.5 (16K HTTP) | Cached-tar `zstd -9 --patch-from` | **`canonpack --dict-chunks` Multi-Range HTTP Sync** | **`canonpack diff`/`apply` (`-l9` / `-l19`, zero cache)** |
|---|---:|---:|---:|---:|---:|---:|
| **`llvm-libs` `23.1.4 → 23.1.5`** *(173 MB raw, 4 stripped ELFs)* | 43.46 MB | **42.53 MB** (**-2.1% smaller than Arch!**) | 57.21 MB *(6,780 reqs, 75.7 s @ 40 ms)* | 21.09 MB | **12.36 MB** (**-71.6% vs Arch**, **4.6× less than `desync`**, **7 reqs**, **1.50 s @ 40 ms**) | **4.60 MB** (**-89.4%**, `0.9s` diff / `0.67s` apply) / **3.71 MB** (**-91.5%**) |
| **`llvm-libs` `23.1.3 → 23.1.5` (SKIPPED `23.1.4`!)** | 43.46 MB | **42.53 MB** (**-2.1% smaller than Arch!**) | 57.40 MB *(6,815 reqs, 75.9 s @ 40 ms)* | 21.93 MB | **13.16 MB** (**-69.7% vs Arch**, **4.4× less than `desync`**, **7 reqs**, **1.50 s @ 40 ms**) | **4.87 MB** (**-88.8%**, `0.9s` diff / `0.66s` apply) / **3.85 MB** (**-91.1%**) |
| **`nodejs` `26.8.1 → 26.8.2`** *(65 MB raw, 63 MB stripped ELF)* | 17.08 MB | **16.67 MB** (**-2.4% smaller than Arch!**) | 18.70 MB *(2,299 reqs, 25.7 s @ 40 ms)* | 5.02 MB | **4.31 MB** (**-74.8% vs Arch**, **4.3× less than `desync`**, **3 reqs**, **0.60 s @ 40 ms**) | **1.12 MB** (**-93.5%**, `0.3s` diff / `0.26s` apply) / **0.95 MB** (**-94.5%**) |
| **`rust` `1.99.0 → 1.99.1`** *(324 MB raw, 10 ELFs + `.rmeta`/`.rlib`/`.a`)* | 83.84 MB | 87.98 MB | — *(raw CDC: 96.4 MB)* | 58.23 MB | 77.93 MB *(-7.0% vs Arch; `.rmeta` `LazyValue` offsets & `.rlib` bit-packed `.llvmbc` resist stateless CDC)* | **27.38 MB** (**-67.3%**, `0.95s` diff) / **19.81 MB** (**-76.4% vs Arch**, **2.9× smaller than cached-tar patch**, `0.83s` apply) |

**One single static `.cpk` file now beats Arch Linux's official `.pkg.tar.zst` on BOTH full first-install size (-2.1% to -2.4%) AND version-independent incremental HTTP Range updates (-70% to -75%)!** RFC 9110 `multipart/byteranges` batching cuts `llvm-libs` HTTP requests from **222 → 7** (`4.42 s → 1.50 s` at 40 ms WAN RTT), with automatic fallback to concurrent keep-alive single-range GETs on servers that reject multi-range (e.g., S3). On both `llvm-libs` (consecutive and skipped) and `nodejs`, **single-file HTTP Range sync beats both `desync` (4.3–4.6× smaller, ~40–50× faster over 40 ms WAN) and pairwise cached-tar `zstd -9 --patch-from`**.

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

1. **Address-Invariant Binary Canonicalization (`src/elf_canon.rs`):**
   - **ELF64 x86-64:** Lightweight instruction-length decoder scans `.text`, unconditionally zeroes 32-bit relative displacements (`CALL`/`JMP`/`Jcc`/RIP-relative `ModRM`), sentinel-masks in-range 32-bit absolute operands (`[va_lo, va_hi)`), and sentinel-masks aligned 64-bit pointers in `.rodata`.
   - **ELF64 ARM64 & Mach-O 64-bit ARM64 (`ECA2`):** Masks fixed-width `B`/`BL` 26-bit PC-rel (splitting `BL` absolute call targets from zigzag byte-planed `B` signed displacements), `ADRP` 21-bit page-rel with a 64-instruction register window (preserving base registers across SIMD/FP `LDR`/`STR` loads), paired `ADD`/`LDR`/`STR` 12-bit page offsets, and 64-bit `.rodata`/`__TEXT,__const` pointers.
   - Emits exact recovery sidebands into the same content-addressed container. On x86-64 Node.js `bin/node`, `.text` FastCDC reuse jumps **13×** (`6.0% → 77.8%`); on ARM64 Linux Node.js `22.14 → 22.15` (`118.3 MB`), `.text` 16K reuse jumps **`6.0% → 68.4%`** (cutting single-file HTTP Range sync from `30.50 MB` zstd-19 → **`14.69 MB`**, `-51.8%`, `6 reqs`; `diff -l19` = **`7.53 MB`**, `-75.3%`); on Apple Silicon Mach-O Node.js `22.14 → 22.15` (`109.4 MB`), `.text` reuse jumps **`6.0% → 75.0%`** (sync = **`11.20 MB`**, `-56.5%`, `5 reqs`; `diff -l19` = **`7.50 MB`**, `-70.9%`); on Apple Silicon Mach-O `libLLVM.23.1.dylib` (`169.3 MB`), sync drops to **`30.68 MB`** (`-22.4%`) and `diff -l19` to **`5.35 MB`** (`-86.5%`). Every transform is **100% bit-exact reversible**.
2. **Zero-Overhead Per-Stripe Predecessor Self-Dictionaries (`--dict-chunks`, `FLAG_STRIPE_PREFIX`) & `ECX2` Split-Plane Sidebands:**
   - Canonical `.text` and `.rodata` are cut with normalized FastCDC (`src/cdc.rs`) and stored as independent 1-chunk blocks (zero block amplification on HTTP Range sync). Each `512 KiB` stripe `j ≥ 1` compresses its chunks using up to `4 MiB` of preceding canonical bytes from the same section as a Zstd raw-prefix dictionary (`ZSTD_CDict` / `ZSTD_DCtx_refPrefix`)—giving near-solid compression with **0 bytes** of dictionary overhead in the archive and full per-stripe parallel decode.
   - `ECX2` splits x86-64 sidebands into homogeneous streams (`CALL` absolute targets, `RIP-rel` targets, and zigzag byte-plane-transposed `JMP`/`Jcc` signed `rel32` displacements), cutting sideband bytes by **19–20%** (`-1.05 MB` on `llvm-libs`, `-0.40 MB` on `nodejs`) on both full installs and every HTTP sync.
   - Low-reuse ELF linker sections (`.strtab`/`.dynstr`/`.eh_frame`/sidebands) pack into solid `8 MiB` blocks.
3. **Zero-Cache Content-Addressed Container (`CPX5`, `src/format.rs`):**
   - Header (`64 B`) + compressed manifest + block table + optional Ed25519 signature (`100 B`) sit contiguously at byte `0`.
   - A remote client fetches the manifest in 1–2 small Range requests, verifies the Ed25519 signature before trusting any offset or hash, indexes any existing installed directory locally (reusing whole files via CoW `--reflink` and partial files via canonical FastCDC), and fetches only missing coalesced HTTP Range spans.
4. **Canonical Zero-Cache Delta Mode (`diff` / `apply`, `XFORM_ELF_CANON`):**
   - For workloads dominated by non-ELF serialized formats (like Rust `.rmeta` internal `LazyValue` offsets and `.rlib` bit-packed `.llvmbc`) or when minimum patch size matters most, `diff` matches files across versioned paths and hex-hash suffixes (`librustc_driver-<hex>.so`), canonicalizes ELF64/Mach-O binaries (`XFORM_ELF_CANON`) before parallel `8 MiB` zstd prefix-deltas (respecting `-l1..-l22`), and binds the patch to the exact base tree via a `BLAKE3` fingerprint. On Arch `llvm-libs`, `nodejs`, and `rust`, this cuts delta sizes **2×–2.9×** below prior `canonpack diff` (`4.60 / 3.71 MB`, `1.12 / 0.95 MB`, `27.38 / 19.81 MB`).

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
- **Binary architectures:** `--elf-canon` / `--dict-chunks` supports **ELF64 x86-64**, **ELF64 ARM64**, and **Mach-O 64-bit ARM64**. PE/COFF (Windows) canonicalization is next.
- **ARM64 vs x86-64 savings:** On stripped x86-64 Arch packages (`llvm-libs`, `nodejs`), `--dict-chunks` saves **68–72%** over `.pkg.tar.zst`. On ARM64 binaries where the compiler changes register allocation or conditional branch distances (`B.cond`/`CBZ`), single-file sync saves **10–35%** vs zstd-19 (verified on `node-v22.14→22.15` linux-arm64 and Homebrew `libLLVM` 23.1.5→23.1.6 Mach-O; raw data in `benchmarks/data/arm64_*.json`).
- **Peak sync memory:** In-place streaming canonicalization cut Arch `llvm-libs` (173 MB, 4 ELFs) sync peak RSS from `378.8 MiB → 211.9 MiB` (roughly 1× the largest single canonicalized binary).
- **Compatibility:** Committed `CPX5` golden archives (`tests/golden/`) enforce backward-compatible `verify`, `d`, HTTP Range `sync`, and `apply` across x86-64 & ARM64 canonical binaries.
- **Metadata:** Preserves regular files, directories, symlinks, and POSIX permission bits (`07777`). Timestamps, ownership, hardlinks, ACLs, and xattrs are not stored.

## License
Licensed under the [MIT License](LICENSE-MIT).
