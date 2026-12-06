# canonpack

**One static file on S3, CDN, or GitHub Releases replaces both tarballs and delta-patch servers.**

`canonpack` is a ~3.4 MB static Rust binary + embeddable library (`BLAKE3` + `zstd` + `Ed25519` + CoW reflinks) built for **self-updating CLIs & desktop apps, edge/robotics OTA fleets, Linux/macOS/Windows binary releases, OCI containers, and lossless BF16 AI checkpoints**.

Existing chunked sync tools (`casync`, `desync`, OCI `zstd:chunked`) fail on compiled binaries: **change 10 bytes in an executable and thousands of relative branches and pointers shift, collapsing raw FastCDC chunk reuse to ~6%.** `canonpack` reversibly canonicalizes **ELF64 (x86-64/ARM64)**, **Mach-O (ARM64)**, **Windows PE32+ (x86-64/ARM64)** binaries, and **BF16/FP16 `.safetensors`** *before* chunking, paired with zero-overhead per-stripe predecessor self-dictionaries.

Upload **one static `.cpk` file** per release—no server-side $O(N^2)$ diff matrix, no cached tarballs:
- **Cold first install:** Smaller (`-0.5%` to `-0.9%`) and **1.15–1.18× faster** than Arch Linux `.pkg.tar.zst` (`bsdtar`).
- **Incremental update from *any* prior version:** **-80% to -85%** less wire traffic in **3–8 HTTP Range requests** (`Ed25519` + `BLAKE3` + `ETag` + `--atomic`, 100% bit-exact).
- **Dogfooded in its own universal release:** Every `canonpack` GitHub Release packs **all 4 platforms** (Linux x86-64, Linux aarch64, macOS ARM64, Windows x86-64) into **one single universal `canonpack.cpk`**. Each OS runs `canonpack self-update` (or `sync --prefix <os>-<arch>`) and Range-fetches **only its own ~0.5 MB diff**—never downloading a single byte of the other 3 platforms.

- **Technical paper:** [`docs/PAPER.md`](docs/PAPER.md) — algorithms, cross-domain evaluation, and honest ablations (what worked & what failed).
- **Wire format specification:** [`docs/FORMAT.md`](docs/FORMAT.md) — exact byte-level `CPX5` container, signature, and sideband spec.

<p align="center">
  <img src="docs/assets/benchmarks.svg" alt="canonpack cross-domain update wire size benchmarks across Linux ELF, Rust LTO, OCI Docker, and AI/ML BF16 checkpoints" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/demo.gif" alt="canonpack updating a 173 MB Arch Linux llvm-libs binary in 7.65 MB over 6 HTTP Range requests with Ed25519 and SHA-256 verification" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/how-it-works.svg" alt="How canonpack fixes the binary pointer-shift cascade with stateless reversible canonicalization and single-file HTTP Range sync" width="100%"/>
</p>

---

## Headline Results

### 1. Real Stripped Arch Linux Packages — Head-to-Head vs. `desync` (`casync`) & `zstd --patch-from`

Reproducible in one command (`python3 benchmarks/repro.py --bin ./target/release/canonpack --desync desync --rtt-ms 40`). Includes consecutive updates **and a skipped-version upgrade** (`llvm-libs 23.1.3 → 23.1.5`, skipping `23.1.4`) over a real HTTP/1.1 Range server (40 ms simulated WAN RTT, Ed25519 signed + `--reflink --atomic`, exact SHA-256 + symlink + mode verified; full reports in [`benchmarks/ARCH_PACKAGES.md`](benchmarks/ARCH_PACKAGES.md) and `benchmarks/data/desync_head_to_head_*.json`):

| Arch Package (Update) | Official `.pkg.tar.zst` | **`canonpack --dict-chunks` Full Archive (1 static file)** | `desync` v1.1.5 (16K HTTP) | Cached-tar `zstd -9 --patch-from` | **`canonpack --dict-chunks` Multi-Range HTTP Sync** | **`canonpack diff`/`apply` (`-l9` / `-l19`, zero cache)** |
|---|---:|---:|---:|---:|---:|---:|
| **`llvm-libs` `23.1.4 → 23.1.5`** *(173 MB raw, 4 stripped ELFs)* | 43.46 MB | **43.26 MB** (**-0.5% smaller than Arch!**) | 57.21 MB *(6,780 reqs, 75.7 s @ 40 ms)* | 21.09 MB | **7.65 MB** (**-82.4% vs Arch**, **7.5× less than `desync`**, **6 reqs**, **1.42 s @ 40 ms**) | **3.86 MB** (**-91.1%**, `0.64s` apply) / **3.08 MB** (**-92.9%**) |
| **`llvm-libs` `23.1.3 → 23.1.5` (SKIPPED `23.1.4`!)** | 43.46 MB | **43.26 MB** (**-0.5% smaller than Arch!**) | 57.40 MB *(6,815 reqs, 75.9 s @ 40 ms)* | 21.93 MB | **8.77 MB** (**-79.8% vs Arch**, **6.5× less than `desync`**, **7 reqs**, **1.45 s @ 40 ms**) | **4.12 MB** (**-90.5%**, `0.67s` apply) / **3.20 MB** (**-92.6%**) |
| **`nodejs` `26.8.1 → 26.8.2`** *(65 MB raw, 63 MB stripped ELF)* | 17.08 MB | **16.92 MB** (**-0.9% smaller than Arch!**) | 18.70 MB *(2,299 reqs, 25.7 s @ 40 ms)* | 5.02 MB | **2.53 MB** (**-85.2% vs Arch**, **7.4× less than `desync`**, **3 reqs**, **0.61 s @ 40 ms**) | **0.89 MB** (**-94.8%**, `0.26s` apply) / **0.73 MB** (**-95.7%**) |
| **`rust` `1.99.0 → 1.99.1`** *(324 MB raw, 10 ELFs + `.rmeta`/`.rlib`/`.a`)* | 83.84 MB | 87.98 MB | — *(raw CDC: 96.4 MB)* | 58.23 MB | 77.93 MB *(-7.0% vs Arch; `.rmeta` `LazyValue` offsets & `.rlib` bit-packed `.llvmbc` resist stateless CDC)* | **26.35 MB** (**-68.6%**) / **19.07 MB** (**-77.3% vs Arch**, **3.1× smaller than cached-tar patch**) |

**One single static `.cpk` file beats Arch Linux's official `.pkg.tar.zst` on ALL THREE axes: full first-install size (-0.5% to -0.9%), full first-install extraction speed (1.15–1.18× faster than `bsdtar` and faster than `zstd -d -T0 | bsdtar`—at 1,120 MB/s on `llvm-libs` and 800 MB/s on `nodejs`, *with* Ed25519 + BLAKE3 + `--atomic`), AND version-independent incremental HTTP Range updates (-80% to -85% — 6.5–7.5× smaller than `desync` and 2.0–2.8× smaller than pairwise cached-tar `zstd -9 --patch-from`!).** RFC 9110 `multipart/byteranges` batching cuts `llvm-libs` HTTP requests from **242 → 6** (`4.42 s → 1.42 s` at 40 ms WAN RTT), with automatic fallback to concurrent keep-alive single-range GETs on servers that reject multi-range (e.g., S3).

### 2. Order-Invariant Function-Level Sync (`--fn-order` / `OFS1`) on LTO / PGO / Rust CGU Binaries

Modern ThinLTO, PGO, BOLT, and Rust parallel-CGU builds shuffle function order across releases, breaking linear CDC even after address canonicalization. `canonpack --fn-order` extracts exact function spans from `.eh_frame` FDEs (ELF64) or `.pdata` (Windows PE32+), deduplicates and lexicographically sorts them (BWT-style function clustering) before chunking, and stores a tiny permutation table (`0.04–0.48 MB`) in the sideband — **simultaneously shrinking full-archive size *and* cutting single-file HTTP Range sync up to 43% further** (Arch `rust 1.99.0 → 1.99.1` binaries, Ed25519 verified + 100% SHA-256 bit-exact):

| LTO / CGU-Reordered Binary (`1.99.0 → 1.99.1`) | Raw Size | `zstd -19` | Raw FastCDC 16K Sync | Linear `ECX3` Sync | **`canonpack --fn-order` (`OFS1`) Full / Sync** |
|---|---:|---:|---:|---:|---:|
| **`cargo`** *(34,913 funcs, 98.6% unchanged)* | 26.7 MB | 7.89 MB | 9.36 MB *(+18.7%)* | 5.25 MB (-33.5%) | **7.97 MB (`55 ms` extract)** / **2.91 MB (-63.1%, -44.6% vs linear, 4 reqs)** |
| **`clippy-driver`** *(14,000 funcs, 99.1% unchanged)* | 12.3 MB | 3.31 MB | 3.77 MB *(+13.7%)* | 1.99 MB (-40.1%) | **3.18 MB (`32 ms`)** / **1.27 MB (-61.5%, -35.8% vs linear, 3 reqs)** |
| **`rustdoc`** *(10,830 funcs, 97.3% unchanged)* | 11.4 MB | 4.31 MB | 3.27 MB (-24.3%) | 1.91 MB (-55.8%) | **4.32 MB (`29 ms`)** / **1.08 MB (-75.0%, -43.4% vs linear, 3 reqs)** |
| **`librustc_driver.so`** *(173,574 funcs, 80.6% unchanged)* | 97.8 MB | 29.21 MB | 35.46 MB *(+21.4%)* | 22.92 MB (-21.5%) | **28.26 MB (-3.3% vs `zstd-19`, `150 ms`)** / **17.13 MB (-41.4%, -25.3% vs linear, 12 reqs)** |
| **All 10 Rust ELFs combined** *(158 MB raw)* | 158.4 MB | — | ~52 MB | 33.97 MB (12 reqs) | **43.86 MB full** / **26.30 MB sync (-7.67 MB vs linear, 12 reqs)** |

### 3. Real OCI / Docker Container Image Sync & AI/ML BF16 Checkpoints (`safetensors`)

| Domain & Workload (100% SHA-256 bit-exact, Ed25519 verified) | Baseline | Intermediate Baseline | **`canonpack` Full** | **`canonpack` Update (`sync` / `diff`)** |
|---|---:|---:|---:|---:|
| **OCI Docker `node:22.14 → 22.15-bookworm-slim`** *(224.2 MB, 6,152 files)* | `tar.gz`: 76.35 MB | OCI `zstd:chunked` (file dedup): 33.53 MB | **57.69 MB** (-24.4% vs `tar.gz`) | **`sync` 18.41 MB** (**-75.9% vs `tar.gz`**, **-45.1% vs `zstd:chunked`**, 8 reqs, 6,084 reflinks) / **`diff` 9.36 MB** (**-87.7%**) |
| **HuggingFace `SmolLM2-135M` Base → Instruct** *(269.06 MB BF16 `.safetensors`)* | Raw `.safetensors`: 269.06 MB | `zstd -9 --patch-from`: 208.54 MB *(0.0% delta gain!)* | **186.96 MB** (**-30.5% vs raw**, `1,519 MB/s` extract!) | **`diff` 138.05 MB** (**-48.7% vs raw**, **-33.8% vs `zstd --patch-from`**, `849 MB/s` apply!) |

### 4. Modular Multi-File SDKs (`.NET 8.0.400 → 8.0.401 → 8.0.402`, 579.2 MB, 4,631 files)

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
   - **ELF64 x86-64 (`ECX3`) & Windows PE/COFF PE32+ x86-64:** Lightweight 256-entry LUT instruction-length decoder scans `.text`, unconditionally zeroes `CALL`/`RIP-relative` displacements, keeps intra-function `JMP`/`Jcc` (`|rel32| < 32 KiB`) verbatim in `.text` (0 sideband bytes) while sentinel-masking far/cold-split/tail-call branches (`|rel32| >= 32 KiB`), sentinel-masks in-range 32-bit addresses (`[va_lo, va_hi)` on ELF64; MSVC jump-table RVAs `[0x10000, size_of_image)` on PE32+), sentinel-masks aligned 64-bit pointers in `.rodata`/`.rdata`, and embeds 4 MiB instruction-aligned checkpoints for lock-free multi-core reconstruction.
   - **ELF64 ARM64, Mach-O 64-bit ARM64 & Windows PE32+ ARM64 (`ECA2`):** Masks fixed-width `B`/`BL` 26-bit PC-rel (splitting `BL` absolute call targets from zigzag byte-planed `B` signed displacements), `ADRP` 21-bit page-rel with a 64-instruction SIMD-safe register window, paired `ADD`/`LDR`/`STR` 12-bit page offsets, and 64-bit `.rodata`/`__TEXT,__const`/`.rdata` pointers.
   - **DWARF `.eh_frame` FDE Canonicalization (`EHF1`):** Parses CIE/FDE unwind frames on ELF64 (both x86-64 and ARM64), replaces each FDE's back-offset `cie_id` with an invariant 1-based CIE index, extracts monotonic `pc_begin` deltas as zigzag byte planes into an optional `EHF1` trailer, and moves canonical `.eh_frame` (plus large `.dynstr` / `__TEXT,__cstring` / `.rsrc` sections) into Per-Stripe CDC — recovering `93–100%` of `.eh_frame` across releases.
   - Emits exact recovery sidebands into the same content-addressed container. On x86-64 `libLLVM.so.23.1`, sidebands shrink from `4.58 → 1.91 MB` and single-file HTTP Range sync drops to **`7.65 MB` (`-82.4%` vs Arch)**; on x86-64 `nodejs`, single-file sync drops to **`2.53 MB` (`-85.2%` vs Arch)**; on ARM64 Linux Node.js `22.14 → 22.15` (`118.3 MB`), single-file sync drops to **`13.96 MB` (`-54.2%` vs `zstd -19`)**; on Apple Silicon Mach-O Node.js `22.14 → 22.15`, sync drops to **`10.84 MB` (`-57.9%`)**; on Windows PE32+ `node.exe` `22.14 → 22.15` (`84.5 MB`, `24.08 MB` zstd-19), single-file sync drops to **`13.47 MB` (`-44.1%`, 6 reqs)** and `diff -l19` to **`6.89 MB` (`-71.4%`)**. Every transform is **100% bit-exact reversible**.
2. **Zero-Overhead Per-Stripe Predecessor Self-Dictionaries (`--dict-chunks`, `FLAG_STRIPE_PREFIX`):**
   - Canonical `.text`, `.rodata`, `.eh_frame`, and large string tables (`.dynstr`, `__TEXT,__cstring`) are cut with normalized FastCDC (`src/cdc.rs`) and stored as independent 1-chunk blocks (zero block amplification on HTTP Range sync). Each `768 KiB` stripe `j ≥ 1` compresses its chunks using up to `6 MiB` of preceding canonical bytes from the same section as a Zstd raw-prefix dictionary (`ZSTD_CDict` / `ZSTD_DCtx_refPrefix`) — giving near-solid compression with **0 bytes** of dictionary overhead in the archive and full per-stripe parallel decode.
   - Low-reuse ELF linker metadata and sidebands pack into solid `8 MiB` blocks.
3. **Zero-Cache Content-Addressed Container (`CPX5`, `src/format.rs`):**
   - Header (`64 B`) + compressed manifest + block table + optional Ed25519 signature (`100 B`) sit contiguously at byte `0`.
   - A remote client fetches the manifest in 1–2 small Range requests, verifies the Ed25519 signature before trusting any offset or hash, indexes any existing installed directory locally (reusing whole files via CoW `--reflink` and partial files via canonical FastCDC), and fetches only missing coalesced HTTP Range spans.
4. **Canonical Zero-Cache Delta Mode (`diff` / `apply`, `XFORM_ELF_CANON`):**
   - For workloads dominated by non-ELF serialized formats (like Rust `.rmeta` internal `LazyValue` offsets and `.rlib` bit-packed `.llvmbc`) or when minimum patch size matters most, `diff` matches files across versioned paths and hex-hash suffixes (`librustc_driver-<hex>.so`), canonicalizes ELF64/Mach-O binaries (`XFORM_ELF_CANON`) before parallel `8 MiB` zstd prefix-deltas (respecting `-l1..-l22`), and binds the patch to the exact base tree via a `BLAKE3` fingerprint. On Arch `llvm-libs`, `nodejs`, and `rust`, this cuts delta sizes **2×–2.9×** below prior `canonpack diff` (`4.60 / 3.71 MB`, `1.12 / 0.95 MB`, `27.38 / 19.81 MB`).

---

## Install & Build

### Prebuilt Binaries & Universal Multi-Platform Self-Update (Dogfooding)
Download a prebuilt binary or the **single universal multi-platform `canonpack.cpk`** (containing Linux x86-64/aarch64 static musl, macOS ARM64, and Windows x86-64 in one file) from [GitHub Releases](https://github.com/caueguerra/canonpack/releases), or install via Cargo:
```sh
cargo install canonpack
```

Unlike `.tar.gz` or `.zip`—which force either 4 separate release files or forcing every user to download all 4 OS binaries—`canonpack` packs **all 4 platforms into one universal `canonpack.cpk`** via `.github/workflows/release.yml`. Because the manifest sits at byte `0`, each OS client uses `--prefix <os>-<arch>` (automatically inside `canonpack self-update`) to Range-fetch **only its own changed chunks**:
```sh
canonpack self-update
# Or selectively extract/sync any platform subtree from one universal archive:
canonpack --prefix darwin-arm64 sync https://github.com/caueguerra/canonpack/releases/latest/download/canonpack.cpk ./out
```

**Measured live on `canonpack v0.4.0 → v0.4.1` GitHub Release binaries (100% SHA-256 bit-exact across all 4 platforms):**

| Platform (`v0.4.0 → v0.4.1`) | Raw Binary | Single-OS `.cpk` | **`canonpack` Incremental HTTP Sync** | Chunks Reused |
|---|---:|---:|---:|---:|
| **Linux x86-64 static musl** | 4.43 MB | 2.00 MB | **0.48 MB** (**-89.1% vs binary**, **-75.7% vs `.cpk`**) | 1,053 / 1,130 (93.2%) |
| **Linux aarch64 static musl** | 3.74 MB | 1.85 MB | **0.48 MB** (**-87.1% vs binary**, **-73.8% vs `.cpk`**) | 939 / 1,003 (93.6%) |
| **macOS ARM64 (Apple Silicon)** | 3.54 MB | 1.56 MB | **0.55 MB** (**-84.5% vs binary**, **-64.9% vs `.cpk`**) | 220 / 259 (84.9%) |
| **Windows x86-64 (`.exe`)** | 4.00 MB | 1.67 MB | **0.63 MB** (**-84.2% vs binary**, **-62.3% vs `.cpk`**) | 943 / 1,056 (89.3%) |

### Build & Test from Source
```sh
cargo build --release
cargo test  --release
```

### Static Linux Musl Binary (zero dynamic dependencies, ~3.4–3.7 MB)
```sh
RUSTFLAGS="-C target-feature=+crt-static -C relocation-model=static" \
  cargo build --release --target x86_64-unknown-linux-musl
```

### Embeddable Rust Library API (`src/lib.rs`)
Embed `canonpack` directly inside self-updating CLIs, Tauri/desktop updaters, or OTA agents with strong `ETag`/`If-Match` mid-sync consistency checks and structured progress callbacks:

```rust
use std::path::Path;
use std::sync::Arc;
use canonpack::{sync, ExtractOpts, ProgressEvent};

let opts = ExtractOpts {
    pubkey: Some("release.pub".into()),
    reflink: true,
    atomic: true,
    prefix: None, // or Some("darwin-arm64".into()) for a universal multi-platform .cpk!
    progress: Some(Arc::new(|ev| match ev {
        ProgressEvent::BlocksProgress { blocks_done, blocks_total, bytes_downloaded } => {
            eprintln!("{bytes_downloaded} B ({blocks_done}/{blocks_total} blocks)");
        }
        _ => {}
    })),
};
let stats = sync("https://releases.example.com/app-v2.cpk", Some(Path::new("/opt/app")), Path::new("/opt/app-new"), &opts)?;
```

### Adoption Bridges: GitHub Action, Zero-Friction `import`, and C / Python / Node Bindings

Adopt `canonpack` alongside existing `.tar.gz` / `.tar.zst` / `.zip` releases without breaking legacy consumers:

1. **GitHub Action (`action.yml`) — 5 lines in any release workflow:**
```yaml
- uses: caueguerra/canonpack@v0.5.0
  with:
    mode: import          # or "pack" for a directory
    source: dist/myapp-v2.tar.gz
    output: dist/myapp-v2.cpk
    strip-top: "true"
    sign-key-b64: ${{ secrets.CANONPACK_SIGN_KEY_B64 }}
```

2. **Convert existing `.tar`, `.tar.gz`/`.tgz`, `.tar.zst`/`.pkg.tar.zst`, or `.zip` directly (pure Rust):**
```sh
canonpack --cdc=16 --dict-chunks --strip-top --sign release.key import myapp-v2.tar.gz myapp-v2.cpk
```

3. **C ABI (`bindings/c/canonpack.h`), Python (`bindings/python/canonpack.py`), & Node.js/Electron (`bindings/node/canonpack.mjs`):**
   - Prebuilt `libcanonpack.so` (Linux x86-64/aarch64), `libcanonpack.dylib` (macOS ARM64), and `canonpack.dll` (Windows x86-64) ship in GitHub Releases.
   - Zero-dependency Python `ctypes` wrapper:
     ```python
     from canonpack import Canonpack
     cp = Canonpack()
     stats = cp.sync("https://releases.example.com/app.cpk", "./out", base_dir="./installed", prefix="darwin-arm64")
     ```
   - Zero-dependency Node.js/Electron ESM wrapper (`bindings/node/canonpack.mjs`):
     ```js
     import { sync } from "./bindings/node/canonpack.mjs";
     const stats = await sync({ source: "https://releases.example.com/app.cpk", baseDir: "./installed", outDir: "./out" });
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
- **Binary & tensor architectures:** Supports **ELF64 (x86-64 / ARM64)**, **Mach-O 64-bit (ARM64)**, **Windows PE32+ (x86-64 / ARM64)**, and lossless **BF16/FP16 `.safetensors`**. Deeper Mach-O `__DATA_CONST` chained fixups and `GGUF` quantized tensor deltas are future work.
- **ARM64 & unstripped binaries:** On stripped x86-64 Arch packages (`llvm-libs`, `nodejs`), single-file `--dict-chunks` sync saves **80–85%** vs `.pkg.tar.zst` (and beats Arch on full size & extraction speed). On ARM64 binaries (`Node.js` Linux/macOS ARM64), `ECA2` + `EHF1` saves **54–58%** vs `zstd -19` on single-file sync and **71–75%** with `diff -l19`; on unstripped binaries or heavy codegen churn (Homebrew `libLLVM` Mach-O), single-file sync saves **23%** while `diff -l19` still reaches **-86.5%**.
- **Peak sync memory:** In-place streaming canonicalization holds peak RSS to ~`200 MiB` on `llvm-libs` (173 MB, 4 ELFs) and `83 MiB` on `nodejs` (65 MB) — roughly 1× the largest single canonicalized binary.
- **Compatibility:** Committed `CPX5` golden archives (`tests/golden/`) enforce backward-compatible `verify`, `d`, HTTP Range `sync`, and `apply` across releases.
- **Metadata:** Preserves regular files, directories, symlinks, and POSIX permission bits (`07777` on Unix). Timestamps, ownership, hardlinks, ACLs, and xattrs are not stored.

## License
Licensed under the [MIT License](LICENSE-MIT).
