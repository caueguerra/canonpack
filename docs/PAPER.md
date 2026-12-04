# Address-Invariant Canonical Chunking for Single-File Binary Distribution

**Authors:** Caue Guerra (with experimental implementation in [`canonpack`](https://github.com/caueguerra/canonpack))
**Date:** December 2026
**Status:** Technical Report & Implementation Evaluation (`v0.1.0`, format `CPX5`)

---

## Abstract

Software distribution today is split between two incompatible models: **static full archives** (`tar.zst`, `tar.xz`) that force clients to redownload unchanged binaries on every update, and **pairwise binary deltas** (`bsdiff`, `courgette`, `zucchini`, `zstd --patch-from`) that require an $O(N)$ matrix of server-side diff files and a cached client copy of the prior archive. Content-defined chunking (CDC) over HTTP Range requests (`casync`, `desync`, OCI `zstd:chunked`) promises version-independent incremental sync from a single static release file, but **breaks down on compiled executables**: when a single function shifts by 64 bytes, thousands of relative branches and address immediates change across the binary, collapsing raw FastCDC chunk reuse on `.text` to 0–6%.

We present **`canonpack`**, a single-file content-addressed archive and HTTP Range sync engine that combines two ideas:

1. **Stateless, 100% bijective address-invariant binary canonicalization** for ELF64 (x86-64 and ARM64) and Mach-O 64-bit ARM64 executables applied *prior* to FastCDC chunking, paired with compact exact-recovery sidebands.
2. **Hybrid per-section trained dictionary zones**, compressing canonical `.text` and `.rodata` chunks independently with per-section 112 KiB Zstd dictionaries (eliminating block amplification on HTTP Range fetches) while packing low-reuse linker metadata and sidebands into solid 8 MiB blocks.

Evaluated on real stripped Arch Linux packages (`archive.archlinux.org`), **`canonpack` single-file HTTP Range sync beats pairwise cached-tar `zstd -9 --patch-from` on both `llvm-libs` (13.78 MB vs. 21.09 MB; -68.3% vs. the 43.46 MB `.pkg.tar.zst`) and `nodejs` (4.74 MB vs. 5.02 MB; -72.3% vs. 17.08 MB)**—where raw FastCDC transferred 46.98 MB (+8.1% worse) and 15.20 MB (-11.0%), respectively. On modular SDKs (`.NET 8.0.400 → 8.0.402`), the same container cuts first-install size by 11.8% and Linux extraction time by 2.4× (1.40 GB/s) versus `tar.zst -19`, while delivering 81–91% smaller HTTP Range updates (including skipped versions) and 98.9% smaller zero-cache explicit deltas. We also document where the technique does *not* win—notably serialized compiler metadata (`.rmeta`/`.rlib` in `rust`) and register/branch-reordered ARM64 builds—and show how explicit zero-cache installed-tree `diff`/`apply` covers those cases cleanly.

---

## 1. Introduction: The Distribution Trilemma

Modern software distributions—Linux rolling packages, language SDKs, container layers, and developer toolchains—face a three-way tension:

1. **Single static artifact simplicity:** Hosting one immutable file per release on S3, a CDN, or GitHub Releases is trivial to mirror, cache, and sign.
2. **Version-independent incremental updates:** Users update from arbitrary prior versions (often skipping multiple releases) and rarely retain the original downloaded tarball—they only have the *installed directory* on disk.
3. **High compression & fast verified extraction:** First-time installers still expect solid-archive compression ratios, bounded memory, cryptographic verification, and multi-core extraction throughput.

Existing tools satisfy at most two of the three:

- **Solid archives (`tar.zst`, `tar.xz`):** Simple static files and strong first-install compression, but zero incremental reuse and single-threaded `tar` extraction.
- **Pairwise binary patches (`bsdiff`, `courgette`, `zucchini`, `zstd --patch-from`):** Excellent update sizes on compiled binaries, but require publishing $O(N)$ or $O(N^2)$ patch artifacts and typically require the client to retain the exact uncompressed base tarball (e.g., ~585 MB for `.NET 8.0`).
- **Content-defined chunking (`casync`, `desync`, `zsync`, OCI `zstd:chunked`):** Version-independent sync from static data, but blind to instruction-set encoding. On modular file trees (`.NET`), raw CDC reuses >90% of bytes; on compiled native binaries (`llvm-libs`, `nodejs`), raw CDC collapses because linker layout shifts rewrite address operands throughout the executable.

### Empirical Motivation: Why Raw FastCDC Fails on Executables

To quantify the failure mode, we analyzed the official `Node.js v22.14.0 → v22.15.0` Linux x86-64 `bin/node` binary (`120.18 MB → 121.24 MB`). Parsing `.symtab` revealed that **98.2% of `.text` bytes belong to functions present in both releases, and 94.8% have the exact same byte length**—yet only **13.5%** of functions are byte-identical, and raw 16 KiB FastCDC achieves only **6.02% reuse** across the 36.05 MB `.text` section (`11.06 MB` compressed miss).

On stripped Arch Linux `llvm-libs 23.1.4-1 → 23.1.5-1` (172.9 MB raw across four shared libraries), raw FastCDC over 256 KiB–1 MiB blocks transferred **46.98–47.42 MB**—*larger* than downloading the official 43.46 MB `.pkg.tar.zst` in full.

---

## 2. Design & Mechanisms

`canonpack` is built around a self-describing, content-addressed container (`CPX5`, detailed in [`FORMAT.md`](FORMAT.md)) combining four mechanisms:

### 2.1 Stateless Address-Invariant Binary Canonicalization

Rather than matching two versions on a build server (as in Courgette or Zucchini), `canonpack` canonicalizes each executable **independently and statelessly** into two streams: a **canonical body** (identical length to the original binary, with shifting address operands neutralized) and a **recovery sideband** (the exact removed operands). Because canonicalization depends *only* on the binary itself, a client holding *any* older installed version can run the exact same stateless transform locally to recover matching chunk hashes.

#### ELF64 x86-64 (`e_machine == 62`)
An early surprise in our experiments was that masking only relative branch/RIP-relative displacements (`E8`/`E9` `CALL`/`JMP`, `0F 80..8F` `Jcc`, and `ModRM mod=00 rm=101`) barely improved `.text` reuse on non-PIE `bin/node` (**6.02% → 8.51%**). Inspecting differing same-size functions revealed **185,260 absolute 32-bit virtual addresses** embedded in instructions such as `MOV esi, imm32` (`BE`), `PUSH imm32` (`68`), `MOV r/m, imm32` (`C7`), and `SIB`/`disp32` memory operands.

Our x86-64 canonicalizer (`src/elf_canon.rs`) uses a compact, deterministic instruction-length and operand-offset decoder covering legacy prefixes, REX, 2/3-byte VEX, 1/2/3-byte opcodes, ModRM/SIB, and immediates:

1. **Relative 32-bit displacements (`rel32`):** Always zeroed in-place in `.text`; their resolved 32-bit absolute target `(va + ip + inst_len + rel32)` is appended to `rel32_sb`. Because masking is unconditional on instruction opcode/ModRM, the decoder needs zero extra metadata bits to locate them.
2. **Absolute 32-bit addresses (`abs32`):** Any `imm32`/`disp32` operand whose value falls within the binary's loadable virtual address span `[va_lo, va_hi)` (or equals the reserved sentinel `ABS_SENTINEL32 = 0x00400001`) is replaced in-place with `ABS_SENTINEL32`, and its original value is pushed to `abs32_sb`. Escaping literal occurrences of the sentinel guarantees **100% bijectivity without an auxiliary bitmap**.
3. **Read-only 64-bit pointers (`.rodata`):** Every 8-byte aligned `u64` in `.rodata` falling in `[va_lo, va_hi)` (or equal to `ABS_SENTINEL64 = 0x0000000000400001`) is replaced with `ABS_SENTINEL64` and saved to `ptr64_sb`.

**Impact on `bin/node` (36.05 MB `.text`):**
- Adding `abs32` masking jumped `.text` FastCDC reuse **13×**: from **6.02% → 77.78%** at 16 KiB average chunks (**80.93%** at 8 KiB).
- Compressed missing `.text` bytes dropped **81.7%** (`11.06 MB → 2.02 MB`).
- Even for a full first-time download, canonical `.text` + sidebands compressed **11.6% smaller** than raw `.text` at `zstd -19` (`10.31 MB` vs. `11.65 MB`).
- Bit-exact round-trip was verified across all 36.05 MB of `.text` and 52.69 MB of `.rodata`.

#### ELF64 ARM64 (`e_machine == 183`) and Mach-O 64-bit ARM64 (`0xfeedfacf` / `0x0100000c`)
ARM64 instructions are fixed 32-bit width, allowing exact instruction boundaries with no disassembler synchronization risk. Our ARM64 canonicalizer masks:

1. **Branch targets (`B`/`BL`, 26-bit PC-relative):** Zeroes `imm26`, storing the absolute word target `(pc >> 2) + imm26` in `bl_sb`.
2. **Page addresses (`ADRP`, 21-bit page-relative):** Zeroes `immhi`/`immlo`, storing the absolute 4 KiB page `(pc >> 12) + imm21` in `adrp_sb`.
3. **Paired page offsets (`ADD` imm12 / unsigned-offset `LDR`/`STR`):** Tracks a 16-instruction per-register age window after each `ADRP Rd`. Any subsequent `ADD`/`LDR`/`STR` using `Rn == Rd` has its 12-bit page offset zeroed and saved to `lo12_sb`. Because tracking depends solely on unmasked opcode/register bits, forward and inverse passes execute identically.
4. **Aligned 64-bit pointers** in `.rodata` (ELF) or `__TEXT,__const` (Mach-O) via `ABS_SENTINEL64`.

### 2.2 Eliminating Block Amplification: Hybrid Per-Section Trained Dictionary Zones

Packing 16 KiB FastCDC chunks into standard 256 KiB–1 MiB Zstd blocks introduces severe **block amplification**: if one 16 KiB chunk changes inside a 512 KiB block, the client must download all 512 KiB. On `bin/node`, packing canonical chunks into 256 KiB blocks inflated sync traffic by ~6 MB over the true missing-chunk sum.

Conversely, compressing every 16 KiB chunk independently without a dictionary hurts compression ratio—especially on low-reuse linker metadata (`.strtab`, `.dynstr`, `.symtab`, `.eh_frame`), where independent 16 KiB chunks ballooned from `5.80 MB` (solid) to `9.19 MB`.

`canonpack --dict-chunks` resolves both sides with a **hybrid zone layout**:

- **Zone 1 (canonical `.text`) and Zone 2 (canonical `.rodata` / `__const`):** Chunked with normalized FastCDC (default 16 KiB average) and stored as **independent 1-chunk blocks**, each compressed with a **per-section 112 KiB Zstd dictionary** trained via `ZDICT_trainFromBuffer` on an 8 MiB stride sample of that section. Prepared `EncoderDictionary`/`DecoderDictionary` handles keep parallel encode and decode fast, and each missing chunk is fetchable with **zero block amplification**.
- **Zone 3 (all other ELF sections + recovery sidebands):** Packed into **solid 8 MiB blocks** (no dictionary overhead, full cross-string compression).
- **Zone 0 (non-ELF files):** Packed into standard locality-sorted blocks (`1 MiB` for CDC sync, `8 MiB` for first-install archives), sorted by `(category, lower_basename, rel_path)` so near-duplicate binaries across subdirectories share the same compression window.

### 2.3 Single-File HTTP Range Sync & CoW Materialization

A `CPX5` archive places its 64-byte header, compressed manifest, embedded dictionaries, block table, and optional 100-byte Ed25519 signature contiguously at offset `0`. During `canonpack sync --base <old_dir> <url> <out_dir>`:

1. The client fetches offset `0..64`, then the contiguous metadata+signature region in **2 small HTTP Range requests** (~100–400 KB).
2. If `--pubkey` is provided, the **Ed25519 signature** over `BLAKE3("CPX5-ED25519-V1\0" || header || manifest || delta_table || block_table)` is verified *before* trusting any block offset, chunk hash, or path.
3. The client indexes `<old_dir>` locally: whole files are hashed with SIMD `BLAKE3` (reused instantaneously via OS copy-on-write reflinks: `clonefile` on APFS, `FICLONE` on Btrfs/XFS), while large ELF/Mach-O binaries are canonicalized in-place one at a time (keeping peak RSS near 1× the largest binary) to index canonical chunks.
4. Needed remote blocks are coalesced across tiny gaps (`<= 8 KiB` in dict mode, `<= 16 KiB` otherwise, capped at `8 MiB` per span) and fetched in parallel via HTTP `206 Partial Content`.
5. Every chunk is verified against its `BLAKE3` hash on decode; canonical binaries are reconstructed in-place and verified against their full-file `BLAKE3`; `--atomic` stages everything in a sibling temp directory and swaps atomically into `<out_dir>`.

### 2.4 Zero-Cache Installed-Tree Delta Mode (`diff` / `apply`)

For workloads dominated by non-ELF serialized formats (e.g., Rust `.rmeta`/`.rlib`) or where minimum patch size outweighs single-file hosting, `canonpack diff` produces an explicit delta archive requiring **no cached tarball on the client**:

1. Matches exact files anywhere in `old_dir` by `BLAKE3` (reusing renamed files across versioned directories).
2. Matches changed files `>= 64 KiB` to unambiguous counterparts via exact path, then normalized path replacing both dotted versions (`8.0.401 → {v}`) and build-hash suffixes (`librustc_driver-972b46a09083d334.so → librustc_driver-{h}.so`), then unambiguous basename.
3. Encodes matched files as independent `8 MiB` chunks using `ZSTD_CCtx_refPrefix` (with per-chunk x86-64 BCJ on ELF binaries), falling back to literal storage unless `(delta + 256) <= 0.80 * standalone`.
4. `apply` verifies the entire installed base tree's `BLAKE3` fingerprint *before* creating `<out_dir>`, preventing partial writes on mismatched versions.

---

## 3. Experimental Evaluation

### Methodology
- **Hosts:** Primary measurements on Apple M5 Pro (macOS 26.7 arm64, APFS, 18 logical cores) and a 7-vCPU Linux aarch64 Podman VM (Alpine musl, statically linked `canonpack`). Linux x86-64 static musl builds passed compilation and the full integration + golden compatibility suite under emulation; bare-metal Linux x86-64 timings are not yet reported and remain future work.
- **Verification:** Every restore, HTTP Range sync, and delta apply was verified against exact path sets, file SHA-256 digests, symlink targets, and POSIX permission modes.
- **HTTP Range server:** Real threaded HTTP/1.1 `206 Partial Content` server on loopback counting every transferred byte and Range request (including manifest/header fetches).
- **Timing & RSS:** 3 rotating warm-cache rounds per configuration (median wall time, peak RSS via `wait4`). Raw JSON logs and pinned upstream SHA-256/SHA-512 hashes live in `benchmarks/data/`.

### 3.1 Real Stripped Arch Linux Packages — Head-to-Head vs. `desync` (`casync`) & Skipped Versions

We downloaded real consecutive **and skipped-version** Arch Linux x86-64 packages directly from `archive.archlinux.org` via our reproducible script (`benchmarks/repro.py`):
- **`llvm-libs` `23.1.4-1 → 23.1.5-1`** (`172.9 MB` raw, 4 stripped PIE/SO x86-64 ELFs)
- **`llvm-libs` `23.1.3-4 → 23.1.5-1` (SKIPPED `23.1.4`)**
- **`nodejs` `26.8.1-2 → 26.8.2-1`** (`64.7 MB` raw, 1 stripped 63.3 MB PIE x86-64 ELF + 115 files)
- **`rust` `1:1.99.0-3 → 1:1.99.1-1`** (`324.2 MB` raw, 10 stripped ELFs = `158.4 MB` + `112.9 MB` `.rmeta` + `35.2 MB` `.rlib` + `17.1 MB` `.a`)

We compared directly against **`desync` v1.1.5** (the production Go implementation of `casync`, configured with 16 KiB average chunks `-m 4:16:64` and local seed index over HTTP), pairwise cached-tar `zstd -9 --long=29 --patch-from`, and official `.pkg.tar.zst`—at both `0 ms` loopback and `40 ms` simulated WAN RTT:

| Package Transition | Official `.pkg.tar.zst` | `desync` v1.1.5 (16K HTTP) | Cached-tar `zstd -9 --patch-from` | **`canonpack --dict-chunks` Multi-Range HTTP Sync (1 file)** | **`canonpack diff`/`apply` (zero cache)** |
|---|---:|---:|---:|---:|---:|
| **`llvm-libs` `23.1.4 → 23.1.5`** | 43.46 MB | 57.21 MB *(6,780 reqs; 2.89 s / **75.7 s @ 40 ms**)* | 21.09 MB | **13.80 MB** (**-68.2%**, **8 reqs**; 1.29 s / **1.51 s @ 40 ms**) | **11.00 MB** (**-74.7%**, 0.35 s, 20.3 MiB) |
| **`llvm-libs` `23.1.3 → 23.1.5` (SKIP)** | 43.46 MB | 57.40 MB *(6,815 reqs; 1.73 s / **75.9 s @ 40 ms**)* | 21.93 MB | **14.69 MB** (**-66.2%**, **9 reqs**; 1.33 s / **1.48 s @ 40 ms**) | **10.91 MB** (**-74.9%**, 0.34 s, 20.3 MiB) |
| **`nodejs` `26.8.1 → 26.8.2`** | 17.08 MB | 18.70 MB *(2,299 reqs; 0.59 s / **25.7 s @ 40 ms**)* | 5.02 MB | **4.74 MB** (**-72.2%**, **4 reqs**; 0.47 s / **0.65 s @ 40 ms**) | **1.87 MB** (**-89.1%**, 0.15 s, 19.8 MiB) |
| **`rust` `1.99.0 → 1.99.1`** | 83.84 MB | — *(raw CDC: 96.37 MB)* | 58.23 MB | 85.61 MB (+2.1%, 376 reqs) | **39.48 MB** (**-52.9%**, 0.29 s, 108.8 MiB) |

**Key findings:**
1. **4× less bandwidth and 40–50× faster over 40 ms WAN than `desync`:** On `llvm-libs` (both consecutive and skipped-version), `desync` transferred **57.2–57.4 MB across ~6,800 HTTP requests** (taking **75.7–75.9 s** at 40 ms RTT)—32% *more* than downloading Arch's full 43.46 MB tarball—because raw chunking cannot survive ELF address shifts. `canonpack --dict-chunks` transferred **13.80–14.69 MB in 8–9 multi-range HTTP requests** (**1.48–1.51 s** at 40 ms RTT), beating even pairwise cached-tar `zstd -9 --patch-from` (`21.09–21.93 MB`) by >7 MB with zero server-side diffs.
2. **Multi-range batching impact over WAN:** On `llvm-libs` at 40 ms RTT, RFC 9110 `multipart/byteranges` cut HTTP requests from **228 → 8** and wall time **2.9×** (`4.33 s → 1.51 s`); on `nodejs`, requests dropped **37 → 4** and wall time **3.2×** (`2.10 s → 0.65 s`). On servers that reject multi-range (e.g. S3 returning `501`/`200`), `canonpack` automatically falls back to concurrent keep-alive single-range GETs.
3. **Zero-cache explicit delta covers non-ELF metadata (`rust`):** Hex-hash filename normalization (`librustc_driver-<hex>.so`, `libcore-<hex>.rmeta`) cut `rust` explicit `diff` from `84.51 MB → 39.48 MB` (-52.9% vs. Arch, -32.2% vs. cached-tar `zstd --patch-from`).
4. **In-place RSS reduction:** Streaming canonical base binaries one at a time reduced `llvm-libs` sync peak RSS from **378.8 MiB → 211–221 MiB**.

### 3.2 Modular Multi-File SDKs (`.NET 8.0.400 → 8.0.401 → 8.0.402`, 579.2 MB, 4,631 files)

Measured on Linux aarch64 static musl (7 vCPU VM, Ed25519 verified + `--reflink --atomic`):

| Operation | Archive / Transfer | vs. `tar.zst -19` | Linux Time (med) | Linux Peak RSS |
|---|---:|---:|---:|---:|
| `tar.zst -19` (`bsdtar`, unsigned) | 153.40 MB | baseline | 0.996 s | 33.2 MiB |
| **`canonpack -b8 -l19` full install** | **135.32 MB** | **-11.8%** | **0.414 s** (**2.4× faster**, **1.40 GB/s**) | **49.7 MiB** |
| **`canonpack --cdc=32` HTTP sync `.400 → .401`** | **14.34 MB** (19 reqs) | **-90.6%** | **0.590 s** *(4,130 reflinks)* | 70.8 MiB |
| **`canonpack --cdc=32` HTTP sync `.400 → .402` (skipped `.401`)** | **28.86 MB** (25 reqs) | **-81.0%** | *(macOS: 1.59 s)* | — |
| **`canonpack diff` / `apply` `.400 → .401`** | **1.61 MB** | **-98.9%** | **0.301 s** (**3.3× faster**) | **37.1 MiB** |

Intra-archive exact deduplication (`527` duplicate files, `48.35 MB` raw) plus `(category, basename, rel_path)` locality sorting cut first-install archive size by **18.1 MB** (`153.40 → 135.32 MB`) while parallel block decoding with `BLAKE3` extracted at **1.40 GB/s**.

### 3.3 Unstripped Monolithic & ARM64 Binaries (Boundary Conditions)

Testing unstripped upstream releases and ARM64 binaries exposed important limits:

| Workload | Raw Size | `zstd -19` | Pairwise `zstd -9 --patch-from` | Raw FastCDC HTTP Sync | **`canonpack --dict-chunks` HTTP Sync** |
|---|---:|---:|---:|---:|---:|
| Upstream `Node.js 22.14 → 22.15` (x86-64, *unstripped*, 4,807 files) | 185.7 MB | 33.41 MB | ~14.2 MB | 27.24 MB | **17.75–17.88 MB** (`-34.8%` vs. raw CDC) |
| Upstream `Node.js 22.14 → 22.15` `bin/node` (Linux ARM64, *unstripped*) | 118.3 MB | 30.50 MB | 12.39 MB | 23.94–25.26 MB | **19.82 MB** (`-21.5%` vs. raw 16K CDC) |
| Homebrew `libLLVM.23.1.dylib` `23.1.5 → 23.1.6` (macOS ARM64 Mach-O) | 169.3 MB | 39.53 MB | 22.09 MB | 40.10 MB | **35.61 MB** (`-11.2%` vs. raw CDC) |

**Why these three trailed stripped Arch x86-64:**
1. **Unstripped linker metadata:** Upstream `bin/node` ships `32.5 MB` of unstripped `.strtab`, `.dynstr`, `.symtab`, `.dynsym`, `.eh_frame`, and DWARF debug sections (`5.80 MB` solid zstd-19) plus `2.33 MB` of address sidebands, creating an ~8.1 MB non-reusable floor. Stripped distro packages remove `.symtab`/`.strtab`/`.debug_*`.
2. **ARM64 compiler codegen churn (`libLLVM` Mach-O):** Even after masking `B`/`BL`/`ADRP`+`lo12` (which lifted 8 KiB `__text` reuse from **0.00% → 17.37%**), inspecting mismatching instruction anchors showed that `B.cond`/`CBZ`/`TBZ` conditional branch displacements and register-allocator choices (`MOV`/`ADD` register indices) accounted for the majority of remaining differences across the 23.1.5 → 23.1.6 rebuild.
3. **Full-archive density tradeoff:** Independent 16 KiB dictionary chunks add ~8–12% overhead to the *full* archive size compared to solid `zstd -19` (e.g., `llvm-libs` 48.56 MB vs. 43.46 MB). When most downloads are updates (rolling Linux distros, CI caches), saving 68–72% per update pays that back immediately; for first-install-only archives, `-b8 --elf-canon` is *smaller* than solid `tar.zst -19` (`33.07 MB` vs. `33.41 MB` on Node.js).

---

## 4. Security & Integrity Model

- **Authenticated metadata before I/O:** When `--pubkey` is passed, `canonpack` verifies the Ed25519 signature over `(header || compressed manifest || delta table || block table)` before decoding any manifest paths, contacting data ranges, or creating output directories. Tampering with 1 bit of the header, manifest, or block table fails immediately.
- **End-to-end content addressing:** Every chunk is verified against its 256-bit `BLAKE3` hash on decode; every reconstructed file (including canonical ELF/Mach-O binaries and delta-patched files) is verified against its manifest `BLAKE3` hash.
- **Path & atomic safety:** All manifest paths and base references reject leading `/`, NUL bytes, `.` and `..` components before creating output directories. `--atomic` extracts into a sibling staging directory and swaps via `rename(2)`, preserving any existing installation on failure.

---

## 5. Related Work

- **`casync` / `desync` / `zsync`:** Pioneered content-defined chunking over HTTP, but operate on raw byte streams (failing on shifted compiled binaries) and, in `casync`/`desync`, split stores into thousands of separate chunk files rather than a single self-contained archive.
- **Courgette / Zucchini (Chrome) & `bsdiff`:** Achieve impressive binary diffs via disassembly and pointer-table transformation, but are strictly pairwise ($O(N)$ server patches) and require the exact prior binary/archive. `canonpack` brings stateless address-invariant canonicalization into single-file, version-independent CDC sync.
- **OCI `eStargz` / `zstd:chunked` / Nydus:** Optimize container image pulls via chunked archives, but do not canonicalize executable instruction/pointer streams before chunking.
- **OSTree / Nix / Pacman:** Provide file- or package-level deduplication, but still redownload whole changed executables (`43.5 MB` for `llvm-libs`) on point releases.

---

## 6. Future Work

1. **Native bare-metal Linux x86-64 & cold-cache timings** using `benchmarks/repro.py` (CI already validates static Linux x86-64 musl correctness).
2. **PE/COFF (Windows x86-64/ARM64) canonicalization** and optional `.eh_frame`/`.dynsym` canonicalization for unstripped ELF binaries.
3. **Streaming `canonpack mount <url>` (FUSE / EROFS)** exploiting `CPX5`'s byte-0 manifest and independent blocks for sub-second cold-start execution from remote archives.
4. **Hardlinks, `mtime`, and xattr metadata** for drop-in Linux package manager integration.

---

## 7. Reproducibility

All code, tests, committed `v0.1.0` golden compatibility fixtures (`tests/golden/`), one-command Arch/`desync` benchmark harness (`benchmarks/repro.py`), and raw JSON outputs (`benchmarks/data/`) are available at `https://github.com/caueguerra/canonpack`. Build, verify, and reproduce locally with:

```sh
cargo test --release --locked
python3 benchmarks/repro.py --bin ./target/release/canonpack --rtt-ms 40
```
