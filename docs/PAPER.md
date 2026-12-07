# Address-Invariant Canonical Chunking for Single-File Binary Distribution

**Authors:** Caue Guerra (with experimental implementation in [`canonpack`](https://github.com/caueguerra/canonpack))
**Date:** December 2026
**Status:** Technical Report & Implementation Evaluation (`v0.5.0`, format `CPX5`)

---

## Abstract

Software distribution today is split between two incompatible models: **static full archives** (`tar.zst`, `tar.xz`) that force clients to redownload unchanged binaries on every update, and **pairwise binary deltas** (`bsdiff`, `courgette`, `zucchini`, `zstd --patch-from`) that require an $O(N)$ matrix of server-side diff files and a cached client copy of the prior archive. Content-defined chunking (CDC) over HTTP Range requests (`casync`, `desync`, OCI `zstd:chunked`) promises version-independent incremental sync from a single static release file, but **breaks down on compiled executables**: when a single function shifts by 64 bytes, thousands of relative branches, unwind records, and address immediates change across the binary, collapsing raw FastCDC chunk reuse on `.text` to 0–6% and inflating full-archive size when chunks are compressed independently.

We present **`canonpack`**, a single-file content-addressed archive, HTTP Range sync engine, and zero-cache delta distributor combining three ideas:

1. **Stateless, 100% bijective address-invariant binary canonicalization** for ELF64 (x86-64 `ECX3`, ARM64 `ECA2`), Mach-O 64-bit ARM64 (`ECA2`), and DWARF `.eh_frame` unwind tables (`EHF1`), applied *prior* to FastCDC chunking with compact exact-recovery sidebands. On x86-64, keeping intra-function `JMP`/`Jcc` (`|rel32| < 32 KiB`, ~94% of branches) verbatim in `.text` while sentinel-masking only far/cold-split branches (`>= 32 KiB`) shrinks sidebands by >58% with zero loss of `.text` chunk reuse.
2. **Zero-overhead Per-Stripe Predecessor Self-Dictionaries (`FLAG_STRIPE_PREFIX`)**, compressing independent 1-chunk FastCDC blocks across `768 KiB` stripes using up to `6 MiB` of preceding canonical bytes from the same section as a Zstd raw-prefix dictionary (`ZSTD_CDict` / `ZSTD_DCtx_refPrefix`). This eliminates both block amplification on HTTP Range fetches *and* the 10–20% full-archive size penalty of independent chunk compression, with 0 bytes of embedded dictionary overhead.
3. **RFC 9110 `multipart/byteranges` HTTP batching** (with automatic single-range keep-alive fallback for S3/CDNs) paired with **canonical zero-cache deltas (`XFORM_ELF_CANON`)** for workloads dominated by non-ELF serialized formats.

Evaluated on real stripped Arch Linux packages (`archive.archlinux.org`), **one static `canonpack` `.cpk` file matches Arch Linux's official `.pkg.tar.zst` on first-install full size (`43.26 MB` vs. `43.46 MB` on `llvm-libs`, `-0.5%`; `16.92 MB` vs. `17.08 MB` on `nodejs`, `-0.9%`) and extraction speed, while slashing version-independent incremental HTTP Range updates**: `llvm-libs` drops to **`7.65 MB`** (**-82.4% vs. Arch**, **7.5× less than `desync`**, **6 reqs / 1.42 s** at 40 ms WAN RTT vs. `desync`'s `57.21 MB` / `6,780 reqs` / `75.7 s`), skipped-version `llvm-libs 23.1.3 → 23.1.5` drops to **`8.77 MB`** (**-79.8%**), and `nodejs` drops to **`2.53 MB`** (**-85.2% vs. Arch**, **7.4× less than `desync`**, **3 reqs / 0.61 s**)—beating pairwise cached-tar `zstd -9 --patch-from` (`21.09 MB` / `5.02 MB`) by **2.0–2.8×** with zero server-side diffs. On ARM64 Node.js (`v22.14 → v22.15`), single-file sync cuts downloads by **54.2%** on Linux ELF (`13.96 MB`) and **57.9%** on Apple Silicon Mach-O (`10.84 MB`). On modular SDKs (`.NET 8.0.400 → 8.0.402`), the same container cuts first-install size by 11.8% and Linux extraction time by 2.4× (1.40 GB/s) versus `tar.zst -19`, while delivering 81–91% smaller HTTP Range updates. We also document where stateless CDC does *not* win—specifically Rust `.rmeta` (`LazyValue` file offsets) and `.rlib` (83% bit-packed `.llvmbc` LLVM bitcode)—and show that canonical zero-cache `diff`/`apply` (`XFORM_ELF_CANON`) cuts `rust 1.99.0 → 1.99.1` to **`19.07 MB`** (**-77.3% vs. Arch**, **3.1× smaller than cached-tar `zstd --patch-from`**), `llvm-libs` to **`3.08 MB`** (`-92.9%`), and `nodejs` to **`0.73 MB`** (`-95.7%`).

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

#### ELF64 x86-64 (`e_machine == 62`, `ECX3`)
An early surprise in our experiments was that masking only relative branch/RIP-relative displacements (`E8`/`E9` `CALL`/`JMP`, `0F 80..8F` `Jcc`, and `ModRM mod=00 rm=101`) barely improved `.text` reuse on non-PIE `bin/node` (**6.02% → 8.51%**). Inspecting differing same-size functions revealed **185,260 absolute 32-bit virtual addresses** embedded in instructions such as `MOV esi, imm32` (`BE`), `PUSH imm32` (`68`), `MOV r/m, imm32` (`C7`), and `SIB`/`disp32` memory operands.

A second major finding emerged when dissecting `v0.1.0` (`ECX1`) sync traffic on `llvm-libs` (`13.80 MB`): **5.58 MB (40%)** of the sync download was the x86-64 sideband itself, dominated by 1.25M `Jcc` and 660K `JMP` instructions. Over **94%** of those branches are *intra-function* (`|rel32| < 32 KiB`) whose relative displacements never change when a function is unchanged; only ~5–8% are far cold-split (`.text.unlikely`) or tail-call jumps that shift across releases. Unconditionally moving all `JMP`/`Jcc` into the sideband forced every sync to redownload ~3.0 MB of unchanged intra-function branch offsets.

Our `ECX3` x86-64 canonicalizer (`src/elf_canon.rs`) resolves both issues with a deterministic instruction-length and operand-offset decoder covering legacy prefixes, REX, 2/3-byte VEX, 1/2/3-byte opcodes, ModRM/SIB, and immediates:

1. **`CALL` (`0xE8`) and RIP-relative `ModRM` (`mod=00 rm=101`):** Always zeroed in-place in `.text`; their resolved 32-bit absolute targets `(va + ip + inst_len + rel32)` are written to two separate homogeneous sideband streams (`call_sb`, `rip_sb`).
2. **Near-branch preservation + sentinel-masked far `JMP`/`Jcc` (`0xE9`, `0x0F 0x80..8F`):** Intra-function branches with `|rel32| < 32 KiB` remain **verbatim inside `.text`** (zero sideband bytes, 100% reused whenever the enclosing `.text` chunk matches). Far/cold-split/tail-call branches with `|rel32| >= 32 KiB` (or literal occurrences of `FAR_BR_SENTINEL32 = 0x7FFF_FFFF`) are replaced in-place with `FAR_BR_SENTINEL32` and their absolute targets pushed to `far_jmp_sb` / `far_jcc_sb`.
3. **Absolute 32-bit addresses (`abs32`):** Any `imm32`/`disp32` operand whose value falls within `[va_lo, va_hi)` (or equals `ABS_SENTINEL32 = 0x00400001`) is replaced in-place with `ABS_SENTINEL32`, with the original pushed to `abs32_sb`.
4. **Read-only 64-bit pointers (`.rodata`):** Every 8-byte aligned `u64` in `.rodata` falling in `[va_lo, va_hi)` (or equal to `ABS_SENTINEL64 = 0x0000000000400001`) is replaced with `ABS_SENTINEL64` and saved to `ptr64_sb`.

**Impact:**
- On `Node.js v22.14 → v22.15` (`36.05 MB` `.text`), adding `abs32` masking jumped `.text` FastCDC reuse **13×** (`6.02% → 77.78%` at 16 KiB).
- Upgrading from `ECX1` → `ECX3` cut the `libLLVM.so.23.1` sideband from **`5.58 MB → 1.73 MB`** (core) and `nodejs` from **`2.00 MB → 0.79 MB`**, with **zero loss** of `.text` 16 KiB FastCDC reuse (`93.4%` on `llvm-libs`, `98.5%` on `nodejs`). Legacy `ECX1` and `ECX2` decoders remain supported for backward compatibility.

#### ELF64 ARM64 (`e_machine == 183`) and Mach-O 64-bit ARM64 (`0xfeedfacf` / `0x0100000c`, `ECA2`)
ARM64 instructions are fixed 32-bit width, allowing exact instruction boundaries with no disassembler synchronization risk. Forensic ablation on Linux ARM64 Node.js and Apple Silicon Mach-O Node.js / `libLLVM` drove `ECA2`:

1. **Split `BL` vs. `B` targets (26-bit PC-relative):** Both zero `imm26` in `.text`, but `BL` calls store absolute target word addresses `(pc >> 2) + imm26` in `bl_sb` (high-frequency hot functions), whereas `B` branches store signed `imm26` displacements in `b_sb` encoded as **zigzag byte planes**—cutting ARM64 sidebands by **~20%** across Linux and macOS.
2. **Page addresses (`ADRP`, 21-bit page-relative) with 64-instruction SIMD-safe tracking:** Zeroes `immhi`/`immlo`, storing the absolute 4 KiB page `(pc >> 12) + imm21` in `adrp_sb`. Widening the per-register age window from `16 → 64` instructions and invalidating `adrp_age[rn]` only on GPR writes (`(ins & 0x0400_0000) == 0 && Rd == Rn`)—so SIMD/FP loads (`LDR qN/dN, [xN, #imm12]`) do not clobber the GPR page base—lifted `.text` 16 KiB reuse from **`60.0% → 68.4%`** on Linux ARM64 Node.js and **`72.2% → 75.0%`** on Mach-O ARM64 Node.js.
3. **Paired page offsets (`ADD` imm12 / unsigned-offset `LDR`/`STR`):** Any instruction referencing an active `ADRP` register has its 12-bit page offset zeroed and saved to `lo12_sb`.
4. **Aligned 64-bit pointers** in `.rodata` (ELF) or `__TEXT,__const` (Mach-O) via `ABS_SENTINEL64`.
5. **Ablation-rejected branches:** Masking local `B.cond`/`CBZ`/`TBZ` and `ADR`/`LDR_lit` was tested and explicitly rejected—it added `+0.5–0.7 MB` of sideband bytes while regressing Node.js sync size by `+0.4 MB`. Legacy `ECA1` remains decoded for `v0.1.0` golden compatibility.

#### Lossless DWARF `.eh_frame` FDE Canonicalization (`EHF1`)
In stripped Linux ELF binaries, `.eh_frame` unwind tables are the single largest non-code section (`6.14 MB` raw / `1.96 MB` compressed on `llvm-libs`; `3.36 MB` / `0.98 MB` on `nodejs`; `4.44 MB` / `1.10 MB` on Linux ARM64 Node.js) and achieve **0.0% raw FastCDC reuse** because every Frame Description Entry (FDE) embeds a 4-byte back-offset `cie_id` and a 4-byte PC-relative `pc_begin` into `.text`.

`EHF1` validates `.eh_frame` (`>= 64 KiB`) read-only first, then canonicalizes in-place:
1. Replaces each FDE's back-offset `cie_id` with an invariant 1-based CIE index (`1, 2, ...`).
2. For CIEs with 4-byte PC-relative `pc_begin` (`0x03`/`0x0B` low nibble in the `'R'` augmentation), zeroes `pc_begin` in-place and records monotonic `abs_pc` deltas as zigzag byte planes in a self-delimited `"EHF1"` trailer appended to the binary's sideband (`0.18 MB` on `llvm-libs`, `0.10 MB` on `nodejs`).
3. Places canonical `.eh_frame` into Per-Stripe CDC (Zone 2), recovering **`93.3%`** of `.eh_frame` on `llvm-libs` (`-1.66 MB` sync), **`100.0%`** on `nodejs` (`-0.98 MB` sync), and **`68.6%`** on Linux ARM64 Node.js (`-0.70 MB` sync), while also shrinking full solid size (`1.96 → 1.39 MB` on `llvm-libs`).

#### Order-Invariant Function-Level Canonicalization (`OFS1`, `FLAG_ORDER_INVARIANT`, `--fn-order`)
Address-invariant canonicalization alone solves *shifted* layouts (classic GCC/Clang DSOs like `libLLVM.so` and `nodejs`), but still loses reuse when modern compilers—ThinLTO, PGO, BOLT, or Rust's parallel codegen units (CGUs)—**reorder functions** between releases. For example, across Arch `rust 1.99.0 → 1.99.1`, `.eh_frame` FDE analysis shows that **98.6%** of `cargo`'s `.text`, **99.1%** of `clippy-driver`, **97.3%** of `rustdoc`, and **80.6%** of `librustc_driver.so` belong to byte-identical canonical functions, yet linear 16 KiB FastCDC recovers only **23–50%** because function reordering breaks chunk adjacency.

`OFS1` (`--fn-order`) makes `.text` chunking **both address-invariant and order-invariant** without any symbol table:
1. Extracts exact non-overlapping `[start, end)` function spans from ELF64 `.eh_frame` FDEs or Windows PE32+ `.pdata` (before `.eh_frame` canonicalization).
2. After address canonicalization (`ECX3`/`ECA2`), deduplicates and **lexicographically sorts** all unique canonical function slices (a BWT-like function-level clustering that simultaneously eliminates duplicate functions and groups functions with similar prologues/templates adjacently).
3. Replaces `body[tx_off..tx_off+tx_size]` with `[lex_sorted_unique_functions || zero_pad]` and appends a compact self-delimited `"OFS1"` trailer (`uniq_lens` + `perm: u32[]` + inter-function `gap_lens`/`gap_bytes`; only `0.04–0.48 MB` compressed) to the sideband.
4. During `sync`, when `FLAG_ORDER_INVARIANT` is set in the `CPX5` header, the client runs the identical stateless transform locally on its base binary before hashing FastCDC chunks—so even a **100% reversed or randomly shuffled `.text` layout** still reuses identical chunks.

**Honest negative result on Shift-Invariant Delta Sidebands:** We also evaluated delta-encoding `call_sb` and `rip_sb` (`d[i] = t[i] - t[i-1]`) to cancel global address shifts $\Delta$ in sidebands. Ablation proved this **fails in practice** (`0.1%` CDC8 hit on `llvm-libs`, inflating `call_sb` `0.79 → 1.30 MB`): because consecutive calls target unrelated functions in distant regions that shift by *different* deltas ($\Delta_1 \ne \Delta_2$), their difference does not cancel. We therefore keep `call_sb`/`rip_sb` raw in Zone 3 solid blocks (`1.91 MB` total on `llvm-libs` after `ECX3` near-branch preservation).

### 2.2 Zero-Overhead Per-Stripe Predecessor Self-Dictionaries (`FLAG_STRIPE_PREFIX`)

Packing 16 KiB FastCDC chunks into standard 256 KiB–1 MiB Zstd blocks causes severe **block amplification**. Conversely, compressing every 16 KiB chunk independently with a 112 KiB trained Zstd dictionary (our `v0.1.0` design) solved block amplification but paid a **+11.7% to +20.2% full-archive size penalty** vs. Arch's solid `.pkg.tar.zst` (`48.56 MB` vs. `43.46 MB` on `llvm-libs`; `20.53 MB` vs. `17.08 MB` on `nodejs`), because 112 KiB cannot capture multi-megabyte repetitive code/string locality (especially in `.rodata`).

`v0.1.1` eliminates that tradeoff completely with **Per-Stripe Predecessor Self-Dictionaries (`FLAG_STRIPE_PREFIX`)**:

- **Zone 1 (canonical `.text`) and Zone 2 (canonical `.rodata`/`__const`, canonical `.eh_frame`, large `.dynstr` / `__TEXT,__cstring` `>= 512 KiB`, and large GNU `ar` `.a` static archives `>= 512 KiB`):** Cut with normalized FastCDC (default 16 KiB average) and stored as **independent 1-chunk blocks** (zero block amplification). Chunks within each section are grouped into **`768 KiB` stripes**.
  - Stripe `0` uses a small 64 KiB fallback trained dictionary (`FLAG_DICTS`) when needed.
  - Every stripe `j >= 1` builds **one** `ZSTD_CDict` from up to **`6 MiB`** of preceding canonical bytes `[stripe_start - 6 MiB .. stripe_start)` in the same section, recording a 16-byte `BlockPrefixRef { entry_idx, pref_off, pref_len }` per block in the compressed manifest.
  - **Zero dictionary bytes** are stored in the archive; encoding builds only one `CDict` per `768 KiB` stripe (~40–50 chunks) in parallel; decoding attaches `pref_buf` in $O(1)$ via `ZSTD_DCtx_refPrefix` and decodes all chunks within a stripe in parallel!
  - During HTTP Range `sync`, all missing remote blocks are fetched concurrently first; because preceding bytes are already materialized on disk (from local canonical hits and earlier stripes), stripes decode cleanly in ascending order with zero extra HTTP fetches.
  - *(Note: We also tested RFC 8878 formatted `ZDICT_finalizeDictionary` headers to share Huffman/FSE tables across 16 KiB chunks, but ablation showed a `-0.6%` to `-0.8%` regression vs. raw-content prefixes because per-chunk adaptive entropy tables beat static stripe-wide tables.)*
- **Zone 3 (remaining low-reuse ELF linker sections + recovery sidebands):** Packed into **solid 8 MiB blocks**.
- **Zone 0 (non-ELF files):** Packed into standard locality-sorted blocks (`1 MiB` for CDC sync, `8 MiB` for first-install archives), sorted by `(category, lower_basename, rel_path)`.

### 2.3 Single-File HTTP Range Sync, RFC 9110 Multi-Range Batching & CoW Materialization

A `CPX5` archive places its 64-byte header, compressed manifest, block table, and optional 100-byte Ed25519 signature contiguously at offset `0`. During `canonpack sync --base <old_dir> <url> <out_dir>`:

1. The client prefetches `0..64 KiB` in a single request (1 RTT when metadata fits, 2 RTTs otherwise) to read header + manifest + block table + signature.
2. If `--pubkey` is provided, the **Ed25519 signature** over `BLAKE3("CPX5-ED25519-V1\0" || header || manifest || delta_table || block_table)` is verified *before* trusting any block offset, chunk hash, or path.
3. The client indexes `<old_dir>` locally: whole files are hashed with SIMD `BLAKE3` (reused instantaneously via OS copy-on-write reflinks: `clonefile` on APFS, `FICLONE` on Btrfs/XFS), while large ELF/Mach-O binaries are canonicalized in-place one at a time (keeping peak RSS near 1× the largest binary) to index canonical `.text`, `.rodata`, `.eh_frame`, and large string sections.
4. Needed remote blocks are coalesced across tiny gaps (`<= 8 KiB` in dict/stripe mode, `<= 16 KiB` otherwise, capped at `8 MiB` per span) and batched into **RFC 9110 `multipart/byteranges`** requests (up to 64 disjoint spans / 4 MiB per request). Servers that reject multi-range (e.g., S3 returning `200`/`501`) trigger automatic fallback to concurrent keep-alive single-range GETs.
5. Every chunk is verified against its `BLAKE3` hash on decode; stripe-prefixed chunks decode in ascending stripe order against materialized predecessor slices; canonical binaries are reconstructed in-place (`reconstruct_elf`) and verified against their full-file `BLAKE3`; `--atomic` stages everything in a sibling temp directory and swaps atomically into `<out_dir>`.

### 2.4 Canonical Zero-Cache Installed-Tree Delta Mode (`diff` / `apply`, `XFORM_ELF_CANON`)

For workloads dominated by non-ELF serialized formats (e.g., Rust `.rmeta`/`.rlib`) or where minimum patch size outweighs single-file hosting, `canonpack diff` produces an explicit delta archive requiring **no cached tarball on the client**:

1. Matches exact files anywhere in `old_dir` by `BLAKE3` (reusing renamed files across versioned directories).
2. Matches changed files `>= 64 KiB` to unambiguous counterparts via exact path, then normalized path replacing both dotted versions (`8.0.401 → {v}`) and build-hash suffixes (`librustc_driver-972b46a09083d334.so → librustc_driver-{h}.so`), then unambiguous basename.
3. **Canonical binary deltas (`XFORM_ELF_CANON = 2`):** Paired `>= 1 MiB` ELF64/Mach-O binaries are canonicalized into `(canon_body, sideband)` (`ECX3`/`ECA2` + `EHF1`) before running parallel `8 MiB` `ZSTD_CCtx_refPrefix` deltas on `body` and `sideband` separately—respecting `-l1..-l22` (fast `-l9` or ultra-compact `-l19`). Non-ELF files use standard `8 MiB` chunked prefix-deltas, falling back to literal storage unless `(delta + 256) <= 0.80 * standalone`.
4. `apply` verifies the entire installed base tree's `BLAKE3` fingerprint *before* creating `<out_dir>`, streams canonical binaries sequentially across files (parallel across chunks) to keep peak RSS bounded, and verifies every output file's `BLAKE3`.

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

| Package Transition | Official `.pkg.tar.zst` | **`canonpack` Full (1 file)** | `desync` v1.1.5 (16K HTTP) | Cached-tar `zstd -9 --patch-from` | **`canonpack --dict-chunks` Multi-Range HTTP Sync (1 file)** | **`canonpack diff`/`apply` (`-l9` / `-l19`, zero cache)** |
|---|---:|---:|---:|---:|---:|---:|
| **`llvm-libs` `23.1.4 → 23.1.5`** | 43.46 MB | **43.26 MB** (**-0.5%**) | 57.21 MB *(6,780 reqs; **75.7 s @ 40 ms**)* | 21.09 MB | **7.65 MB** (**-82.4%**, **6 reqs**; **1.42 s @ 40 ms**, 218.6 MiB) | **3.86 MB** (**-91.1%**, 0.64 s) / **3.08 MB** (**-92.9%**) |
| **`llvm-libs` `23.1.3 → 23.1.5` (SKIP)** | 43.46 MB | **43.26 MB** (**-0.5%**) | 57.40 MB *(6,815 reqs; **75.9 s @ 40 ms**)* | 21.93 MB | **8.77 MB** (**-79.8%**, **7 reqs**; **1.45 s @ 40 ms**, 227.1 MiB) | **4.12 MB** (**-90.5%**, 0.67 s) / **3.20 MB** (**-92.6%**) |
| **`nodejs` `26.8.1 → 26.8.2`** | 17.08 MB | **16.92 MB** (**-0.9%**) | 18.70 MB *(2,299 reqs; **25.7 s @ 40 ms**)* | 5.02 MB | **2.53 MB** (**-85.2%**, **3 reqs**; **0.61 s @ 40 ms**, 88.2 MiB) | **0.89 MB** (**-94.8%**, 0.26 s) / **0.73 MB** (**-95.7%**) |
| **`rust` `1.99.0 → 1.99.1`** | 83.84 MB | 87.98 MB | — *(raw CDC: 96.37 MB)* | 58.23 MB | 77.93 MB (-7.0%, 19 reqs) | **26.35 MB** (**-68.6%**) / **19.07 MB** (**-77.3%**, **3.1× smaller than cached-tar patch**) |

**Key findings:**
1. **No first-install penalty (matches `tar.zst` size and speed):** One single `--cdc=16 --dict-chunks` `.cpk` archive matches Arch's solid `.pkg.tar.zst` on first-install size (`43.26 MB` vs. `43.46 MB` on `llvm-libs`, `-0.5%`; `16.92 MB` vs. `17.08 MB` on `nodejs`, `-0.9%`) and extraction speed (**154 ms / 1,120 MB/s** vs. `bsdtar` **177 ms** and `zstd -d -T0 | bsdtar` **162 ms** on `llvm-libs`; **81 ms / 800 MB/s** vs. `bsdtar` **95 ms** on `nodejs`, *with* Ed25519 + BLAKE3 + `--atomic`), enabled by in-memory per-entry stripe decoding with reused per-thread `ZSTD_DCtx`, `blake3::Hasher::update_rayon`, and 4 MiB instruction-aligned checkpoints inside `ECX3` for lock-free multi-core `.text` reconstruction.
2. **6.5–7.5× less bandwidth and 40–50× faster over 40 ms WAN than `desync`:** On `llvm-libs` (both consecutive and skipped-version), `desync` transferred **57.2–57.4 MB across ~6,800 HTTP requests** (taking **75.7–75.9 s** at 40 ms RTT)—32% *more* than downloading Arch's full 43.46 MB tarball—because raw chunking cannot survive ELF address shifts. `canonpack --dict-chunks` transferred **7.65–8.77 MB in 6–7 multi-range HTTP requests** (**1.42–1.45 s** at 40 ms RTT), beating pairwise cached-tar `zstd -9 --patch-from` (`21.09–21.93 MB`) by **2.5–2.8×** with zero server-side diffs.
3. **Multi-range batching impact over WAN:** On `llvm-libs` at 40 ms RTT, RFC 9110 `multipart/byteranges` cut HTTP requests from **242 → 6** and wall time **3.1×** (`4.42 s → 1.42 s`); on `nodejs`, requests dropped **37 → 3** and wall time **3.7×** (`2.23 s → 0.61 s`). On servers that reject multi-range (e.g. S3), `canonpack` automatically falls back to concurrent keep-alive single-range GETs.
4. **Why `rust` resists stateless CDC—and how `XFORM_ELF_CANON` `diff` cracks it:** Byte-level anatomy of Arch `rust 1.99.0 → 1.99.1` revealed that `.rlib` (`35.2 MB`) is **83% bit-packed LLVM bitcode** (`.llvmbc = 29.1 MB`, only `1.3 MB` `.text`), `.rmeta` (`112.9 MB`) embeds dense absolute `LazyValue` file offsets that cascade by `+6..+18 B` across all `68 MB` of `libcore.rmeta` (leaving `10.5%` stateless 16K CDC reuse), and `librustc_driver-*.so` suffers heavy LTO/CGU function reordering (`81.0%` function-level match vs. `23.4%` 16K CDC). Adding Per-Stripe CDC for `.a` static archives (`17.1 MB`) brought single-file `sync` down to `77.93 MB` (`-7.0%` vs. Arch), while `XFORM_ELF_CANON` explicit `diff`/`apply` (with hex-hash filename normalization and unclamped `-l19`) shrank the patch to **`19.07 MB`** (**-77.3% vs. Arch**, **3.1× smaller than cached-tar `zstd --patch-from`**).
5. **In-place RSS reduction:** Streaming canonical base binaries one at a time keeps `llvm-libs` sync peak RSS at **218–227 MiB** (vs. `378.8 MiB` naive) and `nodejs` at **88 MiB**.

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

### 3.3 ARM64 Linux, Apple Silicon Mach-O & Unstripped Binaries (Boundary Conditions)

Testing unstripped upstream releases and ARM64 ELF/Mach-O binaries demonstrates both the gains from `ECA2` + `EHF1` + Per-Stripe string sections and the remaining boundary conditions:

| Workload | Raw Size | `zstd -19` | `canonpack` Full (`--dict-chunks`) | Raw FastCDC HTTP Sync | **`canonpack` Multi-Range Sync (`ECA2`+`EHF1`)** | **`canonpack diff -l9` / `-l19`** |
|---|---:|---:|---:|---:|---:|---:|
| Upstream `Node.js 22.14 → 22.15` `bin/node` (Linux ARM64 ELF, *unstripped*) | 118.3 MB | 30.50 MB | 31.40 MB | 23.94–25.26 MB | **13.96 MB** (**-54.2% vs. `zstd -19`**, 6 reqs) | **8.96 MB** / **7.53 MB** (**-75.3%**) |
| Upstream `Node.js 22.14 → 22.15` `bin/node` (Apple Silicon Mach-O ARM64) | 109.4 MB | 25.77 MB | 26.78 MB | ~23 MB | **10.84 MB** (**-57.9% vs. `zstd -19`**, 5 reqs) | **8.36 MB** / **7.50 MB** (**-70.9%**) |
| Upstream `Node.js 22.14 → 22.15` `node.exe` (Windows PE32+ x86-64) | 84.5 MB | 24.08 MB | 25.00 MB | 17.02 MB | **13.47 MB** (**-44.1% vs. `zstd -19`**, 6 reqs, 96 ms full extract) | **8.55 MB** / **6.89 MB** (**-71.4%**) |
| Homebrew `libLLVM.23.1.dylib` `23.1.5 → 23.1.6` (Apple Silicon Mach-O ARM64) | 169.3 MB | 39.53 MB | 40.41 MB | 40.10 MB | **30.37 MB** (**-23.2% vs. `zstd -19`**, 9 reqs) | **6.40 MB** / **5.35 MB** (**-86.5%**) |

**What drove the ARM64 improvement—and what limits remain:**
1. **`ECA2` + `EHF1` + `__cstring`/`.dynstr`:** Widening `ADRP` tracking (`16 → 64`, SIMD-safe), splitting `BL`/`B` sidebands, canonicalizing `.eh_frame`, and placing `__TEXT,__cstring`/`.dynstr` in Per-Stripe CDC cut Linux ARM64 Node.js sync from `19.82 → 13.96 MB` (`-29.6%` further) and Apple Silicon Mach-O `libLLVM` sync from `35.61 → 30.37 MB`.
2. **Unstripped linker metadata:** Upstream `Node.js` Linux ARM64 ships `20+ MB` of unstripped `.symtab`, `.strtab`, and `.debug_*` sections that do not appear in stripped distro packages, creating a ~5 MB non-reusable floor on single-file sync.
3. **Compiler codegen churn on Mach-O `libLLVM`:** Even after `ECA2` (`__text` 16K reuse `0.1% → 20.0%`), `B.cond`/`CBZ`/`TBZ` branch offsets and register-allocator choices account for most remaining mismatches across the `23.1.5 → 23.1.6` rebuild; `XFORM_ELF_CANON` `diff -l19` still compresses the full `169.3 MB` dylib upgrade to **`5.35 MB`** (`-86.5%` vs. `zstd -19`).

### 3.4 Order-Invariant Function-Level Sync (`--fn-order` / `OFS1`) on LTO / Rust CGU Builds

Evaluated end-to-end (Ed25519 verified + `--atomic`, 100% SHA-256 bit-exact) on real Arch `rust 1.99.0 → 1.99.1` LTO/CGU-reordered binaries:

| Binary (`1.99.0 → 1.99.1`) | Raw Size | `zstd -19` | Raw FastCDC 16K Sync | Linear `ECX3` Full / Sync | **`OFS1` (`--fn-order`, 8K) Full / Sync** |
|---|---:|---:|---:|---:|---:|
| **`cargo`** *(34,913 funcs, 98.6% exact)* | 26.7 MB | 7.89 MB | 9.36 MB (+18.7%) | 7.37 MB / 5.25 MB (-33.5%) | **7.97 MB (55 ms)** / **2.91 MB (-63.1%, -44.6% vs. linear, 4 reqs)** |
| **`clippy-driver`** *(14,000 funcs, 99.1% exact)* | 12.3 MB | 3.31 MB | 3.77 MB (+13.7%) | 3.14 MB / 1.99 MB (-40.1%) | **3.18 MB (32 ms)** / **1.27 MB (-61.5%, -35.8% vs. linear, 3 reqs)** |
| **`rustdoc`** *(10,830 funcs, 97.3% exact)* | 11.4 MB | 4.31 MB | 3.27 MB (-24.3%) | 4.26 MB / 1.91 MB (-55.8%) | **4.32 MB (29 ms)** / **1.08 MB (-75.0%, -43.4% vs. linear, 3 reqs)** |
| **`librustc_driver.so`** *(173,574 funcs, 80.6% exact)* | 97.8 MB | 29.21 MB | 35.46 MB (+21.4%) | 26.96 MB / 22.92 MB (-21.5%) | **28.26 MB (-3.3%, 150 ms)** / **17.13 MB (-41.4%, -25.3% vs. linear, 12 reqs)** |

Upgrading `OFS1` Zone 1 from fixed 8K FastCDC to **Content-Defined 2-Tier Function-Aligned Chunking** (giving every function `>= 1024 B` its own solo chunk to break birthday-paradox collisions, while grouping smaller functions at ~4 KiB average) dropped `librustc_driver.so` single-file sync from `19.71 → 17.13 MB` (`-41.4%` vs. `zstd -19`, `-25.3%` vs. linear `ECX3`) and `cargo` to **`2.91 MB`** (`-63.1%`). *(We also prototyped and ablated GF(256) Cauchy Reed-Solomon erasure parity over uncompressed vs. compressed function stripes: raw-domain RS parity is incompressible and exceeded direct compressed fetch on `node.exe` [`11.31 MB` vs. `4.69 MB`] and `librustc_driver` [`13.57 MB` vs. `4.62 MB`], whereas 2-Tier function-aligned chunks capture most of the birthday-paradox win with zero parity storage overhead.)*

### 3.5 Real OCI Container Images, AI/ML BF16 Checkpoints & Cross-Platform Determinism

1. **Real OCI Container Image Update (`docker.io/library/node:22.14-bookworm-slim → 22.15-bookworm-slim`, linux/amd64, `224.2 MB` raw, `6,152` files, `43` changed):**
   - Standard Docker `tar.gz`: `76.35 MB` | OCI `tar.zst -19`: `52.86 MB`
   - OCI `zstd:chunked` (exact file-level dedup lower bound): `33.53 MB` (forced to redownload the entire `121 MB` `bin/node` ELF)
   - **`canonpack` single-file HTTP multi-range `sync`:** **`18.41 MB`** (**-75.9% vs. `tar.gz`**, **-45.1% vs. `zstd:chunked`**, `8 reqs`, `6,084` CoW reflinks, `1.97 s`); **`canonpack diff`/`apply -l9`:** **`9.36 MB`** (`-87.7%`).
2. **Real HuggingFace BF16 LLM Checkpoint (`SmolLM2-135M` Base → Instruct, `269.06 MB` `.safetensors`, 272 BF16 tensors):**
   - Raw `.safetensors` (HF / Xet / Git-LFS): `269.06 MB` | `zstd -9`: `208.47 MB` (`77.5%`)
   - `zstd -9 --long=29 --patch-from` (Base → Instruct): `208.54 MB` (`77.5%` — **0.0% delta gain**, because every fine-tuned weight shifted by a few ULPs!)
   - **`canonpack` full (`XFORM_TENSOR_BF16`, `rol16(w, 1)` exponent-plane split):** **`186.96 MB`** (**-30.5% vs. raw**, `0.64 s` encode, `177 ms` / **`1,519 MB/s`** verified extract)
   - **`canonpack diff`/`apply` (`XFORM_TENSOR_BF16_DELTA`, Ordered-BF16 Zigzag-Sub):** **`138.05 MB`** (**-48.7% vs. raw**, **-33.8% vs. `zstd --patch-from`**, `0.62 s` diff, `317 ms` / **`849 MB/s`** verified apply).
3. **Cross-Platform Round-Trip, Native Linux x86-64 CI Benchmark & Byte-Exact Archive Parity:**
   - **Native Linux x86-64 GitHub Actions Runner (`AMD EPYC 9V74`, 2 vCPU, `ubuntu-latest`, `40 ms` simulated RTT, `rounds=3`, `benchmarks/data/linux_x86_64_rtt40.json`):** Verified `benchmarks/repro.py` end-to-end on native Linux x86-64, matching macOS archive and wire sizes to the exact byte:
     - `llvm-libs 23.1.4 → 23.1.5`: FULL `43.26 MB` (`-0.46%`), Multi-Range SYNC **`7.65 MB`** (`-82.4%`, `6 reqs`, `3.15 s`, `200.3 MiB` RSS), Single-Range SYNC `7.62 MB` (`242 reqs`, `8.22 s`), DIFF **`3.86 MB`** (`-91.1%`, apply `0.81 s`).
     - `llvm-libs 23.1.3 → 23.1.5` (skip): Multi-Range SYNC **`8.77 MB`** (`-79.8%`, `7 reqs`, `2.87 s`, `202.9 MiB` RSS), DIFF **`4.12 MB`** (`-90.5%`, apply `0.80 s`).
     - `nodejs 26.8.1 → 26.8.2`: FULL `16.92 MB` (`-0.92%`), Multi-Range SYNC **`2.53 MB`** (`-85.2%`, `3 reqs`, `1.08 s`, `82.6 MiB` RSS), DIFF **`0.89 MB`** (`-94.8%`, apply `0.30 s`).
   - **Bidirectional `macOS arm64 ↔ Linux aarch64 musl` Round-Trip:** Packed and diffed `llvm-libs` (`ECX3`+`EHF1`+Per-Stripe), `cargo` (`OFS1` 2-Tier), Windows `node.exe` (PE32+), and `SmolLM2-135M` (BF16 `.safetensors`) on **macOS arm64** and verified/extracted/synced/applied on **Linux aarch64 static musl**, and vice versa (`nodejs`, `cargo`, `SmolLM2` packed on Linux → verified/extracted/synced/applied on macOS). Every cross-OS path produced **100% bit-identical SHA-256 outputs**, and cross-OS archive sizes matched **to the exact byte** (`cargo OFS1`: `7,974,757 B`; `SmolLM2`: `186,957,673 B`).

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

1. **Cold-cache NVMe timings & wider bare-metal server benchmarks** beyond the 2-vCPU Linux x86-64 CI runner (`benchmarks/data/linux_x86_64_rtt40.json`).
2. **Mach-O `__DATA_CONST` chained-fixup canonicalization** and deeper MSVC/PGO PE `.pdata`/`.xdata` unwind table canonicalization.
3. **Section-by-section streaming local indexing** during `sync` (hashing `.text`, `.rodata`, `.eh_frame` sequentially without holding the entire binary in RAM) to further reduce peak sync RSS.
4. **Streaming `canonpack mount <url>` (FUSE / EROFS)** exploiting `CPX5`'s byte-0 manifest and independent blocks for sub-second cold-start execution from remote archives.
5. **Hardlinks, `mtime`, and xattr metadata** for drop-in Linux package manager integration.

---

## 7. Reproducibility

All code, tests, committed `v0.1.0` golden compatibility fixtures (`tests/golden/`), one-command Arch/`desync` benchmark harness (`benchmarks/repro.py`), and raw JSON outputs (`benchmarks/data/`) are available at `https://github.com/caueguerra/canonpack`. Build, verify, and reproduce locally with:

```sh
cargo test --release --locked
python3 benchmarks/repro.py --bin ./target/release/canonpack --rtt-ms 40
```
