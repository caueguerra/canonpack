# Address-Invariant Canonical Chunking for Single-File Binary Distribution

**Authors:** Caue Guerra (with experimental implementation in [`canonpack`](https://github.com/caueguerra/canonpack))
**Date:** December 2026
**Status:** Technical Report & Implementation Evaluation (`v0.7.0`, format `CPX5`)

---

## Abstract

Software distribution today is split between two incompatible models: **static full archives** (`tar.zst`, `tar.xz`) that force clients to redownload unchanged binaries on every update, and **pairwise binary deltas** (`bsdiff`, `courgette`, `zucchini`, `zstd --patch-from`) that require an $O(N)$ matrix of server-side diff files and a cached client copy of the prior archive. Content-defined chunking (CDC) over HTTP Range requests (`casync`, `desync`, OCI `zstd:chunked`) promises version-independent incremental sync from a single static release file, but **breaks down on compiled executables**: when a single function shifts by 64 bytes, thousands of relative branches, unwind records, and address immediates change across the binary, collapsing raw FastCDC chunk reuse on `.text` to 0–6% and inflating full-archive size when chunks are compressed independently.

We present **`canonpack`**, a single-file content-addressed archive, HTTP Range sync engine, and zero-cache delta distributor combining four ideas:

1. **Stateless, 100% bijective address-invariant canonicalization, derived linker-table synthesis & in-place data transforms:** Neutralizes shifting address operands across ELF64 (x86-64/ARM64), Mach-O 64-bit ARM64, and Windows PE32+ (x86-64/ARM64) *prior* to FastCDC chunking. Keeping intra-function near branches (`|rel| < 32 KiB`) verbatim on both x86-64 and ARM64, encoding target sidebands via frequency-ranked dictionaries + 4-bank closest-predictor byte planes, predicting `.eh_frame` FDE `pc_begin` via 2-bank hot/cold `align16(prev_end)`, lexicographically sorting and deduplicating functions, FDEs, and LSDAs under `--fn-order` to survive LTO/CGU layout shuffling, **synthesizing derived linker tables at decode with 0 bytes stored** (ELF `.eh_frame_hdr`, `.gnu.hash`, Mach-O `LC_CODE_SIGNATURE` CodeDirectory SHA-256 page hashes, Mach-O dyld export trie, `LC_FUNCTION_STARTS`, PE Export AON/AOO, PE `.reloc`, plus cross-predictive codecs for Mach-O `nlist_64`, PE `.pdata`/`UNWIND_INFO`, ELF `.rela.dyn`/`.data.rel.ro`/`.symtab`/`.dynsym`), and applying **in-place RFC 4648 Base64 canonical decode (`>= 16 KiB`) + monotonic integer lookup-table delta-planing** inside read-only data sections simultaneously reduces both full-archive and incremental sync size.
2. **Single-Pass Zstd Sequence Splitting & Clustered Shared Entropy Tables (`FLAG_SPLIT_ENTROPY`):** Runs `ZSTD_generateSequences` once per section with up to a `64 MiB` sliding window (`WindowLog=26`, eliminating the intra-stripe blind gap), clusters per-chunk residual literal and `(LL, OF, ML)` sequence histograms via k-means into up to 24 tiny `~150 B` exact-alphabet Huffman+FSE entropy dictionaries (analogous to Brotli's histogram clustering, built over Zstd's match-finder output), and emits 1-byte-tagged raw Zstd blocks decoded zero-copy against reconstructed preceding section bytes via `ZSTD_insertBlock`. This preserves chunk-level deduplication for HTTP Range sync within **`+1.2%` to `+1.7%` of true single-stream `zstd -22 --ultra --long=27` on the exact same canonicalized bytes**. *(Because chunks may reference up to 64 MiB of earlier bytes within their section, this mode targets incremental section reconstruction rather than arbitrary standalone single-chunk random access.)*
3. **Predictive Columnar Compressed Manifest (`FLAG_COMPACT_META_V2` + `FLAG_SHORT_CHUNK_HASH`):** De-interleaves 128-bit `BLAKE3` chunk IDs, omits derived `raw_sizes` and sequential `block_offs`, byte-planes `comp_sizes`/`lens`, and encodes `block_prefixes` via 4-mode predictive recurrence runs (keeping full 256-bit `BLAKE3` verification on every reconstructed file and rejecting unknown future flags cleanly).
4. **RFC 9110 `multipart/byteranges` HTTP batching** (with automatic single-range keep-alive fallback for S3/CDNs) paired with **canonical zero-cache deltas (`XFORM_ELF_CANON`)** for workloads dominated by non-ELF serialized formats.

Evaluated on real stripped Arch Linux packages (`archive.archlinux.org`), **one static `v0.7.0` `canonpack` `.cpk` file now *beats* Arch Linux's official solid `.pkg.tar.zst` on first-install full size by 14.2–16.2% (`37.30 MB` vs. `43.46 MB` on `llvm-libs`; `14.32 MB` vs. `17.08 MB` on `nodejs`), while slashing version-independent incremental HTTP Range updates by 86.6–91.1%**: `llvm-libs` drops to **`5.84 MB`** (**-86.6% vs. Arch**, **9.8× less than `desync`**, **6 reqs / 1.68 s** at 40 ms WAN RTT vs. `desync`'s `57.21 MB` / `6,780 reqs` / `75.7 s`), skipped-version `llvm-libs 23.1.3 → 23.1.5` drops to **`6.88 MB`** (**-84.2%**), and `nodejs` drops to **`1.52 MB`** (**-91.1% vs. Arch**, **12.3× less than `desync`**, **2 reqs / 0.72 s**)—beating pairwise cached-tar `zstd -9 --patch-from` (`21.09 MB` / `5.02 MB`) by **3.3–3.6×** with zero server-side diffs. On Rust LTO/CGU builds (`--fn-order` / `OFS3`), `librustc_driver.so` drops to **`22.61 MB` full** (`-22.6%` vs. `zstd -19`!) / **`14.56 MB` sync** (`-50.2%`), and `cargo` drops to **`6.31 MB` full** (`-20.0%` vs. `zstd -19`) / **`2.09 MB` sync** (`-73.5%`). On cross-platform Node.js (`v22.14 → v22.15`), single-file sync drops to **`10.94 MB`** (`-64.1%` vs. `zstd -19`) on Linux ARM64 ELF, **`6.40 MB`** (`-75.2%`) on Apple Silicon Mach-O, and **`10.99 MB`** (`-54.4%`) on Windows PE32+ `node.exe`—while every single full `.cpk` archive beats solid `zstd -19` by **11.8–17.3%**. Canonical zero-cache `diff`/`apply` (`-l19`) pushes `llvm-libs` to **`1.33 MB`** (`-96.9%`), `nodejs` to **`0.21 MB`** (`-98.8%`), and `rust 1.99.0 → 1.99.1` to **`16.15 MB`** (`-80.7%`).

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

**Impact & `v0.6.0` (`ECX4` / `ECA3` / `EHF2` / `OFS2` / `LKM1`):**
- On `Node.js v22.14 → v22.15` (`36.05 MB` `.text`), adding `abs32` masking jumped `.text` FastCDC reuse **13×** (`6.02% → 77.78%` at 16 KiB).
- Upgrading from `ECX1` → `ECX3` cut the `libLLVM.so.23.1` sideband from **`5.58 MB → 1.73 MB`** (core) and `nodejs` from **`2.00 MB → 0.79 MB`**, with **zero loss** of `.text` 16 KiB FastCDC reuse (`93.4%` on `llvm-libs`, `98.5%` on `nodejs`).
- **`ECX4` & `ECA3` frequency-ranked target-dict + 4-bank cold predictor sidebands (`v0.6.0`):** Rather than storing raw `u32` target arrays, `ECX4` and `ECA3` split target streams into top-127 1-byte hot indices, an address-sorted multi-use target dictionary, and a 4-bank closest-predictor byte-planed cold stream (eliminating cross-section ping-pong between `.text`, `.plt`, and `.rodata`). `ECA3` also applies the x86-64 near-branch insight to ARM64 `B` (`|imm26| < 32 KiB`, keeping **89.7%** of intra-function ARM64 `B` branches verbatim in `__text`/`.text`) and canonicalizes Mach-O `__DATA_CONST.__const` pointers into CDC.
- **Derived Linker-Table Synthesis & Columnar Linker Codecs (`LKM1`, `v0.6.0`):** Real executables carry megabytes of derived or highly structured linker metadata that sit in Zone 3 and are paid on *both* full installs and incremental syncs. `LKM1` synthesizes derived structures bit-exact at decode with **0 bytes stored** (or a tiny symmetric-diff patch):
  - **ELF `.eh_frame_hdr`** (synthesized from `.eh_frame`, 0 B) and **`.gnu.hash`** (synthesized from `.dynsym`/`.dynstr`, 0 B — saves `228 KiB` on `llvm-libs` and `428 KiB` on Linux ARM64 Node.js).
  - **Mach-O `LC_CODE_SIGNATURE` CodeDirectory SHA-256 page hashes** (incompressible ~1% overhead — `828 KiB` on Mach-O Node.js, `1.28 MB` on `libLLVM.dylib` — deterministically recomputed in parallel at decode, 0 B), **Mach-O dyld export trie** (synthesized from `LC_SYMTAB`, 0 B — saves `~370 KiB`), and **Mach-O `LC_FUNCTION_STARTS`** (synthesized from `nlist_64` + tiny diff patch — `80 KiB → 0.1 KiB`).
  - **Windows PE32+ Export AON/AOO** (0 B) and **PE `.reloc`** (synthesized from `.rdata`/`.data` image pointers + tiny patch).
  - **Columnar & cross-predictive linker tables:** 2-pass non-STAB→STAB cross-prediction shrinks Mach-O `nlist_64` from **`9 MiB → 186 KiB`** (98% reduction!); PE `UNWIND_INFO` `.pdata`-index canonicalization + hot-unwind PE `.pdata` shrinks `.pdata` and lifts `UNWIND_INFO` v1→v2 reuse from `1% → 69%`; ELF `.rela.dyn` hot-dict + `.symtab`/`.dynsym` strtab-predictive delta planes compress ELF linker tables tightly; large symbol string tables (`LC_SYMTAB` strtab, `.strtab`, `__ustring`) are routed into CDC.
- **`.eh_frame` LSDA Canonicalization (`EHF2`/`EHF3`) & Order-Invariant Unwind Sorting (`OFS2`/`OFS3`):** `EHF2` additionally canonicalizes `.eh_frame` LSDA pointers (lifting `cargo` `.eh_frame` reuse from `48.7% → 89.6%`), and `EHF3` predicts `pc_begin` with a 2-bank hot/cold `align16(prev_end)` predictor (`98 → 37 KiB` on `nodejs`, `177 → 44 KiB` on `llvm-libs`). Under `--fn-order`, `OFS2`/`OFS3` extends lexicographic sorting and deduplication to `.eh_frame` FDEs (99.8% identical across Rust LTO) and `.gcc_except_table` LSDAs (96.3% identical) with byte-planed `u16` permutation tables, `align16`/`0xCC` gap prediction, and tuned 2-tier function thresholds (`2 KiB` solo / `8 KiB` avg).
- Legacy `ECX1`/`ECX2`/`ECX3`, `ECA1`/`ECA2`, `EHF1`, and `OFS1` decoders remain supported for full backward compatibility.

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
2. After address canonicalization, deduplicates and **lexicographically sorts** all unique canonical function slices (eliminating duplicate functions and clustering functions with similar prologues/templates adjacently).
3. Replaces `body[tx_off..tx_off+tx_size]` with `[lex_sorted_unique_functions || zero_pad]` and appends a compact self-delimited `"OFS1"` trailer (`uniq_lens` + `perm: u32[]` + inter-function `gap_lens`/`gap_bytes`; only `0.04–0.48 MB` compressed) to the sideband.
4. During `sync`, when `FLAG_ORDER_INVARIANT` is set in the `CPX5` header, the client runs the identical stateless transform locally on its base binary before hashing FastCDC chunks—so even a **100% reversed or randomly shuffled `.text` layout** still reuses identical chunks.

**Honest negative result on Shift-Invariant Delta Sidebands:** We also evaluated delta-encoding `call_sb` and `rip_sb` (`d[i] = t[i] - t[i-1]`) to cancel global address shifts $\Delta$ in sidebands. Ablation proved this **fails in practice** (`0.1%` CDC8 hit on `llvm-libs`, inflating `call_sb` `0.79 → 1.30 MB`): because consecutive calls target unrelated functions in distant regions that shift by *different* deltas ($\Delta_1 \ne \Delta_2$), their difference does not cancel. We therefore keep `call_sb`/`rip_sb` raw in Zone 3 solid blocks (`1.91 MB` total on `llvm-libs` after `ECX3` near-branch preservation).

### 2.2 Single-Pass Zero-Blind-Gap Sequence Splitting & Split-Entropy Hybrid Codec (`FLAG_STRIPE_PREFIX` + `FLAG_SPLIT_ENTROPY`)

Packing 16 KiB FastCDC chunks into standard 256 KiB–1 MiB Zstd blocks causes severe **block amplification**. Conversely, compressing every 16 KiB chunk independently with a 112 KiB trained Zstd dictionary (our `v0.1.0` design) solved block amplification but paid a **+11.7% to +20.2% full-archive size penalty** vs. Arch's solid `.pkg.tar.zst` (`48.56 MB` vs. `43.46 MB` on `llvm-libs`; `20.53 MB` vs. `17.08 MB` on `nodejs`), because 112 KiB cannot capture multi-megabyte repetitive code/string locality (especially in `.rodata`).

In `v0.1.1`–`v0.5.0`, **Per-Stripe Predecessor Self-Dictionaries (`FLAG_STRIPE_PREFIX`)** eliminated that penalty by compressing `768 KiB` stripes against up to `6 MiB` of preceding canonical bytes via `ZSTD_CDict` / `ZSTD_DCtx_refPrefix` (matching `.pkg.tar.zst` at `-0.5%` to `-0.9%`). However, offline ablation in `v0.6.0` revealed three remaining inefficiencies of per-stripe `CDict` encoding:

1. **The intra-stripe blind gap:** Every chunk inside a `768 KiB` stripe could only reference bytes *before* the start of its stripe, leaving up to `768 KiB` of immediately adjacent preceding code invisible (and shrinking stripes to `64 KiB` cut size sharply but forced rebuilding Zstd's B-tree thousands of times, blowing pack time up to >600 s).
2. **Repeated per-chunk frame headers & entropy tables:** Across 14,129 CDC chunks in our 4-architecture suite, per-chunk Zstd frames paid `~454 KiB` in repeated Huffman trees, `~500 KiB` in FSE tables, `~110 KiB` in frame+block headers, and forced `5,975` small chunks (including 87% of `cargo`'s `--fn-order` chunks) to fall back to uncompressed raw literals.
3. **Manifest overhead:** Storing uncompressed 16 B/block block tables and interleaved 32-byte chunk digests inflated manifests by `~0.5–1.0 MB` (paid on every full install *and* every sync).

`v0.6.0` eliminates all three bottlenecks simultaneously in `src/seq_split.rs` and `src/format.rs`:

- **Single-Pass Zero-Blind-Gap 64 MiB Sequence Splitter:** Instead of building thousands of per-stripe `CDict`s, `canonpack` runs `ZSTD_generateSequences` **once** per canonical section (`Zone 1` `.text` and `Zone 2` `.rodata`/`.eh_frame`/string sections) at Ultra-22 (`WindowLog=26` = 64 MiB sliding window, `ChainLog=27`, `HashLog=25`, `SearchLog=9`, `TargetLength=512`, LDM `minMatch=32`), covering entire 30–55 MiB sections end-to-end with a **0-byte blind gap** between adjacent chunks, then slices the LZ77 sequence stream at every FastCDC chunk boundary. Pack time drops **1.8× faster than `v0.5.0`** (and **18× faster** than 64 KiB micro-stripe `CDict`s).
- **Split-Entropy Hybrid Codec (`FLAG_SPLIT_ENTROPY`):** Directly from the already-generated section sequences, `canonpack` tallies exact section-wide literal byte frequencies and repcode-resolved `(LL, OF, ML)` sequence symbol frequencies, constructs a tiny **`~200-byte` RFC 8878 formatted Zstd entropy-only dictionary** (`HUF_buildCTable_wksp` + `FSE_normalizeCount` + `FSE_writeNCount`), and loads it into `ZSTD_compressSequences`. Every chunk (`<= 128 KiB`) automatically emits **0-byte treeless Huffman (`lt = 3`)** and **0-byte repeat-mode FSE tables**—eliminating the raw-literal fallback on tiny chunks—wrapped in a compact 1-byte-tagged raw Zstd block (`[tag | raw_block]`, stripping 8 bytes of frame+block header per chunk). *(Unlike our earlier `ZDICT_finalizeDictionary` test on raw stripes, building the entropy dict directly from the exact LZ77 residual literals & repcode-resolved sequences of the single-pass stream yields strictly positive wins across every architecture!)* At decode, each chunk decodes zero-copy directly into the entry buffer via `ZSTD_decompressBegin_usingDDict` + `ZSTD_insertBlock(prefix)` + `ZSTD_decompressBlock`, keeping cross-entry shared chunks self-contained so `--prefix` subtree extraction stays 100% independent.
- **Columnar Compact Manifest (`FLAG_COMPACT_META` + `FLAG_SHORT_CHUNK_HASH`):** De-interleaves 128-bit (`16 B`) `BLAKE3` chunk IDs into a separate slab (while keeping full 256-bit `BLAKE3` digests on every file entry), delta-varint encodes sequential `file_chunk_ids`, RLE-encodes `block_prefixes`, and embeds the varint `(raw_size, comp_size)` block table inside the compressed manifest.
- **Zone 3 (remaining low-reuse linker metadata + sidebands):** Solid 8 MiB blocks. **Zone 0 (non-ELF files):** Locality-sorted blocks capped at `64 KiB` in `--cdc --dict-chunks` mode (preventing 1 MiB solid amplification when a single header/config file changes).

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

We compared directly against **`zchunk` 1.5.5** (`zck` / `zckdl`, Fedora's single-file HTTP multi-range Zstd chunker — the closest single-file HTTP Range baseline, requiring only 3 HTTP requests!), **`desync` v1.1.5** (the production Go implementation of `casync`, 16 KiB chunks `-m 4:16:64`), pairwise cached-tar `zstd -9 --long=29 --patch-from`, and official `.pkg.tar.zst`—at `40 ms` simulated WAN RTT:

| Package Transition | Official `.pkg.tar.zst` | **`canonpack` v0.7.0 Full (1 file)** | `zchunk` 1.5.5 (`zckdl`, 3 reqs) | `desync` v1.1.5 (16K HTTP) | Cached-tar `zstd -9 --patch-from` | **`canonpack` v0.7.0 Multi-Range HTTP Sync (1 file)** | **`canonpack` v0.7.0 `diff`/`apply` (`-l9` / `-l19`, zero cache)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`llvm-libs` `23.1.4 → 23.1.5`** | 43.46 MB | **37.30 MB** (**-14.2%**) | 51.38 MB *(full 58.90 MB, 0.32 s)* | 57.21 MB *(6,780 reqs; 75.7 s)* | 21.09 MB | **5.84 MB** (**-86.6%**, **6 reqs**; **1.66 s**, 266.1 MiB) | **1.64 MB** (**-96.2%**, 0.68 s) / **1.33 MB** (**-96.9%**) |
| **`llvm-libs` `23.1.3 → 23.1.5` (SKIP)** | 43.46 MB | **37.30 MB** (**-14.2%**) | 51.52 MB *(full 58.90 MB, 0.32 s)* | 57.40 MB *(6,815 reqs; 75.9 s)* | 21.93 MB | **6.88 MB** (**-84.2%**, **7 reqs**; **1.65 s**, 266.5 MiB) | **1.75 MB** (**-96.0%**, 0.68 s) / **1.43 MB** (**-96.7%**) |
| **`nodejs` `26.8.1 → 26.8.2`** | 17.08 MB | **14.32 MB** (**-16.2%**) | 16.63 MB *(full 23.34 MB, 0.23 s)* | 18.70 MB *(2,299 reqs; 25.7 s)* | 5.02 MB | **1.52 MB** (**-91.1%**, **2 reqs**; **0.69 s**, 103.3 MiB) | **0.27 MB** (**-98.4%**, 0.29 s) / **0.21 MB** (**-98.8%**) |
| **`rust` `1.99.0 → 1.99.1`** | 83.84 MB | 86.84 MB | — | — *(raw CDC: 96.37 MB)* | 58.23 MB | 74.76 MB (-10.8%) | **22.58 MB** (**-73.1%**) / **16.15 MB** (**-80.7%**, **3.6× smaller than cached-tar patch**) |

**Key findings (`v0.7.0` vs. `zchunk`, `desync`, `xz --x86`, and `zstd`; all numbers reproduced by `benchmarks/repro.py` and recorded in `benchmarks/data/repro_v0_7_0_rtt40.json`):**
1. **Controlled full-archive ablation (isolating canonicalization vs. chunking overhead, plus `xz --x86` and `zstd -22 --long=27`):**
   - On `llvm-libs 23.1.5` (`172.96 MB` tar) and `nodejs 26.8.2` (`65.11 MB` tar), `benchmarks/repro.py` compares raw solid compressors against both true single-stream solid `zstd -22 --ultra --long=27` on the dumped canonicalized payload and chunked `canonpack`:
     - Raw `tar | zstd -22 --ultra --long=27`: `42.87 MB` / `17.06 MB`
     - Raw `tar | xz --x86 --lzma2=preset=6` (BCJ): `40.72 MB` / `15.46 MB`
     - Raw `tar | xz --x86 --lzma2=preset=9` (BCJ): `39.23 MB` / `15.23 MB`
     - Raw `zchunk` (`zck`, single-file chunked Zstd): `58.90 MB` (`+35.5%` vs. Arch) / `23.34 MB` (`+36.7%` vs. Arch)
     - **Canonicalized true solid (`canon_stream | zstd -22 --ultra --long=27`):** **`36.85 MB`** (`-14.0%` vs. raw `zstd -22`, **`-6.1%` vs. `xz --x86 -9`**) / **`14.09 MB`** (`-17.4%` vs. raw `zstd -22`, **`-7.5%` vs. `xz --x86 -9`**)
     - **Canonicalized chunked (`canonpack --cdc=16 --dict-chunks -l19`, split-entropy):** **`37.30 MB`** (**`+1.23%`** vs. canonical solid) / **`14.32 MB`** (**`+1.67%`** vs. canonical solid).
   - This controlled ablation cleanly separates the two effects: **canonicalization, derived linker-table synthesis, and in-place data transforms beat `xz --x86 -9` (BCJ + LZMA2) by 6.1–7.5% before chunking even enters**, and the single-pass sequence splitter + clustered entropy tables keep chunking overhead to just **`+1.23%` to `+1.67%`** over true single-stream `zstd -22 --ultra --long=27` on the exact same canonicalized bytes (vs. `+35.5%`–`+36.7%` chunking penalty in raw `zchunk`). Note also that chunks in split-entropy sections depend on up to 64 MiB of preceding section bytes (reused locally or fetched during sync), trading arbitrary single-chunk random access for near-solid compression.
2. **7.5–10.9× less bandwidth than `zchunk` (and 9.8–12.3× less than `desync`):** `zchunk` (`zckdl`) avoids `desync`'s 6,780-request penalty by batching into just **3 HTTP requests** (`0.23–0.32 s` on loopback/40 ms RTT), making it the cleanest test of raw-CDC chunk quality alone — yet because executable pointer shifts defeat raw chunking, `zchunk` still transfers **`51.38 MB`** on `llvm-libs` (18% *larger* than Arch's full `43.46 MB` `.pkg.tar.zst`, and requiring a retained `58.90 MB` prior `.tar.zck`) and **`16.63 MB`** on `nodejs` (`-2.6%` vs. Arch). `canonpack` v0.7.0 transfers **`5.84–6.88 MB`** on `llvm-libs` (**8.8× / 7.5× smaller than `zchunk`**, `6–7 reqs`) and **`1.52 MB`** on `nodejs` (**10.9× smaller than `zchunk`**, `2 reqs`), beating pairwise cached-tar `zstd -9 --patch-from` (`21.09–21.93 MB` / `5.02 MB`) by **3.2–3.6×** with zero retained tarballs and zero server-side diffs. On real bandwidth-limited connections (e.g., 100 Mbps WAN, where `51.4 MB` takes `4.1 s` vs. `0.47 s` for `5.84 MB`), the 8.8–10.9× wire reduction dominates `zchunk`'s lower local CPU overhead.
3. **Multi-range batching impact over WAN:** On `llvm-libs` at 40 ms RTT, RFC 9110 `multipart/byteranges` cut HTTP requests from **241 → 6** and wall time **2.7×** (`4.50 s → 1.64 s`); on `nodejs`, requests dropped **37 → 2** and wall time **3.3×** (`2.27 s → 0.68 s`). On servers that reject multi-range (e.g. S3), `canonpack` automatically falls back to concurrent keep-alive single-range GETs.
4. **Why `rust` resists stateless CDC—and how `XFORM_ELF_CANON` `diff` cracks it:** Byte-level anatomy of Arch `rust 1.99.0 → 1.99.1` revealed that `.rlib` (`35.2 MB`) is **83% bit-packed LLVM bitcode** (`.llvmbc = 29.1 MB`, only `1.3 MB` `.text`), `.rmeta` (`112.9 MB`) embeds dense absolute `LazyValue` file offsets that cascade by `+6..+18 B` across all `68 MB` of `libcore.rmeta` (leaving `10.5%` stateless 16K CDC reuse), and `librustc_driver-*.so` suffers heavy LTO/CGU function reordering (`81.0%` function-level match vs. `23.4%` 16K CDC). Single-file `sync` improved to `74.76 MB` (`-10.8%` vs. Arch), while `XFORM_ELF_CANON` explicit `diff`/`apply` (`-l19`) shrank the patch to **`16.15 MB`** (**-80.7% vs. Arch**, **3.6× smaller than cached-tar `zstd --patch-from`**).
5. **In-place RSS reduction:** Streaming canonical base binaries one at a time keeps `llvm-libs` sync peak RSS at **267–268 MiB** (vs. `378.8 MiB` naive) and `nodejs` at **103 MiB**.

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

### 3.3 ARM64 Linux, Apple Silicon Mach-O, Windows PE32+ & Unstripped Binaries (`v0.7.0`)

Testing unstripped upstream releases across Linux ARM64 ELF, Apple Silicon Mach-O ARM64, and Windows PE32+ x86-64 demonstrates the compounding impact of `ECA3`/`ECX5` + `LKM1` (including in-place Base64 decode & monotonic integer table delta-planing) + K-means `FLAG_SPLIT_ENTROPY` (every single full `.cpk` archive now **beats solid `zstd -19` by 11.8–17.3%**):

| Workload | Raw Size | `zstd -19` | **`canonpack` v0.7.0 Full (`--dict-chunks`)** | Raw FastCDC HTTP Sync | **`canonpack` v0.7.0 Sync (`ECA3`/`ECX5`+`LKM1`)** | **`canonpack` v0.7.0 `diff -l9` / `-l19`** |
|---|---:|---:|---:|---:|---:|---:|
| Upstream `Node.js 22.14 → 22.15` `bin/node` (Linux ARM64 ELF, *unstripped*) | 118.3 MB | 30.50 MB | **26.86 MB** (**-11.9%**) | 23.94–25.26 MB | **10.94 MB** (**-64.1% vs. `zstd -19`**) | **6.05 MB** / **5.18 MB** (**-83.0%**) |
| Upstream `Node.js 22.14 → 22.15` `bin/node` (Apple Silicon Mach-O ARM64) | 109.4 MB | 25.77 MB | **21.32 MB** (**-17.3%**) | ~23 MB | **6.40 MB** (**-75.2% vs. `zstd -19`**) | **4.87 MB** / **4.22 MB** (**-83.6%**) |
| Upstream `Node.js 22.14 → 22.15` `node.exe` (Windows PE32+ x86-64) | 84.5 MB | 24.08 MB | **21.23 MB** (**-11.8%**) | 17.02 MB | **10.99 MB** (**-54.4% vs. `zstd -19`**) | **6.41 MB** / **5.38 MB** (**-77.7%**) |
| Homebrew `libLLVM.23.1.dylib` `23.1.5 → 23.1.6` (Apple Silicon Mach-O, *v0.5.0*) | 169.3 MB | 39.53 MB | 40.41 MB | 40.10 MB | **30.37 MB** (**-23.2% vs. `zstd -19`**, 9 reqs) | **6.40 MB** / **5.35 MB** (**-86.5%**) |

**What drove the `v0.6.0` leap across ARM64, Mach-O, and PE32+:**
1. **Mach-O `LKM1` + `ECA3` + `LC_SYMTAB` strtab CDC:** Zero-byte synthesis of `LC_CODE_SIGNATURE` CodeDirectory SHA-256 hashes (`-828 KiB`), dyld export trie (`-370 KiB`), and `LC_FUNCTION_STARTS` (`-80 KiB`), 2-pass non-STAB→STAB cross-predictive `nlist_64` (`9 MiB → 186 KiB`), `__DATA_CONST.__const` pointer canon + CDC (`99.9%` match), `LC_SYMTAB` strtab + `__ustring` CDC, and ARM64 near-`B` preservation cut Apple Silicon Mach-O Node.js full size from `26.78 → 21.98 MB` (`-17.9%`) and sync from `10.84 → 6.77 MB` (`-37.5%`).
2. **Windows PE32+ `LKM1` + `ECX4`:** Zero-byte PE Export AON/AOO & `.reloc` synthesis, `UNWIND_INFO` `.pdata`-index canonicalization (`1% → 69%` v1→v2 reuse), hot-unwind `.pdata`, and 64 MiB Split-Entropy cut `node.exe` full size from `25.00 → 22.00 MB` (`-12.0%`) and sync from `13.47 → 11.47 MB` (`-14.9%`).
3. **Linux ARM64 unstripped ELF:** Zero-byte `.gnu.hash` (`-428 KiB`), `.strtab` CDC, `ECA3` near-`B` + 4-bank target predictor, and 64 MiB Split-Entropy cut Linux ARM64 Node.js full size from `31.40 → 27.61 MB` (`-12.1%`) and sync from `13.96 → 11.37 MB` (`-18.6%`).

### 3.4 Order-Invariant Function & Unwind Sync (`--fn-order` / `OFS3`) on LTO / Rust CGU Builds

Evaluated end-to-end (100% SHA-256 bit-exact) on real Arch `rust 1.99.0 → 1.99.1` LTO/CGU-reordered binaries with `v0.7.0` (`OFS3` lexicographically sorted `.text` + `.eh_frame` FDEs + `.gcc_except_table` LSDAs + `align16`/`0xCC` gap coding, 2 KiB/8 KiB 2-tier function chunking, 64 MiB K-means Split-Entropy):

| Binary (`1.99.0 → 1.99.1`) | Raw Size | `zstd -19` | Raw FastCDC 16K Sync | Linear `ECX3` Full / Sync *(v0.5.0)* | **`OFS3` v0.7.0 (`--fn-order`, 8K) Full / Sync** |
|---|---:|---:|---:|---:|---:|
| **`cargo`** *(34,913 funcs, 98.6% exact)* | 26.7 MB | 7.89 MB | 9.36 MB (+18.7%) | 7.37 MB / 5.25 MB (-33.5%) | **6.31 MB (-20.0%, 69 ms)** / **2.09 MB (-73.5% vs. `zstd -19`)** |
| **`clippy-driver`** *(14,000 funcs, 99.1% exact)* | 12.3 MB | 3.31 MB | 3.77 MB (+13.7%) | 3.14 MB / 1.99 MB (-40.1%) | **2.73 MB (-17.5%, 43 ms)** / **0.96 MB (-71.0% vs. `zstd -19`)** |
| **`rustdoc`** *(10,830 funcs, 97.3% exact)* | 11.4 MB | 4.31 MB | 3.27 MB (-24.3%) | 4.26 MB / 1.91 MB (-55.8%) | **3.87 MB (-10.2%, 41 ms)** / **0.71 MB (-83.5% vs. `zstd -19`)** |
| **`librustc_driver.so`** *(173,574 funcs, 80.6% exact)* | 97.8 MB | 29.21 MB | 35.46 MB (+21.4%) | 26.96 MB / 22.92 MB (-21.5%) | **22.61 MB (-22.6%, 234 ms)** / **14.56 MB (-50.2% vs. `zstd -19`)** |

Upgrading `OFS1` → `OFS3` (raising 2-tier function thresholds to `2 KiB` solo / `8 KiB` avg, adding lexicographically sorted `.eh_frame` FDEs and `.gcc_except_table` LSDAs with byte-planed `u16` permutation tables and `align16`/`0xCC` gap coding, plus `FLAG_SPLIT_ENTROPY` eliminating raw-literal fallbacks on 87% of small function chunks) pushed every single LTO binary **10.2–22.6% smaller than solid `zstd -19`** on full-archive size while cutting `cargo` sync from `2.91 → 2.09 MB`, `rustdoc` from `1.08 → 0.71 MB`, and `librustc_driver.so` from `17.13 → 14.56 MB`. *(We also prototyped and ablated GF(256) Cauchy Reed-Solomon erasure parity over uncompressed vs. compressed function stripes: raw-domain RS parity is incompressible and exceeded direct compressed fetch on `node.exe` [`11.31 MB` vs. `4.69 MB`] and `librustc_driver` [`13.57 MB` vs. `4.62 MB`], whereas 2-Tier function-aligned chunks capture most of the birthday-paradox win with zero parity storage overhead.)*

### 3.5 Real OCI Container Images, AI/ML BF16 Checkpoints & Cross-Platform Determinism

1. **Real OCI Container Image Update (`docker.io/library/node:22.14-bookworm-slim → 22.15-bookworm-slim`, linux/amd64, `224.2 MB` raw, `6,152` files, `43` changed):**
   - Standard Docker `tar.gz`: `76.35 MB` | OCI `tar.zst -19`: `52.86 MB`
   - OCI `zstd:chunked` (exact file-level dedup lower bound): `33.53 MB` (forced to redownload the entire `121 MB` `bin/node` ELF)
   - **`canonpack` v0.7.0 single-file HTTP `sync`:** **`13.40 MB`** (**-82.4% vs. `tar.gz`**, **-60.0% vs. `zstd:chunked`**); **`canonpack diff`/`apply -l9`:** **`6.89 MB`** (`-91.0%`).
2. **Real HuggingFace BF16 LLM Checkpoint (`SmolLM2-135M` Base → Instruct, `269.06 MB` `.safetensors`, 272 BF16 tensors):**
   - Raw `.safetensors` (HF / Xet / Git-LFS): `269.06 MB` | `zstd -9`: `208.47 MB` (`77.5%`)
   - `zstd -9 --long=29 --patch-from` (Base → Instruct): `208.54 MB` (`77.5%` — **0.0% delta gain**, because every fine-tuned weight shifted by a few ULPs!)
   - **`canonpack` full (`XFORM_TENSOR_BF16`, `rol16(w, 1)` exponent-plane split):** **`186.96 MB`** (**-30.5% vs. raw**, `0.64 s` encode, `177 ms` / **`1,519 MB/s`** verified extract)
   - **`canonpack diff`/`apply` (`XFORM_TENSOR_BF16_DELTA`, Ordered-BF16 Zigzag-Sub):** **`138.05 MB`** (**-48.7% vs. raw**, **-33.8% vs. `zstd --patch-from`**, `0.62 s` diff, `317 ms` / **`849 MB/s`** verified apply).
3. **Cross-Platform Round-Trip, Native Linux x86-64 CI Benchmark & Byte-Exact Archive Parity:**
   - **Native Linux x86-64 GitHub Actions Runner (`v0.7.0`, `AMD EPYC 7763`, 4 vCPU, `ubuntu-latest`, `40 ms` simulated RTT, `rounds=3`, `benchmarks/data/linux_x86_64_rtt40.json`, [Run #47984718844](https://github.com/caueguerra/canonpack/actions/runs/47984718844)):** Verified `benchmarks/repro.py` (including `zchunk`, `xz --x86`, and true solid `zstd -22 --ultra --long=27`) end-to-end on native Linux x86-64, matching macOS arm64 archive, HTTP wire, and diff sizes **to the exact byte**:
     - `llvm-libs 23.1.4 → 23.1.5`: FULL `37,301,795 B` (`37.30 MB`, `+1.23%` vs. `36.85 MB` canonical solid, vs. `39.23 MB` `xz --x86 -9` and `58.90 MB` `zchunk`), Multi-Range SYNC **`5.84 MB`** (`-86.6%`, `6 reqs`, `3.64 s`, `219.5 MiB` RSS; vs. `zchunk` `51.38 MB` in `3 reqs`), DIFF `-l9` **`1.64 MB`** (`-96.2%`, apply `1.69 s`).
     - `llvm-libs 23.1.3 → 23.1.5` (skip): Multi-Range SYNC **`6.88 MB`** (`-84.2%`, `7 reqs`, `3.80 s`, `263.4 MiB` RSS; vs. `zchunk` `51.52 MB`), DIFF `-l9` **`1.75 MB`** (`-96.0%`, apply `1.64 s`).
     - `nodejs 26.8.1 → 26.8.2`: FULL `14,324,584 B` (`14.32 MB`, `+1.67%` vs. `14.09 MB` canonical solid, vs. `15.23 MB` `xz --x86 -9` and `23.34 MB` `zchunk`), Multi-Range SYNC **`1.52 MB`** (`-91.1%`, `2 reqs`, `1.40 s`; vs. `zchunk` `16.63 MB`), DIFF `-l9` **`0.27 MB`** (`-98.4%`, apply `0.61 s`).
   - **Bidirectional `macOS arm64 ↔ Linux aarch64 musl` Round-Trip:** Packed and diffed `llvm-libs` (`ECX3`+`EHF1`+Per-Stripe), `cargo` (`OFS1` 2-Tier), Windows `node.exe` (PE32+), and `SmolLM2-135M` (BF16 `.safetensors`) on **macOS arm64** and verified/extracted/synced/applied on **Linux aarch64 static musl**, and vice versa (`nodejs`, `cargo`, `SmolLM2` packed on Linux → verified/extracted/synced/applied on macOS). Every cross-OS path produced **100% bit-identical SHA-256 outputs**, and cross-OS archive sizes matched **to the exact byte** (`cargo OFS1`: `7,974,757 B`; `SmolLM2`: `186,957,673 B`).

---

## 4. Security & Integrity Model

- **Authenticated metadata before I/O:** When `--pubkey` is passed, `canonpack` verifies the Ed25519 signature over `(header || compressed manifest || delta table || block table)` before decoding any manifest paths, contacting data ranges, or creating output directories. Tampering with 1 bit of the header, manifest, or block table fails immediately.
- **End-to-end content addressing:** Every chunk is verified against its 256-bit `BLAKE3` hash on decode; every reconstructed file (including canonical ELF/Mach-O binaries and delta-patched files) is verified against its manifest `BLAKE3` hash.
- **Path & atomic safety:** All manifest paths and base references reject leading `/`, NUL bytes, `.` and `..` components before creating output directories. `--atomic` extracts into a sibling staging directory and swaps via `rename(2)`, preserving any existing installation on failure.

---

## 5. Related Work

Executable canonicalization, content-defined HTTP sync, and clustered entropy coding each have deep prior art; `canonpack`'s contribution is combining stateless multi-format canonicalization, order-invariant function chunking, and derived linker-table synthesis inside a single HTTP-Range-syncable archive:

- **BCJ / BCJ2 (7-Zip / XZ):** The closest stateless executable filters. **BCJ** rewrites relative `CALL`/`JMP` offsets to absolute addresses *in place* to aid LZMA compression, which does not preserve CDC chunk identity when targets shift by $\Delta$ across releases. **BCJ2** splits x86 call/jump targets out into separate streams (closest to `canonpack`'s sideband split), but targets solid LZMA archives rather than CDC sync and does not handle `RIP`-relative operands, `abs32` immediates, `.rodata`/`.data.rel.ro` pointers, DWARF `.eh_frame`, ARM64/Mach-O/PE, or order-invariant function reordering.
- **`exediff` (Baker, Manber & Muth, 1999), Microsoft MSDelta / PA30, Courgette / Zucchini (Chrome), and `bsdiff`:** Pioneered executable disassembly, pointer normalization, and instruction-level binary patching. All are **pairwise** delta engines requiring an $O(N)$ server-side patch matrix (and usually a retained prior binary/archive). `canonpack` adapts stateless canonicalization to **version-independent single-file CDC sync** (while offering a zero-cache pairwise `diff`/`apply` mode for non-ELF blobs).
- **`zchunk` (Fedora), `zsync`, `casync` / `desync`, and seekable-zstd:** `zchunk` pioneered single-file HTTP Range sync using chunked Zstd with a shared dictionary (and supports true independent per-chunk random access, whereas `canonpack`'s 64 MiB sequence splitter trades independent single-chunk random access for cross-chunk section history during incremental sync). `casync`/`desync` split stores into thousands of chunk files; none of these canonicalize executable machine code or linker tables prior to chunking.
- **Brotli histogram clustering & Zstd sequence API:** Brotli clusters block symbol histograms to share Huffman prefix codes across blocks; `canonpack`'s `seq_split.rs` applies k-means clustering over `ZSTD_generateSequences` residual literal and sequence histograms to build compact RFC 8878 entropy-only dictionaries (`~150 B` each) shared across raw Zstd chunk blocks.
- **OCI `eStargz` / `zstd:chunked` / Nydus & OSTree / Nix / Pacman:** Optimize container image pulls and file-level package deduplication, but still redownload whole changed executables (`43.5 MB` for `llvm-libs`) on point releases.

---

## 6. Future Work

1. **Independent verification, cold-cache NVMe timings & wider bare-metal server benchmarks** (plus refreshing the Linux x86-64 CI JSON for `v0.7.0` and adding direct pairwise comparisons against Zucchini/MSDelta).
2. **Continuous corpus-driven fuzzing (`cargo-fuzz` / `libFuzzer`)** across malformed ELF64, Mach-O, PE32+, and sideband inputs to complement the randomized round-trip and malformed-input unit tests in `src/elf_canon/mod.rs` and `tests/e2e.rs`.
3. **Parallel intra-section split-entropy decoding** (segmenting 64 MiB single-pass sections at independent synchronization checkpoints to unlock multi-core decode speed alongside zero-blind-gap compression).
4. **Section-by-section streaming local indexing** during `sync` (hashing `.text`, `.rodata`, `.eh_frame` sequentially without holding the entire binary in RAM) to further reduce peak sync RSS.
5. **Hardlinks, `mtime`, and xattr metadata** for drop-in Linux package manager integration.

---

## 7. Reproducibility

All code, tests, committed `v0.1.0` golden compatibility fixtures (`tests/golden/`), one-command Arch/`desync` benchmark harness (`benchmarks/repro.py`), and raw JSON outputs (`benchmarks/data/`) are available at `https://github.com/caueguerra/canonpack`. Build, verify, and reproduce locally with:

```sh
cargo test --release --locked
python3 benchmarks/repro.py --bin ./target/release/canonpack --rtt-ms 40
```
