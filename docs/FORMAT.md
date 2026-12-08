# `CPX5` Wire Format Specification (`canonpack` v0.7.0)

All multi-byte integers are **little-endian**. All cryptographic hashes are **256-bit `BLAKE3`**. All compressed sections use standard **Zstandard** (`zstd`).

---

## 1. Container Layout

A `CPX5` file places all metadata, embedded dictionaries, block offsets, and its optional Ed25519 signature contiguously at offset `0` so an HTTP client can read and authenticate the entire index in 1–2 Range requests:

```text
+------------------------------------------------------------------+  offset 0
| Header (64 bytes, fixed)                                         |
+------------------------------------------------------------------+  offset 64
| Compressed Manifest (man_comp bytes, zstd)                       |
+------------------------------------------------------------------+  offset 64 + man_comp
| Compressed Delta Table (dtab_comp bytes, zstd; 0 if n_deltas==0) |
+------------------------------------------------------------------+  offset btab_off
| Block Table (n_blocks * 16 bytes)                                |
+------------------------------------------------------------------+  offset btab_off + 16*n_blocks
| Ed25519 Signature Block (100 bytes; present iff FLAG_SIGNED)     |
+------------------------------------------------------------------+  offset data_off
| Block Payloads [0 .. n_blocks)                                   |
+------------------------------------------------------------------+
| Delta Payloads [0 .. n_deltas)                                   |
+------------------------------------------------------------------+  EOF
```

### 1.1 Fixed Header (64 bytes)

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| 0 | 4 | `[u8; 4]` | `magic` | ASCII `"CPX5"` (`0x43 0x50 0x58 0x35`) |
| 4 | 4 | `u32` | `version` | Must be `5` |
| 8 | 4 | `u32` | `flags` | Bitmask (see below) |
| 12 | 4 | `u32` | `cdc_avg_kb` | FastCDC target average chunk size in KiB (`0` if `FLAG_CDC` unset) |
| 16 | 4 | `u32` | `n_blocks` | Number of compressed blocks |
| 20 | 4 | `u32` | `n_deltas` | Number of chunked file-delta items (`0` unless `FLAG_DELTA` set) |
| 24 | 8 | `u64` | `man_raw` | Uncompressed manifest byte length |
| 32 | 8 | `u64` | `man_comp` | Compressed manifest byte length |
| 40 | 8 | `u64` | `dtab_raw` | Uncompressed delta table byte length |
| 48 | 8 | `u64` | `dtab_comp` | Compressed delta table byte length |
| 56 | 8 | `u64` | `btab_off` | Byte offset of Block Table (`64 + man_comp + dtab_comp`) |

**Flags (`u32`):**
- `bit 0 (0x01)` — `FLAG_DELTA`: archive is an explicit installed-tree delta (`diff`/`apply`).
- `bit 1 (0x02)` — `FLAG_CDC`: chunks were produced by normalized FastCDC (`cdc_avg_kb`).
- `bit 2 (0x04)` — `FLAG_SIGNED`: 100-byte `SIG1` Ed25519 signature block immediately follows Block Table.
- `bit 3 (0x08)` — `FLAG_ELF_CANON`: archive contains at least one `FILE_CANON_ELF` canonical binary entry.
- `bit 4 (0x10)` — `FLAG_DICTS`: manifest tail includes embedded Zstd dictionaries and per-block `dict_id` map.
- `bit 5 (0x20)` — `FLAG_STRIPE_PREFIX`: manifest tail includes `block_prefixes: BlockPrefixRef[n_blocks]` for zero-overhead Per-Stripe Predecessor Self-Dictionaries (`ZSTD_DCtx_refPrefix`).
- `bit 6 (0x40)` — `FLAG_ORDER_INVARIANT`: canonical `.text` (and in `OFS2`/`OFS3`, `.eh_frame` FDEs and `.gcc_except_table` LSDAs) were deduplicated and lexicographically sorted before chunking; `sync` applies the identical stateless transform to local base binaries when indexing chunks.
- `bit 7 (0x80)` — `FLAG_COMPACT_META`: columnar compressed manifest (de-interleaved chunk hash slab, delta-varint chunk IDs, RLE `block_prefixes`) with embedded varint `(raw_size, comp_size)` block table (eliminating the uncompressed `n_blocks * 16` external block table).
- `bit 8 (0x100)` — `FLAG_SHORT_CHUNK_HASH`: chunk digests in the compact manifest store the leading 128 bits (`16 B`) of `BLAKE3` instead of `32 B` (full-file `EntryBody` digests remain full 256-bit `BLAKE3`).
- `bit 9 (0x200)` — `FLAG_SPLIT_ENTROPY`: single-pass zero-blind-gap (`<= 64 MiB` window) section chunks tagged with a per-cluster `~150 B` exact-alphabet Huffman+FSE entropy dictionary (`dict_id > 0`) are stored as compact 1-byte-tagged raw Zstd blocks (`0x00` raw, `0x01` RLE, `0x02` compressed) decoded zero-copy with `ZSTD_decompressBegin_usingDDict` + `ZSTD_insertBlock` + `ZSTD_decompressBlock` (standard Zstd frames starting with `28 B5 2F FD` remain accepted as fallback).
- `bit 10 (0x400)` — `FLAG_COMPACT_META_V2`: extends `FLAG_COMPACT_META` by omitting derived `raw_sizes` and sequential `block_offs`, byte-planing `comp_sizes` and chunk `lens`, and encoding `block_prefixes` via 4-mode predictive recurrence runs (`0` = none, `1` = static stripe, `2` = growing window, `3` = sliding window).
- `bit 11 (0x800)` — `FLAG_MTIME`: opt-in modification timestamp (`mtime`) preservation (`--preserve-mtime`). Appends a delta-zigzag-varint stream of `(root_mtime, entry_mtimes[n_entries])` in signed Unix seconds to the manifest tail so `mtime`-sensitive caches (e.g., Go build caches, Make/Ninja trees) round-trip timestamps while default archives remain 100% deterministic.
- **Forward-compatibility rule:** Bits `12..31` are reserved. Decoders MUST reject any unrecognized bit in `flags` (and any unknown `xform` ID in manifests) with a clear upgrade error instead of silently misinterpreting layout or payload bytes.

---

## 2. Block Table & Ed25519 Signature Block

### 2.1 Block Table (`n_blocks * 16` bytes)
For each `i in 0..n_blocks`:
- `raw_size: u64` — exact uncompressed byte length of block `i`
- `comp_size: u64` — exact compressed byte length of block `i`

Block `i`'s file offset is `data_off + sum(comp_size[0..i])`, where `data_off = btab_off + 16 * n_blocks + (FLAG_SIGNED ? 100 : 0)`.

### 2.2 Signature Block (`SIG1`, 100 bytes when `FLAG_SIGNED` is set)
- `sig_magic: [u8; 4]` = `"SIG1"`
- `pubkey: [u8; 32]` — raw Ed25519 verifying key
- `signature: [u8; 64]` — Ed25519 signature over the 32-byte digest:
  ```text
  BLAKE3("CPX5-ED25519-V1\0" || header[0..64] || man_comp || dtab_comp || block_table)
  ```

---

## 3. Uncompressed Manifest Layout

Strings are length-prefixed UTF-8: `len: u32`, followed by `len` bytes. Relative paths MUST NOT be empty, start with `/`, contain NUL, or contain empty, `.`, or `..` path components.

```text
root_mode   : u32              # POSIX permission bits (& 07777) for root output dir
base_fp     : [u8; 32]         # Base-tree BLAKE3 fingerprint (all zeros if !FLAG_DELTA)
n_chunks    : u32
chunks      : ChunkMeta[n_chunks]
n_entries   : u32
entries     : ManifestEntry[n_entries]
[if FLAG_DICTS]:
  n_dicts     : u32
  dicts       : (len: u32, bytes: [u8; len])[n_dicts]
  n_blk_dicts : u32            # MUST equal n_blocks
  block_dicts : u8[n_blk_dicts]# 0 = no dict; 1..=n_dicts = index into dicts[id-1]
[if FLAG_STRIPE_PREFIX]:
  n_blk_prefs : u32            # MUST equal n_blocks
  block_prefs : BlockPrefixRef[n_blk_prefs]
                               # Each 16 B: (entry_idx: u32, pref_off: u64, pref_len: u32)
                               # entry_idx == 0xFFFFFFFF => no stripe prefix; otherwise
                               # slice [pref_off .. pref_off+pref_len) of entry `entry_idx`'s
                               # canonical body is attached via ZSTD_DCtx_refPrefix!
[if FLAG_MTIME]:
  root_mtime  : zigzag_varint  # Signed Unix epoch seconds for root output dir
  mtime_deltas: zigzag_varint[n_entries]
                               # Delta from previous timestamp (starting at root_mtime);
                               # reconstructed in order and applied bottom-up on extract/sync/apply
```

### 3.1 `ChunkMeta` (45 bytes)
- `blake3: [u8; 32]` — BLAKE3 digest of the **untransformed** chunk bytes (after inverse BCJ if `xform == 1`)
- `len: u32` — uncompressed chunk byte length
- `block_id: u32` — index into Block Table (`< n_blocks`)
- `block_off: u32` — byte offset within uncompressed block `block_id`
- `xform: u8` — `0 = XFORM_RAW`, `1 = XFORM_X86_BCJ` (7-Zip/XZ bijective E8/E9 filter), `2 = XFORM_ELF_CANON` (`FileChunkDelta` only: old & new ELF64/Mach-O/PE32+ binaries are canonicalized into `[canon_body || sideband]` before 8 MiB chunked prefix-delta; `apply` decodes body + sideband chunks and runs exact inverse `reconstruct_elf`), `3 = XFORM_TENSOR_BF16` (lossless BF16/FP16 exponent-plane split `rol16(w, 1)` -> `[exp || sign_mant]` for `.safetensors` weights), `4 = XFORM_TENSOR_BF16_DELTA` (`FileChunkDelta` only: Chunk 0 = JSON header prefix-delta, Chunks 1..N = 8 MiB Ordered-BF16 Zigzag-Subtraction `[hi || lo]` planes for `.safetensors` fine-tunes).

### 3.2 `ManifestEntry`
- `kind: u8` (`0 = FILE`, `1 = DIR`, `2 = SYMLINK`)
- `mode: u32` (POSIX permission bits `& 07777`)
- `rel: String` (validated relative path)
- Entry body by `kind`:
  - `DIR`: no extra fields.
  - `SYMLINK`: `target: String`.
  - `FILE`: `fkind: u8`, `size: u64`, `blake3: [u8; 32]`, followed by:
    - `0 (FILE_CHUNKS)`: `nc: u32`, `chunk_ids: u32[nc]`.
    - `1 (FILE_BASE_COPY)` *(only if `FLAG_DELTA`)*: `base_rel: String`.
    - `2 (FILE_CHUNK_DELTA)` *(only if `FLAG_DELTA`)*: `base_rel: String`, `base_size: u64`, `xform: u8`, `delta_id: u32`.
    - `3 (FILE_CANON_ELF)`: `nc: u32`, `chunk_ids: u32[nc]`, `sideband_size: u64`, `nsb: u32`, `sideband_chunk_ids: u32[nsb]`.

---

## 4. Delta Table (`FLAG_DELTA` only)

For each `d in 0..n_deltas`:
- `n_chunks: u32` — number of `<= 8 MiB` prefix-delta chunks
- `payload_len: u64` — total compressed payload bytes (`== sum(chunk_comp)`)
- `pairs: (chunk_raw: u32, chunk_comp: u32)[n_chunks]`

Each delta chunk `ci` is compressed with Zstd using the matching `8 MiB` slice of `base_rel` at offset `ci * 8 MiB` (clamped near EOF if `base_size` is smaller) via `ZSTD_CCtx_refPrefix` / `ZSTD_DCtx_refPrefix`. When `xform == XFORM_ELF_CANON (2)`, `base_rel` and the target file are canonicalized with `try_canonicalize_elf_owned` into `(canon_body, sideband)` (`ECX2` on x86-64, `ECA1` on ARM64); the first `ceil(size / 8 MiB)` delta chunks encode `canon_body` against `old.canon_body`, and the remaining delta chunks encode `sideband` against `old.sideband`. On `apply`, `reconstruct_elf(&mut body, &sideband)` restores the exact original binary before BLAKE3 verification.

---

## 5. Canonical Binary Sidebands (`FILE_CANON_ELF`)

Reconstructing a `FILE_CANON_ELF` entry assembles `body` from `chunk_ids` and `sideband` from `sideband_chunk_ids`, then applies the inverse transform selected by the first 4 bytes of `sideband`:

- **x86-64 ELF64 / PE32+ v5 (`sideband[0..4] == "ECX5"`, current default; legacy `"ECX4"`/`"ECX3"`/`"ECX2"` decoded):**
  - Extends `ECX4` by also encoding `far_jcc` with frequency-ranked hot-target dictionaries + 4-bank closest-predictor byte planes alongside `call`, `rip`, `far_jmp`, `abs32`, and `ptr64`.
- **x86-64 ELF64 v3 (`sideband[0..4] == "ECX3"`, legacy compatibility):**
  - 72-byte header: `magic[4] = "ECX3"`, `n_ckpts: u32` (`0` = serial decode; `>= 2` = instruction-aligned parallel decode checkpoints appended at tail), 5 × `u64` = `[tx_addr, tx_off, tx_size, ro_off, ro_size]`, 6 × `u32` = `[n_call, n_rip, n_far_jmp, n_far_jcc, n_abs, n_ptr]`
  - Intra-function `JMP`/`Jcc` (`|rel32| < 32 KiB`) stay verbatim in `.text` (0 sideband bytes); far/cold-split/tail-call `JMP`/`Jcc` (`|rel32| >= 32 KiB`, or literal sentinel `0x7FFF_FFFF`) are sentinel-masked in `.text` and stored as absolute targets `u32[n_far_jmp]` / `u32[n_far_jcc]`.
  - Followed by `call_targets: u32[n_call]`, `rip_targets: u32[n_rip]`, `far_jmp_targets: u32[n_far_jmp]`, `far_jcc_targets: u32[n_far_jcc]`, `abs32_origs: u32[n_abs]`, `ptr64_origs: u64[n_ptr]`, and optional `ckpts: [u32; 6][n_ckpts]` (`[pos, ic, irip, ijmp, ijcc, ia]` every 4 MiB of `.text` for lock-free multi-core reconstruction).
- **x86-64 ELF64 v2 (`sideband[0..4] == "ECX2"`, legacy compatibility):**
  - 72-byte header: `magic[4] = "ECX2"`, `flags: u32 = 0`, 5 × `u64` = `[tx_addr, tx_off, tx_size, ro_off, ro_size]`, 6 × `u32` = `[n_call, n_rip, n_jmp, n_jcc, n_abs, n_ptr]`
  - Followed by `call_targets`, `rip_targets`, zigzag byte-planed `jmp_rel`/`jcc_rel`, `abs32`, `ptr64`.
- **Optional Order-Invariant Function / Unwind Stream Trailer (`"OFS3"` / legacy `"OFS2"`/`"OFS1"`, when `FLAG_ORDER_INVARIANT` is set):**
  - Extracts all non-overlapping `[start, end)` function spans from ELF64 `.eh_frame` FDEs or Windows PE32+ `.pdata`, deduplicates and lexicographically sorts them, replaces `body[tx_off..tx_off+tx_size]` with `[lex_sorted_unique_functions || zero_pad]`, applies lexicographic sorting and deduplication to `.eh_frame` FDEs and `.gcc_except_table` LSDAs with byte-planed `u16` permutation tables (`OFS2`), and (`OFS3`) predicts `.text` inter-function gaps via `align16` + 1-bit `0xCC` fast-fill bitmap.
  - On `reconstruct_elf`, `"OFS3"`/`"OFS2"`/`"OFS1"` is peeled and inverted first, followed by `"EHF3"`/`"EHF2"`/`"EHF1"`, `"LKM1"`, and core `ECX*`/`ECA*`.
- **Optional Linker-Metadata Synthesis & Columnar Table Trailer (`"LKM1"`):**
  - Zero-byte bit-exact decode synthesis for derived linker structures: ELF `.eh_frame_hdr` and `.gnu.hash`, Mach-O `LC_CODE_SIGNATURE` CodeDirectory SHA-256 hashes, Mach-O dyld export trie, Mach-O `LC_FUNCTION_STARTS` (with minimal symmetric-diff patch), PE Export AON/AOO tables, and PE `.reloc` (with minimal patch).
  - In-place columnar/cross-predictive & general-purpose codecs: Mach-O `nlist_64` v3 (2-pass non-STAB→STAB), Mach-O `__DATA_CONST.__const` & ELF `.data.rel.ro` 64-bit pointers, PE `.pdata` v4 (`0xCC`-anchor bitmap + `0xCC`-predicted `end_rva` + hot-unwind) & `UNWIND_INFO` `.pdata`-index canonicalization, ELF `.rela.dyn`/`.symtab`/`.dynsym`, in-place RFC 4648 Base64 canonical decode (`>= 16 KiB` embedded Base64 blobs), and in-place monotonic integer table delta-planing (`u32[]`, `u16[]`, `(u32,u32)[]`, `(u16,u16)[]` inside read-only sections).
- **Optional `.eh_frame` FDE & LSDA Canonicalization Trailer (`"EHF3"` / legacy `"EHF2"`/`"EHF1"`):**
  - `EHF3` predicts each FDE's `pc_begin` using a 2-bank hot/cold `align16(prev_pc + pc_range)` predictor (1 bit/FDE bank selector + zigzag byte planes) plus optional LSDA delta stream.
  - When an ELF64 binary contains a valid `.eh_frame` (`>= 64 KiB`), FDE `cie_id` back-offsets are replaced in place with invariant 1-based CIE indices, 4-byte PC-relative `pc_begin` fields are zeroed, and an `"EHF1"` trailer is appended at EOF of `sideband`:
    `magic="EHF1"(4B)`, `n_pc: u32`, `eh_addr: u64`, `eh_off: u64`, `eh_size: u64`, `zigzag_byte_planes(pc_deltas: i32[n_pc])`, `trailer_len: u32`, `magic="EHF1"(4B)`.
  - On `reconstruct_elf`, the trailer is peeled and applied before dispatching the core `ECX*`/`ECA*` sideband.
- **x86-64 ELF64 v1 (legacy v0.1.0 compatibility, no `"ECA1"`/`"ECX2"` prefix):**
  - 64-byte header: 8 × `u64` = `[tx_addr, tx_off, tx_size, ro_off, ro_size, nr, na, np]`
  - Followed by `rel32_targets: u32[nr]`, `abs32_origs: u32[na]`, `ptr64_origs: u64[np]`.
  - Sentinels (v1 & v2): `ABS_SENTINEL32 = 0x00400001`, `ABS_SENTINEL64 = 0x0000000000400001`.
- **ARM64 ELF64 / Mach-O 64-bit / PE32+ v3 (`sideband[0..4] == "ECA3"`, current default):**
  - Extends `ECA2` with frequency-ranked hot-target + 4-bank closest-predictor sideband encoding and preserves intra-function near-branch `B` (`|imm26| < 32 KiB`) verbatim in `__text`/`.text`.
- **ARM64 ELF64 / Mach-O 64-bit v2 (`sideband[0..4] == "ECA2"`, legacy compatibility):**
  - 68-byte header: `magic[4] = "ECA2"`, `flags: u32 = 0`, 5 × `u64` = `[tx_addr, tx_off, tx_size, ro_off, ro_size]`, 5 × `u32` = `[n_bl, n_b, n_adrp, n_lo12, n_ptr]`
  - Followed by:
    - `bl_targets: u32[n_bl]` (`BL` 26-bit PC-rel → absolute target word address)
    - `b_planes: [u8; 4 * n_b]` (`B` 26-bit signed `imm26` → zigzag `u32` → 4 byte planes)
    - `adrp_pages: u32[n_adrp]`, `lo12_imms: u16[n_lo12]`, `ptr64_origs: u64[n_ptr]`.
  - `ADRP` tracking window = 64 instructions per register (`0..=30`), invalidated only on GPR writes (`(ins & 0x0400_0000) == 0 && Rd == Rn`) so SIMD/FP loads (`LDR qN/dN/sN, [xN, #imm12]`) do not prematurely clobber the base page register.
- **ARM64 ELF64 / Mach-O 64-bit v1 (legacy v0.1.0 compatibility, `sideband[0..4] == "ECA1"`):**
  - 64-byte header: `magic[4] = "ECA1"`, `flags: u32 = 0`, 5 × `u64` = `[tx_addr, tx_off, tx_size, ro_off, ro_size]`, 4 × `u32` = `[n_bl, n_adrp, n_lo12, n_ptr]`
  - Followed by `bl_targets: u32[n_bl]`, `adrp_pages: u32[n_adrp]`, `lo12_imms: u16[n_lo12]`, `ptr64_origs: u64[n_ptr]`.
  - `ADRP` tracking window = 16 instructions per register (`0..=30`), invalidated if `Rd == Rn`.

---

## 6. Deterministic Base-Tree Fingerprint (`base_fp`)

Used by `diff`/`apply` to bind a delta archive to an exact installed tree:
`BLAKE3` over `root_mode: u32` followed by all entries sorted lexicographically by `rel`:
- `kind: u8`, `eff_mode: u32` (`0` for symlinks for macOS/Linux portability, else `mode`), `rel_len: u32`, `rel` bytes
- If `FILE`: `size: u64`, `blake3: [u8; 32]`
- If `SYMLINK`: `target_len: u32`, `target` bytes
