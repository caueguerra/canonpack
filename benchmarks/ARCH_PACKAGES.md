# Real Arch Linux / Omarchy Package Evaluation (`.pkg.tar.zst`)

Evaluates `cpx-rs` (`--dict-chunks` single-file HTTP Range sync AND zero-cache `diff`/`apply`) on **three real, stripped Arch Linux x86-64 packages** downloaded directly from `archive.archlinux.org` (every package verified exact paths, file SHA-256 hashes, symlinks, and POSIX modes on restore; Ed25519 signed + `--reflink --atomic`):

- **`llvm-libs`** `23.1.4-1 → 23.1.5-1` (`172.9 MB` raw, 4 stripped PIE/SO ELFs, `43.46 MB` official `.pkg.tar.zst`)
- **`nodejs`** `26.8.1-2 → 26.8.2-1` (`64.7 MB` raw, 1 stripped 63.3 MB PIE ELF + 115 files, `17.08 MB` official `.pkg.tar.zst`)
- **`rust`** `1:1.99.0-3 → 1:1.99.1-1` (`324.2 MB` raw, 10 stripped PIE/SO ELFs = `158.4 MB` + `112.9 MB` `.rmeta` + `35.2 MB` `.rlib` + `17.1 MB` `.a`, `83.84 MB` official `.pkg.tar.zst`)

---

## Headline Results (macOS arm64 host, Linux x86-64 Arch packages, 3 rounds each)

| Arch Package (Update) | Official `.pkg.tar.zst` | Pairwise cached-tar `zstd -9 --patch-from` | Raw FastCDC HTTP Range Sync (1 static file) | **`cpx-rs --dict-chunks` HTTP Range Sync (1 static file, ZERO server diffs)** | **`cpx-rs diff`/`apply` (zero cached tar)** |
|---|---:|---:|---:|---:|---:|
| **`llvm-libs`** (`23.1.4 → 23.1.5`) | 43.46 MB | 21.09 MB | 46.98 MB (`+8.1%` worse!) | **13.78 MB** (**-68.3% vs Arch**, **-34.7% vs cached-tar `zstd --patch-from`!**) | **11.00 MB** (**-74.7%**, `0.33 s`, `20.2 MiB`) |
| **`nodejs`** (`26.8.1 → 26.8.2`) | 17.08 MB | 5.02 MB | 15.20 MB (`-11.0%`) | **4.74 MB** (**-72.3% vs Arch**, **-5.6% vs cached-tar `zstd --patch-from`!**) | **1.87 MB** (**-89.1%**, `0.14 s`, `19.6 MiB`) |
| **`rust`** (`1.99.0 → 1.99.1`) | 83.84 MB | 58.23 MB | 96.37 MB (`+14.9%` worse!) | 85.61 MB (`+2.1%`, `.rmeta`/`.rlib` dominate) | **39.48 MB** (**-52.9% vs Arch**, **-32.2% vs cached-tar `zstd --patch-from`!**, `0.29 s`) |

---

## Why This Is a Genuine Breakthrough Result

1. **Single-file HTTP Range Sync (`--dict-chunks`) BEAT pairwise cached-tar `zstd -9 --long=29 --patch-from` on BOTH `llvm-libs` and `nodejs`!**
   - On **`llvm-libs`**, standard raw FastCDC completely failed (`47.0 MB`—*larger* than downloading the `43.5 MB` package!). Canonical ELF + per-section trained dictionaries dropped it **3.4×** to **`13.78 MB` (-68.3%)** from **one single static file on a dumb HTTP server**—beating even a pairwise `zstd -9 --patch-from` that requires a `173 MB` cached uncompressed tarball (`21.09 MB`) by **7.3 MB**!
   - On **`nodejs`**, raw FastCDC saved only `11%` (`15.20 MB`). `--dict-chunks` dropped it **3.2×** to **`4.74 MB` (-72.3%)**—again beating cached-tar `zstd -9 --patch-from` (`5.02 MB`) with **zero server-side diff files** and **36 Range requests in 0.43 s**!
   - **Why stripped distro packages crushed our earlier unstripped `node-v22` test:** Real Linux distro packages strip `.symtab`/`.strtab`/`.debug_*`, removing the `5.8 MB` non-reusable linker metadata that masked the canonical `.text`/`.rodata` win on upstream unstripped Node.js!

2. **Zero-cache `cpx-rs diff`/`apply` crushed EVERY package—and beat cached-tar `zstd --patch-from` on ALL THREE!**
   - `llvm-libs`: **11.00 MB** (`-74.7%`), `0.33 s` apply, `20.2 MiB` RSS.
   - `nodejs`: **1.87 MB** (`-89.1%`), `0.14 s` apply, `19.6 MiB` RSS.
   - `rust`: **39.48 MB** (`-52.9%`, vs `58.23 MB` cached-tar patch!), `0.29 s` apply, `108.8 MiB` RSS.
   - **Real bug discovered & fixed by testing `rust`:** Initially `rust` diff was `84.51 MB` because Rust embeds 16-hex-char content hashes in library filenames (`librustc_driver-972b46a09083d334.so`, `libcore-dae1bfd9e20658be.rmeta`). Extending `normalize_version_path` to also normalize `[-_.]<8+ hex chars>` suffixes immediately dropped `rust` diff from **`84.51 MB → 39.48 MB` (-53%)**!

3. **Honest limitation exposed by `rust` on single-file sync:**
   - Half of the `rust` package (`165 MB`) is serialized compiler metadata (`.rmeta`) and static archives (`.rlib`/`.a`) whose internal indices shift across compiler point releases, so single-file `--dict-chunks` HTTP sync stayed at `85.6 MB` while explicit `cpx-rs diff` cut it to `39.5 MB`.
   - Also note: full `--dict-chunks` archives are ~`8–12%` larger than Arch's solid `.pkg.tar.zst` (because independent 16 KiB chunks trade a little first-install density for 68–72% update savings); for first-install-only users, `-b8 --elf-canon` stays smaller than solid `tar.zst -19`.

Raw measurements & package SHA-256 pins: `src/tests/sdk_trial/arch_packages_results.json`.
