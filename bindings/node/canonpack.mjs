/**
 * Zero-dependency Node.js / Electron helper for `canonpack`.
 *
 * Works out-of-the-box via the static `canonpack` binary (no native node-gyp compilation!)
 * and exposes clean async `pack`, `unpack`, `sync`, `importArchive`, `diff`, `apply`, and `verify`.
 *
 * Usage:
 *   import { sync } from "./bindings/node/canonpack.mjs";
 *   const res = await sync({
 *     source: "https://github.com/caueguerra/canonpack/releases/latest/download/canonpack.cpk",
 *     baseDir: "./installed",
 *     outDir: "./updated",
 *     pubkey: "./release.pub",
 *     prefix: "darwin-arm64",
 *     reflink: true,
 *     atomic: true,
 *   });
 */

import { execFile } from "node:child_process";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

function resolveBin(bin) {
  return bin || process.env.CANONPACK_BIN || "canonpack";
}

async function run(args, { bin, cwd } = {}) {
  const { stdout, stderr } = await execFileAsync(resolveBin(bin), args, {
    cwd,
    maxBuffer: 16 * 1024 * 1024,
  });
  return { stdout: stdout.trim(), stderr: stderr.trim() };
}

export async function pack({
  srcDir,
  outCpk,
  level = 19,
  cdcAvgKb = 16,
  dictChunks = true,
  fnOrder = false,
  signKey,
  threads = 4,
  bin,
}) {
  const args = [`-l${level}`, `-t${threads}`];
  if (fnOrder) {
    args.push("--fn-order");
    if (cdcAvgKb) args.push(`--cdc=${cdcAvgKb}`);
  } else if (dictChunks) {
    args.push("--dict-chunks");
    if (cdcAvgKb) args.push(`--cdc=${cdcAvgKb}`);
  } else if (cdcAvgKb > 0) {
    args.push(`--cdc=${cdcAvgKb}`);
  }
  if (signKey) args.push("--sign", signKey);
  args.push("c", srcDir, outCpk);
  return run(args, { bin });
}

export async function importArchive({
  srcArchive,
  outCpk,
  level = 19,
  cdcAvgKb = 16,
  dictChunks = true,
  fnOrder = false,
  stripTop = false,
  signKey,
  threads = 4,
  bin,
}) {
  const args = [`-l${level}`, `-t${threads}`];
  if (fnOrder) args.push("--fn-order");
  else if (dictChunks) args.push("--dict-chunks");
  if (cdcAvgKb > 0) args.push(`--cdc=${cdcAvgKb}`);
  if (stripTop) args.push("--strip-top");
  if (signKey) args.push("--sign", signKey);
  args.push("import", srcArchive, outCpk);
  return run(args, { bin });
}

export async function sync({
  source,
  outDir,
  baseDir,
  pubkey,
  prefix,
  reflink = true,
  atomic = true,
  threads = 4,
  bin,
}) {
  const args = [`-t${threads}`];
  if (baseDir) args.push("--base", baseDir);
  if (pubkey) args.push("--pubkey", pubkey);
  if (prefix) args.push("--prefix", prefix);
  if (reflink) args.push("--reflink");
  if (atomic) args.push("--atomic");
  args.push("sync", source, outDir);
  const { stdout, stderr } = await run(args, { bin });
  const dlMatch = stdout.match(/downloaded=(\d+)\s+B.*?in\s+(\d+)\s+reqs/);
  const reuseMatch = stdout.match(/reused=(\d+)\/(\d+)\s+chunks/);
  return {
    stdout,
    stderr,
    sigVerified: stdout.includes("[ED25519 VERIFIED]"),
    downloadedBytes: dlMatch ? Number(dlMatch[1]) : null,
    httpRequests: dlMatch ? Number(dlMatch[2]) : null,
    reusedChunks: reuseMatch ? Number(reuseMatch[1]) : null,
    totalChunks: reuseMatch ? Number(reuseMatch[2]) : null,
  };
}

export async function unpack({
  arcPath,
  outDir,
  pubkey,
  prefix,
  reflink = true,
  atomic = true,
  threads = 4,
  bin,
}) {
  const args = [`-t${threads}`];
  if (pubkey) args.push("--pubkey", pubkey);
  if (prefix) args.push("--prefix", prefix);
  if (reflink) args.push("--reflink");
  if (atomic) args.push("--atomic");
  args.push("d", arcPath, outDir);
  return run(args, { bin });
}

export async function verify({ arcPath, pubkey, threads = 4, bin }) {
  const args = [`-t${threads}`];
  if (pubkey) args.push("--pubkey", pubkey);
  args.push("verify", arcPath);
  return run(args, { bin });
}
