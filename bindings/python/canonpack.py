"""Zero-dependency Python wrapper around `libcanonpack` (`ctypes`).

Usage:
    from canonpack import Canonpack

    cp = Canonpack()  # auto-locates libcanonpack.dylib / libcanonpack.so / canonpack.dll
    stats = cp.sync(
        "https://github.com/caueguerra/canonpack/releases/latest/download/canonpack.cpk",
        out_dir="./updated",
        base_dir="./installed",
        pubkey="./release.pub",
        prefix="darwin-arm64",
        reflink=True,
        atomic=True,
    )
    print(stats)
"""

from __future__ import annotations

import ctypes
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


class _CSyncStats(ctypes.Structure):
    _fields_ = [
        ("archive_bytes_downloaded", ctypes.c_uint64),
        ("http_requests", ctypes.c_uint64),
        ("total_chunks", ctypes.c_uint64),
        ("reused_chunks", ctypes.c_uint64),
        ("reused_raw_bytes", ctypes.c_uint64),
        ("reflinked_files", ctypes.c_uint64),
        ("fetched_blocks", ctypes.c_uint64),
        ("total_blocks", ctypes.c_uint64),
        ("sig_verified", ctypes.c_int32),
    ]


@dataclass
class SyncStats:
    archive_bytes_downloaded: int
    http_requests: int
    total_chunks: int
    reused_chunks: int
    reused_raw_bytes: int
    reflinked_files: int
    fetched_blocks: int
    total_blocks: int
    sig_verified: bool


class CanonpackError(RuntimeError):
    """Raised when a libcanonpack C ABI call returns a non-zero error code."""


def _default_lib_name() -> str:
    sys = platform.system()
    if sys == "Darwin":
        return "libcanonpack.dylib"
    if sys == "Windows":
        return "canonpack.dll"
    return "libcanonpack.so"


def _find_library(lib_path: Optional[str | os.PathLike[str]] = None) -> str:
    if lib_path:
        return str(lib_path)
    env = os.environ.get("CANONPACK_LIB")
    if env:
        return env
    name = _default_lib_name()
    here = Path(__file__).resolve().parent
    candidates = [
        here / name,
        here.parent.parent / "target" / "release" / name,
        here.parent.parent / "target" / "debug" / name,
        Path("/usr/local/lib") / name,
        Path("/usr/lib") / name,
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return name


def _enc(val: Optional[str | os.PathLike[str]]) -> Optional[bytes]:
    if val is None:
        return None
    return os.fsencode(val)


class Canonpack:
    def __init__(self, lib_path: Optional[str | os.PathLike[str]] = None) -> None:
        self._lib = ctypes.CDLL(_find_library(lib_path))
        self._bind()

    def _bind(self) -> None:
        L = self._lib
        c_str = ctypes.c_char_p
        c_int = ctypes.c_int

        L.canonpack_last_error.argtypes = []
        L.canonpack_last_error.restype = c_str

        L.canonpack_version.argtypes = []
        L.canonpack_version.restype = c_str

        L.canonpack_pack.argtypes = [c_str, c_str, c_int, c_int, c_int, c_int, c_str]
        L.canonpack_pack.restype = c_int

        L.canonpack_unpack.argtypes = [c_str, c_str, c_str, c_str, c_int, c_int]
        L.canonpack_unpack.restype = c_int

        L.canonpack_sync.argtypes = [
            c_str, c_str, c_str, c_str, c_str, c_int, c_int, ctypes.POINTER(_CSyncStats)
        ]
        L.canonpack_sync.restype = c_int

        L.canonpack_diff.argtypes = [c_str, c_str, c_str, c_int, c_str]
        L.canonpack_diff.restype = c_int

        L.canonpack_apply.argtypes = [c_str, c_str, c_str, c_str, c_int, c_int]
        L.canonpack_apply.restype = c_int

        L.canonpack_verify.argtypes = [c_str, c_str]
        L.canonpack_verify.restype = c_int

    def _check(self, rc: int) -> None:
        if rc != 0:
            raw = self._lib.canonpack_last_error()
            msg = raw.decode("utf-8", errors="replace") if raw else f"canonpack failed (rc={rc})"
            raise CanonpackError(msg)

    @property
    def version(self) -> str:
        return self._lib.canonpack_version().decode("utf-8")

    def pack(
        self,
        src_dir: str | os.PathLike[str],
        out_cpk: str | os.PathLike[str],
        *,
        level: int = 19,
        cdc_avg_kb: int = 16,
        dict_chunks: bool = True,
        fn_order: bool = False,
        sign_key: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        rc = self._lib.canonpack_pack(
            _enc(src_dir),
            _enc(out_cpk),
            int(level),
            int(cdc_avg_kb),
            1 if dict_chunks else 0,
            1 if fn_order else 0,
            _enc(sign_key),
        )
        self._check(rc)

    def unpack(
        self,
        arc_path: str | os.PathLike[str],
        out_dir: str | os.PathLike[str],
        *,
        pubkey: Optional[str | os.PathLike[str]] = None,
        prefix: Optional[str] = None,
        reflink: bool = True,
        atomic: bool = True,
    ) -> None:
        rc = self._lib.canonpack_unpack(
            _enc(arc_path),
            _enc(out_dir),
            _enc(pubkey),
            _enc(prefix),
            1 if reflink else 0,
            1 if atomic else 0,
        )
        self._check(rc)

    def sync(
        self,
        url_or_path: str | os.PathLike[str],
        out_dir: str | os.PathLike[str],
        *,
        base_dir: Optional[str | os.PathLike[str]] = None,
        pubkey: Optional[str | os.PathLike[str]] = None,
        prefix: Optional[str] = None,
        reflink: bool = True,
        atomic: bool = True,
    ) -> SyncStats:
        st = _CSyncStats()
        rc = self._lib.canonpack_sync(
            _enc(url_or_path),
            _enc(base_dir),
            _enc(out_dir),
            _enc(pubkey),
            _enc(prefix),
            1 if reflink else 0,
            1 if atomic else 0,
            ctypes.byref(st),
        )
        self._check(rc)
        return SyncStats(
            archive_bytes_downloaded=st.archive_bytes_downloaded,
            http_requests=st.http_requests,
            total_chunks=st.total_chunks,
            reused_chunks=st.reused_chunks,
            reused_raw_bytes=st.reused_raw_bytes,
            reflinked_files=st.reflinked_files,
            fetched_blocks=st.fetched_blocks,
            total_blocks=st.total_blocks,
            sig_verified=bool(st.sig_verified),
        )

    def diff(
        self,
        old_dir: str | os.PathLike[str],
        new_dir: str | os.PathLike[str],
        out_cpk: str | os.PathLike[str],
        *,
        level: int = 9,
        sign_key: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        rc = self._lib.canonpack_diff(
            _enc(old_dir), _enc(new_dir), _enc(out_cpk), int(level), _enc(sign_key)
        )
        self._check(rc)

    def apply(
        self,
        old_dir: str | os.PathLike[str],
        upd_cpk: str | os.PathLike[str],
        out_dir: str | os.PathLike[str],
        *,
        pubkey: Optional[str | os.PathLike[str]] = None,
        reflink: bool = True,
        atomic: bool = True,
    ) -> None:
        rc = self._lib.canonpack_apply(
            _enc(old_dir),
            _enc(upd_cpk),
            _enc(out_dir),
            _enc(pubkey),
            1 if reflink else 0,
            1 if atomic else 0,
        )
        self._check(rc)

    def verify(
        self,
        arc_path: str | os.PathLike[str],
        *,
        pubkey: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        rc = self._lib.canonpack_verify(_enc(arc_path), _enc(pubkey))
        self._check(rc)
