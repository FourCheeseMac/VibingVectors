"""Write-Ahead Log (WAL): how a database survives a crash.

The rule is in the name: **write to the log before you do anything else.**
Every upsert/delete is appended to `wal.log` (and flushed to the OS) *before*
the in-memory structures change. If the process dies a moment later, the
change is not lost: on restart we load the last snapshot and *replay* the log
on top of it.

Why not just save the whole database after every write? Because the matrix
and graph are tens of megabytes; an append to a log is a few hundred bytes.
Appends are the cheapest thing a disk can do.

Record format (one per line):

    <crc32 as 8 hex chars> <JSON payload>\n

The checksum lets replay detect a *torn write* -- a record that was only half
written when the power went out. A torn final line is expected after a crash
and is simply ignored (that write never "happened"). A bad checksum in the
*middle* of the log would mean real corruption, so we stop and warn.

Every record has an LSN (log sequence number) -- a counter that only goes up.
Snapshots remember the last LSN they include, so replay knows where to start.

fsync: `flush()` hands data to the OS; `os.fsync()` forces the OS to put it
on the physical disk. fsync is what makes a write survive a *power* failure,
and it's slow (milliseconds). Databases let you choose; so do we
(`fsync=True` for safety, default False for fast bulk loading).
"""

from __future__ import annotations

import base64
import json
import os
import zlib
from pathlib import Path
from typing import Any, Iterator

import numpy as np


def encode_vector(v: np.ndarray) -> str:
    return base64.b64encode(np.asarray(v, dtype=np.float32).tobytes()).decode("ascii")


def decode_vector(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).copy()


class WriteAheadLog:
    def __init__(self, path: Path, fsync: bool = False):
        self.path = Path(path)
        self.fsync = fsync
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "ab")
        self.last_lsn = 0
        self.bytes_written = 0

    def append(self, record: dict[str, Any]) -> tuple[int, int]:
        """Append one record. Returns (lsn, byte offset where it was written)."""
        self.last_lsn += 1
        record = {"lsn": self.last_lsn, **record}
        payload = json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        line = f"{zlib.crc32(payload):08x} ".encode("ascii") + payload + b"\n"
        offset = self._fh.tell()
        self._fh.write(line)
        self._fh.flush()
        if self.fsync:
            os.fsync(self._fh.fileno())
        self.bytes_written += len(line)
        return self.last_lsn, offset

    def size_bytes(self) -> int:
        self._fh.flush()
        return self.path.stat().st_size if self.path.exists() else 0

    def truncate(self) -> None:
        """Called after a snapshot: everything in the log is now safely in the snapshot."""
        self._fh.close()
        self._fh = open(self.path, "wb")
        self._fh.close()
        self._fh = open(self.path, "ab")

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ reading
    @staticmethod
    def read(path: Path) -> Iterator[tuple[dict[str, Any] | None, str]]:
        """Yield (record, status) for each line. status: ok | torn | corrupt."""
        path = Path(path)
        if not path.exists():
            return
        with open(path, "rb") as fh:
            lines = fh.read().split(b"\n")
        # split() leaves a final '' if the file ends with newline (normal case)
        for i, raw in enumerate(lines):
            if not raw:
                continue
            is_last = i == len(lines) - 1     # no trailing newline → the write was interrupted
            try:
                crc_hex, payload = raw.split(b" ", 1)
                if int(crc_hex, 16) != zlib.crc32(payload):
                    raise ValueError("checksum mismatch")
                rec = json.loads(payload)
            except Exception:
                yield None, "torn" if is_last else "corrupt"
                continue
            yield rec, "ok"

    def tail(self, n: int = 20) -> list[dict[str, Any]]:
        """Last n records, with vectors abbreviated, for display."""
        self._fh.flush()
        out = []
        size = self.path.stat().st_size
        with open(self.path, "rb") as fh:          # only read the end of the file
            fh.seek(max(0, size - 256 * 1024))
            chunk = fh.read()
        lines = chunk.split(b"\n")
        if size > 256 * 1024:
            lines = lines[1:]                       # first line is probably cut in half by the seek
        parsed = []
        for raw in lines[-(n + 1):]:
            if not raw:
                continue
            try:
                crc_hex, payload = raw.split(b" ", 1)
                ok = int(crc_hex, 16) == zlib.crc32(payload)
                parsed.append((json.loads(payload), "ok") if ok else (None, "corrupt"))
            except Exception:
                parsed.append((None, "torn"))
        for rec, status in parsed:
            if rec is None:
                out.append({"status": status})
                continue
            r = dict(rec)
            if "vector" in r:
                r["vector"] = f"<{len(base64.b64decode(r['vector'])) // 4} float32s, base64>"
            if isinstance(r.get("document"), str) and len(r["document"]) > 160:
                r["document"] = r["document"][:160] + "…"
            out.append(r)
        return out[-n:]
