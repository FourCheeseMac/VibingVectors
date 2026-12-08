"""Tracing: how the database "shows its work".

Every public operation (upsert, query, delete, ...) records a list of *steps*.
A step is a short human sentence plus a dict of numbers/ids. The CLI prints
them; the web UI renders them. Nothing in the database depends on tracing --
if you pass ``trace=None`` it is all skipped -- so you can read the algorithms
with or without the narration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Step:
    phase: str          # which subsystem: "wal", "store", "hnsw", "ivf", "flat", "bm25", "filter", ...
    message: str        # one human-readable sentence
    data: dict[str, Any] = field(default_factory=dict)
    t_ms: float = 0.0   # milliseconds since the trace started

    def to_dict(self) -> dict[str, Any]:
        return {"phase": self.phase, "message": self.message, "data": self.data, "t_ms": round(self.t_ms, 3)}


class Trace:
    """Collects steps for one operation.

    ``detail`` controls how chatty the hot loops are. Search loops can visit
    thousands of nodes; we only record per-node events when detail is high,
    otherwise we record summaries.
    """

    def __init__(self, operation: str, detail: int = 1):
        self.operation = operation
        self.detail = detail
        self.steps: list[Step] = []
        self.extra: dict[str, Any] = {}      # structured payloads for visualisations (e.g. HNSW path)
        self._t0 = time.perf_counter()

    def add(self, phase: str, message: str, **data: Any) -> None:
        self.steps.append(Step(phase, message, data, (time.perf_counter() - self._t0) * 1000))

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "elapsed_ms": round(self.elapsed_ms(), 3),
            "steps": [s.to_dict() for s in self.steps],
            "extra": self.extra,
        }

    def pretty(self) -> str:
        lines = [f"── trace: {self.operation} ({self.elapsed_ms():.1f} ms) ──"]
        for s in self.steps:
            lines.append(f"  {s.t_ms:8.2f} ms  [{s.phase:<6}] {s.message}")
        return "\n".join(lines)


def tadd(trace: Trace | None, phase: str, message: str, **data: Any) -> None:
    """Add a step if tracing is on. Keeps call sites to one line."""
    if trace is not None:
        trace.add(phase, message, **data)
