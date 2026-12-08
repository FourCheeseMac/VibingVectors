"""VectorDB: a folder of collections. The entry point for the library.

    db = VectorDB("vvdb")
    col = db.create_collection("recalls", dim=384)
    col.upsert(["a"], [vec], ["some text"], [{"make": "FORD"}])
    col.query(vector=q, k=5, where={"make": "FORD"})
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .collection import Collection
from .trace import Trace


class VectorDB:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._open: dict[str, Collection] = {}

    def list_collections(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if (p / "collection.json").exists())

    def create_collection(self, name: str, dim: int, metric: str = "cosine",
                          indexes: dict[str, dict] | None = None, **extra: Any) -> Collection:
        if name in self._open:
            self._open.pop(name).close()
        col = Collection.create(self.root / name, name, dim, metric, indexes, **extra)
        self._open[name] = col
        return col

    def get_collection(self, name: str, trace: Trace | None = None) -> Collection:
        if name not in self._open:
            if not (self.root / name / "collection.json").exists():
                raise KeyError(f"no collection named {name!r} in {self.root}")
            self._open[name] = Collection.open(self.root / name, trace)
        return self._open[name]

    def close(self) -> None:
        for c in self._open.values():
            c.close()
        self._open.clear()
