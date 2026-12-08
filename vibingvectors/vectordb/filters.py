"""Metadata filters: "nearest vectors, but only ones where make == FORD".

Vector similarity alone can't express hard constraints. If you ask about
"2019 Ford F-150 brakes", a brake recall for a 2008 Chevy is *semantically*
very close -- and completely wrong. So every chunk carries structured
metadata, and queries can carry a filter. The syntax is the MongoDB-style one
used by Chroma / Pinecone / LanceDB-ish APIs:

    {"makes": {"$contains": "FORD"}, "year_max": {"$gte": 2015}}
    {"$or": [{"recall_type": "V"}, {"recall_type": "T"}]}

Operators: $eq $ne $gt $gte $lt $lte $in $nin $contains $exists, and the
combinators $and $or $not. A bare value means $eq.

`$contains` works on lists (["HONDA","ACURA"] contains "HONDA") and does a
case-insensitive substring match on strings.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _cmp(value: Any, op: str, target: Any) -> bool:
    if op == "$exists":
        return (value is not None) == bool(target)
    if value is None:
        return op in ("$ne", "$nin")
    try:
        if op == "$eq":
            return value == target
        if op == "$ne":
            return value != target
        if op == "$gt":
            return value > target
        if op == "$gte":
            return value >= target
        if op == "$lt":
            return value < target
        if op == "$lte":
            return value <= target
        if op == "$in":
            return value in target
        if op == "$nin":
            return value not in target
        if op == "$contains":
            if isinstance(value, (list, tuple, set)):
                t = str(target).upper()
                return any(str(v).upper() == t for v in value)
            return str(target).lower() in str(value).lower()
    except TypeError:
        return False
    raise ValueError(f"unknown filter operator {op!r}")


def matches(meta: dict[str, Any] | None, flt: dict[str, Any] | None) -> bool:
    if not flt:
        return True
    meta = meta or {}
    for key, cond in flt.items():
        if key == "$and":
            if not all(matches(meta, c) for c in cond):
                return False
        elif key == "$or":
            if not any(matches(meta, c) for c in cond):
                return False
        elif key == "$not":
            if matches(meta, cond):
                return False
        elif isinstance(cond, dict):
            for op, target in cond.items():
                if not _cmp(meta.get(key), op, target):
                    return False
        elif not _cmp(meta.get(key), "$eq", cond):
            return False
    return True


def build_mask(metadatas: list[dict | None], deleted: np.ndarray, count: int,
               flt: dict[str, Any] | None) -> np.ndarray:
    """Boolean array over slots: True = may be returned (not deleted AND matches filter)."""
    allowed = ~deleted[:count].copy()
    if flt:
        for i in np.flatnonzero(allowed):
            if not matches(metadatas[i], flt):
                allowed[i] = False
    return allowed
