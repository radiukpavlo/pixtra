"""SHA-256 helpers: files, bytes, text, ordered identifiers and canonical JSON (SPECIFICATION.md §14.2).

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable
from typing import Any

CHUNK = 1 << 22
SHA256_HEX_LENGTH = 64


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def hash_ids(ids: Iterable[str]) -> str:
    """Ordered-identifier hash: SHA-256 of the newline-joined identifiers (row-alignment key)."""

    return sha256_text("\n".join(str(i) for i in ids))


def _reject_non_finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("canonical JSON forbids NaN and infinities")
    if isinstance(value, dict):
        return {k: _reject_non_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_reject_non_finite(v) for v in value]
    return value


def canonical_json(obj: Any) -> str:
    """Sorted keys, compact separators, UTF-8; refuses NaN and any non-JSON type (no silent ``default=str``)."""

    return json.dumps(_reject_non_finite(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == SHA256_HEX_LENGTH and all(c in "0123456789abcdef" for c in value)
