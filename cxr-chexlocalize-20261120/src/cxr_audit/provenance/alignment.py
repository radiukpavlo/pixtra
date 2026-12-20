"""Row alignment by ordered identifiers (SPECIFICATION.md §7.6, §14.2): any mismatch is a hard failure."""

from __future__ import annotations

from collections.abc import Sequence

from cxr_audit.provenance.hashing import hash_ids


class AlignmentError(RuntimeError):
    """Two row-keyed artifacts (A, B, Bhat, S, traces) are not aligned row for row."""


def _duplicates(ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    dup: list[str] = []
    for value in ids:
        if value in seen:
            dup.append(value)
        seen.add(value)
    return dup


def assert_aligned(reference_ids: Sequence[str], other_ids: Sequence[str], *, what: str = "rows") -> str:
    """Require identical, duplicate-free identifier vectors in identical order; returns their ordered hash."""

    for label, ids in (("reference", reference_ids), ("other", other_ids)):
        dup = _duplicates(ids)
        if dup:
            raise AlignmentError(f"{what}: duplicate identifiers in the {label} vector, e.g. {dup[:3]}")
    if len(reference_ids) != len(other_ids):
        raise AlignmentError(f"{what}: {len(reference_ids)} reference rows versus {len(other_ids)} rows")
    for position, (a, b) in enumerate(zip(reference_ids, other_ids, strict=True)):
        if a != b:
            raise AlignmentError(f"{what}: row {position} is {b!r}, expected {a!r}")
    return hash_ids(reference_ids)
