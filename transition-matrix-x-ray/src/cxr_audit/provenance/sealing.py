"""Outcome sentinels and gated reference loading (SPEC 12.2-12.3).

Numeric sentinel values are forbidden. Sealed columns become null without mutating
an input table; the private original is read only after its complete marker chain.
"""
from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from typing import Any

from cxr_audit._stub import stub
from cxr_audit.provenance.gating import MarkerMissing, require_partition_access


def substitute_sentinels(table: Any, columns: list[str]) -> Any:
    """Null the explicit reference-column set; refuse missing or duplicate names."""
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("A nonempty unique reference-column list is required")
    import pandas as pd

    if not isinstance(table, pd.DataFrame):
        raise TypeError("Reference sealing requires a pandas DataFrame")
    if not table.columns.is_unique or not set(columns).issubset(table.columns):
        raise ValueError("Reference schema does not match the requested sealed columns")
    result = table.copy(deep=True)
    for column in columns:
        result[column] = pd.Series([None] * len(result), index=result.index, dtype="object")
    return result


def seal_partition(table: Any, columns: list[str], *, partition: str,
                   run_root: str | os.PathLike[str]) -> tuple[Any, bool]:
    """Expose references only with the required markers; invalid markers stop the stage."""
    try:
        require_partition_access(partition, run_root, purpose="outcomes")
    except MarkerMissing:
        return substitute_sentinels(table, columns), True
    return table.copy(deep=True), False


def load_outcomes(path: str | os.PathLike[str], *, partition: str,
                  run_root: str | os.PathLike[str], purpose: str = "outcomes") -> Any:
    """Check access BEFORE opening any outcome-bearing file. No latents-purpose bypass."""
    if purpose not in ("outcomes", "certification"):
        raise PermissionError("Outcome tables require an outcome or certification purpose")
    require_partition_access(partition, run_root, purpose=purpose)
    import pandas as pd

    return pd.read_parquet(path)


def without_references(record: Mapping[str, Any], columns: list[str]) -> dict[str, Any]:
    """A defensive deep copy for inference; no reference can remain under a named key."""
    if not set(columns).issubset(record):
        raise ValueError("Missing declared reference fields")
    result = copy.deepcopy(dict(record))
    for name in columns:
        result.pop(name)
    return result


def synthetic_frozen_bundle(root: str | os.PathLike[str]) -> Any:
    """S17 integration harness belongs to the analysis stream; never claim it passed here."""
    stub("S17", "§12.3 Leakage firewall and external protocol")
