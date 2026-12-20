"""Blocked-artifact protocol (SPECIFICATION.md §14.4 "Blocked-artifact protocol (never fabricate)").

``write_blocked`` records ``artifacts/<run_id>/artifact_status.json`` with ``status`` in
{``BLOCKED_DATA_ACCESS``, ``BLOCKED_COMPUTE``}, the blocked resources and the produced / not-produced items, and
places zero-byte ``<artifact>.BLOCKED`` markers where data-bearing artifacts would be. It never writes a data
artifact (``B_<cohort>.parquet``, ``A_<cohort>.parquet``, ``T_*`` or a rulebook).

The file name follows the SPECIFICATION (``artifact_status.json``); historical drafts called it ``STATUS.json``.
Standard library only.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

STATUS_FILE = "artifact_status.json"
BLOCKED_STATUSES = ("BLOCKED_DATA_ACCESS", "BLOCKED_COMPUTE")
MARKER_SUFFIX = ".BLOCKED"


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json_atomic(path: str | os.PathLike[str], obj: Any) -> Path:
    """Write JSON through a temporary file, ``fsync`` and an atomic replace (an interrupted write, a power cut
    included, never leaves a partial record; ADR-0004 decision 36)."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    fsync_dir(path.parent)
    return path


def fsync_dir(path: str | os.PathLike[str]) -> None:
    """Make a rename in ``path`` durable (POSIX); a no-op where a directory cannot be opened (Windows)."""

    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _relative_marker(name: str) -> PurePosixPath:
    rel = PurePosixPath(name.replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"blocked marker {name!r} must be a relative path inside the run root")
    return rel


def write_blocked(run_root: str | os.PathLike[str], reason: str, resources: Iterable[str], *,
                  produced: Iterable[str] = ("schemas", "registry", "tests", "pipeline_code"),
                  not_produced: Iterable[str] = (), markers: Iterable[str] = (), note: str = "") -> Path:
    """Record a blocked run; returns the path of ``artifact_status.json``."""

    if reason not in BLOCKED_STATUSES:
        raise ValueError(f"status must be one of {BLOCKED_STATUSES}, not {reason!r}")
    resources = sorted({str(r) for r in resources})
    if not resources:
        raise ValueError("a blocked status must name at least one blocked resource")
    root = Path(run_root)
    marker_paths = []
    for name in markers:
        rel = _relative_marker(str(name))
        target = root.joinpath(*rel.parts)
        target = target.with_name(target.name + MARKER_SUFFIX)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
        marker_paths.append(target.relative_to(root).as_posix())
    record = {"status": reason, "blocked_resources": resources, "produced": sorted(set(produced)),
              "not_produced": sorted(set(not_produced)), "markers": sorted(marker_paths), "note": note,
              "written_utc": utc_now(), "protocol": "SPECIFICATION.md §14.4"}
    return write_json_atomic(root / STATUS_FILE, record)


def read_status(run_root: str | os.PathLike[str]) -> dict[str, Any] | None:
    path = Path(run_root) / STATUS_FILE
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)
