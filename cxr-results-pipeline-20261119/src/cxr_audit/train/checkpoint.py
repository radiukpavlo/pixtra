"""Power-cut-safe training checkpoints (ADR-0004 decision 36; SOP-01 §5.5-5.6).

A checkpoint is written to a temporary file, flushed and ``fsync``-ed, renamed to ``ckpt-<step>.pt``, and only then
given its sidecar ``ckpt-<step>.pt.sha256`` (the SHA-256 of the bytes written, computed while writing). A file
without a sidecar, or whose bytes no longer match it, is never loaded. The last ``keep`` verified checkpoints are
kept. :func:`load_latest` returns the newest checkpoint whose hash verifies, otherwise the one before, and says which.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import torch

from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.provenance.status import fsync_dir

_NAME = re.compile(r"^ckpt-(\d{7})\.pt$")


class _HashingWriter:
    def __init__(self, handle: Any) -> None:
        self.handle = handle
        self.digest = hashlib.sha256()

    def write(self, data: Any) -> int:
        self.digest.update(data)
        return self.handle.write(data)

    def flush(self) -> None:
        self.handle.flush()


def _write_text_durable(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def list_checkpoints(folder: str | os.PathLike[str]) -> list[tuple[int, Path]]:
    """(step, path) of every renamed checkpoint, newest first (sidecar or not)."""

    folder = Path(folder)
    if not folder.is_dir():
        return []
    found = [(int(m.group(1)), folder / name) for name in os.listdir(folder) if (m := _NAME.match(name))]
    return sorted(found, reverse=True)


def save_checkpoint(folder: str | os.PathLike[str], step: int, state: dict[str, Any], *, keep: int = 2) -> tuple[Path, str]:
    """Write ``state`` as checkpoint ``step``; returns (path, SHA-256). Older checkpoints beyond ``keep`` are removed."""

    if keep < 1:
        raise ValueError("keep must be at least 1")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"ckpt-{int(step):07d}.pt"
    tmp = folder / f".{final.name}.tmp"
    with open(tmp, "wb") as fh:
        writer = _HashingWriter(fh)
        torch.save(state, writer)
        fh.flush()
        os.fsync(fh.fileno())
    digest = writer.digest.hexdigest()
    tmp.replace(final)
    fsync_dir(folder)
    _write_text_durable(final.with_name(final.name + ".sha256"), f"{digest}  {final.name}\n")
    fsync_dir(folder)
    # A corrupt newer step can remain after fallback. It must not evict the valid
    # previous checkpoint when the resumed run saves at an intermediate step.
    complete = [p for _, p in list_checkpoints(folder) if verify_checkpoint(p) is not None]
    for old in complete[keep:]:
        old.unlink(missing_ok=True)
        old.with_name(old.name + ".sha256").unlink(missing_ok=True)
    for stray in folder.glob(".ckpt-*.tmp"):
        stray.unlink(missing_ok=True)
    return final, digest


def save_weights(path: str | os.PathLike[str], state: dict[str, Any]) -> str:
    """Durable final weights with a hash sidecar; caller excludes the training head."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as fh:
        writer = _HashingWriter(fh)
        torch.save(state, writer)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)
    fsync_dir(path.parent)
    digest = writer.digest.hexdigest()
    _write_text_durable(path.with_name(path.name + ".sha256"), f"{digest}  {path.name}\n")
    fsync_dir(path.parent)
    return digest


def verify_checkpoint(path: str | os.PathLike[str]) -> str | None:
    """The checkpoint's SHA-256 if its sidecar exists and matches its bytes, else ``None``."""

    path = Path(path)
    side = path.with_name(path.name + ".sha256")
    if not (path.is_file() and side.is_file()):
        return None
    try:
        recorded = side.read_text(encoding="utf-8").split()[0]
    except (OSError, UnicodeError, IndexError):
        return None
    try:
        actual = sha256_file(path)
    except OSError:
        return None
    return actual if actual == recorded else None


def load_latest(folder: str | os.PathLike[str], *, map_location: str | torch.device = "cpu") -> tuple[dict[str, Any], dict[str, Any]] | None:
    """(state, info) of the newest verified checkpoint, or ``None`` when no checkpoint verifies.

    ``info`` holds the path, step, SHA-256 and ``which`` (``"newest"`` or ``"previous"``, or ``"older"``), plus the
    names of the checkpoints that failed verification.
    """

    rejected = []
    for rank, (step, path) in enumerate(list_checkpoints(folder)):
        digest = verify_checkpoint(path)
        if digest is None:
            rejected.append(path.name)
            continue
        state = torch.load(path, map_location=map_location, weights_only=False)
        which = ("newest", "previous")[rank] if rank < 2 else "older"
        return state, {"path": str(path), "step": step, "sha256": digest, "which": which, "rejected": rejected}
    return None
