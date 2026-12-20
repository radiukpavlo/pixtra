"""Preliminary 2x2 run (PI FINAL 20261118-1041): the four v4 cells on the pilot 01 pipeline.

The cells are the reviewed v4 code (``cxr_audit.models.factory.build_cell``; ADR-0004 decisions 3-4), initialised
from the hash-verified S05 CheXpert trunks with ``cxr_audit.train.finetune.load_trunk``. Every number produced
with this module is "preliminary, single seed, development-stage" and is kept apart from the registered
confirmatory analysis.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

CELL_IDS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")


class PrelimCell(nn.Module):
    """Wraps an ``AuditCell`` with the pilot interface: ``forward -> (logits, A)``."""

    def __init__(self, cell: nn.Module) -> None:
        super().__init__()
        self.cell = cell

    @property
    def cell_id(self) -> str:
        return self.cell.cell_id

    @property
    def a_dim(self) -> int:
        return self.cell.a_dim

    @property
    def is_grid(self) -> bool:
        return self.cell.spec.bottleneck == "grid"

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, logits = self.cell.latent_and_logits(x)
        return logits, a

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.cell.feature_map(x)

    def logits_from_map(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.cell.logits_from_map(fmap)

    def contributions_from_map(self, fmap: torch.Tensor) -> torch.Tensor:
        """Exact per-cell logit contributions (N, H, 4, 4) of a grid cell."""
        if not self.is_grid:
            raise TypeError(f"{self.cell_id}: exact grid attribution needs a grid cell")
        head = self.cell.head
        return head.contributions_from_latent(head.latent(fmap))


def backbone_of(cell_id: str) -> str:
    from cxr_audit.models.factory import CELLS
    return CELLS[cell_id].backbone


def build_prelim_cell(cfg: dict, cell_id: str, n_heads: int) -> PrelimCell:
    """Build ``cell_id`` with fresh heads (torch defaults under the already seeded RNG) and load the CheXpert trunk
    named in ``cfg['trunks'][backbone]`` after verifying its SHA-256."""
    from cxr_audit.config import load_v4
    from cxr_audit.models.factory import build_cell
    from cxr_audit.train.finetune import load_trunk

    if cell_id not in CELL_IDS:
        raise KeyError(f"unknown cell {cell_id!r}; expected one of {CELL_IDS}")
    bbname = backbone_of(cell_id)
    bb = load_v4("models")["backbones"][bbname]
    form = bb.get("execution_form")
    depth = float(bb.get("stochastic_depth_prob", 0.1))
    trunk = cfg["trunks"][bbname]
    cell = build_cell(cell_id, n_heads, None, execution_form=form, stochastic_depth_prob=depth)
    load_trunk(cell, Path(trunk["path"]), trunk["sha256"], backbone=bbname, execution_form=form)
    return PrelimCell(cell)


def atomic_torch_save(obj: Any, path: str | os.PathLike) -> None:
    """Write ``obj`` to ``path`` so that a power cut leaves either the old file or the new one, never a torn file:
    save to ``<path>.tmp``, flush and fsync, ``os.replace``, then fsync the directory where the OS allows it."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:
        fd = os.open(str(path.parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def reinit_(module: nn.Module) -> None:
    """Re-initialise every parameterised submodule of ``module`` with its own ``reset_parameters`` (the cascading
    model-randomisation control); the caller seeds the RNG first."""
    for m in module.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    # torchvision CNBlock keeps a free ``layer_scale`` parameter without reset_parameters
    for name, p in module.named_parameters():
        if name.endswith("layer_scale"):
            with torch.no_grad():
                p.fill_(1e-6)


def last_stage(cell: PrelimCell) -> nn.Module:
    """The last trunk stage: ResNet-50 ``layer4``; ConvNeXt-T ``features[7]`` (the last block stage)."""
    trunk = cell.cell.trunk
    if hasattr(trunk, "layer4"):
        return trunk.layer4
    return trunk.features[7]


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path: str | os.PathLike, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def atomic_write_json(path: str | os.PathLike, obj: Any) -> None:
    import json
    atomic_write_bytes(path, (json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8"))


def atomic_save_npy(path: str | os.PathLike, arr) -> None:
    import numpy as np
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def file_sha256(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


STAGE_SCHEMA = "prelim01.stage/1"
_HEX = set("0123456789abcdef")


class StageStore:
    """Stage commit protocol for one fit directory: a stage's outputs are written (each atomically), then its
    receipt ``stage_<name>.json`` is published LAST with every member's SHA-256 and the run identity. A stage counts
    as complete only when its receipt exists, has the schema and the stage name, carries the same identity, lists
    EXACTLY the required members (non-empty, 64-hex digests), and every member re-hashes equal; otherwise the whole
    stage is recomputed and its partial files are never trusted. A receipt under another identity raises."""

    def __init__(self, root: str | os.PathLike, identity: dict) -> None:
        self.root = Path(root)
        self.identity = identity

    def receipt(self, name: str) -> Path:
        return self.root / f"stage_{name}.json"

    def key(self, member: str | os.PathLike) -> str:
        p = Path(member)
        return p.name if p.parent == self.root else str(p)

    def done(self, name: str, required: list[str | os.PathLike]) -> bool:
        import json
        if not required:
            raise ValueError("a stage needs a non-empty required member list")
        f = self.receipt(name)
        if not f.exists():
            return False
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(rec, dict) or rec.get("schema") != STAGE_SCHEMA or rec.get("stage") != name:
            return False
        if rec.get("identity") != self.identity:
            raise RuntimeError(f"{f}: written under another run identity; refusing to reuse or overwrite it")
        members = rec.get("members")
        if not isinstance(members, dict) or set(members) != {self.key(m) for m in required}:
            return False
        for member, digest in members.items():
            if not (isinstance(digest, str) and len(digest) == 64 and set(digest) <= _HEX):
                return False
            p = Path(member) if os.path.isabs(member) else self.root / member
            if not p.is_file() or file_sha256(p) != digest:
                return False
        return True

    def commit(self, name: str, members: list[str | os.PathLike], extra: dict | None = None) -> dict:
        if not members:
            raise ValueError("a stage needs at least one member")
        digests = {self.key(m): file_sha256(m) for m in members}
        rec = {"schema": STAGE_SCHEMA, "stage": name, "identity": self.identity, "members": digests, **(extra or {})}
        atomic_write_json(self.receipt(name), rec)
        return rec


def canvas_payload_sha256(mm, chunk: int = 64) -> str:
    """SHA-256 of the canvas memmap payload (all rows in order, C-contiguous float32 bytes; header excluded)."""
    import hashlib

    import numpy as np
    h = hashlib.sha256()
    for i in range(0, mm.shape[0], chunk):
        h.update(np.ascontiguousarray(mm[i:i + chunk]).tobytes())
    return h.hexdigest()
