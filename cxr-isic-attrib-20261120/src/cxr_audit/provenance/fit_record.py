"""Fit records for every neural fit (pretraining, LR selection, full-train, cross-fit, detector, qualification).

One JSON per fit, written atomically next to its checkpoint: identity (stage, cell, seed, fold, learning rate),
backend and numeric environment (``cxr_audit.models.determinism.numeric_environment``), configuration hashes,
input and output hashes, selected epoch, metrics, timings, resume attempts and git state.
Standard library only, so the Modal local client can read these records without torch.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from cxr_audit.provenance.hashing import is_sha256
from cxr_audit.provenance.status import utc_now, write_json_atomic

FIT_RECORD_SCHEMA = "cxr_audit.fit_record/1"
ROLES = ("qualify", "pretrain", "lr_select", "full", "crossfit", "detector")   # the bridge was dropped (PI, 18 Oct 2026)
BACKENDS = ("workstation", "modal", "colab")
STATUSES = ("started", "completed", "failed", "interrupted")


def fit_id(stage: str, cell_or_backbone: str, seed: int, *, fold: int | None = None,
           learning_rate: float | None = None) -> str:
    """Deterministic fit identifier, e.g. ``S08-cnxt_grid-s17-f3`` or ``S06-rn50_gap-s17-lr3e-05``."""

    parts = [stage, cell_or_backbone, f"s{int(seed)}"]
    if fold is not None:
        parts.append(f"f{int(fold)}")
    if learning_rate is not None:
        parts.append(f"lr{learning_rate:.0e}")
    return "-".join(parts)


@dataclass
class FitRecord:
    fit_id: str
    stage: str
    role: str
    backend: str
    seed: int
    cell_id: str | None = None
    backbone: str | None = None
    fold: int | None = None
    learning_rate: float | None = None
    status: str = "started"
    created_utc: str = field(default_factory=utc_now)
    finished_utc: str | None = None
    config_hashes: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    selected_epoch: int | None = None
    epochs_run: int | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    numeric_environment: dict[str, Any] = field(default_factory=dict)
    git: dict[str, Any] = field(default_factory=dict)
    resume: dict[str, Any] = field(default_factory=lambda: {"attempts": 1})
    timings: dict[str, Any] = field(default_factory=dict)
    run_id: str | None = None
    spec: dict[str, Any] = field(default_factory=dict)            # the fit spec as planned (fine-tunes; no row keys)
    backend_facts: dict[str, Any] = field(default_factory=dict)   # e.g. the Modal image and task ids
    schema: str = FIT_RECORD_SCHEMA

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"role {self.role!r} not in {ROLES}")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend {self.backend!r} not in {BACKENDS}")
        if self.status not in STATUSES:
            raise ValueError(f"status {self.status!r} not in {STATUSES}")
        for name, digest in {**self.inputs, **self.outputs}.items():
            if not is_sha256(digest):
                raise ValueError(f"{name}: {digest!r} is not a lower-case SHA-256")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FitRecord:
        if data.get("schema") != FIT_RECORD_SCHEMA:
            raise ValueError(f"unexpected fit-record schema {data.get('schema')!r}")
        return cls(**data)

    def write(self, path: str | os.PathLike[str]) -> Path:
        return write_json_atomic(path, self.to_dict())

    def finish(self, status: str = "completed") -> FitRecord:
        self.status = status
        self.finished_utc = utc_now()
        self.__post_init__()
        return self


def read_fit_record(path: str | os.PathLike[str]) -> FitRecord:
    with open(path, encoding="utf-8") as handle:
        return FitRecord.from_dict(json.load(handle))
