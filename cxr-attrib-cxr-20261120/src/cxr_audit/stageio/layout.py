"""Run-root layout of the S11-S17 artifacts (SPECIFICATION.md §14: ``artifacts/<run_id>/`` with ``contracts/``,
``canvases/``, ``checkpoints/``, ``formal/``, ``transitions/``, ``crossfit/``, ``reconstructed/``, ``thresholds/``,
``granules/``, ``rules/<cell>/seed<s>/<head>/``, ``etm/``, ``audits/`` and ``metrics/``; the results record of the
draft S19 schema lives in ``results/``).

Implementation readings (to confirm): the S02 canvas caches (stream 1's local cache format) and the S06 (selected,
seed 17), S07 and S08 fit folders (stream 2's native ``/runs/<run_id>/<fit_id>/`` folders, verified and copied as they
are; :mod:`cxr_audit.stageio.selection`) live at
:meth:`Layout.canvas_dir`, :meth:`Layout.etm_canvas_dir` and :meth:`Layout.fit_dir`, the locations the S11, S15 and
S17 adapters read (:mod:`cxr_audit.stageio.inputs`).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap", "rn50_gap_v3ref")
FOLDS = tuple(range(5))
OUTCOME_KINDS = ("B", "Y", "reference_geometry")


def run_root(run_id: str | None = None, run_root: str | os.PathLike[str] | None = None) -> Path:
    """``--run-root`` when given, else ``artifacts/<run_id>`` under the repository (as the CLI's ``status``)."""

    if run_root:
        return Path(run_root)
    if not run_id:
        raise ValueError("--run-id or --run-root is required")
    from cxr_audit.config import repo_root

    return repo_root() / "artifacts" / run_id


def fit_id(cell: str, seed: int, fit: str, *, slots: Any = None) -> str:
    """Stream 2's fit id of one slot (``provenance.fit_record.fit_id``; stream-2 review of 435d1c6, finding 3), through
    :func:`cxr_audit.stageio.selection.resolve_fit_id`: ``S07-<cell>-s<seed>`` for a full-train fit and
    ``S08-<cell>-s<seed>-f<k>`` for the fit trained without outer fold ``k`` (the stage names ``fold<k>`` map to
    ``f<k>`` here only), except the selection-seed full slot of a factorial cell, which is the selected S06 fit
    ``S06-<cell>-s17-lr<x>`` and resolves only through ``slots``, the marker-bound selection
    ``selection.read_bound_selection`` returns (or its ``slots``, ``selection.bound_slots``); without it that slot is
    refused, never named ``S07-<cell>-s17`` (integrator disposition
    ``requests/20261022_S3_seed17_selected_S06_identity_disposition.md``). A plain mapping is refused for every slot."""

    from cxr_audit.stageio.selection import resolve_fit_id

    return resolve_fit_id(cell, seed, fit, slots=slots)


@dataclass(frozen=True)
class Layout:
    root: Path

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> Layout:
        return cls(run_root(options.get("run_id"), options.get("run_root")))

    # S01 contract and S02/S10 inputs
    def contract(self, dataset: str, kind: str) -> Path:
        """The non-outcome contract files (master manifest, allocations); outcomes are :meth:`outcome`."""

        names = {"allocations": "train_allocations.parquet", "allocations_manifest": "train_allocations.manifest.json",
                 "manifest": f"B_{dataset}.manifest.json"}
        return self.root / "contracts" / names[kind]

    def outcome(self, dataset: str, kind: str, partition: str) -> Path:
        """One partition's outcome payload: ``contracts/<partition>/{B,Y,reference_geometry}_<dataset>.parquet``."""

        if kind not in OUTCOME_KINDS:
            raise KeyError(kind)
        return self.root / "contracts" / partition / f"{kind}_{dataset}.parquet"

    def canvas_dir(self, dataset: str, partition: str) -> Path:
        return self.root / "canvases" / dataset / partition

    def etm_canvas_dir(self, dataset: str, partition: str) -> Path:
        """The §10.1 ETM-renderer cache (long side 480 on a zero-padded 512 canvas) of one partition."""

        return self.root / "canvases" / dataset / "etm" / partition

    def fit_dir(self, fit_id: str) -> Path:
        """Stream 2's completed fit folder (``best_weights.pt``, its sidecar, ``fit_record.json``) of one fit id."""

        return self.root / "checkpoints" / fit_id

    # S11-S17 outputs
    def latent(self, cell: str, seed: int, fit: str, cohort: str) -> Path:
        from cxr_audit.extract.latents import latent_path

        return latent_path(self.root, cell, seed, fit, cohort)

    def transition(self, cell: str, seed: int, fit: str) -> Path:
        return self.root / "transitions" / cell / f"seed{seed}" / fit / "transition.npz"

    def crossfit(self, cell: str, seed: int) -> Path:
        return self.root / "crossfit" / cell / f"seed{seed}"

    def reconstructed(self, cell: str, seed: int, cohort: str) -> Path:
        return self.root / "reconstructed" / cell / f"seed{seed}" / f"Bhat_{cohort}.parquet"

    def thresholds(self, cell: str, seed: int) -> Path:
        return self.root / "thresholds" / cell / f"seed{seed}" / "thresholds.json"

    def granules(self, cell: str, seed: int, head: str) -> Path:
        return self.root / "granules" / cell / f"seed{seed}" / head

    def rules(self, cell: str, seed: int, head: str) -> Path:
        return self.root / "rules" / cell / f"seed{seed}" / head

    def etm(self, cell: str, seed: int) -> Path:
        return self.root / "etm" / cell / f"seed{seed}"

    def metrics(self, split: str) -> Path:
        return self.root / "metrics" / split

    def audits(self, cell: str, seed: int) -> Path:
        return self.root / "audits" / cell / f"seed{seed}"

    def results(self) -> Path:
        return self.root / "results"


def jsonable(obj: Any) -> Any:
    """NumPy scalars and arrays to Python values, tuples to lists and non-finite floats to ``null`` (the NE value)."""

    import math

    import numpy as np

    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path: str | os.PathLike[str], obj: Any) -> Path:
    """Canonical, deterministic JSON (sorted keys, two-space indent, LF; NaN as ``null``), written atomically."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(jsonable(obj), indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def read_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
