"""Shared helpers of the S11-S17 stage I/O: the run context, frame and transition serialisation, decisions."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cxr_audit.stageio.contract import (
    ContractError,
    FeatureSpec,
    Registry,
    load_registry,
)
from cxr_audit.stageio.layout import Layout

DATASET = "padchest_gr"
CORE_HEAD = "Y_pcgr_core"
PRIMARY_SEED = 17


@dataclass(frozen=True)
class Context:
    layout: Layout
    synthetic: bool
    registry: Registry

    @property
    def root(self) -> Path:
        return self.layout.root


def context(options: Mapping[str, Any]) -> Context:
    """The run context. Synthetic mode is explicit and verified (:func:`cxr_audit.stageio.synthetic.allow_synthetic`),
    and every freeze marker already in the run root must record the same mode
    (:func:`cxr_audit.stageio.freeze.require_freeze_mode`), so no stage reaches a sealed partition across modes."""

    from cxr_audit.stageio.freeze import require_freeze_mode
    from cxr_audit.stageio.synthetic import allow_synthetic

    layout = Layout.from_options(dict(options))
    if not layout.root.is_dir():
        raise ContractError(f"run root {layout.root} does not exist")
    ctx = Context(layout, allow_synthetic(layout), load_registry())
    require_freeze_mode(ctx)
    return ctx


def require(options: Mapping[str, Any], *names: str) -> None:
    missing = [n for n in names if options.get(n) is None]
    if missing:
        raise ValueError(f"missing option(s): {', '.join('--' + m.replace('_', '-') for m in missing)}")


def transition_targets(reg: Registry) -> tuple[FeatureSpec, ...]:
    return tuple(f for f in reg.features if f.transition_target)


# --- frames ---------------------------------------------------------------------------------------------------------

def write_frame(path: Path, sample_ids: Sequence[str], columns: Mapping[str, Sequence[Any]],
                meta: Mapping[str, Any] | None = None) -> Path:
    """Parquet with ``sample_id`` first; float columns as float64 (NaN where undefined); a JSON metadata block."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    cols: dict[str, Any] = {"sample_id": pa.array(list(sample_ids), pa.string())}
    for name, values in columns.items():
        arr = np.asarray(values)
        cols[name] = pa.array(arr.astype(np.float64) if arr.dtype.kind in "fiu" else list(arr))
    table = pa.table(cols).replace_schema_metadata({"cxr_audit": json.dumps(dict(meta or {}), sort_keys=True)})
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
    return path


def read_frame(path: Path):
    import pyarrow.parquet as pq

    if not path.is_file():
        raise ContractError(f"{path} is missing: run the producing stage first")
    return pq.read_table(path).to_pandas()


# --- transitions ----------------------------------------------------------------------------------------------------

def save_transition(path: Path, t) -> Path:
    """One frozen :class:`~cxr_audit.transition.ridge.Transition` as an ``.npz`` (no pickles)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    c, s = t.coords, t.scaling
    arrays = {"keep": c.keep, "mu_a": c.mu, "sd_a": c.sd, "V": c.V, "mu_b": s.mu, "s_b": s.s, "constant": s.constant,
              "W": t.W, "c": t.c, "lam": t.lam,
              "inner_scores": t.inner_scores if t.inner_scores is not None else np.zeros((0, 0))}
    meta = {"k_raw": c.k_raw, "explained": c.explained, "cap_binds": c.cap_binds, "kinds": list(s.kinds),
            "transforms": list(s.transforms), "excluded_targets": {str(k): v for k, v in t.excluded_targets.items()}}
    with path.open("wb") as fh:
        np.savez(fh, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    return path


def load_transition(path: Path):
    from cxr_audit.transition.preprocess import Coordinates
    from cxr_audit.transition.ridge import TargetScaling, Transition

    if not path.is_file():
        raise ContractError(f"{path} is missing: run S12 first")
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    coords = Coordinates(k_raw=int(meta["k_raw"]), keep=z["keep"], mu=z["mu_a"], sd=z["sd_a"], V=z["V"],
                         explained=float(meta["explained"]), cap_binds=bool(meta["cap_binds"]))
    scaling = TargetScaling(kinds=tuple(meta["kinds"]), transforms=tuple(meta["transforms"]), mu=z["mu_b"],
                            s=z["s_b"], constant=z["constant"])
    inner = z["inner_scores"]
    return Transition(coords=coords, scaling=scaling, W=z["W"], c=z["c"], lam=z["lam"],
                      excluded_targets={int(k): v for k, v in meta["excluded_targets"].items()},
                      inner_scores=inner if inner.size else None)


# --- calibration and decisions (SPECIFICATION.md §8.4) --------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature ``T > 0`` minimising the log loss of ``sigmoid(logit / T)`` (bounded search on ``log T``)."""

    from scipy.optimize import minimize_scalar

    z, y = np.asarray(logits, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def loss(log_t):
        p = np.clip(_sigmoid(z / np.exp(log_t)), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    res = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20.0)), method="bounded",
                          options={"xatol": 1e-8})
    return float(np.exp(res.x))


def calibrated(logits: np.ndarray, temperature: float) -> np.ndarray:
    return _sigmoid(np.asarray(logits, dtype=np.float64) / temperature)


def max_f1_threshold(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """``t`` maximising F1 of ``1[p >= t]`` over the observed scores; ties go to the larger threshold."""

    p, y = np.asarray(p, dtype=np.float64), np.asarray(y).astype(int)
    best_t, best_f1 = float("nan"), -1.0
    for t in np.unique(p):
        d = p >= t
        tp, fp, fn = int((d & (y == 1)).sum()), int((d & (y == 0)).sum()), int((~d & (y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 >= best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1
