"""Serialized transition payloads and their load parity for the G3 rule freeze and inference (G3 design R5 4.3, 4.4).

One ``.npz`` per transition (``T_full.npz``, ``t_f<f>.npz``, ``T_k<k>.npz``) holds exactly the fields below; it is
written without pickling and read with ``allow_pickle=False``:

    keep (int64), lat_mu, lat_sd (float64, len keep), V (float64, len keep x r), W (float64, r x l, NaN columns for
    unfitted targets), c (float64, l), tgt_mu, tgt_s (float64, l), fitted (bool, l), lam (float64, l),
    targets (the l target names), a_dim (int), cell, fit_rows_sha256, a_sha256.

The loader reconstructs ``predict(A) = tgt_inv((((A[:, keep] - lat_mu) / lat_sd) @ V) @ nan_to_num(W) + c)`` with
unfitted targets NaN, which is pilot ``transition.RidgeFit.predict`` in original B units. The kept-coordinate
``operator()`` is not used for inference. Nothing here imports torch.
"""
from __future__ import annotations

import hashlib
import io
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

FIELDS = ("keep", "lat_mu", "lat_sd", "V", "W", "c", "tgt_mu", "tgt_s", "fitted", "lam", "targets", "a_dim", "cell",
          "fit_rows_sha256", "a_sha256")
LOAD_PARITY_TOL = 1e-12
P_RIDGE_PARITY_TOL = 1e-10


class PayloadError(ValueError):
    """A payload is malformed, mismatched or fails parity; the message holds no identifier."""


def ordered_ids_sha256(ids: Sequence[str]) -> str:
    """sha256 of the ordered sample IDs, each followed by LF (UTF-8)."""
    return hashlib.sha256("".join(f"{s}\n" for s in ids).encode("utf-8")).hexdigest()


def payload_from_fit(fit: Any, *, targets: Sequence[str], a_dim: int, cell: str, fit_row_ids: Sequence[str],
                     a_sha256: str) -> dict[str, Any]:
    """The payload fields of a pilot ``RidgeFit`` (prep: keep, mu, sd, V; tprep: mu, s; W, c, fitted, lam)."""
    p, t = fit.prep, fit.tprep
    payload = {"keep": np.asarray(p.keep, dtype=np.int64), "lat_mu": np.asarray(p.mu, dtype=np.float64),
               "lat_sd": np.asarray(p.sd, dtype=np.float64), "V": np.asarray(p.V, dtype=np.float64),
               "W": np.asarray(fit.W, dtype=np.float64), "c": np.asarray(fit.c, dtype=np.float64),
               "tgt_mu": np.asarray(t.mu, dtype=np.float64), "tgt_s": np.asarray(t.s, dtype=np.float64),
               "fitted": np.asarray(fit.fitted, dtype=bool), "lam": np.asarray(fit.lam, dtype=np.float64),
               "targets": np.asarray(list(targets), dtype=str), "a_dim": int(a_dim), "cell": str(cell),
               "fit_rows_sha256": ordered_ids_sha256(fit_row_ids), "a_sha256": str(a_sha256)}
    check_payload(payload)
    return payload


def check_payload(pl: dict[str, Any]) -> None:
    """Exact field set, dtypes and consistent shapes."""
    if set(pl) != set(FIELDS):
        raise PayloadError("payload fields")
    keep, V, W = pl["keep"], pl["V"], pl["W"]
    k, l = len(keep), len(pl["targets"])
    ok = (keep.dtype == np.int64 and keep.ndim == 1 and V.dtype == np.float64 and V.ndim == 2 and V.shape[0] == k
          and W.dtype == np.float64 and W.shape == (V.shape[1], l) and pl["fitted"].dtype == bool
          and all(pl[f].dtype == np.float64 and pl[f].shape == (k,) for f in ("lat_mu", "lat_sd"))
          and all(pl[f].dtype == np.float64 and pl[f].shape == (l,) for f in ("c", "tgt_mu", "tgt_s", "lam"))
          and pl["fitted"].shape == (l,) and isinstance(pl["a_dim"], int) and pl["a_dim"] > 0
          and (k == 0 or (int(keep.min()) >= 0 and int(keep.max()) < pl["a_dim"]))
          and len(set(pl["targets"].tolist())) == l
          and all(isinstance(pl[f], str) and pl[f] for f in ("cell", "fit_rows_sha256", "a_sha256"))
          and bool(np.isfinite(V).all()) and bool(np.isfinite(pl["lat_sd"]).all()) and bool((pl["lat_sd"] > 0).all())
          and bool(np.isfinite(W[:, pl["fitted"]]).all()) and bool(np.isfinite(pl["c"][pl["fitted"]]).all())
          and bool(np.isfinite(pl["lat_mu"]).all())
          and bool(np.isfinite(pl["tgt_mu"][pl["fitted"]]).all()) and bool(np.isfinite(pl["tgt_s"][pl["fitted"]]).all())
          and bool((pl["tgt_s"][pl["fitted"]] != 0).all()))
    if not ok:
        raise PayloadError("payload shapes or dtypes")


def save_payload(path: str | os.PathLike, pl: dict[str, Any]) -> str:
    """Write the payload atomically (no pickling); return the file's sha256."""
    check_payload(pl)
    arrays = {f: (np.asarray(pl[f]) if f not in ("a_dim", "cell", "fit_rows_sha256", "a_sha256")
                  else np.asarray(pl[f], dtype=np.int64 if f == "a_dim" else str)) for f in FIELDS}
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, path)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def load_payload(path: str | os.PathLike, expected_sha256: str | None = None) -> dict[str, Any]:
    """Read a payload with ``allow_pickle=False``; refuse a hash mismatch or any other field set."""
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise PayloadError("payload sha256")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if set(z.files) != set(FIELDS):
            raise PayloadError("payload fields")
        pl = {f: z[f] for f in FIELDS}
    pl["a_dim"] = int(pl["a_dim"])
    for f in ("cell", "fit_rows_sha256", "a_sha256"):
        pl[f] = str(pl[f])
    check_payload(pl)
    return pl


def predict(pl: dict[str, Any], A: np.ndarray) -> np.ndarray:
    """B-hat in original units; unfitted targets NaN. The A width must equal ``a_dim``."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] != pl["a_dim"]:
        raise PayloadError("A width differs from a_dim")
    Z = ((A[:, pl["keep"]] - pl["lat_mu"]) / pl["lat_sd"]) @ pl["V"]
    out = (Z @ np.nan_to_num(pl["W"]) + pl["c"]) * pl["tgt_s"] + pl["tgt_mu"]
    out[:, ~pl["fitted"]] = np.nan
    return out


def parity(pred: np.ndarray, ref: np.ndarray, tol: float, fitted: np.ndarray | None = None) -> dict[str, Any]:
    """PASS only when neither array holds an infinity, the NaN masks are identical (and, with ``fitted``, equal the
    intended mask: every unfitted column all NaN, every fitted column all finite), and every finite prediction is
    within ``tol`` of its reference (Codex review 130000Z M2)."""
    pred, ref = np.asarray(pred, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    out = {"max_abs_diff": None, "nan_pattern_equal": False, "infinite": None, "intended_nan_mask": None, "tol": tol,
           "verdict": "FAIL"}
    if pred.shape != ref.shape:
        return out
    out["infinite"] = bool(np.isinf(pred).any() or np.isinf(ref).any())
    nan_p, nan_r = np.isnan(pred), np.isnan(ref)
    out["nan_pattern_equal"] = bool(np.array_equal(nan_p, nan_r))
    if fitted is not None:
        fitted = np.asarray(fitted, dtype=bool)
        intended = np.zeros(pred.shape, dtype=bool)
        if pred.ndim == 2 and fitted.shape == (pred.shape[1],):
            intended[:, ~fitted] = True
            out["intended_nan_mask"] = bool(np.array_equal(nan_p, intended))
        else:
            out["intended_nan_mask"] = False
    if out["infinite"] or not out["nan_pattern_equal"] or out["intended_nan_mask"] is False:
        return out
    fin = ~nan_p
    out["max_abs_diff"] = float(np.max(np.abs(pred[fin] - ref[fin]))) if fin.any() else 0.0
    out["verdict"] = "PASS" if out["max_abs_diff"] <= tol else "FAIL"
    return out


def load_parity(path: str | os.PathLike, sha256: str, fit: Any, A: np.ndarray, row_ids: Sequence[str],
                expected_row_ids: Sequence[str], tol: float = LOAD_PARITY_TOL) -> dict[str, Any]:
    """Design 4.4: the loaded payload's predictions on A equal the in-memory ``fit.predict(A)`` (``tol`` 1e-12 for
    T and t_f; pass s05's saved P_ridge as ``fit`` through :class:`SavedPrediction` with 1e-10 for T_k), the A width
    equals ``a_dim`` and the row order equals the expected order (ordered-ID hash)."""
    pl = load_payload(path, sha256)
    rows_ok = ordered_ids_sha256(row_ids) == ordered_ids_sha256(expected_row_ids)
    res = parity(predict(pl, A), fit.predict(A), tol, fitted=pl["fitted"])
    res.update({"payload_sha256": sha256, "a_dim": pl["a_dim"], "a_width": int(np.asarray(A).shape[1]),
                "rows_sha256": ordered_ids_sha256(row_ids), "rows_equal": rows_ok})
    if not rows_ok or res["a_width"] != pl["a_dim"]:
        res["verdict"] = "FAIL"
    return res


class SavedPrediction:
    """Adapter so a saved prediction matrix (s05 ``P_ridge.npy``) can stand in for ``fit.predict`` on its own A."""

    def __init__(self, P: np.ndarray) -> None:
        self.P = np.asarray(P, dtype=np.float64)

    def predict(self, A: np.ndarray) -> np.ndarray:
        if np.asarray(A).shape[0] != self.P.shape[0]:
            raise PayloadError("row count differs from the saved prediction")
        return self.P
