"""Randomisation and permutation controls (ADR-0004 decision 9; SPECIFICATION.md §13.5.5; ``configs/v4/audits.yaml``
``controls``): a randomly initialised encoder, T fitted on permuted B, and the symbolic chain rerun on permuted
consequents. All on seed 17 and every cell, computed after Freeze 3 from frozen inputs, descriptive, and never
altering a rulebook, a gate or a tier.

Implementation readings (to confirm): "rows of B permuted across train patients" permutes study rows of ``(B, M)``
jointly against A; the permuted-consequent control permutes the out-of-fold decisions across the discovery anchor
patients; seeds default to 20260924 (``configs/v4/audits.yaml``, ``[proposed]``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

SECTION = "§13.5.5 Randomization and permutation controls (D29)"
CONTROL_SEED = 20260924
N_PERMUTATIONS = 200


@dataclass
class NullSummary:
    values: np.ndarray
    observed: float | None

    def to_dict(self) -> dict[str, Any]:
        v = self.values[np.isfinite(self.values)]
        out: dict[str, Any] = {"n": int(self.values.size), "n_valid": int(v.size)}
        if v.size:
            out.update(mean=float(v.mean()), q05=float(np.quantile(v, 0.05)), q95=float(np.quantile(v, 0.95)),
                       max=float(v.max()))
        if self.observed is not None and v.size:
            out["observed"] = float(self.observed)
            out["share_null_at_or_above_observed"] = float((v >= self.observed).mean())
        return out


def random_encoder(cell_id: str, n_heads: int, seed: int = CONTROL_SEED):
    """The cell's architecture with random initialisation (no ImageNet, CheXpert or fine-tuning; default BatchNorm
    running statistics), in eval mode."""

    import torch

    from cxr_audit.models.factory import build_cell

    torch.manual_seed(seed)
    return build_cell(cell_id, n_heads, weights_path=None).eval()


def random_encoder_control(cell_id: str, n_heads: int, *, rho_fn: Callable[[Any], float],
                           seed: int = CONTROL_SEED) -> dict[str, Any]:
    """``rho_fn(model)`` runs the frozen chain (A extraction, full-train T on train rows, rho on test)."""

    return {"cell_id": cell_id, "seed": seed, "rho": float(rho_fn(random_encoder(cell_id, n_heads, seed)))}


def permuted_b_control(A: np.ndarray, B: np.ndarray, M: np.ndarray, groups: np.ndarray, kinds: Sequence[str], *,
                       rho_fn: Callable[[Any], float], observed: float | None = None,
                       n_permutations: int = N_PERMUTATIONS, seed: int = CONTROL_SEED,
                       fit_kwargs: Mapping[str, Any] | None = None) -> NullSummary:
    """Refit the full-train T with the rows of ``(B, M)`` permuted against A; ``rho_fn(T)`` scores it on test against
    the true reference."""

    from cxr_audit.transition.ridge import fit_transition

    rng = np.random.default_rng(seed)
    B, M = np.asarray(B), np.asarray(M)
    vals = np.empty(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(B.shape[0])
        t = fit_transition(A, B[perm], M[perm], groups, kinds, salt=f"permB{i}|inner", **(fit_kwargs or {}))
        vals[i] = rho_fn(t)
    return NullSummary(vals, observed)


def permuted_label_control(decisions: np.ndarray, *, chain_fn: Callable[[np.ndarray], Mapping[str, float]],
                           observed: Mapping[str, float] | None = None, n_permutations: int = N_PERMUTATIONS,
                           seed: int = CONTROL_SEED) -> dict[str, NullSummary]:
    """Rerun the symbolic chain (cut-points, discovery, list learner, frozen certification with the true pooled
    validation decisions) on out-of-fold decisions permuted across the discovery anchors; ``chain_fn`` returns the
    summary statistics (e.g. tier counts, test balanced fidelity) of one rerun."""

    rng = np.random.default_rng(seed)
    d = np.asarray(decisions)
    runs = [dict(chain_fn(d[rng.permutation(d.size)])) for _ in range(n_permutations)]
    keys = sorted({k for r in runs for k in r})
    return {k: NullSummary(np.array([float(r.get(k, np.nan)) for r in runs]),
                           None if observed is None else observed.get(k)) for k in keys}
