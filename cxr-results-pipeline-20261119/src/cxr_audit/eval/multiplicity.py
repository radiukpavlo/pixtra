"""Multiplicity (SPECIFICATION.md §13.3 "Tests, multiplicity and the ablation matrix"; ADR-0004 decisions 8 and 37):
fixed-sequence H1 then H2 at alpha 0.05 without correction; Benjamini-Hochberg at q = 0.05 within each prespecified
family F1-F8, with no merged ranking across families. Family F6 holds the four factorial contrasts other than H2 and
key secondary estimand 9 (lower bound of rho(cnxt_grid) > 0; D55). A named descriptive analysis
(:data:`DESCRIPTIVE_ONLY`) never enters a family: :func:`benjamini_hochberg` refuses a member whose name (as a string,
ignoring case) contains one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

Q = 0.05
FAMILY_F6 = ("backbone_contrast_cnxt_grid_vs_rn50_grid", "backbone_contrast_cnxt_gap_vs_rn50_gap",
             "bottleneck_contrast_rn50", "interaction", "superiority_over_mean_cnxt_grid")
# PI decision A7-SCI-20261022-K40 (DQ4; SPEC §9.5): the unprojected symbolic sensitivity (S17 decision frames and route
# accounting recomputed from the unprojected values) is a named descriptive sensitivity outside Benjamini-Hochberg.
# Only S17 reports it so far. S16 pooled-validation certification does not report it yet (SPEC §9.5 and K40 recompute
# the decision frames and route accounting), so that part is held under R3 of the Codex review of ec6e489; whether S16
# must report it is Stream 3's own scope question to the integrator.
UNPROJECTED_SENSITIVITY = "unprojected_symbolic_sensitivity"
# PI FINAL 1426 (option A; implementation contract v1, clause 3): the decision-conditioned presence reference of S17
# (:mod:`cxr_audit.eval.presence_reference`) is descriptive only, so no Benjamini-Hochberg family may hold it.
PRESENCE_REFERENCE = "presence_reference"
DESCRIPTIVE_ONLY = (UNPROJECTED_SENSITIVITY, PRESENCE_REFERENCE)


@dataclass(frozen=True)
class BHResult:
    names: tuple[str, ...]
    p_values: np.ndarray
    adjusted: np.ndarray            # BH-adjusted p-values (step-up, monotone, capped at 1)
    rejected: np.ndarray            # bool

    def to_dict(self) -> dict:
        return {n: {"p": float(p), "p_bh": float(a), "rejected": bool(r)}
                for n, p, a, r in zip(self.names, self.p_values, self.adjusted, self.rejected, strict=True)}


def benjamini_hochberg(p_values: Sequence[float], q: float = Q, names: Sequence[str] | None = None) -> BHResult:
    """Benjamini-Hochberg step-up within one family.

    A NaN p-value (an ``NE`` test) is never rejected and still counts toward the family size, entering the ranking as
    p = 1 (PI decision A7-SCI-20261022-K13, SPEC §13.3).
    """

    p = np.asarray(p_values, dtype=np.float64)
    names = tuple(names) if names is not None else tuple(str(i) for i in range(p.size))
    if len(names) != p.size:
        raise ValueError("one name per p-value")
    descriptive = [n for n in names if any(token.lower() in str(n).lower() for token in DESCRIPTIVE_ONLY)]
    if descriptive:
        raise ValueError(f"a named descriptive analysis never enters a Benjamini-Hochberg family: {descriptive}")
    adj = np.full(p.size, np.nan)
    rej = np.zeros(p.size, dtype=bool)
    finite = np.isfinite(p)
    if ((p[finite] < 0) | (p[finite] > 1)).any():
        raise ValueError("p-values must lie in [0, 1]")
    m = p.size
    if m:
        pr = np.where(finite, p, 1.0)
        order = np.argsort(pr, kind="stable")
        ranked = pr[order] * m / np.arange(1, m + 1)
        adj[order] = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
        passing = np.flatnonzero(pr[order] <= q * np.arange(1, m + 1) / m)
        if passing.size:
            rej[order[: passing.max() + 1]] = True
        rej &= finite
        adj[~finite] = np.nan
    return BHResult(names=names, p_values=p, adjusted=adj, rejected=rej)


@dataclass(frozen=True)
class SequenceResult:
    h1_accepted: bool
    h2_tested: bool
    h2_accepted: bool | None


def fixed_sequence(h1_lower: float, h2_lower: float | None, h1_threshold: float = 0.10,
                   h2_threshold: float = 0.0) -> SequenceResult:
    """H1: 95 % lower bound of rho(cnxt_grid) > 0.10; H2 only if H1 holds: lower bound of delta rho > 0 (D28).

    An ``NE`` lower bound (NaN) does not accept a hypothesis.
    """

    h1 = bool(np.isfinite(h1_lower) and h1_lower > h1_threshold)
    if not h1:
        return SequenceResult(h1_accepted=False, h2_tested=False, h2_accepted=None)
    h2 = bool(h2_lower is not None and np.isfinite(h2_lower) and h2_lower > h2_threshold)
    return SequenceResult(h1_accepted=True, h2_tested=True, h2_accepted=h2)


def bh_by_family(families: Mapping[str, Mapping[str, float]], q: float = Q) -> dict[str, BHResult]:
    """Apply BH separately to each family (``{family: {test name: p}}``); never across families."""

    return {fam: benjamini_hochberg(list(tests.values()), q, list(tests)) for fam, tests in families.items()}
