"""SEMTRA symbolic-audit layer for the CXR pilot (SPECIFICATION.md 3.0.0, Sections 11 and 13.2).

The module turns reconstructed semantics into symbols, discovers variable-precision rough-set
rules, gates them independently, routes inputs and computes the route metrics:

* :func:`fit_discretizer` / :func:`apply_cuts` -- Section 11.3 and the exact WEDD profile
  ``wedd_gaussian_mm_v1`` (E12-E14) with its registered comparators ``wedd_uniform_mm_v1``,
  ``entropy_only_v1`` and ``three_quantile_v1`` (``registry/semantic_registry.yaml``,
  ``discretization_profiles``).
* :func:`bootstrap_stability` -- the P5 patient-cluster recurrence gate of Section 11.4, and
  :func:`per_object_stability` for the four-of-five fold-mapper test.
* :func:`fit_boolean_thresholds` / :func:`boolean_states` -- Section 11.3 item 3.
* :func:`discover_rules` -- Section 11.5 (E15, discovery tiers of Decision D11, greedy
  constrained reduction); :func:`rough_set_approximations` gives the positive-region diagnostic.
* :func:`gate_rules` -- Section 11.6 independent eligibility gate.
* :func:`route` -- Section 11.7 inference routes, soft matching (E16) and reason codes
  (``registry/reason_codes.yaml``).
* :func:`rule_metrics` -- Section 13.2, E18-E20, the conflict-encounter rate and the audit tax.

Everything is deterministic NumPy/SciPy; no pandas, no randomness except the seeded bootstrap.
Symbols are non-negative integers; ``-1`` (:data:`UNAVAILABLE`) is the state ``?`` and never a
literal.  Consequents are non-negative integers (``d_model`` classes).

Pilot choices where the specification leaves freedom (each is repeated at the function):

1. WEDD bandwidth, SD and IQR are computed on the members of the node being split (E13 is
   written for "a current node containing n eligible anchor objects"); SD uses ``ddof=1`` and the
   IQR uses NumPy's linear percentile.
2. The information-gain filter (``gain >= min_gain_bits``) is part of candidate validity, so
   the min-max normalisation of E14 runs over candidates that satisfy both the support and the
   gain requirement.
3. Best-first priority is the node's contribution to the total conditional-entropy reduction,
   ``(n_node / N) * gain`` of its best candidate; equal priorities go to the lexicographically
   smaller node path (root ``"0"``, children ``path + "L"`` / ``path + "R"``).
4. ``three_quantile_v1`` uses ``numpy.quantile`` (linear) at 1/3 and 2/3, removes duplicates and
   then, because comparators run "under identical support and bin limits", drops (in ascending
   order) any cut that would leave a bin with fewer than ``min_leaf`` objects.
5. Rows whose value or decision is non-finite are excluded from fitting (reported as
   ``n_excluded``); bootstrap resampling draws clusters among the rows that remain.
6. "Support" is never unlabelled: ranking, reduction tie-breaks and soft-candidate ordering use
   ``joint_n`` (anchors matching antecedent and consequent), with ``antecedent_n`` stored beside.
7. The Boolean uncertain band is centred on the Youden threshold: ``delta`` is the midpoint
   between the k-th and the next strictly larger distance ``|p - theta|`` with
   ``k = ceil(0.20 n)``, so the open band ``(theta - delta, theta + delta)`` that
   :func:`boolean_states` labels uncertain holds the ``k`` selection scores nearest to ``theta``
   (plus exact distance ties).
8. The only stage at which eligible rules "fire" in this router is exact matching, so the
   conflict-encounter flag equals the conflict route here; both are still computed separately.
9. E18-E20 use the inference-processed inputs (attempted minus ``QC_ABSTAIN``) as ``N``; route
   shares partition the attempted inputs.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import xlogy

__all__ = [
    "ELIGIBLE",
    "PROFILES",
    "REASON_CODE_ROUTE",
    "ROUTES",
    "TIER_STRICT",
    "TIER_VARIABLE_PRECISION",
    "UNAVAILABLE",
    "apply_cuts",
    "boolean_states",
    "bootstrap_stability",
    "discover_rules",
    "empty_rulebook_report",
    "fit_boolean_thresholds",
    "fit_discretizer",
    "gate_rules",
    "per_object_stability",
    "rough_set_approximations",
    "route",
    "rule_metrics",
    "rulebook_summary",
    "wilson_interval",
]

SPEC_VERSION = "3.0.0"
UNAVAILABLE = -1
ELIGIBLE = "ELIGIBLE"
TIER_STRICT = "STRICT"
TIER_VARIABLE_PRECISION = "VARIABLE_PRECISION"

#: Routes of Section 11.7 in the order of the inference algorithm; they partition attempted inputs.
ROUTES: tuple[str, ...] = (
    "QC_ABSTAIN",
    "EMPTY_RULEBOOK_ABSTAIN",
    "EXACT_ACCEPT",
    "CONFLICT_ABSTAIN",
    "SOFT_ABSTAIN",
    "NO_MATCH_ABSTAIN",
)

#: ``registry/reason_codes.yaml`` code -> route (``None`` = flow diagram only).
REASON_CODE_ROUTE: dict[str, str | None] = {
    "INPUT_DECODE_FAILURE": "QC_ABSTAIN",
    "INPUT_INVALID_VIEW": "QC_ABSTAIN",
    "INPUT_QC_BLOCKED": "QC_ABSTAIN",
    "RULEBOOK_EMPTY": "EMPTY_RULEBOOK_ABSTAIN",
    "CLASS_INELIGIBLE": "EMPTY_RULEBOOK_ABSTAIN",
    "FEATURE_TARGET_INELIGIBLE": "NO_MATCH_ABSTAIN",
    "FEATURE_DOMAIN_BLOCKED": "NO_MATCH_ABSTAIN",
    "FEATURE_UNSTABLE": "NO_MATCH_ABSTAIN",
    "MATCH_MISSING_REQUIRED_SYMBOL": "NO_MATCH_ABSTAIN",
    "MATCH_CONFLICTING_CONSEQUENTS": "CONFLICT_ABSTAIN",
    "MATCH_SOFT_ONLY": "SOFT_ABSTAIN",
    "MATCH_NONE": "NO_MATCH_ABSTAIN",
    "EXCLUDED_UPSTREAM": None,
}

#: Discretisation profiles (``registry/semantic_registry.yaml`` -> ``discretization_profiles``).
#: ``w_entropy=None`` means "use the ``w_entropy`` argument" (default 0.65, E14).
PROFILES: dict[str, dict[str, Any]] = {
    "wedd_gaussian_mm_v1": {"kind": "wedd", "kernel": "gaussian", "w_entropy": None, "role": "primary"},
    "wedd_uniform_mm_v1": {"kind": "wedd", "kernel": "uniform", "w_entropy": None, "role": "sensitivity"},
    "entropy_only_v1": {"kind": "wedd", "kernel": "none", "w_entropy": 1.0, "role": "comparator"},
    "three_quantile_v1": {"kind": "quantile", "role": "comparator"},
}

_LN2 = math.log(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_CHUNK_ELEMENTS = 1 << 18  # 2 MB of float64 per Gaussian chunk (cache-sized, memory-bounded)
_RULE_ID_PREFIX = "semtra-rule-v1"


# --------------------------------------------------------------------------------------------
# Intervals
# --------------------------------------------------------------------------------------------
def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials (Sections 11.6 and 13.1).

    ``n = 0`` returns ``(nan, nan)`` (non-estimable).  28/30 gives a lower bound of 0.787 and
    26/30 gives 0.703, the worked values of Decision D11 / Section 11.6.
    """
    k = int(k)
    n = int(n)
    if n <= 0:
        return (math.nan, math.nan)
    if k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# --------------------------------------------------------------------------------------------
# Discretisation (Section 11.3, E12-E14)
# --------------------------------------------------------------------------------------------
def _default_min_leaf(n_anchor: int) -> int:
    """``max(10, ceil(0.02 * N_anchor))`` computed in exact integer arithmetic."""
    return max(10, -(-2 * int(n_anchor) // 100))


def _binary_entropy_bits(k: NDArray[np.float64], n: NDArray[np.float64]) -> NDArray[np.float64]:
    """E12 group entropy in bits with ``0 log 0 = 0``; ``n`` must be positive."""
    p = k / n
    return -(xlogy(p, p) + xlogy(1.0 - p, 1.0 - p)) / _LN2


def _minmax(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Candidate-wise min-max normalisation; a zero range maps to zero (Section 11.3.1)."""
    lo = float(x.min())
    rng = float(x.max()) - lo
    if rng <= 0.0 or not math.isfinite(rng):
        return np.zeros_like(x)
    return (x - lo) / rng


def _gaussian_density(t: NDArray[np.float64], u: NDArray[np.float64], c: NDArray[np.int64],
                      n: int, h: float) -> NDArray[np.float64]:
    """Exact E13 Gaussian KDE at ``t`` from unique values ``u`` with multiplicities ``c``.

    Evaluated in chunks of candidates (``_CHUNK_ELEMENTS`` kernel terms per chunk) with a
    deterministic NumPy reduction (no BLAS), so memory stays bounded for n, |candidates| ~ 3000.
    """
    out = np.empty(t.size, dtype=np.float64)
    scale = 1.0 / (h * math.sqrt(2.0))  # exp(-((t-u)/h)^2 / 2) = exp(-(t*s - u*s)^2)
    ts = t * scale
    us = u * scale
    weights = c.astype(np.float64)
    unit = bool(np.all(c == 1))
    step = max(1, _CHUNK_ELEMENTS // max(1, u.size))
    buf = np.empty((min(step, t.size), u.size), dtype=np.float64)
    for s in range(0, t.size, step):
        blk = buf[: min(step, t.size - s)]
        np.subtract(ts[s:s + step, None], us[None, :], out=blk)
        np.square(blk, out=blk)
        np.negative(blk, out=blk)
        np.exp(blk, out=blk)
        if not unit:
            blk *= weights
        out[s:s + blk.shape[0]] = blk.sum(axis=1)
    return out / (n * h * _SQRT_2PI)


def _uniform_density(t: NDArray[np.float64], u: NDArray[np.float64], c: NDArray[np.int64],
                     n: int, h: float) -> NDArray[np.float64]:
    """P5 uniform counting kernel ``K(u) = 1/2 * 1{|u| <= 1}``: ``#{|t - z| <= h} / (2 n h)``.

    Counting uses ``searchsorted`` on ``t - h`` and ``t + h`` (inclusive on both ends).
    """
    cum = np.concatenate(([0], np.cumsum(c)))
    lo = np.searchsorted(u, t - h, side="left")
    hi = np.searchsorted(u, t + h, side="right")
    return 0.5 * (cum[hi] - cum[lo]).astype(np.float64) / (n * h)


def _evaluate_node(zn: NDArray[np.float64], yn: NDArray[np.int64], *, n_total: int, min_leaf: int,
                   min_gain: float, w: float, kernel: str, bw_mult: float,
                   store_candidates: bool) -> dict[str, Any]:
    """Best WEDD split of one node (sorted values ``zn``); returns diagnostics and the choice."""
    n = int(zn.size)
    n_pos = int(yn.sum())
    info: dict[str, Any] = {"n": n, "n_pos": n_pos, "best_cut": None}
    if n == 0:
        info.update(status="leaf_empty", entropy=0.0)
        return info
    h_node = float(_binary_entropy_bits(np.array([float(n_pos)]), np.array([float(n)]))[0])
    info["entropy"] = h_node
    starts = np.concatenate(([0], np.flatnonzero(np.diff(zn)) + 1))
    u = zn[starts]
    counts = np.diff(np.concatenate((starts, [n]))).astype(np.int64)
    info["n_candidates"] = int(max(0, u.size - 1))
    if u.size < 2:
        info.update(status="leaf_constant")
        return info
    sd = float(zn.std(ddof=1))
    if not sd > 0.0:
        info.update(status="leaf_sd_zero", sd=sd)
        return info
    q25, q75 = np.percentile(zn, [25.0, 75.0])
    iqr = float(q75 - q25)
    info.update(sd=sd, iqr=iqr)
    pos = np.add.reduceat(yn, starts).astype(np.int64)
    n_left = np.cumsum(counts)[:-1]
    k_left = np.cumsum(pos)[:-1]
    n_right = n - n_left
    k_right = n_pos - k_left
    lo_v, hi_v = u[:-1], u[1:]
    t = lo_v + (hi_v - lo_v) * 0.5
    bad = ~((t >= lo_v) & (t < hi_v))  # guard adjacent floating-point values
    t[bad] = lo_v[bad]
    nl = n_left.astype(np.float64)
    nr = n_right.astype(np.float64)
    h_cand = (nl / n) * _binary_entropy_bits(k_left.astype(np.float64), nl) \
        + (nr / n) * _binary_entropy_bits(k_right.astype(np.float64), nr)
    gain = h_node - h_cand
    support_ok = (n_left >= min_leaf) & (n_right >= min_leaf)
    valid = support_ok & (gain >= min_gain)
    info["n_support_valid"] = int(support_ok.sum())
    info["n_valid"] = int(valid.sum())
    bandwidth = None
    bw_rule = None
    if kernel != "none":
        if iqr > 0.0:
            bandwidth = 0.9 * min(sd, iqr / 1.349) * n ** (-0.2)
            bw_rule = "robust"
        else:
            bandwidth = 0.9 * sd * n ** (-0.2)
            bw_rule = "sd_fallback_iqr_zero"
        bandwidth *= bw_mult
    info.update(bandwidth=bandwidth, bandwidth_rule=bw_rule)
    if store_candidates:
        info["candidates"] = {"t": t.copy(), "H": h_cand.copy(), "gain": gain.copy(),
                              "n_left": n_left.copy(), "n_right": n_right.copy(),
                              "valid": valid.copy(), "density": None}
    if not valid.any():
        info.update(status="leaf_no_valid_candidate")
        return info
    idx = np.flatnonzero(valid)
    tv = t[idx]
    hv = h_cand[idx]
    h_norm = _minmax(hv)
    info.update(H_min=float(hv.min()), H_max=float(hv.max()))
    if w < 1.0:
        dens_fn = _gaussian_density if kernel == "gaussian" else _uniform_density
        dens = dens_fn(tv, u, counts, n, float(bandwidth))  # type: ignore[arg-type]
        p_norm = _minmax(dens)
        info.update(density_min=float(dens.min()), density_max=float(dens.max()))
        if store_candidates:
            full = np.full(t.size, np.nan)
            full[idx] = dens
            info["candidates"]["density"] = full
    else:
        p_norm = np.zeros_like(hv)
        info.update(density_min=None, density_max=None)
    j_obj = w * h_norm + (1.0 - w) * p_norm
    min_support = np.minimum(n_left[idx], n_right[idx])
    order = np.lexsort((tv, -min_support, j_obj))  # J asc, larger min support, smaller t
    b = int(order[0])
    ib = int(idx[b])
    info.update(
        status="evaluated",
        best_cut=float(tv[b]),
        best_k=int(n_left[ib]),
        gain=float(gain[ib]),
        J=float(j_obj[b]),
        n_left=int(n_left[ib]),
        n_right=int(n_right[ib]),
        priority=float(n / n_total * gain[ib]),
    )
    return info


def _fit_wedd_core(zs: NDArray[np.float64], ys: NDArray[np.int64], *, min_leaf: int, max_bins: int,
                   max_depth: int, min_gain: float, w: float, kernel: str, bw_mult: float,
                   store_candidates: bool) -> tuple[list[tuple[float, str]], list[dict[str, Any]]]:
    """Best-first WEDD growth on sorted ``zs``; returns ``[(cut, node_path)]`` and node records."""
    n_total = int(zs.size)
    root: dict[str, Any] = {"path": "0", "depth": 0, "start": 0, "stop": n_total,
                            "lower": -math.inf, "upper": math.inf}
    all_nodes = [root]

    def evaluate(node: dict[str, Any]) -> None:
        a, b = node["start"], node["stop"]
        node.update(_evaluate_node(zs[a:b], ys[a:b], n_total=n_total, min_leaf=min_leaf,
                                   min_gain=min_gain, w=w, kernel=kernel, bw_mult=bw_mult,
                                   store_candidates=store_candidates))

    cuts: list[tuple[float, str]] = []
    if n_total == 0:
        root.update(n=0, n_pos=0, status="leaf_empty", best_cut=None)
    elif max_bins >= 2 and max_depth >= 1:
        evaluate(root)
    else:
        root.update(n=n_total, n_pos=int(ys.sum()), status="leaf_limits", best_cut=None)
    leaves = [root]
    while len(cuts) + 1 < max_bins:
        splittable = [nd for nd in leaves if nd.get("best_cut") is not None and nd["depth"] < max_depth]
        if not splittable:
            break
        splittable.sort(key=lambda nd: (-nd["priority"], nd["path"]))
        node = splittable[0]
        leaves.remove(node)
        node["status"] = "split"
        cut = float(node["best_cut"])
        cuts.append((cut, node["path"]))
        mid = node["start"] + int(node["best_k"])
        children = [
            {"path": node["path"] + "L", "depth": node["depth"] + 1, "start": node["start"], "stop": mid,
             "lower": node["lower"], "upper": cut},
            {"path": node["path"] + "R", "depth": node["depth"] + 1, "start": mid, "stop": node["stop"],
             "lower": cut, "upper": node["upper"]},
        ]
        for child in children:
            all_nodes.append(child)
            leaves.append(child)
            a, b = child["start"], child["stop"]
            if len(cuts) + 1 >= max_bins:
                child.update(n=b - a, n_pos=int(ys[a:b].sum()), status="leaf_bin_limit_not_evaluated",
                             best_cut=None)
            elif child["depth"] >= max_depth:
                child.update(n=b - a, n_pos=int(ys[a:b].sum()), status="leaf_depth_limit", best_cut=None)
            else:
                evaluate(child)
    for nd in leaves:
        if nd.get("status") == "evaluated":
            nd["status"] = "leaf_bin_limit" if nd["depth"] < max_depth else "leaf_depth_limit"
            nd["proposed_cut"] = nd.pop("best_cut")
            nd["best_cut"] = None
    records = []
    for nd in all_nodes:
        rec = {k: v for k, v in nd.items() if k not in ("start", "stop", "best_k")}
        rec["chosen_cut"] = rec.pop("best_cut", None) if nd.get("status") == "split" else None
        rec.pop("best_cut", None)
        rec["child_supports"] = (rec.get("n_left"), rec.get("n_right")) if rec["chosen_cut"] is not None else None
        records.append(rec)
    return sorted(cuts), records


def _fit_quantile_core(zs: NDArray[np.float64], min_leaf: int,
                       max_bins: int) -> tuple[list[tuple[float, str]], list[dict[str, Any]]]:
    """``three_quantile_v1``: 1/3 and 2/3 quantiles, duplicates removed, support-limited."""
    n = int(zs.size)
    rec: dict[str, Any] = {"path": "Q", "depth": 0, "n": n, "status": "quantile", "dropped": []}
    if n == 0:
        rec["status"] = "leaf_empty"
        return [], [rec]
    raw = np.quantile(zs, [1.0 / 3.0, 2.0 / 3.0])
    rec["raw_quantiles"] = [float(raw[0]), float(raw[1])]
    proposals: list[tuple[float, str]] = []
    for value, label in zip(raw.tolist(), ("q1_3", "q2_3")):
        if proposals and value == proposals[-1][0]:
            rec["dropped"].append({"cut": float(value), "path": label, "reason": "duplicate"})
            continue
        proposals.append((float(value), label))
    accepted: list[tuple[float, str]] = []
    for value, label in proposals:
        if len(accepted) + 1 >= max_bins:
            rec["dropped"].append({"cut": value, "path": label, "reason": "bin_limit"})
            continue
        prev = accepted[-1][0] if accepted else -math.inf
        n_mid = int(np.searchsorted(zs, value, side="right") - np.searchsorted(zs, prev, side="right"))
        n_right = int(n - np.searchsorted(zs, value, side="right"))
        if n_mid >= min_leaf and n_right >= min_leaf:
            accepted.append((value, label))
        else:
            rec["dropped"].append({"cut": value, "path": label, "reason": "support",
                                   "n_bin": n_mid, "n_right": n_right})
    rec["chosen_cuts"] = [c for c, _ in accepted]
    return accepted, [rec]


def _prepare_xy(values: ArrayLike, y: ArrayLike | None,
                require_binary: bool = True) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.bool_]]:
    """Fitting rows: finite value and finite decision (``y=None`` keeps every finite value)."""
    z = np.asarray(values, dtype=np.float64).ravel()
    if y is None:
        yy = np.zeros(z.size, dtype=np.float64)
    else:
        yy = np.asarray(y, dtype=np.float64).ravel()
        if yy.shape != z.shape:
            raise ValueError(f"values and y differ in length: {z.size} vs {yy.size}")
    keep = np.isfinite(z) & np.isfinite(yy)
    if require_binary and not np.all((yy[keep] == 0.0) | (yy[keep] == 1.0)):
        raise ValueError("y must be a binary 0/1 decision vector (NaN rows are excluded)")
    yk = np.where((yy[keep] == 0.0) | (yy[keep] == 1.0), yy[keep], 0.0)
    return z[keep], yk.astype(np.int64), keep


def _profile_config(profile: str, w_entropy: float) -> dict[str, Any]:
    if profile not in PROFILES:
        raise ValueError(f"unknown discretisation profile {profile!r}; known: {sorted(PROFILES)}")
    cfg = dict(PROFILES[profile])
    if cfg["kind"] == "wedd":
        cfg["w_entropy"] = float(w_entropy) if cfg["w_entropy"] is None else float(cfg["w_entropy"])
        if not 0.0 <= cfg["w_entropy"] <= 1.0:
            raise ValueError("w_entropy must lie in [0, 1]")
    return cfg


def _run_profile(zs: NDArray[np.float64], ys: NDArray[np.int64], cfg: dict[str, Any], *, min_leaf: int,
                 max_bins: int, max_depth: int, min_gain: float, bw_mult: float,
                 store_candidates: bool) -> tuple[list[tuple[float, str]], list[dict[str, Any]]]:
    if cfg["kind"] == "quantile":
        return _fit_quantile_core(zs, min_leaf, max_bins)
    return _fit_wedd_core(zs, ys, min_leaf=min_leaf, max_bins=max_bins, max_depth=max_depth,
                          min_gain=min_gain, w=cfg["w_entropy"], kernel=cfg["kernel"], bw_mult=bw_mult,
                          store_candidates=store_candidates)


def _spread_stats(z: NDArray[np.float64]) -> tuple[float, float]:
    if z.size < 2:
        return 0.0, 0.0
    q25, q75 = np.percentile(z, [25.0, 75.0])
    return float(q75 - q25), float(z.std(ddof=1))


def fit_discretizer(values: ArrayLike, y: ArrayLike | None, profile: str, min_leaf: int | None = None,
                    max_bins: int = 3, max_depth: int = 2, min_gain_bits: float = 1e-3,
                    w_entropy: float = 0.65, bandwidth_mult: float = 1.0,
                    store_candidates: bool = False) -> dict[str, Any]:
    """Fit training-only cuts for one attribute (Section 11.3.1, E12-E14).

    Profiles
        ``wedd_gaussian_mm_v1``: for each node, candidates are midpoints between adjacent unique
        values; ``H_j(t)`` is the size-weighted base-2 child entropy (E12); ``p_j(t)`` the
        Gaussian KDE with ``h = 0.9 min(sd, IQR/1.349) n^(-1/5)`` (E13; SD fallback when the IQR
        is zero, logged as ``bandwidth_rule``; no split when the SD is zero); both terms are
        min-max normalised over the valid candidates and ``J = w H~ + (1 - w) p~`` is minimised
        (E14, ``w = 0.65``).  Ties: larger minimum child support, then smaller ``t``.  Growth is
        best-first up to ``max_bins`` bins and depth ``max_depth``.
        ``wedd_uniform_mm_v1``: identical with the P5 uniform counting kernel.
        ``entropy_only_v1``: identical with weight 1 on entropy (``w_entropy`` is ignored).
        ``three_quantile_v1``: cuts at the 1/3 and 2/3 quantiles; ``y`` is unused (may be None).

    Parameters
        values, y: fitting values (training anchors) and the binary decision (0/1).  Rows with a
            non-finite value or decision are excluded and counted in ``n_excluded``.
        min_leaf: minimum objects per child; default ``max(10, ceil(0.02 * N_anchor))`` with
            ``N_anchor`` the number of rows used for fitting.
        min_gain_bits: candidates with information gain below this are invalid (1e-3 bits).
        bandwidth_mult: sensitivity multiplier of the robust bandwidth.
        store_candidates: keep the per-node candidate arrays (``t``, ``H``, ``gain``, supports,
            validity, density) for ``wedd_candidates.parquet``.

    Returns a dict with ``cuts`` (sorted floats; bins are ``(-inf, t1], (t1, t2], ..., (t_k, inf)``),
    ``cut_paths`` (node path of each cut, aligned with ``cuts``), ``nodes`` (diagnostics: path,
    depth, n, n_pos, entropy, n_candidates, n_valid, bandwidth and rule, H and density extrema,
    J, chosen cut, gain, child supports, status), the configuration, ``training_iqr`` /
    ``training_sd`` for the stability tolerance and a ``fit_hash`` over inputs, configuration and
    cuts.

    Pilot choices: bandwidth, SD and IQR are node-level; the gain filter is part of candidate
    validity before normalisation; best-first priority is ``(n_node/N) * gain``; the quantile
    comparator drops cuts that would violate ``min_leaf`` (see the module docstring).
    """
    cfg = _profile_config(profile, w_entropy)
    if cfg["kind"] == "wedd" and y is None:
        raise ValueError(f"profile {profile!r} needs the decision vector y")
    if max_bins < 1 or max_depth < 0:
        raise ValueError("max_bins must be >= 1 and max_depth >= 0")
    z, yy, keep = _prepare_xy(values, y, require_binary=cfg["kind"] == "wedd")
    n_fit = int(z.size)
    leaf = _default_min_leaf(n_fit) if min_leaf is None else int(min_leaf)
    order = np.argsort(z, kind="stable")
    zs = z[order]
    ys = yy[order]
    pairs, nodes = _run_profile(zs, ys, cfg, min_leaf=leaf, max_bins=int(max_bins), max_depth=int(max_depth),
                                min_gain=float(min_gain_bits), bw_mult=float(bandwidth_mult),
                                store_candidates=store_candidates)
    pairs = sorted(pairs)
    cuts = [c for c, _ in pairs]
    paths = [p for _, p in pairs]
    iqr, sd = _spread_stats(z)
    config = {
        "profile": profile, "kind": cfg["kind"], "kernel": cfg.get("kernel"),
        "w_entropy": cfg.get("w_entropy"), "min_leaf": leaf, "max_bins": int(max_bins),
        "max_depth": int(max_depth), "min_gain_bits": float(min_gain_bits),
        "bandwidth_mult": float(bandwidth_mult), "spec_version": SPEC_VERSION,
    }
    digest = hashlib.sha256()
    digest.update(json.dumps(config, sort_keys=True).encode())
    digest.update(np.ascontiguousarray(z).tobytes())
    digest.update(np.ascontiguousarray(yy.astype(np.int8)).tobytes())
    digest.update(json.dumps([[float(c).hex(), p] for c, p in pairs]).encode())
    return {
        **config,
        "cuts": cuts,
        "cut_paths": paths,
        "n_bins": len(cuts) + 1,
        "nodes": nodes,
        "n_fit": n_fit,
        "n_excluded": int(keep.size - n_fit),
        "training_iqr": iqr,
        "training_sd": sd,
        "fit_hash": digest.hexdigest(),
    }


def apply_cuts(values: ArrayLike, cuts: Sequence[float], available: ArrayLike | None = None) -> NDArray[np.int64]:
    """Map values to right-closed bins ``(-inf, t1] -> 0, (t1, t2] -> 1, ..., (t_k, inf) -> k``.

    Non-finite values (and rows with ``available == False``) map to :data:`UNAVAILABLE` (-1).
    A value equal to a cut belongs to the lower bin; ``np.nextafter(t, inf)`` to the upper one.
    """
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(list(cuts), dtype=np.float64)
    if c.size > 1 and np.any(np.diff(c) <= 0.0):
        raise ValueError("cuts must be strictly increasing")
    out = np.searchsorted(c, v, side="left").astype(np.int64)
    bad = ~np.isfinite(v)
    if available is not None:
        bad |= ~np.asarray(available, dtype=bool)
    out[bad] = UNAVAILABLE
    return out


# --------------------------------------------------------------------------------------------
# Bootstrap and per-object stability (Section 11.4)
# --------------------------------------------------------------------------------------------
def _boot_chunk(zv: NDArray[np.float64], yv: NDArray[np.int64], row_sets: list[NDArray[np.int64]],
                cfg: dict[str, Any], params: dict[str, Any]) -> list[list[tuple[float, str]]]:
    out = []
    for rows in row_sets:
        zb = zv[rows]
        order = np.argsort(zb, kind="stable")
        pairs, _ = _run_profile(zb[order], yv[rows][order], cfg, store_candidates=False, **params)
        out.append(pairs)
    return out


def bootstrap_stability(values: ArrayLike, y: ArrayLike | None, groups: ArrayLike | None, profile: str,
                        n_boot: int = 500, seed: int = 20260906, tol_iqr: float = 0.1,
                        min_recurrence: float = 0.60, n_jobs: int = 1, return_replicates: bool = False,
                        **kw: Any) -> dict[str, Any]:
    """P5 patient-cluster bootstrap recurrence of each fitted cut (Section 11.4) [PRESPEC].

    The discretiser is fitted once on all rows (``kw`` are passed to :func:`fit_discretizer`),
    then refitted on ``n_boot`` resamples that draw the unique ``groups`` (patients) with
    replacement and keep every row of each drawn group.  Refits use the identical configuration,
    including the original integer ``min_leaf`` (so the support limit does not drift with the
    resample size).  A cut recurs in a replicate if that replicate has a cut at the same node
    path within ``tol = tol_iqr * training IQR`` (fallback ``tol_iqr * training SD`` when the
    IQR is zero); a missing node or cut is non-recurrence.  ``retained_cuts`` are the cuts with
    recurrence >= ``min_recurrence`` (0.60).  Spread statistics of the matched replicate cuts are
    reported; recurrence is not clinical reliability.

    Resample indices are drawn up front from ``numpy.random.default_rng(seed)``, so the result
    does not depend on ``n_jobs``; ``n_jobs != 1`` uses joblib when it is installed and falls back
    to serial execution otherwise.  ``groups=None`` treats each row as its own cluster.
    """
    fit = fit_discretizer(values, y, profile, **kw)
    cfg = _profile_config(profile, float(kw.get("w_entropy", 0.65)))
    zv, yv, keep = _prepare_xy(values, y, require_binary=cfg["kind"] == "wedd")
    if groups is None:
        gcode = np.arange(zv.size)
    else:
        g_all = np.asarray(groups).ravel()
        if g_all.size != keep.size:
            raise ValueError("groups must align with values")
        _, gcode = np.unique(g_all[keep], return_inverse=True)
    n_groups = int(gcode.max()) + 1 if gcode.size else 0
    order = np.argsort(gcode, kind="stable")
    g_counts = np.bincount(gcode, minlength=n_groups)
    g_starts = np.concatenate(([0], np.cumsum(g_counts)[:-1]))
    rng = np.random.default_rng(seed)
    row_sets: list[NDArray[np.int64]] = []
    for _ in range(int(n_boot)):
        drawn = rng.integers(0, n_groups, size=n_groups) if n_groups else np.empty(0, dtype=np.int64)
        lengths = g_counts[drawn]
        total = int(lengths.sum())
        offsets = np.repeat(g_starts[drawn] - (np.cumsum(lengths) - lengths), lengths)
        row_sets.append(order[offsets + np.arange(total)])
    params = {"min_leaf": int(fit["min_leaf"]), "max_bins": int(fit["max_bins"]),
              "max_depth": int(fit["max_depth"]), "min_gain": float(fit["min_gain_bits"]),
              "bw_mult": float(fit["bandwidth_mult"])}
    replicates: list[list[tuple[float, str]]] | None = None
    backend = "serial"
    if n_jobs != 1 and n_boot > 1:
        try:
            from joblib import Parallel, delayed, effective_n_jobs
        except ImportError:  # joblib is optional on the host
            Parallel = None  # type: ignore[assignment]
        if Parallel is not None:
            workers = max(1, int(effective_n_jobs(n_jobs)))
            chunks = [c for c in np.array_split(np.arange(len(row_sets)), workers * 4) if c.size]
            parts = Parallel(n_jobs=workers)(
                delayed(_boot_chunk)(zv, yv, [row_sets[i] for i in c], cfg, params) for c in chunks)
            replicates = [pairs for part in parts for pairs in part]
            backend = f"joblib[{workers}]"
    if replicates is None:
        replicates = _boot_chunk(zv, yv, row_sets, cfg, params)
    iqr, sd = fit["training_iqr"], fit["training_sd"]
    tol = tol_iqr * iqr if iqr > 0.0 else tol_iqr * sd
    rep_maps = [dict((p, c) for c, p in pairs) for pairs in replicates]
    per_cut = []
    recurrence = []
    for cut, path in zip(fit["cuts"], fit["cut_paths"]):
        present = np.array([path in m for m in rep_maps], dtype=bool)
        vals = np.array([m[path] for m in rep_maps if path in m], dtype=np.float64)
        close = np.abs(vals - cut) <= tol
        k = int(close.sum())
        rec = k / len(rep_maps) if rep_maps else math.nan
        recurrence.append(rec)
        matched = vals[close]
        per_cut.append({
            "cut": float(cut), "path": path, "recurrence": rec, "n_recurred": k,
            "n_node_present": int(present.sum()),
            "retained": bool(rep_maps) and rec >= min_recurrence,
            "matched_min": float(matched.min()) if k else None,
            "matched_max": float(matched.max()) if k else None,
            "matched_sd": float(matched.std(ddof=1)) if k > 1 else None,
            "matched_p025": float(np.quantile(matched, 0.025)) if k else None,
            "matched_p975": float(np.quantile(matched, 0.975)) if k else None,
        })
    retained_mask = [bool(c["retained"]) for c in per_cut]
    result: dict[str, Any] = {
        "profile": profile,
        "fit": fit,
        "cuts": list(fit["cuts"]),
        "cut_paths": list(fit["cut_paths"]),
        "recurrence": recurrence,
        "retained_mask": retained_mask,
        "retained_cuts": [c for c, r in zip(fit["cuts"], retained_mask) if r],
        "per_cut": per_cut,
        "tolerance": tol,
        "tolerance_basis": "iqr" if iqr > 0.0 else "sd",
        "n_boot": int(n_boot),
        "n_valid_replicates": len(replicates),
        "n_groups": n_groups,
        "seed": int(seed),
        "min_recurrence": float(min_recurrence),
        "replicate_n_cuts": np.bincount([len(p) for p in replicates], minlength=fit["max_bins"]).tolist()
        if replicates else [],
        "backend": backend,
    }
    if return_replicates:
        result["replicates"] = replicates
    return result


def per_object_stability(fold_symbols: ArrayLike, final_symbols: ArrayLike,
                         min_agree: int = 4) -> tuple[NDArray[np.bool_], float]:
    """Section 11.4 per-object test: ``>= min_agree`` of the fold mappers' valid symbols agree.

    ``fold_symbols`` is ``(n, F)`` (``F = 5`` outer-fold mappers, -1 = invalid prediction) and
    ``final_symbols`` is ``(n,)`` from the final mapper.  Returns the stable mask (False where
    the final symbol is unavailable) and the disagreement rate among objects with an available
    final symbol (the <= 10 % gate of Section 11.2).  Unstable cells become
    ``UNSTABLE_ESTIMATE`` (set them to -1 before matching).
    """
    fs = np.asarray(fold_symbols, dtype=np.int64)
    fin = np.asarray(final_symbols, dtype=np.int64).ravel()
    if fs.ndim != 2 or fs.shape[0] != fin.size:
        raise ValueError("fold_symbols must be (n, F) aligned with final_symbols")
    agree = ((fs == fin[:, None]) & (fs >= 0)).sum(axis=1)
    has_final = fin >= 0
    stable = has_final & (agree >= min_agree)
    denom = int(has_final.sum())
    rate = float(1.0 - stable[has_final].mean()) if denom else math.nan
    return stable, rate


# --------------------------------------------------------------------------------------------
# Reconstructed Booleans (Section 11.3 item 3)
# --------------------------------------------------------------------------------------------
def fit_boolean_thresholds(prob_select: ArrayLike, ref_select: ArrayLike, central_fraction: float = 0.20,
                           return_details: bool = False) -> tuple[float, float] | tuple[float, float, dict[str, Any]]:
    """Youden threshold ``theta`` and uncertain half-width ``delta`` on ``validation_select``.

    ``theta`` is the observed score that maximises Youden's J for the rule "present if
    prob >= theta" against the reference presence (ties: the smallest such score).  With
    ``k = ceil(central_fraction * n)`` and the sorted distances ``d = |p - theta|``, ``delta`` is
    the midpoint between ``d_(k)`` and the next strictly larger distance (``nextafter`` above
    ``d_(k)`` if none exists).  Hence the open band ``(theta - delta, theta + delta)``, which
    :func:`boolean_states` labels uncertain, holds exactly the ``k`` scores nearest to ``theta``
    (more only with exact distance ties): the band is centred on ``theta`` and contains the
    central 20 % of the selection-set scores around it.  Supervision is by the reference
    semantic, never by the decision attribute.  Non-finite scores or references are excluded;
    both reference classes are required.
    """
    p = np.asarray(prob_select, dtype=np.float64).ravel()
    r = np.asarray(ref_select, dtype=np.float64).ravel()
    if p.shape != r.shape:
        raise ValueError("prob_select and ref_select differ in length")
    keep = np.isfinite(p) & np.isfinite(r)
    p, r = p[keep], r[keep]
    if not np.all((r == 0.0) | (r == 1.0)):
        raise ValueError("ref_select must be binary 0/1")
    pos = np.sort(p[r == 1.0])
    neg = np.sort(p[r == 0.0])
    if pos.size == 0 or neg.size == 0:
        raise ValueError("both reference classes are required for a Youden threshold")
    thr = np.unique(p)
    tp = pos.size - np.searchsorted(pos, thr, side="left")
    fp = neg.size - np.searchsorted(neg, thr, side="left")
    youden = tp / pos.size + (1.0 - fp / neg.size) - 1.0
    b = int(np.argmax(youden))
    theta = float(thr[b])
    n = p.size
    k = max(1, math.ceil(round(central_fraction * n, 9)))
    dist = np.sort(np.abs(p - theta))
    dk = float(dist[k - 1])
    larger = dist[dist > dk]
    delta = dk + (float(larger[0]) - dk) * 0.5 if larger.size else float(np.nextafter(dk, np.inf))
    if not delta > dk:
        delta = float(np.nextafter(dk, np.inf))
    if not return_details:
        return theta, delta
    states = boolean_states(p, theta, delta)
    details = {
        "youden_j": float(youden[b]), "sensitivity": float(tp[b] / pos.size),
        "specificity": float(1.0 - fp[b] / neg.size), "n": int(n), "n_pos": int(pos.size),
        "n_neg": int(neg.size), "k_band": int(k),
        "uncertain_fraction": float(np.mean(states == UNAVAILABLE)),
        "present_fraction": float(np.mean(states == 1)), "absent_fraction": float(np.mean(states == 0)),
    }
    return theta, delta, details


def boolean_states(prob: ArrayLike, theta: float, delta: float) -> NDArray[np.int64]:
    """Three-state coding: 1 present (``prob >= theta + delta``), 0 absent (``prob <= theta - delta``),
    -1 uncertain or unavailable (inside the band, or non-finite).  With ``delta = 0`` a score equal
    to ``theta`` is present."""
    p = np.asarray(prob, dtype=np.float64)
    out = np.full(p.shape, UNAVAILABLE, dtype=np.int64)
    fin = np.isfinite(p)
    hi = theta + delta
    lo = theta - delta
    out[fin & (p <= lo)] = 0
    out[fin & (p >= hi)] = 1
    return out


# --------------------------------------------------------------------------------------------
# Rough-set discovery (Section 11.5, E15)
# --------------------------------------------------------------------------------------------
def _as_symbol_matrix(S: ArrayLike) -> NDArray[np.int64]:
    arr = np.asarray(S)
    if arr.ndim != 2:
        raise ValueError("symbol matrix must be two-dimensional (n x q)")
    if arr.dtype.kind == "f":
        bad = ~np.isfinite(arr)
        if np.any(arr[~bad] != np.round(arr[~bad])):
            raise ValueError("symbols must be integers")
        arr = np.where(bad, UNAVAILABLE, arr)
    out = arr.astype(np.int64)
    if np.any(out < UNAVAILABLE):
        raise ValueError("symbols must be >= 0, with -1 for unavailable")
    return out


def _rule_id(antecedents: Sequence[tuple[int, str, int]], consequent: int) -> str:
    body = ";".join(f"{j}:{name}={v}" for j, name, v in sorted(antecedents))
    return hashlib.sha256(f"{_RULE_ID_PREFIX}|{body}|=>{int(consequent)}".encode()).hexdigest()[:16]


def _granules(sub: NDArray[np.int64], radix: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Hash the fixed ordered signature of complete rows; returns (first index, inverse)."""
    mult = np.concatenate(([1], np.cumprod(radix[:-1]))).astype(np.int64)
    key = sub @ mult
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return first, inv.ravel()


def discover_rules(S: ArrayLike, d: ArrayLike, feature_names: Sequence[str], beta: float = 0.10,
                   min_antecedent: int = 30, min_conf: float = 0.90, max_len: int = 4, max_rules: int = 50,
                   groups: ArrayLike | None = None, return_stats: bool = False
                   ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
    """Variable-precision rough-set rule discovery with greedy constrained reduction (Section 11.5).

    For every attribute subset ``P`` (``1 <= |P| <= max_len``, combinations in registry order)
    the indiscernibility relation (E15) is computed on the complete-symbol sub-universe of ``P``
    by hashing the fixed ordered signature; excluded anchors are counted per subset.  A granule
    with majority class ``y`` is admitted when at most ``beta`` of its members disagree, its
    confidence is >= ``min_conf`` and ``antecedent_n >= min_antecedent`` (tier ``STRICT`` when
    no member disagrees, else ``VARIABLE_PRECISION``; Decision D11).  Each admitted candidate is
    reduced by deterministic backward deletion: at each step every single-antecedent deletion is
    evaluated on the actual matching rows, deletions that keep ``antecedent_n``, confidence and
    ``beta`` within the gate are feasible, the one with the larger resulting ``joint_n`` wins and
    ties go to the remaining antecedent set that comes first in registry (feature-index) order.
    This is a greedy constrained reduct, not the globally minimal reduct.  Identical rules are
    deduplicated, strict supersets of a rule with the same consequent are removed, and rules are
    ranked by ``joint_n`` (desc), then the stability placeholder (``bootstrap_recurrence``,
    unknown at discovery), then ``rule_id``; at most ``max_rules`` are kept.

    ``S`` holds non-negative symbols with -1 unavailable (never a literal); ``d`` is the integer
    consequent (``d_model``); rows with a missing decision (NaN or negative) are excluded.  With
    ``groups`` every count (``antecedent_n``, ``joint_n``, class support) is the number of
    unique groups (patients) instead of rows; ``n_objects_matched`` keeps the row count.
    The tier of the final (reduced) rule is ``STRICT`` iff ``joint_n == antecedent_n``.
    """
    Sm = _as_symbol_matrix(S)
    n_all, q = Sm.shape
    names = [str(x) for x in feature_names]
    if len(names) != q:
        raise ValueError(f"feature_names has {len(names)} entries for {q} columns")
    df = np.asarray(d, dtype=np.float64).ravel()
    if df.size != n_all:
        raise ValueError("d must align with the rows of S")
    valid = np.isfinite(df) & (df >= 0)
    if np.any(df[valid] != np.round(df[valid])):
        raise ValueError("consequents must be integers")
    rows = np.flatnonzero(valid)
    Sv = Sm[rows]
    dv = df[rows].astype(np.int64)
    classes = np.unique(dv)
    n_cls = int(classes.size)
    dc = np.searchsorted(classes, dv).astype(np.int64)
    n = int(rows.size)
    if groups is not None:
        g_all = np.asarray(groups).ravel()
        if g_all.size != n_all:
            raise ValueError("groups must align with the rows of S")
        _, gc = np.unique(g_all[rows], return_inverse=True)
        gc = gc.astype(np.int64).ravel()
        n_groups = int(gc.max()) + 1 if gc.size else 0
    else:
        gc = None
        n_groups = n

    def unit_counts(mask: NDArray[np.bool_]) -> tuple[int, NDArray[np.int64], int]:
        n_obj = int(mask.sum())
        if gc is None:
            per_class = np.bincount(dc[mask], minlength=n_cls)
            return n_obj, per_class, n_obj
        gm = gc[mask]
        ante = int(np.unique(gm).size)
        pairs = np.unique(dc[mask] * max(1, n_groups) + gm)
        per_class = np.bincount(pairs // max(1, n_groups), minlength=n_cls)
        return ante, per_class, n_obj

    class_support = unit_counts(np.ones(n, dtype=bool))[1]
    universe_units = n_groups if gc is not None else n

    eq_cache: dict[tuple[int, int], NDArray[np.bool_]] = {}

    def eq(j: int, v: int) -> NDArray[np.bool_]:
        m = eq_cache.get((j, v))
        if m is None:
            m = Sv[:, j] == v
            eq_cache[(j, v)] = m
        return m

    memo: dict[tuple[tuple[int, int], ...], tuple[int, NDArray[np.int64], int]] = {}

    def evaluate(ante: tuple[tuple[int, int], ...]) -> tuple[int, NDArray[np.int64], int]:
        hit = memo.get(ante)
        if hit is None:
            m = eq(*ante[0]).copy()
            for jv in ante[1:]:
                m &= eq(*jv)
            hit = unit_counts(m)
            memo[ante] = hit
        return hit

    def feasible(a_n: int, joint: int) -> bool:
        return a_n >= min_antecedent and a_n > 0 and joint / a_n >= min_conf and (a_n - joint) / a_n <= beta

    reduce_memo: dict[tuple[tuple[tuple[int, int], ...], int], tuple[tuple[int, int], ...]] = {}

    def reduce(ante: tuple[tuple[int, int], ...], y: int) -> tuple[tuple[int, int], ...]:
        key = (ante, y)
        if key in reduce_memo:
            return reduce_memo[key]
        cur = ante
        while len(cur) > 1:
            best: tuple[int, tuple[int, ...], tuple[tuple[int, int], ...]] | None = None
            for k in range(len(cur)):
                cand = cur[:k] + cur[k + 1:]
                a_n, per_class, _ = evaluate(cand)
                joint = int(per_class[y])
                if not feasible(a_n, joint):
                    continue
                score = (-joint, tuple(j for j, _ in cand), cand)
                if best is None or score[:2] < best[:2]:
                    best = score
            if best is None:
                break
            cur = best[2]
        reduce_memo[key] = cur
        return cur

    radix = np.maximum(Sv.max(axis=0) + 1, 1).astype(np.int64) if n else np.ones(q, dtype=np.int64)
    candidates: dict[tuple[tuple[tuple[int, int], ...], int], dict[str, Any]] = {}
    excluded_by_subset: dict[tuple[int, ...], int] = {}
    n_subsets = 0
    n_admitted = 0
    for length in range(1, min(max_len, q) + 1):
        for P in itertools.combinations(range(q), length):
            n_subsets += 1
            sub = Sv[:, P]
            comp = np.all(sub >= 0, axis=1)
            n_comp = int(comp.sum())
            excluded_by_subset[P] = n - n_comp
            if n_comp < min_antecedent:
                continue
            subc = sub[comp]
            first, inv = _granules(subc, radix[list(P)])
            n_gran = first.size
            if gc is None:
                counts = np.bincount(inv * n_cls + dc[comp], minlength=n_gran * n_cls).reshape(n_gran, n_cls)
                ante_n = counts.sum(axis=1)
            else:
                gcc = gc[comp]
                ng = max(1, n_groups)
                pairs = np.unique(inv * ng + gcc)
                ante_n = np.bincount(pairs // ng, minlength=n_gran)
                trips = np.unique((inv * n_cls + dc[comp]) * ng + gcc)
                counts = np.bincount(trips // ng, minlength=n_gran * n_cls).reshape(n_gran, n_cls)
            maj = counts.argmax(axis=1)
            joint = counts[np.arange(n_gran), maj]
            with np.errstate(divide="ignore", invalid="ignore"):
                ok = (ante_n >= min_antecedent) & (ante_n > 0) \
                    & ((ante_n - joint) / ante_n <= beta) & (joint / ante_n >= min_conf)
            for g in np.flatnonzero(ok):
                n_admitted += 1
                sig = subc[first[g]]
                ante = tuple((int(j), int(v)) for j, v in zip(P, sig))
                y = int(maj[g])
                final = reduce(ante, y)
                key = (final, y)
                if key not in candidates:
                    candidates[key] = {
                        "origin_subset": [int(j) for j in P],
                        "origin_tier": TIER_STRICT if joint[g] == ante_n[g] else TIER_VARIABLE_PRECISION,
                    }
    n_reduced = len(candidates)
    by_consequent: dict[int, list[frozenset[tuple[int, int]]]] = {}
    for ante, y in candidates:
        by_consequent.setdefault(y, []).append(frozenset(ante))
    kept_keys = []
    for (ante, y) in candidates:
        s = frozenset(ante)
        if any(o < s for o in by_consequent[y]):
            continue  # strict superset of a rule with the same consequent
        kept_keys.append((ante, y))
    rules: list[dict[str, Any]] = []
    for ante, y in kept_keys:
        a_n, per_class, n_obj = evaluate(ante)
        joint = int(per_class[y])
        antecedents = [(int(j), names[j], int(v)) for j, v in ante]
        cons = int(classes[y])
        rules.append({
            "rule_id": _rule_id(antecedents, cons),
            "tier": TIER_STRICT if joint == a_n else TIER_VARIABLE_PRECISION,
            "antecedents": antecedents,
            "consequent": cons,
            "antecedent_n": int(a_n),
            "joint_n": joint,
            "confidence": joint / a_n,
            "length": len(antecedents),
            "class_support": int(class_support[y]),
            "relative_joint_support": joint / universe_units if universe_units else math.nan,
            "n_objects_matched": int(n_obj),
            "count_unit": "group" if gc is not None else "object",
            "bootstrap_recurrence": None,
            **candidates[(ante, y)],
        })
    rules.sort(key=lambda r: (-r["joint_n"], 0.0, r["rule_id"]))
    n_before_limit = len(rules)
    rules = rules[:max_rules]
    for rank, r in enumerate(rules):
        r["discovery_rank"] = rank
    if not return_stats:
        return rules
    stats = {
        "n_rows": n, "n_rows_excluded_missing_decision": int(n_all - n), "n_units": universe_units,
        "classes": classes.tolist(), "class_support": class_support.tolist(), "n_subsets": n_subsets,
        "n_admitted_granules": n_admitted, "n_reduced_unique": n_reduced,
        "n_after_superset_removal": len(kept_keys), "n_before_limit": n_before_limit,
        "n_excluded_by_limit": max(0, n_before_limit - max_rules), "n_evaluations": len(memo),
        "excluded_by_subset": {tuple(k): v for k, v in excluded_by_subset.items()},
        "config": {"beta": beta, "min_antecedent": min_antecedent, "min_conf": min_conf,
                   "max_len": max_len, "max_rules": max_rules},
    }
    return rules, stats


def rough_set_approximations(S: ArrayLike, d: ArrayLike, features: Sequence[int]) -> dict[str, Any]:
    """E15 lower/upper approximations and boundary sizes for one attribute subset.

    Computed on the complete-symbol sub-universe of ``features`` (excluded rows counted), with
    the positive-region fraction ``|union of lower approximations| / n_complete`` as the
    positive-region preservation diagnostic of Section 11.5 (reported apart from support and
    confidence).
    """
    Sm = _as_symbol_matrix(S)
    df = np.asarray(d, dtype=np.float64).ravel()
    P = [int(j) for j in features]
    valid = np.isfinite(df) & (df >= 0)
    sub = Sm[:, P]
    comp = valid & np.all(sub >= 0, axis=1)
    subc = sub[comp]
    dv = df[comp].astype(np.int64)
    classes = np.unique(dv)
    out: dict[str, Any] = {"features": P, "n_complete": int(comp.sum()), "n_excluded": int(valid.sum() - comp.sum()),
                           "classes": {}}
    if subc.shape[0] == 0:
        out["positive_region_fraction"] = math.nan
        return out
    radix = np.maximum(subc.max(axis=0) + 1, 1).astype(np.int64)
    first, inv = _granules(subc, radix)
    dc = np.searchsorted(classes, dv)
    counts = np.bincount(inv * classes.size + dc, minlength=first.size * classes.size).reshape(first.size, classes.size)
    sizes = counts.sum(axis=1)
    pos_region = 0
    for ci, cls in enumerate(classes.tolist()):
        pure = counts[:, ci] == sizes
        touch = counts[:, ci] > 0
        lower = int(sizes[pure].sum())
        upper = int(sizes[touch].sum())
        pos_region += lower
        out["classes"][int(cls)] = {"lower": lower, "upper": upper, "boundary": upper - lower}
    out["n_granules"] = int(first.size)
    out["positive_region_fraction"] = pos_region / int(comp.sum())
    return out


# --------------------------------------------------------------------------------------------
# Independent gate (Section 11.6)
# --------------------------------------------------------------------------------------------
def _match_counts(S: NDArray[np.int64], antecedents: Sequence[Sequence[Any]]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Per-row counts of antecedents that are (available and equal) and that are unavailable."""
    n_eq = np.zeros(S.shape[0], dtype=np.int64)
    n_unav = np.zeros(S.shape[0], dtype=np.int64)
    for a in antecedents:
        j, v = int(a[0]), int(a[-1])
        if v < 0:
            raise ValueError("a rule antecedent cannot use the unavailable state -1 as a literal")
        col = S[:, j]
        n_eq += col == v
        n_unav += col < 0
    return n_eq, n_unav


def gate_rules(rules: Sequence[Mapping[str, Any]], S_gate: ArrayLike, d_gate: ArrayLike,
               S_gate_reference: ArrayLike | None = None, min_matched: int = 30, min_wilson: float = 0.75,
               per_feature_min_matched_ref: int = 10, min_ref_availability: float = 0.5,
               min_symbol_agreement: float = 0.70, min_agreement_wilson: float = 0.50) -> list[dict[str, Any]]:
    """Section 11.6 independent eligibility gate on the ``validation_gate`` anchors [PRESPEC].

    A rule is ``ELIGIBLE`` only if (i) it matches ``>= min_matched`` anchors and (ii) the Wilson
    95 % lower bound of its fidelity to ``d_gate`` on those anchors is ``>= min_wilson``.  When
    ``S_gate_reference`` (reference symbols in the same symbol space, -1 = no reference) is
    given, every antecedent must additionally have ``>= per_feature_min_matched_ref`` matched
    anchors with a reference, reference availability ``>= min_ref_availability`` among the
    matched anchors, and reconstructed-versus-reference symbol agreement ``>= min_symbol_agreement``
    with Wilson lower bound ``> min_agreement_wilson``; failure makes the rule ineligible
    regardless of fidelity.  Every failing gate is listed in ``failed_gates``; ``eligibility`` is
    the first failure code (``GATE_MATCHED_LT_<n>``, ``GATE_WILSON_LT_<x>``,
    ``GATE_REFERENCE_SUPPORT``, ``GATE_SYMBOL_AGREEMENT``) or ``ELIGIBLE``.  Rows with a missing
    ``d_gate`` are excluded.  The gate universe is one anchor per patient, so counts are
    patients.  Without a reference matrix ``reference_gate_applied`` is False (the primary
    rulebook must supply it).
    """
    S = _as_symbol_matrix(S_gate)
    dg = np.asarray(d_gate, dtype=np.float64).ravel()
    if dg.size != S.shape[0]:
        raise ValueError("d_gate must align with S_gate")
    ok_rows = np.isfinite(dg)
    ref = None
    if S_gate_reference is not None:
        ref = _as_symbol_matrix(S_gate_reference)
        if ref.shape != S.shape:
            raise ValueError("S_gate_reference must have the shape of S_gate")
    code_matched = f"GATE_MATCHED_LT_{int(min_matched)}"
    code_wilson = f"GATE_WILSON_LT_{min_wilson:g}"
    out = []
    for rule in rules:
        r = dict(rule)
        ants = r["antecedents"]
        n_eq, _ = _match_counts(S, ants)
        matched = (n_eq == len(ants)) & ok_rows
        n_m = int(matched.sum())
        k = int((matched & (dg == float(r["consequent"]))).sum())
        lo, hi = wilson_interval(k, n_m)
        failed = []
        if n_m < min_matched:
            failed.append(code_matched)
        if not (n_m > 0 and lo >= min_wilson):
            failed.append(code_wilson)
        support_rows = None
        if ref is not None:
            support_rows = []
            support_fail = False
            agree_fail = False
            for a in ants:
                j, v = int(a[0]), int(a[-1])
                rj = ref[matched, j]
                avail = rj >= 0
                n_ref = int(avail.sum())
                n_agree = int((rj[avail] == v).sum())
                availability = n_ref / n_m if n_m else None
                agreement = n_agree / n_ref if n_ref else None
                alo, ahi = wilson_interval(n_agree, n_ref)
                s_ok = n_ref >= per_feature_min_matched_ref and availability is not None \
                    and availability >= min_ref_availability
                a_ok = agreement is not None and agreement >= min_symbol_agreement and alo > min_agreement_wilson
                support_fail |= not s_ok
                agree_fail |= not a_ok
                support_rows.append({
                    "feature_index": j, "feature": a[1] if len(a) > 2 else str(j), "symbol": v,
                    "matched_n": n_m, "reference_n": n_ref, "reference_availability": availability,
                    "agree_n": n_agree, "agreement": agreement, "agreement_wilson_lower": alo,
                    "agreement_wilson_upper": ahi, "support_pass": s_ok, "agreement_pass": a_ok,
                })
            if support_fail:
                failed.append("GATE_REFERENCE_SUPPORT")
            if agree_fail:
                failed.append("GATE_SYMBOL_AGREEMENT")
        r.update({
            "validation_matched_n_patients": n_m,
            "validation_faithful_n": k,
            "validation_fidelity": k / n_m if n_m else None,
            "validation_wilson_lower": lo,
            "validation_wilson_upper": hi,
            "reference_gate_applied": ref is not None,
            "reference_support_by_feature": support_rows,
            "failed_gates": failed,
            "eligibility": failed[0] if failed else ELIGIBLE,
        })
        out.append(r)
    return out


def empty_rulebook_report(gated_rules: Sequence[Mapping[str, Any]], rulebook: str = "") -> dict[str, Any] | None:
    """``rules/<rulebook>/EMPTY.json`` content when no rule is eligible (every failing gate), else None."""
    if any(r.get("eligibility") == ELIGIBLE for r in gated_rules):
        return None
    return {
        "status": "EMPTY", "reason_code": "RULEBOOK_EMPTY", "rulebook": rulebook,
        "n_candidates": len(gated_rules),
        "failures": [{"rule_id": r.get("rule_id"), "failed_gates": list(r.get("failed_gates", []))}
                     for r in gated_rules],
    }


# --------------------------------------------------------------------------------------------
# Inference routes (Section 11.7, E16)
# --------------------------------------------------------------------------------------------
def route(S: ArrayLike, rules: Sequence[Mapping[str, Any]], soft_min_len: int = 2, soft_min_sim: float = 0.75,
          soft_max_mismatch: int = 1, qc_ok: ArrayLike | None = None,
          rulebook_empty_code: str = "RULEBOOK_EMPTY", qc_reason: Sequence[str | None] | None = None,
          unavailable_reasons: ArrayLike | None = None, max_soft_candidates: int = 5) -> list[dict[str, Any]]:
    """Route every attempted input through the Section 11.7 algorithm.

    Order: ``QC_ABSTAIN`` (``qc_ok`` False; reason from ``qc_reason`` or ``INPUT_QC_BLOCKED``) ->
    ``EMPTY_RULEBOOK_ABSTAIN`` (no eligible rule; ``rulebook_empty_code``) -> exact matching of
    eligible rules whose every antecedent is available and equal -> one distinct consequent:
    ``EXACT_ACCEPT``; several: ``CONFLICT_ABSTAIN`` (``MATCH_CONFLICTING_CONSEQUENTS``, no class)
    -> soft candidates: ``SOFT_ABSTAIN`` (``MATCH_SOFT_ONLY``, never a class) -> ``NO_MATCH_ABSTAIN``
    (``MATCH_MISSING_REQUIRED_SYMBOL`` when some eligible rule failed only because a required
    symbol was unavailable, else ``MATCH_NONE``).  The six routes partition the inputs.

    Eligible rules are those with ``eligibility == "ELIGIBLE"`` (rules without the key are taken
    as already eligible).  Soft matching (E16): ``sim = (#antecedents available and equal) / L_r``
    with unavailable antecedents in the denominator; candidates need ``L_r >= soft_min_len``,
    ``sim >= soft_min_sim`` and at most ``soft_max_mismatch`` mismatching or unavailable
    antecedents; ranked by similarity, then discovery ``joint_n``, then ``rule_id``; up to
    ``max_soft_candidates`` are returned with their mismatches.  ``unavailable_reasons`` is an
    optional ``(n, q)`` array of feature-scope codes (e.g. ``FEATURE_UNSTABLE``) appended to
    ``reason_codes`` for the unavailable cells a near-miss rule required.  The router never reads
    a reference B, Y or the base decision.  ``reason`` is the single primary code per input.
    """
    Sm = _as_symbol_matrix(S)
    n = Sm.shape[0]
    if rulebook_empty_code not in ("RULEBOOK_EMPTY", "CLASS_INELIGIBLE"):
        raise ValueError("rulebook_empty_code must be RULEBOOK_EMPTY or CLASS_INELIGIBLE")
    qc = np.ones(n, dtype=bool) if qc_ok is None else np.asarray(qc_ok, dtype=bool).ravel()
    if qc.size != n:
        raise ValueError("qc_ok must align with S")
    eligible = [r for r in rules if r.get("eligibility", ELIGIBLE) == ELIGIBLE]
    n_rules = len(eligible)
    unav_codes = None if unavailable_reasons is None else np.asarray(unavailable_reasons, dtype=object)
    if n_rules:
        lengths = np.array([len(r["antecedents"]) for r in eligible], dtype=np.int64)
        n_eq = np.zeros((n, n_rules), dtype=np.int64)
        n_unav = np.zeros((n, n_rules), dtype=np.int64)
        for c, r in enumerate(eligible):
            n_eq[:, c], n_unav[:, c] = _match_counts(Sm, r["antecedents"])
        exact = n_eq == lengths[None, :]
        mism = lengths[None, :] - n_eq
        sim = n_eq / lengths[None, :]
        soft = (~exact) & (lengths[None, :] >= soft_min_len) & (sim >= soft_min_sim) & (mism <= soft_max_mismatch)
        near_miss = (~exact) & (n_unav >= 1) & (n_eq + n_unav == lengths[None, :])
        cons = [r["consequent"] for r in eligible]
        ids = [str(r.get("rule_id", c)) for c, r in enumerate(eligible)]
        joint = [int(r.get("joint_n", 0)) for r in eligible]
    out: list[dict[str, Any]] = []
    for i in range(n):
        rec: dict[str, Any] = {"index": i, "route": None, "accepted_consequent": None, "fired_rule_ids": [],
                               "fired_consequents": [], "n_fired": 0, "conflict_encounter": False,
                               "soft_candidates": [], "reason": None, "reason_codes": [], "limitations": []}
        if not qc[i]:
            code = (qc_reason[i] if qc_reason is not None and qc_reason[i] else "INPUT_QC_BLOCKED")
            rec.update(route="QC_ABSTAIN", reason=code, reason_codes=[code])
            out.append(rec)
            continue
        if n_rules == 0:
            rec.update(route="EMPTY_RULEBOOK_ABSTAIN", reason=rulebook_empty_code, reason_codes=[rulebook_empty_code])
            out.append(rec)
            continue
        fired = np.flatnonzero(exact[i])
        fired_cons = sorted({cons[c] for c in fired})
        rec.update(fired_rule_ids=[ids[c] for c in fired], fired_consequents=fired_cons, n_fired=int(fired.size),
                   conflict_encounter=len(fired_cons) > 1)
        if len(fired_cons) == 1:
            lim = sorted({eligible[c]["tier"] for c in fired if "tier" in eligible[c]}
                         | {str(eligible[c]["caveat"]) for c in fired if eligible[c].get("caveat")})
            rec.update(route="EXACT_ACCEPT", accepted_consequent=fired_cons[0], limitations=lim)
        elif len(fired_cons) > 1:
            rec.update(route="CONFLICT_ABSTAIN", reason="MATCH_CONFLICTING_CONSEQUENTS",
                       reason_codes=["MATCH_CONFLICTING_CONSEQUENTS"])
        else:
            cand = np.flatnonzero(soft[i])
            if cand.size:
                ranked = sorted(cand.tolist(), key=lambda c: (-sim[i, c], -joint[c], ids[c]))[:max_soft_candidates]
                soft_list = []
                for c in ranked:
                    mismatches = []
                    for a in eligible[c]["antecedents"]:
                        j, v = int(a[0]), int(a[-1])
                        obs = int(Sm[i, j])
                        if obs != v:
                            mismatches.append({"feature_index": j, "feature": a[1] if len(a) > 2 else str(j),
                                               "required": v, "observed": obs,
                                               "status": "unavailable" if obs < 0 else "mismatch"})
                    soft_list.append({"rule_id": ids[c], "candidate_consequent": cons[c],
                                      "similarity": float(sim[i, c]), "n_mismatch": int(mism[i, c]),
                                      "mismatches": mismatches})
                rec.update(route="SOFT_ABSTAIN", soft_candidates=soft_list, reason="MATCH_SOFT_ONLY",
                           reason_codes=["MATCH_SOFT_ONLY"])
            else:
                nm = np.flatnonzero(near_miss[i])
                code = "MATCH_MISSING_REQUIRED_SYMBOL" if nm.size else "MATCH_NONE"
                codes = [code]
                if nm.size and unav_codes is not None:
                    extra = set()
                    for c in nm:
                        for a in eligible[c]["antecedents"]:
                            j = int(a[0])
                            if Sm[i, j] < 0 and unav_codes[i, j]:
                                extra.add(str(unav_codes[i, j]))
                    codes += sorted(extra)
                rec.update(route="NO_MATCH_ABSTAIN", reason=code, reason_codes=codes)
        out.append(rec)
    return out


# --------------------------------------------------------------------------------------------
# Metrics (Section 13.2, E18-E20)
# --------------------------------------------------------------------------------------------
def rulebook_summary(rules: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Rule count, eligible count, tier composition, lengths and confidence summary."""
    elig = [r for r in rules if r.get("eligibility", ELIGIBLE) == ELIGIBLE]
    conf = np.array([float(r["confidence"]) for r in elig if "confidence" in r], dtype=np.float64)
    lengths = [int(r.get("length", len(r["antecedents"]))) for r in elig]
    tiers: dict[str, int] = {}
    for r in elig:
        tiers[str(r.get("tier"))] = tiers.get(str(r.get("tier")), 0) + 1
    return {
        "n_rules": len(rules), "n_eligible": len(elig), "tier_composition": tiers,
        "length_counts": {int(k): lengths.count(k) for k in sorted(set(lengths))},
        "mean_length": float(np.mean(lengths)) if lengths else None,
        "confidence_min": float(conf.min()) if conf.size else None,
        "confidence_median": float(np.median(conf)) if conf.size else None,
        "confidence_max": float(conf.max()) if conf.size else None,
    }


def _observed(values: ArrayLike | None, n: int, name: str) -> tuple[NDArray[np.float64] | None, NDArray[np.bool_] | None]:
    if values is None:
        return None, None
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size != n:
        raise ValueError(f"{name} must align with routes")
    return v, np.isfinite(v) & (v >= 0)


def rule_metrics(routes: Sequence[Mapping[str, Any]], d_model: ArrayLike, y_ref: ArrayLike | None = None,
                 base_pred: ArrayLike | None = None, rules: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """E18-E20 route metrics, conflict-encounter rate and the audit tax (Section 13.2).

    ``N`` is the number of inference-processed inputs (attempted minus ``QC_ABSTAIN``):
    Activation = share with at least one fired eligible exact rule; Coverage = share accepted;
    Abstention = 1 - Coverage; Fid_cov / Acc_cov (Y observed) over accepted inputs;
    FaithfulCoverage = accepted and faithful over N; CR = conflict routes over N; CE =
    conflict-encounter flags over N; soft rate = soft routes over N.  Covered metrics are
    ``None`` (NE) when nothing is accepted.  Route shares partition the attempted inputs.

    The audit tax compares rule and base-predictor reference accuracy on exactly the accepted,
    Y-observed subset (``audit_tax = rule_acc - base_acc``) with coverage beside it; it is never
    computed against whole-cohort base accuracy.  ``base_pred`` defaults to ``d_model`` (the
    frozen core head's decision).  ``y_ref`` uses NaN or a negative value for "not observed".
    """
    n_att = len(routes)
    d = np.asarray(d_model, dtype=np.float64).ravel()
    if d.size != n_att:
        raise ValueError("d_model must align with routes")
    y, y_obs = _observed(y_ref, n_att, "y_ref")
    base, base_obs = _observed(d if base_pred is None else base_pred, n_att, "base_pred")
    names = [str(r["route"]) for r in routes]
    unknown = set(names) - set(ROUTES)
    if unknown:
        raise ValueError(f"unknown routes {sorted(unknown)}")
    route_arr = np.array(names, dtype=object)
    processed = route_arr != "QC_ABSTAIN"
    n_proc = int(processed.sum())
    acc = route_arr == "EXACT_ACCEPT"
    o = np.array([float(r["accepted_consequent"]) if r["route"] == "EXACT_ACCEPT" else math.nan for r in routes])
    fired = np.array([int(r.get("n_fired", 0)) > 0 for r in routes], dtype=bool)
    ce = np.array([bool(r.get("conflict_encounter", False)) for r in routes], dtype=bool)
    faithful = acc & (o == d)
    n_acc = int(acc.sum())

    def rate(mask: NDArray[np.bool_]) -> float | None:
        return float((mask & processed).sum() / n_proc) if n_proc else None

    counts = {rt: int((route_arr == rt).sum()) for rt in ROUTES}
    res: dict[str, Any] = {
        "N_attempted": n_att,
        "N": n_proc,
        "route_counts": counts,
        "route_shares": {rt: (c / n_att if n_att else None) for rt, c in counts.items()},
        "route_has_empirical_support": {rt: c > 0 for rt, c in counts.items()},
        "empty_policy": n_proc > 0 and counts["EMPTY_RULEBOOK_ABSTAIN"] == n_proc,
        "activation": rate(fired),
        "coverage": rate(acc),
        "abstention": (1.0 - rate(acc)) if n_proc else None,  # type: ignore[operator]
        "faithful_coverage": rate(faithful),
        "conflict_rate": rate(route_arr == "CONFLICT_ABSTAIN"),
        "conflict_encounter_rate": rate(ce),
        "soft_rate": rate(route_arr == "SOFT_ABSTAIN"),
        "n_accepted": n_acc,
        "n_faithful": int(faithful.sum()),
        "fid_cov": float(faithful.sum() / n_acc) if n_acc else None,
        "fid_cov_wilson": wilson_interval(int(faithful.sum()), n_acc) if n_acc else None,
    }
    if y is not None and y_obs is not None:
        acc_y = acc & y_obs
        n_acc_y = int(acc_y.sum())
        correct = int((acc_y & (o == y)).sum())
        res["n_accepted_y_observed"] = n_acc_y
        res["acc_cov"] = correct / n_acc_y if n_acc_y else None
        res["acc_cov_wilson"] = wilson_interval(correct, n_acc_y) if n_acc_y else None
        subset = acc_y & base_obs  # type: ignore[operator]
        n_sub = int(subset.sum())
        if n_sub:
            rule_acc = float((o[subset] == y[subset]).mean())
            base_acc = float((base[subset] == y[subset]).mean())  # type: ignore[index]
            res["audit_tax"] = {"n": n_sub, "rule_reference_accuracy": rule_acc,
                                "base_reference_accuracy": base_acc, "audit_tax": rule_acc - base_acc,
                                "coverage": res["coverage"]}
        else:
            res["audit_tax"] = None
    else:
        res.update(n_accepted_y_observed=None, acc_cov=None, acc_cov_wilson=None, audit_tax=None)
    by_reason: dict[str, dict[str, Any]] = {}
    for r in routes:
        if r["route"] == "EXACT_ACCEPT":
            continue
        code = str(r.get("reason"))
        entry = by_reason.setdefault(code, {"n": 0, "route": r["route"]})
        entry["n"] += 1
    for entry in by_reason.values():
        entry["share_of_attempted"] = entry["n"] / n_att if n_att else None
    res["abstention_by_reason"] = dict(sorted(by_reason.items()))
    per_class: dict[int, dict[str, Any]] = {}
    for cls in np.unique(d[processed & np.isfinite(d)]).tolist():
        in_cls = processed & (d == cls)
        n_cls = int(in_cls.sum())
        n_a = int((acc & in_cls).sum())
        per_class[int(cls)] = {"n": n_cls, "n_accepted": n_a, "coverage": n_a / n_cls if n_cls else None,
                               "n_faithful": int((faithful & in_cls).sum()),
                               "n_accepted_as_class": int((acc & (o == cls)).sum())}
    res["per_class_coverage"] = per_class
    res["reconciliation"] = {
        "attempted": n_att, "qc_exclusions": counts["QC_ABSTAIN"], "processed": n_proc, "accepted": n_acc,
        "reference_available_outputs": res["n_accepted_y_observed"],
    }
    if rules is not None:
        res["rulebook"] = rulebook_summary(rules)
    return res
