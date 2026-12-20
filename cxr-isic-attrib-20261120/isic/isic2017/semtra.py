"""SEMTRA discretisation, Boolean coding and rough-set rule discovery for the ISIC 2017 exploratory study.

Verbatim ports from pilot/cxr_pilot/semtra.py at commit 6a0dbecf: fit_discretizer, apply_cuts, bootstrap_stability,
fit_boolean_thresholds, boolean_states, discover_rules and wilson_interval, with the private helpers and constants
they use (SPEC_VERSION, UNAVAILABLE, TIER_STRICT, TIER_VARIABLE_PRECISION, PROFILES, _LN2, _SQRT_2PI,
_CHUNK_ELEMENTS, _RULE_ID_PREFIX, _default_min_leaf, _binary_entropy_bits, _minmax, _gaussian_density,
_uniform_density, _evaluate_node, _fit_wedd_core, _fit_quantile_core, _prepare_xy, _profile_config, _run_profile,
_spread_stats, _boot_chunk, _as_symbol_matrix, _rule_id, _granules). The gate, router, metrics and registry parts
of the pilot module (gate_rules, route, rule_metrics, per_object_stability, rough_set_approximations, ROUTES,
REASON_CODE_ROUTE, ELIGIBLE) are not ported. Function bodies, numeric defaults, tie rules and seed handling are
unchanged; SPECIFICATION.md and registry references in the ported docstrings point to the pilot. ``SPEC_VERSION``
("3.0.0", the pilot specification version) is kept because it enters the ``fit_hash`` of fit_discretizer. Where a
ported docstring says "patient", the ISIC study passes its clusters (detected-duplicate groups) as ``groups``.

Pilot choices that apply to the ported functions (pilot module docstring, items 1-7):

1. WEDD bandwidth, SD and IQR are computed on the members of the node being split; SD uses ``ddof=1`` and the
   IQR uses NumPy's linear percentile.
2. The information-gain filter (``gain >= min_gain_bits``) is part of candidate validity, so the min-max
   normalisation of E14 runs over candidates that satisfy both the support and the gain requirement.
3. Best-first priority is the node's contribution to the total conditional-entropy reduction,
   ``(n_node / N) * gain`` of its best candidate; equal priorities go to the lexicographically smaller node path
   (root ``"0"``, children ``path + "L"`` / ``path + "R"``).
4. ``three_quantile_v1`` uses ``numpy.quantile`` (linear) at 1/3 and 2/3, removes duplicates and then drops (in
   ascending order) any cut that would leave a bin with fewer than ``min_leaf`` objects.
5. Rows whose value or decision is non-finite are excluded from fitting (reported as ``n_excluded``); bootstrap
   resampling draws clusters among the rows that remain.
6. Ranking, reduction tie-breaks and soft-candidate ordering use ``joint_n`` (anchors matching antecedent and
   consequent), with ``antecedent_n`` stored beside.
7. The Boolean uncertain band is centred on the Youden threshold: ``delta`` is the midpoint between the k-th and
   the next strictly larger distance ``|p - theta|`` with ``k = ceil(0.20 n)``.

Symbols are non-negative integers; ``-1`` (``UNAVAILABLE``) is the state ``?`` and never a literal.

Exploratory, not pre-registered.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import xlogy

__all__ = [
    "PROFILES",
    "TIER_STRICT",
    "TIER_VARIABLE_PRECISION",
    "UNAVAILABLE",
    "apply_cuts",
    "boolean_states",
    "bootstrap_stability",
    "discover_rules",
    "fit_boolean_thresholds",
    "fit_discretizer",
    "wilson_interval",
]

# Ported from pilot/cxr_pilot/semtra.py SPEC_VERSION (6a0dbecf)
SPEC_VERSION = "3.0.0"

# Ported from pilot/cxr_pilot/semtra.py UNAVAILABLE (6a0dbecf)
UNAVAILABLE = -1

# Ported from pilot/cxr_pilot/semtra.py TIER_STRICT (6a0dbecf)
TIER_STRICT = "STRICT"

# Ported from pilot/cxr_pilot/semtra.py TIER_VARIABLE_PRECISION (6a0dbecf)
TIER_VARIABLE_PRECISION = "VARIABLE_PRECISION"

# Ported from pilot/cxr_pilot/semtra.py PROFILES (6a0dbecf)
#: Discretisation profiles (``registry/semantic_registry.yaml`` -> ``discretization_profiles``).
#: ``w_entropy=None`` means "use the ``w_entropy`` argument" (default 0.65, E14).
PROFILES: dict[str, dict[str, Any]] = {
    "wedd_gaussian_mm_v1": {"kind": "wedd", "kernel": "gaussian", "w_entropy": None, "role": "primary"},
    "wedd_uniform_mm_v1": {"kind": "wedd", "kernel": "uniform", "w_entropy": None, "role": "sensitivity"},
    "entropy_only_v1": {"kind": "wedd", "kernel": "none", "w_entropy": 1.0, "role": "comparator"},
    "three_quantile_v1": {"kind": "quantile", "role": "comparator"},
}

# Ported from pilot/cxr_pilot/semtra.py _LN2 (6a0dbecf)
_LN2 = math.log(2.0)

# Ported from pilot/cxr_pilot/semtra.py _SQRT_2PI (6a0dbecf)
_SQRT_2PI = math.sqrt(2.0 * math.pi)

# Ported from pilot/cxr_pilot/semtra.py _CHUNK_ELEMENTS (6a0dbecf)
_CHUNK_ELEMENTS = 1 << 18  # 2 MB of float64 per Gaussian chunk (cache-sized, memory-bounded)

# Ported from pilot/cxr_pilot/semtra.py _RULE_ID_PREFIX (6a0dbecf)
_RULE_ID_PREFIX = "semtra-rule-v1"


# Ported from pilot/cxr_pilot/semtra.py wilson_interval (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py _default_min_leaf (6a0dbecf)
def _default_min_leaf(n_anchor: int) -> int:
    """``max(10, ceil(0.02 * N_anchor))`` computed in exact integer arithmetic."""
    return max(10, -(-2 * int(n_anchor) // 100))


# Ported from pilot/cxr_pilot/semtra.py _binary_entropy_bits (6a0dbecf)
def _binary_entropy_bits(k: NDArray[np.float64], n: NDArray[np.float64]) -> NDArray[np.float64]:
    """E12 group entropy in bits with ``0 log 0 = 0``; ``n`` must be positive."""
    p = k / n
    return -(xlogy(p, p) + xlogy(1.0 - p, 1.0 - p)) / _LN2


# Ported from pilot/cxr_pilot/semtra.py _minmax (6a0dbecf)
def _minmax(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Candidate-wise min-max normalisation; a zero range maps to zero (Section 11.3.1)."""
    lo = float(x.min())
    rng = float(x.max()) - lo
    if rng <= 0.0 or not math.isfinite(rng):
        return np.zeros_like(x)
    return (x - lo) / rng


# Ported from pilot/cxr_pilot/semtra.py _gaussian_density (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py _uniform_density (6a0dbecf)
def _uniform_density(t: NDArray[np.float64], u: NDArray[np.float64], c: NDArray[np.int64],
                     n: int, h: float) -> NDArray[np.float64]:
    """P5 uniform counting kernel ``K(u) = 1/2 * 1{|u| <= 1}``: ``#{|t - z| <= h} / (2 n h)``.

    Counting uses ``searchsorted`` on ``t - h`` and ``t + h`` (inclusive on both ends).
    """
    cum = np.concatenate(([0], np.cumsum(c)))
    lo = np.searchsorted(u, t - h, side="left")
    hi = np.searchsorted(u, t + h, side="right")
    return 0.5 * (cum[hi] - cum[lo]).astype(np.float64) / (n * h)


# Ported from pilot/cxr_pilot/semtra.py _evaluate_node (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py _fit_wedd_core (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py _fit_quantile_core (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py _prepare_xy (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py _profile_config (6a0dbecf)
def _profile_config(profile: str, w_entropy: float) -> dict[str, Any]:
    if profile not in PROFILES:
        raise ValueError(f"unknown discretisation profile {profile!r}; known: {sorted(PROFILES)}")
    cfg = dict(PROFILES[profile])
    if cfg["kind"] == "wedd":
        cfg["w_entropy"] = float(w_entropy) if cfg["w_entropy"] is None else float(cfg["w_entropy"])
        if not 0.0 <= cfg["w_entropy"] <= 1.0:
            raise ValueError("w_entropy must lie in [0, 1]")
    return cfg


# Ported from pilot/cxr_pilot/semtra.py _run_profile (6a0dbecf)
def _run_profile(zs: NDArray[np.float64], ys: NDArray[np.int64], cfg: dict[str, Any], *, min_leaf: int,
                 max_bins: int, max_depth: int, min_gain: float, bw_mult: float,
                 store_candidates: bool) -> tuple[list[tuple[float, str]], list[dict[str, Any]]]:
    if cfg["kind"] == "quantile":
        return _fit_quantile_core(zs, min_leaf, max_bins)
    return _fit_wedd_core(zs, ys, min_leaf=min_leaf, max_bins=max_bins, max_depth=max_depth,
                          min_gain=min_gain, w=cfg["w_entropy"], kernel=cfg["kernel"], bw_mult=bw_mult,
                          store_candidates=store_candidates)


# Ported from pilot/cxr_pilot/semtra.py _spread_stats (6a0dbecf)
def _spread_stats(z: NDArray[np.float64]) -> tuple[float, float]:
    if z.size < 2:
        return 0.0, 0.0
    q25, q75 = np.percentile(z, [25.0, 75.0])
    return float(q75 - q25), float(z.std(ddof=1))


# Ported from pilot/cxr_pilot/semtra.py fit_discretizer (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py apply_cuts (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py _boot_chunk (6a0dbecf)
def _boot_chunk(zv: NDArray[np.float64], yv: NDArray[np.int64], row_sets: list[NDArray[np.int64]],
                cfg: dict[str, Any], params: dict[str, Any]) -> list[list[tuple[float, str]]]:
    out = []
    for rows in row_sets:
        zb = zv[rows]
        order = np.argsort(zb, kind="stable")
        pairs, _ = _run_profile(zb[order], yv[rows][order], cfg, store_candidates=False, **params)
        out.append(pairs)
    return out


# Ported from pilot/cxr_pilot/semtra.py bootstrap_stability (6a0dbecf)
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
    rep_maps = [dict((p, c) for c, p in pairs) for pairs in replicates]  # noqa: C402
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


# Ported from pilot/cxr_pilot/semtra.py fit_boolean_thresholds (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py boolean_states (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py _as_symbol_matrix (6a0dbecf)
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


# Ported from pilot/cxr_pilot/semtra.py _rule_id (6a0dbecf)
def _rule_id(antecedents: Sequence[tuple[int, str, int]], consequent: int) -> str:
    body = ";".join(f"{j}:{name}={v}" for j, name, v in sorted(antecedents))
    return hashlib.sha256(f"{_RULE_ID_PREFIX}|{body}|=>{int(consequent)}".encode()).hexdigest()[:16]


# Ported from pilot/cxr_pilot/semtra.py _granules (6a0dbecf)
def _granules(sub: NDArray[np.int64], radix: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Hash the fixed ordered signature of complete rows; returns (first index, inverse)."""
    mult = np.concatenate(([1], np.cumprod(radix[:-1]))).astype(np.int64)
    key = sub @ mult
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return first, inv.ravel()


# Ported from pilot/cxr_pilot/semtra.py discover_rules (6a0dbecf)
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
