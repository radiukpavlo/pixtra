"""WEDD discretisation and state stability (SPECIFICATION.md 4.0.0 §11.3 "Discretization into symbolic states",
§11.3.1 E12-E14, §11.3.2 snapping, §11.4 "Bootstrap and per-object state stability"; ``configs/wedd.yaml``).

What is implemented here (pure numpy/scipy, no data):

* :func:`fit`: the exact WEDD profile ``wedd_gaussian_mm_v1`` (primary) and its registered comparators
  ``wedd_uniform_mm_v1`` (P5 uniform counting kernel), ``entropy_only_v1`` and ``three_quantile_v1``. Candidates are
  the midpoints between adjacent unique values; both children need ``max(10, ceil(0.02 * N_anchor_train))``
  anchors; candidates with an information gain below 1e-3 bits are rejected; ``J = 0.65 H~ + 0.35 p~`` (min-max
  normalised over the valid candidates, a zero range maps to zero) is minimised; ties go to the larger child minimum
  support, then the smaller cut; growth is best-first with at most three bins and depth two. Constant or
  missing-only attributes give no cut. From v4 (ADR-0004 decision 19) the cut-points are fitted on the cross-fitted
  out-of-fold train anchor rows ``B^cf``; the caller passes those rows (one anchor per patient, §11.1) and
  ``N_anchor_train``.
* :class:`Quantizer`: the state index of a value; bins ``(-inf, t1], (t1, t2], ..., (t_last, +inf)`` are
  right-closed at every cut; unavailable values map to :data:`UNAVAILABLE` (the state ``?``).
* :func:`bootstrap_stability`: 500 patient-anchor bootstrap refits with the identical configuration; a cut recurs
  if a replicate has a cut at the same node path within ``0.1 x training IQR`` (fallback ``0.1 x training SD``);
  a cut is retained only with recurrence >= 0.60 (judged on raw cuts, before snapping).
* :func:`per_object_stability`: at least four of five valid fold-mapper symbols must agree with the final symbol,
  otherwise the object is ``UNSTABLE_ESTIMATE`` for that feature; the disagreement rate on train rows enters
  :func:`stability_gate` (<= 10 %, §11.2).
* :func:`snap_cuts` and :func:`bin_predicates`: §11.3.2 snapping (2 significant figures, integer counts to level
  boundaries, duplicates dropped, under-supported bins merged, every action logged) and the positive-form predicate
  of every right-closed bin (:class:`cxr_audit.semtra.production_rules.Predicate`), the input of
  :func:`cxr_audit.semtra.roughsets.candidate_ladder`.
* :func:`fit_boolean_thresholds` / :func:`boolean_states`: §11.3 item 3 (Youden threshold and the central 20 %
  uncertain band on the out-of-fold train anchors, supervised by the reference presence; thresholds snapped).

Implementation readings (to confirm):

1. WEDD bandwidth, SD (``ddof=1``) and IQR (NumPy linear percentiles) are computed on the members of the node being
   split (E13 is written for "a current node containing n eligible anchor objects"); the gain filter is part of
   candidate validity, so the min-max normalisation of E14 runs over the candidates meeting both the support and the
   gain requirement (pilot readings 1-2).
2. Best-first priority is the node's contribution to the total entropy reduction, ``(n_node / N) * gain`` of its best
   candidate (SPEC names best-first growth without defining the priority); equal priorities go to the
   lexicographically smaller node path (root ``"0"``, children ``path + "L"`` / ``path + "R"``).
3. ``N_anchor_train`` in the minimum leaf is the size of the rulebook's discovery anchor universe passed by the
   caller, not the number of non-missing values of the attribute; more fitting rows than ``N_anchor_train`` is an
   error (the rows must be one anchor per patient). Bootstrap refits keep the original integer minimum leaf.
4. ``configs/bootstrap.yaml`` ``threshold_bootstrap`` (500 replicates, unit ``patient_anchor``) names no seed, so
   :func:`bootstrap_stability` requires the caller to pass ``seed`` explicitly.
5. An attribute with no retained cut has a single state and offers no predicate; :func:`stability_gate` reports it
   as ``no_retained_cut`` (not eligible for discovery). The per-object disagreement rate is taken over the objects
   whose final symbol is available; fewer than four valid fold symbols means "unstable".
6. Snapping is in natural units, exactly as :func:`cxr_audit.semtra.production_rules.snap_threshold` (which
   ``learn_rulebook`` re-applies); for power-of-ten unit conversions (fraction to percent) this equals snapping in
   the display unit. Integer-count cuts snap to ``floor(t)`` (``x <= k`` versus ``x >= k + 1``, identical on
   integers). An under-supported bin is merged by dropping the bounding cut nearer to the bin's median (an edge bin
   drops its only cut; an empty bin uses the midpoint of its cuts; an equidistant tie drops the lower cut); the
   smallest such bin is merged first (ties: the lower bin).
7. The Boolean uncertain band is centred on the Youden threshold: ``delta`` is the midpoint between the k-th and the
   next strictly larger distance ``|p - theta|`` with ``k = ceil(0.20 n)``, so the open band holds the ``k`` scores
   nearest to ``theta`` (pilot reading 7); ``theta - delta`` and ``theta + delta`` are then snapped to 2 significant
   figures, ``present`` if ``p >= upper``, ``absent`` if ``p <= lower``, ``uncertain`` otherwise. ``uncertain`` is a
   named state in v4 (§11.3.2), not an unavailable value (v3 coded it ``?``).
"""

from __future__ import annotations

import bisect
import dataclasses
import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import xlogy

from cxr_audit.semtra.production_rules import Predicate, snap_threshold

UNAVAILABLE = -1
BOOLEAN_LEVELS = ("absent", "uncertain", "present")
RECURRENCE_MIN = 0.60          # configs/wedd.yaml stability_gate.recurrence_min
TOLERANCE_FRACTION = 0.10      # configs/wedd.yaml stability_gate.match_tolerance (0.10 x IQR, fallback 0.10 x SD)
BOOTSTRAP_REPLICATES = 500     # configs/wedd.yaml stability_gate.replicates
FOLD_MAPPERS = 5               # configs/wedd.yaml per_object_stability.fold_mappers
MIN_AGREE = 4                  # configs/wedd.yaml per_object_stability.agreement_required (4 of 5)
# R27 library default: S14 reads it from configs/v4/rules.yaml (stageio.fitting.discovery_constants), and
# tests/test_r27_config_reader.py asserts that this copy equals it.
MAX_OBJECT_DISAGREEMENT = 0.10  # SPECIFICATION.md §11.2 post-discretization stability gate
UNSTABLE_ESTIMATE = "UNSTABLE_ESTIMATE"

_LN2 = math.log(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_CHUNK_ELEMENTS = 1 << 18  # Gaussian kernel terms per chunk (memory-bounded exact sums; §11.3.1)


# ----------------------------------------------------------------------------- profiles


@dataclass(frozen=True)
class WeddProfile:
    """One discretisation profile of ``configs/wedd.yaml`` (defaults: ``wedd_gaussian_mm_v1``)."""

    name: str = "wedd_gaussian_mm_v1"
    kind: str = "wedd"                 # wedd | quantile
    kernel: str = "gaussian"           # gaussian | uniform_counting
    weight_entropy: float = 0.65
    weight_density: float = 0.35
    min_gain_bits: float = 1e-3
    max_depth: int = 2
    max_bins: int = 3
    role: str = "primary"

    def __post_init__(self) -> None:
        if self.kind not in ("wedd", "quantile"):
            raise ValueError(f"{self.name}: unknown profile kind {self.kind!r}")
        if self.kernel not in ("gaussian", "uniform_counting"):
            raise ValueError(f"{self.name}: unknown kernel {self.kernel!r}")
        if not (0.0 <= self.weight_entropy <= 1.0 and 0.0 <= self.weight_density <= 1.0):
            raise ValueError(f"{self.name}: weights must lie in [0, 1]")
        if self.max_bins < 1 or self.max_depth < 0:
            raise ValueError(f"{self.name}: max_bins must be >= 1 and max_depth >= 0")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], name: str) -> WeddProfile:
        """Resolve ``profiles[name]`` of ``configs/wedd.yaml`` (with ``inherits``)."""

        profiles = cfg["profiles"]
        if name not in profiles:
            raise KeyError(f"unknown discretisation profile {name!r}; known: {sorted(profiles)}")
        merged: dict[str, Any] = {}
        chain, cur = [], name
        while cur is not None:
            chain.append(profiles[cur])
            cur = profiles[cur].get("inherits")
        for entry in reversed(chain):
            merged.update({k: v for k, v in entry.items() if k != "inherits"})
        if "quantile" in name:
            return cls(name=name, kind="quantile", role=str(merged.get("role", "comparator")))
        return cls(name=name, kind="wedd", kernel=str(merged["kernel"]),
                   weight_entropy=float(merged["weight_entropy"]), weight_density=float(merged["weight_density"]),
                   min_gain_bits=float(merged["min_gain_bits"]), max_depth=int(merged["max_depth"]),
                   max_bins=int(merged["max_bins"]), role=str(merged.get("role", "primary")))


PROFILES: dict[str, WeddProfile] = {
    "wedd_gaussian_mm_v1": WeddProfile(),
    "wedd_uniform_mm_v1": WeddProfile(name="wedd_uniform_mm_v1", kernel="uniform_counting", role="sensitivity"),
    "entropy_only_v1": WeddProfile(name="entropy_only_v1", weight_entropy=1.0, weight_density=0.0, role="comparator"),
    "three_quantile_v1": WeddProfile(name="three_quantile_v1", kind="quantile", role="comparator"),
}
PRIMARY_PROFILE = "wedd_gaussian_mm_v1"


def min_leaf_for(n_anchor_train: int) -> int:
    """``max(10, ceil(0.02 * N_anchor_train))`` in exact integer arithmetic."""

    return max(10, -(-2 * int(n_anchor_train) // 100))


# ----------------------------------------------------------------------------- quantizer


@dataclass(frozen=True)
class Quantizer:
    """State index of a value: bins are right-closed at every cut (a value equal to a cut is in the lower bin)."""

    cuts: Sequence[float] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        cuts = tuple(float(c) for c in self.cuts)
        if not all(math.isfinite(c) for c in cuts):
            raise ValueError("cuts must be finite")
        if any(b <= a for a, b in itertools.pairwise(cuts)):
            raise ValueError("cuts must be strictly increasing")
        object.__setattr__(self, "cuts", cuts)

    @property
    def n_states(self) -> int:
        return len(self.cuts) + 1

    def __call__(self, value: float) -> int:
        if value is None:
            return UNAVAILABLE
        try:
            v = float(value)
        except (TypeError, ValueError):
            return UNAVAILABLE
        if not math.isfinite(v):
            return UNAVAILABLE
        return bisect.bisect_left(self.cuts, v)

    def apply(self, values: Any) -> np.ndarray:
        """Vectorised :meth:`__call__` (any shape); non-finite values map to :data:`UNAVAILABLE`."""

        v = np.asarray(values, dtype=np.float64)
        out = np.searchsorted(np.asarray(self.cuts, dtype=np.float64), v, side="left").astype(np.int64)
        out[~np.isfinite(v)] = UNAVAILABLE
        return out


# ----------------------------------------------------------------------------- WEDD core (E12-E14)


def _entropy_bits(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """E12 binary entropy in bits with ``0 log 0 = 0``; ``n`` must be positive."""

    p = k / n
    return -(xlogy(p, p) + xlogy(1.0 - p, 1.0 - p)) / _LN2


def _minmax(x: np.ndarray) -> np.ndarray:
    lo = float(x.min())
    span = float(x.max()) - lo
    if span <= 0.0 or not math.isfinite(span):
        return np.zeros_like(x)
    return (x - lo) / span


def _gaussian_density(t: np.ndarray, u: np.ndarray, c: np.ndarray, n: int, h: float) -> np.ndarray:
    """Exact E13 Gaussian KDE at ``t`` from unique values ``u`` with multiplicities ``c``, in bounded chunks."""

    out = np.empty(t.size, dtype=np.float64)
    scale = 1.0 / (h * math.sqrt(2.0))
    ts, us, weights = t * scale, u * scale, c.astype(np.float64)
    step = max(1, _CHUNK_ELEMENTS // max(1, u.size))
    for s in range(0, t.size, step):
        blk = np.exp(-np.square(ts[s:s + step, None] - us[None, :]))
        out[s:s + blk.shape[0]] = (blk * weights).sum(axis=1)
    return out / (n * h * _SQRT_2PI)


def _uniform_density(t: np.ndarray, u: np.ndarray, c: np.ndarray, n: int, h: float) -> np.ndarray:
    """P5 uniform counting kernel ``K(u) = 1/2 * 1{|u| <= 1}``: ``#{|t - z| <= h} / (2 n h)``."""

    cum = np.concatenate(([0], np.cumsum(c)))
    lo = np.searchsorted(u, t - h, side="left")
    hi = np.searchsorted(u, t + h, side="right")
    return 0.5 * (cum[hi] - cum[lo]).astype(np.float64) / (n * h)


def _evaluate_node(zn: np.ndarray, yn: np.ndarray, *, n_total: int, min_leaf: int, profile: WeddProfile,
                   bandwidth_mult: float, store_candidates: bool) -> dict[str, Any]:
    """Best WEDD split of one node (sorted values ``zn``): diagnostics and the choice."""

    n, n_pos = int(zn.size), int(yn.sum())
    info: dict[str, Any] = {"n": n, "n_pos": n_pos, "best_cut": None}
    if n == 0:
        info.update(status="leaf_empty", entropy=0.0)
        return info
    h_node = float(_entropy_bits(np.array([float(n_pos)]), np.array([float(n)]))[0])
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
    n_right, k_right = n - n_left, n_pos - k_left
    lo_v, hi_v = u[:-1], u[1:]
    t = lo_v + (hi_v - lo_v) * 0.5
    bad = ~((t >= lo_v) & (t < hi_v))          # adjacent floating-point values: the cut is the lower value
    t[bad] = lo_v[bad]
    nl, nr = n_left.astype(np.float64), n_right.astype(np.float64)
    h_cand = (nl / n) * _entropy_bits(k_left.astype(np.float64), nl) \
        + (nr / n) * _entropy_bits(k_right.astype(np.float64), nr)
    gain = h_node - h_cand
    support_ok = (n_left >= min_leaf) & (n_right >= min_leaf)
    valid = support_ok & (gain >= profile.min_gain_bits)
    info.update(n_support_valid=int(support_ok.sum()), n_valid=int(valid.sum()))
    if iqr > 0.0:
        bandwidth, rule = 0.9 * min(sd, iqr / 1.349) * n ** (-0.2), "robust"
    else:
        bandwidth, rule = 0.9 * sd * n ** (-0.2), "sd_fallback_iqr_zero"
    bandwidth *= bandwidth_mult
    info.update(bandwidth=bandwidth, bandwidth_rule=rule)
    if store_candidates:
        info["candidates"] = {"t": t.copy(), "H": h_cand.copy(), "gain": gain.copy(), "n_left": n_left.copy(),
                              "n_right": n_right.copy(), "valid": valid.copy(), "density": None}
    if not valid.any():
        info.update(status="leaf_no_valid_candidate")
        return info
    idx = np.flatnonzero(valid)
    tv, hv = t[idx], h_cand[idx]
    h_norm = _minmax(hv)
    info.update(H_min=float(hv.min()), H_max=float(hv.max()))
    if profile.weight_density > 0.0:
        dens_fn = _gaussian_density if profile.kernel == "gaussian" else _uniform_density
        dens = dens_fn(tv, u, counts, n, float(bandwidth))
        p_norm = _minmax(dens)
        info.update(density_min=float(dens.min()), density_max=float(dens.max()))
        if store_candidates:
            full = np.full(t.size, np.nan)
            full[idx] = dens
            info["candidates"]["density"] = full
    else:
        p_norm = np.zeros_like(hv)
        info.update(density_min=None, density_max=None)
    j_obj = profile.weight_entropy * h_norm + profile.weight_density * p_norm
    min_support = np.minimum(n_left[idx], n_right[idx])
    b = int(np.lexsort((tv, -min_support, j_obj))[0])   # J ascending, larger child minimum support, smaller t
    ib = int(idx[b])
    info.update(status="evaluated", best_cut=float(tv[b]), best_k=int(n_left[ib]), gain=float(gain[ib]),
                J=float(j_obj[b]), n_left=int(n_left[ib]), n_right=int(n_right[ib]),
                priority=float(n / n_total * gain[ib]))
    return info


def _fit_wedd_core(zs: np.ndarray, ys: np.ndarray, *, min_leaf: int, profile: WeddProfile, bandwidth_mult: float,
                   store_candidates: bool) -> tuple[list[tuple[float, str]], list[dict[str, Any]]]:
    """Best-first WEDD growth on sorted ``zs``: ``[(cut, node_path)]`` and the node records."""

    n_total = int(zs.size)
    root: dict[str, Any] = {"path": "0", "depth": 0, "start": 0, "stop": n_total, "lower": -math.inf,
                            "upper": math.inf}
    all_nodes = [root]

    def evaluate(node: dict[str, Any]) -> None:
        a, b = node["start"], node["stop"]
        node.update(_evaluate_node(zs[a:b], ys[a:b], n_total=n_total, min_leaf=min_leaf, profile=profile,
                                   bandwidth_mult=bandwidth_mult, store_candidates=store_candidates))

    cuts: list[tuple[float, str]] = []
    if n_total == 0:
        root.update(n=0, n_pos=0, status="leaf_empty", best_cut=None)
    elif profile.max_bins >= 2 and profile.max_depth >= 1:
        evaluate(root)
    else:
        root.update(n=n_total, n_pos=int(ys.sum()), status="leaf_limits", best_cut=None)
    leaves = [root]
    while len(cuts) + 1 < profile.max_bins:
        splittable = [nd for nd in leaves if nd.get("best_cut") is not None and nd["depth"] < profile.max_depth]
        if not splittable:
            break
        node = min(splittable, key=lambda nd: (-nd["priority"], nd["path"]))
        leaves.remove(node)
        node["status"] = "split"
        cut = float(node["best_cut"])
        cuts.append((cut, node["path"]))
        mid = node["start"] + int(node["best_k"])
        for side, (a, b, lower, upper) in (("L", (node["start"], mid, node["lower"], cut)),
                                           ("R", (mid, node["stop"], cut, node["upper"]))):
            child = {"path": node["path"] + side, "depth": node["depth"] + 1, "start": a, "stop": b, "lower": lower,
                     "upper": upper}
            all_nodes.append(child)
            leaves.append(child)
            if len(cuts) + 1 >= profile.max_bins:
                child.update(n=b - a, n_pos=int(ys[a:b].sum()), status="leaf_bin_limit_not_evaluated", best_cut=None)
            elif child["depth"] >= profile.max_depth:
                child.update(n=b - a, n_pos=int(ys[a:b].sum()), status="leaf_depth_limit", best_cut=None)
            else:
                evaluate(child)
    for nd in leaves:
        if nd.get("status") == "evaluated":
            nd["status"] = "leaf_bin_limit" if nd["depth"] < profile.max_depth else "leaf_depth_limit"
            nd["proposed_cut"] = nd.pop("best_cut")
            nd["best_cut"] = None
    records = []
    for nd in all_nodes:
        rec = {k: v for k, v in nd.items() if k not in ("start", "stop", "best_k", "best_cut")}
        rec["chosen_cut"] = nd.get("best_cut") if nd.get("status") == "split" else None
        rec["child_supports"] = (rec.get("n_left"), rec.get("n_right")) if rec["chosen_cut"] is not None else None
        records.append(rec)
    return sorted(cuts), records


def _fit_quantile_core(zs: np.ndarray, min_leaf: int, max_bins: int) -> tuple[list[tuple[float, str]],
                                                                              list[dict[str, Any]]]:
    """``three_quantile_v1``: 1/3 and 2/3 quantiles, duplicates removed, under the same support and bin limits."""

    n = int(zs.size)
    rec: dict[str, Any] = {"path": "Q", "depth": 0, "n": n, "status": "quantile", "dropped": []}
    if n == 0:
        rec["status"] = "leaf_empty"
        return [], [rec]
    raw = np.quantile(zs, [1.0 / 3.0, 2.0 / 3.0])
    rec["raw_quantiles"] = [float(raw[0]), float(raw[1])]
    proposals: list[tuple[float, str]] = []
    for value, label in zip(raw.tolist(), ("q1_3", "q2_3"), strict=True):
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
            rec["dropped"].append({"cut": value, "path": label, "reason": "support", "n_bin": n_mid,
                                   "n_right": n_right})
    rec["chosen_cuts"] = [c for c, _ in accepted]
    return accepted, [rec]


def _run(zs: np.ndarray, ys: np.ndarray, profile: WeddProfile, *, min_leaf: int, bandwidth_mult: float,
         store_candidates: bool) -> tuple[list[tuple[float, str]], list[dict[str, Any]]]:
    if profile.kind == "quantile":
        return _fit_quantile_core(zs, min_leaf, profile.max_bins)
    return _fit_wedd_core(zs, ys, min_leaf=min_leaf, profile=profile, bandwidth_mult=bandwidth_mult,
                          store_candidates=store_candidates)


def _prepare(x: Any, d: Any) -> tuple[np.ndarray, np.ndarray, int]:
    """Fitting rows: finite value and finite binary decision; returns (values, decisions, n_excluded)."""

    z = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(d, dtype=np.float64).ravel()
    if y.shape != z.shape:
        raise ValueError(f"x and d differ in length: {z.size} vs {y.size}")
    keep = np.isfinite(z) & np.isfinite(y)
    if not np.all((y[keep] == 0.0) | (y[keep] == 1.0)):
        raise ValueError("d must be a binary 0/1 decision vector (non-finite rows are excluded)")
    return z[keep], y[keep].astype(np.int64), int(keep.size - keep.sum())


def _spread(z: np.ndarray) -> tuple[float, float]:
    if z.size < 2:
        return 0.0, 0.0
    q25, q75 = np.percentile(z, [25.0, 75.0])
    return float(q75 - q25), float(z.std(ddof=1))


@dataclass(frozen=True)
class WeddFit:
    """Fitted raw cut-points of one attribute (before the stability gate and snapping)."""

    profile: str
    cuts: list[float]
    cut_paths: list[str]
    min_leaf: int
    n_anchor_train: int
    n_fit: int
    n_excluded: int
    training_iqr: float
    training_sd: float
    config: Mapping[str, Any]
    nodes: tuple[Mapping[str, Any], ...]
    fit_hash: str

    @property
    def quantizer(self) -> Quantizer:
        return Quantizer(tuple(self.cuts))

    def thresholds_record(self) -> dict[str, Any]:
        """JSON-ready record for ``thresholds.json`` (candidate arrays are left to ``wedd_candidates.parquet``)."""

        nodes = [{k: v for k, v in nd.items() if k != "candidates"} for nd in self.nodes]
        return {"profile": self.profile, "cuts": list(self.cuts), "cut_paths": list(self.cut_paths),
                "min_leaf": self.min_leaf, "n_anchor_train": self.n_anchor_train, "n_fit": self.n_fit,
                "n_excluded": self.n_excluded, "training_iqr": self.training_iqr, "training_sd": self.training_sd,
                "config": dict(self.config), "nodes": nodes, "fit_hash": self.fit_hash}


def _resolve(profile: str | WeddProfile, *, max_bins: int | None, max_depth: int | None,
             min_gain_bits: float | None, weight_entropy: float | None) -> WeddProfile:
    if isinstance(profile, WeddProfile):
        prof = profile
    elif profile in PROFILES:
        prof = PROFILES[profile]
    else:
        raise ValueError(f"unknown discretisation profile {profile!r}; known: {sorted(PROFILES)}")
    changes: dict[str, Any] = {}
    if max_bins is not None:
        changes["max_bins"] = int(max_bins)
    if max_depth is not None:
        changes["max_depth"] = int(max_depth)
    if min_gain_bits is not None:
        changes["min_gain_bits"] = float(min_gain_bits)
    if weight_entropy is not None:                      # sensitivity grid: one weight moves, the other follows
        changes["weight_entropy"] = float(weight_entropy)
        changes["weight_density"] = 1.0 - float(weight_entropy)
    return dataclasses.replace(prof, **changes) if changes else prof


def fit(x: Any, d: Any, *, profile: str | WeddProfile, n_anchor_train: int, max_bins: int | None = None,
        max_depth: int | None = None, min_gain_bits: float | None = None, weight_entropy: float | None = None,
        bandwidth_mult: float = 1.0, store_candidates: bool = False) -> WeddFit:
    """Fitted cuts of one attribute against the decision ``d`` (§11.3.1, E12-E14).

    ``x`` holds the attribute on the out-of-fold discovery anchors (non-finite = missing, excluded and counted) and
    ``d`` the rulebook's binary consequent on the same rows. ``n_anchor_train`` is the size of the discovery anchor
    universe (minimum leaf ``max(10, ceil(0.02 * N_anchor_train))``). The keyword overrides serve the prespecified
    sensitivity grid of ``configs/wedd.yaml``.
    """

    prof = _resolve(profile, max_bins=max_bins, max_depth=max_depth, min_gain_bits=min_gain_bits,
                    weight_entropy=weight_entropy)
    if int(n_anchor_train) < 1:
        raise ValueError("n_anchor_train must be a positive anchor count")
    if not (math.isfinite(bandwidth_mult) and bandwidth_mult > 0.0):
        raise ValueError("bandwidth_mult must be a positive finite number")
    z, y, n_excluded = _prepare(x, d)
    if z.size > int(n_anchor_train):
        raise ValueError(f"{z.size} fitting rows exceed N_anchor_train = {n_anchor_train}: pass one anchor per patient")
    leaf = min_leaf_for(n_anchor_train)
    order = np.argsort(z, kind="stable")
    pairs, nodes = _run(z[order], y[order], prof, min_leaf=leaf, bandwidth_mult=float(bandwidth_mult),
                        store_candidates=store_candidates)
    pairs = sorted(pairs)
    iqr, sd = _spread(z)
    config = {**dataclasses.asdict(prof), "min_leaf": leaf, "bandwidth_mult": float(bandwidth_mult),
              "bins": "right_closed", "spec_version": "4.0.0"}
    digest = hashlib.sha256()
    digest.update(json.dumps(config, sort_keys=True).encode())
    digest.update(np.ascontiguousarray(z).tobytes())
    digest.update(np.ascontiguousarray(y.astype(np.int8)).tobytes())
    digest.update(json.dumps([[float(c).hex(), p] for c, p in pairs]).encode())
    return WeddFit(profile=prof.name, cuts=[c for c, _ in pairs], cut_paths=[p for _, p in pairs], min_leaf=leaf,
                   n_anchor_train=int(n_anchor_train), n_fit=int(z.size), n_excluded=n_excluded, training_iqr=iqr,
                   training_sd=sd, config=config, nodes=tuple(nodes), fit_hash=digest.hexdigest())


# ----------------------------------------------------------------------------- stability (§11.4)


@dataclass(frozen=True)
class CutStability:
    """Bootstrap recurrence of every raw cut and the cuts retained by the >= 0.60 rule."""

    fit: WeddFit
    recurrence: tuple[float, ...]
    retained: tuple[bool, ...]
    per_cut: tuple[Mapping[str, Any], ...]
    tolerance: float
    tolerance_basis: str
    replicates: int
    seed: int
    n_groups: int
    min_recurrence: float

    @property
    def cuts(self) -> list[float]:
        return list(self.fit.cuts)

    @property
    def retained_cuts(self) -> list[float]:
        return [c for c, keep in zip(self.fit.cuts, self.retained, strict=True) if keep]


def bootstrap_stability(x: Any, d: Any, *, profile: str | WeddProfile, n_anchor_train: int, seed: int,
                        groups: Any = None, replicates: int = BOOTSTRAP_REPLICATES,
                        tolerance_fraction: float = TOLERANCE_FRACTION, min_recurrence: float = RECURRENCE_MIN,
                        **fit_options: Any) -> CutStability:
    """Patient-anchor bootstrap recurrence of each fitted cut (§11.4) [PRESPEC].

    The attribute is fitted once on all rows, then refitted on ``replicates`` resamples that draw the patient anchors
    (``groups``; ``None`` = each row is its own anchor) with replacement, with the identical configuration including
    the original integer minimum leaf. A cut recurs in a replicate if that replicate has a cut at the same node path
    within ``tolerance_fraction x training IQR`` (fallback ``x training SD``); an absent node or cut is
    non-recurrence. Resample indices come from ``numpy.random.default_rng(seed)``.
    """

    if int(replicates) < 1:
        raise ValueError("replicates must be >= 1")
    base = fit(x, d, profile=profile, n_anchor_train=n_anchor_train, **fit_options)
    prof = _resolve(profile, max_bins=fit_options.get("max_bins"), max_depth=fit_options.get("max_depth"),
                    min_gain_bits=fit_options.get("min_gain_bits"), weight_entropy=fit_options.get("weight_entropy"))
    bw = float(fit_options.get("bandwidth_mult", 1.0))
    z_all = np.asarray(x, dtype=np.float64).ravel()
    y_all = np.asarray(d, dtype=np.float64).ravel()
    keep = np.isfinite(z_all) & np.isfinite(y_all)
    zv, yv = z_all[keep], y_all[keep].astype(np.int64)
    if groups is None:
        gcode = np.arange(zv.size)
    else:
        g_all = np.asarray(groups).ravel()
        if g_all.size != z_all.size:
            raise ValueError("groups must align with x")
        _, gcode = np.unique(g_all[keep], return_inverse=True)
        gcode = gcode.ravel()
    n_groups = int(gcode.max()) + 1 if gcode.size else 0
    order = np.argsort(gcode, kind="stable")
    g_counts = np.bincount(gcode, minlength=n_groups)
    g_starts = np.concatenate(([0], np.cumsum(g_counts)[:-1])).astype(np.int64)
    rng = np.random.default_rng(seed)
    rep_maps: list[dict[str, float]] = []
    for _ in range(int(replicates)):
        drawn = rng.integers(0, n_groups, size=n_groups) if n_groups else np.empty(0, dtype=np.int64)
        lengths = g_counts[drawn]
        offsets = np.repeat(g_starts[drawn] - (np.cumsum(lengths) - lengths), lengths)
        rows = order[offsets + np.arange(int(lengths.sum()))]
        zb, yb = zv[rows], yv[rows]
        o = np.argsort(zb, kind="stable")
        pairs, _ = _run(zb[o], yb[o], prof, min_leaf=base.min_leaf, bandwidth_mult=bw, store_candidates=False)
        rep_maps.append({p: c for c, p in pairs})
    tol_basis = "iqr" if base.training_iqr > 0.0 else "sd"
    tol = tolerance_fraction * (base.training_iqr if tol_basis == "iqr" else base.training_sd)
    recurrence, retained, per_cut = [], [], []
    for cut, path in zip(base.cuts, base.cut_paths, strict=True):
        vals = np.array([m[path] for m in rep_maps if path in m], dtype=np.float64)
        matched = vals[np.abs(vals - cut) <= tol]
        k = int(matched.size)
        rec = k / len(rep_maps)
        recurrence.append(rec)
        retained.append(rec >= min_recurrence)
        per_cut.append({"cut": float(cut), "path": path, "recurrence": rec, "n_recurred": k,
                        "n_node_present": int(vals.size), "retained": rec >= min_recurrence,
                        "matched_min": float(matched.min()) if k else None,
                        "matched_max": float(matched.max()) if k else None,
                        "matched_sd": float(matched.std(ddof=1)) if k > 1 else None,
                        "matched_p025": float(np.quantile(matched, 0.025)) if k else None,
                        "matched_p975": float(np.quantile(matched, 0.975)) if k else None})
    return CutStability(fit=base, recurrence=tuple(recurrence), retained=tuple(retained), per_cut=tuple(per_cut),
                        tolerance=float(tol), tolerance_basis=tol_basis, replicates=int(replicates), seed=int(seed),
                        n_groups=n_groups, min_recurrence=float(min_recurrence))


@dataclass(frozen=True)
class ObjectStability:
    """Per-object state stability of one feature (§11.4): the stable mask and the disagreement rate."""

    stable: np.ndarray
    available: np.ndarray            # the final symbol is available (the denominator of the rate)
    disagreement_rate: float
    n_evaluated: int
    min_agree: int

    @property
    def flags(self) -> np.ndarray:
        """``UNSTABLE_ESTIMATE`` for an available final symbol with fewer than ``min_agree`` agreeing folds."""

        return np.where(self.available & ~self.stable, UNSTABLE_ESTIMATE, "").astype(object)


def per_object_stability(fold_symbols: Any, final_symbols: Any, *, min_agree: int = MIN_AGREE) -> ObjectStability:
    """At least ``min_agree`` of the fold mappers' valid symbols must equal the final symbol (§11.4).

    ``fold_symbols`` is ``(n, F)`` (the five outer-fold mappers decoded with the final quantizer; ``UNAVAILABLE`` for
    an invalid prediction) and ``final_symbols`` ``(n,)``. The disagreement rate is taken over the objects whose final
    symbol is available.
    """

    fs = np.asarray(fold_symbols, dtype=np.int64)
    fin = np.asarray(final_symbols, dtype=np.int64).ravel()
    if fs.ndim != 2 or fs.shape[0] != fin.size:
        raise ValueError("fold_symbols must be (n, F) aligned with final_symbols")
    if not 1 <= min_agree <= fs.shape[1]:
        raise ValueError(f"min_agree must lie in [1, {fs.shape[1]}]")
    agree = ((fs == fin[:, None]) & (fs != UNAVAILABLE)).sum(axis=1)
    has_final = fin != UNAVAILABLE
    stable = has_final & (agree >= min_agree)
    n_eval = int(has_final.sum())
    rate = float(1.0 - stable[has_final].mean()) if n_eval else math.nan
    return ObjectStability(stable=stable, available=has_final, disagreement_rate=rate, n_evaluated=n_eval,
                           min_agree=int(min_agree))


@dataclass(frozen=True)
class StabilityGate:
    """Post-discretization stability gate of one feature (§11.2)."""

    eligible: bool
    retained_cuts: tuple[float, ...]
    disagreement_rate: float
    reasons: tuple[str, ...]


def stability_gate(cuts: CutStability, objects: ObjectStability, *,
                   max_disagreement: float = MAX_OBJECT_DISAGREEMENT) -> StabilityGate:
    """Eligible for discovery iff at least one cut is retained (recurrence >= 0.60) and the per-object disagreement
    on train rows is <= ``max_disagreement`` (an ``NE`` rate fails)."""

    reasons = []
    if not cuts.retained_cuts:
        reasons.append("no_retained_cut")
    rate = objects.disagreement_rate
    if not (math.isfinite(rate) and rate <= max_disagreement):
        reasons.append("per_object_disagreement_above_limit" if math.isfinite(rate) else "per_object_rate_ne")
    return StabilityGate(eligible=not reasons, retained_cuts=tuple(cuts.retained_cuts), disagreement_rate=rate,
                         reasons=tuple(reasons))


# ----------------------------------------------------------------------------- snapping and predicates (§11.3.2)


@dataclass(frozen=True)
class SnappedCuts:
    cuts: tuple[float, ...]
    levels: tuple[str | None, ...]          # registered named level of each cut (None without named levels)
    integer: bool
    log: tuple[Mapping[str, Any], ...]

    @property
    def quantizer(self) -> Quantizer:
        return Quantizer(self.cuts)


def _nearest_level(value: float, named_levels: Mapping[str, float]) -> tuple[str, float]:
    return min(((str(k), float(t)) for k, t in named_levels.items()), key=lambda kv: (abs(kv[1] - value), kv[1]))


def snap_cuts(x: Any, cuts: Sequence[float], *, min_leaf: int, integer: bool = False, significant: int = 2,
              named_levels: Mapping[str, float] | None = None) -> SnappedCuts:
    """Snap retained raw cuts before discovery (§11.3.2) and log every snap, drop and merge.

    Continuous cuts are rounded to ``significant`` figures (or moved to the nearest registered named level),
    integer-count cuts to ``floor(t)``; coinciding snapped cuts keep one; a bin with fewer than ``min_leaf`` of the
    discovery values ``x`` is merged with its neighbour by dropping the bounding cut nearer to the bin's median.
    """

    log: list[dict[str, Any]] = []
    snapped: dict[float, str | None] = {}
    for raw in sorted(float(c) for c in cuts):
        if integer:
            value, level = float(math.floor(raw)), None
        elif named_levels:
            level, value = _nearest_level(raw, named_levels)
        else:
            value, level = snap_threshold(raw, significant), None
        if value in snapped:
            log.append({"action": "drop_duplicate", "raw": raw, "snapped": value})
            continue
        snapped[value] = level
        log.append({"action": "snap", "raw": raw, "snapped": value, "named_level": level})
    order = sorted(snapped)
    z = np.asarray(x, dtype=np.float64).ravel()
    z = np.sort(z[np.isfinite(z)])
    while order:
        edges = np.searchsorted(z, np.asarray(order), side="right")
        counts = np.diff(np.concatenate(([0], edges, [z.size])))
        small = [b for b in range(counts.size) if counts[b] < min_leaf]
        if not small:
            break
        b = min(small, key=lambda i: (int(counts[i]), i))
        if b == 0:
            drop = order[0]
        elif b == len(order):
            drop = order[-1]
        else:
            lo, hi = order[b - 1], order[b]
            members = z[(z > lo) & (z <= hi)]
            centre = float(np.median(members)) if members.size else 0.5 * (lo + hi)
            drop = hi if abs(hi - centre) < abs(centre - lo) else lo
        log.append({"action": "merge", "bin": int(b), "n_bin": int(counts[b]), "dropped": drop, "min_leaf": min_leaf})
        order.remove(drop)
    return SnappedCuts(cuts=tuple(order), levels=tuple(snapped[c] for c in order), integer=bool(integer),
                       log=tuple(log))


def bin_predicates(feature: str, cuts: Sequence[float] | SnappedCuts, *, integer: bool = False,
                   display_name: str | None = None, display_unit: str | None = None,
                   levels: Sequence[str | None] | None = None) -> tuple[Predicate, ...]:
    """Positive-form predicate of every right-closed bin: ``<= t1``, ``in (t_k, t_k+1]``, ``> t_last``.

    Integer counts use ``<= k`` and ``>= k + 1`` (``integer=True``; the cut ``k`` stands for ``x <= k``). No cut means a
    single state and no predicate. The i-th predicate matches exactly the values in state ``i`` of
    ``Quantizer(cuts)``.
    """

    if isinstance(cuts, SnappedCuts):
        integer, levels, cut_values = cuts.integer, cuts.levels, cuts.cuts
    else:
        cut_values = tuple(float(c) for c in cuts)
    Quantizer(cut_values)                                    # validates order and finiteness
    if not cut_values:
        return ()
    lv = list(levels) if levels is not None else [None] * len(cut_values)
    if len(lv) != len(cut_values):
        raise ValueError("one named level per cut is required")

    def make(op: str, value: Any, level: str | None) -> Predicate:
        return Predicate(feature, op, value, display_name, display_unit, level, integer)

    out = [make("<=", cut_values[0], lv[0])]
    for i in range(len(cut_values) - 1):
        span = f"{lv[i]}..{lv[i + 1]}" if lv[i] is not None and lv[i + 1] is not None else None
        out.append(make("in", (cut_values[i], cut_values[i + 1]), span))
    out.append(make(">=", cut_values[-1] + 1.0, lv[-1]) if integer else make(">", cut_values[-1], lv[-1]))
    return tuple(out)


def level_predicates(feature: str, levels: Sequence[str] = BOOLEAN_LEVELS, *, display_name: str | None = None,
                     display_unit: str | None = None) -> tuple[Predicate, ...]:
    """``feature == level`` for every named state (native states, reconstructed Booleans)."""

    return tuple(Predicate(feature, "==", str(level), display_name, display_unit) for level in levels)


# ----------------------------------------------------------------------------- reconstructed Booleans (§11.3 item 3)


@dataclass(frozen=True)
class BooleanThresholds:
    theta: float
    delta: float
    lower: float          # snapped theta - delta: absent if p <= lower
    upper: float          # snapped theta + delta: present if p >= upper
    details: Mapping[str, Any] = field(default_factory=dict)


def fit_boolean_thresholds(prob: Any, reference: Any, *, central_fraction: float = 0.20,
                           significant: int = 2) -> BooleanThresholds:
    """Youden threshold ``theta`` (rule "present if p >= theta"; ties: the smallest score) and the half-width
    ``delta`` of the uncertain band holding the central ``central_fraction`` of the scores around ``theta``, fitted on
    the out-of-fold train anchors against the reference presence (never the decision attribute)."""

    p = np.asarray(prob, dtype=np.float64).ravel()
    r = np.asarray(reference, dtype=np.float64).ravel()
    if p.shape != r.shape:
        raise ValueError("prob and reference differ in length")
    keep = np.isfinite(p) & np.isfinite(r)
    p, r = p[keep], r[keep]
    if not np.all((r == 0.0) | (r == 1.0)):
        raise ValueError("reference must be binary 0/1")
    pos, neg = np.sort(p[r == 1.0]), np.sort(p[r == 0.0])
    if pos.size == 0 or neg.size == 0:
        raise ValueError("both reference classes are required for a Youden threshold")
    thr = np.unique(p)
    tp = pos.size - np.searchsorted(pos, thr, side="left")
    fp = neg.size - np.searchsorted(neg, thr, side="left")
    youden = tp / pos.size - fp / neg.size
    b = int(np.argmax(youden))
    theta = float(thr[b])
    k = max(1, math.ceil(round(central_fraction * p.size, 9)))
    dist = np.sort(np.abs(p - theta))
    dk = float(dist[k - 1])
    larger = dist[dist > dk]
    delta = dk + (float(larger[0]) - dk) * 0.5 if larger.size else float(np.nextafter(dk, np.inf))
    if not delta > dk:
        delta = float(np.nextafter(dk, np.inf))
    lower, upper = snap_threshold(theta - delta, significant), snap_threshold(theta + delta, significant)
    details = {"youden_j": float(youden[b]), "sensitivity": float(tp[b] / pos.size),
               "specificity": float(1.0 - fp[b] / neg.size), "n": int(p.size), "n_pos": int(pos.size),
               "n_neg": int(neg.size), "k_band": int(k), "raw_lower": theta - delta, "raw_upper": theta + delta}
    return BooleanThresholds(theta=theta, delta=delta, lower=lower, upper=upper, details=details)


def boolean_states(prob: Any, thresholds: BooleanThresholds | tuple[float, float]) -> np.ndarray:
    """Named states (object array): ``present`` if ``p >= upper``, ``absent`` if ``p <= lower``, ``uncertain``
    otherwise; ``None`` for a non-finite score (state ``?``)."""

    lower, upper = (thresholds.lower, thresholds.upper) if isinstance(thresholds, BooleanThresholds) else thresholds
    if not float(lower) <= float(upper):
        raise ValueError("need lower <= upper")
    p = np.asarray(prob, dtype=np.float64)
    out = np.full(p.shape, None, dtype=object)
    fin = np.isfinite(p)
    out[fin] = "uncertain"
    out[fin & (p <= lower)] = "absent"
    out[fin & (p >= upper)] = "present"
    return out
