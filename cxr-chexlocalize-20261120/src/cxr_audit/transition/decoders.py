"""Symbolic decoders of reconstructed targets and the Boolean logistic calibrator (SPECIFICATION.md §9.5 "Decoders and
calibration of reconstructed targets"; §11.3 item 3; §11.3.1).

The raw reconstruction stays the primary quantity: S13 metrics and the ETM action metrics read it unprojected
(§9.5, "Clipping never conceals transition failure"). Every symbolic use decodes it first: S12 fits one calibrator per
Boolean target, cell and seed and logs the decoding of every reconstructed cohort; S14 stores each attribute's decoder
spec in its cut-point record (``cut_points.json`` ``attributes.<name>.decoder``), so S14, S16, S17, the stability refits
and the audits all decode a raw value the same way (:func:`symbolic`).

Implementation readings (the coordination request's DQ1-DQ5: DQ1, DQ3 and DQ5 dispositioned as technical readings by
the Codex source review of ec6e489, DQ2 and DQ4 decided by the PI):

* Domains come from the registry ``domain`` (merge keys resolved). A ``float64`` fraction with a finite domain is
  bounded geometry (rule ``bounded``); an ``int32`` count is a count (rule ``count``); a Boolean is decoded by its
  calibrator (rule ``logistic``); every other target, and every measured-B oracle attribute, by the identity.
* Bounded geometry: a finite value more than 5 % of the interval width outside the domain is
  ``NUMERIC_DOMAIN_BLOCKED``; any other finite value is projected onto the domain. Counts (DQ1, the explicit count
  rule): a value below -0.1 is blocked, any other is floored at zero and never rounded (WEDD reads expected counts); a
  finite upper domain is logged as a range violation (``n_above_domain``) and never applied, so the bounded-fraction
  decoder never reaches a count. A non-finite value is unavailable, not blocked. A blocked or unavailable value
  decodes to ``NaN``, which never matches a predicate (state ``?``, §11.3).
* The domain parameters are bound to the recipe and the registry, never tuned by a spec: :func:`decode` reads the
  frozen :data:`DOMAIN_TOLERANCE`, :data:`COUNT_FLOOR` and :data:`COUNT_BLOCK_BELOW` (``configs/transition.yaml``
  ``decoders``), a spec records them and :func:`check_spec` refuses any other recorded value, and the S12 receipt's
  domain decoders must equal the registry's (:func:`decoder_spec`; checked when S14 reads them and at the rules
  freeze).
* Booleans: ``sigmoid(a * score + b)`` with ``a >= 0`` (DQ3: unpenalised maximum likelihood by Newton, one anchor
  study per patient, no other weighting). If the scores separate the classes the likelihood has no maximum
  (``PENDING_CALIBRATOR_SEPARATION``, not resolved here). If the unconstrained slope is not positive, or every score is
  equal with both classes present (the intercept-only maximum is finite and the slope is not identified; Codex review
  of ec6e489, R1), the constrained optimum is ``a = 0`` and every probability is equal: the target yields no
  reconstructed-Boolean states and carries the typed reason :data:`SLOPE_ZERO` (PI decision A7-SCI-20261022-K38,
  DQ2). K38 also puts it in every family it belongs to as ``NE``, counted as p = 1 in m and never rejected (with K13):
  :func:`family_ne` supplies those member fields, but no producer applies it yet. The family producers are held
  (``eval.expected_scope``: real F1-F2 at ``PENDING_D_F12``, F3-F5 at ``PENDING_A7_FAMILY_SCOPE``) and must apply it
  when they are built, and so must the S19 expected scope. Separation and the other statuses that are not ``OK`` stay
  holds (:func:`calibrator_held`). The Youden threshold is a rank statistic, but the uncertain band (the central 20 %
  of the calibrated scores by distance from the threshold) and the two-significant-digit snapping of its bounds are
  computed on the calibrated scale, so the states of §11.3 item 3 generally differ from states fitted on raw scores.
* DQ4 (PI decision A7-SCI-20261022-K40): :func:`unprojected` serves the named descriptive unprojected symbolic
  sensitivity, which only S17 reports so far (next to its route accounting). S16 pooled-validation certification does
  not report it yet: SPEC §9.5 and K40 recompute the decision frames and the route accounting, so that part is held
  under R3 of the Codex review of ec6e489, and whether S16 must report it is Stream 3's own scope question to the
  integrator. This decoder work is therefore neither complete nor Freeze-1-ready.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

DOMAIN_TOLERANCE = 0.05          # §9.5: block values more than 5 % of the interval width outside the domain
COUNT_FLOOR = 0.0                # §9.5: counts are floored at zero
COUNT_BLOCK_BELOW = -0.1         # §9.5: count scores below -0.1 are blocked
BLOCKED = "NUMERIC_DOMAIN_BLOCKED"
ROUTE_CODE = "FEATURE_DOMAIN_BLOCKED"  # the feature-scope route code of a blocked antecedent (semtra.routes)
RULES = ("identity", "bounded", "count", "logistic")
IDENTITY: Mapping[str, Any] = {"rule": "identity"}

CALIBRATOR_OK = "OK"
SLOPE_ZERO = "CALIBRATOR_SLOPE_ZERO"      # K38 (DQ2): no reconstructed-Boolean states; NE in every family
SEPARATION = "PENDING_CALIBRATOR_SEPARATION"
CALIBRATOR_NE = "NE"                      # no rows, one class, or no convergence
CALIBRATOR_STATUSES = (CALIBRATOR_OK, SLOPE_ZERO, SEPARATION, CALIBRATOR_NE)
NEWTON_ITERS, NEWTON_TOL = 100, 1e-10


@dataclass(frozen=True)
class Decoded:
    """One decoded vector: ``values`` (``NaN`` where blocked or unavailable), the blocked and projected masks, and the
    range violations of the finite raw values (outside the domain, or a Boolean score outside [0, 1])."""

    values: np.ndarray
    blocked: np.ndarray
    projected: np.ndarray
    below: np.ndarray
    above: np.ndarray

    def summary(self) -> dict[str, int]:
        finite = ~np.isnan(self.values) | self.blocked
        return {"n": int(self.values.size), "n_finite": int(finite.sum()), "n_blocked": int(self.blocked.sum()),
                "n_projected": int(self.projected.sum()), "n_below_domain": int(self.below.sum()),
                "n_above_domain": int(self.above.sum())}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _number(v: Any) -> bool:
    """A finite real number; a Boolean, a string, ``None`` or an integer beyond the float range never is one."""

    if isinstance(v, bool) or not isinstance(v, int | float | np.integer | np.floating):
        return False
    try:
        return bool(np.isfinite(float(v)))
    except OverflowError:                # a JSON integer above the float range
        return False


def check_spec(spec: Mapping[str, Any]) -> None:
    """Refuse a decoder spec that :func:`decode` cannot apply exactly as frozen (a frozen record must carry a complete
    spec): an unknown rule; a bounded domain that is not a finite ``lower < upper``; a count ``domain_upper`` that is
    neither ``None`` nor finite; recorded domain parameters other than the frozen :data:`DOMAIN_TOLERANCE`,
    :data:`COUNT_FLOOR` and :data:`COUNT_BLOCK_BELOW`; a missing or unknown calibrator status; and calibrator numbers
    that do not fit their status (``OK``: a finite slope ``a > 0`` and a finite intercept ``b``; :data:`SLOPE_ZERO`:
    ``a = 0`` and a finite ``b``; separation and ``NE``: neither)."""

    rule = spec.get("rule") if isinstance(spec, Mapping) else None      # a spec that is no mapping has no rule
    if rule not in RULES:
        raise ValueError(f"unknown decoder rule {rule!r}")
    if rule == "bounded":
        lo, hi = spec.get("lower"), spec.get("upper")
        if not (_number(lo) and _number(hi) and hi > lo):
            raise ValueError("a bounded decoder needs finite lower < upper")
        if not (_number(spec.get("tolerance")) and spec["tolerance"] == DOMAIN_TOLERANCE):
            raise ValueError(f"a bounded decoder records the frozen tolerance {DOMAIN_TOLERANCE}, not "
                             f"{spec.get('tolerance')!r}")
    if rule == "count":
        upper = spec.get("domain_upper")
        if upper is not None and not _number(upper):
            raise ValueError(f"a count decoder's domain_upper is None or a finite number, not {upper!r}")
        floor, block = spec.get("floor"), spec.get("block_below")
        if not (_number(floor) and floor == COUNT_FLOOR and _number(block) and block == COUNT_BLOCK_BELOW):
            raise ValueError(f"a count decoder records the frozen floor {COUNT_FLOOR} and block_below "
                             f"{COUNT_BLOCK_BELOW}, not {floor!r} and {block!r}")
    if rule == "logistic":
        status, a, b = spec.get("calibrator_status"), spec.get("a"), spec.get("b")
        if status not in CALIBRATOR_STATUSES:
            raise ValueError(f"unknown calibrator status {status!r}")
        if status == CALIBRATOR_OK and not (_number(a) and a > 0 and _number(b)):
            raise ValueError("an OK logistic decoder needs a finite slope a > 0 and a finite intercept b")
        if status == SLOPE_ZERO and not (_number(a) and a == 0 and _number(b)):
            raise ValueError(f"a {SLOPE_ZERO} logistic decoder needs a = 0 and a finite intercept b")
        if status in (SEPARATION, CALIBRATOR_NE) and (a is not None or b is not None):
            raise ValueError(f"a {status} calibrator has no slope or intercept")


def decode(spec: Mapping[str, Any] | None, x: Any) -> Decoded:
    """Decode the raw reconstructions ``x`` with ``spec`` (the identity when ``spec`` is ``None``)."""

    spec = IDENTITY if spec is None else spec
    check_spec(spec)
    raw = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(raw)
    none = np.zeros(raw.shape, dtype=bool)
    rule = spec["rule"]
    if rule == "bounded":
        lo, hi = float(spec["lower"]), float(spec["upper"])
        tol = DOMAIN_TOLERANCE * (hi - lo)
        below, above = finite & (raw < lo), finite & (raw > hi)
        blocked = finite & ((raw < lo - tol) | (raw > hi + tol))
        projected = (below | above) & ~blocked
        values = np.where(finite & ~blocked, np.clip(raw, lo, hi), np.nan)
        return Decoded(values, blocked, projected, below, above)
    if rule == "count":                  # DQ1: an upper domain is logged (``above``), never applied
        upper = spec.get("domain_upper")
        below = finite & (raw < COUNT_FLOOR)
        above = finite & (raw > float(upper)) if upper is not None else none
        blocked = finite & (raw < COUNT_BLOCK_BELOW)
        projected = below & ~blocked
        values = np.where(finite & ~blocked, np.maximum(raw, COUNT_FLOOR), np.nan)
        return Decoded(values, blocked, projected, below, above)
    if rule == "logistic":
        if spec.get("calibrator_status") != CALIBRATOR_OK:
            raise ValueError(f"the calibrator is {spec.get('calibrator_status')!r}; its states are undefined")
        values = np.full(raw.shape, np.nan)
        values[finite] = _sigmoid(float(spec["a"]) * raw[finite] + float(spec["b"]))
        return Decoded(values, none, none, finite & (raw < 0.0), finite & (raw > 1.0))
    return Decoded(np.where(finite, raw, np.nan), none, none, none, none)


def symbolic(spec: Mapping[str, Any] | None, x: Any) -> np.ndarray:
    """The decoded values of ``x`` (``NaN`` where blocked or unavailable)."""

    return decode(spec, x).values


def unprojected(spec: Mapping[str, Any] | None, x: Any) -> np.ndarray:
    """The decoded values of ``x`` without projection or blocking, for the named descriptive unprojected symbolic
    sensitivity of §9.5 (PI decision A7-SCI-20261022-K40, DQ4): a finite raw value that :func:`decode` projects or
    blocks (bounded geometry outside its domain, a count below zero) is kept as it is; every other value decodes as in
    :func:`symbolic`, so a Boolean still reads its calibrated probability and a non-finite value stays ``NaN``."""

    raw = np.asarray(x, dtype=np.float64)
    out = decode(spec, raw)
    return np.where(out.projected | out.blocked, raw, out.values)


def decoder_spec(feature: Any, calibrator: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The decoder spec of one transition target (a :class:`cxr_audit.stageio.contract.FeatureSpec`); a Boolean needs
    its S12 ``calibrator``."""

    dom = getattr(feature, "domain", None)
    if feature.kind == "bool":
        if calibrator is None:
            raise ValueError(f"{feature.name}: a Boolean target is decoded by its S12 calibrator (§9.5)")
        return {"rule": "logistic", "a": calibrator.get("a"), "b": calibrator.get("b"),
                "calibrator_status": calibrator["status"]}
    if feature.kind == "fraction" and dom is not None and None not in dom:
        return {"rule": "bounded", "lower": float(dom[0]), "upper": float(dom[1]), "tolerance": DOMAIN_TOLERANCE}
    if feature.kind == "count":
        upper = None if dom is None or dom[1] is None else float(dom[1])
        return {"rule": "count", "floor": COUNT_FLOOR, "block_below": COUNT_BLOCK_BELOW, "domain_upper": upper}
    return dict(IDENTITY)


def check_bound(feature: Any, spec: Mapping[str, Any]) -> None:
    """Refuse a recorded spec that is not the one the registry fixes for ``feature``: a Boolean is decoded by its
    calibrator (rule ``logistic``; its values are checked against the S12 calibrator record), every other target by
    exactly :func:`decoder_spec` of its registry domain, so no recorded domain or parameter is tunable."""

    if feature.kind == "bool":
        if spec.get("rule") != "logistic":
            raise ValueError(f"{feature.name}: a Boolean target is decoded by its S12 calibrator (rule logistic)")
    elif dict(spec) != decoder_spec(feature):
        raise ValueError(f"{feature.name}: the recorded decoder {dict(spec)} is not the registry's "
                         f"{decoder_spec(feature)}")


def _newton(z: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """Unpenalised logistic maximum likelihood of ``y`` on standardized ``z`` (intercept, slope), with step halving;
    ``None`` if it does not converge."""

    X = np.column_stack([np.ones_like(z), z])
    beta = np.zeros(2)

    def nll(b: np.ndarray) -> float:
        eta = X @ b
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))

    cur = nll(beta)
    for _ in range(NEWTON_ITERS):
        mu = _sigmoid(X @ beta)
        g = X.T @ (y - mu)
        H = (X * (mu * (1.0 - mu))[:, None]).T @ X
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        t = 1.0
        while t > 1e-8:
            cand = beta + t * step
            new = nll(cand)
            if np.isfinite(new) and new <= cur + 1e-12:
                break
            t /= 2.0
        else:
            return None
        beta, cur = cand, new
        if np.abs(t * step).max() < NEWTON_TOL:
            return float(beta[0]), float(beta[1])
    return None


def fit_calibrator(scores: Any, y: Any) -> dict[str, Any]:
    """The §9.5 calibrator ``sigmoid(a * score + b)``, ``a >= 0``, of finite ``scores`` against the observed Boolean
    reference ``y`` (rows already restricted to the train anchors with an observed reference). Equal scores with both
    classes present are classified before the separation checks (which they would otherwise satisfy): the intercept-only
    maximum is finite, so the outcome is :data:`SLOPE_ZERO` (Codex review of ec6e489, R1). Only exact equality counts:
    unequal scores whose spread underflows (subnormal differences) are deliberately classified, conservatively, as
    ``NE`` ``calibrator_not_converged``, never as :data:`SLOPE_ZERO`, and no floating-point warning decides an
    outcome."""

    s, y = np.asarray(scores, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if s.shape != y.shape or not np.isfinite(s).all() or not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("finite scores and a 0/1 reference of the same length are needed")
    base = {"a": None, "b": None, "n": int(s.size), "n_positive": int(y.sum()), "method": "logistic_mle_a_nonnegative"}
    if s.size == 0 or y.min() == y.max():
        return {**base, "status": CALIBRATOR_NE,
                "reason": "calibrator_one_class" if s.size else "calibrator_no_rows"}
    pos, neg = s[y == 1.0], s[y == 0.0]
    rate = float(y.mean())
    slope_zero = {**base, "a": 0.0, "b": float(np.log(rate / (1.0 - rate))), "status": SLOPE_ZERO,
                  "reason": "unconstrained_slope_not_positive_no_reconstructed_boolean_states"}
    if s.min() == s.max():               # constant scores: the intercept-only maximum is finite, a = 0
        return {**slope_zero, "reason": "constant_scores_slope_zero_no_reconstructed_boolean_states"}
    if neg.max() <= pos.min():           # complete or quasi-complete separation
        return {**base, "status": SEPARATION, "reason": "scores_separate_the_classes_no_finite_maximum"}
    if pos.max() <= neg.min():           # reversed separation: the maximum over a >= 0 is a = 0
        return slope_zero
    not_converged = {**base, "status": CALIBRATOR_NE, "reason": "calibrator_not_converged"}
    with np.errstate(all="ignore"):      # warnings never decide; the finiteness checks below classify
        sd = float(s.std())
        if not sd > 0:                   # an underflowing spread: deliberately NE, never SLOPE_ZERO
            return not_converged
        fit = _newton((s - s.mean()) / sd, y)
        if fit is None:
            return not_converged
        a = float(np.float64(fit[1]) / sd)
        b = float(np.float64(fit[0]) - a * s.mean()) if np.isfinite(a) else np.nan
    if not np.isfinite(a):
        return not_converged
    if not a > 0:
        return slope_zero
    if not np.isfinite(b):
        return not_converged
    return {**base, "a": a, "b": b, "status": CALIBRATOR_OK, "reason": ""}


def calibrator_held(status: Any) -> bool:
    """Whether a Boolean calibrator ``status`` is still a hold: neither ``OK`` nor the decided :data:`SLOPE_ZERO`
    (K38), so separation, a degenerate fit and an unknown status stay unresolved."""

    return status not in (CALIBRATOR_OK, SLOPE_ZERO)


def family_ne(status: Any) -> dict[str, Any] | None:
    """The member fields every family member of a Boolean target takes when its calibrator ``status`` is
    :data:`SLOPE_ZERO` (K38): ``NE`` with that typed reason and no value, interval or p-value, so Benjamini-Hochberg
    counts it as p = 1 in m and never rejects it (:mod:`cxr_audit.eval.multiplicity`, K13); ``None`` otherwise. No
    producer calls it yet: the held family producers and the S19 expected scope must apply it when they are built."""

    if status != SLOPE_ZERO:
        return None
    return {"status": "NE", "reason": SLOPE_ZERO, "value": None, "ci": None, "p_value": None, "p_value_status": None}
