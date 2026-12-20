"""The S14 symbolic chain on one discovery substrate and its cross-validated refits (SPECIFICATION.md §11.3-§11.7).

Pure numpy/pandas; the stage I/O is :mod:`cxr_audit.stageio.fitting`.

* :func:`fit_attribute`: the Boolean state thresholds (§11.3 item 3) or the WEDD cut-points of one attribute with the
  500-replicate bootstrap, the per-object transition-mapper stability gate and snapping (§11.3.1, §11.3.2, §11.4).
* :func:`discover`: one run of the whole chain (every attribute, the candidate ladder L1-L3 and the ordered list
  learner) on a set of discovery anchors and their consequent.
* :func:`cross_validate`: the chain refitted on the anchors of four outer folds and applied to the fifth (§11.7),
  scored by :func:`cxr_audit.semtra.production_rules.cross_validated_certification`.

Implementation readings (to confirm; listed in the coordination request):

* Per-object stability (§11.4; Codex review of c37f994, finding 4): for every train row in scope, the full-train
  transition's reconstruction (the final mapper, S12 ``train_mapper_full``) and the five encoder-conditional
  outer-fold transitions ``t_f`` applied to the same full-train ``A`` (S12 ``train_mapper_fold<f>``) are decoded with
  the attribute's final quantizer; an available final symbol with fewer than four of five agreeing valid predictions
  is ``UNSTABLE_ESTIMATE``. The flags are returned per row (:attr:`Discovery.unstable`) and their rate enters the
  §11.2 gate. The bootstrap cut recurrence is a separate test. Inside a cross-validated refit the same five S12
  mappers (fixed inputs of the substrate, like ``B-hat^cf``) are decoded with that refit's own final quantizer on the
  refit's train rows only, so the held-out fold never enters its own refit and no WEDD vote replaces a mapper.
* Boolean attributes (Codex review of 435d1c6, finding 1) take the same four-of-five test with their final state
  decoder (:class:`BooleanDecoder`: the fitted ``lower``/``upper`` boundaries; ``absent``, ``uncertain`` and
  ``present`` are distinct symbols, a non-finite score is unavailable and never agrees). Their §11.2 post-
  discretization gate is the per-object disagreement rate alone (no cut to recur), so a Boolean with a rate above
  the limit, or without the five mappers, is not usable.
* Measured-B oracle: measured values have no transition mapper (every mapper is the identity), so the per-object
  check is recorded as ``NOT_APPLICABLE`` (continuous and Boolean alike) and its rate is zero by construction.
* §9.5 decoders (:mod:`cxr_audit.transition.decoders`): every reconstructed attribute carries its decoder spec
  (:attr:`Attribute.decoder`: the S12 calibrator for a Boolean, domain projection and blocking for bounded geometry
  and counts). :func:`fit_attribute` fits the states or WEDD cut-points on the decoded out-of-fold values, decodes the
  transition mappers the same way, and stores the spec in the record (``decoder``) with the decoding log of the rows
  in scope (``decoding``); :func:`decision_frame` and :func:`decoder_of` decode raw values with the stored spec, so a
  blocked value is unavailable everywhere (state ``?``) and :func:`domain_blocked` names it for the route accounting.
  The measured-B oracle decodes by the identity. A Boolean whose calibrator has slope zero gets no states and the
  typed reason ``CALIBRATOR_SLOPE_ZERO`` (PI decision A7-SCI-20261022-K38, DQ2) and stays in the inventory of
  attributes considered, in a real S14 as in a synthetic one. Any other Boolean whose calibrator is not ``OK`` gets no
  states (reason ``calibrator_<status>``), and a real S14 refuses before discovery instead
  (``stageio.fitting.require_calibrated``, which reads :func:`cxr_audit.transition.decoders.calibrator_held`). A spec
  that fails :func:`cxr_audit.transition.decoders.check_spec` is refused.
* The measured-B oracle (§11.1) reads measured values with ``NaN`` where the reference is not observed (an unavailable
  value never matches a predicate); its cut-points are WEDD fits on the measured values of the same anchors, and a
  Boolean attribute's states are its measured values themselves (``absent`` = 0, ``present`` = 1, no uncertain band).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cxr_audit.semtra.production_rules import (
    Predicate,
    Rulebook,
    RulePolicy,
    cross_validated_certification,
    learn_rulebook,
)

MEASURED_LEVELS = ("absent", "present")
MEASURED_THRESHOLDS = (0.5, 0.5)          # boolean_states: 0 -> absent, 1 -> present
BOOLEAN_SYMBOLS = {"absent": 0, "uncertain": 1, "present": 2}


@dataclass(frozen=True)
class BooleanDecoder:
    """The final state decoder of a Boolean attribute as integer symbols (``wedd.UNAVAILABLE`` for a non-finite
    score), so the §11.4 four-of-five test reads Booleans like quantized attributes."""

    lower: float
    upper: float

    def apply(self, x: Any) -> np.ndarray:
        from cxr_audit.semtra import wedd

        states = wedd.boolean_states(np.asarray(x, dtype=np.float64), (self.lower, self.upper))
        return np.array([wedd.UNAVAILABLE if s is None else BOOLEAN_SYMBOLS[s] for s in states.ravel()],
                        dtype=np.int64).reshape(states.shape)


@dataclass(frozen=True)
class FrozenDecoder:
    """The record's §9.5 decoder followed by its state decoder or quantizer: raw reconstructions in, integer symbols
    out (a blocked or non-finite value is ``wedd.UNAVAILABLE``). With ``projected`` false the §9.5 decoder neither
    projects nor blocks (:func:`cxr_audit.transition.decoders.unprojected`; the unprojected symbolic sensitivity)."""

    spec: Mapping[str, Any]
    inner: Any
    projected: bool = True

    def apply(self, x: Any) -> np.ndarray:
        from cxr_audit.transition.decoders import symbolic, unprojected

        return self.inner.apply((symbolic if self.projected else unprojected)(self.spec, x))


def decoder_of(rec: Mapping[str, Any], *, projected: bool = True) -> FrozenDecoder:
    """The frozen decoder of one usable attribute record: its §9.5 decoder spec (the identity if it has none), then the
    Boolean state boundaries or the snapped cut quantizer (``projected`` as in :class:`FrozenDecoder`)."""

    from cxr_audit.semtra import wedd
    from cxr_audit.transition.decoders import IDENTITY

    inner = BooleanDecoder(float(rec["lower"]), float(rec["upper"])) if rec["kind"] == "bool" \
        else wedd.Quantizer(tuple(rec["snapped_cuts"]))
    return FrozenDecoder(rec.get("decoder") or IDENTITY, inner, projected)


def object_gate(objects, max_disagreement: float) -> list[str]:
    """The per-object part of the §11.2 post-discretization gate (an ``NE`` rate fails)."""

    rate = objects.disagreement_rate
    if math.isfinite(rate) and rate <= max_disagreement:
        return []
    return ["per_object_disagreement_above_limit" if math.isfinite(rate) else "per_object_rate_ne"]


@dataclass(frozen=True)
class Attribute:
    """One antecedent attribute on every train row: the substrate ``x`` (``B-hat^cf``, or measured B with ``NaN``
    where unobserved) and the measured reference with its mask (Boolean state thresholds only)."""

    name: str
    kind: str
    display_name: str | None
    display_unit: str | None
    x: np.ndarray
    reference: np.ndarray
    observed: np.ndarray
    mapped_final: np.ndarray | None = None       # full-train transition's reconstruction of every train row
    mapped_folds: np.ndarray | None = None       # n x 5: the encoder-conditional outer-fold transitions t_f
    decoder: Mapping[str, Any] | None = None     # §9.5 decoder spec of the raw values (None: the identity)


@dataclass(frozen=True)
class ChainSettings:
    policy: RulePolicy
    head: str
    exclusions: tuple[str, ...]
    max_per_class: int
    min_class_support: int
    max_disagreement: float
    seed: int
    consequent_kind: str = "d_model"
    measured: bool = False
    class_labels: Mapping[int, str] = field(default_factory=lambda: {0: "negative", 1: "positive"})


@dataclass(frozen=True)
class Discovery:
    rulebook: Rulebook
    pool: Any                                   # roughsets.CandidatePool
    cut_points: dict[str, dict[str, Any]]       # every attribute's record
    attributes: dict[str, tuple[Predicate, ...]]  # usable attributes (registry order) -> state predicates
    data: pd.DataFrame                          # the discovery anchors' decision frame
    unstable: dict[str, np.ndarray] = field(default_factory=dict)   # per-row UNSTABLE_ESTIMATE flags (§11.4)

    @property
    def usable(self) -> dict[str, dict[str, Any]]:
        return {n: self.cut_points[n] for n in self.attributes}


def fit_attribute(a: Attribute, *, rows: np.ndarray, anchors: np.ndarray, folds: np.ndarray, d_anchor: np.ndarray,
                  seed: int, max_disagreement: float, measured: bool = False) -> dict[str, Any]:
    """States or cut-points of one attribute on the discovery ``anchors`` (a subset of the train ``rows`` in scope),
    with its stability record."""

    from cxr_audit.semtra import wedd
    from cxr_audit.transition import decoders as dc

    rows = np.asarray(rows, dtype=bool)
    spec = dict(dc.IDENTITY if measured or a.decoder is None else a.decoder)
    dc.check_spec(spec)
    if spec["rule"] == "logistic" and spec.get("calibrator_status") != dc.CALIBRATOR_OK:
        status = spec.get("calibrator_status")
        reason = dc.SLOPE_ZERO if status == dc.SLOPE_ZERO else f"calibrator_{status}"     # typed reason (K38)
        return {"kind": a.kind, "eligible": False, "decoder": spec, "reasons": [reason], "predicates": [],
                "object_stability": {"status": "NOT_RUN", "reason": reason, "n_rows": int(rows.sum())}}
    decoded = dc.decode(spec, a.x)
    xa = decoded.values[anchors]
    log = dc.decode(spec, a.x[rows]).summary()
    if a.kind == "bool":
        if measured:
            preds = wedd.level_predicates(a.name, MEASURED_LEVELS, display_name=a.display_name,
                                          display_unit=a.display_unit)
            lower, upper = MEASURED_THRESHOLDS
            return {"kind": "bool", "eligible": True, "lower": lower, "upper": upper, "theta": lower, "delta": 0.0,
                    "score_scale": "measured_binary", "decoder": spec, "disagreement_rate": 0.0, "reasons": [],
                    "object_stability": {"status": "NOT_APPLICABLE",
                                         "reason": "measured_reference_values_have_no_transition_mapper",
                                         "n_rows": int(rows.sum())},
                    "predicates": [p.to_dict() for p in preds]}
        ok = a.observed[anchors] & np.isfinite(xa)
        th = wedd.fit_boolean_thresholds(xa[ok], a.reference[anchors][ok])
        objects, object_record = object_stability(a, BooleanDecoder(th.lower, th.upper), rows, spec=spec)
        reasons = object_gate(objects, max_disagreement)
        preds = wedd.level_predicates(a.name, display_name=a.display_name, display_unit=a.display_unit)
        scale = "calibrated_out_of_fold_probability" if spec["rule"] == "logistic" else "raw_out_of_fold_score"
        return {"kind": "bool", "eligible": not reasons, "lower": th.lower, "upper": th.upper, "theta": th.theta,
                "delta": th.delta, "score_scale": scale, "decoder": spec, "decoding": log,
                "disagreement_rate": objects.disagreement_rate, "reasons": reasons, "object_stability": object_record,
                "predicates": [] if reasons else [p.to_dict() for p in preds],
                "_unstable": objects.available & ~objects.stable}
    n_anchor = int(anchors.sum())
    fit = wedd.fit(xa, d_anchor, profile=wedd.PRIMARY_PROFILE, n_anchor_train=n_anchor)
    stab = wedd.bootstrap_stability(xa, d_anchor, profile=wedd.PRIMARY_PROFILE, n_anchor_train=n_anchor, seed=seed)
    objects, object_record = object_stability(a, fit.quantizer, rows, measured=measured, spec=spec)
    gate = wedd.stability_gate(stab, objects, max_disagreement=max_disagreement)
    rec: dict[str, Any] = {"kind": a.kind, "eligible": bool(gate.eligible), "raw_cuts": list(fit.cuts),
                           "recurrence": list(stab.recurrence), "retained_cuts": list(gate.retained_cuts),
                           "disagreement_rate": gate.disagreement_rate, "reasons": list(gate.reasons),
                           "min_leaf": fit.min_leaf, "object_stability": object_record, "predicates": [],
                           "decoder": spec, "_unstable": objects.available & ~objects.stable}
    if measured:
        rec["score_scale"] = "measured"
    else:
        rec["decoding"] = log
    if gate.eligible:
        snapped = wedd.snap_cuts(xa[np.isfinite(xa)], gate.retained_cuts, min_leaf=fit.min_leaf,
                                 integer=a.kind == "count")
        preds = wedd.bin_predicates(a.name, snapped, integer=a.kind == "count", display_name=a.display_name,
                                    display_unit=a.display_unit)
        rec.update({"snapped_cuts": list(snapped.cuts), "snap_log": [dict(e) for e in snapped.log],
                    "predicates": [p.to_dict() for p in preds]})
    return rec


def object_stability(a: Attribute, quantizer, rows: np.ndarray, *, measured: bool = False,
                     spec: Mapping[str, Any] | None = None):
    """(:class:`wedd.ObjectStability`, its aggregate record) of one attribute on the train ``rows`` in scope: the
    five encoder-conditional outer-fold transition mappers against the full-train transition, both decoded with the
    §9.5 decoder ``spec`` and then the final ``quantizer`` (§11.4; a :class:`BooleanDecoder` for a Boolean
    attribute)."""

    from cxr_audit.semtra import wedd
    from cxr_audit.transition.decoders import symbolic

    if measured:
        final = quantizer.apply(a.x[rows])
        objects = wedd.per_object_stability(np.repeat(final[:, None], wedd.FOLD_MAPPERS, axis=1), final)
        return objects, {"status": "NOT_APPLICABLE", "reason": "measured_reference_values_have_no_transition_mapper",
                         "n_rows": int(rows.sum())}
    folds = None if a.mapped_folds is None else np.asarray(a.mapped_folds, dtype=np.float64)
    if a.mapped_final is None or folds is None or folds.ndim != 2 or folds.shape[1] != wedd.FOLD_MAPPERS:
        raise ValueError(f"{a.name}: per-object stability needs the full-train transition and its "
                         f"{wedd.FOLD_MAPPERS} encoder-conditional outer-fold transition mappers (§11.4)")
    final = quantizer.apply(symbolic(spec, np.asarray(a.mapped_final, dtype=np.float64)[rows]))
    symbols = np.column_stack([quantizer.apply(symbolic(spec, folds[rows, i])) for i in range(wedd.FOLD_MAPPERS)])
    objects = wedd.per_object_stability(symbols, final, min_agree=wedd.MIN_AGREE)
    return objects, {"status": "OK", "final_mapper": "full_train_transition",
                     "decoder": "boolean_states" if isinstance(quantizer, BooleanDecoder) else "final_quantizer",
                     "mappers": "encoder_conditional_outer_fold_transitions", "n_mappers": wedd.FOLD_MAPPERS,
                     "min_agree": objects.min_agree, "n_rows": int(rows.sum()), "n_evaluated": objects.n_evaluated,
                     "n_unstable": int((objects.available & ~objects.stable).sum()),
                     "disagreement_rate": objects.disagreement_rate}


def instability_flags(final: pd.DataFrame, mappers: Sequence[pd.DataFrame], cut_points: Mapping[str, Mapping[str, Any]],
                      *, projected: bool = True) -> tuple[list[tuple[str, ...]], dict[str, Any]]:
    """(per-row ``UNSTABLE_ESTIMATE`` features, per-feature counts) of evaluated objects (§11.4 at inference): each
    usable attribute of the frozen full-train reconstruction ``final`` and of the five encoder-conditional mapper
    reconstructions ``mappers`` (rows aligned with ``final``), decoded with the frozen decoder (:func:`decoder_of`,
    unprojected for the sensitivity when ``projected`` is false); fewer than four of five valid agreeing predictions
    flag the feature for that row. The flags are reported per route; they never change predicate matching (§11.2, Two
    state systems)."""

    from cxr_audit.semtra import wedd

    if len(mappers) != wedd.FOLD_MAPPERS or any(len(m) != len(final) for m in mappers):
        raise ValueError(f"{wedd.FOLD_MAPPERS} mapper reconstructions aligned with the final reconstruction needed")
    flags: list[list[str]] = [[] for _ in range(len(final))]
    summary: dict[str, Any] = {}
    for name in sorted(cut_points):
        dec = decoder_of(cut_points[name], projected=projected)
        fin = dec.apply(final[name].to_numpy(dtype=np.float64))
        folds = np.column_stack([dec.apply(m[name].to_numpy(dtype=np.float64)) for m in mappers])
        objects = wedd.per_object_stability(folds, fin, min_agree=wedd.MIN_AGREE)
        bad = np.flatnonzero(objects.available & ~objects.stable)
        for i in bad:
            flags[i].append(name)
        summary[name] = {"n_evaluated": objects.n_evaluated, "n_unstable": int(bad.size),
                         "disagreement_rate": objects.disagreement_rate}
    return [tuple(f) for f in flags], summary


def decision_frame(values: pd.DataFrame, cut_points: Mapping[str, Mapping[str, Any]], *,
                   projected: bool = True) -> pd.DataFrame:
    """The rulebook's input columns from raw values: each attribute decoded with its record's §9.5 decoder (``NaN``
    where blocked), Boolean attributes as their frozen states. With ``projected`` false it is the decision frame of the
    named descriptive unprojected symbolic sensitivity (PI decision A7-SCI-20261022-K40, DQ4): the same decoder without
    projection or blocking (:func:`cxr_audit.transition.decoders.unprojected`), so a value outside its domain stays
    available."""

    from cxr_audit.semtra import wedd
    from cxr_audit.transition.decoders import symbolic, unprojected

    decode = symbolic if projected else unprojected
    cols = {}
    for name, rec in cut_points.items():
        x = decode(rec.get("decoder"), values[name].to_numpy(dtype=np.float64))
        cols[name] = wedd.boolean_states(x, (rec["lower"], rec["upper"])) if rec["kind"] == "bool" else x
    return pd.DataFrame(cols, index=values.index)


def domain_blocked(values: pd.DataFrame, cut_points: Mapping[str, Mapping[str, Any]]) -> list[dict[str, str] | None]:
    """Per row, the attributes whose raw value the record's decoder blocks (``NUMERIC_DOMAIN_BLOCKED``), each with the
    route code ``FEATURE_DOMAIN_BLOCKED`` (``semtra.routes`` ``unavailable_reasons``); ``None`` for a row with none."""

    from cxr_audit.transition.decoders import ROUTE_CODE, decode

    out: list[dict[str, str] | None] = [None] * len(values)
    for name, rec in cut_points.items():
        for i in np.flatnonzero(decode(rec.get("decoder"), values[name].to_numpy(dtype=np.float64)).blocked):
            out[i] = {**(out[i] or {}), name: ROUTE_CODE}
    return out


def substrate_frame(attrs: Sequence[Attribute], mask: np.ndarray,
                    cut_points: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """The decision frame of the train rows in ``mask`` under ``cut_points`` (rows renumbered from 0)."""

    if not cut_points:
        return pd.DataFrame(index=range(int(np.asarray(mask).sum())))
    values = pd.DataFrame({a.name: a.x[mask] for a in attrs if a.name in cut_points})
    return decision_frame(values, cut_points).reset_index(drop=True)


def discover(attrs: Sequence[Attribute], *, rows: np.ndarray, anchors: np.ndarray, folds: np.ndarray,
             d: np.ndarray, settings: ChainSettings, metadata: Mapping[str, Any] | None = None) -> Discovery:
    """One run of the symbolic chain on the discovery ``anchors`` with consequent ``d`` (one value per train row;
    only the anchors' values are read)."""

    from cxr_audit.semtra.roughsets import candidate_ladder

    rows, anchors = np.asarray(rows, dtype=bool), np.asarray(anchors, dtype=bool)
    if (anchors & ~rows).any():
        raise ValueError("discovery anchors must lie in the train rows in scope")
    d_anchor = np.asarray(d)[anchors].astype(int)
    cut_points: dict[str, dict[str, Any]] = {}
    attributes: dict[str, tuple[Predicate, ...]] = {}
    unstable: dict[str, np.ndarray] = {}
    for a in attrs:
        rec = fit_attribute(a, rows=rows, anchors=anchors, folds=folds, d_anchor=d_anchor, seed=settings.seed,
                            max_disagreement=settings.max_disagreement, measured=settings.measured)
        flags = rec.pop("_unstable", None)
        if flags is not None and rec["object_stability"]["status"] == "OK":
            unstable[a.name] = flags
        cut_points[a.name] = rec
        if rec["predicates"]:
            attributes[a.name] = tuple(Predicate.from_dict(p) for p in rec["predicates"])
    usable = {n: cut_points[n] for n in attributes}
    data = substrate_frame(attrs, anchors, usable)
    pool = candidate_ladder(data, d_anchor, attributes, policy=settings.policy, head=settings.head,
                            exclusions=settings.exclusions, max_per_class=settings.max_per_class,
                            min_class_support=settings.min_class_support)
    rb = learn_rulebook(pool.rules, data, d_anchor, head=settings.head, consequent_kind=settings.consequent_kind,
                        policy=settings.policy, exclusions=settings.exclusions,
                        class_labels=dict(settings.class_labels), metadata=dict(metadata or {}))
    return Discovery(rb, pool, cut_points, attributes, data, unstable)


def cross_validate(attrs: Sequence[Attribute], *, anchors: np.ndarray, folds: np.ndarray, d: np.ndarray,
                   settings: ChainSettings, final: Rulebook, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Cross-validated certification (§11.7): for each outer fold ``j`` of the anchors, :func:`discover` on the anchors
    of the other folds (train rows of fold ``j`` out of scope), then the fold rulebook on fold ``j``'s anchors decoded
    with that refit's own cut-points."""

    anchors = np.asarray(anchors, dtype=bool)
    folds = np.asarray(folds)
    books, frames, ys = {}, {}, {}
    for j in sorted(set(folds[anchors].tolist())):
        rows = folds != j
        disc = discover(attrs, rows=rows, anchors=anchors & rows, folds=folds, d=d, settings=settings,
                        metadata={**dict(metadata or {}), "cross_validation_held_out_fold": int(j)})
        held = anchors & (folds == j)
        books[j] = disc.rulebook
        frames[j] = substrate_frame(attrs, held, disc.usable)
        ys[j] = np.asarray(d)[held].astype(int)
    return cross_validated_certification(final, books, frames, ys)
