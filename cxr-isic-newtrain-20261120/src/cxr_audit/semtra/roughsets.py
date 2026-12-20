"""Rough-set decision tables and the candidate ladder (SPECIFICATION.md 4.0.0 §11.5 "Rough-set decision table,
variable-precision discovery and the candidate ladder", E15, E27-E28; §11.2 consequent support gate; ADR-0004
decisions 18-19 and 21; ``configs/v4/rules.yaml`` ``candidate_ladder``).

What is implemented here (pure numpy/pandas, no data):

* :func:`approximations`: lower and upper approximations and the boundary region of one decision class (E15) on the
  complete-signature sub-universe (objects with a missing signature are excluded and counted).
* :func:`granules`: variable-precision granules at ``beta`` (0.10 in ``configs/v4/rules.yaml``): an equivalence class
  is admitted for its majority class (ties to the negative class) when at most ``beta`` of its members disagree.
  Every admitted granule carries the tier ``VARIABLE_PRECISION``, never ``STRICT``; a pure granule is marked by
  ``strict_on_discovery`` instead.
* :func:`ladder_level`: E28, the highest level ``L1`` (confidence >= 0.90, support >= 30), ``L2`` (>= 0.80, >= 30)
  or ``L3`` (>= 0.70, >= 20) that a rule meets, read from :class:`~cxr_audit.semtra.production_rules.RulePolicy`
  (``RulePolicy.from_config(configs/v4/rules.yaml)``).
* :func:`candidate_ladder`: the candidate pool of §11.5 on the cross-fitted out-of-fold train anchors (ADR-0004
  decision 19): for every attribute subset of at most 3 attributes and every granule on its complete-symbol
  sub-universe, the granule signature => majority class; searched separately for each consequent class (a class
  with fewer than 20 discovery anchors gets no search, reason ``CLASS_INELIGIBLE``); kept only with a ladder level on
  all discovery anchors; reduced by deterministic backward deletion; deduplicated; strict supersets removed; limited
  to 50 per class. The pool iterates as :class:`~cxr_audit.semtra.production_rules.Rule` objects with their
  recorded ladder level, so it feeds :func:`~cxr_audit.semtra.production_rules.learn_rulebook` directly.

The decision table is given as a frame of discovery anchors (one per patient, §11.1; counts are anchor patients)
plus, per attribute, the ordered tuple of its mutually exclusive positive-form state predicates
(:func:`cxr_audit.semtra.wedd.bin_predicates` for snapped WEDD bins, :func:`cxr_audit.semtra.wedd.level_predicates`
for named states). The state of an anchor is the predicate it matches; matching none (missing, blocked, ``?``)
makes the state unavailable, and unavailable states never act as literals. Because states are defined by the same
:meth:`Predicate.mask` that ``learn_rulebook`` and the router use, discovery rows and inference rows follow identical
matching semantics.

Implementation readings (to confirm):

1. Majority-class candidates and "searched separately for each consequent class" coincide: a rule needs confidence
   >= 0.70 for any level, so only a granule's strict majority can qualify. The per-class search therefore applies the
   consequent support gate (20 anchors, SPEC §11.2; not in ``configs/v4/rules.yaml``) and the pool limit (50 per
   class, SPEC §11.5; not in the config) separately to each class.
2. Only candidates with a ladder level are reduced (a level-less granule never enters the pool, and any qualifying
   reduction of it is itself the granule of a smaller subset, which is enumerated directly). In the backward deletion
   a deletion is feasible if the reduced rule has a level that is not worse than the current rule's level (after the
   previous deletions); among feasible deletions the larger resulting support ``s`` (matched anchors, E28) wins, then
   the remaining antecedent set that comes first in registry order (attribute order of ``attributes``). "Evidence
   availability" is read as: support is counted only on anchors whose required symbols are all available.
3. "Strictly redundant supersets" are removed: a candidate whose antecedent set strictly contains another pool
   candidate's antecedent set with the same consequent **and a ladder level at least as good** is dropped (before
   the per-class limit). This is the criterion of the backward deletion itself (a deletion is kept only if the level
   is not worsened). The v3 pilot dropped every strict superset, which was harmless under its single 0.90/30 gate but,
   under the v4 ladder, would discard a pure L1 conjunction in favour of an L3 single condition (the synthetic control
   of §15.2 item 13 shows it); the alternative reading is listed for the PI.
4. The positive-region preservation diagnostic is reported per candidate as the positive-region fraction of the
   candidate's attribute subset on its complete-symbol sub-universe, and for the pool as the fraction for all
   attributes on theirs; both are diagnostics only and never rank or filter candidates.
5. Continuous predicates must already be snapped (§11.3.2): an attribute predicate whose threshold would move under
   ``Predicate.snapped`` (which ``learn_rulebook`` applies) is refused, so the printed rule is the tested rule.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cxr_audit.semtra.production_rules import (
    DEFAULT_POLICY,
    Predicate,
    Rule,
    RulePolicy,
    check_no_tautology,
    format_threshold,
    wilson_interval,
)

TIER_VARIABLE_PRECISION = "VARIABLE_PRECISION"
UNAVAILABLE = -1
# Library defaults of the two R27 values. S14 reads them from configs/v4/rules.yaml (stageio.fitting.
# discovery_constants, A7-CFG-20261022-K11), and tests/test_r27_config_reader.py asserts that these copies equal it.
POOL_LIMIT_PER_CLASS = 50          # SPECIFICATION.md §11.5 (the pool is limited to 50 candidates per class)
CONSEQUENT_MIN_SUPPORT = 20        # SPECIFICATION.md §11.2 consequent support gate
CLASS_INELIGIBLE = "CLASS_INELIGIBLE"


# ----------------------------------------------------------------------------- rough-set definitions (E15)


def _available(signature: Any) -> bool:
    if signature is None:
        return False
    return not (isinstance(signature, float) and math.isnan(signature))


def _equivalence_classes(signatures: Mapping[str, Hashable],
                         decisions: Mapping[str, int]) -> tuple[dict[Hashable, list[str]], int]:
    missing = set(signatures) - set(decisions)
    if missing:
        raise ValueError(f"no decision for objects {sorted(missing)[:5]}")
    classes: dict[Hashable, list[str]] = {}
    excluded = 0
    for obj in sorted(signatures, key=str):
        sig = signatures[obj]
        if not _available(sig):
            excluded += 1
            continue
        classes.setdefault(sig, []).append(obj)
    return classes, excluded


@dataclass(frozen=True)
class Approximation:
    """Lower and upper approximation and boundary region of the objects whose decision is ``decision_value``."""

    decision_value: int
    lower: frozenset[str]
    upper: frozenset[str]
    boundary: frozenset[str]
    n_complete: int
    n_excluded: int


def approximations(signatures: Mapping[str, Hashable], decisions: Mapping[str, int],
                   decision_value: int) -> Approximation:
    """Lower, upper and boundary sets of the objects whose decision is ``decision_value`` (E15)."""

    classes, excluded = _equivalence_classes(signatures, decisions)
    lower: set[str] = set()
    upper: set[str] = set()
    for members in classes.values():
        hits = [decisions[m] == decision_value for m in members]
        if all(hits):
            lower.update(members)
        if any(hits):
            upper.update(members)
    n_complete = sum(len(m) for m in classes.values())
    return Approximation(decision_value=int(decision_value), lower=frozenset(lower), upper=frozenset(upper),
                         boundary=frozenset(upper - lower), n_complete=n_complete, n_excluded=excluded)


def positive_region(signatures: Mapping[str, Hashable], decisions: Mapping[str, int]) -> float:
    """Share of complete objects in the positive region (union of the lower approximations of all classes)."""

    classes, _ = _equivalence_classes(signatures, decisions)
    n_complete = sum(len(m) for m in classes.values())
    if not n_complete:
        return math.nan
    pure = sum(len(m) for m in classes.values() if len({decisions[o] for o in m}) == 1)
    return pure / n_complete


def _majority(counts: Mapping[int, int], negative_class: int) -> int:
    top = max(counts.values())
    tied = sorted(c for c, v in counts.items() if v == top)
    return negative_class if negative_class in tied else tied[0]


@dataclass(frozen=True)
class Granule:
    """One admitted equivalence class: signature => majority class at variable precision ``beta``."""

    signature: Hashable
    members: tuple[str, ...]
    consequent: int
    support: int
    correct: int
    confidence: float
    beta: float
    tier: str = TIER_VARIABLE_PRECISION
    strict_on_discovery: bool = False


def granules(signatures: Mapping[str, Hashable], decisions: Mapping[str, int], beta: float, *,
             negative_class: int = DEFAULT_POLICY.negative_class) -> list[Granule]:
    """Variable-precision granules: equivalence classes whose majority class (ties: negative) is contradicted by at
    most ``beta`` of the members; tier ``VARIABLE_PRECISION`` always, ``strict_on_discovery`` when pure."""

    if not 0.0 <= beta < 0.5:
        raise ValueError("beta must lie in [0, 0.5)")
    classes, _ = _equivalence_classes(signatures, decisions)
    out = []
    for sig in sorted(classes, key=str):
        members = classes[sig]
        counts: dict[int, int] = {}
        for m in members:
            counts[int(decisions[m])] = counts.get(int(decisions[m]), 0) + 1
        y = _majority(counts, negative_class)
        s, k = len(members), counts[y]
        if (s - k) / s <= beta:
            out.append(Granule(signature=sig, members=tuple(members), consequent=y, support=s, correct=k,
                               confidence=k / s, beta=float(beta), strict_on_discovery=k == s))
    return out


# ----------------------------------------------------------------------------- ladder (E27-E28)


def ladder_level(support: int, correct: int, policy: RulePolicy = DEFAULT_POLICY) -> str | None:
    """E28: the highest ladder level whose confidence and support minima hold, else ``None``."""

    if support <= 0:
        return None
    for name, min_confidence, min_support in policy.ladder:
        if support >= min_support and correct / support >= min_confidence:
            return name
    return None


def _condition_text(p: Predicate) -> str:
    if p.op == "==":
        value = str(p.value)
    elif p.op == "in":
        lo, hi = p.value  # type: ignore[misc]
        value = f"({format_threshold(lo)}, {format_threshold(hi)}]"
    else:
        value = format_threshold(float(p.value))  # type: ignore[arg-type]
    return f"{p.feature}|{p.op}|{value}"


def canonical_key(rule: Rule) -> str:
    """§11.6: the conditions ``feature|operator|snapped value`` sorted lexically, joined by `` AND ``, then
    ``=> y``."""

    return " AND ".join(sorted(_condition_text(p) for p in rule.predicates)) + f" => {rule.consequent}"


@dataclass(frozen=True)
class Candidate:
    """A pool candidate with its fixed ladder level and its statistics on all discovery anchors."""

    rule: Rule
    level: str
    support: int                     # s(r, U): anchors matching the antecedent
    correct: int                     # k(r, U): of them with d = consequent
    confidence: float
    wilson_lb: float
    wilson_ub: float
    strict_on_discovery: bool        # k = s (pure lower approximation)
    canonical_key: str
    origin_attributes: tuple[str, ...]
    origin_level: str
    n_excluded_origin: int           # anchors outside the complete-symbol sub-universe of the origin subset
    positive_region_fraction: float  # diagnostic of the rule's attribute subset (never ranks or filters)

    @property
    def consequent(self) -> int:
        return self.rule.consequent

    def to_dict(self) -> dict[str, Any]:
        return {"canonical_key": self.canonical_key, "names": list(self.rule.names), "consequent": self.consequent,
                "level": self.level, "support": self.support, "correct": self.correct,
                "confidence": self.confidence, "wilson_lb": self.wilson_lb, "wilson_ub": self.wilson_ub,
                "strict_on_discovery": self.strict_on_discovery, "origin_attributes": list(self.origin_attributes),
                "origin_level": self.origin_level, "n_excluded_origin": self.n_excluded_origin,
                "positive_region_fraction": self.positive_region_fraction, "rule": self.rule.to_dict()}


@dataclass(frozen=True)
class CandidatePool:
    """Candidate pool of both consequent classes; iterating yields the rules for ``learn_rulebook``."""

    candidates: tuple[Candidate, ...]
    class_ineligible: tuple[int, ...]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    @property
    def rules(self) -> tuple[Rule, ...]:
        return tuple(c.rule for c in self.candidates)

    def __iter__(self) -> Iterator[Rule]:
        return iter(self.rules)

    def __len__(self) -> int:
        return len(self.candidates)

    def by_class(self, consequent: int) -> tuple[Candidate, ...]:
        return tuple(c for c in self.candidates if c.consequent == consequent)

    @property
    def reason_codes(self) -> tuple[str, ...]:
        return (CLASS_INELIGIBLE,) if self.class_ineligible else ()

    def to_dict(self) -> dict[str, Any]:
        return {"candidates": [c.to_dict() for c in self.candidates], "class_ineligible": list(self.class_ineligible),
                "reason_codes": list(self.reason_codes), "diagnostics": dict(self.diagnostics)}


def _state_codes(data: pd.DataFrame, attributes: Mapping[str, Sequence[Predicate]], policy: RulePolicy,
                 named_levels: Mapping[str, Mapping[str, float]]) -> tuple[list[str], list[tuple[Predicate, ...]],
                                                                          np.ndarray]:
    names = [str(a) for a in attributes]
    codes = np.full((len(data), len(names)), UNAVAILABLE, dtype=np.int64)
    preds: list[tuple[Predicate, ...]] = []
    for j, name in enumerate(names):
        ps = tuple(attributes[name])
        for p in ps:
            if p.feature != name:
                raise ValueError(f"attribute {name!r} holds a predicate on {p.feature!r}")
            if p.op != "==" and not p.integer:
                snapped = p.snapped(policy.snap_significant_figures, named_levels.get(name))
                if snapped.value != p.value:
                    raise ValueError(f"{p.name}: snap the cut-points before discovery (SPECIFICATION.md §11.3.2)")
        if len({p.name for p in ps}) != len(ps):
            raise ValueError(f"attribute {name!r} repeats a state predicate")
        if ps:
            masks = np.stack([p.mask(data) for p in ps], axis=1)
            hits = masks.sum(axis=1)
            if (hits > 1).any():
                raise ValueError(f"attribute {name!r}: state predicates overlap (they must partition the values)")
            one = hits == 1
            codes[one, j] = masks[one].argmax(axis=1)
        preds.append(ps)
    return names, preds, codes


def _positive_region_codes(codes: np.ndarray, y: np.ndarray, positive_class: int) -> float:
    """Positive-region fraction of a binary decision on the complete-symbol sub-universe of ``codes``' columns."""

    comp = (codes != UNAVAILABLE).all(axis=1)
    if not comp.any():
        return math.nan
    _, inv = np.unique(codes[comp], axis=0, return_inverse=True)
    inv = inv.ravel()
    n_groups = int(inv.max()) + 1
    size = np.bincount(inv, minlength=n_groups)
    n_pos = np.bincount(inv, weights=(y[comp] == positive_class).astype(float), minlength=n_groups)
    pure = (n_pos == 0) | (n_pos == size)
    return float(size[pure].sum() / comp.sum())


def candidate_ladder(data: pd.DataFrame, d: Any, attributes: Mapping[str, Sequence[Predicate]], *,
                     policy: RulePolicy = DEFAULT_POLICY, head: str | None = None,
                     exclusions: Iterable[str] | None = None,
                     named_levels: Mapping[str, Mapping[str, float]] | None = None,
                     max_per_class: int = POOL_LIMIT_PER_CLASS,
                     min_class_support: int = CONSEQUENT_MIN_SUPPORT) -> CandidatePool:
    """Candidate pool on the ladder L1-L3 per consequent class (§11.5; out-of-fold discovery anchors, D37).

    ``data`` holds the discovery anchors (one per patient) with one column per attribute, ``d`` the rulebook's
    consequent on them (``policy.negative_class`` / ``policy.positive_class``) and ``attributes`` the ordered
    (registry order) mapping attribute -> its mutually exclusive state predicates. With ``head`` or ``exclusions``
    the D38 no-tautology audit is applied to the attributes first (``learn_rulebook`` applies it again).
    """

    y = np.asarray(d)
    if y.ndim != 1 or len(y) != len(data):
        raise ValueError("d must be a vector with one decision per discovery anchor")
    pos, neg = policy.positive_class, policy.negative_class
    if not set(np.unique(y).tolist()) <= {pos, neg}:
        raise ValueError(f"decisions must be in {sorted({pos, neg})}")
    y = y.astype(np.int64)
    if head is not None or exclusions is not None:
        check_no_tautology([str(a) for a in attributes], head or "consequent",
                           None if exclusions is None else tuple(exclusions))
    names, preds, codes = _state_codes(data, attributes, policy, dict(named_levels or {}))
    n = len(data)
    rank = {name: i for i, (name, _, _) in enumerate(policy.ladder)}
    class_support = {pos: int((y == pos).sum()), neg: int((y == neg).sum())}
    searched = tuple(c for c in (pos, neg) if class_support[c] >= min_class_support)
    ineligible = tuple(c for c in (pos, neg) if c not in searched)

    masks: dict[tuple[tuple[int, int], ...], np.ndarray] = {}

    def stats(ante: tuple[tuple[int, int], ...], c: int) -> tuple[int, int]:
        m = masks.get(ante)
        if m is None:
            m = np.ones(n, dtype=bool)
            for j, v in ante:
                m &= codes[:, j] == v
            masks[ante] = m
        return int(m.sum()), int((y[m] == c).sum())

    def reduce(ante: tuple[tuple[int, int], ...], c: int, level: str) -> tuple[tuple[int, int], ...]:
        cur, cur_rank = ante, rank[level]
        while len(cur) > 1:
            best: tuple[tuple[int, tuple[int, ...]], tuple[tuple[int, int], ...], int] | None = None
            for i in range(len(cur)):
                cand = cur[:i] + cur[i + 1:]
                s, k = stats(cand, c)
                lv = ladder_level(s, k, policy)
                if lv is None or rank[lv] > cur_rank:
                    continue
                key = (-s, tuple(j for j, _ in cand))
                if best is None or key < best[0]:
                    best = (key, cand, rank[lv])
            if best is None:
                break
            _, cur, cur_rank = best
        return cur

    active = [j for j in range(len(names)) if preds[j]]
    found: dict[tuple[tuple[tuple[int, int], ...], int], dict[str, Any]] = {}
    excluded_by_subset: dict[str, int] = {}
    n_subsets = n_admitted = 0
    for length in range(1, min(policy.max_conditions, len(active)) + 1):
        for subset in itertools.combinations(active, length):
            n_subsets += 1
            sub = codes[:, subset]
            comp = (sub != UNAVAILABLE).all(axis=1)
            n_excl = int(n - comp.sum())
            excluded_by_subset["+".join(names[j] for j in subset)] = n_excl
            if not comp.any() or not searched:
                continue
            sigs, inv = np.unique(sub[comp], axis=0, return_inverse=True)
            inv = inv.ravel()
            yc = y[comp]
            for g in range(sigs.shape[0]):
                member = inv == g
                s = int(member.sum())
                n_pos = int((yc[member] == pos).sum())
                c = pos if n_pos > s - n_pos else neg          # majority class; ties -> negative
                if c not in searched:
                    continue
                level = ladder_level(s, n_pos if c == pos else s - n_pos, policy)
                if level is None:
                    continue
                n_admitted += 1
                ante = tuple((int(j), int(v)) for j, v in zip(subset, sigs[g], strict=True))
                final = reduce(ante, c, level)
                found.setdefault((final, c), {"origin_attributes": tuple(names[j] for j in subset),
                                              "origin_level": level, "n_excluded_origin": n_excl})

    by_class: dict[int, list[frozenset[tuple[int, int]]]] = {}
    for ante, c in found:
        by_class.setdefault(c, []).append(frozenset(ante))
    level_rank = {}
    for ante, c in found:
        s_a, k_a = stats(ante, c)
        level_rank[(frozenset(ante), c)] = rank[ladder_level(s_a, k_a, policy)]
    kept = [(ante, c) for ante, c in found
            if not any(o < frozenset(ante) and level_rank[(o, c)] <= level_rank[(frozenset(ante), c)]
                       for o in by_class[c])]

    region_memo: dict[tuple[int, ...], float] = {}
    pooled: dict[int, list[Candidate]] = {c: [] for c in searched}
    for ante, c in kept:
        s, k = stats(ante, c)
        level = ladder_level(s, k, policy)
        assert level is not None  # by construction: reductions keep a level
        lb, ub = wilson_interval(k, s)
        cols = tuple(j for j, _ in ante)
        if cols not in region_memo:
            region_memo[cols] = _positive_region_codes(codes[:, list(cols)], y, pos)
        rule = Rule(tuple(preds[j][v] for j, v in ante), c, level)
        pooled[c].append(Candidate(rule=rule, level=level, support=s, correct=k, confidence=k / s, wilson_lb=lb,
                                   wilson_ub=ub, strict_on_discovery=k == s, canonical_key=canonical_key(rule),
                                   positive_region_fraction=region_memo[cols], **found[(ante, c)]))

    def order(cand: Candidate) -> tuple[Any, ...]:
        return (rank[cand.level], -cand.wilson_lb, -cand.support, cand.rule.n_conditions, cand.canonical_key)

    chosen: list[Candidate] = []
    n_before_limit: dict[str, int] = {}
    for c in searched:
        ranked = sorted(pooled[c], key=order)
        n_before_limit[str(c)] = len(ranked)
        chosen.extend(ranked[:max_per_class])
    diagnostics = {
        "n_rows": n, "attributes": names, "attributes_without_states": [names[j] for j in range(len(names))
                                                                        if not preds[j]],
        "class_support": {str(c): v for c, v in class_support.items()}, "classes_searched": list(searched),
        "class_ineligible": list(ineligible), "n_subsets": n_subsets, "n_admitted_granules": n_admitted,
        "n_reduced_unique": len(found), "n_after_superset_removal": len(kept), "n_before_limit": n_before_limit,
        "n_excluded_by_limit": {k: max(0, v - max_per_class) for k, v in n_before_limit.items()},
        "excluded_by_subset": excluded_by_subset,
        "positive_region_all_attributes": _positive_region_codes(codes[:, active], y, pos) if active else math.nan,
        "config": {"ladder": [list(x) for x in policy.ladder], "beta": policy.beta,
                   "max_conditions": policy.max_conditions, "max_per_class": max_per_class,
                   "min_class_support": min_class_support},
    }
    return CandidatePool(candidates=tuple(chosen), class_ineligible=ineligible, diagnostics=diagnostics)
