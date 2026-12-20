"""Production rulebooks: ordered IF-THEN decision lists with an explicit default rule and certification tiers
(ADR-0004 decisions 18-21, D36-D39; ``configs/v4/rules.yaml``).

What is implemented here (pure numpy/pandas, no data):

* :class:`Predicate`: positive form only: ``state == level``, ``value >= t`` or ``value <= t``. "Absent" is a state,
  never a negation; an unavailable value never matches.
* :func:`snap_threshold` / :meth:`Predicate.snapped`: continuous cut-points snapped **before** learning and
  certification, to 2 significant figures in natural units or to the nearest registered named level, so the
  printed rule is exactly the rule that was tested.
* :func:`learn_rulebook`: the deterministic sequential-covering list learner over a given candidate pool. At each
  step it takes, among the candidates still supported on the uncovered discovery rows (matched uncovered rows >=
  the minimum support of the candidate's ladder level), the one with the highest ladder level; ties are broken by
  (1) the Wilson 95 % lower bound of precision on the uncovered rows, (2) support, (3) fewer conditions, (4) the
  lexical order of the predicate names (then the consequent). It stops at the cap (12 rules) or when no candidate
  qualifies, enforces at most 3 conditions, applies the class-coverage guarantee (if any positive candidate exists
  and the list has no positive rule, the best positive candidate replaces the last rule added) and appends the
  default rule (majority consequent of the uncovered rows; ties go to the negative class). The output is never
  empty: at minimum it is the default rule.
* :func:`certify`: tiers on the pooled validation split with decision-list (first-fire) semantics: CERTIFIED
  (>= 30 matched and Wilson 95 % lower bound >= 0.75), PROVISIONAL (>= 10 matched and point precision >= 0.75),
  else UNCERTIFIED (the default rule included, unless it meets a criterion).
* :func:`route_case` / :func:`route_frame`: the route of a case is the tier of the first rule it fires
  (``certified``, ``provisional``, ``uncertified``) or ``default``.
* :func:`render_json` (canonical ``rulebook.json``) and :func:`render_markdown` (``rulebook.md``: English sentence
  and formal Boolean form per rule): byte-identical output for identical input (no timestamps, sorted keys).
* :func:`check_no_tautology`: antecedents never restate the consequent (D38 exclusions).
* :func:`semantic_support` (§11.8 diagnostic; pure helpers, not yet wired into S16): per rule and antecedent, the
  first-fire decided anchors' observed-reference counts and availability, and the agreement of the native measured
  reference symbol (:func:`reference_symbols`) with the antecedent's frozen symbol (:func:`frozen_symbol`), with its
  Wilson 95 % interval and the strict below-0.70 / below-0.50 flags (:func:`support_flags`). It never changes a tier,
  a rule, the order or a route. :func:`check_semantic_support` validates a recorded diagnostic's structure and
  arithmetic against explicit structured predicates; :func:`check_semantic_support_binding` adds the frozen-symbol
  binding against given cut records. Neither authenticates data, a population or a freeze marker.

* :func:`cross_validated_certification` (§11.7): the five fold rulebooks scored on their held-out folds, with
  :func:`rule_set_jaccard` (exact identity and the relaxed match of :func:`relaxed_match`) for rule-set stability.

The candidate pool (variable-precision rough-set ladder L1-L3) is :func:`cxr_audit.semtra.roughsets.candidate_ladder`
and the cut-points come from :mod:`cxr_audit.semtra.wedd`; the refits of the symbolic chain behind the cross-validation
are :mod:`cxr_audit.semtra.discovery`. Still stubs: the LaTeX table and the rulebook card.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cxr_audit._stub import stub

Z_95 = 1.959963984540054
OPS = ("==", "<=", ">", "in", ">=")  # right-closed bins (SPECIFICATION 4.0.0 §11): x <= t, x > t, t1 < x <= t2;
# ">=" is reserved for integer counts (x > 2.5 is printed as x >= 3)
TIERS = ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED")
ROUTES = ("certified", "provisional", "uncertified", "default")
RULEBOOK_SCHEMA = "cxr_audit.production_rulebook/1"
TAUTOLOGY_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    # core union head: the assertions that define or restate it (D38; v3 configs/rule_policy.yaml companion)
    "Y_pcgr_core": ("opacity_core", "alveolar_pattern", "consolidation", "infiltrates"),
}


class TautologyError(ValueError):
    """An antecedent defines or restates the consequent."""


class LegibilityError(ValueError):
    """A rule breaks the D39 legibility limits (conditions, rule count, predicate form)."""


# ----------------------------------------------------------------------------- numerics


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval of k successes in n trials; (0, 1) when n = 0."""

    if n <= 0:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, (centre - half) / denom), min(1.0, (centre + half) / denom)


def snap_threshold(value: float, significant: int = 2) -> float:
    """Round to ``significant`` significant figures in natural units (0.1234 -> 0.12; 1234 -> 1200)."""

    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"cannot snap a non-finite threshold {value!r}")
    if v == 0.0:
        return 0.0
    snapped = float(f"{v:.{significant}g}")
    return 0.0 if snapped == 0.0 else snapped


def format_threshold(value: float) -> str:
    """Canonical text of a snapped threshold (``0.12``, ``1200``, ``1``)."""

    return format(float(value), ".15g")


# ----------------------------------------------------------------------------- predicates and rules


@dataclass(frozen=True)
class Predicate:
    """``feature == level`` (a named state) or a right-closed bin of a quantity: ``<= t``, ``> t`` or
    ``in (t1, t2]`` (``value`` is the pair ``(t1, t2)``). Integer counts use ``<= k`` / ``>= k`` with integer ``k``
    (``integer=True``), exactly equivalent to the right-closed bin at a half-integer cut."""

    feature: str
    op: str
    value: str | float
    display_name: str | None = None
    display_unit: str | None = None
    named_level: str | None = None   # set when a threshold was snapped to a registered named level
    integer: bool = False            # integer-count feature: integer thresholds; ">=" allowed

    def __post_init__(self) -> None:
        if self.op not in OPS:
            raise LegibilityError(f"{self.feature}: operator {self.op!r} is not a positive form {OPS}")
        if not self.feature:
            raise ValueError("a predicate needs a feature")
        if self.op == "==":
            if not isinstance(self.value, str) or not self.value:
                raise LegibilityError(f"{self.feature} == ...: a state predicate needs a named level")
            return
        if self.op == ">=" and not self.integer:
            raise LegibilityError(f"{self.feature}: '>=' is reserved for integer counts; use '>' (right-closed bins)")
        if self.op == "in":
            try:
                lo, hi = (float(v) for v in self.value)  # type: ignore[union-attr]
            except (TypeError, ValueError) as exc:
                raise LegibilityError(f"{self.feature} in ...: an interval needs the pair (t1, t2)") from exc
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise LegibilityError(f"{self.feature} in ({lo}, {hi}]: needs finite t1 < t2")
            object.__setattr__(self, "value", (lo, hi))
            return
        if isinstance(self.value, (bool, str)) or not math.isfinite(float(self.value)):
            raise LegibilityError(f"{self.feature} {self.op} ...: a threshold must be a finite number")
        if self.integer and float(self.value) != round(float(self.value)):
            raise LegibilityError(f"{self.feature}: an integer-count threshold must be an integer")
        object.__setattr__(self, "value", float(self.value))

    @property
    def name(self) -> str:
        if self.op == "==":
            return f"{self.feature} == {self.value}"
        if self.op == "in":
            lo, hi = self.value  # type: ignore[misc]
            return f"{self.feature} in ({format_threshold(lo)}, {format_threshold(hi)}]"
        return f"{self.feature} {self.op} {format_threshold(float(self.value))}"

    def snapped(self, significant: int = 2, named_levels: Mapping[str, float] | None = None) -> Predicate:
        """Snap a threshold to the nearest registered named level (if the feature has any), else to 2 s.f."""

        if self.op == "==" or self.integer:
            return self

        def nearest(v: float) -> tuple[str | None, float]:
            if named_levels:
                return min(((str(k), float(t)) for k, t in named_levels.items()), key=lambda kv: (abs(kv[1] - v), kv[1]))
            return None, snap_threshold(v, significant)

        if self.op == "in":
            (l1, lo), (l2, hi) = (nearest(float(v)) for v in self.value)  # type: ignore[union-attr]
            if not lo < hi:
                raise LegibilityError(f"{self.feature}: snapping collapsed the interval ({lo}, {hi}]")
            return dataclasses.replace(self, value=(lo, hi), named_level=f"{l1}..{l2}" if named_levels else None)
        level, target = nearest(float(self.value))
        return dataclasses.replace(self, value=target, named_level=level)

    def mask(self, data: pd.DataFrame) -> np.ndarray:
        column = data[self.feature]
        if self.op == "==":
            values = column.to_numpy(dtype=object)
            return np.array([isinstance(x, str) and x == self.value for x in values], dtype=bool)
        numbers = pd.to_numeric(column, errors="coerce").to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            return np.asarray(self._compare(numbers), dtype=bool)

    def _compare(self, v: Any) -> Any:
        if self.op == "<=":
            return v <= self.value
        if self.op == ">":
            return v > self.value
        if self.op == ">=":
            return v >= self.value
        lo, hi = self.value  # type: ignore[misc]
        return (v > lo) & (v <= hi)

    def matches(self, case: Mapping[str, Any]) -> bool:
        x = case.get(self.feature)
        if x is None:
            return False
        if self.op == "==":
            return isinstance(x, str) and x == self.value
        try:
            v = float(x)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(v):
            return False
        return bool(self._compare(v))

    def sentence(self) -> str:
        label = self.display_name or self.feature
        if self.op == "==":
            return f"{label} is {self.value}"
        unit = f" {self.display_unit}" if self.display_unit and not self.named_level else ""
        if self.op == "in":
            lo, hi = self.value  # type: ignore[misc]
            return f"{label} is above {format_threshold(lo)} and at most {format_threshold(hi)}{unit}"
        amount = self.named_level or format_threshold(float(self.value))
        words = {"<=": "at most", ">": "above", ">=": "at least"}[self.op]
        return f"{label} is {words} {amount}{unit}"

    def to_dict(self) -> dict[str, Any]:
        value = list(self.value) if self.op == "in" else self.value  # type: ignore[arg-type]
        return {"feature": self.feature, "op": self.op, "value": value, "name": self.name, "integer": self.integer,
                "display_name": self.display_name, "display_unit": self.display_unit, "named_level": self.named_level}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Predicate:
        value = tuple(d["value"]) if d["op"] == "in" else d["value"]
        return cls(d["feature"], d["op"], value, d.get("display_name"), d.get("display_unit"), d.get("named_level"),
                   bool(d.get("integer", False)))


@dataclass(frozen=True)
class Rule:
    """A conjunction of positive predicates => consequent; the default rule has no predicates."""

    predicates: tuple[Predicate, ...]
    consequent: int
    level: str | None = None
    is_default: bool = False

    def __post_init__(self) -> None:
        preds = tuple(sorted(self.predicates, key=lambda p: p.name))
        object.__setattr__(self, "predicates", preds)
        if self.is_default != (len(preds) == 0):
            raise ValueError("only the default rule has no predicates, and it has none")
        names = [p.name for p in preds]
        if len(set(names)) != len(names):
            raise LegibilityError(f"duplicate predicates in a rule: {names}")
        if not isinstance(self.consequent, (int, np.integer)) or isinstance(self.consequent, bool):
            raise TypeError("the consequent is an integer class code")
        object.__setattr__(self, "consequent", int(self.consequent))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.predicates)

    @property
    def n_conditions(self) -> int:
        return len(self.predicates)

    @property
    def key(self) -> tuple[tuple[str, ...], int]:
        return self.names, self.consequent

    @property
    def features(self) -> tuple[str, ...]:
        return tuple(sorted({p.feature for p in self.predicates}))

    def mask(self, data: pd.DataFrame) -> np.ndarray:
        out = np.ones(len(data), dtype=bool)
        for p in self.predicates:
            out &= p.mask(data)
        return out

    def matches(self, case: Mapping[str, Any]) -> bool:
        return all(p.matches(case) for p in self.predicates)

    def formal(self, consequent_name: str = "d") -> str:
        lhs = " AND ".join(f"({n})" for n in self.names) if self.predicates else "TRUE"
        return f"{lhs} => {consequent_name} = {self.consequent}"

    def sentence(self, class_labels: Mapping[int, str]) -> str:
        label = class_labels.get(self.consequent, str(self.consequent))
        if self.is_default:
            return f"Otherwise, {label}."
        return f"If {' and '.join(p.sentence() for p in self.predicates)}, then {label}."

    def snapped(self, significant: int = 2, named_levels: Mapping[str, Mapping[str, float]] | None = None) -> Rule:
        levels = named_levels or {}
        return dataclasses.replace(self, predicates=tuple(p.snapped(significant, levels.get(p.feature))
                                                          for p in self.predicates))

    def to_dict(self) -> dict[str, Any]:
        return {"predicates": [p.to_dict() for p in self.predicates], "consequent": self.consequent,
                "level": self.level, "is_default": self.is_default}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Rule:
        return cls(tuple(Predicate.from_dict(p) for p in d["predicates"]), int(d["consequent"]), d.get("level"),
                   bool(d.get("is_default", False)))


# ----------------------------------------------------------------------------- policy


@dataclass(frozen=True)
class RulePolicy:
    """Prespecified values of ``configs/v4/rules.yaml`` (defaults equal ADR-0004 decisions 18 and 21)."""

    ladder: tuple[tuple[str, float, int], ...] = (("L1", 0.90, 30), ("L2", 0.80, 30), ("L3", 0.70, 20))
    beta: float = 0.10
    max_rules: int = 12
    max_conditions: int = 3
    positive_class: int = 1
    negative_class: int = 0
    class_coverage_guarantee: bool = True
    certified_min_matched: int = 30
    certified_min_wilson_lb: float = 0.75
    provisional_min_matched: int = 10
    provisional_min_precision: float = 0.75
    minority_min_matched: int = 15            # E34, CERTIFIED-minority (PENDING_A7)
    minority_min_wilson_lb: float = 0.60
    snap_significant_figures: int = 2

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> RulePolicy:
        ladder = tuple((str(x["level"]), float(x["min_confidence"]), int(x["min_support"]))
                       for x in cfg["candidate_ladder"]["levels"])
        learner, tiers, legibility = cfg["list_learner"], cfg["certification"]["tiers"], cfg["legibility"]
        minority = cfg["certification"].get("certified_minority") or {}
        if minority and (minority.get("consequent_class") != "positive"
                         or minority.get("counting") != cfg["certification"]["matched_counts"]):
            raise ValueError("CERTIFIED-minority is a positive-class label with the tiers' first-fire counts (E34)")
        return cls(ladder=ladder, beta=float(cfg["candidate_ladder"]["beta"]), max_rules=int(legibility["max_rules"]),
                   max_conditions=int(legibility["max_conditions"]),
                   positive_class=int(learner["positive_class"]), negative_class=int(learner["negative_class"]),
                   class_coverage_guarantee=bool(learner["class_coverage_guarantee"]),
                   certified_min_matched=int(tiers["CERTIFIED"]["min_matched"]),
                   certified_min_wilson_lb=float(tiers["CERTIFIED"]["min_wilson_lower_bound"]),
                   provisional_min_matched=int(tiers["PROVISIONAL"]["min_matched"]),
                   provisional_min_precision=float(tiers["PROVISIONAL"]["min_point_precision"]),
                   minority_min_matched=int(minority.get("min_matched", cls.minority_min_matched)),
                   minority_min_wilson_lb=float(minority.get("min_wilson_lower_bound", cls.minority_min_wilson_lb)),
                   snap_significant_figures=int(legibility["snap_significant_figures"]))

    def level_rank(self, level: str | None) -> int:
        names = [name for name, _, _ in self.ladder]
        if level not in names:
            raise ValueError(f"ladder level {level!r} not in {names}")
        return names.index(level)

    def min_support(self, level: str | None) -> int:
        return self.ladder[self.level_rank(level)][2]

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["ladder"] = [list(x) for x in self.ladder]
        return d


DEFAULT_POLICY = RulePolicy()


def assign_tier(matched: int, correct: int, policy: RulePolicy = DEFAULT_POLICY) -> str:
    if matched >= policy.certified_min_matched and wilson_interval(correct, matched)[0] >= policy.certified_min_wilson_lb:
        return "CERTIFIED"
    if matched >= policy.provisional_min_matched and correct / matched >= policy.provisional_min_precision:
        return "PROVISIONAL"
    return "UNCERTIFIED"


# ----------------------------------------------------------------------------- tautology


def check_no_tautology(antecedent_columns: Iterable[str], consequent: str,
                       exclusions: Iterable[str] | None = None) -> None:
    """Raise :class:`TautologyError` if an antecedent feature defines or restates ``consequent``."""

    if exclusions is None:
        if consequent not in TAUTOLOGY_EXCLUSIONS:
            raise ValueError(f"no tautology exclusion list is registered for {consequent!r}; pass one explicitly")
        exclusions = TAUTOLOGY_EXCLUSIONS[consequent]
    hits = sorted(set(antecedent_columns) & set(exclusions))
    if hits:
        raise TautologyError(f"antecedents {hits} define or restate the consequent {consequent}")


# ----------------------------------------------------------------------------- rulebook


def _plain(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return round(float(value), 6)
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _stats(mask: np.ndarray, y: np.ndarray, consequent: int) -> dict[str, Any]:
    matched = int(mask.sum())
    correct = int((y[mask] == consequent).sum())
    lb, ub = wilson_interval(correct, matched)
    return {"matched": matched, "correct": correct, "precision": (correct / matched) if matched else None,
            "wilson_lb": lb, "wilson_ub": ub}


@dataclass(frozen=True)
class Rulebook:
    head: str
    consequent_kind: str                 # d_model | label | oracle
    rules: tuple[Rule, ...]              # ordered; the default rule is last
    class_labels: Mapping[int, str]
    policy: RulePolicy
    discovery: tuple[Mapping[str, Any], ...]
    n_discovery_rows: int
    exclusions: tuple[str, ...]
    class_coverage_replacement: Mapping[str, Any] | None = None
    certification: tuple[Mapping[str, Any], ...] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.rules or not self.rules[-1].is_default or any(r.is_default for r in self.rules[:-1]):
            raise ValueError("a rulebook is an ordered list ending with exactly one default rule")
        if len(self.rules) - 1 > self.policy.max_rules:
            raise LegibilityError(f"{len(self.rules) - 1} rules exceed the cap of {self.policy.max_rules}")
        for r in self.rules:
            if r.n_conditions > self.policy.max_conditions:
                raise LegibilityError(f"rule {r.names} has more than {self.policy.max_conditions} conditions")
        if len(self.discovery) != len(self.rules):
            raise ValueError("one discovery record per rule is required")

    def to_dict(self) -> dict[str, Any]:
        return _plain({
            "schema": RULEBOOK_SCHEMA, "head": self.head, "consequent_kind": self.consequent_kind,
            "class_labels": {str(k): v for k, v in sorted(self.class_labels.items())},
            "policy": self.policy.to_dict(), "exclusions": list(self.exclusions),
            "n_discovery_rows": self.n_discovery_rows, "n_rules": len(self.rules) - 1,
            "class_coverage_replacement": self.class_coverage_replacement,
            "rules": [{"index": i, **r.to_dict(), "names": list(r.names), "formal": r.formal(self.consequent_name),
                       "sentence": r.sentence(self.class_labels), "discovery": dict(self.discovery[i]),
                       "certification": dict(self.certification[i]) if self.certification else None}
                      for i, r in enumerate(self.rules)],
            "metadata": dict(self.metadata),
        })

    @property
    def consequent_name(self) -> str:
        return f"{self.consequent_kind}[{self.head}]"


def selection_key(rule: Rule, stats: Mapping[str, Any], policy: RulePolicy) -> tuple[Any, ...]:
    """Sort key of a candidate given its stats on the uncovered rows (smaller is better).

    Qualifying candidates first (matched >= the minimum support of the candidate's ladder level), then the highest
    ladder level, then the larger Wilson lower bound, the larger support, fewer conditions, the lexical order of
    the predicate names and finally the consequent (only to make the order total).
    """

    qualifies = stats["matched"] >= policy.min_support(rule.level)
    return (not qualifies, policy.level_rank(rule.level), -stats["wilson_lb"], -stats["matched"], rule.n_conditions,
            rule.names, rule.consequent)


def learn_rulebook(candidates: Sequence[Rule], data: pd.DataFrame, y: Sequence[int] | np.ndarray, *, head: str,
                   consequent_kind: str = "d_model", policy: RulePolicy = DEFAULT_POLICY,
                   exclusions: Iterable[str] | None = None, class_labels: Mapping[int, str] | None = None,
                   named_levels: Mapping[str, Mapping[str, float]] | None = None,
                   metadata: Mapping[str, Any] | None = None) -> Rulebook:
    """Deterministic sequential covering over ``candidates`` on the discovery rows ``data`` with decisions ``y``."""

    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(data):
        raise ValueError("y must be a vector with one decision per discovery row")
    classes = {policy.negative_class, policy.positive_class}
    if not set(np.unique(y).tolist()) <= classes:
        raise ValueError(f"decisions must be in {sorted(classes)}")
    excl = tuple(sorted(TAUTOLOGY_EXCLUSIONS.get(head, ()) if exclusions is None else set(exclusions)))
    if exclusions is None and head not in TAUTOLOGY_EXCLUSIONS:
        raise ValueError(f"no tautology exclusion list is registered for {head!r}; pass one explicitly")
    labels = dict(class_labels or {policy.negative_class: "negative", policy.positive_class: "positive"})

    pool: dict[tuple[tuple[str, ...], int], Rule] = {}
    for cand in candidates:
        if cand.is_default:
            raise ValueError("the default rule is not a candidate")
        if cand.consequent not in classes:
            raise ValueError(f"candidate consequent {cand.consequent} not in {sorted(classes)}")
        if cand.n_conditions > policy.max_conditions:
            raise LegibilityError(f"candidate {cand.names} has {cand.n_conditions} conditions; the cap is "
                                  f"{policy.max_conditions}")
        check_no_tautology(cand.features, head, excl)
        policy.level_rank(cand.level)
        snapped = cand.snapped(policy.snap_significant_figures, named_levels)
        kept = pool.get(snapped.key)
        if kept is None or policy.level_rank(snapped.level) < policy.level_rank(kept.level):
            pool[snapped.key] = snapped
    ordered = [pool[k] for k in sorted(pool)]
    masks = {r.key: r.mask(data) for r in ordered}

    def rank(rule: Rule, uncovered: np.ndarray) -> tuple[Any, ...]:
        return selection_key(rule, _stats(masks[rule.key] & uncovered, y, rule.consequent), policy)

    uncovered = np.ones(len(data), dtype=bool)
    chosen: list[Rule] = []
    records: list[dict[str, Any]] = []
    history: list[np.ndarray] = []
    while len(chosen) < policy.max_rules:
        remaining = [r for r in ordered if r.key not in {c.key for c in chosen}]
        if not remaining:
            break
        best = min(remaining, key=lambda r: rank(r, uncovered))
        if rank(best, uncovered)[0]:          # best candidate does not qualify: nothing does
            break
        history.append(uncovered.copy())
        records.append({"step": len(chosen) + 1, "uncovered_before": int(uncovered.sum()),
                        **_stats(masks[best.key] & uncovered, y, best.consequent)})
        chosen.append(best)
        uncovered = uncovered & ~masks[best.key]

    replacement = None
    positives = [r for r in ordered if r.consequent == policy.positive_class]
    if policy.class_coverage_guarantee and positives and not any(r.consequent == policy.positive_class for r in chosen):
        # Append when the list has room (the search stopped because no candidate qualified); replace the
        # last-added rule only when the list is at the cap (ADR-0004 decision 18, D36).
        if chosen and len(chosen) >= policy.max_rules:
            replaced = chosen.pop()
            records.pop()
            uncovered = history.pop()
        else:
            replaced = None
        best_pos = min(positives, key=lambda r: rank(r, uncovered))
        records.append({"step": len(chosen) + 1, "uncovered_before": int(uncovered.sum()),
                        **_stats(masks[best_pos.key] & uncovered, y, best_pos.consequent)})
        chosen.append(best_pos)
        uncovered = uncovered & ~masks[best_pos.key]
        replacement = {"replaced": list(replaced.names) if replaced else None,
                       "replaced_consequent": replaced.consequent if replaced else None, "by": list(best_pos.names)}

    n_pos = int((y[uncovered] == policy.positive_class).sum())
    n_neg = int((y[uncovered] == policy.negative_class).sum())
    default_class = policy.positive_class if n_pos > n_neg else policy.negative_class
    default = Rule((), default_class, None, is_default=True)
    records.append({"step": len(chosen) + 1, "uncovered_before": int(uncovered.sum()),
                    **_stats(uncovered, y, default_class)})
    return Rulebook(head=head, consequent_kind=consequent_kind, rules=(*chosen, default), class_labels=labels,
                    policy=policy, discovery=tuple(records), n_discovery_rows=len(data), exclusions=excl,
                    class_coverage_replacement=replacement, metadata=dict(metadata or {}))


# ----------------------------------------------------------------------------- certification and routing


def first_fire(rulebook: Rulebook, data: pd.DataFrame) -> np.ndarray:
    """Index of the first rule that fires for every row (the default index for rows no rule matches)."""

    out = np.full(len(data), len(rulebook.rules) - 1, dtype=int)
    open_rows = np.ones(len(data), dtype=bool)
    for i, rule in enumerate(rulebook.rules[:-1]):
        hit = open_rows & rule.mask(data)
        out[hit] = i
        open_rows &= ~hit
    return out


def is_certified_minority(consequent: int, record: Mapping[str, Any], policy: RulePolicy) -> bool:
    """E34 [PENDING_A7]: a positive-consequent rule (a positive default included) that is not CERTIFIED under E29,
    with first-fire ``m >= 15`` and Wilson 95 % lower bound ``>= 0.60``. A label, not a tier: it never changes a tier,
    a route or the rulebook, and it counts only toward adequacy criterion 1-minority."""

    lb = record.get("wilson_lb")
    return bool(consequent == policy.positive_class and record.get("tier") != "CERTIFIED"
                and record.get("matched", 0) >= policy.minority_min_matched
                and lb is not None and lb >= policy.minority_min_wilson_lb)


def certify(rulebook: Rulebook, data: pd.DataFrame, y_model: Sequence[int] | np.ndarray,
            policy: RulePolicy | None = None) -> Rulebook:
    """Tier every rule (default included) on the pooled validation split with first-fire matched counts.

    Each record also carries the ``certified_minority`` label of the A7 amendment (SPEC §11.8, E34) with
    ``certified_minority_status: PENDING_A7`` until the PI approves it.
    """

    pol = policy or rulebook.policy
    y = np.asarray(y_model)
    if y.ndim != 1 or len(y) != len(data):
        raise ValueError("y_model must hold one decision per validation row")
    fired = first_fire(rulebook, data)
    records = []
    for i, rule in enumerate(rulebook.rules):
        record = _stats(fired == i, y, rule.consequent)
        record["tier"] = assign_tier(record["matched"], record["correct"], pol)
        record["certified_minority"] = is_certified_minority(rule.consequent, record, pol)
        record["certified_minority_status"] = "PENDING_A7"
        records.append(record)
    return dataclasses.replace(rulebook, certification=tuple(records))


def _route_name(rulebook: Rulebook, index: int) -> tuple[str, str]:
    if rulebook.certification is None:
        raise ValueError("route a case only with a certified rulebook")
    tier = str(rulebook.certification[index]["tier"])
    return ("default" if rulebook.rules[index].is_default else tier.lower()), tier


@dataclass(frozen=True)
class Route:
    route: str          # certified | provisional | uncertified | default
    rule_index: int
    tier: str
    consequent: int


def route_case(rulebook: Rulebook, case: Mapping[str, Any]) -> Route:
    for i, rule in enumerate(rulebook.rules):
        if rule.is_default or rule.matches(case):
            name, tier = _route_name(rulebook, i)
            return Route(name, i, tier, rule.consequent)
    raise AssertionError("unreachable: the default rule always fires")


def route_frame(rulebook: Rulebook, data: pd.DataFrame) -> pd.DataFrame:
    fired = first_fire(rulebook, data)
    names = [_route_name(rulebook, int(i)) for i in fired]
    return pd.DataFrame({"rule_index": fired, "route": [n for n, _ in names], "tier": [t for _, t in names],
                         "consequent": [rulebook.rules[int(i)].consequent for i in fired]}, index=data.index)


# ----------------------------------------------------------------------------- semantic support (SPEC §11.8)

SEMANTIC_SUPPORT_SPEC = "cxr_audit.semantic_support/1"
NATIVE_BOOLEAN = {0: "absent", 1: "present"}        # SPEC §11.3 item 1: measured Booleans -> {absent, present}
SUPPORT_AGREEMENT_BELOW = 0.70                      # SPEC §11.8 diagnostic flags, strict (an exact boundary is not
SUPPORT_WILSON_LB_BELOW = 0.50                      # flagged); never a gate, a tier or a route
OBSERVED_UNUSABLE_REASONS: tuple[str, ...] = ()     # no non-comparable observed reference state is bound yet
ANTECEDENTS_ARE_THE_REFERENCE = "ANTECEDENTS_ARE_THE_REFERENCE"


class SemanticSupportError(ValueError):
    """A controlled refusal of the semantic-support diagnostic (malformed reference input, a predicate absent from
    its frozen cut record, a row population other than the certified one): never a missing reference or a
    disagreement."""


class UnsupportedReferenceError(SemanticSupportError):
    """A frozen cut record whose reference symbol has no binding, or that is malformed; ``record`` is the exact
    frozen record."""

    def __init__(self, message: str, record: Any = None) -> None:
        super().__init__(message)
        self.record = record


def _is_real(x: Any) -> bool:
    """A real number that is not a Boolean (never a string, ``None`` or a container)."""

    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _is_count(x: Any) -> bool:
    """A nonnegative integer that is not a Boolean (no coercion of strings or fractions)."""

    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) and x >= 0


def _strings(values: Any, what: str) -> list[str]:
    try:
        out = list(values)
    except TypeError as exc:
        raise SemanticSupportError(f"{what} must be a sequence of strings") from exc
    if not all(isinstance(s, str) for s in out):
        raise SemanticSupportError(f"{what} must be strings")
    return out


def _real_array(values: Any, ndim: int) -> np.ndarray:
    """``values`` as float64 with ``ndim`` dimensions; anything but real non-Boolean numbers (NaN marks a missing
    value) is a :class:`SemanticSupportError`, never a conversion."""

    arr = values if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
    if arr.ndim != ndim:
        raise SemanticSupportError(f"reference values need {ndim} dimension(s), not {arr.ndim}")
    if arr.dtype.kind not in "iuf" and not all(_is_real(x) for x in arr.ravel().tolist()):
        raise SemanticSupportError("a reference value is not a real number")
    return arr.astype(np.float64)


def _state_array(states: Any, shape: tuple[int, ...]) -> np.ndarray:
    from cxr_audit.stageio.contract import STATES

    st = np.asarray(states, dtype=object)
    if st.shape != shape:
        raise SemanticSupportError("one reference state per reference value")
    unknown = {repr(s) for s in st.ravel().tolist() if not isinstance(s, str) or s not in STATES}
    if unknown:
        raise SemanticSupportError(f"unknown reference state(s) {sorted(unknown)}")
    return st


def _record_predicates(cut_record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The frozen record's predicates: each canonical (``Predicate.from_dict(d).to_dict() == d``), unique by name,
    on one feature with one display binding."""

    listed = cut_record.get("predicates")
    if not isinstance(listed, (list, tuple)) or not all(isinstance(d, Mapping) for d in listed):
        raise UnsupportedReferenceError("the frozen predicates are not a list of records", cut_record)
    out = []
    for d in listed:
        try:
            canonical = Predicate.from_dict(d).to_dict()
        except (KeyError, TypeError, ValueError) as exc:
            raise UnsupportedReferenceError(f"a frozen predicate is malformed: {dict(d)}", cut_record) from exc
        if canonical != dict(d):
            raise UnsupportedReferenceError(f"a frozen predicate is not canonical: {dict(d)}", cut_record)
        if (not isinstance(canonical["feature"], str)
                or any(canonical[key] is not None and not isinstance(canonical[key], str)
                       for key in ("display_name", "display_unit"))):
            raise UnsupportedReferenceError("a frozen predicate feature and display binding must be strings", cut_record)
        out.append(canonical)
    if (len({d["name"] for d in out}) != len(out) or len({d["feature"] for d in out}) > 1
            or len({(d["display_name"], d["display_unit"]) for d in out}) > 1):
        raise UnsupportedReferenceError("the frozen predicates repeat a name or mix features or display bindings",
                                        cut_record)
    return out


def _boolean_levels(cut_record: Mapping[str, Any]) -> tuple[str, ...]:
    """The levels of a frozen Boolean record: exactly the reconstructed ``wedd.BOOLEAN_LEVELS`` or the measured
    ``discovery.MEASURED_LEVELS`` state predicates, in that order; anything else is unsupported."""

    from cxr_audit.semtra.discovery import MEASURED_LEVELS
    from cxr_audit.semtra.wedd import BOOLEAN_LEVELS

    preds = _record_predicates(cut_record)
    levels = tuple(d["value"] for d in preds)
    if (any(d["op"] != "==" or d["integer"] or d["named_level"] is not None for d in preds)
            or levels not in (tuple(BOOLEAN_LEVELS), tuple(MEASURED_LEVELS))):
        raise UnsupportedReferenceError(f"frozen Boolean levels {list(levels)} are neither {list(BOOLEAN_LEVELS)} "
                                        f"nor {list(MEASURED_LEVELS)}", cut_record)
    return levels


def _snapped_cuts(cut_record: Mapping[str, Any]) -> list[float]:
    raw = cut_record.get("snapped_cuts")
    if not isinstance(raw, (list, tuple)) or not all(_is_real(c) for c in raw):
        raise UnsupportedReferenceError("the snapped cuts are not a list of numbers", cut_record)
    cuts = [float(c) for c in raw]
    if not all(math.isfinite(c) for c in cuts) or any(b <= a for a, b in itertools.pairwise(cuts)):
        raise UnsupportedReferenceError("the snapped cuts are not finite and strictly increasing", cut_record)
    return cuts


def _numeric_kind_bound(kind: Any, dtype: Any, unit: Any) -> bool:
    """The registry's numeric kinds (``stageio.contract._kind``): int32 count, float64 fraction, float64 other."""

    return ((kind == "count" and dtype == "int32") or (kind == "fraction" and dtype == "float64" and unit == "fraction")
            or (kind == "other" and dtype == "float64" and unit != "fraction"))


def _check_bin_list(cut_record: Mapping[str, Any], integer: bool) -> None:
    """The record's predicates are exactly the canonical right-closed bin list of its snapped cuts (state i of
    ``Quantizer(snapped_cuts)`` is predicate i, as built by ``wedd.bin_predicates``)."""

    cuts, listed = _snapped_cuts(cut_record), _record_predicates(cut_record)
    if not cuts:
        if listed:
            raise UnsupportedReferenceError("predicates without snapped cuts", cut_record)
        return
    want = [("<=", cuts[0])] + [("in", [lo, hi]) for lo, hi in itertools.pairwise(cuts)]
    want.append((">=", cuts[-1] + 1.0) if integer else (">", cuts[-1]))
    if len(listed) != len(want):
        raise UnsupportedReferenceError(f"{len(listed)} predicates for {len(cuts)} snapped cuts", cut_record)
    for d, (op, value) in zip(listed, want, strict=True):
        if d["op"] != op or d["value"] != value or d["integer"] != integer:
            raise UnsupportedReferenceError(f"the frozen predicates are not the snapped-bin list: {d}", cut_record)


def reference_kind(cut_record: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
    """``native_boolean`` or ``frozen_bins_identity`` for a frozen cut record and its feature's registry binding
    (``spec``: ``kind``, ``dtype``, ``unit``). A Boolean record must hold exactly the canonical reconstructed or
    measured level predicates; a numeric one exactly the canonical bin list of its snapped cuts. Any other or
    malformed record is a typed :class:`UnsupportedReferenceError` retaining it."""

    if not isinstance(cut_record, Mapping):
        raise UnsupportedReferenceError("a frozen cut record is a mapping", cut_record)
    if not isinstance(spec, Mapping):
        raise SemanticSupportError("a feature binding is a mapping (kind, dtype, unit)")
    kind = cut_record.get("kind")
    if spec.get("kind") != kind:
        raise UnsupportedReferenceError(f"cut record kind {kind!r} differs from the feature kind {spec.get('kind')!r}",
                                        cut_record)
    if kind == "bool" and spec.get("dtype") == "bool":
        _boolean_levels(cut_record)
        return "native_boolean"
    if _numeric_kind_bound(kind, spec.get("dtype"), spec.get("unit")) and "snapped_cuts" in cut_record:
        _check_bin_list(cut_record, integer=kind == "count")
        return "frozen_bins_identity"
    raise UnsupportedReferenceError(f"no reference-symbol binding for kind {kind!r}, dtype {spec.get('dtype')!r}, "
                                    f"unit {spec.get('unit')!r}", cut_record)


def frozen_symbol(predicate: Predicate, cut_record: Mapping[str, Any], kind: str) -> dict[str, Any]:
    """The frozen symbol an antecedent names, bound by exact ``Predicate.to_dict()`` equality with one predicate of
    its validated frozen cut record: the level of a Boolean, or the bin index (with its bounds) of a numeric
    feature."""

    if not isinstance(predicate, Predicate):
        raise SemanticSupportError("an antecedent is a Predicate")
    if not isinstance(cut_record, Mapping):
        raise UnsupportedReferenceError("a frozen cut record is a mapping", cut_record)
    if kind == "native_boolean":
        _boolean_levels(cut_record)
    elif kind == "frozen_bins_identity":
        cuts = _snapped_cuts(cut_record)
    else:
        raise SemanticSupportError(f"unknown reference kind {kind!r}")
    d = predicate.to_dict()
    hits = [i for i, x in enumerate(_record_predicates(cut_record)) if x == d]
    if len(hits) != 1:
        raise SemanticSupportError(f"{predicate.name}: not exactly one predicate of its frozen cut record")
    if kind == "native_boolean":
        return {"level": predicate.value}
    i = hits[0]
    return {"bin": i, "lower_open": cuts[i - 1] if i > 0 else None, "upper_closed": cuts[i] if i < len(cuts) else None,
            "snapped_cuts": cuts}


def _reference_column(values: Any, states: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(values, states, observed) of one measured column under the B-table contract: real numbers or NaN, known
    states only, a value iff OBSERVED, and every OBSERVED value finite."""

    from cxr_audit.stageio.contract import OBSERVED

    v = _real_array(values, 1)
    st = _state_array(states, v.shape)
    observed = st == OBSERVED
    if not np.isnan(v[~observed]).all():
        raise SemanticSupportError("only OBSERVED reference cells may hold a value")
    if not np.isfinite(v[observed]).all():
        raise SemanticSupportError("an OBSERVED reference value is missing or not finite")
    return v, st, observed


def reference_symbols(values: Any, states: Any, cut_record: Mapping[str, Any],
                      spec: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(symbols, observed) of measured reference rows. Never the reconstruction decoder: an OBSERVED Boolean 0/1 is
    its native level (``absent``/``present``); an OBSERVED numeric value is its state in ``Quantizer(snapped_cuts)``
    in registry units (identity, no projection). Rows that are not OBSERVED have the symbol ``None``."""

    from cxr_audit.semtra.wedd import Quantizer

    kind = reference_kind(cut_record, spec)
    v, _, observed = _reference_column(values, states)
    symbols = np.full(v.shape, None, dtype=object)
    x = v[observed]
    if kind == "native_boolean":
        if not np.isin(x, (0.0, 1.0)).all():
            raise SemanticSupportError("an OBSERVED measured Boolean is not 0 or 1")
        symbols[observed] = [NATIVE_BOOLEAN[int(b)] for b in x]
    else:
        if cut_record["kind"] == "count" and (x != np.round(x)).any():
            raise SemanticSupportError("an OBSERVED count is not an integer")
        symbols[observed] = [int(s) for s in Quantizer(_snapped_cuts(cut_record)).apply(x)]
    return symbols, observed


def support_flags(agreement: float | None, wilson_lb: float | None) -> tuple[bool | None, bool | None]:
    """The strict §11.8 flags (agreement below 0.70, Wilson lower bound below 0.50) of unrounded values; ``None``
    where the value is undefined."""

    return (None if agreement is None else bool(agreement < SUPPORT_AGREEMENT_BELOW),
            None if wilson_lb is None else bool(wilson_lb < SUPPORT_WILSON_LB_BELOW))


def _antecedent_support(predicate: Predicate, frozen: Mapping[str, Any], symbols: np.ndarray) -> dict[str, Any]:
    target = frozen["level"] if "level" in frozen else frozen["bin"]
    n_unusable = 0                                  # OBSERVED_UNUSABLE_REASONS is empty: every observed row compares
    reasons: dict[str, int] = {}
    n = int(symbols.size) - n_unusable
    k = int(sum(s == target for s in symbols))
    agreement = k / n if n else None
    lb, ub = wilson_interval(k, n) if n else (None, None)
    below_70, below_50 = support_flags(agreement, lb)
    return {"predicate": predicate.to_dict(), "frozen_symbol": dict(frozen), "n_observed_unusable": n_unusable,
            "observed_unusable_reasons": reasons, "n_comparable": n, "k_agree": k, "agreement": agreement,
            "wilson_lb": lb, "wilson_ub": ub, "flag_agreement_below_0_70": below_70,
            "flag_wilson_lb_below_0_50": below_50, "status": "OK" if n else "NE",
            "reason": "" if n else "NO_COMPARABLE_REFERENCE"}


def _check_conservation(feature: str, entry: Mapping[str, Any]) -> None:
    n_obs = entry["n_observed_reference"]
    ok = (entry["n_decided"] == entry["n_reference_not_observed"] + n_obs
          and entry["n_reference_not_observed"] == sum(entry["reference_states_not_observed"].values()))
    for a in (entry.get("antecedents") or {}).values():
        ok = ok and (n_obs == a["n_observed_unusable"] + a["n_comparable"]
                     and a["n_observed_unusable"] == sum(a["observed_unusable_reasons"].values())
                     and set(a["observed_unusable_reasons"]) <= set(OBSERVED_UNUSABLE_REASONS)
                     and 0 <= a["k_agree"] <= a["n_comparable"])
    if not ok:
        raise SemanticSupportError(f"{feature}: semantic-support counts are not conserved")


@dataclass(frozen=True)
class MeasuredReference:
    """Measured reference rows as explicit arrays (string sample ids and feature names, ``values`` n x p real
    numbers NaN unless OBSERVED, ``states`` n x p state codes); :meth:`rows` is the exact ``sample_id`` join. The
    value-to-id correspondence is the caller's (trusted here, not authenticated)."""

    sample_ids: tuple[str, ...]
    names: tuple[str, ...]
    values: np.ndarray
    states: np.ndarray

    def __post_init__(self) -> None:
        ids, names = tuple(_strings(self.sample_ids, "sample ids")), tuple(_strings(self.names, "feature names"))
        values = _real_array(self.values, 2)
        if values.shape != (len(ids), len(names)):
            raise SemanticSupportError("values and states need one row per sample id and one column per feature")
        states = _state_array(self.states, values.shape)
        if len(set(ids)) != len(ids) or len(set(names)) != len(names):
            raise SemanticSupportError("duplicate sample ids or feature names in the measured reference")
        for name, value in (("sample_ids", ids), ("names", names), ("values", values), ("states", states)):
            object.__setattr__(self, name, value)

    def rows(self, sample_ids: Sequence[str]) -> MeasuredReference:
        """The rows of ``sample_ids`` in that order (duplicates and absent identifiers refused)."""

        want = _strings(sample_ids, "requested sample ids")
        if len(set(want)) != len(want):
            raise SemanticSupportError("duplicate sample ids requested from the measured reference")
        pos = {s: i for i, s in enumerate(self.sample_ids)}
        absent = [s for s in want if s not in pos]
        if absent:
            raise SemanticSupportError(f"{len(absent)} sample id(s) absent from the measured reference")
        idx = np.array([pos[s] for s in want], dtype=np.int64)
        return MeasuredReference(tuple(want), self.names, self.values[idx], self.states[idx])

    def column(self, feature: str) -> tuple[np.ndarray, np.ndarray]:
        if feature not in self.names:
            raise SemanticSupportError(f"{feature} is not in the measured reference")
        j = self.names.index(feature)
        return self.values[:, j], self.states[:, j]


def semantic_support(rulebook: Rulebook, data: pd.DataFrame, sample_ids: Sequence[str], reference: MeasuredReference,
                     cut_records: Mapping[str, Mapping[str, Any]], feature_specs: Mapping[str, Mapping[str, Any]],
                     *, certified_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """The §11.8 semantic-support diagnostic of one rulebook on the rows it is certified on.

    ``data`` is the frozen decision frame of those rows (the anchors, or a label companion's own ``keep`` rows) and
    ``sample_ids`` their identifiers in order. A certified rulebook also needs ``certified_ids``: the ordered
    identifiers of its certification population, supplied independently of ``sample_ids`` (S16 metadata); the rows
    must be exactly that population in that order, and each rule's decided count must equal its certification
    ``matched`` (a nonnegative integer, never coerced). Equal counts alone never bind the population. The
    first-fire rule of every row is computed here from ``rulebook``; the reference rows are joined by
    ``sample_id`` (a reordered table is realigned; duplicate or absent identifiers are refused). Authenticating
    ``certified_ids`` and the reference's id-to-value correspondence is the caller's (a later gated obligation);
    this helper trusts them.

    Per rule: ``semantic_support_by_feature`` keyed by the antecedent features, each with the shared reference
    counts (decided, not observed by state, observed, availability) and one entry per antecedent keyed by its
    canonical predicate name. The default rule carries ``{}``; an oracle rulebook carries ``NOT_APPLICABLE`` per
    feature. Values are unrounded (serialization rounds them later); nothing here changes a tier, rule or route.
    """

    from cxr_audit.provenance.hashing import hash_ids

    ids = _strings(sample_ids, "sample ids")
    if len(ids) != len(data):
        raise SemanticSupportError("one sample id per decision-frame row")
    cert = rulebook.certification
    if cert is not None and certified_ids is None:
        raise SemanticSupportError("a certified rulebook needs the ordered ids of its certification population")
    if certified_ids is not None and _strings(certified_ids, "certified sample ids") != ids:
        raise SemanticSupportError("the rows are not the certification population (identity or order differs)")
    if cert is not None and len(cert) != len(rulebook.rules):
        raise SemanticSupportError("one certification record per rule is required")
    ref = reference.rows(ids)
    if list(ref.sample_ids) != ids:
        raise SemanticSupportError("the reference rows are not aligned with the decision frame")
    oracle = rulebook.consequent_kind == "oracle"
    fired = first_fire(rulebook, data)
    columns: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, str]] = {}
    rules = []
    for i, rule in enumerate(rulebook.rules):
        decided = fired == i
        n_decided = int(decided.sum())
        if cert is not None:
            matched = cert[i].get("matched") if isinstance(cert[i], Mapping) else None
            if not _is_count(matched):
                raise SemanticSupportError(f"rule {i}: certification matched {matched!r} is not a nonnegative integer")
            if matched != n_decided:
                raise SemanticSupportError(f"rule {i}: {n_decided} decided rows, but certification matched {matched}")
        by_feature: dict[str, Any] = {}
        for feature in rule.features:
            if feature not in columns:
                if not oracle and (feature not in cut_records or feature not in feature_specs):
                    raise SemanticSupportError(f"{feature}: no frozen cut record or feature binding")
                values, states = ref.column(feature)
                if oracle:
                    _, st, observed = _reference_column(values, states)
                    columns[feature] = (np.full(len(ids), None, dtype=object), st, observed, "")
                else:
                    kind = reference_kind(cut_records[feature], feature_specs[feature])
                    symbols, observed = reference_symbols(values, states, cut_records[feature], feature_specs[feature])
                    columns[feature] = (symbols, np.asarray(states, dtype=object), observed, kind)
            symbols, st, observed, kind = columns[feature]
            seen = observed[decided]
            n_obs = int(seen.sum())
            if oracle:
                by_feature[feature] = {"status": "NOT_APPLICABLE", "reason": ANTECEDENTS_ARE_THE_REFERENCE,
                                       "n_decided": n_decided, "n_observed_reference": n_obs}
                continue
            missing: dict[str, int] = {}
            for s in st[decided][~seen]:
                missing[str(s)] = missing.get(str(s), 0) + 1
            spec = feature_specs[feature]
            entry: dict[str, Any] = {
                "reference_kind": kind, "record_kind": cut_records[feature]["kind"], "dtype": spec["dtype"],
                "unit": spec["unit"], "n_decided": n_decided, "n_reference_not_observed": n_decided - n_obs,
                "reference_states_not_observed": dict(sorted(missing.items())), "n_observed_reference": n_obs,
                "reference_availability": n_obs / n_decided if n_decided else None,
                "reference_availability_status": "OK" if n_decided else "NE",
                "reference_availability_reason": "" if n_decided else "EMPTY_DENOMINATOR", "antecedents": {}}
            for p in rule.predicates:
                if p.feature == feature:
                    a = _antecedent_support(p, frozen_symbol(p, cut_records[feature], kind),
                                            symbols[decided][seen])
                    if not n_decided:
                        a["reason"] = "EMPTY_DENOMINATOR"
                    entry["antecedents"][p.name] = a
            _check_conservation(feature, entry)
            by_feature[feature] = entry
        rules.append({"index": i, "names": list(rule.names), "is_default": rule.is_default, "n_decided": n_decided,
                      "decided_ids_sha256": hash_ids([s for s, hit in zip(ids, decided, strict=True) if hit]),
                      "semantic_support_by_feature": by_feature})
    return {"schema": SEMANTIC_SUPPORT_SPEC, "head": rulebook.head, "consequent_kind": rulebook.consequent_kind,
            "n_rows": len(ids), "anchor_ids_sha256": hash_ids(ids),
            "reference_symbol_spec": {"native_boolean": {str(k): v for k, v in NATIVE_BOOLEAN.items()},
                                      "numeric": "frozen_bins_identity"},
            "rules": rules}


SUPPORT_CONTEXTS = ("rule", "default", "oracle", "out_of_scope")
SUPPORT_SERIALIZERS = ("raw", "plain")              # certification.json (unrounded) | _plain (rulebook.json, 6 dp)
_FEATURE_KEYS = frozenset({"reference_kind", "record_kind", "dtype", "unit", "n_decided", "n_reference_not_observed",
                           "reference_states_not_observed", "n_observed_reference", "reference_availability",
                           "reference_availability_status", "reference_availability_reason", "antecedents"})
_ANTECEDENT_KEYS = frozenset({"predicate", "frozen_symbol", "n_observed_unusable", "observed_unusable_reasons",
                              "n_comparable", "k_agree", "agreement", "wilson_lb", "wilson_ub",
                              "flag_agreement_below_0_70", "flag_wilson_lb_below_0_50", "status", "reason"})
_ORACLE_KEYS = frozenset({"status", "reason", "n_decided", "n_observed_reference"})


def _serialized(value: float | None, serializer: str) -> float | None:
    return value if value is None or serializer == "raw" else _plain(value)


def _require_support(ok: bool, where: str, message: str) -> None:
    if not ok:
        raise SemanticSupportError(f"{where}: {message}")


def _same_value(got: Any, want: float | None) -> bool:
    """Exact equality with the serialized recomputation: ``None`` for ``None``, else a float (never a Boolean)."""

    if want is None:
        return got is None
    return isinstance(got, float) and got == want


def _expected_predicates(predicates: Any) -> list[dict[str, Any]]:
    """The rule's explicit canonical structured predicates (``Predicate.to_dict()``), unique by name."""

    if not isinstance(predicates, (list, tuple)) or not all(isinstance(d, Mapping) for d in predicates):
        raise SemanticSupportError("the expected predicates are a list of Predicate.to_dict() records")
    out = []
    for d in predicates:
        try:
            canonical = Predicate.from_dict(d).to_dict()
        except (KeyError, TypeError, ValueError) as exc:
            raise SemanticSupportError(f"an expected predicate is malformed: {dict(d)}") from exc
        if canonical != dict(d):
            raise SemanticSupportError(f"an expected predicate is not canonical: {dict(d)}")
        if (not isinstance(canonical["feature"], str)
                or any(canonical[key] is not None and not isinstance(canonical[key], str)
                       for key in ("display_name", "display_unit"))):
            raise SemanticSupportError("an expected predicate feature and display binding must be strings")
        out.append(canonical)
    if len({d["name"] for d in out}) != len(out):
        raise SemanticSupportError("the expected predicates repeat a name")
    return out


def check_semantic_support(entry: Any, *, predicates: Any, matched: Any, context: str,
                           serializer: str = "raw") -> None:
    """Structure and arithmetic of one rule's recorded ``semantic_support_by_feature`` (pure; no file, data or
    frozen-record read). ``predicates`` are the rule's explicit canonical structured predicates (never parsed from
    prose), ``matched`` its certification count and ``context`` one of :data:`SUPPORT_CONTEXTS` (``out_of_scope``: the
    field must be absent, ``None``). Ratios, intervals and flags are recomputed from the integer counts; values must
    equal the recomputation as written by ``serializer`` (``raw`` or ``plain``) and flags are exact Booleans of the
    unrounded recomputation. This does **not** bind frozen symbols (:func:`check_semantic_support_binding`) and does
    not authenticate data, a population or a freeze marker. Refusals are :class:`SemanticSupportError`."""

    from cxr_audit.stageio.contract import OBSERVED, STATES

    _require_support(context in SUPPORT_CONTEXTS, "context", f"{context!r} is not one of {SUPPORT_CONTEXTS}")
    _require_support(serializer in SUPPORT_SERIALIZERS, "serializer", f"{serializer!r} not in {SUPPORT_SERIALIZERS}")
    if context == "out_of_scope":
        _require_support(entry is None, "semantic_support", "present outside the diagnostic's scope")
        return
    _require_support(isinstance(entry, Mapping), "semantic_support", "missing or not an object")
    _require_support(_is_count(matched), "matched", f"{matched!r} is not a nonnegative integer")
    expected = _expected_predicates(predicates)
    if context == "default":
        _require_support(not expected and dict(entry) == {}, "semantic_support", "the default rule carries {}")
        return
    _require_support(bool(expected), "predicates", "a non-default rule has antecedents")
    features = sorted({d["feature"] for d in expected})
    _require_support(all(isinstance(k, str) for k in entry) and sorted(entry) == features, "semantic_support",
                     f"features {list(entry)} are not {features}")
    for feature in features:
        f, where = entry[feature], f"semantic_support/{feature}"
        _require_support(isinstance(f, Mapping), where, "not an object")
        if context == "oracle":
            _require_support(set(f) == _ORACLE_KEYS, where, f"oracle keys {list(f)}")
            _require_support(f["status"] == "NOT_APPLICABLE" and f["reason"] == ANTECEDENTS_ARE_THE_REFERENCE,
                             where, "an oracle feature is NOT_APPLICABLE (ANTECEDENTS_ARE_THE_REFERENCE)")
            _require_support(_is_count(f["n_decided"]) and f["n_decided"] == matched, where, "n_decided != matched")
            _require_support(_is_count(f["n_observed_reference"]) and f["n_observed_reference"] <= f["n_decided"],
                             where, "n_observed_reference is not a count within n_decided")
            continue
        _require_support(set(f) == _FEATURE_KEYS, where, f"keys {list(f)}")
        kind = f["reference_kind"]
        _require_support(all(isinstance(f[k], str) for k in ("reference_kind", "record_kind", "dtype", "unit"))
                         and ((kind == "native_boolean" and f["record_kind"] == "bool" and f["dtype"] == "bool")
                              or (kind == "frozen_bins_identity"
                                  and _numeric_kind_bound(f["record_kind"], f["dtype"], f["unit"]))),
                         where, "reference kind, record kind, dtype and unit are inconsistent")
        counts = ("n_decided", "n_reference_not_observed", "n_observed_reference")
        _require_support(all(_is_count(f[k]) for k in counts), where, "counts are not nonnegative integers")
        n_decided, n_obs = f["n_decided"], f["n_observed_reference"]
        _require_support(n_decided == matched, where, f"n_decided {n_decided} != matched {matched}")
        missing = f["reference_states_not_observed"]
        _require_support(isinstance(missing, Mapping) and all(
            isinstance(s, str) and s in STATES and s != OBSERVED and _is_count(n) and n > 0
            for s, n in missing.items()),
            where, "reference_states_not_observed holds unknown states or non-positive counts")
        _require_support(n_decided == f["n_reference_not_observed"] + n_obs
                         and f["n_reference_not_observed"] == sum(missing.values()), where, "counts are not conserved")
        if n_decided:
            ok = (_same_value(f["reference_availability"], _serialized(n_obs / n_decided, serializer))
                  and (f["reference_availability_status"], f["reference_availability_reason"]) == ("OK", ""))
        else:
            ok = (f["reference_availability"] is None
                  and (f["reference_availability_status"], f["reference_availability_reason"])
                  == ("NE", "EMPTY_DENOMINATOR"))
        _require_support(ok, where, "availability disagrees with its counts")
        own = [d for d in expected if d["feature"] == feature]
        ants = f["antecedents"]
        _require_support(isinstance(ants, Mapping) and all(isinstance(k, str) for k in ants)
                         and sorted(ants) == sorted(d["name"] for d in own), where,
                         "antecedent keys are not the rule's predicate names on this feature")
        for d in own:
            a, aw = ants[d["name"]], f"{where}/{d['name']}"
            _require_support(isinstance(a, Mapping) and set(a) == _ANTECEDENT_KEYS, aw, "keys")
            _require_support(dict(a["predicate"]) == d if isinstance(a["predicate"], Mapping) else False, aw,
                             "the predicate is not the rule's exact structured predicate")
            sym = a["frozen_symbol"]
            if kind == "native_boolean":
                ok = (d["op"] == "==" and d["value"] in (*NATIVE_BOOLEAN.values(), "uncertain")
                      and d["integer"] is False and d["named_level"] is None
                      and isinstance(sym, Mapping) and dict(sym) == {"level": d["value"]})
            else:
                cuts = sym.get("snapped_cuts") if isinstance(sym, Mapping) else None
                b = sym.get("bin") if isinstance(sym, Mapping) else None
                ok = (isinstance(sym, Mapping) and set(sym) == {"bin", "lower_open", "upper_closed", "snapped_cuts"}
                      and isinstance(cuts, list) and all(_is_real(c) and math.isfinite(c) for c in cuts)
                      and all(hi > lo for lo, hi in itertools.pairwise(cuts)) and _is_count(b)
                      and b <= len(cuts) and sym["lower_open"] == (cuts[b - 1] if b > 0 else None)
                      and sym["upper_closed"] == (cuts[b] if b < len(cuts) else None))
            _require_support(ok, aw, "the frozen symbol is malformed")
            reasons = a["observed_unusable_reasons"]
            _require_support(_is_count(a["n_observed_unusable"]) and isinstance(reasons, Mapping)
                             and set(reasons) <= set(OBSERVED_UNUSABLE_REASONS)
                             and all(_is_count(n) for n in reasons.values())
                             and a["n_observed_unusable"] == sum(reasons.values()), aw, "unusable counts and reasons")
            n, k = a["n_comparable"], a["k_agree"]
            _require_support(_is_count(n) and _is_count(k) and n == n_obs - a["n_observed_unusable"] and k <= n, aw,
                             "comparable and agreeing counts are not conserved")
            if n:
                agreement, (lb, ub) = k / n, wilson_interval(k, n)
                below_70, below_50 = support_flags(agreement, lb)
                ok = (_same_value(a["agreement"], _serialized(agreement, serializer))
                      and _same_value(a["wilson_lb"], _serialized(lb, serializer))
                      and _same_value(a["wilson_ub"], _serialized(ub, serializer))
                      and a["flag_agreement_below_0_70"] is below_70 and a["flag_wilson_lb_below_0_50"] is below_50
                      and (a["status"], a["reason"]) == ("OK", ""))
            else:
                ok = (all(a[x] is None for x in ("agreement", "wilson_lb", "wilson_ub", "flag_agreement_below_0_70",
                                                  "flag_wilson_lb_below_0_50"))
                      and (a["status"], a["reason"]) == ("NE", "NO_COMPARABLE_REFERENCE" if n_decided
                                                         else "EMPTY_DENOMINATOR"))
            _require_support(ok, aw, "agreement, interval, flags or status disagree with the recomputation")


def check_semantic_support_binding(entry: Any, *, predicates: Any, matched: Any, cut_records: Mapping[str, Any],
                                   feature_specs: Mapping[str, Any], serializer: str = "raw") -> None:
    """:func:`check_semantic_support` for a non-default, non-oracle rule, then the frozen binding of every feature
    and antecedent against ``cut_records`` and ``feature_specs``: reference kind, record kind, dtype, unit and the
    frozen symbol must equal :func:`reference_kind` and :func:`frozen_symbol` of those records. Pure: the caller must
    supply FROZEN_RULES-authenticated cut records and the registry binding; this check authenticates neither them nor
    any data or freeze marker. Refusals are :class:`SemanticSupportError` / :class:`UnsupportedReferenceError`."""

    check_semantic_support(entry, predicates=predicates, matched=matched, context="rule", serializer=serializer)
    for feature, f in entry.items():
        where = f"semantic_support/{feature}"
        _require_support(feature in cut_records and feature in feature_specs, where, "no frozen cut record or binding")
        record, spec = cut_records[feature], feature_specs[feature]
        kind = reference_kind(record, spec)
        _require_support((f["reference_kind"], f["record_kind"], f["dtype"], f["unit"])
                         == (kind, record["kind"], spec["dtype"], spec["unit"]), where,
                         "reference kind, record kind, dtype or unit differ from the frozen binding")
        for name, a in f["antecedents"].items():
            want = frozen_symbol(Predicate.from_dict(a["predicate"]), record, kind)
            _require_support(dict(a["frozen_symbol"]) == (_plain(want) if serializer == "plain" else want),
                             f"{where}/{name}", "the frozen symbol differs from the frozen cut record")


# ----------------------------------------------------------------------------- rendering


def render_json(rulebook: Rulebook) -> str:
    """Canonical ``rulebook.json``: sorted keys, 2-space indent, LF, no NaN, floats rounded to 6 decimals."""

    return json.dumps(rulebook.to_dict(), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _fmt(x: Any) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _support_lines(by_feature: Mapping[str, Any]) -> list[str]:
    """``rulebook.md`` lines of a recorded §11.8 diagnostic: display only (3-decimal :func:`_fmt`), with typed NE,
    default and oracle statuses printed as statuses; nothing is recomputed."""

    head = "- Semantic support (diagnostic)"
    if not by_feature:
        return [f"{head}: no antecedents (default rule)"]
    out = []
    for feature in sorted(by_feature):
        f = by_feature[feature]
        if f.get("status") == "NOT_APPLICABLE":
            out.append(f"{head}, {feature}: {f['status']} ({f['reason']}); decided {f['n_decided']}, observed "
                       f"reference {f['n_observed_reference']}")
            continue
        avail = (_fmt(f["reference_availability"]) if f["reference_availability_status"] == "OK"
                 else f"{f['reference_availability_status']} ({f['reference_availability_reason']})")
        for name in sorted(f["antecedents"]):
            a = f["antecedents"][name]
            if a["status"] == "OK":
                yes = {True: "yes", False: "no"}
                result = (f"agreement {a['k_agree']}/{a['n_comparable']} = {_fmt(a['agreement'])}, Wilson 95% "
                          f"{_fmt(a['wilson_lb'])}-{_fmt(a['wilson_ub'])}, agreement below 0.70: "
                          f"{yes[a['flag_agreement_below_0_70']]}, Wilson lower bound below 0.50: "
                          f"{yes[a['flag_wilson_lb_below_0_50']]}")
            else:
                result = f"agreement {a['status']} ({a['reason']})"
            out.append(f"{head}, {name}: observed reference {f['n_observed_reference']} of {f['n_decided']} decided "
                       f"(availability {avail}); {result}")
    return out


def render_markdown(rulebook: Rulebook) -> str:
    """``rulebook.md``: an English sentence and the formal Boolean form of every rule, with tier and level."""

    d = rulebook.to_dict()
    lines = [f"# Production rulebook: {rulebook.head} ({rulebook.consequent_kind})", ""]
    meta = ", ".join(f"{k} {v}" for k, v in sorted(rulebook.metadata.items()))
    if meta:
        lines += [f"Context: {meta}.", ""]
    lines += [(f"Ordered decision list of {d['n_rules']} rules plus the default rule; the first rule that fires "
               f"decides. Discovery rows: {rulebook.n_discovery_rows}."), ""]
    if rulebook.class_coverage_replacement:
        lines += ["The class-coverage guarantee replaced the last rule added with the best positive candidate.", ""]
    for rule in d["rules"]:
        cert = rule["certification"]
        tier = cert["tier"] if cert else "not certified yet"
        title = "Default rule" if rule["is_default"] else f"Rule {rule['index'] + 1}"
        level = f", ladder {rule['level']}" if rule["level"] else ""
        disc = rule["discovery"]
        lines += [f"## {title} ({tier}{level})", "", rule["sentence"], "", f"Formal: `{rule['formal']}`", "",
                  (f"- Discovery: matched {disc['matched']}, precision {_fmt(disc['precision'])}, Wilson 95% "
                   f"{_fmt(disc['wilson_lb'])}-{_fmt(disc['wilson_ub'])}")]
        if cert:
            lines.append(f"- Validation (pooled): matched {cert['matched']}, precision {_fmt(cert['precision'])}, "
                         f"Wilson 95% {_fmt(cert['wilson_lb'])}-{_fmt(cert['wilson_ub'])}")
            if "semantic_support_by_feature" in cert:            # only when recorded: older output is unchanged
                lines += _support_lines(cert["semantic_support_by_feature"])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def render_latex(rulebook: Rulebook) -> str:
    stub("S20", "§16 Expected tables, figures, supplementary artifacts (rulebook LaTeX table, D39)")


def render_card(rulebook: Rulebook) -> str:
    stub("S20", "§16 Expected tables, figures, supplementary artifacts (one-page rulebook card, D39)")


# ----------------------------------------------------------------------------- rule-set stability and cross-validation


def _value_interval(p: Predicate) -> tuple[float, float]:
    """The value set of a numeric predicate as a right-closed interval ``(lo, hi]`` (integer counts at half-integer
    cuts, so ``>= k`` is ``(k - 0.5, inf)`` and ``<= k`` is ``(-inf, k + 0.5]``)."""

    if p.op == "<=":
        return -math.inf, float(p.value) + (0.5 if p.integer else 0.0)
    if p.op == ">":
        return float(p.value), math.inf
    if p.op == ">=":
        return float(p.value) - 0.5, math.inf
    lo, hi = p.value  # type: ignore[misc]
    return float(lo), float(hi)


def predicates_overlap(a: Predicate, b: Predicate) -> bool:
    """Same feature and overlapping value sets (a named state overlaps only the same state)."""

    if a.feature != b.feature:
        return False
    if a.op == "==" or b.op == "==":
        return a.op == b.op and a.value == b.value
    (l1, h1), (l2, h2) = _value_interval(a), _value_interval(b)
    return max(l1, l2) < min(h1, h2)


def relaxed_match(a: Rule, b: Rule) -> bool:
    """The 3.0.0 relaxed rule identity (§11.7): the same consequent and overlapping antecedent intervals, read as the
    same antecedent features with an overlapping value set on each (two default rules match on their consequent)."""

    if a.consequent != b.consequent or a.is_default != b.is_default or a.features != b.features:
        return False
    if len(a.features) != a.n_conditions or len(b.features) != b.n_conditions:
        return a.key == b.key                 # a feature used twice in one rule: exact identity only
    other = {p.feature: p for p in b.predicates}
    return all(predicates_overlap(p, other[p.feature]) for p in a.predicates)


def _max_matching(a: Sequence[Rule], b: Sequence[Rule]) -> int:
    """Size of a maximum one-to-one relaxed matching between two rule sets (augmenting paths; at most 12 rules)."""

    adjacent = [[j for j, s in enumerate(b) if relaxed_match(r, s)] for r in a]
    owner = [-1] * len(b)

    def augment(i: int, seen: set[int]) -> bool:
        for j in adjacent[i]:
            if j not in seen:
                seen.add(j)
                if owner[j] < 0 or augment(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return sum(augment(i, set()) for i in range(len(a)))


def rule_set_jaccard(a: Rulebook | Sequence[Rule], b: Rulebook | Sequence[Rule], *, relaxed: bool = False) -> float:
    """Jaccard similarity of the non-default rules of two rulebooks: exact identity (same snapped antecedent set and
    consequent) or the relaxed match, counted as a maximum one-to-one matching ``m`` so ``J = m / (|a| + |b| - m)``.
    ``NaN`` when both lists hold only the default rule (no rule to compare)."""

    ra = [r for r in (a.rules if isinstance(a, Rulebook) else a) if not r.is_default]
    rb = [r for r in (b.rules if isinstance(b, Rulebook) else b) if not r.is_default]
    if not ra and not rb:
        return float("nan")
    m = _max_matching(ra, rb) if relaxed else len({r.key for r in ra} & {r.key for r in rb})
    return m / (len(ra) + len(rb) - m)


def _mean_jaccard(pairs: Sequence[tuple[Rulebook, Rulebook]]) -> dict[str, Any]:
    out: dict[str, Any] = {"pairs": len(pairs)}
    for kind in ("exact", "relaxed"):
        values = [rule_set_jaccard(x, y, relaxed=kind == "relaxed") for x, y in pairs]
        finite = [v for v in values if math.isfinite(v)]
        out[kind] = float(np.mean(finite)) if finite else None
        out[f"{kind}_values"] = [v if math.isfinite(v) else None for v in values]
    out["undefined_pairs"] = sum(v is None for v in out["exact_values"])
    return out


def _agreement(o: np.ndarray, y: np.ndarray, sel: np.ndarray, n: int) -> dict[str, Any]:
    from cxr_audit.eval.estimands import balanced_fidelity

    cases = int(sel.sum())
    return {"cases": cases, "coverage": cases / n if n else None,
            "fidelity": float(np.mean(o[sel] == y[sel])) if cases else None,
            "balanced_fidelity": balanced_fidelity(o[sel], y[sel]) if cases else None}


def cross_validated_certification(final: Rulebook, fold_rulebooks: Mapping[int, Rulebook],
                                  held_out: Mapping[int, pd.DataFrame],
                                  y_held: Mapping[int, Sequence[int] | np.ndarray]) -> dict[str, Any]:
    """Score the five fold rulebooks of §11.7 on their held-out folds (pooled; first-fire counting).

    ``fold_rulebooks[j]`` was learned by refitting the whole symbolic chain on the discovery anchors outside outer
    fold ``j`` (:func:`cxr_audit.semtra.discovery.cross_validate`); ``held_out[j]`` holds fold ``j``'s anchors decoded
    with that refit's own cut-points and ``y_held[j]`` their consequent (``d^cf``, or the label of a companion).
    Reported: fidelity and balanced fidelity (E30) pooled over the folds; cases, coverage, fidelity and balanced
    fidelity by the ladder level of the deciding rule and the default (the ``per tier`` grouping of ``rules.yaml``;
    validation tiers do not exist before ``FROZEN_RULES.json``); for every rule of the final rulebook its recurrence
    (fold rulebooks holding an identical rule) and its pooled held-out matched count, precision and Wilson 95 %
    interval over those folds (``NE`` if it recurs in none); and rule-set stability as the mean exact and relaxed
    Jaccard similarity over the fold pairs and of each fold rulebook with the final one.
    """

    folds = sorted(fold_rulebooks)
    if set(held_out) != set(folds) or set(y_held) != set(folds):
        raise ValueError("one held-out frame and consequent vector per fold rulebook")
    index = {rule.key: i for i, rule in enumerate(final.rules)}
    recur = [{"folds": [], "matched": 0, "correct": 0} for _ in final.rules]
    parts, per_fold = [], []
    for j in folds:
        rb, data, y = fold_rulebooks[j], held_out[j], np.asarray(y_held[j]).astype(int)
        if len(data) != y.size:
            raise ValueError(f"fold {j}: the held-out frame and its consequents differ in length")
        fired = first_fire(rb, data)
        o = np.array([rb.rules[i].consequent for i in fired], dtype=int)
        group = np.array(["default" if rb.rules[i].is_default else str(rb.rules[i].level) for i in fired],
                         dtype=object)
        for i, rule in enumerate(rb.rules):
            k = index.get(rule.key)
            if k is not None:
                hit = fired == i
                recur[k]["folds"].append(int(j))
                recur[k]["matched"] += int(hit.sum())
                recur[k]["correct"] += int((y[hit] == rule.consequent).sum())
        parts.append((o, y, group))
        per_fold.append({"fold": int(j), "n_held_out": int(y.size), "n_rules": len(rb.rules) - 1,
                         "fidelity": float(np.mean(o == y)) if y.size else None,
                         "rules": [{"names": list(r.names), "consequent": r.consequent, "level": r.level,
                                    "is_default": r.is_default} for r in rb.rules]})
    o = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, dtype=int)
    y = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, dtype=int)
    group = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, dtype=object)
    n = int(y.size)
    overall = _agreement(o, y, np.ones(n, dtype=bool), n)
    levels = [name for name, _, _ in final.policy.ladder] + ["default"]
    rules = []
    for i, rule in enumerate(final.rules):
        rec = recur[i]
        entry: dict[str, Any] = {"index": i, "names": list(rule.names), "consequent": rule.consequent,
                                 "level": rule.level, "is_default": rule.is_default,
                                 "recurrence": len(rec["folds"]), "folds": rec["folds"]}
        if rec["folds"]:
            lb, ub = wilson_interval(rec["correct"], rec["matched"])
            entry.update({"status": "OK", "matched": rec["matched"], "correct": rec["correct"],
                          "precision": rec["correct"] / rec["matched"] if rec["matched"] else None,
                          "wilson_lb": lb, "wilson_ub": ub})
        else:
            entry.update({"status": "NE", "reason": "recurs_in_no_fold_rulebook", "matched": None, "correct": None,
                          "precision": None, "wilson_lb": None, "wilson_ub": None})
        rules.append(entry)
    books = [fold_rulebooks[j] for j in folds]
    return {"status": "OK" if n else "NE", "reason": "" if n else "no_held_out_anchor",
            "counting": "first_fire_decision_list", "n_folds": len(folds), "n_held_out": n,
            "fidelity": overall["fidelity"], "balanced_fidelity": overall["balanced_fidelity"],
            "by_ladder_level": {lv: _agreement(o, y, group == lv, n) for lv in levels},
            "rules": rules, "folds": per_fold,
            "stability": {"pairwise_folds": _mean_jaccard([(books[a], books[b]) for a in range(len(books))
                                                            for b in range(a + 1, len(books))]),
                          "folds_vs_final": _mean_jaccard([(rb, final) for rb in books]),
                          "relaxed_match": "same_consequent_same_features_overlapping_value_sets",
                          "seeds": {"status": "SEPARATE_ARTIFACT", "artifact": "seed_stability.json",
                                    "reason": "compared after every stability seed's S14 (rule-discovery "
                                              "--seed-stability)"}}}
