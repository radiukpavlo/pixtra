"""Route and reason-code accounting (SPECIFICATION.md 4.0.0 §11.9 "Inference routes, near-miss matching and reason
codes"; ``registry/reason_codes.yaml``; §12.3 leakage firewall).

From v4 (ADR-0004 decision 18, D36) a production rulebook routes every case with a valid A to the tier of the first
rule it fires (:func:`cxr_audit.semtra.production_rules.route_case`): ``certified``, ``provisional``, ``uncertified``
or ``default``; these four routes partition the valid-A cases and ``QC_ABSTAIN`` (no valid A) stays outside the
rulebook denominators. The v3 reason codes are kept for accounting (a default-route case counts as "no certified rule
evidence", whatever the default rule's own tier). What is implemented here:

* :func:`account_case` / :func:`account_frame` / :func:`account_counts`: v4 accounting on top of ``route_case`` (the
  route is never changed): reason codes explaining why no earlier rule fired, near-miss lists (E16) for default-route
  cases, the conflict-encounter diagnostic ``CE`` and the per-object ``FEATURE_UNSTABLE`` flag.
* :func:`route` / :func:`route_counts`: the v3 router of ``registry/reason_codes.yaml`` (exact accept, conflict,
  soft, no match, empty rulebook, QC) for unordered v3 rule records, with soft matching from
  ``configs/rule_policy.yaml`` ``soft_match`` (:class:`SoftMatchPolicy`).
* :func:`run_bundle`: routes of a frozen bundle with true or sentinel references. Inference reads the bundle through
  a view that raises :class:`cxr_audit.data.splits.LeakageError` on any sealed key, so substituting the references
  cannot change a route.

Implementation readings (to confirm):

1. "Every case carries the codes that explain why no earlier rule fired": for every case (default route or not) an
   earlier rule counts as blocked by an unavailable symbol when all its available antecedents hold and at least one
   is unavailable (it would otherwise have fired); such a rule adds ``MATCH_MISSING_REQUIRED_SYMBOL`` and the
   feature-scope code (``FEATURE_DOMAIN_BLOCKED`` or ``FEATURE_TARGET_INELIGIBLE``) supplied for each unavailable
   antecedent. ``MATCH_SOFT_ONLY`` / ``MATCH_NONE`` are added for default-route cases only.
2. Near misses rank by similarity, then the rule's discovery support (``matched`` of its decision-list discovery
   record), then the canonical rule key standing in for the content-derived ``rule_id`` (which needs cell and head).
   The v4 accounting admits a near miss when every antecedent but one is satisfied (``L_r >= 2``; :data:`V4_SOFT`),
   the reading proposed for A7 (record §4.1; D55) and labelled ``PENDING_A7`` until the PI approves it: E16's 3.0.0
   floor of 0.75 cannot be reached under the three-condition cap of D39. The v3 router keeps the 0.75 floor.
3. ``FEATURE_UNSTABLE`` is recorded when an ``UNSTABLE_ESTIMATE`` feature of the object is an antecedent feature of
   any rule of the rulebook; it never changes availability or the route (§11.2, Two state systems).
4. A symbol is unavailable when its value is missing, ``None``, NaN, ``"?"`` or (numeric predicates) non-numeric.
5. v3 soft-candidate ranking uses the rule's ``training_antecedent_n_patients`` (falling back to ``joint_n``) as the
   discovery support.
6. ``run_bundle`` defines the synthetic frozen-bundle contract (``A``, ``T`` as a weight matrix or ``MaskedRidge`` with
   optional intercept ``c``, ``features``, optional snapped ``boolean_thresholds`` and ``qc_ok``, a certified
   ``rulebook`` object or canonical dict, and the sealed ``references``) until
   ``cxr_audit.provenance.synthetic_frozen_bundle`` (S17, still a stub) fixes the real layout.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cxr_audit.data.splits import LeakageError
from cxr_audit.semtra.production_rules import (
    ROUTES as V4_ROUTES,
)
from cxr_audit.semtra.production_rules import (
    Predicate,
    Rule,
    Rulebook,
    RulePolicy,
    route_case,
)
from cxr_audit.semtra.roughsets import canonical_key
from cxr_audit.semtra.wedd import boolean_states
from cxr_audit.transition.ridge import MaskedRidge, predict

QC_ABSTAIN = "QC_ABSTAIN"
V3_ROUTES = ("QC_ABSTAIN", "EMPTY_RULEBOOK_ABSTAIN", "EXACT_ACCEPT", "CONFLICT_ABSTAIN", "SOFT_ABSTAIN",
             "NO_MATCH_ABSTAIN")
REASON_CODES = ("INPUT_DECODE_FAILURE", "INPUT_INVALID_VIEW", "INPUT_QC_BLOCKED", "RULEBOOK_EMPTY", "CLASS_INELIGIBLE",
                "FEATURE_TARGET_INELIGIBLE", "FEATURE_DOMAIN_BLOCKED", "FEATURE_UNSTABLE",
                "MATCH_MISSING_REQUIRED_SYMBOL", "MATCH_CONFLICTING_CONSEQUENTS", "MATCH_SOFT_ONLY", "MATCH_NONE",
                "EXCLUDED_UPSTREAM")
INPUT_CODES = ("INPUT_DECODE_FAILURE", "INPUT_INVALID_VIEW", "INPUT_QC_BLOCKED")
BLOCKING_FEATURE_CODES = ("FEATURE_DOMAIN_BLOCKED", "FEATURE_TARGET_INELIGIBLE")
SEALED_KEYS = frozenset({"references"})
REFERENCE_MODES = ("true", "sentinel")
SENTINEL_TEXT = "SEALED_SENTINEL"


NEAR_MISS_RULES = ("e16_literal", "all_but_one")
NEAR_MISS_RANKING = ("similarity", "discovery_support", "rule_id")
PENDING_A7 = "PENDING_A7"


@dataclass(frozen=True)
class SoftMatchPolicy:
    """Near-miss (soft) matching, E16.

    ``rule="e16_literal"`` with the defaults equals ``configs/rule_policy.yaml`` ``soft_match`` (3.0.0: ``L_r >= 2``,
    similarity >= ``min_similarity`` and at most one mismatching or unavailable antecedent). ``rule="all_but_one"`` is
    the v4 reading proposed for A7 (D55): ``L_r >= 2`` and exactly one mismatching or unavailable antecedent, so the
    similarity is (L_r - 1)/L_r and ``min_similarity`` is not used.
    """

    min_antecedents: int = 2
    min_similarity: float = 0.75
    max_mismatch_or_unavailable: int = 1
    max_candidates: int = 5
    rule: str = "e16_literal"

    def __post_init__(self) -> None:
        if self.rule not in NEAR_MISS_RULES:
            raise ValueError(f"near-miss rule {self.rule!r} not in {NEAR_MISS_RULES}")
        if self.rule == "all_but_one" and self.max_mismatch_or_unavailable != 1:
            raise ValueError("the all-but-one near miss allows exactly one mismatching or unavailable antecedent")

    @property
    def label(self) -> str:
        """The rule as recorded with each accounted case; the A7 proposal carries ``PENDING_A7``."""

        return f"{self.rule} ({PENDING_A7})" if self.rule == "all_but_one" else self.rule

    def admits(self, length: int, n_hold: int) -> bool:
        """Whether a non-firing rule with ``length`` antecedents, ``n_hold`` of them satisfied, is a near miss."""

        if length < max(self.min_antecedents, 1):
            return False
        if self.rule == "all_but_one":
            return length - n_hold == 1
        return length - n_hold <= self.max_mismatch_or_unavailable and n_hold / length >= self.min_similarity

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> SoftMatchPolicy:
        """The proposed v4 ``near_miss`` block of ``configs/v4/rules.yaml`` (A7 record §4.1), or the 3.0.0
        ``soft_match`` block of ``configs/rule_policy.yaml``."""

        if "near_miss" in cfg:
            near = cfg["near_miss"]
            if near.get("changes_decision_or_route", False):
                raise ValueError("a near miss never changes the decision or the route (SPECIFICATION.md §11.9)")
            if near.get("satisfied") != "all_but_one":
                raise ValueError(f"unknown near-miss rule {near.get('satisfied')!r}")
            if tuple(near.get("ranking", NEAR_MISS_RANKING)) != NEAR_MISS_RANKING:
                raise ValueError(f"near misses rank by {NEAR_MISS_RANKING}")
            return cls(min_antecedents=int(near["min_antecedents"]), max_candidates=int(near["max_listed"]),
                       rule="all_but_one")
        soft = cfg["soft_match"]
        if soft.get("emits_label", False):
            raise ValueError("a soft match never emits a label (SPECIFICATION.md §11.9)")
        return cls(min_antecedents=int(soft["min_antecedents"]), min_similarity=float(soft["min_similarity"]),
                   max_mismatch_or_unavailable=int(soft["max_mismatch_or_unavailable"]),
                   max_candidates=int(soft["max_candidates"]))


DEFAULT_SOFT = SoftMatchPolicy()                      # 3.0.0 E16 as written; the v3 router
V4_SOFT = SoftMatchPolicy(rule="all_but_one")         # v4 accounting, proposed for A7 (PENDING_A7)


def _unavailable(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value == "?"
    return isinstance(value, (float, np.floating)) and math.isnan(value)


def _check_code(code: str, allowed: Sequence[str], what: str) -> str:
    if code not in allowed:
        raise ValueError(f"{what}: {code!r} is not one of {allowed}")
    return code


# ----------------------------------------------------------------------------- v3 router (registry routes)


@dataclass(frozen=True)
class RouteResult:
    """v3 route of one case; ``consequent`` is set only for ``EXACT_ACCEPT``."""

    route: str
    consequent: int | None
    reason_codes: tuple[str, ...]
    fired_rule_ids: tuple[str, ...] = ()
    candidates: tuple[Mapping[str, Any], ...] = ()
    conflict_encounter: bool = False


def route(case: Mapping[str, Any], rules: Sequence[Mapping[str, Any]], *, policy: SoftMatchPolicy = DEFAULT_SOFT,
          qc_reason: str | None = None, empty_code: str = "RULEBOOK_EMPTY",
          unavailable_reasons: Mapping[str, str] | None = None) -> RouteResult:
    """v3 route of one case (exact accept, conflict, soft, no match, empty rulebook) with reason codes.

    ``rules`` are v3 records with ``antecedents`` (feature -> required symbol), ``consequent``, ``rule_id`` and
    ``eligibility`` (records without it count as eligible). A conflict or a soft match never emits a label.
    """

    if qc_reason is not None:
        return RouteResult(QC_ABSTAIN, None, (_check_code(qc_reason, INPUT_CODES, "qc_reason"),))
    eligible = [r for r in rules if r.get("eligibility", "ELIGIBLE") == "ELIGIBLE"]
    if not eligible:
        return RouteResult("EMPTY_RULEBOOK_ABSTAIN", None,
                           (_check_code(empty_code, ("RULEBOOK_EMPTY", "CLASS_INELIGIBLE"), "empty_code"),))
    rows = []
    for r in eligible:
        ante = dict(r["antecedents"])
        if not ante:
            raise ValueError(f"rule {r.get('rule_id')!r} has no antecedent")
        status = {f: ("unavailable" if _unavailable(case.get(f)) else "holds" if case.get(f) == v else "fails")
                  for f, v in ante.items()}
        rows.append((r, ante, status, sum(s == "holds" for s in status.values()),
                     sum(s == "unavailable" for s in status.values())))
    exact = [(r, a) for r, a, _, n_eq, _ in rows if n_eq == len(a)]
    consequents = sorted({int(r["consequent"]) for r, _ in exact})
    fired = tuple(str(r.get("rule_id", "")) for r, _ in exact)
    if len(consequents) == 1:
        return RouteResult("EXACT_ACCEPT", consequents[0], (), fired)
    if len(consequents) > 1:
        return RouteResult("CONFLICT_ABSTAIN", None, ("MATCH_CONFLICTING_CONSEQUENTS",), fired, (), True)
    soft = []
    for r, ante, status, n_eq, _ in rows:
        length = len(ante)
        if not policy.admits(length, n_eq):
            continue
        support = int(r.get("training_antecedent_n_patients", r.get("joint_n", 0)))
        soft.append({"rule_id": str(r.get("rule_id", "")), "candidate_consequent": int(r["consequent"]),
                     "similarity": n_eq / length, "n_mismatch": length - n_eq, "discovery_support": support,
                     "mismatches": [{"feature": f, "required": ante[f], "observed": case.get(f), "status": s}
                                    for f, s in status.items() if s != "holds"]})
    if soft:
        soft.sort(key=lambda c: (-c["similarity"], -c["discovery_support"], c["rule_id"]))
        return RouteResult("SOFT_ABSTAIN", None, ("MATCH_SOFT_ONLY",), (), tuple(soft[:policy.max_candidates]))
    blocked = [(ante, status) for _, ante, status, n_eq, n_un in rows if n_un >= 1 and n_eq + n_un == len(ante)]
    if not blocked:
        return RouteResult("NO_MATCH_ABSTAIN", None, ("MATCH_NONE",))
    codes = {"MATCH_MISSING_REQUIRED_SYMBOL"}
    reasons = dict(unavailable_reasons or {})
    for _, status in blocked:
        for f, s in status.items():
            if s == "unavailable" and reasons.get(f):
                codes.add(_check_code(reasons[f], (*BLOCKING_FEATURE_CODES, "FEATURE_UNSTABLE"), f))
    return RouteResult("NO_MATCH_ABSTAIN", None, tuple(sorted(codes)))


def route_counts(cases: Sequence[Mapping[str, Any]], rules: Sequence[Mapping[str, Any]],
                 **options: Any) -> dict[str, int]:
    """Count of every v3 route (all six keys; they partition the attempted cases)."""

    counts = dict.fromkeys(V3_ROUTES, 0)
    for case in cases:
        counts[route(case, rules, **options).route] += 1
    return counts


# ----------------------------------------------------------------------------- v4 accounting (production rulebooks)


@dataclass(frozen=True)
class CaseAccount:
    """v4 route of one case (the tier of its first-fired rule, or ``default``) with the accounting fields."""

    route: str                       # certified | provisional | uncertified | default | QC_ABSTAIN
    rule_index: int | None
    tier: str | None
    consequent: int | None
    reason_codes: tuple[str, ...]
    near_misses: tuple[Mapping[str, Any], ...] = ()
    conflict_encounter: bool = False
    unstable_features: tuple[str, ...] = ()
    near_miss_rule: str | None = None       # SoftMatchPolicy.label, for default-route cases

    @property
    def no_certified_rule_evidence(self) -> bool:
        """D36: a default-route case counts as "no certified rule evidence", whatever the default rule's tier."""

        return self.route == "default"

    def to_dict(self) -> dict[str, Any]:
        return {"route": self.route, "rule_index": self.rule_index, "tier": self.tier, "consequent": self.consequent,
                "reason_codes": list(self.reason_codes), "near_misses": [dict(m) for m in self.near_misses],
                "conflict_encounter": self.conflict_encounter, "unstable_features": list(self.unstable_features),
                "near_miss_rule": self.near_miss_rule, "no_certified_rule_evidence": self.no_certified_rule_evidence}


def _status(p: Predicate, case: Mapping[str, Any]) -> str:
    x = case.get(p.feature)
    if _unavailable(x):
        return "unavailable"
    if p.op != "==":
        try:
            v = float(x)
        except (TypeError, ValueError):
            return "unavailable"
        if not math.isfinite(v):
            return "unavailable"
    return "holds" if p.matches(case) else "fails"


def _near_misses(rulebook: Rulebook, statuses: list[list[str]], soft: SoftMatchPolicy) -> tuple[dict[str, Any], ...]:
    out = []
    for i, rule in enumerate(rulebook.rules[:-1]):
        length = rule.n_conditions
        n_hold = statuses[i].count("holds")
        if not soft.admits(length, n_hold):
            continue
        out.append({"rule_index": i, "rule_key": canonical_key(rule), "consequent": rule.consequent,
                    "similarity": n_hold / length, "n_mismatch": length - n_hold,
                    "discovery_support": int(rulebook.discovery[i].get("matched", 0)),
                    "mismatches": [{"feature": p.feature, "predicate": p.name, "status": s}
                                   for p, s in zip(rule.predicates, statuses[i], strict=True) if s != "holds"]})
    out.sort(key=lambda m: (-m["similarity"], -m["discovery_support"], m["rule_key"]))
    return tuple(out[:soft.max_candidates])


def account_case(rulebook: Rulebook, case: Mapping[str, Any], *, qc_reason: str | None = None,
                 unavailable_reasons: Mapping[str, str] | None = None, unstable_features: Iterable[str] = (),
                 soft: SoftMatchPolicy = V4_SOFT) -> CaseAccount:
    """Route of one case by :func:`route_case` plus its reason codes, near misses, ``CE`` flag and unstable flags.

    ``qc_reason`` (an input-scope code) marks a case without a valid A (``QC_ABSTAIN``, outside the four routes);
    ``unavailable_reasons`` maps an unavailable feature to ``FEATURE_DOMAIN_BLOCKED`` or ``FEATURE_TARGET_INELIGIBLE``;
    ``unstable_features`` are the object's ``UNSTABLE_ESTIMATE`` features (§11.4).
    """

    if qc_reason is not None:
        return CaseAccount(QC_ABSTAIN, None, None, None, (_check_code(qc_reason, INPUT_CODES, "qc_reason"),))
    fired = route_case(rulebook, case)
    rules = rulebook.rules
    statuses = [[_status(p, case) for p in r.predicates] for r in rules[:-1]]
    codes: set[str] = set()
    blocked_features: set[str] = set()
    for i in range(min(fired.rule_index, len(rules) - 1)):
        if "unavailable" in statuses[i] and "fails" not in statuses[i]:
            codes.add("MATCH_MISSING_REQUIRED_SYMBOL")
            blocked_features.update(p.feature for p, s in zip(rules[i].predicates, statuses[i], strict=True)
                                    if s == "unavailable")
    reasons = dict(unavailable_reasons or {})
    for feature in sorted(blocked_features):
        if reasons.get(feature):
            codes.add(_check_code(reasons[feature], BLOCKING_FEATURE_CODES, feature))
    conflict = False
    near: tuple[dict[str, Any], ...] = ()
    near_rule = None
    if fired.route == "default":
        near, near_rule = _near_misses(rulebook, statuses, soft), soft.label
        codes.add("MATCH_SOFT_ONLY" if near else "MATCH_NONE")
    else:
        conflict = any(rules[j].consequent != fired.consequent and all(s == "holds" for s in statuses[j])
                       for j in range(fired.rule_index + 1, len(rules) - 1))
        if conflict:
            codes.add("MATCH_CONFLICTING_CONSEQUENTS")
    rule_features = {p.feature for r in rules for p in r.predicates}
    unstable = tuple(sorted(set(unstable_features) & rule_features))
    if unstable:
        codes.add("FEATURE_UNSTABLE")
    return CaseAccount(route=fired.route, rule_index=fired.rule_index, tier=fired.tier, consequent=fired.consequent,
                       reason_codes=tuple(sorted(codes)), near_misses=near, conflict_encounter=conflict,
                       unstable_features=unstable, near_miss_rule=near_rule)


def account_frame(rulebook: Rulebook, data: pd.DataFrame, *, qc_reasons: Sequence[str | None] | None = None,
                  unavailable_reasons: Sequence[Mapping[str, str] | None] | None = None,
                  unstable: Sequence[Iterable[str]] | None = None,
                  soft: SoftMatchPolicy = V4_SOFT) -> list[CaseAccount]:
    """:func:`account_case` for every row of ``data`` (the optional sequences align with the rows)."""

    n = len(data)
    for name, seq in (("qc_reasons", qc_reasons), ("unavailable_reasons", unavailable_reasons),
                      ("unstable", unstable)):
        if seq is not None and len(seq) != n:
            raise ValueError(f"{name} must align with the rows of data")
    out = []
    for i, case in enumerate(data.to_dict("records")):
        out.append(account_case(rulebook, case, qc_reason=qc_reasons[i] if qc_reasons is not None else None,
                                unavailable_reasons=unavailable_reasons[i] if unavailable_reasons is not None else None,
                                unstable_features=unstable[i] if unstable is not None else (), soft=soft))
    return out


def account_counts(accounts: Sequence[CaseAccount]) -> dict[str, Any]:
    """Route counts over the valid-A cases (they partition them), ``QC_ABSTAIN`` apart, and the code tallies."""

    routes = dict.fromkeys(V4_ROUTES, 0)
    unstable_by_route = dict.fromkeys(V4_ROUTES, 0)
    qc = 0
    codes: Counter[str] = Counter()
    conflicts = 0
    for a in accounts:
        codes.update(a.reason_codes)
        if a.route == QC_ABSTAIN:
            qc += 1
            continue
        routes[a.route] += 1
        conflicts += int(a.conflict_encounter)
        unstable_by_route[a.route] += int(bool(a.unstable_features))
    return {"n_attempted": len(accounts), "n_valid_A": sum(routes.values()), "qc_abstain": qc, "routes": routes,
            "no_certified_rule_evidence": routes["default"], "conflict_encounters": conflicts,
            "unstable_by_route": unstable_by_route, "reason_codes": dict(sorted(codes.items()))}


# ----------------------------------------------------------------------------- frozen bundle (no reference read)


class InferenceView(Mapping[str, Any]):
    """Read-only view of a frozen bundle that refuses every sealed key (§12.3)."""

    def __init__(self, bundle: Mapping[str, Any]) -> None:
        self._bundle = bundle

    def __getitem__(self, key: str) -> Any:
        if key in SEALED_KEYS:
            raise LeakageError(f"inference read the sealed bundle entry {key!r} (SPECIFICATION.md §12.3)")
        return self._bundle[key]

    def __iter__(self) -> Iterator[str]:
        return (k for k in self._bundle if k not in SEALED_KEYS)

    def __len__(self) -> int:
        return sum(1 for k in self._bundle if k not in SEALED_KEYS)


def _sentinel(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _sentinel(v) for k, v in value.items()}
    arr = np.asarray(value)
    if arr.dtype.kind in "biuf":
        return np.full(arr.shape, np.nan)
    return np.full(arr.shape, SENTINEL_TEXT, dtype=object)


def rulebook_from_dict(d: Mapping[str, Any]) -> Rulebook:
    """Rebuild a :class:`Rulebook` from its canonical ``rulebook.json`` dict (``Rulebook.to_dict``)."""

    policy = dict(d["policy"])
    policy["ladder"] = tuple((str(a), float(b), int(c)) for a, b, c in policy["ladder"])
    records = list(d["rules"])
    certification = [r.get("certification") for r in records]
    return Rulebook(head=str(d["head"]), consequent_kind=str(d["consequent_kind"]),
                    rules=tuple(Rule.from_dict(r) for r in records),
                    class_labels={int(k): str(v) for k, v in d["class_labels"].items()}, policy=RulePolicy(**policy),
                    discovery=tuple(dict(r["discovery"]) for r in records),
                    n_discovery_rows=int(d["n_discovery_rows"]), exclusions=tuple(d["exclusions"]),
                    class_coverage_replacement=d.get("class_coverage_replacement"),
                    certification=tuple(certification) if all(c is not None for c in certification) else None,
                    metadata=dict(d.get("metadata") or {}))


def _infer(view: Mapping[str, Any]) -> list[dict[str, Any]]:
    book = view["rulebook"]
    rulebook = book if isinstance(book, Rulebook) else rulebook_from_dict(book)
    if rulebook.certification is None:
        raise ValueError("a frozen bundle carries a certified rulebook")
    a = np.asarray(view["A"], dtype=np.float64)
    transition = view["T"]
    if isinstance(transition, MaskedRidge):
        b_hat = predict(transition, a)
    else:
        b_hat = a @ np.asarray(transition, dtype=np.float64) + np.asarray(view.get("c", 0.0), dtype=np.float64)
    features = [str(f) for f in view["features"]]
    if b_hat.ndim != 2 or b_hat.shape[1] != len(features):
        raise ValueError("the transition output must have one column per bundle feature")
    frame = pd.DataFrame(b_hat, columns=features)
    for feature, thresholds in dict(view.get("boolean_thresholds", {})).items():
        frame[feature] = boolean_states(frame[feature].to_numpy(), tuple(thresholds))
    qc_ok = view.get("qc_ok")
    qc_reasons = None if qc_ok is None else [None if ok else "INPUT_QC_BLOCKED" for ok in np.asarray(qc_ok, bool)]
    accounts = account_frame(rulebook, frame, qc_reasons=qc_reasons)
    return [{"index": i, **a_.to_dict()} for i, a_ in enumerate(accounts)]


def run_bundle(bundle: Mapping[str, Any], references: str = "true") -> list[dict[str, Any]]:
    """Routes of a frozen bundle with true or sentinel references (they must be identical).

    With ``references="sentinel"`` every sealed reference value is replaced by a sentinel (NaN, or
    ``SEALED_SENTINEL`` for text) before inference; inference itself reads the bundle only through a view that
    raises :class:`LeakageError` on a sealed key.
    """

    if references not in REFERENCE_MODES:
        raise ValueError(f"references must be one of {REFERENCE_MODES}")
    if not isinstance(bundle, Mapping):
        raise TypeError("a frozen bundle is a mapping (see the module docstring for its keys)")
    source = dict(bundle)
    if references == "sentinel":
        for key in SEALED_KEYS & set(source):
            source[key] = _sentinel(source[key])
    return _infer(InferenceView(source))


__all__ = [
    "BLOCKING_FEATURE_CODES",
    "DEFAULT_SOFT",
    "INPUT_CODES",
    "QC_ABSTAIN",
    "REASON_CODES",
    "SEALED_KEYS",
    "V3_ROUTES",
    "V4_ROUTES",
    "CaseAccount",
    "InferenceView",
    "RouteResult",
    "SoftMatchPolicy",
    "account_case",
    "account_counts",
    "account_frame",
    "route",
    "route_counts",
    "rulebook_from_dict",
    "run_bundle",
]
