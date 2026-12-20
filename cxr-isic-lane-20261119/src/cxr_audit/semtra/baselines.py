"""Baselines on the production rulebook's predicates (SPECIFICATION.md §11.11, D36; ``configs/v4/rules.yaml``
``baselines``).

On the same snapped symbolic predicates, discovery anchors and consequent as the rulebook, three baselines are fitted;
their leaves or rules are tiered by E29 on the pooled validation split with first-fire counts (:func:`certify`), so
certified coverage, fidelity and balanced fidelity on test are reported next to the rulebook on identical rows. A
baseline never replaces a rulebook. Pure numpy/pandas; the stage I/O is in :mod:`cxr_audit.stageio`.

* **CART** (:func:`fit_cart`): Gini impurity on the binary indicators of the predicates (an unavailable value is
  "false"), grown best-first by the largest decrease of the count-weighted Gini impurity to at most ``max_leaves``
  leaves, every child holding at least ``min_samples_leaf`` rows, no pruning. Ties go to the earlier leaf (depth-first
  order, "true" branch first) and then to the earlier predicate in registry order (attribute order, then the state
  order within it). Each leaf is a rule over its path, whose literals may be negated (so a CART leaf is not a legible
  production rule); its consequent is the leaf's majority class (ties: negative).
* **1R** (:func:`fit_one_r`): per attribute, one rule per state (its predicates, which are mutually exclusive) and a
  final ``unavailable`` rule for the rows no state matches, each predicting the majority class of its discovery rows
  (ties: negative; a state without discovery rows predicts the overall majority). The attribute with the highest
  discovery accuracy wins (ties: registry order). ``NE`` when no attribute is usable.
* **Majority class** (:func:`fit_majority`): one rule predicting the majority class of the anchors (ties: negative).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cxr_audit.semtra.production_rules import (
    DEFAULT_POLICY,
    Predicate,
    RulePolicy,
    _plain,
    _stats,
    assign_tier,
    is_certified_minority,
)

SCHEMA = "cxr_audit.baseline/1"
NAMES = ("cart", "one_r", "majority")
_TOL = 1e-12


@dataclass(frozen=True)
class Leaf:
    """A conjunction of literals ``(predicate, holds)``; no literal = it fires for every row."""

    literals: tuple[tuple[Predicate, bool], ...]
    consequent: int

    def mask(self, data: pd.DataFrame) -> np.ndarray:
        out = np.ones(len(data), dtype=bool)
        for p, holds in self.literals:
            m = p.mask(data)
            out &= m if holds else ~m
        return out

    def formal(self) -> str:
        lhs = " AND ".join(f"({p.name})" if holds else f"NOT ({p.name})" for p, holds in self.literals)
        return f"{lhs or 'TRUE'} => {self.consequent}"

    def to_dict(self) -> dict[str, Any]:
        return {"literals": [{"predicate": p.to_dict(), "holds": holds} for p, holds in self.literals],
                "consequent": int(self.consequent), "formal": self.formal()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Leaf:
        return cls(tuple((Predicate.from_dict(x["predicate"]), bool(x["holds"])) for x in d["literals"]),
                   int(d["consequent"]))


@dataclass(frozen=True)
class Baseline:
    name: str
    status: str                                    # OK | NE
    leaves: tuple[Leaf, ...]                       # first-fire order; the last always fires
    discovery: tuple[Mapping[str, Any], ...]
    reason: str = ""
    certification: tuple[Mapping[str, Any], ...] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _plain({
            "schema": SCHEMA, "name": self.name, "status": self.status, "reason": self.reason,
            "n_leaves": len(self.leaves), "metadata": dict(self.metadata),
            "leaves": [{"index": i, **leaf.to_dict(), "discovery": dict(self.discovery[i]),
                        "certification": dict(self.certification[i]) if self.certification else None}
                       for i, leaf in enumerate(self.leaves)]})

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Baseline:
        if d.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} record")
        leaves = tuple(Leaf.from_dict(x) for x in d["leaves"])
        cert = [x["certification"] for x in d["leaves"]]
        return cls(d["name"], d["status"], leaves, tuple(x["discovery"] for x in d["leaves"]), d.get("reason", ""),
                   tuple(cert) if leaves and all(c is not None for c in cert) else None, d.get("metadata", {}))


def _majority(y: np.ndarray, policy: RulePolicy) -> int:
    n_pos = int((y == policy.positive_class).sum())
    return policy.positive_class if n_pos > y.size - n_pos else policy.negative_class


def decide(baseline: Baseline, data: pd.DataFrame) -> np.ndarray:
    """Index of the first leaf that fires for every row."""

    out = np.full(len(data), -1, dtype=int)
    for i, leaf in enumerate(baseline.leaves):
        hit = (out < 0) & leaf.mask(data)
        out[hit] = i
    if (out < 0).any():
        raise ValueError(f"baseline {baseline.name}: {(out < 0).sum()} row(s) fire no leaf")
    return out


def _built(name: str, leaves: Sequence[Leaf], data: pd.DataFrame, y: np.ndarray,
           metadata: Mapping[str, Any]) -> Baseline:
    b = Baseline(name, "OK", tuple(leaves), (), metadata=dict(metadata))
    fired = decide(b, data)
    return dataclasses.replace(b, discovery=tuple(_stats(fired == i, y, leaf.consequent)
                                                  for i, leaf in enumerate(leaves)))


def _predicates(attributes: Mapping[str, Sequence[Predicate]]) -> list[Predicate]:
    return [p for preds in attributes.values() for p in preds]


def _gini(y: np.ndarray, positive: int) -> float:
    """Count-weighted Gini impurity ``n (1 - p^2 - q^2) = 2 n_pos n_neg / n``."""

    n = y.size
    if n == 0:
        return 0.0
    k = int((y == positive).sum())
    return 2.0 * k * (n - k) / n


def fit_cart(data: pd.DataFrame, y: Sequence[int] | np.ndarray, attributes: Mapping[str, Sequence[Predicate]], *,
             max_leaves: int = 12, min_samples_leaf: int = 20, policy: RulePolicy = DEFAULT_POLICY) -> Baseline:
    y = np.asarray(y).astype(int)
    preds = _predicates(attributes)
    X = np.column_stack([p.mask(data) for p in preds]) if preds else np.zeros((len(data), 0), dtype=bool)
    pos = policy.positive_class

    def best_split(rows: np.ndarray) -> tuple[float, int] | None:
        parent = _gini(y[rows], pos)
        best = None
        for j in range(X.shape[1]):
            left, right = rows & X[:, j], rows & ~X[:, j]
            if left.sum() < min_samples_leaf or right.sum() < min_samples_leaf:
                continue
            gain = parent - _gini(y[left], pos) - _gini(y[right], pos)
            if gain > _TOL and (best is None or gain > best[0] + _TOL):
                best = (gain, j)
        return best

    leaves: list[tuple[tuple[tuple[int, bool], ...], np.ndarray]] = [((), np.ones(len(y), dtype=bool))]
    while len(leaves) < max_leaves:
        choice = None
        for i, (_, rows) in enumerate(leaves):
            split = best_split(rows)
            if split is not None and (choice is None or split[0] > choice[1] + _TOL):
                choice = (i, split[0], split[1])
        if choice is None:
            break
        i, _, j = choice
        path, rows = leaves[i]
        leaves[i:i + 1] = [((*path, (j, True)), rows & X[:, j]), ((*path, (j, False)), rows & ~X[:, j])]
    out = [Leaf(tuple((preds[j], holds) for j, holds in path), _majority(y[rows], policy)) for path, rows in leaves]
    return _built("cart", out, data, y, {"max_leaves": max_leaves, "min_samples_leaf": min_samples_leaf,
                                         "criterion": "gini", "growth": "best_first", "pruning": "none",
                                         "n_predicates": len(preds)})


def fit_one_r(data: pd.DataFrame, y: Sequence[int] | np.ndarray, attributes: Mapping[str, Sequence[Predicate]], *,
              policy: RulePolicy = DEFAULT_POLICY) -> Baseline:
    y = np.asarray(y).astype(int)
    if not attributes:
        return Baseline("one_r", "NE", (), (), reason="no_usable_attribute")
    overall = _majority(y, policy)
    best: tuple[float, str, list[Leaf]] | None = None
    for name, preds in attributes.items():
        state = np.full(len(y), -1, dtype=int)
        for i, p in enumerate(preds):
            state[(state < 0) & p.mask(data)] = i
        leaves, decided = [], np.empty(len(y), dtype=int)
        for i, p in enumerate([*preds, None]):
            sel = state == (i if p is not None else -1)
            c = _majority(y[sel], policy) if sel.any() else overall
            decided[sel] = c
            leaves.append(Leaf(((p, True),) if p is not None else (), c))
        accuracy = float(np.mean(decided == y)) if y.size else float("nan")
        if best is None or accuracy > best[0] + _TOL:
            best = (accuracy, name, leaves)
    accuracy, name, leaves = best
    return _built("one_r", leaves, data, y, {"attribute": name, "discovery_accuracy": accuracy})


def fit_majority(data: pd.DataFrame, y: Sequence[int] | np.ndarray, *, policy: RulePolicy = DEFAULT_POLICY) -> Baseline:
    y = np.asarray(y).astype(int)
    return _built("majority", [Leaf((), _majority(y, policy))], data, y, {})


def fit_baselines(data: pd.DataFrame, y: Sequence[int] | np.ndarray, attributes: Mapping[str, Sequence[Predicate]], *,
                  config: Mapping[str, Any], policy: RulePolicy = DEFAULT_POLICY) -> dict[str, Baseline]:
    """The baselines enabled in ``configs/v4/rules.yaml`` ``baselines`` on the rulebook's discovery frame."""

    out: dict[str, Baseline] = {}
    if config.get("cart"):
        cart = config["cart"]
        out["cart"] = fit_cart(data, y, attributes, max_leaves=int(cart["max_leaves"]),
                               min_samples_leaf=int(cart["min_samples_leaf"]), policy=policy)
    if config.get("one_r"):
        out["one_r"] = fit_one_r(data, y, attributes, policy=policy)
    if config.get("majority_class"):
        out["majority"] = fit_majority(data, y, policy=policy)
    return out


def certify(baseline: Baseline, data: pd.DataFrame, y: Sequence[int] | np.ndarray,
            policy: RulePolicy = DEFAULT_POLICY) -> Baseline:
    """E29 tiers of every leaf on the pooled validation split with first-fire counts (the rulebook's counting)."""

    if baseline.status != "OK":
        return baseline
    y = np.asarray(y)
    if y.ndim != 1 or y.size != len(data):
        raise ValueError("y must hold one decision per validation row")
    fired = decide(baseline, data)
    records = []
    for i, leaf in enumerate(baseline.leaves):
        rec = _stats(fired == i, y, leaf.consequent)
        rec["tier"] = assign_tier(rec["matched"], rec["correct"], policy)
        rec["certified_minority"] = is_certified_minority(leaf.consequent, rec, policy)
        rec["certified_minority_status"] = "PENDING_A7"
        records.append(rec)
    return dataclasses.replace(baseline, certification=tuple(records))
