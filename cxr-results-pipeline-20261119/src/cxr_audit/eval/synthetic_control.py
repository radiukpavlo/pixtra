"""End-to-end synthetic implementation control (SPECIFICATION.md §15.2 item 13): a 10-d formal space, a known affine
transition to a 6-d semantic space and three planted rules; thresholds and rules recovered from the fitted objects.
An algorithm test, never simulated clinical evidence.

Generator (seed 20260924 in the acceptance test). ``A ~ N(0, I_10)``; ``s = A T + sigma * e`` with ``T`` a 10 x 6
matrix of orthonormal columns (unit-variance, mutually independent semantics); the decision is
``d = 1{s_1 > 0.5 or s_2 > 0.8}`` and ``s_3..s_6`` are irrelevant. Its canonical ordered rulebook under the SPEC
learner (§11.6: L1 granules first, then the larger Wilson bound and support) is

    1. s_1 <= 0.5 AND s_2 <= 0.8  =>  0      (about 54 % of anchors)
    2. s_1 > 0.5                  =>  1      (about 31 %)
    3. s_2 > 0.8                  =>  1      (the remaining 15 %)
    default                       =>  0      (no anchor left; ties go to 0)

Chain, the study's stages: the full transition ``T`` (§9.3) fitted on its own rows; ``B̂ = A T̂`` on separate
discovery anchors; WEDD (``wedd_gaussian_mm_v1``) per feature against ``d``; the ≥ 60 % bootstrap recurrence gate
(§11.4); snapping (§11.3.2); bin predicates; the candidate ladder (§11.5); the ordered list learner (§11.6); evaluation
of the frozen rulebook's first-fire decisions on fresh rows. The ladder and the learner run with the library defaults
where S14 reads ``configs/v4/rules.yaml``; the R27 defaults (candidate limit per class, consequent-class support)
equal the config values (``tests/test_r27_config_reader.py``). ``sigma`` is semantic content that the formal space does
not carry, so the reconstruction loses it and the rules degrade; the degradation is reported, never hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

K_FORMAL = 6 + 4
L_SEMANTIC = 6
FEATURES = tuple(f"s{j + 1}" for j in range(L_SEMANTIC))
PLANTED_CUTS = {"s1": 0.5, "s2": 0.8}
PLANTED_RULES = (
    (frozenset({("s1", "<=", 0.5), ("s2", "<=", 0.8)}), 0),
    (frozenset({("s1", ">", 0.5)}), 1),
    (frozenset({("s2", ">", 0.8)}), 1),
)
PLANTED_DEFAULT = 0


@dataclass
class ControlResult:
    seed: int
    noise_sd: float
    rules_recovered_exactly: int
    n_rules: int
    default_correct: bool
    max_threshold_error: float
    raw_threshold_error: float
    macro_f1: float
    thresholds_from_fitted_objects: bool
    fitted_cuts: dict[str, list[float]] = field(default_factory=dict)
    learned_rules: list[dict[str, Any]] = field(default_factory=list)


def _decision(s: np.ndarray) -> np.ndarray:
    return ((s[:, 0] > PLANTED_CUTS["s1"]) | (s[:, 1] > PLANTED_CUTS["s2"])).astype(int)


def _macro_f1(o: np.ndarray, d: np.ndarray) -> float:
    f1 = []
    for c in (0, 1):
        tp = float(((o == c) & (d == c)).sum())
        den = float((o == c).sum() + (d == c).sum())
        f1.append(2 * tp / den if den > 0 else 0.0)
    return float(np.mean(f1))


def _value(v: Any) -> Any:
    if isinstance(v, tuple):
        return tuple(float(x) for x in v)
    return v if isinstance(v, str) else float(v)


def _rule_signature(rule) -> tuple[frozenset, int]:
    return frozenset((p.feature, p.op, _value(p.value)) for p in rule.predicates), int(rule.consequent)


def run(seed: int, noise_sd: float, *, n_fit: int = 1000, n_discovery: int = 1000, n_eval: int = 4000,
        stability_replicates: int | None = None) -> ControlResult:
    """Run the control once; ``stability_replicates`` defaults to the frozen §11.4 value."""

    import pandas as pd

    from cxr_audit.semtra import production_rules as pr
    from cxr_audit.semtra import roughsets, wedd
    from cxr_audit.transition.ridge import fit_transition

    rng = np.random.default_rng(seed)
    T = np.linalg.qr(rng.normal(size=(K_FORMAL, L_SEMANTIC)))[0]

    def draw(n):
        A = rng.normal(size=(n, K_FORMAL))
        s = A @ T + noise_sd * rng.normal(size=(n, L_SEMANTIC))
        return A, s, _decision(s)

    (A_f, s_f, _), (A_d, _, d_d), (A_e, _, d_e) = draw(n_fit), draw(n_discovery), draw(n_eval)
    transition = fit_transition(A_f, s_f, np.ones_like(s_f, dtype=bool), np.arange(n_fit),
                                ["fraction"] * L_SEMANTIC, salt="synthetic-control|inner")
    bhat_d = pd.DataFrame(transition.predict_scores(A_d), columns=FEATURES)
    bhat_e = pd.DataFrame(transition.predict_scores(A_e), columns=FEATURES)

    min_leaf = wedd.min_leaf_for(n_discovery)
    reps = stability_replicates or wedd.BOOTSTRAP_REPLICATES
    attributes, fitted, raw = {}, {}, {}
    for j, name in enumerate(FEATURES):
        stab = wedd.bootstrap_stability(bhat_d[name].to_numpy(), d_d, profile="wedd_gaussian_mm_v1",
                                        n_anchor_train=n_discovery, seed=seed + j, replicates=reps)
        raw[name] = stab.retained_cuts
        if not stab.retained_cuts:
            continue                                          # no stable cut: the feature is not eligible
        snapped = wedd.snap_cuts(bhat_d[name].to_numpy(), stab.retained_cuts, min_leaf=min_leaf)
        fitted[name] = list(snapped.cuts)
        if snapped.cuts:
            attributes[name] = wedd.bin_predicates(name, snapped)

    pool = roughsets.candidate_ladder(bhat_d[list(attributes)], d_d, attributes)
    book = pr.learn_rulebook(pool, bhat_d[list(attributes)], d_d, head="synthetic_control", exclusions=())
    learned = [_rule_signature(r) for r in book.rules[:-1]]
    exact = sum(1 for i, (ante, cons) in enumerate(PLANTED_RULES)
                if i < len(learned) and learned[i] == (ante, cons))

    def cut_error(cuts: dict[str, list[float]]) -> float:
        errs = []
        for name, planted in PLANTED_CUTS.items():
            c = cuts.get(name) or []
            errs.append(min(abs(x - planted) for x in c) if c else float("inf"))
        return float(max(errs))

    fire = pr.first_fire(book, bhat_e[list(attributes)] if attributes else bhat_e.iloc[:, :0])
    o = np.array([book.rules[i].consequent for i in fire])
    return ControlResult(seed=seed, noise_sd=float(noise_sd), rules_recovered_exactly=exact,
                         n_rules=len(book.rules) - 1, default_correct=book.rules[-1].consequent == PLANTED_DEFAULT,
                         max_threshold_error=cut_error(fitted), raw_threshold_error=cut_error(raw),
                         macro_f1=_macro_f1(o, d_e), thresholds_from_fitted_objects=True, fitted_cuts=fitted,
                         learned_rules=[{"conditions": sorted(map(list, a), key=str), "consequent": c}
                                        for a, c in learned])
