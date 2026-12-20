"""Per-object state stability of §11.4 (``semtra.discovery.fit_attribute``; Codex reviews of c37f994, finding 4, and
435d1c6, finding 1): the five encoder-conditional outer-fold transition mappers decoded with the final quantizer (the
final Boolean state decoder for a Boolean) against the full-train transition, never WEDD fold votes. Synthetic arrays
only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cxr_audit.eval.bootstrap import SEED
from cxr_audit.semtra import wedd
from cxr_audit.semtra.discovery import Attribute, fit_attribute, instability_flags

N = 400


def substrate():
    x = np.random.default_rng(11).uniform(0.0, 1.0, N)
    return x, (x > 0.5).astype(int)                        # a clean cut: every WEDD refit finds the same quantizer


def fit(mapped_final, mapped_folds, folds, *, measured=False):
    x, d = substrate()
    a = Attribute("box_union_fraction", "fraction", None, None, x, x, np.ones(N, bool), mapped_final, mapped_folds)
    everyone = np.ones(N, bool)
    return fit_attribute(a, rows=everyone, anchors=everyone, folds=folds, d_anchor=d, seed=SEED,
                         max_disagreement=wedd.MAX_OBJECT_DISAGREEMENT, measured=measured)


def test_agreeing_quantizers_but_disagreeing_transition_mappers_are_unstable():
    x, _ = substrate()
    folds = np.arange(N) % 5                                # WEDD refits outside each fold agree on this substrate
    mapped = np.column_stack([x, x, x, 1.0 - x, 1.0 - x])  # two of five mappers put rows on the other side
    rec = fit(x, mapped, folds)
    stab = rec["object_stability"]
    assert stab["status"] == "OK" and stab["mappers"] == "encoder_conditional_outer_fold_transitions"
    assert stab["min_agree"] == 4 and stab["n_mappers"] == 5
    assert stab["disagreement_rate"] > 0.5 and stab["n_unstable"] > N // 2
    assert rec["eligible"] is False and rec["predicates"] == []
    assert int(rec.pop("_unstable").sum()) == stab["n_unstable"]


def test_disagreeing_quantizer_refits_but_agreeing_transition_mappers_are_stable():
    x, _ = substrate()
    folds = np.zeros(N, int)                                # a fold refit would have no anchors left at all
    rec = fit(x, np.column_stack([x] * 5), folds)
    stab = rec["object_stability"]
    assert stab["disagreement_rate"] == 0.0 and stab["n_unstable"] == 0 and stab["n_evaluated"] == N
    assert rec["eligible"] is True and rec["predicates"]
    assert min(rec["recurrence"]) >= 0.60                   # bootstrap cut recurrence: its own, separate test


def test_one_dissenting_mapper_is_tolerated_and_unavailable_predictions_do_not_vote():
    x, _ = substrate()
    folds = np.arange(N) % 5
    rec = fit(x, np.column_stack([x, x, x, x, 1.0 - x]), folds)
    assert rec["object_stability"]["n_unstable"] == 0
    rec = fit(x, np.column_stack([x, x, x, np.full(N, np.nan), 1.0 - x]), folds)      # 3 valid agreeing of 5
    assert rec["object_stability"]["n_unstable"] > N // 2


def test_missing_transition_mappers_are_refused_and_measured_values_are_not_applicable():
    x, _ = substrate()
    folds = np.arange(N) % 5
    with pytest.raises(ValueError, match="encoder-conditional outer-fold transition mappers"):
        fit(None, None, folds)
    with pytest.raises(ValueError, match="encoder-conditional"):
        fit(x, np.column_stack([x] * 4), folds)
    rec = fit(None, None, folds, measured=True)
    assert rec["object_stability"]["status"] == "NOT_APPLICABLE" and rec["disagreement_rate"] == 0.0


# --- Boolean attributes (Codex review of 435d1c6, finding 1) -------------------------------------------------------

def bool_fit(mapped_final, mapped_folds, *, measured=False, rows=None):
    x = np.random.default_rng(5).uniform(0.0, 1.0, N)
    a = Attribute("pleural_effusion", "bool", None, None, x, (x > 0.5).astype(float), np.ones(N, bool), mapped_final,
                  mapped_folds)
    everyone = np.ones(N, bool)
    return x, fit_attribute(a, rows=everyone if rows is None else rows, anchors=everyone, folds=np.arange(N) % 5,
                            d_anchor=(x > 0.5).astype(int), seed=SEED, max_disagreement=wedd.MAX_OBJECT_DISAGREEMENT,
                            measured=measured)


def test_a_boolean_whose_mappers_oppose_the_final_mapper_is_flagged_row_by_row():
    x = np.random.default_rng(5).uniform(0.0, 1.0, N)
    folds = np.column_stack([x] * 5)
    flip = np.argsort(np.abs(x - 0.5))[-6:]                  # six clear rows: all five mappers say the opposite
    folds[flip] = 1.0 - folds[flip]
    _, rec = bool_fit(x, folds)
    stab = rec["object_stability"]
    assert stab["status"] == "OK" and stab["decoder"] == "boolean_states" and stab["n_unstable"] == 6
    assert sorted(np.flatnonzero(rec.pop("_unstable")).tolist()) == sorted(flip.tolist())
    assert rec["eligible"] is True and rec["disagreement_rate"] == pytest.approx(6 / N)      # 1.5 % <= 10 %
    _, rec = bool_fit(x, np.column_stack([1.0 - x] * 5))  # every clear row opposed: above the limit
    assert rec["eligible"] is False and rec["predicates"] == []
    assert rec["reasons"] == ["per_object_disagreement_above_limit"]


def test_boolean_agreement_preserves_the_uncertain_state_and_missingness():
    x, rec = bool_fit(None, None, measured=True)
    assert rec["object_stability"]["status"] == "NOT_APPLICABLE" and rec["eligible"] is True
    _, rec = bool_fit(x, np.column_stack([x] * 5))
    assert rec["object_stability"]["n_unstable"] == 0 and rec["eligible"] is True and rec["predicates"]
    lower, upper = rec["lower"], rec["upper"]
    present = np.flatnonzero(x >= upper)
    folds = np.column_stack([x] * 5)
    folds[present, 0] = (lower + upper) / 2                  # one mapper: uncertain, not present
    _, rec = bool_fit(x, folds)
    assert rec["object_stability"]["n_unstable"] == 0       # four of five still agree
    folds[present, 1] = (lower + upper) / 2                  # two uncertain: fewer than four agree
    _, rec = bool_fit(x, folds)
    assert rec["object_stability"]["n_unstable"] == present.size
    folds = np.column_stack([x] * 5)
    folds[present, :2] = np.nan                              # two unavailable predictions never vote
    _, rec = bool_fit(x, folds)
    assert rec["object_stability"]["n_unstable"] == present.size
    final = x.copy()
    final[present] = np.nan                                  # an unavailable final symbol is not evaluated
    _, rec = bool_fit(final, np.column_stack([x] * 5))
    assert rec["object_stability"]["n_evaluated"] == N - present.size
    with pytest.raises(ValueError, match="encoder-conditional outer-fold transition mappers"):
        bool_fit(None, None)
    with pytest.raises(ValueError, match="encoder-conditional"):
        bool_fit(x, np.column_stack([x] * 4))


def test_inference_flags_decode_the_frozen_mappers_with_the_frozen_decoder():
    cuts = {"box_union_fraction": {"kind": "fraction", "snapped_cuts": [0.5]},
            "pleural_effusion": {"kind": "bool", "lower": 0.4, "upper": 0.6}}
    final = pd.DataFrame({"box_union_fraction": [0.2, 0.8, 0.8, np.nan], "pleural_effusion": [0.9, 0.9, 0.1, 0.5]})
    agree = [final.copy() for _ in range(5)]
    flags, summary = instability_flags(final, agree, cuts)
    assert flags == [(), (), (), ()] and summary["box_union_fraction"]["n_evaluated"] == 3   # NaN final: not evaluated
    moved = [final.copy() for _ in range(5)]
    for m in moved[:2]:
        m.loc[0, "box_union_fraction"] = 0.7                 # two mappers cross the frozen cut: 3 of 5 agree
        m.loc[1, "pleural_effusion"] = 0.5                   # two mappers fall into the uncertain band
    moved[0].loc[2, "pleural_effusion"] = np.nan             # one unavailable prediction: 4 of 5 still agree
    flags, summary = instability_flags(final, moved, cuts)
    assert flags == [("box_union_fraction",), ("pleural_effusion",), (), ()]
    assert summary["pleural_effusion"]["n_unstable"] == 1 and summary["box_union_fraction"]["n_unstable"] == 1
    with pytest.raises(ValueError, match="mapper reconstructions"):
        instability_flags(final, moved[:4], cuts)
