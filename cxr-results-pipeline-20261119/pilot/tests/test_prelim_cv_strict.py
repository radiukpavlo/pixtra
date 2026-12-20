"""The C4 check of the frozen cross-validation record (``prelim_g3_stage._strict_cv``) on a GENUINE record with a
non-default rule, produced by src ``cross_validated_certification`` from hand-built rulebooks (the synthetic C3r data
learns only the default rule): a rule recurring in four of five folds (the fifth fold holds the same rule at another
threshold, so the exact and relaxed Jaccard values differ) is admitted; omitting its recurrence or fabricating the
stability values is refused (Codex fix-check 4, 160000Z (1), (2)). No real data."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
sys.path[:0] = [str(PILOT), str(REPO / "src")]
import yaml
from cxr_pilot import prelim_g3_stage as G

FEATURE = "box_union_fraction"
N_PER_FOLD = 40


def _book(threshold: float):
    from cxr_audit.semtra.production_rules import Predicate, Rule, Rulebook, RulePolicy

    rules = (Rule((Predicate(FEATURE, ">", threshold),), 1, "L1"), Rule((), 0, None, True))
    return Rulebook("Y_pcgr_core", "d_model", rules, {0: "negative", 1: "positive"}, RulePolicy(),
                    ({"step": 1}, {"step": 2}), 5 * N_PER_FOLD, ())


@pytest.fixture
def genuine(tmp_path):
    from cxr_audit.semtra.production_rules import (
        cross_validated_certification,
        render_json,
    )

    rng = np.random.default_rng(3)
    final = _book(0.3)
    books = {j: _book(0.3 if j != 2 else 0.35) for j in range(5)}
    frames, ys = {}, {}
    for j in range(5):
        x = rng.random(N_PER_FOLD)
        frames[j] = pd.DataFrame({FEATURE: x})
        ys[j] = ((x > 0.3) ^ (rng.random(N_PER_FOLD) < 0.1)).astype(int)
    cv = cross_validated_certification(final, books, frames, ys)
    np.save(tmp_path / "anchors.npy", np.ones(5 * N_PER_FOLD, dtype=bool))
    np.save(tmp_path / "folds.npy", np.repeat(np.arange(5), N_PER_FOLD).astype(np.int64))
    body = {"cross_validated": G._norm(cv), "rulebook": json.loads(render_json(final)), "n_anchors": 5 * N_PER_FOLD,
            "config": {"z": G.Z_95}}
    return body, tmp_path


def _check(body, g3):
    from cxr_audit.stageio.contract import load_registry

    rules_cfg = yaml.safe_load((REPO / "configs/v4/rules.yaml").read_text(encoding="utf-8"))
    G._strict_cv(body, rules_cfg, g3, load_registry())


def test_genuine_recurring_rule_is_admitted(genuine):
    body, g3 = genuine
    rule = body["cross_validated"]["rules"][0]
    assert rule["status"] == "OK" and rule["folds"] == [0, 1, 3, 4] and rule["recurrence"] == 4
    st = body["cross_validated"]["stability"]
    assert st["pairwise_folds"]["exact"] != st["pairwise_folds"]["relaxed"]
    _check(body, g3)


def _omit(body):
    """Codex fix-check 4 cv_recurrence_omitted, verbatim."""
    r = next(r for r in body["cross_validated"]["rules"] if r["recurrence"] > 0)
    r.update(recurrence=0, folds=[], status="NE", reason="recurs_in_no_fold_rulebook", matched=None, correct=None,
             precision=None, wilson_lb=None, wilson_ub=None)


def _fabricate(body):
    """Codex fix-check 4 cv_jaccard_fabricated, verbatim."""
    for key in ("pairwise_folds", "folds_vs_final"):
        st = body["cross_validated"]["stability"][key]
        val = 0.123456789
        st.update(exact=val, relaxed=val, exact_values=[val] * st["pairs"], relaxed_values=[val] * st["pairs"],
                  undefined_pairs=0)


def _drop_fold(body):
    r = body["cross_validated"]["rules"][0]
    r.update(folds=[0, 1, 3], recurrence=3)


def _add_fold(body):
    r = body["cross_validated"]["rules"][0]
    r.update(folds=[0, 1, 2, 3, 4], recurrence=5)


def _relaxed_value(body):
    st = body["cross_validated"]["stability"]["pairwise_folds"]
    st["relaxed_values"] = [0.5] * st["pairs"]
    st["relaxed"] = 0.5


def _fold_name_unparsable(body):
    body["cross_validated"]["folds"][1]["rules"][0]["names"] = [f"{FEATURE} > 0.3 extra"]


@pytest.mark.parametrize("mutate", [_omit, _fabricate, _drop_fold, _add_fold, _relaxed_value, _fold_name_unparsable])
def test_cv_refusals(genuine, mutate):
    body, g3 = genuine
    body = copy.deepcopy(body)
    mutate(body)
    with pytest.raises(G.StageStop) as exc:
        _check(body, g3)
    assert exc.value.code == "FROZEN_CROSS_VALIDATED"
