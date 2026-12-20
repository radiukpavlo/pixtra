"""PI decision A7-SCI-20261022-K40 (DQ4; SPECIFICATION.md §9.5): the unprojected symbolic sensitivity recomputes the
decision frames and the route accounting from the unprojected values and is reported as a named descriptive
sensitivity, outside every Benjamini-Hochberg family. Generated values and a hand-built rulebook only."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cxr_audit.eval import results_record as rr
from cxr_audit.eval.multiplicity import (
    DESCRIPTIVE_ONLY,
    PRESENCE_REFERENCE,
    UNPROJECTED_SENSITIVITY,
    Q,
    benjamini_hochberg,
    bh_by_family,
)
from cxr_audit.semtra import production_rules as pr
from cxr_audit.semtra import wedd
from cxr_audit.semtra.discovery import decision_frame, decoder_of, domain_blocked
from cxr_audit.semtra.routes import account_counts, account_frame
from cxr_audit.stageio.evaluation import _unprojected_sensitivity, _unstable
from cxr_audit.transition import decoders as dc

BOUNDED = {"rule": "bounded", "lower": 0.0, "upper": 1.0, "tolerance": 0.05}
X = np.array([0.2, 0.8, -0.2, 1.3, 1.02, -0.03])          # rows 2 and 3 blocked, rows 4 and 5 projected
CUTS = {"a": {"kind": "fraction", "decoder": BOUNDED, "snapped_cuts": [0.5], "predicates": [{}]}}
P, R = pr.Predicate, pr.Rule


def rulebook() -> pr.Rulebook:
    rules = (R((P("a", ">", 0.5),), 1, "L1"), R((P("a", "<=", 0.5),), 0, "L1"), R((), 0, None, is_default=True))
    return pr.Rulebook(head="Y_pcgr_core", consequent_kind="d_model", rules=rules,
                       class_labels={0: "negative", 1: "positive"}, policy=pr.DEFAULT_POLICY,
                       discovery=tuple({"matched": m} for m in (40, 35, 20)), n_discovery_rows=95, exclusions=(),
                       certification=tuple({"tier": t, "matched": 0, "correct": 0}
                                           for t in ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED")))


def test_unprojected_keeps_the_raw_values_the_decoder_projects_or_blocks():
    np.testing.assert_array_equal(dc.symbolic(BOUNDED, X), [0.2, 0.8, np.nan, np.nan, 1.0, 0.0])
    np.testing.assert_array_equal(dc.unprojected(BOUNDED, [*X, np.nan, np.inf]), [*X, np.nan, np.nan])
    count = {"rule": "count", "floor": 0.0, "block_below": -0.1, "domain_upper": 3.0}
    np.testing.assert_array_equal(dc.unprojected(count, [-0.11, -0.05, 0.4, 3.6, np.nan]),
                                  [-0.11, -0.05, 0.4, 3.6, np.nan])
    ok = {"rule": "logistic", "a": 2.0, "b": -1.0, "calibrator_status": dc.CALIBRATOR_OK}
    for spec in (ok, None):                           # nothing to undo: the primary decoding
        np.testing.assert_array_equal(dc.unprojected(spec, X), dc.symbolic(spec, X))


def test_decision_frame_and_frozen_decoder_without_projection():
    values = pd.DataFrame({"a": X})
    np.testing.assert_array_equal(decision_frame(values, CUTS)["a"], dc.symbolic(BOUNDED, X))
    np.testing.assert_array_equal(decision_frame(values, CUTS, projected=False)["a"], X)
    quantizer = wedd.Quantizer((0.5,))
    assert decoder_of(CUTS["a"]).apply(X).tolist() == quantizer.apply(dc.symbolic(BOUNDED, X)).tolist()
    assert decoder_of(CUTS["a"], projected=False).apply(X).tolist() == quantizer.apply(X).tolist()
    assert wedd.UNAVAILABLE in decoder_of(CUTS["a"]).apply(X)
    assert wedd.UNAVAILABLE not in decoder_of(CUTS["a"], projected=False).apply(X)


def test_the_sensitivity_recomputes_the_route_accounting_from_unprojected_values():
    bhat = pd.DataFrame({"a": X})
    moved = X.copy()
    moved[2] = 0.7                    # blocked in the primary decoding, an unstable symbol once unprojected
    mappers = [pd.DataFrame({"a": moved}) for _ in range(wedd.FOLD_MAPPERS)]
    rb = rulebook()
    flags, _ = _unstable(bhat, mappers, CUTS)
    flags_u, _ = _unstable(bhat, mappers, CUTS, projected=False)
    assert flags[2] == () and flags_u[2] == ("a",) and sum(map(bool, flags_u)) == 1
    primary = account_counts(account_frame(rb, decision_frame(bhat, CUTS), unstable=flags,
                                           unavailable_reasons=domain_blocked(bhat, CUTS)))
    out = _unprojected_sensitivity(rb, bhat, mappers, CUTS)
    assert out["name"] == UNPROJECTED_SENSITIVITY == "unprojected_symbolic_sensitivity"
    assert (out["exposure"], out["family"], out["p_value"]) == ("descriptive", None, None)
    assert out["routes"] == account_counts(account_frame(rb, bhat, unstable=flags_u))
    assert primary["reason_codes"]["FEATURE_DOMAIN_BLOCKED"] == 2 and primary["routes"]["default"] == 2
    assert "FEATURE_DOMAIN_BLOCKED" not in out["routes"]["reason_codes"]
    assert out["routes"]["routes"] == {"certified": 3, "provisional": 3, "uncertified": 0, "default": 0}
    assert out["routes"]["n_attempted"] == primary["n_attempted"] == X.size
    assert out["routes"]["unstable_by_route"]["provisional"] == 1 and sum(primary["unstable_by_route"].values()) == 0


def test_the_sensitivity_never_enters_a_benjamini_hochberg_family():
    assert DESCRIPTIVE_ONLY == (UNPROJECTED_SENSITIVITY, PRESENCE_REFERENCE)
    member = f"{UNPROJECTED_SENSITIVITY}.cnxt_grid.s17.Y_pcgr_core.test"
    with pytest.raises(ValueError, match="never enters a Benjamini-Hochberg family"):
        benjamini_hochberg([0.01, 0.2], Q, ["rho.cnxt_grid.s17.all.test", member])
    with pytest.raises(ValueError, match="never enters a Benjamini-Hochberg family"):
        bh_by_family({"F5": {UNPROJECTED_SENSITIVITY: 0.01}})
    with pytest.raises(ValueError, match="never enters a Benjamini-Hochberg family"):
        rr.bh_publication({"estimates": {member: {"status": "OK", "p_value": 0.01}}}, [member])
    assert benjamini_hochberg([0.01], Q, ["rho.cnxt_grid.s17.all.test"]).rejected.tolist() == [True]
    for spelled in (f"x/{UNPROJECTED_SENSITIVITY}", f"F5:{UNPROJECTED_SENSITIVITY}",
                    f"{UNPROJECTED_SENSITIVITY}_routes", UNPROJECTED_SENSITIVITY.upper(),
                    "Unprojected_Symbolic_Sensitivity.test",
                    ("F5", UNPROJECTED_SENSITIVITY)):                 # any spelling holding the token (str of a tuple)
        with pytest.raises(ValueError, match="never enters a Benjamini-Hochberg family"):
            benjamini_hochberg([0.01, 0.2], Q, ["rho.cnxt_grid.s17.all.test", spelled])
    # no prespecified family and no registered estimand names it, so no record estimate carries it into a family
    assert UNPROJECTED_SENSITIVITY not in rr.ESTIMAND_DOMAINS
    assert UNPROJECTED_SENSITIVITY not in set(rr.DERIVED_FAMILIES.values())
    assert not any(UNPROJECTED_SENSITIVITY in eid for fam in rr.FAMILY_SCOPE.values() for eid in fam)


def test_the_guard_compares_lowercased_tokens(monkeypatch):
    # Stream 3 internal review of phase 3, L3: a token spelled with capitals still matches every spelling of a member
    # name
    from cxr_audit.eval import multiplicity

    monkeypatch.setattr(multiplicity, "DESCRIPTIVE_ONLY", ("Named_Descriptive_Sensitivity",))
    for name in ("x.named_descriptive_sensitivity.test", "NAMED_DESCRIPTIVE_SENSITIVITY",
                 "a/Named_Descriptive_Sensitivity"):
        with pytest.raises(ValueError, match="never enters a Benjamini-Hochberg family"):
            multiplicity.benjamini_hochberg([0.01, 0.2], Q, ["rho.cnxt_grid.s17.all.test", name])
    assert multiplicity.benjamini_hochberg([0.01], Q, ["rho.cnxt_grid.s17.all.test"]).rejected.tolist() == [True]


def test_a_real_s16_is_held_while_it_does_not_report_the_sensitivity(tmp_path, monkeypatch):
    # Stream 3 internal review of phase 3, M2: the S16 part of K40 is held in code, not only in wording; synthetic
    # runs unchanged
    from cxr_audit.provenance import gating
    from cxr_audit.stageio import evaluation
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.stageio.synthetic import ENV

    monkeypatch.delenv(ENV, raising=False)
    for options in ({"cell": "cnxt_grid"}, {"freeze": True}):              # certification and the bundle freeze
        with pytest.raises(ContractError, match=f"^{evaluation.S16_SENSITIVITY_HOLD}: .* open with the integrator"):
            evaluation.certify_stage(run_root=str(tmp_path), **options)
    assert not any(tmp_path.iterdir())                                      # held before any read or write
    evaluation.require_s16_sensitivity_scope(SimpleNamespace(synthetic=True))
    reached = []

    def next_guard(part, root, purpose):
        reached.append((part, purpose))
        raise RuntimeError("past the S16 hold")

    monkeypatch.setattr(evaluation, "context", lambda options: SimpleNamespace(synthetic=True, root=tmp_path))
    monkeypatch.setattr(gating, "require_partition_access", next_guard)
    with pytest.raises(RuntimeError, match="past the S16 hold"):            # a synthetic S16 goes on certifying
        evaluation.certify_stage(run_root=str(tmp_path), cell="cnxt_grid")
    assert reached and reached[0][1] == "certification"
