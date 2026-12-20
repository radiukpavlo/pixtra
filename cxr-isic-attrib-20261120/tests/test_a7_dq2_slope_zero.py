"""PI decision A7-SCI-20261022-K38 (DQ2; SPECIFICATION.md §9.5, §13.3 with K13): a Boolean calibrator whose fitted
slope is zero gives no reconstructed-Boolean states and the typed reason ``CALIBRATOR_SLOPE_ZERO``, and the target's
family members are ``NE``, counted as p = 1 in m and never rejected. Generated arrays only; no number is a result."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from cxr_audit.eval.bootstrap import SEED
from cxr_audit.eval.multiplicity import Q, benjamini_hochberg
from cxr_audit.eval.results_record import bh_publication
from cxr_audit.semtra import wedd
from cxr_audit.semtra.discovery import Attribute, fit_attribute
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.fitting import require_calibrated
from cxr_audit.transition import decoders as dc

N = 400


def logistic(cal: dict) -> dict:
    return {"rule": "logistic", "a": cal["a"], "b": cal["b"], "calibrator_status": cal["status"]}


def fit(x: np.ndarray, ref: np.ndarray, cal: dict) -> dict:
    everyone = np.ones(x.size, bool)
    a = Attribute("pleural_effusion", "bool", None, None, x, ref, everyone, x, np.column_stack([x] * 5), logistic(cal))
    return fit_attribute(a, rows=everyone, anchors=everyone, folds=np.arange(x.size) % 5, d_anchor=ref.astype(int),
                         seed=SEED, max_disagreement=wedd.MAX_OBJECT_DISAGREEMENT)


def test_slope_zero_is_a_named_typed_reason_and_no_longer_a_hold():
    assert dc.SLOPE_ZERO == "CALIBRATOR_SLOPE_ZERO" and not dc.SLOPE_ZERO.startswith("PENDING_")
    s = np.linspace(0.0, 1.0, 50)
    for y in ((s < 0.5).astype(float),                                        # reversed separation
              (np.random.default_rng(1).uniform(size=50) < 0.8 - 0.6 * s).astype(float)):   # negative slope
        cal = dc.fit_calibrator(s, y)
        assert cal["status"] == dc.SLOPE_ZERO and cal["a"] == 0.0
        assert cal["b"] == pytest.approx(np.log(y.mean() / (1.0 - y.mean())))
        assert cal["reason"] == "unconstrained_slope_not_positive_no_reconstructed_boolean_states"
    assert not dc.calibrator_held(dc.SLOPE_ZERO) and not dc.calibrator_held(dc.CALIBRATOR_OK)
    for held in (dc.SEPARATION, "NE", None, "PENDING_CALIBRATOR_SLOPE_ZERO"):  # unresolved, degenerate or unknown
        assert dc.calibrator_held(held)


def test_a_slope_zero_boolean_gets_no_states_and_carries_the_typed_reason():
    x = np.random.default_rng(12).uniform(0.0, 1.0, N)
    ref = (x < 0.5).astype(float)                    # the constrained optimum over a >= 0 is a = 0
    cal = dc.fit_calibrator(x, ref)
    assert cal["status"] == dc.SLOPE_ZERO
    rec = fit(x, ref, cal)
    assert not rec["eligible"] and rec["predicates"] == [] and rec["reasons"] == [dc.SLOPE_ZERO]
    assert rec["object_stability"] == {"status": "NOT_RUN", "reason": dc.SLOPE_ZERO, "n_rows": N}
    assert "lower" not in rec and "decoding" not in rec                 # no state boundary, no probability
    with pytest.raises(ValueError, match="states are undefined"):
        dc.decode(logistic(cal), x)


def test_a_real_s14_keeps_a_slope_zero_boolean_and_still_refuses_separation():
    # Codex review of ec6e489, R2: the feature-specific K38 disposition replaces the blanket refusal of a real S14
    x = np.random.default_rng(12).uniform(0.0, 1.0, N)
    zero = logistic(dc.fit_calibrator(x, (x < 0.5).astype(float)))
    ok = logistic(dc.fit_calibrator(x, (np.random.default_rng(3).uniform(size=N) < x).astype(float)))
    assert zero["calibrator_status"] == dc.SLOPE_ZERO and ok["calibrator_status"] == dc.CALIBRATOR_OK
    real, synthetic = SimpleNamespace(synthetic=False), SimpleNamespace(synthetic=True)
    feats = [SimpleNamespace(name="pleural_effusion"), SimpleNamespace(name="core_left"),
             SimpleNamespace(name="box_union_fraction")]
    decoders = {"pleural_effusion": zero, "core_left": ok,
                "box_union_fraction": {"rule": "bounded", "lower": 0.0, "upper": 1.0, "tolerance": 0.05}}
    require_calibrated(real, feats, decoders)                               # slope zero no longer refuses
    for status, says in ((dc.SEPARATION, dc.SEPARATION), (dc.CALIBRATOR_NE, "'NE'"),
                         ("SKIPPED", "unknown calibrator status 'SKIPPED'"),
                         (None, "unknown calibrator status None")):
        held = {**decoders, "core_left": {"rule": "logistic", "a": None, "b": None, "calibrator_status": status}}
        with pytest.raises(ContractError, match=f"calibrators held, S14 refused: .*core_left.*{says}"):
            require_calibrated(real, feats, held)
        require_calibrated(synthetic, feats, held)
    with pytest.raises(ContractError) as exc:                               # only the held feature is named
        require_calibrated(real, feats, {**decoders, "core_left": logistic({"a": None, "b": None,
                                                                            "status": dc.SEPARATION})})
    assert "pleural_effusion" not in str(exc.value)


def test_the_laterality_diagnostic_names_a_slope_zero_side(tmp_path, monkeypatch):
    # Stream 3 internal review of the decoder group, nit (g): a slope-zero core_left or core_right gives the typed
    # reason
    from cxr_audit.stageio import audit
    from cxr_audit.stageio.layout import Layout, write_json

    monkeypatch.setattr(audit, "frozen", lambda ctx, path, marker: path)   # the FROZEN_RULES binding is not tested
    ctx = SimpleNamespace(layout=Layout(tmp_path), root=tmp_path)
    x = np.random.default_rng(12).uniform(0.0, 1.0, N)
    zero = fit(x, (x < 0.5).astype(float), dc.fit_calibrator(x, (x < 0.5).astype(float)))
    assert zero["reasons"] == [dc.SLOPE_ZERO]
    ref = (np.random.default_rng(3).uniform(size=N) < x).astype(float)
    states = fit(x, ref, dc.fit_calibrator(x, ref))
    states.pop("_unstable")                                                # per-row flags never reach cut_points.json
    assert states["predicates"]
    b = np.column_stack([x, x])
    path = Layout(tmp_path).granules("cnxt_grid", 17, "Y_pcgr_core") / "cut_points.json"
    for cuts, named in (({"core_left": zero, "core_right": states}, ["core_left"]),
                        ({"core_left": states, "core_right": zero}, ["core_right"]),
                        ({"core_left": zero, "core_right": zero}, ["core_left", "core_right"])):
        write_json(path, {"attributes": cuts})
        out = audit._laterality(ctx, "cnxt_grid", ["core_left", "core_right"], b, b[:, ::-1])
        assert out == {"status": "NE", "reason": dc.SLOPE_ZERO, "features": named}
    write_json(path, {"attributes": {"core_left": states}})                # any other absence keeps its own reason
    assert audit._laterality(ctx, "cnxt_grid", ["core_left", "core_right"], b, b)["reason"] \
        == "core_left_and_core_right_have_no_frozen_boolean_states"


def test_a_non_zero_slope_is_unchanged():
    rng = np.random.default_rng(5)
    x = rng.uniform(-0.3, 1.3, N)
    ref = (rng.uniform(size=N) < np.clip(x, 0.0, 1.0)).astype(float)
    cal = dc.fit_calibrator(x, ref)
    assert cal["status"] == dc.CALIBRATOR_OK and cal["a"] > 0 and cal["reason"] == ""
    assert not dc.calibrator_held(cal["status"]) and dc.family_ne(cal["status"]) is None
    np.testing.assert_allclose(dc.symbolic(logistic(cal), x), 1.0 / (1.0 + np.exp(-(cal["a"] * x + cal["b"]))))
    rec = fit(x, ref, cal)
    assert rec["score_scale"] == "calibrated_out_of_fold_probability" and rec["reasons"] == [] and rec["predicates"]


def test_slope_zero_members_enter_their_families_as_ne_counted_as_p_one_in_m():
    fields = dc.family_ne(dc.SLOPE_ZERO)
    assert fields == {"status": "NE", "reason": dc.SLOPE_ZERO, "value": None, "ci": None, "p_value": None,
                      "p_value_status": None}
    assert dc.family_ne(dc.SEPARATION) is None and dc.family_ne(dc.CALIBRATOR_OK) is None
    names = [f"per_feature.ridge_vs_mean.cnxt_grid.s17.{t}.test" for t in ("f_one", "f_two", "pleural_effusion")]
    res = benjamini_hochberg([0.01, 0.02, np.nan], Q, names)              # the NE member is p = 1 in m = 3
    np.testing.assert_allclose(res.adjusted[:2], [0.03, 0.03])
    assert np.isnan(res.adjusted[2]) and res.rejected.tolist() == [True, True, False]
    np.testing.assert_allclose(benjamini_hochberg([0.01, 0.02], Q, names[:2]).adjusted, [0.02, 0.02])  # m = 2
    record = {"estimates": {names[0]: {"status": "OK", "p_value": 0.01}, names[1]: {"status": "OK", "p_value": 0.02},
                            names[2]: dict(fields)}}
    adjusted, rejected = bh_publication(record, names)
    assert adjusted[names[0]] == pytest.approx(0.03) and adjusted[names[1]] == pytest.approx(0.03)
    assert adjusted[names[2]] is None and rejected == {names[0]: True, names[1]: True, names[2]: False}
