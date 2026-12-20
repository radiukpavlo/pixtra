"""S17 secondary estimands and controls (``stageio.secondary``) on synthetic arrays only: the gate, the ids of
``eval.results_record``, the contrasts against ``linear_contrast``, the controls against ``audits.controls`` and the NE
propagation. Algorithm tests, never results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from cxr_audit.audits import controls
from cxr_audit.eval import estimands as es
from cxr_audit.eval import results_record as rr
from cxr_audit.eval.bootstrap import SEED as BOOTSTRAP_SEED
from cxr_audit.eval.bootstrap import bootstrap_p_value, make_draws
from cxr_audit.eval.expected_scope import PENDING_A7_FAMILY_SCOPE, PENDING_D_F12
from cxr_audit.eval.multiplicity import benjamini_hochberg
from cxr_audit.stageio import secondary as sec

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "configs" / "v4" / "audits.yaml").open(encoding="utf-8") as _fh:
    CONTROLS_CFG = yaml.safe_load(_fh)["controls"]
FAST_CFG = {**CONTROLS_CFG, "permuted_b_transition": {"permutations": 4}, "permuted_label_rules": {"permutations": 6}}
TARGETS = [t for ts in es.PRIMARY_FAMILIES.values() for t in ts]
CELLS = (*rr.FACTORIAL, sec.V3REF)
NOISE = dict(zip(CELLS, (0.02, 0.06, 0.04, 0.09, 0.11), strict=True))
SE, SC = sec.SE, sec.SC
FIXED = ("rho_rmse", "f6_key_secondary_tests", "pretraining_contrast", "crossfit_optimism", "seed_variance")


def _world(n_pat=120, seed=0, cells=CELLS):
    rng = np.random.default_rng(seed)
    patients = np.repeat(np.arange(n_pat), 2)
    draws = make_draws(patients)
    rows = patients.size
    ys = {t: rng.uniform(0, 1, rows) * (rng.uniform(size=rows) < 0.4) for t in TARGETS}

    def errs(noise):
        return {t: es.target_errors(t, y, y + rng.normal(scale=noise, size=rows), np.ones(rows, bool),
                                    float(y.mean()), float(y.std(ddof=1)), patients, draws) for t, y in ys.items()}

    n = {"patients": n_pat, "rows": rows}
    return {"patients": patients, "draws": draws, "n": n, "cells": {c: errs(NOISE[c]) for c in cells}, "errs": errs}


def _run(w, *, split="test", synthetic=True, cells=None, cfg=FAST_CFG, **kw):
    return sec.secondary_stage(split=split, errors_by_cell=w["cells"] if cells is None else cells, draws=w["draws"],
                               n=w["n"], synthetic=synthetic, controls_cfg=cfg, **kw)


def _seeds(w):
    return {s: {c: w["errs"](NOISE[c] * (1 + 0.15 * k)) for c in rr.FACTORIAL}
            for k, s in enumerate(rr.STABILITY_SEEDS, 1)}


def _hand_rho(errs):
    def pm(e, codes):
        return np.array([np.abs(e[codes == p]).mean() for p in np.unique(codes)])

    rj = {t: 1 - pm(te.err_model, te.codes).mean() / pm(te.err_mean, te.codes).mean() for t, te in errs.items()}
    return np.mean([np.mean([rj[t] for t in ts]) for ts in es.PRIMARY_FAMILIES.values()])


def test_f6_contrasts_match_linear_contrast_and_a_hand_computation():
    w = _world()
    cells, draws = w["cells"], w["draws"]
    out = _run(w)
    for eid, weights in sec.F6_WEIGHTS.items():
        ref = es.linear_contrast({c: cells[c] for c in weights}, weights, draws)
        e = out["estimates"][eid]
        assert e["status"] == "OK" and e["value"] == pytest.approx(ref.interval.estimate)
        assert (e["ci"]["lower"], e["ci"]["upper"]) == pytest.approx((ref.lower, ref.interval.upper))
        assert e["p_value"] == pytest.approx(bootstrap_p_value(ref.replicates, 0.0))
        assert e["p_value_status"] == "PROPOSED" and e["family"] == "F6" and e["exposure"] == "key_secondary"
    rho = {c: es.primary_rho(cells[c], draws).interval.estimate for c in rr.FACTORIAL}
    assert out["estimates"]["interaction_rho.factorial.s17.all.test"]["value"] == pytest.approx(
        (rho["cnxt_grid"] - rho["cnxt_gap"]) - (rho["rn50_grid"] - rho["rn50_gap"]))
    assert out["estimates"]["delta_rho.cnxt_grid-rn50_grid.s17.all.test"]["value"] == pytest.approx(
        _hand_rho(cells["cnxt_grid"]) - _hand_rho(cells["rn50_grid"]))


def test_ids_coordinates_and_record_shape_follow_results_record():
    from cxr_audit.eval.manuscript import SEED_STATS, _seed_summary_id
    from cxr_audit.stageio.evaluation import _estimate

    w = _world()
    out = _run(w, errors_ens_by_cell={c: w["errs"](NOISE[c] * 1.3) for c in rr.FACTORIAL}, errors_by_seed=_seeds(w))
    est = out["estimates"]
    assert {k for k, e in est.items() if e["family"] == "F6"} | set(out["annotations"]) == set(rr.FAMILY_SCOPE["F6"])
    assert {k for k, e in est.items() if e["family"] == "F7"} == set(rr.FAMILY_SCOPE["F7"])
    for fam in ("F6", "F7"):
        for eid, spec in rr.FAMILY_SCOPE[fam].items():
            if eid in est:
                assert (est[eid]["estimand"], est[eid]["cell"], est[eid]["seed"], est[eid]["partition"]) == (
                    spec["estimand"], spec["cell"], 17, "test")
    seed_ids = {_seed_summary_id(q, s, c, f) for c in rr.FACTORIAL for s in SEED_STATS
                for q, f in [("rho", None), *(("rho_family", fam) for fam in es.PRIMARY_FAMILIES)]}
    assert seed_ids <= set(est) and all(est[i]["status"] == "OK" for i in seed_ids)
    per_seed = {f"rho.{c}.s{s}.all.test" for c in rr.FACTORIAL for s in rr.STABILITY_SEEDS}
    assert per_seed <= set(est) and all(est[i]["status"] == "OK" and est[i]["ci"] for i in per_seed)
    shape = set(_estimate("x", "rho", None, exposure="secondary", n={}, pointer="/x"))
    bad: list[str] = []
    for eid, e in est.items():
        assert set(e) == shape and "_vs_" not in eid and rr.ID_RE.match(eid)
        rr._check_estimate(eid, e, {"evaluation": {}}, rr.frozen_bootstrap(), bad)
    assert bad == []


@pytest.mark.parametrize("synthetic", [True, False])
def test_the_s17_h2_estimate_is_the_one_the_results_record_h2_test_binds(monkeypatch, tmp_path, synthetic):
    """The pre-existing H2 ``_vs_``/``-`` mismatch (a332837 secondary review, S17): the producer's H2 contrast has the
    id ``results_record.synthetic_record``'s H2 test reads and every coordinate ``PRIMARY_TESTS["H2"]`` requires
    (estimand, the ``cellA-cellB`` cell, seed, partition, exposure), in a synthetic and a real run; no ``_vs_`` id."""

    from cxr_audit.stageio import evaluation as ev
    from cxr_audit.stageio.contract import ContractError

    report = _s17(monkeypatch, tmp_path, synthetic=synthetic, controls_cfg={"seed": 1}).run()
    eid = rr.synthetic_record()["tests"]["H2"]["estimate"]
    assert ev.h2_estimate_id("test") == eid == "delta_rho.cnxt_grid-cnxt_gap.s17.all.test"
    bad: list[str] = []
    rr._bound_ref({"estimates": report["estimates"]}, eid, "tests/H2", bad, **rr.PRIMARY_TESTS["H2"])
    assert bad == [] and report["estimates"][eid]["cell"] == "cnxt_grid-cnxt_gap"
    assert not any("_vs_" in i for i in report["estimates"])
    monkeypatch.setitem(ev.H2, "seed", 23)                    # a drifted schema seed is refused, never relabelled
    with pytest.raises(ContractError, match="results_record H2 reads seed 23, but S17 evaluates seed 17"):
        ev.h2_estimate_id("test")


def test_estimand9_fields_equal_co_primary_and_the_f6_view_is_benjamini_hochberg():
    w = _world()
    out = _run(w)
    cp = es.co_primary(w["cells"]["cnxt_grid"], w["cells"]["cnxt_gap"], w["draws"])
    ann = out["annotations"][sec.ESTIMAND9_ID]
    assert ann == {"family": "F6", "p_value": pytest.approx(cp.estimand9["p_value"]), "p_value_status": "PROPOSED"}
    members = sorted(rr.FAMILY_SCOPE["F6"])
    p = [out["estimates"][m]["p_value"] if m in out["estimates"] else ann["p_value"] for m in members]
    bh = benjamini_hochberg(p, 0.05, members).to_dict()
    assert out["f6"]["members"] == members and out["f6"]["q"] == rr.BH_Q and out["f6"]["ne_rule"] == rr.NE_RULE
    assert all(out["f6"]["tests"][m]["rejected"] == bh[m]["rejected"] for m in members)
    assert (out["f6"]["status"], out["f6"]["reason"], out["f6"]["n_ok"]) == ("OK", "", 5)
    e9 = out["f6"]["estimand9"]
    assert (e9["id"], e9["status"], e9["direction"]) == (sec.ESTIMAND9_ID, "OK", "positive")
    assert (e9["estimate"], e9["lower"], e9["upper"]) == pytest.approx(
        (cp.estimand9["estimate"], cp.estimand9["lower"], cp.estimand9["upper"]))
    assert e9["interval_excludes_zero"] is cp.estimand9["interval_excludes_zero"] is True


def test_a_two_sided_f6_rejection_of_a_negative_rho_never_reads_as_superiority():
    w = _world()
    rows = w["patients"].size
    y = np.random.default_rng(1).uniform(0, 1, rows)                   # the model misses by 3: rho far below 0
    worse = {t: es.target_errors(t, y, y + 3.0, np.ones(rows, bool), float(y.mean()), float(y.std(ddof=1)),
                                 w["patients"], w["draws"]) for t in TARGETS}
    out = _run(w, cells={**w["cells"], "cnxt_grid": worse})
    e9, test = out["f6"]["estimand9"], out["f6"]["tests"][sec.ESTIMAND9_ID]
    assert test["rejected"] is True and test["p"] == 0.0                 # two-sided: rejected ...
    assert (e9["direction"], e9["interval_excludes_zero"]) == ("negative", False)   # ... but rho < 0: no superiority
    assert e9["upper"] < 0 and "never superiority" in out["f6"]["note"]


def test_crossfit_optimism_is_full_minus_ensemble_with_typed_gaps():
    w = _world()
    cells = {c: w["cells"][c] for c in ("cnxt_grid", "cnxt_gap", "rn50_gap")}            # rn50_grid absent
    ens = {c: w["errs"](NOISE[c] * 1.4) for c in ("cnxt_grid", "cnxt_gap", "rn50_grid")}  # no rn50_gap ensemble
    out = _run(w, cells=cells, errors_ens_by_cell=ens)
    e = out["estimates"]["crossfit_optimism.cnxt_grid.s17.all.test"]
    ref = es.linear_contrast({"f": cells["cnxt_grid"], "e": ens["cnxt_grid"]}, {"f": 1.0, "e": -1.0}, w["draws"])
    assert e["status"] == "OK" and e["value"] == pytest.approx(ref.interval.estimate) and e["value"] > 0
    assert e["family"] == "F7" and e["p_value"] == pytest.approx(bootstrap_p_value(ref.replicates, 0.0))
    gap = out["estimates"]["crossfit_optimism.rn50_gap.s17.all.test"]
    assert (gap["status"], gap["reason"], gap["family"], gap["value"]) == ("NE", "missing_ensemble_reconstruction",
                                                                           "F7", None)
    assert out["estimates"]["crossfit_optimism.rn50_grid.s17.all.test"]["reason"] == "missing_cell:rn50_grid"
    none = _run(w)
    assert none["pieces"][SE + "crossfit_optimism"]["status"] == "NOT_RUN"
    assert none["pieces"][SE + "crossfit_optimism"]["holds"] == [sec.PENDING_S17_INPUTS]
    assert not any(k.startswith("crossfit_optimism.") for k in none["estimates"])


def test_rho_rmse_and_the_pretraining_contrast():
    w = _world()
    out = _run(w)
    for c in CELLS:
        e = out["estimates"][f"rho_rmse.{c}.s17.all.test"]
        assert e["value"] == pytest.approx(es.primary_rho(w["cells"][c], w["draws"], loss="rmse").interval.estimate)
        assert (e["exposure"], e["family"], e["p_value"]) == ("secondary", None, None)
    pre = out["estimates"][sec.PRETRAINING_ID]
    ref = es.linear_contrast({c: w["cells"][c] for c in ("rn50_gap", sec.V3REF)}, {"rn50_gap": 1.0, sec.V3REF: -1.0},
                             w["draws"])
    assert pre["value"] == pytest.approx(ref.interval.estimate) and pre["cell"] == f"rn50_gap-{sec.V3REF}"
    assert (pre["exposure"], pre["family"], pre["p_value"]) == ("descriptive", None, None)


def test_five_seed_summaries_and_seed_paired_contrasts():
    w = _world()
    seeds = _seeds(w)
    out = _run(w, errors_by_seed=seeds)
    every = {17: w["cells"], **seeds}
    for c in rr.FACTORIAL:
        x = np.array([es.primary_rho(every[s][c], w["draws"]).interval.estimate for s in sec.SEEDS])
        got = [out["estimates"][f"rho_seed_{st}.{c}.sall.all.test"]["value"] for st in sec.SEED_STATS]
        assert got == pytest.approx([x.mean(), x.std(ddof=1), x.max() - x.min()])
        assert {out["estimates"][f"rho_seed_{st}.{c}.sall.all.test"]["exposure"] for st in sec.SEED_STATS} == {
            "descriptive"}                                                  # §13.3: seed variance is descriptive
        assert f"rho.{c}.s17.all.test" not in out["estimates"]              # seed 17 is S17's own estimate
        for s in rr.STABILITY_SEEDS:                                        # §3.3 estimand 4: each seed, interval
            ref, e = es.primary_rho(every[s][c], w["draws"]), out["estimates"][f"rho.{c}.s{s}.all.test"]
            assert (e["status"], e["estimand"], e["cell"], e["seed"], e["partition"], e["exposure"], e["family"]) == (
                "OK", "rho", c, s, "test", "descriptive", None)
            assert (e["value"], e["ci"]["lower"], e["ci"]["upper"]) == pytest.approx(
                (ref.interval.estimate, ref.lower, ref.interval.upper))
            assert e["ci"]["replicates"] == rr.frozen_bootstrap()["replicates"] and e["p_value"] is None
        fam = np.array([es.primary_rho(every[s][c], w["draws"]).per_family["band"] for s in sec.SEEDS])
        assert out["estimates"][f"rho_family_seed_mean.{c}.sall.all.test.band"]["value"] == pytest.approx(fam.mean())
    weights = sec.F6_WEIGHTS["delta_rho.cnxt_grid-rn50_grid.s17.all.test"]
    d = [es.linear_contrast({c: every[s][c] for c in weights}, weights, w["draws"]).interval.estimate for s in sec.SEEDS]
    paired = out["seed_paired_contrasts"]["delta_rho.cnxt_grid-rn50_grid.sall.all.test"]
    assert paired["status"] == "OK" and paired["mean"] == pytest.approx(np.mean(d))
    assert paired["sd"] == pytest.approx(np.std(d, ddof=1)) and set(paired["per_seed"]) == {str(s) for s in sec.SEEDS}
    partial = _run(w, errors_by_seed={s: v for s, v in seeds.items() if s != 101})
    e = partial["estimates"]["rho_seed_sd.cnxt_grid.sall.all.test"]
    assert (e["status"], e["reason"], e["value"]) == ("NE", "missing_seed:101", None)
    e = partial["estimates"]["rho.cnxt_grid.s101.all.test"]
    assert (e["status"], e["reason"], e["value"], e["seed"]) == ("NE", "missing_seed:101", None, 101)
    with pytest.raises(ValueError, match="seeds"):
        _run(w, errors_by_seed={17: w["cells"]})


def _control_world(n_tr=80, n_pat=60):
    rng = np.random.default_rng(11)
    W = rng.normal(size=(5, len(TARGETS))) * 0.1
    A_tr, A_te = rng.normal(size=(n_tr, 5)), rng.normal(size=(2 * n_pat, 5))
    B_tr = A_tr @ W + 0.05 * rng.normal(size=(n_tr, len(TARGETS)))
    B_te = A_te @ W + 0.05 * rng.normal(size=(2 * n_pat, len(TARGETS)))
    patients = np.repeat(np.arange(n_pat), 2)
    draws = make_draws(patients)
    inp = sec.PermutedBInputs(A_train=A_tr, B_train=B_tr, M_train=np.ones_like(B_tr, bool), groups=np.arange(n_tr),
                              kinds=["fraction"] * len(TARGETS), targets=TARGETS, A_test=A_te, B_test=B_te,
                              M_test=np.ones_like(B_te, bool), patients_test=patients)
    return inp, patients, draws


def test_controls_reproduce_audits_controls(monkeypatch):
    from cxr_audit.transition.ridge import fit_transition

    inp, patients, draws = _control_world()
    true_t = fit_transition(inp.A_train, inp.B_train, inp.M_train, inp.groups, inp.kinds)
    pred = true_t.predict_scores(inp.A_test)
    errs = {t: es.target_errors(t, inp.B_test[:, j], pred[:, j], inp.M_test[:, j], float(inp.B_train[:, j].mean()),
                                float(inp.B_train[:, j].std(ddof=1)), patients, draws) for j, t in enumerate(TARGETS)}
    observed = es.primary_rho(errs, draws).interval.estimate
    assert sec.permuted_b_rho_fn(inp, draws)(true_t) == pytest.approx(observed)       # the wiring of evaluate_stage

    monkeypatch.setattr(controls, "random_encoder", lambda cell, n_heads, seed=controls.CONTROL_SEED: (cell, n_heads,
                                                                                                         seed))
    enc = sec.EncoderInputs(n_heads=3, rho_fn=lambda m: {"rho": 0.01 * m[1], "per_family": {
        "union": 0.02, "centroid": float("nan"), "band": -0.01}})
    d = np.array([0] * 30 + [1] * 10)

    def chain(x):
        return {"positives_first10": float(x[:10].sum()), "ne_stat": float("nan")}

    lab = sec.LabelInputs(decisions=d, chain_fn=chain, observed={"positives_first10": 3.0})
    out = sec.secondary_stage(split="test", errors_by_cell={"cnxt_grid": errs, "cnxt_gap": errs}, draws=draws,
                              n={"patients": 60, "rows": 120}, synthetic=True, controls_cfg=FAST_CFG,
                              control_inputs={"cnxt_grid": sec.ControlInputs(encoder=enc, permuted_b=inp, labels=lab)})
    got = out["controls"]["cnxt_grid"]
    direct_b = controls.permuted_b_control(inp.A_train, inp.B_train, inp.M_train, inp.groups, inp.kinds,
                                           rho_fn=sec.permuted_b_rho_fn(inp, draws), observed=observed,
                                           n_permutations=4, seed=controls.CONTROL_SEED)
    assert got["permuted_b_transition"]["null"] == direct_b.to_dict()
    assert got["permuted_b_transition"]["status"] == "OK" and got["permuted_b_transition"]["n_permutations"] == 4
    direct_l = controls.permuted_label_control(d, chain_fn=chain, observed=lab.observed, n_permutations=6,
                                               seed=controls.CONTROL_SEED)
    assert got["permuted_label_rules"]["null"] == {k: v.to_dict() for k, v in direct_l.items()}
    assert got["permuted_label_rules"]["null"]["ne_stat"]["n_valid"] == 0
    direct_e = controls.random_encoder_control("cnxt_grid", 3, rho_fn=lambda m: enc.rho_fn(m)["rho"],
                                               seed=controls.CONTROL_SEED)
    rec = got["randomly_initialized_encoder"]
    assert rec["rho"] == pytest.approx(direct_e["rho"]) == pytest.approx(0.03)
    assert rec["seed"] == controls.CONTROL_SEED == out["control_settings"]["seed"]
    assert rec["per_family"] == {"union": 0.02, "centroid": None, "band": -0.01}     # §13.5.5 per-family reductions
    trained = es.primary_rho(errs, draws)
    assert rec["observed"] == pytest.approx(observed)
    assert rec["observed_per_family"] == pytest.approx(trained.per_family)
    for name in ("randomly_initialized_encoder", "permuted_b_transition", "permuted_label_rules"):
        assert out["controls"]["cnxt_gap"][name] == {"status": "NOT_RUN", "holds": [sec.PENDING_S17_INPUTS]}
    assert set(out["controls"]) == {"cnxt_grid", "cnxt_gap"}
    from cxr_audit.stageio.contract import ContractError

    fams = {"union": 0.1, "centroid": 0.2, "band": 0.3}
    for bad, match in ((0.5, "per-family reductions"),                                     # a bare rho
                       ({"rho": 0.5, "per_family": {**fams, "extra": 0.1}}, r"unknown families \['extra'\]"),
                       ({"rho": 0.5, "per_family": {"union": 0.1, "band": 0.3}}, r"missing families \['centroid'\]"),
                       ({"rho": 0.5, "per_family": {**fams, "band": "0.3"}}, r"per_family\['band'\] must be a number"),
                       ({"rho": 0.5, "per_family": {**fams, "band": None}}, r"per_family\['band'\] must be a number"),
                       ({"rho": "0.5", "per_family": fams}, "rho must be a number")):
        with pytest.raises(ContractError, match=match):
            sec.secondary_stage(split="test", errors_by_cell={"cnxt_grid": errs}, draws=draws,
                                n={"patients": 60, "rows": 120}, synthetic=True, controls_cfg=FAST_CFG,
                                control_inputs={"cnxt_grid": sec.ControlInputs(
                                    encoder=sec.EncoderInputs(n_heads=3, rho_fn=lambda m, r=bad: r))})


def test_controls_follow_the_frozen_config_and_refuse_another_seed():
    from cxr_audit.stageio.contract import ContractError

    frozen_settings = {"seed": 20260924, "permuted_b": 200, "permuted_labels": 200}
    assert sec.control_settings(CONTROLS_CFG, synthetic=False) == frozen_settings
    assert (controls.CONTROL_SEED, controls.N_PERMUTATIONS, sec.SPEC_PERMUTATIONS) == (20260924, 200, 200)
    with pytest.raises(ContractError, match="controls seed"):
        sec.control_settings({**CONTROLS_CFG, "seed": 1}, synthetic=True)
    with pytest.raises(ContractError, match="randomly initialized"):
        sec.control_settings({**CONTROLS_CFG, "randomly_initialized_encoder": False}, synthetic=True)
    for bad in ({}, None, {**CONTROLS_CFG, "permuted_b_transition": {}}, {**CONTROLS_CFG, "seed": "20260924"},
                {**CONTROLS_CFG, "permuted_label_rules": {"permutations": True}}):
        with pytest.raises(ContractError, match="audits.yaml controls"):
            sec.control_settings(bad, synthetic=True)
    assert sec.control_settings(FAST_CFG, synthetic=True)["permuted_b"] == 4       # a synthetic run may shorten
    with pytest.raises(ContractError, match="200 of SPEC"):                         # a real run may not (§13.5.5)
        sec.control_settings(FAST_CFG, synthetic=False)
    enc = {"cnxt_grid": sec.ControlInputs(encoder=sec.EncoderInputs(1, lambda m: {}))}
    for split, synthetic, inputs in (("test", False, enc), ("external_rsna", True, enc), ("test", True, None),
                                     ("test", True, {"cnxt_grid": sec.ControlInputs()})):
        assert sec.checked_control_settings(None, split=split, synthetic=synthetic, control_inputs=inputs) is None
    with pytest.raises(ContractError):                                        # read only with inputs passed
        sec.checked_control_settings(None, split="test", synthetic=True, control_inputs=enc)


def test_real_mode_computes_nothing_and_itemizes_every_hold(monkeypatch):
    w = _world(n_pat=40)

    def boom(*args, **kwargs):
        raise AssertionError("computed in a real run")

    for name in ("linear_contrast", "target_errors", "bootstrap_p_value", "benjamini_hochberg", "control_settings"):
        monkeypatch.setattr(sec, name, boom)
    for name in ("random_encoder_control", "permuted_b_control", "permuted_label_control"):
        monkeypatch.setattr(controls, name, boom)
    out = _run(w, synthetic=False, cfg={"seed": 1}, errors_ens_by_cell=w["cells"], errors_by_seed=_seeds(w),
               control_inputs={"cnxt_grid": sec.ControlInputs(encoder=sec.EncoderInputs(1, boom))})
    assert out["synthetic"] is False and out["estimates"] == {} and out["annotations"] == {}
    assert out["f6"] is None and out["controls"] is None and out["seed_paired_contrasts"] is None
    assert out["control_settings"] is None                       # a malformed config is never read in a real run
    pieces = out["pieces"]
    assert out["not_run"] == [p.name for p in sec.PIECES if p.name != SE + "f3_external_transport"]
    assert pieces[SE + "f3_external_transport"]["status"] == "NOT_APPLICABLE"
    assert all(PENDING_A7_FAMILY_SCOPE in r["holds"] for r in pieces.values() if r["status"] == "NOT_RUN")
    for name in ("f1_ridge_vs_mean", "f2_ridge_vs_nonlinear"):
        assert {PENDING_D_F12, PENDING_A7_FAMILY_SCOPE} <= set(pieces[SE + name]["holds"])
        assert pieces[SE + name]["family_dependent"] is True
    for name in ("f4_discretizers", "f5_rule_policy"):
        assert pieces[SE + name]["holds"] == [PENDING_A7_FAMILY_SCOPE] and pieces[SE + name]["family_dependent"]
    for name in FIXED:                                           # queue item 5: every piece waits for the A7 scope
        assert pieces[SE + name]["holds"] == [PENDING_A7_FAMILY_SCOPE, sec.PENDING_REAL_MODE_RELEASE]
        assert pieces[SE + name]["family_dependent"] is False
    assert pieces[SE + "encoder_training_optimism"]["holds"] == [sec.PENDING_S17_INPUTS, PENDING_A7_FAMILY_SCOPE]
    assert pieces[SC + "randomly_initialized_encoder"]["holds"] == [PENDING_A7_FAMILY_SCOPE, sec.PENDING_A7_CONTROL_SEED,
                                                                   sec.PENDING_REAL_MODE_RELEASE]
    assert pieces[SC + "permuted_b_transition"]["holds"] == [PENDING_A7_FAMILY_SCOPE, sec.PENDING_A7_CONTROL_SEED,
                                                            sec.PENDING_REAL_MODE_RELEASE, sec.PENDING_S17_INPUTS]
    f6 = pieces[SE + "f6_key_secondary_tests"]                   # estimand 9 is co_primary's, never held here
    assert f6["ids"] == sorted(set(rr.FAMILY_SCOPE["F6"]) - {sec.ESTIMAND9_ID}) and sec.ESTIMAND9_ID not in f6["ids"]
    assert "co_primary.estimand9 reports it with its p-value in every mode" in f6["note"] and sec.ESTIMAND9_ID in f6["note"]
    assert "p-value only when this piece runs" in f6["note"]          # S17's own estimate: no p-value in a real run
    assert "PROPOSED (PI decision recorded 2026-10-22, final HG-8 pending)" in f6["detail"]
    assert "PROPOSED (PI decision recorded 2026-10-22, final HG-8 pending)" in pieces[SE + "crossfit_optimism"]["detail"]
    assert "fixed by SPEC §13.3 (L1616" not in f6["detail"]
    assert pieces[SE + "crossfit_optimism"]["ids"] == sorted(rr.FAMILY_SCOPE["F7"])
    assert all(set(r["holds"]) <= set(sec.HOLDS) and r["source"] for r in pieces.values())
    json.dumps(out)
    ext = _run(w, split="external_rsna", synthetic=False)
    assert ext["pieces"][SE + "f3_external_transport"]["holds"] == [PENDING_A7_FAMILY_SCOPE]
    assert ext["pieces"][SE + "f6_key_secondary_tests"]["status"] == "NOT_APPLICABLE"
    assert ext["pieces"][SE + "rho_rmse"]["holds"] == [PENDING_A7_FAMILY_SCOPE, sec.PENDING_REAL_MODE_RELEASE]
    assert ext["estimates"] == {}


def test_a_release_never_drops_a_hold_and_waits_for_the_a7_family_scope(monkeypatch):
    w = _world(n_pat=40)
    released = {SE + "rho_rmse", SE + "f1_ridge_vs_mean", SC + "randomly_initialized_encoder"}
    monkeypatch.setattr(sec, "RELEASED_IN_REAL_MODE", frozenset(released))
    out = _run(w, synthetic=False, cfg=None)
    assert out["estimates"] == {} and out["control_settings"] is None              # queue item 5 still holds
    assert out["pieces"][SE + "rho_rmse"]["holds"] == [PENDING_A7_FAMILY_SCOPE]
    assert not sec.wants(SE + "rho_rmse", split="test", synthetic=False)
    monkeypatch.setattr(sec, "REAL_RUN_AWAITS_A7_FAMILY_SCOPE", False)               # once the PI answers
    out = _run(w, synthetic=False, cfg=None,
               control_inputs={"cnxt_grid": sec.ControlInputs(encoder=sec.EncoderInputs(1, _boom))})
    assert set(out["estimates"]) == {f"rho_rmse.{c}.s17.all.test" for c in CELLS}
    assert out["pieces"][SE + "f1_ridge_vs_mean"]["status"] == "NOT_RUN"           # held in every mode
    enc = out["pieces"][SC + "randomly_initialized_encoder"]                         # released, open item kept
    assert (enc["status"], enc["holds"]) == ("NOT_RUN", [sec.PENDING_A7_CONTROL_SEED])
    assert out["control_settings"] is None and out["controls"] is None
    assert out["pieces"][SE + "crossfit_optimism"]["holds"] == [sec.PENDING_REAL_MODE_RELEASE, sec.PENDING_S17_INPUTS]
    assert sec.wants(SE + "rho_rmse", split="test", synthetic=False)
    assert not sec.wants(SE + "crossfit_optimism", split="test", synthetic=False)
    assert sec.wants(SE + "crossfit_optimism", split="test", synthetic=True)
    assert not sec.wants(SE + "f6_key_secondary_tests", split="external_rsna", synthetic=True)


def test_frozen_seeds_make_runs_deterministic():
    def once():
        w = _world(seed=3)
        lab = sec.LabelInputs(decisions=np.array([0] * 20 + [1] * 5), chain_fn=lambda x: {"s": float(x[:5].sum())})
        out = _run(w, errors_ens_by_cell={c: w["errs"](0.1) for c in rr.FACTORIAL}, errors_by_seed=_seeds(w),
                   control_inputs={"cnxt_grid": sec.ControlInputs(labels=lab)})
        return json.dumps(out, sort_keys=True), w["draws"].seed, out["control_settings"]["seed"]

    a, b = once(), once()
    assert a == b and a[1:] == (BOOTSTRAP_SEED, controls.CONTROL_SEED) == (20260906, 20260924)


def test_too_few_patients_and_withdrawn_aggregates_propagate_ne():
    patients = np.array([0, 1, 2])
    draws = make_draws(patients)
    obs, y = np.array([True, False, False]), np.zeros(3)
    errs = {t: es.target_errors(t, y, y + 0.2, obs, 1.0, 1.0, patients, draws)
            for t in ("box_union_fraction", "box_band_top_fraction")}
    by_cell = {c: errs for c in CELLS}
    n = {"patients": 3, "rows": 3}
    out = sec.secondary_stage(split="test", errors_by_cell=by_cell, draws=draws, n=n, synthetic=True,
                              controls_cfg=FAST_CFG, errors_ens_by_cell=by_cell,
                              errors_by_seed={s: by_cell for s in rr.STABILITY_SEEDS})
    for eid in [*sec.F6_WEIGHTS, *rr.FAMILY_SCOPE["F7"], sec.PRETRAINING_ID, "rho_rmse.cnxt_grid.s17.all.test"]:
        e = out["estimates"][eid]
        assert (e["status"], e["value"], e["ci"], e["p_value"]) == ("NE", None, None, None)
        assert e["reason"] == "fewer_than_95_percent_valid_replicates"
    assert out["estimates"]["delta_rho.cnxt_gap-rn50_gap.s17.all.test"]["family"] == "F6"
    assert out["annotations"][sec.ESTIMAND9_ID] == {"family": "F6", "p_value": None, "p_value_status": None}
    assert not any(t["rejected"] for t in out["f6"]["tests"].values())
    assert all(t["p"] is None and t["present"] for t in out["f6"]["tests"].values())
    f6 = out["f6"]                                                           # no OK member: the view is NE
    assert (f6["status"], f6["reason"], f6["n_ok"]) == ("NE", "no_member_with_a_p_value", 0)
    assert (f6["estimand9"]["status"], f6["estimand9"]["direction"], f6["estimand9"]["interval_excludes_zero"]) == (
        "NE", None, None) and f6["estimand9"]["reason"] == "fewer_than_95_percent_valid_replicates"

    one = {"box_union_fraction": errs["box_union_fraction"]}                          # one family: withdrawn
    out = sec.secondary_stage(split="test", errors_by_cell={c: one for c in CELLS}, draws=draws, n=n, synthetic=True,
                              controls_cfg=FAST_CFG, errors_by_seed={s: {c: one for c in CELLS}
                                                                     for s in rr.STABILITY_SEEDS})
    e = out["estimates"]["interaction_rho.factorial.s17.all.test"]
    assert (e["status"], e["reason"]) == ("NE", "fewer_than_two_estimable_families_or_targets")
    e = out["estimates"]["rho_seed_mean.cnxt_grid.sall.all.test"]
    assert (e["status"], e["reason"]) == ("NE", "not_estimable_at_seed:17,23,42,101,202")
    assert out["seed_paired_contrasts"]["interaction_rho.factorial.sall.all.test"]["status"] == "NE"


def test_two_cell_synthetic_run_matches_the_proposed_e2e_hook():
    w = _world(cells=("cnxt_grid", "cnxt_gap"))
    out = _run(w, errors_ens_by_cell={c: w["errs"](0.1) for c in ("cnxt_grid", "cnxt_gap")})
    assert out["not_run"] == [SE + n for n in ("encoder_training_optimism", "seed_variance",
                                               "pretraining_seed_variance", "f1_ridge_vs_mean",
                                               "f2_ridge_vs_nonlinear", "f4_discretizers", "f5_rule_policy")] + [
        SC + n for n in ("randomly_initialized_encoder", "permuted_b_transition", "permuted_label_rules")]
    est = out["estimates"]
    assert est["crossfit_optimism.cnxt_grid.s17.all.test"]["status"] == "OK"
    assert est["delta_rho.cnxt_grid-rn50_grid.s17.all.test"]["reason"] == "missing_cell:rn50_grid"
    assert est[sec.PRETRAINING_ID]["reason"] == f"missing_cell:rn50_gap,{sec.V3REF}"
    assert out["annotations"][sec.ESTIMAND9_ID]["family"] == "F6" and out["controls"] is None
    assert (out["f6"]["status"], out["f6"]["n_ok"]) == ("OK", 1)          # only estimand 9 has its cells
    syn_ext = _run(w, split="external_rsna")
    assert set(syn_ext["estimates"]) == {f"rho_rmse.{c}.s17.all.external_rsna" for c in ("cnxt_grid", "cnxt_gap")}


# --- the hook in stageio.evaluation.evaluate_stage, on fakes (no run root, no sealed markers) ----------------------

EXPECTED_NOT_RUN = [SE + n for n in ("encoder_training_optimism", "seed_variance", "pretraining_seed_variance",
                                     "f1_ridge_vs_mean", "f2_ridge_vs_nonlinear", "f4_discretizers", "f5_rule_policy")
                    ] + [SC + n for n in ("randomly_initialized_encoder", "permuted_b_transition",
                                          "permuted_label_rules")]
HOOK_CELLS = ("cnxt_grid", "cnxt_gap")
UNION = TARGETS.index("box_union_fraction")


def presence_ids(cells, split="test"):
    """The descriptive presence-reference ids S17 writes for ``cells`` (PI FINAL 1426)."""

    out = set()
    for c in cells:
        tail = f"{c}.s17.all.{split}"
        out |= {f"presence_reference.rho.{tail}",
                *(f"presence_reference.rho_family.{tail}.{f}" for f in es.PRIMARY_FAMILIES),
                *(f"presence_reference.{m}.{tail}.{t}" for m in ("mae_ridge", "mae_reference") for t in TARGETS)}
    return out


def presence_logit(values):
    """The default fake core logit: positive exactly where the union fraction is non-zero."""

    return np.where(np.asarray(values)[:, UNION] > 0, 3.0, -3.0)


def _s17(monkeypatch, tmp_path, *, synthetic, unbound=(), nan_target=None, cells=HOOK_CELLS, controls_cfg=None,
         ens_rows=None, presence=None):
    """``evaluate_stage`` on two cells with no heads and no audits: the frozen reads and the marker binding are faked
    and recorded (FROZEN_RULES binds every B-hat^ens but those of ``unbound``); the full-train and B-hat^ens
    reconstructions are synthetic frames (the ensemble in reverse order; ``ens_rows`` "drop" drops its last row, "extra"
    adds a row); ``loop`` records each per-cell iteration. The real ``_binds`` and ``frozen`` are tested on a tmp marker
    below.

    The presence reference reads fakes of its frozen inputs: the thresholds (``CORE_HEAD`` at temperature 1 and
    threshold 0.5 in the fits ``presence["core_fits"]``), the allocations (train, outer fold ``i % 5``) and the bound
    decision tables of :func:`cxr_audit.stageio.freeze.frozen_latent_table` (recorded in ``lat``). Fold ``k``'s train
    table gives its own fold's rows ``presence["train_logit"]`` of their train B and every other row its negation, so a
    decision read from the wrong fold changes; ``presence["absent"]`` maps a fold to the train rows its table lacks,
    ``presence["reverse"]`` reverses each table's row order, and ``presence["unobserved"]`` masks train rows on every
    target. The full-train test table gives ``presence["test_logit"]`` of the test B (:func:`presence_logit` by
    default)."""

    from types import SimpleNamespace

    import pandas as pd

    from cxr_audit import config
    from cxr_audit.provenance import gating
    from cxr_audit.stageio import evaluation as ev
    from cxr_audit.stageio.contract import OBSERVED, BTable, FeatureSpec, YTable

    rng = np.random.default_rng(5)
    feats = tuple(FeatureSpec(t, "f", None, "float64", "fraction", "", "identity", "", "", None, {}) for t in TARGETS)

    def table(n, prefix, part):
        vals = rng.uniform(0, 1, (n, len(TARGETS))) * (rng.uniform(size=(n, len(TARGETS))) < 0.5)
        return BTable("synthetic", tuple(f"{prefix}{i}" for i in range(n)), np.repeat(np.arange(n // 2), 2),
                      np.array([part] * n), feats, vals, np.full(vals.shape, OBSERVED, dtype=object))

    B_te, B_tr = table(160, "te", "test"), table(60, "tr", "train")

    def recon(cell, seed, cohort):
        return tmp_path / "recon" / cell / f"seed{seed}" / f"{cohort}.parquet"

    frames = {}
    for k, cell in enumerate(cells):
        (tmp_path / "transitions" / cell / "seed17" / "full").mkdir(parents=True, exist_ok=True)
        (tmp_path / "transitions" / cell / "seed17" / "full" / "transition.npz").touch()
        recon(cell, 17, "test").parent.mkdir(parents=True, exist_ok=True)
        recon(cell, 17, "test").touch()
        full = B_te.values + rng.normal(scale=0.03 * (k + 1), size=B_te.values.shape)
        ens = B_te.values + rng.normal(scale=0.06 * (k + 1), size=B_te.values.shape)
        if nan_target is not None:
            ens[:, TARGETS.index(nan_target)] = np.nan
        frames[str(recon(cell, 17, "test"))] = pd.DataFrame({"sample_id": B_te.sample_ids,
                                                             **dict(zip(TARGETS, full.T, strict=True))})
        keep = slice(1, None) if ens_rows == "drop" else slice(None)
        ens_frame = pd.DataFrame({"sample_id": B_te.sample_ids[::-1][keep],
                                  **dict(zip(TARGETS, ens[::-1][keep].T, strict=True))})
        if ens_rows == "extra":
            ens_frame = pd.concat([ens_frame, ens_frame.iloc[:1].assign(sample_id="te_extra")], ignore_index=True)
        frames[str(recon(cell, 17, "test_ens"))] = ens_frame
    from cxr_audit.stageio.common import CORE_HEAD
    from cxr_audit.stageio.contract import NOT_APPLICABLE
    from cxr_audit.stageio.fitting import FITS

    pk = {"core_fits": FITS, "train_logit": presence_logit, "test_logit": presence_logit, "absent": {},
          "reverse": False, "unobserved": (), **(presence or {})}

    def thresholds(cell, seed):
        return tmp_path / "thresholds" / cell / f"seed{seed}" / "thresholds.json"

    tr_ids = list(B_tr.sample_ids)
    tr_folds = np.arange(len(tr_ids)) % 5
    fold_of = dict(zip(tr_ids, tr_folds, strict=True))
    B_tr.states[list(pk["unobserved"]), :] = NOT_APPLICABLE
    jsons, tables, lat = {}, {}, []

    def table(cell, fit, part, ids, logits):
        return SimpleNamespace(cell_id=cell, fit_id=fit, partition=part, sample_ids=tuple(ids),
                               A=np.zeros((len(ids), 1)), logits=np.asarray(logits, dtype=np.float64)[:, None],
                               heads=(CORE_HEAD,))

    for cell in cells:
        jsons[str(thresholds(cell, 17))] = {"fits": {f: {CORE_HEAD: {"temperature": 1.0, "threshold": 0.5}}
                                                     for f in pk["core_fits"]}}
        for k in range(5):
            logit = np.where(tr_folds == k, 1.0, -1.0) * pk["train_logit"](B_tr.values)
            keep = [i for i in range(len(tr_ids)) if i not in pk["absent"].get(k, ())]
            keep = keep[::-1] if pk["reverse"] else keep
            tables[(cell, f"fold{k}", "train")] = table(cell, f"fold{k}", "train", [tr_ids[i] for i in keep],
                                                        logit[keep])
        tables[(cell, "full", "test")] = table(cell, "full", "test", B_te.sample_ids, pk["test_logit"](B_te.values))

    def latent_table(ctx, cell, seed, fit, partition, marker):
        lat.append((cell, seed, fit, partition, marker))
        return tables[(cell, fit, partition)]

    def allocations(layout, allow_synthetic):
        def rows(ids):
            return SimpleNamespace(split=np.array(["train"] * len(ids)), outer_fold=np.array([fold_of[i] for i in ids]))
        return SimpleNamespace(rows=rows)

    monkeypatch.setattr(ev, "frozen_latent_table", latent_table)
    monkeypatch.setattr(ev, "latent_files", lambda ctx, cell, seed, fit, part: (
        tmp_path / "formal" / cell / f"seed{seed}" / fit / f"A_{part}.parquet",))
    monkeypatch.setattr(ev, "read_json", lambda path: jsons[str(path)])
    monkeypatch.setattr(ev, "bound_sha", lambda ctx, path, marker: "0" * 64)
    monkeypatch.setattr(ev, "read_allocations", allocations)
    reads, binds, loop = [], [], []
    ctx = SimpleNamespace(root=tmp_path, synthetic=synthetic, registry=SimpleNamespace(primary_target_set=TARGETS),
                          layout=SimpleNamespace(reconstructed=recon, metrics=lambda s: tmp_path / "metrics" / s,
                                                 thresholds=thresholds))
    audits = {"controls": CONTROLS_CFG if controls_cfg is None else controls_cfg, "decision_span": {"cells": []},
              "etm": {"flip_consistency_diagnostic": False, "cells": []}}
    Y = YTable("synthetic", B_te.sample_ids, B_te.partitions, (), np.zeros((160, 0)), np.zeros((160, 0), dtype=object))
    monkeypatch.setattr(ev, "context", lambda options: ctx)
    monkeypatch.setattr(gating, "require_partition_access", lambda *a, **k: ())
    monkeypatch.setattr(config, "load_v4", lambda name, root=None: audits)
    monkeypatch.setattr(ev, "read_b_table", lambda layout, dataset, parts, **k: B_te if parts == ["test"] else B_tr)
    monkeypatch.setattr(ev, "read_y_table", lambda *a, **k: Y)
    monkeypatch.setattr(ev, "manifest_heads", lambda ctx: loop.append(1) or [])   # called once per cell iteration
    monkeypatch.setattr(ev, "heads_in_scope", lambda cell, seed, heads: [])
    monkeypatch.setattr(ev, "frozen", lambda ctx, path, marker: reads.append((str(path), marker)) or path)
    monkeypatch.setattr(ev, "_binds", lambda ctx, path, marker: binds.append((str(path), marker))
                        or not any(c in Path(path).parts for c in unbound))
    monkeypatch.setattr(ev, "read_frame", lambda path: frames[str(path)].copy())

    def run():
        ev.evaluate_stage(split="test")
        return json.loads((tmp_path / "metrics" / "test" / "evaluation.json").read_text(encoding="utf-8"))

    draws = make_draws(B_te.patient_ids)

    def errs(cohort, cell):
        f = frames[str(recon(cell, 17, cohort))].set_index("sample_id").loc[list(B_te.sample_ids)]
        out = {}
        for j, t in enumerate(TARGETS):
            obs = B_tr.values[:, j]
            if np.isfinite(f[t]).all():
                out[t] = es.target_errors(t, B_te.values[:, j], f[t].to_numpy(), B_te.M[:, j], float(obs.mean()),
                                          float(obs.std(ddof=1)), B_te.patient_ids, draws)
        return out

    return SimpleNamespace(run=run, reads=reads, binds=binds, loop=loop, draws=draws, errs=errs, ev=ev, B_tr=B_tr,
                           B_te=B_te, tr_ids=tr_ids, tr_folds=tr_folds, lat=lat)


def _boom(*args, **kwargs):
    raise AssertionError("computed in a real run")


def test_evaluate_stage_real_run_reads_no_ensemble_and_computes_no_secondary_piece(monkeypatch, tmp_path):
    from cxr_audit.provenance.gating import FROZEN_RULES

    h = _s17(monkeypatch, tmp_path, synthetic=False, controls_cfg={"seed": 1})    # malformed, and never read
    for name in ("linear_contrast", "target_errors", "bootstrap_p_value", "benjamini_hochberg", "control_settings"):
        monkeypatch.setattr(sec, name, _boom)                 # secondary's own references only
    assert not sec.RELEASED_IN_REAL_MODE and sec.REAL_RUN_AWAITS_A7_FAMILY_SCOPE
    assert not any(sec.wants(p.name, split=s, synthetic=False) for p in sec.PIECES
                   for s in ("test", "external_rsna", "external_mimic", "validation_select"))
    report = h.run()
    assert h.binds == [] and not any("_ens" in path for path, _ in h.reads)
    assert {marker for _, marker in h.reads} == {FROZEN_RULES}
    assert set(report["estimates"]) == {"rho.cnxt_grid.s17.all.test", "rho.cnxt_gap.s17.all.test",
                                        "delta_rho.cnxt_grid-cnxt_gap.s17.all.test", *presence_ids(HOOK_CELLS)}
    e9 = report["estimates"][sec.ESTIMAND9_ID]
    assert (e9["family"], e9["p_value"], e9["p_value_status"]) == (None, None, None)
    assert report["co_primary"]["estimand9"]["family"] == "F6"          # co_primary carries estimand 9 ...
    assert report["not_run"] == ["attribution", *(p.name for p in sec.PIECES if p.name != SE + "f3_external_transport")]
    secondary = report["secondary"]
    assert sec.ESTIMAND9_ID not in secondary["pieces"][SE + "f6_key_secondary_tests"]["ids"]   # ... never held here
    assert secondary["f6"] is None and secondary["controls"] is None and secondary["seed_paired_contrasts"] is None
    assert not any(p["status"] == "OK" for p in secondary["pieces"].values())
    for name in FIXED:                                        # B-hat^ens is not read before a release: not passed
        unpassed = name in ("crossfit_optimism", "seed_variance")
        assert secondary["pieces"][SE + name]["holds"] == [PENDING_A7_FAMILY_SCOPE, sec.PENDING_REAL_MODE_RELEASE,
                                                           *([sec.PENDING_S17_INPUTS] if unpassed else [])]
    assert secondary["control_settings"] is None


def test_evaluate_stage_passes_no_control_inputs_so_it_never_reads_the_control_settings(monkeypatch, tmp_path):
    h = _s17(monkeypatch, tmp_path, synthetic=True, controls_cfg={"seed": 1})     # malformed, and never read
    monkeypatch.setattr(sec, "control_settings", _boom)
    report = h.run()
    assert report["secondary"]["control_settings"] is None and report["secondary"]["controls"] is None
    assert all(report["secondary"]["pieces"][SC + n]["holds"] == [sec.PENDING_S17_INPUTS]
               for n in ("randomly_initialized_encoder", "permuted_b_transition", "permuted_label_rules"))


def test_a_bad_control_setting_with_control_inputs_refuses_before_any_computation(monkeypatch):
    from cxr_audit.stageio.contract import ContractError

    w = _world(n_pat=40)
    for name in ("linear_contrast", "bootstrap_p_value", "benjamini_hochberg"):
        monkeypatch.setattr(sec, name, _boom)
    inputs = {"cnxt_grid": sec.ControlInputs(labels=sec.LabelInputs(decisions=np.array([0, 1] * 5), chain_fn=_boom))}
    for bad, match in (({**CONTROLS_CFG, "seed": 1}, "controls seed"), ({}, "audits.yaml controls")):
        with pytest.raises(ContractError, match=match):
            _run(w, cfg=bad, control_inputs=inputs)
    settings = sec.checked_control_settings(CONTROLS_CFG, split="test", synthetic=True, control_inputs=inputs)
    assert settings == sec.control_settings(CONTROLS_CFG, synthetic=True)


def test_evaluate_stage_synthetic_hook_merges_without_changing_existing_estimates(monkeypatch, tmp_path):
    from cxr_audit.provenance.gating import FROZEN_RULES

    h = _s17(monkeypatch, tmp_path, synthetic=True)
    real = h.ev.secondary_stage
    monkeypatch.setattr(h.ev, "secondary_stage", lambda **kw: real(**{**kw, "synthetic": False}))
    base = h.run()["estimates"]                               # the S17 estimates with no secondary piece computed
    monkeypatch.setattr(h.ev, "secondary_stage", real)
    del h.reads[:]
    report = h.run()
    est = report["estimates"]
    ens_paths = sorted(str(tmp_path / "recon" / c / "seed17" / "test_ens.parquet") for c in HOOK_CELLS)
    assert sorted(p for p, _ in h.reads if p.endswith("_ens.parquet")) == ens_paths
    assert {m for p, m in h.reads if p.endswith("_ens.parquet")} == {m for _, m in h.binds} == {FROZEN_RULES}
    for eid, before in base.items():
        changed = {k for k in before if before[k] != est[eid][k]}
        assert changed <= ({"family", "p_value", "p_value_status"} if eid == sec.ESTIMAND9_ID else set()), eid
    e9 = est[sec.ESTIMAND9_ID]
    cp = es.co_primary(h.errs("test", "cnxt_grid"), h.errs("test", "cnxt_gap"), h.draws)
    assert e9["family"] == "F6" and e9["p_value"] == pytest.approx(cp.estimand9["p_value"])
    assert e9["p_value_status"] == "PROPOSED" and e9["status"] == "OK"
    new = set(est) - set(base)
    assert new == {*(f"rho_rmse.{c}.s17.all.test" for c in HOOK_CELLS), *sec.F6_WEIGHTS, sec.PRETRAINING_ID,
                   *rr.FAMILY_SCOPE["F7"]}
    for c in HOOK_CELLS:
        ref = es.linear_contrast({"f": h.errs("test", c), "e": h.errs("test_ens", c)}, {"f": 1.0, "e": -1.0}, h.draws)
        cf = est[f"crossfit_optimism.{c}.s17.all.test"]
        assert cf["status"] == "OK" and cf["value"] == pytest.approx(ref.interval.estimate) and cf["family"] == "F7"
    bad: list[str] = []
    for eid in [*new, sec.ESTIMAND9_ID]:
        rr._check_estimate(eid, est[eid], {"evaluation": {}}, rr.frozen_bootstrap(), bad)
    assert bad == []
    assert report["not_run"] == ["attribution", *EXPECTED_NOT_RUN]
    f6 = report["secondary"]["f6"]
    assert f6["members"] == sorted(rr.FAMILY_SCOPE["F6"]) and (f6["status"], f6["n_ok"]) == ("OK", 1)
    assert f6["estimand9"]["estimate"] == pytest.approx(e9["value"])
    assert f6["estimand9"]["interval_excludes_zero"] is cp.estimand9["interval_excludes_zero"]
    assert report["secondary"]["control_settings"] is None              # S17 passes no control inputs


def test_evaluate_stage_refuses_a_malformed_ensemble_freeze_before_any_output(monkeypatch, tmp_path):
    from cxr_audit.stageio.contract import ContractError

    cases = (("unbound", {"unbound": ("cnxt_grid",)}, "malformed freeze: FROZEN_RULES binds the test .* cnxt_grid but"),
             ("partial", {"ens_rows": "drop"}, r"malformed freeze: .* \(1 missing, 0 extra\)"),
             ("extra", {"ens_rows": "extra"}, r"malformed freeze: .* \(0 missing, 1 extra\)"))
    for name, kw, match in cases:
        h = _s17(monkeypatch, tmp_path / name, synthetic=True, **kw)
        with pytest.raises(ContractError, match=match):
            h.run()
        assert h.loop == []                                   # before the per-cell loop: no cell wrote any output
        assert not (tmp_path / name / "metrics").exists()
        if name == "unbound":                                 # cnxt_gap (first) passed; cnxt_grid's binding refused
            assert [Path(p).parts[-3] for p, _ in h.binds] == ["cnxt_gap", "cnxt_grid"]
    t = TARGETS[0]
    h = _s17(monkeypatch, tmp_path / "nan", synthetic=True, nan_target=t)   # one target unfitted in some T_k
    est = h.run()["estimates"]
    ens = h.errs("test_ens", "cnxt_grid")
    assert t not in ens
    ref = es.linear_contrast({"f": h.errs("test", "cnxt_grid"), "e": ens}, {"f": 1.0, "e": -1.0}, h.draws)
    assert est["crossfit_optimism.cnxt_grid.s17.all.test"]["value"] == pytest.approx(ref.interval.estimate)


def test_evaluate_stage_reads_the_ensemble_of_factorial_cells_only(monkeypatch, tmp_path):
    h = _s17(monkeypatch, tmp_path, synthetic=True, cells=("cnxt_grid", sec.V3REF))     # no v3ref B-hat^ens frame
    est = h.run()["estimates"]
    ens = str(tmp_path / "recon" / "cnxt_grid" / "seed17" / "test_ens.parquet")
    assert [p for p, _ in h.binds] == [p for p, _ in h.reads if p.endswith("_ens.parquet")] == [ens]
    assert est["crossfit_optimism.cnxt_grid.s17.all.test"]["status"] == "OK"
    assert f"crossfit_optimism.{sec.V3REF}.s17.all.test" not in est


def test_the_ensemble_read_uses_the_real_marker_binding_and_frozen_check(monkeypatch, tmp_path):
    """The real ``_binds`` and ``frozen`` on a tmp FROZEN_RULES chain: a bound B-hat^ens is read, a file changed after
    the marker, an unbound one and one missing a row of the full file are refused. Only the Parquet-to-pandas step of
    ``read_frame`` goes through ``to_pydict``, so the test also runs where pandas and pyarrow versions disagree."""

    from types import SimpleNamespace

    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from cxr_audit.provenance import gating
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio import evaluation as ev
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.stageio.freeze import FreezeError
    from cxr_audit.stageio.layout import Layout

    rng = np.random.default_rng(9)
    ids = [f"te{i}" for i in range(40)]
    patients = np.repeat(np.arange(20), 2)
    draws = make_draws(patients)
    values = rng.uniform(0, 1, (40, len(TARGETS)))
    ens = values + rng.normal(scale=0.05, size=values.shape)
    Bc = SimpleNamespace(values=values, M=np.ones(values.shape, bool), patient_ids=patients)
    baseline = {t: (0.5, 0.3) for t in TARGETS}
    zero = "0" * 64
    monkeypatch.setattr(ev, "read_frame", lambda path: pd.DataFrame(pq.read_table(path).to_pydict()))

    def frozen_root(name, *, bind_ens=True, rows=slice(None), extra=False):
        root = tmp_path / name
        layout = Layout(root)
        full, path = (layout.reconstructed("cnxt_grid", 17, c) for c in ("test", "test_ens"))
        path.parent.mkdir(parents=True)
        pq.write_table(pa.table({"sample_id": ids, **dict(zip(TARGETS, values.T, strict=True))}), full)
        sid, vals = ids[rows][::-1] + (["te_extra"] if extra else []), ens[rows][::-1]
        vals = np.vstack([vals, vals[:1]]) if extra else vals
        pq.write_table(pa.table({"sample_id": sid, **dict(zip(TARGETS, vals.T, strict=True))}), path)
        bound = {p.relative_to(root).as_posix(): sha256_file(p) for p in ((full, path) if bind_ens else (full,))}
        gating.write_marker(root, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="c" * 40,
                                                           osf_registration_id="synthetic-test"))
        gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints={"fit": zero}))
        gating.write_marker(root, gating.FrozenRulesMarker(transitions=bound, cut_points={"c": zero},
                                                           rulebooks={"r": zero}, tier_criteria_sha256=zero))
        return SimpleNamespace(root=root, layout=layout, synthetic=True), path

    def read(ctx):
        return ev._ensemble_errors(ev._ensemble_frames(ctx, ["cnxt_grid"], "test")["cnxt_grid"], ids, Bc, TARGETS,
                                   baseline, draws)

    ctx, path = frozen_root("bound")
    assert ev._binds(ctx, path, gating.FROZEN_RULES)
    got = read(ctx)
    assert set(got) == set(TARGETS)
    for j, t in enumerate(TARGETS):
        ref = es.target_errors(t, values[:, j], ens[:, j], Bc.M[:, j], *baseline[t], patients, draws)
        np.testing.assert_allclose(got[t].err_model, ref.err_model)
        np.testing.assert_allclose(got[t].err_mean, ref.err_mean)
    assert ev._ensemble_frames(ctx, [sec.V3REF], "test") == {}                     # factorial cells only (F7)
    path.write_bytes(path.read_bytes() + b"\0")                                   # changed after FROZEN_RULES
    with pytest.raises(FreezeError, match="changed after"):
        read(ctx)
    ctx, path = frozen_root("unbound", bind_ens=False)
    assert not ev._binds(ctx, path, gating.FROZEN_RULES)
    with pytest.raises(ContractError, match=r"malformed freeze.*not its B-hat\^ens counterpart"):
        read(ctx)
    for name, kw, counts in (("partial", {"rows": slice(1, None)}, r"\(1 missing, 0 extra\)"),
                             ("extra", {"extra": True}, r"\(0 missing, 1 extra\)")):
        ctx, _ = frozen_root(name, **kw)
        with pytest.raises(ContractError, match="malformed freeze: the rows of .* " + counts):
            read(ctx)
