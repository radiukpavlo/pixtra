"""The descriptive presence reference in S17's producer path (PI FINALs 1426 and 1500, route (b); implementation
contract v1 and its thirteen-path addendum) on the faked bound decision tables of ``test_s17_secondary._s17``:
decisions from the right table and fold, every decision read through ``frozen_latent_table``, choice (ii) typed NE
for a missing required out-of-fold decision, and the original rho, H1, H2 and estimand 9 unchanged. Algorithm tests,
never results; the binding itself is controlled in ``test_stageio_freeze.py``."""

from __future__ import annotations

import json

import numpy as np
import pytest
from test_s17_secondary import (
    HOOK_CELLS,
    TARGETS,
    UNION,
    _s17,
    presence_ids,
    presence_logit,
)

from cxr_audit.eval import estimands as es
from cxr_audit.eval import results_record as rr
from cxr_audit.provenance.gating import FROZEN_RULES

AGG = "presence_reference.rho.{cell}.s17.all.test"
FOLD0 = (0, 5, 10)                                          # train rows of outer fold 0 (fold i % 5)


def _decisions(values):
    return (np.asarray(values)[:, UNION] > 0).astype(int)


def _hand(h, cell, d_te, keep=None):
    """The reduction by hand: group means of the observed train B (rows ``keep``) by each row's own-fold decision,
    the test rows predicted by ``d_te``, on rho's errors, families and draws."""

    vals = h.B_tr.values if keep is None else h.B_tr.values[keep]
    d_tr = _decisions(vals)
    errs = h.errs("test", cell)
    rho = es.primary_rho(errs, h.draws)
    ref = {}
    for j, t in enumerate(TARGETS):
        m = {g: vals[d_tr == g, j].mean() for g in (0, 1)}
        e = errs[t]
        ref[t] = es.TargetErrors(t, e.codes, e.err_model, np.where(d_te == 1, m[1], m[0]) - h.B_te.values[:, j],
                                 e.train_sd)
    return es._aggregate(ref, rho.families, h.draws, None, "mae")


def test_s17_writes_descriptive_estimates_from_the_bound_tables_of_the_right_folds(monkeypatch, tmp_path):
    from cxr_audit.stageio import evaluation as ev
    from cxr_audit.stageio import fitting

    assert not hasattr(ev, "_latents")                         # no unbound latent reader left in S16/S17
    monkeypatch.setattr(fitting, "_thresholds", lambda *a, **k: pytest.fail("fits calibration"))
    monkeypatch.setattr(fitting, "_latents", lambda *a, **k: pytest.fail("reads an unbound latent table"))
    h = _s17(monkeypatch, tmp_path, synthetic=False)
    report = h.run()
    est = report["estimates"]
    assert presence_ids(HOOK_CELLS) <= set(est)
    assert h.lat == [(c, 17, f, p, FROZEN_RULES) for c in sorted(HOOK_CELLS)
                     for f, p in [*((f"fold{k}", "train") for k in range(5)), ("full", "test")]]
    bad: list[str] = []
    for eid in presence_ids(HOOK_CELLS):
        e = est[eid]
        assert (e["exposure"], e["family"], e["p_value"], e["p_value_status"]) == ("descriptive", None, None, None)
        assert e["reference_for"] == f"rho.{e['cell']}.s17.all.test" and e["reference_for"] in est
        rr._check_estimate(eid, e, {"evaluation": {}}, rr.frozen_bootstrap(), bad)
    assert bad == []
    for cell in HOOK_CELLS:
        hand = _hand(h, cell, _decisions(h.B_te.values))
        assert est[AGG.format(cell=cell)]["status"] == "OK"
        assert est[AGG.format(cell=cell)]["value"] == pytest.approx(hand, rel=1e-12)
        block = report["presence_reference"][cell]
        assert block["status"] == "OK" and block["train_rows_missing_required_oof_decision"] == 0
        assert block["train_rows_observed"] == len(h.tr_ids) and "imperfect proxy" in block["limitation"]
        assert "route (b)" in block["decision_binding"] and len(block["inputs"]) == 1 + 6   # thresholds + 6 tables


def test_out_of_fold_and_full_train_decisions_are_never_swapped(monkeypatch, tmp_path):
    def flip(values):
        return -presence_logit(values)

    h = _s17(monkeypatch, tmp_path, synthetic=True, presence={"test_logit": flip})
    est = h.run()["estimates"]
    d_te = 1 - _decisions(h.B_te.values)
    right, wrong = _hand(h, "cnxt_grid", d_te), _hand(h, "cnxt_grid", 1 - d_te)
    assert abs(right - wrong) > 1e-3
    assert est[AGG.format(cell="cnxt_grid")]["value"] == pytest.approx(right, rel=1e-12)


def test_each_training_row_takes_its_own_folds_decision_by_id(monkeypatch, tmp_path):
    """Every fold table inverts the rows of the other folds, so the hand value (own folds) is reached only when each
    row is read from its allocation fold; reversing every table's rows changes nothing."""

    base = _s17(monkeypatch, tmp_path / "base", synthetic=True)
    est = base.run()["estimates"]
    assert est[AGG.format(cell="cnxt_grid")]["value"] == pytest.approx(_hand(base, "cnxt_grid",
                                                                              _decisions(base.B_te.values)), rel=1e-12)
    rev = _s17(monkeypatch, tmp_path / "rev", synthetic=True, presence={"reverse": True}).run()["estimates"]
    for eid in presence_ids(HOOK_CELLS):
        assert rev[eid]["value"] == pytest.approx(est[eid]["value"], rel=1e-12, abs=0), eid


@pytest.mark.parametrize(("absent", "unobserved", "missing"), [
    ({0: FOLD0}, (), 3),                                    # missing from the required fold's table
    ({k: FOLD0 for k in range(5)}, (), 3),                  # missing from every extraction
    ({1: FOLD0, 3: FOLD0}, (), 0),                          # missing only from fits these rows do not need
    ({k: FOLD0 for k in range(5)}, FOLD0, 0),               # missing, but unobserved on every target
])
def test_a_missing_required_oof_decision_is_typed_ne_never_a_smaller_population(monkeypatch, tmp_path, absent,
                                                                               unobserved, missing):
    h = _s17(monkeypatch, tmp_path, synthetic=True, presence={"absent": absent, "unobserved": unobserved})
    report = h.run()
    block = report["presence_reference"]["cnxt_grid"]
    agg = report["estimates"][AGG.format(cell="cnxt_grid")]
    assert block["train_rows_missing_required_oof_decision"] == missing
    if missing:
        assert (block["status"], block["reason"]) == ("NE", f"missing_required_oof_decision:{missing}")
        for eid in presence_ids(["cnxt_grid"]):
            e = report["estimates"][eid]
            assert (e["status"], e["value"], e["reason"]) == ("NE", None, f"missing_required_oof_decision:{missing}")
        assert "group_means" not in block
    else:
        keep = np.setdiff1d(np.arange(len(h.tr_ids)), unobserved)
        assert block["train_rows_observed"] == keep.size
        assert agg["status"] == "OK" and agg["value"] == pytest.approx(_hand(h, "cnxt_grid",
                                                                             _decisions(h.B_te.values), keep),
                                                                       rel=1e-12)
    assert report["estimates"]["rho.cnxt_grid.s17.all.test"]["status"] == "OK"


def test_a_missing_frozen_core_threshold_is_a_typed_ne_with_no_decision_read(monkeypatch, tmp_path):
    h = _s17(monkeypatch, tmp_path, synthetic=True, presence={"core_fits": ("full",)})
    report = h.run()
    assert h.lat == []
    for eid in presence_ids(HOOK_CELLS):
        e = report["estimates"][eid]
        assert (e["status"], e["value"], e["ci"]) == ("NE", None, None)
        assert e["reason"] == "frozen_core_threshold_unavailable:fold0,fold1,fold2,fold3,fold4"


def test_an_empty_train_decision_group_makes_the_reference_ne_never_the_global_mean(monkeypatch, tmp_path):
    h = _s17(monkeypatch, tmp_path, synthetic=True, presence={"train_logit": lambda v: np.full(len(v), 3.0)})
    report = h.run()
    est = report["estimates"]
    agg = est[AGG.format(cell="cnxt_grid")]
    assert agg["status"] == "NE" and agg["reason"].startswith("accompanying_rho_target_set_unusable:")
    for fam in es.PRIMARY_FAMILIES:
        assert est[f"presence_reference.rho_family.cnxt_grid.s17.all.test.{fam}"]["status"] == "NE"
    for t in TARGETS:
        assert est[f"presence_reference.mae_reference.cnxt_grid.s17.all.test.{t}"]["reason"] == \
            "missing_train_decision_group_0"
        assert est[f"presence_reference.mae_ridge.cnxt_grid.s17.all.test.{t}"]["status"] == "OK"
    group = report["presence_reference"]["cnxt_grid"]["group_means"][TARGETS[0]]
    assert group["means"]["0"] is None and group["counts"]["0"] == 0


def test_the_existing_s17_decision_reader_reads_only_bound_full_train_tables(monkeypatch, tmp_path):
    """``_decisions`` (S16 pooled validation and S17 heads) goes through ``frozen_latent_table`` with the full fit and
    the requested partition, and yields the same decisions as before on the same logits and frozen threshold."""

    from types import SimpleNamespace

    from cxr_audit.stageio import evaluation as ev
    from cxr_audit.stageio import fitting

    calls = []
    table = SimpleNamespace(sample_ids=("a", "b", "c"), heads=("Y_x", "Y_pcgr_core"), fit_id="full",
                            logits=np.array([[0.0, 2.0], [0.0, -2.0], [0.0, 0.1]]), A=np.zeros((3, 1)))
    monkeypatch.setattr(ev, "frozen_latent_table", lambda ctx, cell, seed, fit, part, marker:
                        calls.append((cell, seed, fit, part, marker)) or table)
    monkeypatch.setattr(fitting, "_latents", lambda *a, **k: pytest.fail("reads an unbound latent table"))
    th = {"temperature": 2.0, "threshold": 0.6}
    for part in ("validation_select", "validation_gate", "test", "external_rsna"):
        d = ev._decisions(SimpleNamespace(), "cnxt_grid", part, "Y_pcgr_core", ["c", "a", "b"], th)
        z = np.array([0.1, 2.0, -2.0])
        assert d.tolist() == (1 / (1 + np.exp(-z / 2.0)) >= 0.6).astype(int).tolist() == [0, 1, 0]
    assert calls == [("cnxt_grid", 17, "full", p, FROZEN_RULES)
                     for p in ("validation_select", "validation_gate", "test", "external_rsna")]


def test_the_mapper_input_is_the_bound_a_not_merely_one_that_reproduces_the_reconstruction(monkeypatch, tmp_path):
    """R3 (PI FINAL 1639): ``_mappers`` reads ``A`` through the real ``frozen_latent_table``. The frozen full map here
    reads only the first ``A`` column, so an ``A`` changed in its null space still reproduces the frozen reconstruction
    exactly (the old consistency check passes) and moves the mapper predictions; only the bound hash refuses it. The
    slot, head and encoder identity predicates are controlled with a real run root in ``test_stageio_freeze.py``."""

    from types import SimpleNamespace

    import pandas as pd

    pytest.importorskip("pyarrow")
    from cxr_audit.extract.latents import LatentTable
    from cxr_audit.provenance import gating
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio import evaluation as ev
    from cxr_audit.stageio import freeze
    from cxr_audit.stageio.layout import Layout

    ids = ("t0", "t1", "t2")
    layout = Layout(tmp_path)
    ctx = SimpleNamespace(root=tmp_path, layout=layout, synthetic=True)

    def write(A):
        LatentTable(cell_id="cnxt_grid", fit_id="S06-cnxt_grid-s17-lr1e-04", partition="test",
                    checkpoint_sha256="1" * 64, sample_ids=ids, A=np.asarray(A, dtype=np.float32),
                    logits=np.zeros((3, 1), dtype=np.float32), heads=("Y_pcgr_core",)).to_parquet(
            layout.latent("cnxt_grid", 17, "full", "test"))

    base = np.array([[0.1, 1.0], [0.4, 2.0], [0.7, 3.0]])
    write(base)
    rels = [p.relative_to(tmp_path).as_posix() for p in freeze.latent_files(ctx, "cnxt_grid", 17, "full", "test")]
    marker = gating.FrozenRulesMarker(transitions={r: sha256_file(tmp_path / r) for r in rels},
                                      cut_points={"c": "0" * 64}, rulebooks={"r": "0" * 64},
                                      tier_criteria_sha256="0" * 64)
    real = gating.read_marker
    monkeypatch.setattr(gating, "read_marker", lambda root, name: marker if name == gating.FROZEN_RULES
                        else real(root, name))
    monkeypatch.setattr(freeze, "_expected_slot", lambda ctx, cell, seed, fit: "S06-cnxt_grid-s17-lr1e-04")
    monkeypatch.setattr(freeze, "_expected_heads", lambda ctx: ("Y_pcgr_core",))
    monkeypatch.setattr(freeze, "_frozen_encoder", lambda ctx, fid, sha: None)

    class Map:                                                  # a frozen map that reads only A's first column
        def __init__(self, scale):
            self.scale = scale

        def predict_scores(self, A):
            return np.column_stack([A[:, 0] * self.scale, A[:, 1] * 0.0])

    monkeypatch.setattr(ev, "frozen", lambda ctx, path, marker: path)
    monkeypatch.setattr(ev, "read_json", lambda path: {"targets": ["box_union_fraction", "box_centroid_x"]})
    monkeypatch.setattr(ev, "load_transition", lambda path: Map(1.0 if path.parent.name == "full" else 0.5))
    bhat = pd.DataFrame({"sample_id": ids, "box_union_fraction": base[:, 0].astype(np.float32)})
    cut_points = {"box_union_fraction": {"predicates": []}}
    frames = ev._mappers(ctx, "cnxt_grid", "test", list(ids), bhat, cut_points)
    assert len(frames) == 5
    np.testing.assert_allclose(frames[0]["box_union_fraction"], 0.5 * base[:, 0].astype(np.float32))
    tampered = base.copy()
    tampered[:, 1] = [9.0, -9.0, 4.0]                           # null space of the full map: reproduction unchanged
    np.testing.assert_array_equal(Map(1.0).predict_scores(tampered.astype(np.float32))[:, 0],
                                  bhat["box_union_fraction"].to_numpy())
    write(tampered)
    with pytest.raises(freeze.FreezeError, match="A_test.parquet changed after FROZEN_RULES"):
        ev._mappers(ctx, "cnxt_grid", "test", list(ids), bhat, cut_points)


def test_the_original_rho_tests_and_families_are_unchanged(monkeypatch, tmp_path):
    with_ref = _s17(monkeypatch, tmp_path / "with", synthetic=True)
    full = with_ref.run()
    off = _s17(monkeypatch, tmp_path / "off", synthetic=True)
    monkeypatch.setattr(off.ev, "_presence", lambda *a, **k: ({"status": "NE", "reason": "disabled"}, None))
    monkeypatch.setattr(off.ev, "_presence_estimates", lambda *a, **k: None)
    bare = off.run()
    kept = {k: v for k, v in full["estimates"].items() if not k.startswith("presence_reference.")}
    assert json.dumps(kept, sort_keys=True) == json.dumps(bare["estimates"], sort_keys=True)
    for key in ("co_primary", "secondary", "not_run"):
        assert json.dumps(full[key], sort_keys=True) == json.dumps(bare[key], sort_keys=True)
    for cell in HOOK_CELLS:
        rho = es.primary_rho(with_ref.errs("test", cell), with_ref.draws)
        assert full["estimates"][f"rho.{cell}.s17.all.test"]["value"] == pytest.approx(rho.interval.estimate)
    cp = es.co_primary(with_ref.errs("test", "cnxt_grid"), with_ref.errs("test", "cnxt_gap"), with_ref.draws)
    assert full["co_primary"]["h1_accepted"] is cp.sequence.h1_accepted
    assert full["co_primary"]["estimand9"]["family"] == "F6"
