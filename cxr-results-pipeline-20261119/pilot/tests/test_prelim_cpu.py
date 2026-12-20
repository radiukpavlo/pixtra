"""Synthetic checks of s12_factorial, s13_grid_vs_gradcam and the preliminary result schema (no torch, no real
data): estimands, permutation diagnostics, attribution geometry, M1/M2 keys, M3 exits, M4 joins, M5 coverage."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s12_factorial as F
import s13_grid_vs_gradcam as G
import s15_prelim_cell_results as R
from cxr_pilot import evaluate as EV
from cxr_pilot import prelim_admit as PA
from cxr_pilot import prelim_schema as PS


def _synthetic(n_pat=120, seed=0):
    rng = np.random.default_rng(seed)
    per = rng.integers(1, 3, size=n_pat)
    groups = np.repeat(np.arange(n_pat), per).astype(str)
    n = len(groups)
    fold = np.repeat(np.arange(n_pat) % 5, per)
    V = {t: rng.random(n) for t in F.TARGETS}
    O = {t: rng.random(n) > 0.2 for t in F.TARGETS}
    return rng, groups, fold, V, O, n


def _errs(P, V, O, n):
    held = np.ones(n, dtype=bool)
    return {t: F.errors_for(P[t], np.full(n, V[t][O[t]].mean()), V[t], O[t], held) for t in F.TARGETS}


def test_rho_matches_definition_and_paired_delta_uses_same_draws():
    rng, groups, _, V, O, n = _synthetic()
    bs = EV.PatientBootstrap(groups, 200, 7)
    good = {t: V[t] + 0.05 * rng.standard_normal(n) for t in F.TARGETS}
    bad = {t: V[t] + 0.30 * rng.standard_normal(n) for t in F.TARGETS}
    eg, eb = F.rho_estimand(_errs(good, V, O, n), bs, F.TARGETS), F.rho_estimand(_errs(bad, V, O, n), bs, F.TARGETS)
    # rho = mean over families of mean within family of 1 - MAE_r / MAE_m (patient-weighted)
    e = _errs(good, V, O, n)
    tj = {t: 1 - bs.pw_mean(e[t][0], e[t][2])[0] / bs.pw_mean(e[t][1], e[t][2])[0] for t in F.TARGETS}
    fam = [np.mean([tj[t] for t in tg]) for tg in F.PRIMARY.values()]
    assert np.isclose(eg["rho"], np.mean(fam))
    assert eg["rho"] > eb["rho"]
    # pairing: identical cells give an exactly zero delta in every replicate
    again = F.rho_estimand(_errs(good, V, O, n), bs, F.TARGETS)
    assert np.allclose(eg["reps"] - again["reps"], 0.0, equal_nan=True)
    d = eg["reps"] - eb["reps"]
    assert np.nanmean(d) > 0
    # point-only path agrees with the replicate path
    assert np.isclose(F.rho_estimand(_errs(good, V, O, n), bs, F.TARGETS, with_reps=False)["rho"], eg["rho"])


def test_rho_withdrawn_with_one_family():
    _, groups, _, V, O, n = _synthetic()
    bs = EV.PatientBootstrap(groups, 50, 1)
    out = F.rho_estimand(_errs(V, V, O, n), bs, ["box_centroid_x", "box_centroid_y"])
    assert np.isnan(out["rho"]) and out["reps"] is None


def test_patient_block_permutation_preserves_folds_and_patients():
    rng, groups, fold, _, _, n = _synthetic()
    blocks = F.patient_blocks(fold, groups)
    assert sorted(np.concatenate([b.ravel() for b in blocks]).tolist()) == list(range(n))
    src = F.permute_blocks(blocks, n, rng)
    assert sorted(src.tolist()) == list(range(n))
    assert np.array_equal(fold[src], fold)                      # never crosses a fold
    for g in np.unique(groups):                                 # a patient's rows come from one source patient
        assert len(set(groups[src[groups == g]])) == 1
    assert (src != np.arange(n)).any()


def test_permutation_null_separates_signal_from_noise():
    rng, groups, fold, V, O, n = _synthetic(n_pat=200)
    bs = EV.PatientBootstrap(groups, 20, 3)
    blocks = F.patient_blocks(fold, groups)
    held = np.ones(n, dtype=bool)
    for signal, small_p in ((0.02, True), (None, False)):
        P = {t: (V[t] + signal * rng.standard_normal(n)) if signal else rng.random(n) for t in F.TARGETS}
        Pm = {t: np.full(n, V[t][O[t]].mean()) for t in F.TARGETS}
        obs = F.rho_estimand({t: F.errors_for(P[t], Pm[t], V[t], O[t], held) for t in F.TARGETS}, bs, F.TARGETS,
                             with_reps=False)["rho"]
        null = np.empty(200)
        for b in range(200):
            src = F.permute_blocks(blocks, n, rng)
            null[b] = F.rho_estimand({t: F.errors_for(P[t][src], Pm[t], V[t], O[t], held) for t in F.TARGETS}, bs,
                                     F.TARGETS, with_reps=False)["rho"]
        s = F.perm_summary(obs, null)
        assert (s["p_one_sided"] <= 1 / 201 + 1e-12) is small_p        # diagnostic share, reported only there
        assert s["null_95_range"][0] <= s["null_95_range"][1]


def test_fidelity_and_its_null():
    rng = np.random.default_rng(5)
    dm = rng.integers(0, 2, 400)
    acc = rng.random(400) < 0.5
    cons = np.where(acc, dm, -1)                                # perfectly faithful rules
    assert F.fidelity(acc, cons, dm) == 1.0
    assert np.isnan(F.fidelity(np.zeros(4, bool), cons[:4], dm[:4]))
    groups = np.arange(400).astype(str)
    blocks = F.patient_blocks(np.arange(400) % 5, groups)
    null = np.array([F.fidelity(acc, cons, dm[F.permute_blocks(blocks, 400, rng)]) for _ in range(200)])
    assert null.max() < 1.0 and abs(null.mean() - 0.5) < 0.1


def test_grid_cell_rect_mapping():
    info = {"pad_x": 0, "pad_y": 64, "canvas_w": 512, "canvas_h": 384}   # landscape image letterboxed top/bottom
    r = G.grid_cell_rect(0, 0, info)
    assert np.allclose(r, (0.0, 0.0, 0.25, 64 / 384))                      # top row: half of it is padding
    assert np.allclose(G.grid_cell_rect(1, 2, info), (0.5, 64 / 384, 0.75, 192 / 384))
    assert np.allclose(G.grid_cell_rect(3, 3, info), (0.75, 320 / 384, 1.0, 1.0))
    full_pad = {"pad_x": 0, "pad_y": 128, "canvas_w": 512, "canvas_h": 256}
    assert G.grid_cell_rect(0, 1, full_pad) is None and G.grid_cell_rect(3, 1, full_pad) is None
    # the 4x4 rectangles tile the image exactly
    area = sum((q[2] - q[0]) * (q[3] - q[1]) for i in range(4) for j in range(4)
               if (q := G.grid_cell_rect(i, j, info)) is not None)
    assert np.isclose(area, 1.0)


def test_hit_definition_ties_and_zero_maps():
    info = {"pad_x": 0, "pad_y": 0, "canvas_w": 512, "canvas_h": 512}
    boxes = np.array([[0.30, 0.30, 0.45, 0.45]])
    assert G.rect_hits((0.25, 0.25, 0.5, 0.5), boxes)
    assert not G.rect_hits((0.5, 0.25, 0.75, 0.5), np.array([[0.30, 0.30, 0.50, 0.45]]))   # touching edge only
    assert not G.rect_hits(None, boxes)
    m = np.zeros((4, 4)); m[1, 1] = 2.0
    assert G.cell_hit(m, info, boxes) == (1.0, False)
    m = np.zeros((4, 4)); m[0, 3] = 2.0
    assert G.cell_hit(m, info, boxes) == (0.0, False)
    assert G.cell_hit(-np.ones((4, 4)), info, boxes) == (0.0, True)       # signed map without positive part
    t = np.zeros((4, 4)); t[2, 1] = t[1, 2] = 1.0
    assert G.argmax_cell(t) == (1, 2)                                       # lowest flat index wins
    assert G.argmax_cell(np.ones((4, 4))) == (0, 0)


def test_block_sum_native_map_and_mass_share():
    cam = np.zeros((16, 16)); cam[4:8, 8:12] = 1.0                       # Grad-CAM cells -> grid cell (1, 2)
    assert np.array_equal(np.argwhere(G.block_sum(cam) > 0), [[1, 2]])
    info = {"pad_x": 0, "pad_y": 64, "canvas_w": 512, "canvas_h": 384}
    m4 = np.zeros((4, 4)); m4[1, 2] = 1.0
    nat = G.grid_to_native(m4, info)
    assert nat.shape == (384, 512) and nat[64:192, 256:384].all() and nat.sum() == 128 * 128
    mask = G.box_mask(384, 512, np.array([[0.5, 64 / 384, 0.75, 192 / 384]]))
    assert np.isclose(G.mass_share(nat, mask), 1.0)
    assert np.isnan(G.mass_share(np.zeros((4, 4)), np.ones((4, 4), bool)))


# ----------------------------------------------------------------------------------------------- M1 / M2: schema
def test_schema_adapter_drops_criteria_and_pvalues_and_renames_gate_keys():
    raw = {"primary": {"rho": 0.1, "rho_ci": [0.0, 0.2], "success_lower_bound_gt_sesoi": False,
                       "superiority_lower_bound_gt_0": True},
           "per_feature": [{"feature": "a", "p_ridge_vs_mean": 0.01, "bh_F1": True, "mae_ridge": 1.0}],
           "laterality": {"core_left": {"auroc_transition": 0.6, "p_diff": 0.2}},
           "bh_F1": {"significant_favouring_ridge": ["a"]},
           "eligible_rules": {"book": [{"gate": {"validation_wilson_lower": 0.9, "validation_matched_n_patients": 5},
                                        "gate_faithful": 3}]},
           "rule_accounting": {"gate_replay:primary_shared_geometry": None, "original:internal_rich": {"n": 1}},
           "geometry_baselines": {"family_aggregate": {"rho": 0.0}},
           PS.DIAGNOSTICS: {"rho": {"p_one_sided": 0.01}},
           "note": "values may mention the gate replay"}
    rep = {}
    out = PS.adapt(raw, rep)
    PS.validate_result(out)
    assert out["primary"] == {"rho": 0.1, "rho_ci": [0.0, 0.2]}
    assert out["per_feature"] == [{"feature": "a", "mae_ridge": 1.0}] and "bh_F1" not in out
    assert out["laterality"]["core_left"] == {"auroc_transition": 0.6}
    rule = out["eligible_rules"]["book"][0]
    assert rule[PS.RULE_ADMISSION] == {"train_role_wilson_lower": 0.9, "train_role_matched_n_patients": 5}
    assert rule["admission_faithful"] == 3
    assert "select_role_replay:primary_shared_geometry" in out["rule_accounting"]
    assert out["geometry_baselines"] == {"family_combined": {"rho": 0.0}}  # "aggregate" contains the substring
    assert out[PS.DIAGNOSTICS]["rho"]["p_one_sided"] == 0.01                # diagnostics keep their p-value
    assert "/primary/success_lower_bound_gt_sesoi" in rep["dropped"] and ("gate", PS.RULE_ADMISSION) in rep["renamed"]


@pytest.mark.parametrize("bad", [
    {"a": [{"b": {"Gate_x": 1}}]},
    {"x": {"validation_gate": 1}},
    {"family_aggregate": 1},
    {PS.DIAGNOSTICS: {"gate": 1}},
    {"h2": {"rho": {"p_two_sided": 0.3}}},
    {"h1_rho": {"lower_bound_gt_0_10": True}},
    {"cells": [{"pvalue": 0.1}]},
])
def test_validator_rejects_forbidden_keys_before_writing(bad, tmp_path):
    with pytest.raises(PS.SchemaError):
        PS.validate_result(bad)
    with pytest.raises(PS.SchemaError):
        PS.write_result(tmp_path / "r.json", bad)
    assert not (tmp_path / "r.json").exists()
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "ok.json").write_text(json.dumps({"rho": 1}), encoding="utf-8")
    (tmp_path / "t" / "sub").mkdir()
    (tmp_path / "t" / "sub" / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(PS.SchemaError, match="sub/bad.json"):
        PS.validate_tree(tmp_path / "t")


def test_adapter_covers_every_pilot01_result_schema(tmp_path):
    """The reused writers' real key sets (the Git-tracked pilot 01 aggregates) all adapt to a valid result."""
    res = Path(__file__).resolve().parents[1] / "results" / "pilot01"
    files = sorted(res.glob("*.json")) + sorted(res.glob("gate_replay/*.json"))
    assert files
    for f in files:
        R.adapt_file(f, tmp_path / f.name, "synthetic")
        PS.validate_result(json.loads((tmp_path / f.name).read_text(encoding="utf-8")))


def test_s12_definitions_and_outputs_carry_no_criterion():
    PS.validate_result(F.DEFINITION)
    PS.validate_result(G.DEFINITION)
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(30), 2).astype(str)
    bs = EV.PatientBootstrap(groups, 50, 1)
    s = G.paired(bs, rng.random(60), rng.random(60))
    assert set(s) == {"patient_weighted", "ci", "image_level", "n"}


# ----------------------------------------------------------------------------------------------- M3: exits
@pytest.mark.parametrize("step", [F, G])
def test_missing_required_inputs_exit_non_zero(step, tmp_path, monkeypatch):
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "prelim01.yaml").read_text("utf-8"))
    cfg["paths"].update(artifacts=str(tmp_path / "a"), results=str(tmp_path / "a" / "results"),
                        cache=str(tmp_path / "cache"))
    cp = tmp_path / "agg.yaml"
    cp.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    def no_folds(*a, **k):
        raise PA.AdmissionError("CELLS_NOT_ADMITTED", "synthetic")

    monkeypatch.setattr(PA, "build_context", no_folds)
    assert step.main([str(cp), "--cells", "cnxt_grid", "--s03-config", str(cp)]) == 2
    diag = json.loads((tmp_path / "a" / f"{step.__name__[:3]}_admission_failed.json").read_text("utf-8"))
    assert diag["error"] == "CELLS_NOT_ADMITTED" and not (tmp_path / "a" / "results" / "factorial.json").exists()


# ----------------------------------------------------------------------------------------------- M4: rows and joins
def _fold_maps(rng, rows, grid=True):
    return (rng.random((len(rows), 16, 16)), np.asarray(rows, dtype=np.int64),
            rng.standard_normal((len(rows), 4, 4)) if grid else None)


def test_trained_maps_validation():
    rng = np.random.default_rng(0)
    held = np.array([1, 4, 6, 9])
    cams, crow, contr = _fold_maps(rng, [9, 1, 6, 4])
    G.validate_fold_maps(cams, crow, contr, held, 12)                       # any order of the held-out rows
    cases = {"duplicate_ids": (cams, np.array([9, 1, 6, 6]), contr),
             "heldout_ids_missing": (cams[:3], crow[:3], contr[:3]),
             "ids_not_heldout": (cams, np.array([9, 1, 6, 5]), contr),
             "ids_out_of_range": (cams, np.array([9, 1, 6, 40]), contr),
             "map_length_mismatch": (cams[:3], crow, contr),
             "grid_map_shape_invalid": (cams, crow, contr[:, :2]),
             "nonfinite_maps": (np.where(np.arange(4)[:, None, None] == 2, np.nan, cams), crow, contr)}
    for key, (c, r, g) in cases.items():
        with pytest.raises(G.InputMismatch) as e:
            G.validate_fold_maps(c, r, g, held, 12)
        assert e.value.counts.get(key, 0) > 0, key
    with pytest.raises(G.InputMismatch):
        G.validate_fold_maps(cams, crow.astype(float), contr, held, 12)


def test_rand_join_shuffled_duplicate_and_missing_rows():
    rng = np.random.default_rng(1)
    crow = np.array([9, 1, 6, 4, 3])
    eligible = {1, 6, 9}                                                    # row 4 core positive but unboxed
    rrows = np.array([6, 4, 9, 1])                                          # shuffled relative to crow
    pairs = G.join_rand(rrows, crow, eligible)
    assert sorted(pairs) == sorted([(0, 2, 6), (2, 0, 9), (3, 1, 1)])       # (rand pos, trained pos, row)
    assert all(crow[t] == r and rrows[k] == r for k, t, r in pairs)
    for rr, cr, key in ((np.array([6, 6, 9, 1]), crow, "duplicate_rand_rows"),
                        (np.array([6, 9, 1, 7]), crow, None),               # 7 not eligible: normal skip
                        (np.array([6, 9]), crow, "eligible_trained_rows_without_rand_row"),
                        (rrows, np.array([9, 6, 4, 3]), "rand_rows_without_trained_row"),
                        (rrows, np.array([9, 1, 1, 6, 4]), "duplicate_trained_rows")):
        if key is None:
            assert len(G.join_rand(rr, cr, eligible)) == 3
            continue
        with pytest.raises(G.InputMismatch) as e:
            G.join_rand(rr, cr, eligible)
        assert e.value.counts[key] > 0
    maps = {"gradcam_head": rng.random((4, 16, 16)), "grid_head": rng.random((4, 4, 4))}
    G.validate_rand_maps(rrows, maps, np.array([1, 4, 6, 9]), 12)
    with pytest.raises(G.InputMismatch) as e:
        G.validate_rand_maps(rrows, maps, np.array([1, 4, 6, 9, 3]), 12)
    assert e.value.counts["heldout_core_positives_missing"] == 1
    with pytest.raises(G.InputMismatch) as e:
        G.validate_rand_maps(rrows, {**maps, "gradcam_head": maps["gradcam_head"][:3]}, np.array([1, 4, 6, 9]), 12)
    assert e.value.counts["map_length_mismatch"] == 1


# ----------------------------------------------------------------------------------------------- M5: empty rulebooks
def _unequal_folds(n_per_fold=(7, 3, 5, 4, 6)):
    fold = np.concatenate([np.full(k, f) for f, k in enumerate(n_per_fold)])
    groups = np.array([f"p{i // 2}" for i in range(len(fold))])             # mostly two images per patient
    rng = np.random.default_rng(3)
    dm = rng.integers(0, 2, len(fold))
    held = [np.flatnonzero(fold == f) for f in range(len(n_per_fold))]
    return fold, groups, dm, held


def test_fidelity_counts_folds_with_empty_rulebook():
    _, groups, dm, held = _unequal_folds()
    book = "primary_shared_geometry"
    h0 = held[0]
    routes0 = {book: [h0.tolist(), [{"route": "EXACT_ACCEPT", "accepted_consequent": int(d)} for d in dm[h0]],
                      dm[h0].tolist()]}
    fi = [{"routes": routes0 if f == 0 else {}, "held": held[f], "dm": dm} for f in range(5)]
    out = F.fidelity_null(fi, [book, "internal_rich"], groups, {"boot_seed": 5})
    r = out[book]
    n_all = sum(len(h) for h in held)
    assert r["n_images"] == n_all == 25 and r["accepted"] == 7
    assert r["images_without_book"] == 18 and r["folds_without_book_abstain"] == [1, 2, 3, 4]
    assert np.isclose(r["coverage_image"], 7 / 25)                           # not 1.0 from the shorter vector
    assert r["fid_cov"]["observed"] == 1.0 and r["fid_cov"]["n_perm"] == F.N_PERM
    assert out["internal_rich"]["status"] == "NE" and out["internal_rich"]["accepted"] == 0
    assert out["internal_rich"]["n_images"] == 25
    # rebuilt abstentions carry the fold's model decision and no consequent
    _, acc, cons, d, has = F.fold_book_rows({}, book, held[2], dm)
    assert not has and not acc.any() and (cons == -1).all() and np.array_equal(d, dm[held[2]])
    # a present book must route exactly the fold's held-out rows
    bad = {book: [h0[:-1].tolist(), routes0[book][1][:-1], routes0[book][2][:-1]]}
    with pytest.raises(F.InputMismatch) as e:
        F.fold_book_rows(bad, book, h0, dm)
    assert e.value.counts["heldout_rows_missing"] == 1
    with pytest.raises(F.InputMismatch):
        F.fidelity_null([{"routes": {"unknown_book": routes0[book]}, "held": h0, "dm": dm}], [book], groups,
                        {"boot_seed": 5})


def test_fidelity_null_stays_within_fold_patient_blocks():
    fold, groups, _, held = _unequal_folds((8, 4, 6, 2, 10))
    rows = np.concatenate(held)
    blocks = F.patient_blocks(fold[rows], groups[rows])
    src = F.permute_blocks(blocks, len(rows), np.random.default_rng(0))
    assert np.array_equal(fold[rows][src], fold[rows])
    for g in np.unique(groups):
        assert len(set(groups[rows][src[groups[rows] == g]])) == 1


def test_expected_books_follow_the_config():
    assert F.expected_books({"semtra": {"comparators": ["a_v1", "b_v1"]}}) == [
        *F.BOOKS_FIXED, "primary_a_v1", "primary_b_v1", "measured_oracle_model"]
