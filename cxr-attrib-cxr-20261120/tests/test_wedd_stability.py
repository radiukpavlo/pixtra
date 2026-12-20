"""WEDD details, snapping, Boolean states and §11.4 state stability (SPECIFICATION.md 4.0.0 §11.2-11.4; §15.2 item 7).

Synthetic algorithm controls only (planted cuts, hand-computed tables); never cohort results.
"""
from __future__ import annotations

import dataclasses
import json

import pytest
from conftest import REPO, SEED_SYNTHETIC, require_module

np = pytest.importorskip("numpy")
wedd = require_module("cxr_audit.semtra.wedd")
pr = require_module("cxr_audit.semtra.production_rules")


def planted(seed=SEED_SYNTHETIC, n=300):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(-2, 0.3, n), rng.normal(2, 0.3, n)])
    return x, (x > 0).astype(int)


# ----------------------------------------------------------------------------- quantizer


def test_quantizer_unavailable_and_vectorised():
    q = wedd.Quantizer([0.25, 0.5])
    assert q.n_states == 3 and q.cuts == (0.25, 0.5)
    assert q(None) == q(float("nan")) == q("not a number") == wedd.UNAVAILABLE
    values = np.array([-1.0, 0.25, np.nextafter(0.25, 1), 0.5, np.nextafter(0.5, 1), 9.0, np.nan])
    assert q.apply(values).tolist() == [q(v) for v in values] == [0, 0, 1, 1, 2, 2, -1]
    with pytest.raises(ValueError):
        wedd.Quantizer([0.5, 0.5])
    with pytest.raises(ValueError):
        wedd.Quantizer([0.5, float("inf")])


# ----------------------------------------------------------------------------- WEDD fit


def test_missing_only_attribute_gives_no_cut():
    fit = wedd.fit(np.full(100, np.nan), np.repeat([0, 1], 50), profile="wedd_gaussian_mm_v1", n_anchor_train=100)
    assert fit.cuts == [] and fit.n_fit == 0 and fit.n_excluded == 100


def test_planted_cut_recovered_on_an_exact_gaussian_mixture():
    # SPEC §15.2 item 7 with an exact (quantile-grid) two-component mixture: the only zero-entropy candidate is the
    # midpoint of the symmetric gap, i.e. the planted cut
    stats = pytest.importorskip("scipy.stats")
    q = stats.norm.ppf((np.arange(500) + 0.5) / 500)
    planted_cut = 0.7
    x = np.concatenate([planted_cut - 2 + 0.3 * q, planted_cut + 2 + 0.3 * q])
    d = (x > planted_cut).astype(int)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    for profile in ("wedd_gaussian_mm_v1", "wedd_uniform_mm_v1"):
        fit = wedd.fit(x, d, profile=profile, n_anchor_train=1000)
        assert len(fit.cuts) == 1 and abs(fit.cuts[0] - planted_cut) < 0.02 * iqr


def test_minimum_leaf_and_anchor_count():
    assert wedd.min_leaf_for(100) == 10 and wedd.min_leaf_for(1000) == 20 and wedd.min_leaf_for(1001) == 21
    x, d = planted()
    fit = wedd.fit(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=1000)
    assert fit.min_leaf == 20
    for node in fit.nodes:
        if node["chosen_cut"] is not None:
            assert min(node["child_supports"]) >= 20
    with pytest.raises(ValueError, match="one anchor per patient"):
        wedd.fit(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=100)
    with pytest.raises(ValueError):
        wedd.fit(x, d + 1, profile="wedd_gaussian_mm_v1", n_anchor_train=1000)
    with pytest.raises(ValueError):
        wedd.fit(x, d, profile="no_such_profile", n_anchor_train=1000)


def test_pure_split_is_the_only_zero_entropy_candidate():
    x = np.arange(20, dtype=float)
    d = (x >= 10).astype(int)
    for profile in ("wedd_gaussian_mm_v1", "wedd_uniform_mm_v1", "entropy_only_v1"):
        fit = wedd.fit(x, d, profile=profile, n_anchor_train=20)
        assert fit.cuts == [9.5] and fit.cut_paths == ["0"]


def test_tie_break_smaller_cut_then_best_first_child():
    # mirror candidates 9.5 and 29.5 have identical entropy and child minimum support: the smaller cut wins at the
    # root; the right child then splits at 29.5 (entropy-only profile, so J is exactly symmetric)
    x = np.arange(40, dtype=float)
    d = ((x < 10) | (x >= 30)).astype(int)
    fit = wedd.fit(x, d, profile="entropy_only_v1", n_anchor_train=40)
    assert dict(zip(fit.cut_paths, fit.cuts, strict=True)) == {"0": 9.5, "0R": 29.5}


def test_three_planted_clusters_give_two_cuts_in_the_gaps():
    rng = np.random.default_rng(SEED_SYNTHETIC + 3)
    x = np.concatenate([rng.normal(c, 0.3, 200) for c in (-3.0, 0.0, 3.0)])
    d = (np.abs(x) < 1.5).astype(int)
    fit = wedd.fit(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=600)
    assert len(fit.cuts) == 2 and -2.2 < fit.cuts[0] < -0.8 and 0.8 < fit.cuts[1] < 2.2
    assert fit.cut_paths[0] == "0" or fit.cut_paths[1] == "0"
    assert len(wedd.fit(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=600, max_bins=2).cuts) == 1


def test_fit_is_deterministic_and_records_json_ready():
    x, d = planted()
    a = wedd.fit(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=600)
    b = wedd.fit(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=600)
    c = wedd.fit(x, d, profile="wedd_uniform_mm_v1", n_anchor_train=600)
    assert a.fit_hash == b.fit_hash != c.fit_hash
    json.dumps(a.thresholds_record())
    stored = wedd.fit(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=600, store_candidates=True)
    root = stored.nodes[0]
    assert root["candidates"]["t"].size == root["n_candidates"] and root["bandwidth"] > 0


def test_comparators_run_under_the_same_limits():
    x, d = planted()
    q = wedd.fit(x, d, profile="three_quantile_v1", n_anchor_train=600)
    assert 1 <= len(q.cuts) <= 2
    e = wedd.fit(x, d, profile="entropy_only_v1", n_anchor_train=600)
    assert len(e.cuts) == 1


def test_profiles_match_configs_wedd_yaml():
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((REPO / "configs" / "wedd.yaml").read_text(encoding="utf-8"))
    for name, profile in wedd.PROFILES.items():
        assert wedd.WeddProfile.from_config(cfg, name) == profile
    assert cfg["primary_profile"] == wedd.PRIMARY_PROFILE
    gate = cfg["stability_gate"]
    assert gate["replicates"] == wedd.BOOTSTRAP_REPLICATES and gate["recurrence_min"] == wedd.RECURRENCE_MIN
    assert cfg["per_object_stability"]["fold_mappers"] == wedd.FOLD_MAPPERS
    assert cfg["per_object_stability"]["agreement_required"] == f"{wedd.MIN_AGREE}_of_{wedd.FOLD_MAPPERS}"


# ----------------------------------------------------------------------------- bootstrap and per-object stability


def test_planted_cut_recurs_and_is_retained():
    x, d = planted()
    st = wedd.bootstrap_stability(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=600, seed=SEED_SYNTHETIC,
                                  replicates=40)
    assert st.cuts == st.fit.cuts and len(st.cuts) == 1
    assert st.recurrence[0] >= 0.6 and st.retained == (True,) and st.retained_cuts == st.cuts
    assert st.tolerance_basis == "iqr" and st.tolerance == pytest.approx(0.1 * st.fit.training_iqr)
    again = wedd.bootstrap_stability(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=600, seed=SEED_SYNTHETIC,
                                     replicates=40, groups=np.arange(x.size))
    assert again.recurrence == st.recurrence


def test_noise_cut_is_not_retained():
    rng = np.random.default_rng(SEED_SYNTHETIC + 2)
    x = rng.normal(0, 1, 400)
    d = rng.integers(0, 2, 400)
    st = wedd.bootstrap_stability(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=400, seed=SEED_SYNTHETIC,
                                  replicates=60)
    assert st.cuts, "the fixture must produce at least one raw cut for the gate to judge"
    assert all(r < 0.6 for r in st.recurrence) and st.retained_cuts == []


def test_per_object_stability_hand_table():
    fold = [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0], [-1, 1, 1, 1, 1], [1, 1, 1, -1, -1], [2, 2, 2, 2, 2]]
    final = [1, 1, 0, 1, 1, -1]
    out = wedd.per_object_stability(fold, final)
    assert out.stable.tolist() == [True, False, True, True, False, False]
    assert out.n_evaluated == 5 and out.disagreement_rate == pytest.approx(2 / 5)
    assert out.flags.tolist() == ["", "UNSTABLE_ESTIMATE", "", "", "UNSTABLE_ESTIMATE", ""]


def test_stability_gate():
    x, d = planted()
    st = wedd.bootstrap_stability(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=600, seed=1, replicates=20)
    stable = wedd.per_object_stability([[0] * 5] * 19 + [[0, 0, 0, 1, 1]], [0] * 20)       # 1 of 20 = 5 %
    unstable = wedd.per_object_stability([[0] * 5] * 17 + [[0, 0, 0, 1, 1]] * 3, [0] * 20)  # 3 of 20 = 15 %
    assert wedd.stability_gate(st, stable).eligible
    gate = wedd.stability_gate(st, unstable)
    assert not gate.eligible and gate.reasons == ("per_object_disagreement_above_limit",)
    none_retained = dataclasses.replace(st, retained=(False,))
    assert wedd.stability_gate(none_retained, stable).reasons == ("no_retained_cut",)


# ----------------------------------------------------------------------------- snapping and predicates (§11.3.2)


def test_snap_two_significant_figures_and_collisions():
    x = np.linspace(0.0, 1.0, 1000)
    s = wedd.snap_cuts(x, [0.3456, 0.6789], min_leaf=20)
    assert s.cuts == (0.35, 0.68) and [e["action"] for e in s.log] == ["snap", "snap"]
    dup = wedd.snap_cuts(x, [0.3412, 0.3448], min_leaf=20)
    assert dup.cuts == (0.34,) and [e["action"] for e in dup.log] == ["snap", "drop_duplicate"]


def test_snap_merges_under_supported_bins():
    x = np.arange(100, dtype=float)
    edge = wedd.snap_cuts(x, [4.5, 50.2], min_leaf=10)             # bin (-inf, 4.5] holds 5 values
    assert edge.cuts == (50.0,) and edge.log[-1]["action"] == "merge" and edge.log[-1]["dropped"] == 4.5
    middle = wedd.snap_cuts(x, [30.1, 35.2], min_leaf=10)          # (30, 35] holds 31..35, median 33: nearer 35
    assert middle.cuts == (30.0,) and middle.log[-1]["dropped"] == 35.0


def test_integer_and_named_level_snapping():
    counts = np.repeat(np.arange(6), 20)
    s = wedd.snap_cuts(counts, [1.5, 3.5], min_leaf=10, integer=True)
    assert s.cuts == (1.0, 3.0) and s.integer
    preds = wedd.bin_predicates("box_n", s)
    assert [p.name for p in preds] == ["box_n <= 1", "box_n in (1, 3]", "box_n >= 4"]
    named = wedd.snap_cuts(np.linspace(0, 1, 200), [0.12], min_leaf=10, named_levels={"small": 0.1, "large": 0.5})
    assert named.cuts == (0.1,) and named.levels == ("small",)


def test_bin_predicates_match_the_quantizer_states_exactly():
    cuts = (0.035, 0.12)
    preds = wedd.bin_predicates("box_union_fraction", cuts, display_name="box-union extent", display_unit="fraction")
    assert [p.op for p in preds] == ["<=", "in", ">"]
    q = wedd.Quantizer(cuts)
    rng = np.random.default_rng(SEED_SYNTHETIC)
    values = np.concatenate([rng.uniform(-0.1, 0.3, 500), cuts, [np.nextafter(c, 1) for c in cuts]])
    for v in values:
        hits = [i for i, p in enumerate(preds) if p.matches({"box_union_fraction": v})]
        assert hits == [q(v)]
    assert all(p.snapped() == p for p in preds)            # already snapped: learn_rulebook leaves them unchanged
    assert wedd.bin_predicates("f", ()) == ()
    assert [p.name for p in wedd.level_predicates("core_bilateral")] == [
        "core_bilateral == absent", "core_bilateral == uncertain", "core_bilateral == present"]


# ----------------------------------------------------------------------------- reconstructed Booleans (§11.3 item 3)


def test_boolean_thresholds_youden_and_central_band():
    p = np.linspace(0.0, 1.0, 101)
    ref = (p >= 0.5).astype(int)
    thr = wedd.fit_boolean_thresholds(p, ref)
    assert thr.theta == 0.5 and thr.details["youden_j"] == 1.0 and thr.details["k_band"] == 21
    inside = (p > thr.theta - thr.delta) & (p < thr.theta + thr.delta)
    assert inside.sum() == 21
    assert pr.snap_threshold(thr.lower) == thr.lower and pr.snap_threshold(thr.upper) == thr.upper
    assert thr.lower <= thr.theta <= thr.upper
    states = wedd.boolean_states(np.array([0.0, thr.lower, 0.5, thr.upper, 1.0, np.nan]), thr)
    assert states.tolist() == ["absent", "absent", "uncertain", "present", "present", None]
    with pytest.raises(ValueError):
        wedd.fit_boolean_thresholds(p, np.zeros_like(p))
