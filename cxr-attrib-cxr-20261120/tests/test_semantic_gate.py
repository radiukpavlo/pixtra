"""§9.6 per-feature metrics and the S13 gates (§11.2, D37) on synthetic arrays only."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from scipy import stats

from cxr_audit.transition import metrics as mt

R = 200


def test_anchor_is_the_smallest_salted_hash_per_patient():
    patients = np.array(["p1", "p1", "p2", "p3", "p3", "p3"])
    samples = np.array(["a", "b", "c", "d", "e", "f"])
    mask = mt.anchor_rows(patients, samples)
    assert mask.sum() == 3
    for p in ("p1", "p3"):
        rows = np.flatnonzero(patients == p)
        keys = [hashlib.sha256(f"anchor-v3|{p}|{samples[i]}".encode()).hexdigest() for i in rows]
        assert mask[rows[int(np.argmin(keys))]] and mask[rows].sum() == 1
    assert (mt.anchor_rows(patients[::-1], samples[::-1]) == mask[::-1]).all()


def test_weighted_statistics_equal_the_replicated_sample():
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(0)
    n = 60
    y = rng.normal(size=n)
    p = y + rng.normal(scale=0.7, size=n)
    p[:5] = p[5]                                                    # ties
    w = rng.integers(0, 4, size=n).astype(float)
    yr, pr = np.repeat(y, w.astype(int)), np.repeat(p, w.astype(int))
    assert mt._pearson(y, p, w) == pytest.approx(stats.pearsonr(yr, pr)[0])
    assert mt._spearman(y, p, w) == pytest.approx(stats.spearmanr(yr, pr)[0])
    assert mt._wmedian(np.abs(p - y), w) == pytest.approx(np.median(np.abs(pr - yr)))
    ccc = 2 * np.cov(yr, pr, bias=True)[0, 1] / (yr.var() + pr.var() + (yr.mean() - pr.mean()) ** 2)
    assert mt._lin_ccc(y, p, w) == pytest.approx(ccc)
    b = (y > 0).astype(float)
    br = np.repeat(b, w.astype(int))
    assert mt._auroc(b, p, w) == pytest.approx(roc_auc_score(br, pr))
    assert mt._average_precision(b, p, w) == pytest.approx(average_precision_score(br, pr))


def test_calibration_statistics_on_a_calibrated_sample():
    rng = np.random.default_rng(1)
    q = rng.uniform(0.05, 0.95, size=20000)
    y = (rng.uniform(size=q.size) < q).astype(float)
    w = np.ones_like(q)
    assert mt._calibration_slope(y, q, w) == pytest.approx(1.0, abs=0.06)
    assert mt._calibration_intercept(y, q, w) == pytest.approx(0.0, abs=0.04)
    assert mt._ece(y, q, w, mt.ece_edges(q)) < 0.02
    assert np.isnan(mt._calibration_slope(np.ones(10), np.full(10, 0.5), np.ones(10)))


def _toy(n_pat=120, seed=2):
    rng = np.random.default_rng(seed)
    patients = np.repeat([f"p{i:03d}" for i in range(n_pat)], 2)
    samples = np.array([f"s{i:04d}" for i in range(patients.size)])
    signal = rng.normal(size=patients.size)
    B = np.column_stack([signal, rng.normal(size=patients.size), (signal > 0).astype(float),
                         rng.poisson(2.0, size=patients.size).astype(float)])
    M = np.ones_like(B, dtype=bool)
    M[::7, 1] = False
    folds = np.repeat(np.arange(n_pat) % 5, 2)
    return rng, patients, samples, B, M, folds


def test_per_feature_metrics_and_failed_feature_manifest():
    rng, patients, _, B, M, _ = _toy()
    B_hat = B + rng.normal(scale=0.3, size=B.shape)
    targets = ["box_union_fraction", "noise", "flag", "n_lesions"]
    kinds = ["fraction", "fraction", "bool", "count"]
    records, manifest = mt.per_feature_metrics(
        B, B_hat, M, targets=targets, kinds=kinds, patients=patients, train_sd=[1.0, 0.0, 0.5, 1.4],
        primary_geometry=["box_union_fraction"], replicates=R)
    by = {r.target: r for r in records}
    union = by["box_union_fraction"].metrics
    assert union["mae"].status == "ok" and union["mae"].lower <= union["mae"].estimate <= union["mae"].upper
    assert union["pearson"].estimate > 0.9 and "bland_altman_upper" in union and "bland_altman_bias" not in by[
        "noise"].metrics
    assert by["noise"].n_rows == int(M[:, 1].sum())
    assert by["flag"].metrics["auroc"].estimate > 0.8 and "level_mae" in by["n_lesions"].metrics
    flagged = {(m["target"], m["metric"]) for m in manifest}
    assert ("noise", "mae_over_train_sd") in flagged and ("flag", "ece") in flagged
    records, manifest = mt.per_feature_metrics(
        B[:, [2]], B_hat[:, [2]], M[:, [2]], targets=["flag"], kinds=["bool"], patients=patients,
        probabilities={"flag": np.clip(B_hat[:, 2], 0.01, 0.99)}, replicates=R)
    assert records[0].metrics["ece"].status == "ok" and sum(records[0].extra["ece_bin_counts"]) == patients.size


def test_oof_baseline_excludes_the_held_out_fold():
    B = np.array([[1.0], [3.0], [10.0], [20.0]])
    M = np.array([[True], [True], [True], [False]])
    base = mt.oof_mean_baseline(B, M, np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(base[:, 0], [10.0, 10.0, 2.0, 2.0])


def test_reconstruction_gate_passes_signal_and_fails_noise_and_small_support():
    rng, patients, samples, B, M, folds = _toy()
    bhat = B.copy()
    bhat[:, 0] = B[:, 0] + rng.normal(scale=0.3, size=B.shape[0])          # strong reconstruction
    bhat[:, 1] = rng.normal(size=B.shape[0]) * 0.01 + B[M[:, 1], 1].mean()  # no better than the mean
    bhat[:, 2] = np.clip(B[:, 0] * 0.4 + 0.5, 0, 1)                         # raw Boolean score
    bhat[:, 3] = B[:, 3].mean()
    small = M.copy()
    small[38:, 3] = False                                                   # 19 anchor patients (< 20)
    res = mt.reconstruction_gate(B, bhat, small, targets=["s", "n", "b", "c"],
                                 kinds=["fraction", "fraction", "bool", "count"], patients=patients,
                                 sample_ids=samples, folds=folds, replicates=R)
    by = {r.target: r for r in res}
    assert by["s"].passed and by["s"].improvement.lower > 0 and by["s"].n_anchor_patients == 120
    assert not by["n"].passed and set(by["n"].reasons) & {"RECONSTRUCTION_POINT_ESTIMATE", "RECONSTRUCTION_LOWER_BOUND"}
    assert by["b"].passed and by["b"].brier_cf < by["b"].brier_baseline
    assert by["c"].reasons == ["DISCOVERY_SUPPORT"] and by["c"].improvement.status == "NE"
    assert mt.rank_eligible(res, ["b", "s", "n", "c"]) in (["s", "b"], ["b", "s"])


def test_rank_ties_follow_the_registry_order():
    iv = mt.Interval(0.2, 0.1, 0.3, R, R, "ok")
    res = [mt.GateResult(t, "fraction", 30, 1.0, 1.2, iv, None, None, True, []) for t in ("z", "a", "m")]
    assert mt.rank_eligible(res, ["m", "z", "a"]) == ["m", "z", "a"]
    with pytest.raises(ValueError):
        mt.rank_eligible(res, ["m", "z"])


def test_data_support_gates():
    _, patients, samples, B, M, _ = _toy(n_pat=60)
    anchors = mt.anchor_rows(patients, samples)
    B2 = B.copy()
    B2[:, 1] = 0.5                                                          # no variability
    M2 = M.copy()
    M2[anchors, 0] = np.arange(anchors.sum()) % 4 != 0                      # 75 % of anchors observed
    res = mt.data_support_gates(B2, M2, targets=["g", "flat", "flag", "cnt"],
                                kinds=["fraction", "fraction", "bool", "count"], patients=patients, anchors=anchors,
                                block_c=["g"], applicable=np.ones_like(M2),
                                definition_valid={"g": True, "flat": True, "flag": True})
    by = {r.target: r for r in res}
    assert by["g"].reasons == ["REFERENCE_AVAILABILITY_BLOCK_C"] and by["g"].details == {}
    assert by["flat"].reasons == ["VARIABILITY"]
    assert by["flag"].passed and by["flag"].counts["positive_patients"] >= 20
    assert "DEFINITION_OR_PROVENANCE" in by["cnt"].reasons


def _block_c_gate(M, applicable, *, anchors, patients, B):
    return mt.data_support_gates(B, M, targets=["g"], kinds=["fraction"], patients=patients, anchors=anchors,
                                 block_c=["g"], applicable=applicable)[0]


def test_block_c_availability_counts_applicable_anchor_rows_only():
    # PI decision A7-SCI-20261022-K17 (integrator's review of 547cee4/fb554fc, item 5); generated rows only
    _, patients, samples, B, _, _ = _toy(n_pat=60)
    anchors = mt.anchor_rows(patients, samples)
    rows = np.flatnonzero(anchors)                                          # 60 anchor rows, one per patient
    B = B[:, :1]
    M, applicable = np.ones_like(B, dtype=bool), np.ones_like(B, dtype=bool)
    M[rows[:10], 0] = False                                                 # 50 / 60 observed: 0.833 passes
    kw = {"anchors": anchors, "patients": patients, "B": B}
    base = _block_c_gate(M, applicable, **kw)
    assert base.passed and base.counts["observed_anchor_share"] == pytest.approx(50 / 60)
    assert base.counts["applicable_anchor_rows"] == 60 and base.counts["not_applicable_anchor_rows"] == 0
    # unchanged when no NOT_APPLICABLE row is present: the same share as all anchors
    assert base.counts["observed_anchor_share"] == base.counts["observed_anchor_rows"] / base.counts["anchor_rows"]
    M[rows[10:20], 0] = False                                               # 40 / 60 observed: fails
    assert _block_c_gate(M, applicable, **kw).reasons == ["REFERENCE_AVAILABILITY_BLOCK_C"]
    applicable[rows[:15], 0] = False                                        # 15 unobserved rows NOT_APPLICABLE
    excluded = _block_c_gate(M, applicable, **kw)                           # 40 / 45 = 0.889: passes
    assert excluded.passed and excluded.counts["observed_anchor_share"] == pytest.approx(40 / 45)
    assert excluded.counts["applicable_anchor_rows"] == 45 and excluded.counts["not_applicable_anchor_rows"] == 15
    assert excluded.counts["anchor_rows"] == 60 and excluded.counts["observed_anchor_rows"] == 40
    # QC_BLOCKED, missing, uncertain or not-localizable rows are unobserved but applicable: they stay in the denominator
    applicable[rows[:15], 0] = True
    kept = _block_c_gate(M, applicable, **kw)
    assert kept.counts["observed_anchor_share"] == pytest.approx(40 / 60) and not kept.passed
    non_anchor = np.flatnonzero(~anchors)                                   # non-anchor rows never count
    applicable[non_anchor, 0] = False
    M[non_anchor, 0] = False
    assert _block_c_gate(M, applicable, **kw).counts["applicable_anchor_rows"] == 60


def test_zero_applicable_anchor_rows_fail_typed_without_a_share():
    _, patients, samples, B, _, _ = _toy(n_pat=60)
    anchors = mt.anchor_rows(patients, samples)
    B = B[:, :1]
    M = ~anchors[:, None]                                                   # observed only off the anchors
    res = _block_c_gate(M, M.copy(), anchors=anchors, patients=patients, B=B)   # every anchor row NOT_APPLICABLE
    assert not res.passed and res.reasons == ["REFERENCE_AVAILABILITY_BLOCK_C"]
    assert res.counts["observed_anchor_share"] is None and res.counts["applicable_anchor_rows"] == 0
    assert res.details == {"REFERENCE_AVAILABILITY_BLOCK_C": "no_applicable_anchor_rows"}


def test_block_c_availability_refuses_a_missing_or_misshaped_applicability_mask():
    _, patients, samples, B, M, _ = _toy(n_pat=60)
    anchors = mt.anchor_rows(patients, samples)
    kw = {"targets": ["g", "flat", "flag", "cnt"], "kinds": ["fraction", "fraction", "bool", "count"],
          "patients": patients, "anchors": anchors}
    with pytest.raises(ValueError, match="applicability mask .* none was supplied"):
        mt.data_support_gates(B, M, block_c=["g"], **kw)
    for bad in (np.ones((B.shape[0], 3), dtype=bool), np.ones(B.shape[0], dtype=bool), np.ones(B.shape),
                np.full(B.shape, "OBSERVED", dtype=object)):
        with pytest.raises(ValueError, match="Boolean array of shape"):
            mt.data_support_gates(B, M, block_c=["g"], applicable=bad, **kw)
    applicable = np.ones_like(M)
    applicable[0, 0] = False                                                # an OBSERVED cell marked NOT_APPLICABLE
    with pytest.raises(ValueError, match="observed reference on a NOT_APPLICABLE row"):
        mt.data_support_gates(B, M, block_c=["g"], applicable=applicable, **kw)
    plain = mt.data_support_gates(B, M, **kw)                               # no block-C target: no mask needed
    assert all("applicable_anchor_rows" not in r.counts for r in plain)


def test_s13_reads_applicability_from_the_b_states():
    # the helper gate_stage calls, on a generated B table whose block-C column mixes the unobserved states (K17)
    from cxr_audit.stageio.contract import NOT_APPLICABLE, STATES, BTable, load_registry
    from cxr_audit.stageio.fitting import applicability

    assert NOT_APPLICABLE in STATES
    reg = load_registry()
    mix = ["OBSERVED", "NOT_APPLICABLE", "QC_BLOCKED", "UNCERTAIN", "NOT_LOCALIZABLE"]
    states = np.array([[mix[i % 5], "OBSERVED"] for i in range(60)], dtype=object)   # 12 rows of each state
    values = np.where(states == "OBSERVED", 0.4 + 0.01 * (np.arange(60) % 7)[:, None], np.nan)
    ids = tuple(f"s{i:03d}" for i in range(60))
    B = BTable("padchest_gr", ids, np.array([f"p{i:03d}" for i in range(60)], dtype=object),
               np.array(["train"] * 60, dtype=object), (reg["box_centroid_x"], reg["box_union_fraction"]), values,
               states)
    mask = applicability(B)
    assert mask.dtype == bool and mask.shape == (60, 2) and mask[:, 1].all()
    assert (~mask[:, 0]).sum() == 12 and not (~mask[:, 0] & (states[:, 0] != "NOT_APPLICABLE")).any()
    res = mt.data_support_gates(B.values, B.M, targets=list(B.names), kinds=list(B.kinds),
                                patients=B.patient_ids, anchors=np.ones(60, bool), block_c=list(B.names),
                                applicable=mask)
    c = res[0].counts                                  # QC_BLOCKED, UNCERTAIN, NOT_LOCALIZABLE stay in the denominator
    assert (c["anchor_rows"], c["applicable_anchor_rows"], c["not_applicable_anchor_rows"]) == (60, 48, 12)
    assert c["observed_anchor_rows"] == 12 and c["observed_anchor_share"] == pytest.approx(12 / 48)
    assert res[1].counts["observed_anchor_share"] == 1.0 and res[1].counts["not_applicable_anchor_rows"] == 0
