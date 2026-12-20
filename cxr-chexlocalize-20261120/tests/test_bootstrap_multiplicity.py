"""Patient-cluster bootstrap and multiplicity (SPECIFICATION.md §13.1, §13.3): synthetic algorithm controls."""
from __future__ import annotations

import pytest
from conftest import SEED_SYNTHETIC, require_module

np = pytest.importorskip("numpy", reason="numpy required for the bootstrap controls")


@pytest.fixture
def boot():
    return require_module("cxr_audit.eval.bootstrap")


@pytest.fixture
def mult():
    return require_module("cxr_audit.eval.multiplicity")


def test_draws_are_shared_and_reproducible(boot):
    a = boot.make_draws(["p3", "p1", "p2", "p1"], replicates=50, seed=7)
    b = boot.make_draws(["p1", "p2", "p3"], replicates=50, seed=7)
    assert (a.patients == np.array(["p1", "p2", "p3"])).all()
    assert (a.counts == b.counts).all() and (a.counts.sum(axis=1) == 3).all()


def test_patient_weighting_averages_within_patient_first(boot):
    d = boot.make_draws(["a", "b"], replicates=10, seed=1)
    codes = d.codes(["a", "a", "a", "b"])
    pm, has = boot.patient_means(np.array([1.0, 1.0, 1.0, 3.0]), codes, d.n_patients)
    assert boot.weighted_patient_mean(pm, has) == 2.0       # not the study mean 1.5
    with pytest.raises(ValueError):
        d.codes(["c"])


def test_interval_is_ne_below_95_percent_valid(boot):
    reps = np.r_[np.linspace(0, 1, 90), np.full(10, np.nan)]
    iv = boot.percentile_interval(0.5, reps)
    assert iv.status == "NE" and iv.reason == "fewer_than_95_percent_valid_replicates"
    ok = boot.percentile_interval(0.5, np.linspace(0, 1, 101))
    assert ok.status == "ok" and np.isclose(ok.lower, 0.025) and np.isclose(ok.upper, 0.975)


def test_bootstrap_p_value_agrees_with_the_percentile_interval(boot):
    rng = np.random.default_rng(SEED_SYNTHETIC)
    for shift in (0.0, 0.05, 0.2):
        reps = rng.normal(shift, 0.1, size=2000)
        iv = boot.percentile_interval(shift, reps)
        p = boot.bootstrap_p_value(reps, 0.0)
        assert (iv.lower > 0) == (p < 0.05) or abs(iv.lower) < 1e-3


def test_paired_contrast_uses_the_same_draws(boot):
    rng = np.random.default_rng(SEED_SYNTHETIC + 1)
    groups = np.repeat(np.arange(200), 2)
    d = boot.make_draws(groups, replicates=200, seed=11)
    codes = d.codes(groups)
    e1 = np.abs(rng.normal(size=400))
    e2 = e1 + 0.1

    def contrast(counts):
        m1 = boot.weighted_patient_mean(*boot.patient_means(e1, codes, d.n_patients), counts)
        m2 = boot.weighted_patient_mean(*boot.patient_means(e2, codes, d.n_patients), counts)
        return np.asarray(m2) - np.asarray(m1)

    iv, reps = boot.patient_cluster_bootstrap(contrast, d)
    assert np.allclose(reps, 0.1) and np.isclose(iv.estimate, 0.1)


def test_benjamini_hochberg_matches_hand_computation(mult):
    r = mult.benjamini_hochberg([0.01, 0.04, 0.03, 0.20], q=0.05, names=list("abcd"))
    # sorted 0.01, 0.03, 0.04, 0.20 against 0.0125, 0.025, 0.0375, 0.05: only rank 1 passes
    assert r.rejected.tolist() == [True, False, False, False]
    assert np.allclose(r.adjusted, [0.04, 0.0533333, 0.0533333, 0.20], atol=1e-6)


def test_ne_member_counts_toward_the_family_and_is_never_rejected(mult):
    r = mult.benjamini_hochberg([0.01, float("nan")], q=0.05)
    assert r.rejected.tolist() == [True, False] and np.isnan(r.adjusted[1])
    r2 = mult.benjamini_hochberg([0.03, float("nan")], q=0.05)
    assert r2.rejected.tolist() == [False, False]          # 0.03 > 0.05 * 1 / 2: the NE member still counts


def test_fixed_sequence_tests_h2_only_after_h1(mult):
    assert mult.fixed_sequence(0.09, 0.5) == mult.SequenceResult(False, False, None)
    assert mult.fixed_sequence(0.11, -0.01) == mult.SequenceResult(True, True, False)
    assert mult.fixed_sequence(float("nan"), 0.5).h1_accepted is False
    assert len(mult.FAMILY_F6) == 5 and mult.FAMILY_F6[-1] == "superiority_over_mean_cnxt_grid"


def test_the_presence_reference_never_enters_a_bh_family(mult):
    assert mult.PRESENCE_REFERENCE in mult.DESCRIPTIVE_ONLY
    with pytest.raises(ValueError, match="never enters a Benjamini-Hochberg family"):
        mult.benjamini_hochberg([0.01, 0.2], names=["presence_reference.rho.cnxt_grid.s17.all.test", "interaction"])
    with pytest.raises(ValueError, match="never enters"):
        mult.bh_by_family({"F6": {"Presence_Reference.rho_family.cnxt_grid.s17.all.test.band": 0.01}})
