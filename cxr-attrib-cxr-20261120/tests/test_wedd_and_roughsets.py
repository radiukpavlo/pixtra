"""WEDD edge behaviour, planted-cut recovery and rough-set definitions (Section 15.2 items 6-7; Section 11)."""
from __future__ import annotations

import pytest
from conftest import SEED_SYNTHETIC, require_module

np = pytest.importorskip("numpy", reason="numpy required to run the WEDD/rough-set synthetic-control tests")


@pytest.fixture
def wedd():
    return require_module("cxr_audit.semtra.wedd")


@pytest.fixture
def rough():
    return require_module("cxr_audit.semtra.roughsets")


def test_planted_cut_recovered_at_zero_noise(wedd):
    # §15.2 item 7: an exact Gaussian mixture (deterministic component quantiles), not a random draw. With random
    # draws the only separating candidate is the midpoint of a random gap (0.0804 for this seed, against a tolerance
    # of 0.0795), so the planted cut was not identifiable to 0.02 IQR; the assertion is unchanged.
    from scipy.stats import norm

    q = norm.ppf((np.arange(500) + 0.5) / 500)
    x = np.concatenate([-2 + 0.3 * q, 2 + 0.3 * q])
    d = (x > 0).astype(int)
    fit = wedd.fit(x, d, profile="wedd_gaussian_mm_v1", n_anchor_train=1000)
    assert len(fit.cuts) == 1
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    assert abs(fit.cuts[0] - 0.0) < 0.02 * iqr


def test_bins_are_right_closed_at_every_cut(wedd):
    q = wedd.Quantizer(cuts=[0.25, 0.5])
    assert q(0.25) == 0 and q(np.nextafter(0.25, 1)) == 1
    assert q(0.5) == 1 and q(np.nextafter(0.5, 1)) == 2


def test_constant_attribute_produces_no_cut(wedd):
    fit = wedd.fit(np.ones(200), np.repeat([0, 1], 100), profile="wedd_gaussian_mm_v1", n_anchor_train=200)
    assert fit.cuts == []


def test_uniform_profile_runs_on_same_fixture(wedd):
    rng = np.random.default_rng(SEED_SYNTHETIC + 1)
    x = np.concatenate([rng.normal(-2, 0.3, 300), rng.normal(2, 0.3, 300)])
    d = (x > 0).astype(int)
    fit = wedd.fit(x, d, profile="wedd_uniform_mm_v1", n_anchor_train=600)
    assert 1 <= len(fit.cuts) <= 2


def test_lower_upper_boundary_match_hand_computation(rough):
    table = {
        "a": ("s0", 1), "b": ("s0", 1), "c": ("s1", 0), "d": ("s1", 1), "e": ("s2", 0),
    }
    signatures = {k: v[0] for k, v in table.items()}
    decisions = {k: v[1] for k, v in table.items()}
    approx = rough.approximations(signatures, decisions, decision_value=1)
    assert approx.lower == {"a", "b"}
    assert approx.upper == {"a", "b", "c", "d"}
    assert approx.boundary == {"c", "d"}


def test_variable_precision_granules_are_not_strict(rough):
    # 9 of 10 members agree: admitted at beta = 0.10, never flagged STRICT
    signatures = {f"x{i}": "s0" for i in range(10)}
    decisions = {f"x{i}": (1 if i < 9 else 0) for i in range(10)}
    granules = rough.granules(signatures, decisions, beta=0.10)
    (g,) = granules
    assert g.tier == "VARIABLE_PRECISION" and abs(g.confidence - 0.9) < 1e-12
    strict = rough.granules(signatures, decisions, beta=0.0)
    assert strict == []
