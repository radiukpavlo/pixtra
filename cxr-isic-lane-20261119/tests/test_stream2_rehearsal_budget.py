"""The project guard's one shared projection with ``fixed_usd`` added once (rehearsal ruling B4). Generated waves
only; the rates are the configured snapshot, read as configuration, not as a current price."""
from __future__ import annotations

import math

import pytest

from cxr_audit import config
from cxr_audit.cloud import budget


@pytest.fixture(scope="module")
def rates():
    return budget.Rates.from_config(config.load_v4("cloud"))


def _wave(fixed=0.0, n_fits=4, hours=0.25):
    return budget.WaveSpec("REH-generated", "REH", n_fits, hours, "L40S", 4.0, 16.0, fixed)


def test_fixed_usd_enters_the_projection_once_whatever_the_number_of_fits(rates):
    for n_fits in (1, 4, 9):
        hourly_only = budget.project_wave(_wave(n_fits=n_fits), rates)
        assert hourly_only == n_fits * 0.25 * budget.hourly_rate(_wave(n_fits=n_fits), rates)
        assert budget.project_wave(_wave(0.5, n_fits=n_fits), rates) == pytest.approx(hourly_only + 0.5, abs=1e-12)


def test_check_wave_uses_the_same_projection_as_project_wave(rates):
    policy = budget.BudgetPolicy(cap_usd=250.0, safety_factor=1.5, storage_reserve_usd=10.0)
    for fixed in (0.0, 0.25, 3):
        wave = _wave(fixed)
        projection = budget.check_wave(wave, rates, policy, committed_usd=0.0)
        assert projection.projected_usd == budget.project_wave(wave, rates)
        assert projection.guarded_usd == projection.projected_usd * 1.5
    tight = budget.BudgetPolicy(cap_usd=10.0 + 1.5 * budget.project_wave(_wave(), rates), safety_factor=1.5,
                                storage_reserve_usd=10.0)
    assert budget.check_wave(_wave(), rates, tight, committed_usd=0.0).approved
    with pytest.raises(budget.BudgetExceeded):
        budget.check_wave(_wave(0.01), rates, tight, committed_usd=0.0)      # the fixed charge alone breaches


@pytest.mark.parametrize("fixed", [-0.01, math.nan, math.inf, "0.5", True, None])
def test_fixed_usd_must_be_a_finite_nonnegative_number(fixed):
    with pytest.raises(ValueError, match="fixed_usd"):
        _wave(fixed)


def test_a_wave_without_fixed_usd_projects_as_before(rates):
    wave = budget.WaveSpec("S07-w1", "S07", 128, 0.3, "L40S", 8.0, 32.0)
    assert wave.fixed_usd == 0.0
    assert budget.project_wave(wave, rates) == 128 * 0.3 * budget.hourly_rate(wave, rates)
