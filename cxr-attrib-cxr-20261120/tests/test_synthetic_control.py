"""End-to-end synthetic implementation control (Section 15.2 item 13).

A 10-d formal space, a known affine transition to a 6-d semantic space, three planted rules over
semantic thresholds. Thresholds and rules are recovered from the fitted discretizer and rule objects,
never from proxies. This is an algorithm test, not simulated clinical evidence.
"""
from __future__ import annotations

import pytest
from conftest import SEED_SYNTHETIC, require_module


@pytest.fixture
def control():
    return require_module("cxr_audit.eval.synthetic_control")


def test_exact_recovery_at_zero_noise(control):
    result = control.run(seed=SEED_SYNTHETIC, noise_sd=0.0)
    assert result.rules_recovered_exactly == 3
    assert result.n_rules == 3 and result.default_correct              # in order, nothing extra, correct default
    assert result.max_threshold_error < 0.02
    assert result.macro_f1 > 0.99


@pytest.mark.parametrize("noise_sd", [0.03, 0.06, 0.10, 0.15, 0.20])
def test_degradation_is_reported_not_hidden(control, noise_sd):
    result = control.run(seed=SEED_SYNTHETIC, noise_sd=noise_sd)
    assert 0.0 <= result.macro_f1 <= 1.0
    assert result.thresholds_from_fitted_objects is True
