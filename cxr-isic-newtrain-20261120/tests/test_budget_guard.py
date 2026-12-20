"""Projected-cost guard and ledgers (ADR-0004 decisions 11 and 35: $100 cumulative cap, L40S pinned)."""
from __future__ import annotations

import csv

import pytest
from conftest import REPO, require_module

budget = require_module("cxr_audit.cloud.budget")
config = require_module("cxr_audit.config")


@pytest.fixture(scope="module")
def cloud_cfg():
    return config.load_v4("cloud")


def _wave(n_fits=128, hours=0.3, wave_id="S07-w1"):
    return budget.WaveSpec(wave_id=wave_id, stage="S07", n_fits=n_fits, est_hours_per_fit=hours, gpu="L40S",
                           cpu_cores=8.0, memory_gib=32.0)


def test_rates_snapshot_and_policy(cloud_cfg):
    rates = budget.Rates.from_config(cloud_cfg)
    assert rates.snapshot_date == "2026-10-14"
    assert rates.gpu_usd_per_hour == {"L40S": 1.95, "A100-40GB": 2.10, "A100-80GB": 2.50, "H100": 3.95, "L4": 0.80,
                                      "T4": 0.59}
    assert (rates.cpu_usd_per_core_hour, rates.memory_usd_per_gib_hour, rates.volume_usd_per_gib_month) == (0.0473, 0.008, 0.09)
    policy = budget.BudgetPolicy.from_config(cloud_cfg)
    assert policy.cap_usd == 200.0 and policy.safety_factor >= 1.0


def test_projection_arithmetic(cloud_cfg):
    rates = budget.Rates.from_config(cloud_cfg)
    hourly = 1.95 + 8 * 0.0473 + 32 * 0.008
    assert budget.hourly_rate(_wave(), rates) == pytest.approx(hourly)
    assert budget.project_wave(_wave(), rates) == pytest.approx(128 * 0.3 * hourly)


def test_guard_approves_within_cap_and_refuses_a_breach(cloud_cfg):
    rates = budget.Rates.from_config(cloud_cfg)
    policy = budget.BudgetPolicy(cap_usd=250.0, safety_factor=1.5, storage_reserve_usd=40.0)
    ok = budget.check_wave(_wave(), rates, policy, committed_usd=0.0)
    assert ok.approved and ok.headroom_after_usd >= 0
    assert ok.guarded_usd == pytest.approx(ok.projected_usd * 1.5)
    with pytest.raises(budget.BudgetExceeded):
        budget.check_wave(_wave(), rates, policy, committed_usd=100.0)
    exactly = 250.0 - 40.0 - ok.guarded_usd
    assert budget.check_wave(_wave(), rates, policy, committed_usd=exactly).approved   # equality is allowed
    with pytest.raises(KeyError):
        budget.hourly_rate(budget.WaveSpec("w", "S07", 1, 1.0, "B200", 1.0, 1.0), rates)
    with pytest.raises(ValueError):
        budget.WaveSpec("w", "S07", 0, 1.0, "L40S", 1.0, 1.0)


def test_credits_only_rule_caps_waves_at_the_credits_remaining(cloud_cfg):
    rates = budget.Rates.from_config(cloud_cfg)
    policy = budget.BudgetPolicy(cap_usd=250.0, safety_factor=1.5, storage_reserve_usd=10.0, credits_only=True)
    with pytest.raises(budget.BudgetExceeded, match="credits remaining"):
        budget.check_wave(_wave(), rates, policy, committed_usd=0.0)            # not entered: refused
    guarded = budget.project_wave(_wave(), rates) * 1.5
    ok = budget.check_wave(_wave(), rates, policy, committed_usd=0.0, credits_remaining_usd=guarded + 10.0)
    assert ok.approved and ok.credits_remaining_usd == pytest.approx(guarded + 10.0)
    with pytest.raises(budget.BudgetExceeded):
        budget.check_wave(_wave(), rates, policy, committed_usd=0.0, credits_remaining_usd=guarded + 9.0)
    assert budget.BudgetPolicy.from_config(cloud_cfg).credits_only is True


def test_ledger_round_trip_and_committed_spend(tmp_path, cloud_cfg):
    ledger = budget.ensure_ledger(tmp_path / "modal_ledger.csv", budget.MODAL_LEDGER_COLUMNS)
    assert budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS) == []
    small = _wave(n_fits=4, hours=0.3, wave_id="S06-a")
    projection = budget.approve_wave(small, ledger, cloud_cfg, credits_remaining_usd=120.0)
    budget.record_submission(ledger, small, projection, run_id="r1", client="test")
    rows = budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)
    assert len(rows) == 1 and rows[0]["action"] == "wave_submitted" and rows[0]["utc"]
    assert rows[0]["note"] == "credits_remaining_usd=120.00"
    assert budget.committed_spend(rows) == pytest.approx(projection.projected_usd, abs=1e-4)
    budget.record_reconciliation(ledger, "S06-a", 1.25, note="dashboard")
    assert budget.committed_spend(budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)) == pytest.approx(1.25)
    with pytest.raises(budget.LedgerError):
        budget.record_reconciliation(ledger, "S06-a", 1.0)              # reconciled once only
    with pytest.raises(budget.LedgerError):
        budget.record_reconciliation(ledger, "never-submitted", 1.0)
    with pytest.raises(budget.LedgerError):
        budget.append_ledger(ledger, [{"action": "teleport"}], budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)


def test_a_wave_id_is_submitted_once_and_in_flight_waves_count_against_the_credits(tmp_path, cloud_cfg):
    ledger = budget.ensure_ledger(tmp_path / "modal_ledger.csv", budget.MODAL_LEDGER_COLUMNS)
    first = _wave(n_fits=4, hours=0.3, wave_id="S06-a")
    projection = budget.approve_wave(first, ledger, cloud_cfg, credits_remaining_usd=60.0)
    assert projection.in_flight_usd == 0.0
    budget.record_submission(ledger, first, projection, run_id="r1")
    with pytest.raises(budget.LedgerError, match="submitted once"):
        budget.record_submission(ledger, first, projection, run_id="r1")
    rows = budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)
    assert len(rows) == 1 and budget.in_flight_spend(rows) == pytest.approx(projection.projected_usd, abs=1e-4)
    policy = budget.BudgetPolicy.from_config(cloud_cfg)
    second = _wave(n_fits=4, hours=0.3, wave_id="S06-b")
    guarded = projection.guarded_usd
    in_flight = budget.in_flight_spend(rows) * policy.safety_factor
    # The credits shown would cover the second wave alone, but not with the first still running.
    credits = policy.storage_reserve_usd + guarded + in_flight / 2
    with pytest.raises(budget.BudgetExceeded, match="in-flight"):
        budget.approve_wave(second, ledger, cloud_cfg, credits_remaining_usd=credits)
    ok = budget.approve_wave(second, ledger, cloud_cfg, credits_remaining_usd=credits + in_flight)
    assert ok.approved and ok.in_flight_usd == pytest.approx(budget.in_flight_spend(rows))
    budget.record_reconciliation(ledger, "S06-a", 0.5)
    assert budget.in_flight_spend(budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)) == 0.0


def test_ledger_header_mismatch_is_refused(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("utc,action\n", encoding="utf-8")
    with pytest.raises(budget.LedgerError):
        budget.read_ledger(path, budget.MODAL_LEDGER_COLUMNS)
    with pytest.raises(budget.LedgerError):
        budget.read_ledger(tmp_path / "absent.csv", budget.MODAL_LEDGER_COLUMNS)


@pytest.mark.parametrize("name,columns", [("modal_ledger.csv", "MODAL_LEDGER_COLUMNS"),
                                          ("colab_ledger.csv", "COLAB_LEDGER_COLUMNS")])
def test_tracked_ledgers_have_the_expected_header(name, columns):
    with (REPO / "cloud" / name).open(encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh))
    assert tuple(header) == getattr(budget, columns)
