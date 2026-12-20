"""Colab (ADR-0004 decision 35): S08 and the bridge on the pinned L4, a compute-unit guard, and the session ledger."""
from __future__ import annotations

import pytest
from conftest import require_module

colab = require_module("cxr_audit.cloud.colab")
budget = require_module("cxr_audit.cloud.budget")
config = require_module("cxr_audit.config")


def test_sandbox_session_rows(tmp_path):
    ledger = tmp_path / "colab_ledger.csv"
    colab.append_session_row(ledger, action="run_started", run_id="sandbox-1", gpu="Tesla T4")
    colab.append_session_row(ledger, action="run_completed", run_id="sandbox-1", gpu="Tesla T4", compute_units="1.9")
    rows = budget.read_ledger(ledger, budget.COLAB_LEDGER_COLUMNS)
    assert [r["action"] for r in rows] == ["run_started", "run_completed"] and rows[1]["compute_units"] == "1.9"
    with pytest.raises(ValueError):
        colab.append_session_row(ledger, action="weights", run_id="x", gpu="A100")


def test_study_fits_run_only_on_the_l4():
    ok = {"gpu": "NVIDIA L4, 550.54.15", "ok": True}
    with pytest.raises(colab.WrongRuntime, match="prohibited"):
        colab.require_study_gpu(ok)
    assert colab.gpu_names("NVIDIA L40S, 550.54.15\n") == ["NVIDIA L40S"]
    for gpu in ("NVIDIA L40S, 550.54.15", "NVIDIA A100-SXM4-40GB, 550.54.15", "Tesla T4, 550.54.15",
                "NVIDIA RTX PRO 6000 Blackwell Server Edition, 575.57", "", "NVIDIA L4, 1\nTesla T4, 1"):
        with pytest.raises(colab.WrongRuntime):
            colab.require_study_gpu({"gpu": gpu, "ok": True})
    with pytest.raises(colab.WrongRuntime):
        colab.require_study_gpu({**ok, "ok": False})                      # e.g. wrong Python or CUDA not visible


def test_compute_unit_guard():
    policy = budget.ComputeUnitPolicy(safety_factor=1.5, est_l4_hours_per_fit=0.9, units_per_l4_hour=2.0)
    p = budget.check_colab_wave("S08-cnxt_grid-s17", "S08", 5, policy, balance_units=13.5)
    assert p.approved and p.projected_units == pytest.approx(9.0) and p.guarded_units == pytest.approx(13.5)
    with pytest.raises(budget.BudgetExceeded, match="exceeds the balance"):
        budget.check_colab_wave("S08-w", "S08", 5, policy, balance_units=13.4)
    with pytest.raises(budget.BudgetExceeded, match="balance read"):
        budget.check_colab_wave("S08-w", "S08", 5, policy, balance_units=None)
    unmeasured = budget.ComputeUnitPolicy(safety_factor=1.5, est_l4_hours_per_fit=0.9)
    with pytest.raises(budget.BudgetExceeded, match="not measured yet"):
        budget.check_colab_wave("S08-w", "S08", 1, unmeasured, balance_units=400.0)
    with pytest.raises(ValueError):
        budget.check_colab_wave("S08-w", "S08", 0, policy, balance_units=400.0)


def test_configured_policy_refuses_until_s04_measures_the_rate():
    policy = budget.ComputeUnitPolicy.from_config(config.load_v4("cloud"))
    assert policy.safety_factor == 1.5 and policy.units_per_l4_hour is None
    with pytest.raises(budget.BudgetExceeded, match="not measured yet"):
        budget.check_colab_wave("S08-w", "S08", 5, policy, balance_units=400.0)


def test_colab_submission_row(tmp_path):
    ledger = budget.ensure_ledger(tmp_path / "colab_ledger.csv", budget.COLAB_LEDGER_COLUMNS)
    policy = budget.ComputeUnitPolicy(safety_factor=1.5, est_l4_hours_per_fit=0.9, units_per_l4_hour=1.7)
    projection = budget.check_colab_wave("S08-cnxt_grid-s17", "S08", 5, policy, balance_units=400.0)
    with pytest.raises(ValueError, match="route"):
        budget.record_colab_submission(ledger, projection, run_id="r1", gpu=colab.STUDY_GPU, route="browser")
    budget.record_colab_submission(ledger, projection, run_id="r1", gpu=colab.STUDY_GPU, route="cli")
    (row,) = budget.read_ledger(ledger, budget.COLAB_LEDGER_COLUMNS)
    assert (row["action"], row["gpu"], row["n_fits"], row["balance_units"]) == ("wave_submitted", "NVIDIA L4", "5",
                                                                                 "400.00")
    assert row["route"] == "cli"   # decision 36: the route of every study wave is ledgered
    assert float(row["projected_units"]) == pytest.approx(7.65)
