"""S04 operational amendment A7-CFG-20261023-S04: the Modal timeout is the PI-confirmed S04-qualified value.

The committed S04 attempt-3 record and its three evidence files are read as they are and never modified. The wave
guard runs only on a ``tmp_path`` copy whose canonical record is a visibly SYNTHETIC acceptance fixture carrying the
PI-confirmed bound: the committed record stays ``measured_pending_review`` and nothing here accepts it. The real
configs and the 14-October rate snapshot are used; no Modal call, no new measurement."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import pytest

from cxr_audit import config
from cxr_audit.cloud import budget
from cxr_audit.cloud import wave_journal as wj

REPO = Path(__file__).resolve().parents[1]
ATTEMPT = "cloud/qualification/S04-train-qualify-20261020T151228Z"
RECORD_SHA256 = "4f31ca9a9dbd21b4c5340203e6d67677c9fec2c0eb6bdbd18ff749c029ba02bc"
LONGEST_S = 2737.4857079721587                         # ConvNeXt-T, the longest of the three qualified fits
MICROBATCH = {"convnext_tiny": 16, "resnet50": 16, "detector": 8}
SYNTHETIC = "SYNTHETIC TEST FIXTURE: not an acceptance or review of the S04 record"


def cloud():
    return config.load_v4("cloud", REPO)


def hourly(cloud_cfg):
    """The rate modal_app.py passes to the guard: the pinned GPU plus the configured CPU and memory."""

    modal = cloud_cfg["modal"]
    wave = budget.WaveSpec(wave_id="S04-amendment-rate", stage="S06", n_fits=1, est_hours_per_fit=1.0,
                           gpu=modal["gpu"], cpu_cores=float(modal["cpu"]), memory_gib=float(modal["memory_gib"]))
    return budget.hourly_rate(wave, budget.Rates.from_config(cloud_cfg))


def copy_evidence(repo):
    for role in wj.QUALIFICATION_EVIDENCE_ROLES:
        target = repo / ATTEMPT / f"{role}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO / ATTEMPT / f"{role}.json").read_bytes())


def synthetic_acceptance(repo, bound=17.25):
    copy_evidence(repo)
    record = json.loads((REPO / ATTEMPT / "record.json").read_bytes())
    record.update(status="accepted", authorization=SYNTHETIC, review=SYNTHETIC, max_worst_case_fit_usd=bound)
    path = repo / wj.QUALIFICATION_PATH
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def require(path, repo, cloud_cfg, stage):
    return wj.require_training_qualification(
        path, cloud_cfg, hourly_usd=hourly(cloud_cfg), repo=repo, stage=stage,
        finetune_cfg=config.load_v4("finetune", REPO), models_cfg=config.load_v4("models", REPO),
        detector_cfg=config.load_yaml(REPO / wj.DETECTOR_CONFIG))


def test_the_configured_timeout_is_the_confirmed_value_of_the_committed_record():
    modal = cloud()["modal"]
    policy = modal["timeout_policy"]
    raw = (REPO / policy["qualification_record"]).read_bytes()
    assert policy["qualification_record"] == f"{ATTEMPT}/record.json"
    assert hashlib.sha256(raw).hexdigest() == policy["qualification_sha256"] == RECORD_SHA256
    record = json.loads(raw)
    measured = record["measured"]
    assert measured["fit_wall_seconds_max"] == max(measured["fit_wall_seconds_by_backbone"].values())
    assert measured["fit_wall_seconds_max"] == policy["longest_fit_seconds"] == LONGEST_S
    assert policy["multiplier"] == wj.TIMEOUT_FACTOR
    assert modal["timeout_s"] == measured["proposed_timeout_s"] == math.ceil(policy["multiplier"] * LONGEST_S) == 6844
    assert LONGEST_S < modal["timeout_s"] and modal["retries"] == 3
    assert measured["microbatch_by_backbone"] == MICROBATCH
    assert policy["per_fit_worst_case_bound_usd"] == 17.25
    canonical_raw = (REPO / wj.QUALIFICATION_PATH).read_bytes()
    canonical = json.loads(canonical_raw)
    if canonical["status"] == "accepted":   # a later reviewed acceptance must keep this measurement and bound
        assert canonical["measured"] == measured and canonical["evidence"] == record["evidence"]
        assert canonical["max_worst_case_fit_usd"] == policy["per_fit_worst_case_bound_usd"]
    else:                                   # no acceptance is fabricated by this amendment
        assert canonical_raw == raw and record["status"] == "measured_pending_review"
        assert record["review"] is None and record["max_worst_case_fit_usd"] is None
        assert policy["status"] == "PI_CONFIRMED_RECORD_ACCEPTANCE_PENDING"


def test_one_fit_worst_case_is_within_the_confirmed_bound_at_the_snapshot_rate():
    cfg = cloud()
    assert hourly(cfg) == pytest.approx(2.2672, abs=1e-12)                   # 1.95 + 4 x 0.0473 + 16 x 0.008
    worst = (cfg["modal"]["retries"] + 1) * cfg["modal"]["timeout_s"] / 3600 * hourly(cfg)
    assert worst == pytest.approx(17.2407964444, abs=1e-9) and worst <= 17.25
    assert math.ceil(worst * 100) / 100 == 17.25


@pytest.mark.parametrize("stage", ["S06", "S07", "S08", "S09"])
def test_the_guard_admits_the_confirmed_values_on_a_synthetic_acceptance(tmp_path, stage):
    path = synthetic_acceptance(tmp_path)
    out = require(path, tmp_path, cloud(), stage)
    assert out["timeout_s"] == 6844 and out["retries"] == 3
    assert out["hours_per_fit"] == LONGEST_S / 3600
    assert out["worst_case_fit_usd"] == pytest.approx(17.2407964444, abs=1e-9)
    assert out["microbatch_by_backbone"] == MICROBATCH
    assert out["record_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("timeout", [7200, 6845, LONGEST_S])
def test_the_retired_or_any_unqualified_timeout_refuses(tmp_path, timeout):
    path = synthetic_acceptance(tmp_path)
    cfg = copy.deepcopy(cloud())
    cfg["modal"]["timeout_s"] = timeout
    with pytest.raises(wj.WaveJournalError, match="must exceed the longest measured fit"):
        require(path, tmp_path, cfg, "S06")


def test_a_bound_below_the_worst_case_refuses(tmp_path):
    path = synthetic_acceptance(tmp_path, bound=17.24)
    with pytest.raises(wj.WaveJournalError, match="above the approved bound"):
        require(path, tmp_path, cloud(), "S06")


def test_the_committed_unaccepted_record_still_refuses_every_wave(tmp_path):
    copy_evidence(tmp_path)
    path = tmp_path / wj.QUALIFICATION_PATH
    path.write_bytes((REPO / ATTEMPT / "record.json").read_bytes())
    for stage in ("S06", "S07", "S08", "S09"):
        with pytest.raises(wj.WaveJournalError, match="status accepted"):
            require(path, tmp_path, cloud(), stage)


def test_the_amendment_row_cites_the_record_and_the_confirmed_values():
    rows = [line for line in (REPO / "protocol/amendments.md").read_text(encoding="utf-8").splitlines()
            if "**A7-CFG-20261023-S04**" in line]
    assert len(rows) == 1 and rows[0].startswith("| 2026-10-23 |")
    for text in (RECORD_SHA256, "6,844 s", "2,737.4857079721587 s", "USD 17.25", "16/16/8", "measured_pending_review"):
        assert text in rows[0]
