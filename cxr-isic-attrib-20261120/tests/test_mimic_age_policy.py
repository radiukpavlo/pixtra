"""Synthetic acquisition-policy regressions; never read MIMIC data or credentials."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def config(tmp_path, *, strict=True):
    path = tmp_path / "cohorts.yaml"
    path.write_text(yaml.safe_dump({"mimic": {
        "age_rule": "mimiciv_anchor_age_gt_18" if strict else "optional_historical",
        "releases": {"mimiciv": "3.1"},
        "patient_sample": {"n_patients": 2000, "hash_salt": "synthetic|",
                           "namespaced_id_format": "mimic:{subject_id}"}}}))
    return path


def test_direct_sampler_refuses_missing_adult_table_before_payload_read(tmp_path):
    out = tmp_path / "output"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/data/mimic_sample.py"),
        "sample", "--config", str(config(tmp_path)), "--mimic-root", str(tmp_path / "absent"),
        "--reports", str(tmp_path / "absent.zip"), "--out-dir", str(out)],
        text=True, capture_output=True, check=False)
    assert result.returncode != 0
    assert "configured adult MIMIC sample requires --patients" in result.stderr
    assert "missing input" not in result.stderr
    assert not out.exists()


@pytest.mark.parametrize("track", ["index", "sample"])
@pytest.mark.parametrize("decision,version", [(None, None), ("no", "3.1"), ("yes", ""), ("yes", "2.2")])
def test_acquisition_refuses_missing_disabled_or_wrong_version_decision(tmp_path, track, decision, version):
    archive = tmp_path / "archive"
    if decision is not None:
        decisions = archive / "acquisition/decisions.env"
        decisions.parent.mkdir(parents=True)
        decisions.write_text(f"MIMIC_AGE={decision}\nMIMICIV_VERSION={version}\n")
    env = dict(os.environ, CXR_ARCHIVE_ROOT=str(archive),
        CXR_DATA_ROOT=str(tmp_path / "private"), CXR_MANIFEST_DIR=str(tmp_path / "manifests"),
        CXR_COHORTS_CONFIG=str(config(tmp_path)))
    env.pop("MIMIC_AGE", None)
    env.pop("MIMICIV_VERSION", None)
    result = subprocess.run(["bash", str(ROOT / "scripts/data/acquire.sh"), track],
        env=env, text=True, capture_output=True, check=False)
    assert result.returncode != 0
    assert "configured adult MIMIC acquisition requires" in result.stderr
    assert "PhysioNet checksum" not in result.stdout
    assert not (tmp_path / "private").exists()


@pytest.mark.parametrize("strict", [True, False])
def test_sampler_with_explicit_patients_reaches_existing_input_checks(tmp_path, strict):
    result = subprocess.run([sys.executable, str(ROOT / "scripts/data/mimic_sample.py"),
        "sample", "--config", str(config(tmp_path, strict=strict)),
        "--mimic-root", str(tmp_path / "absent"), "--reports", str(tmp_path / "absent.zip"),
        "--patients", str(tmp_path / "patients.csv"), "--out-dir", str(tmp_path / "out")],
        text=True, capture_output=True, check=False)
    assert result.returncode != 0
    assert "missing input metadata" in result.stderr
    assert "configured adult" not in result.stderr
