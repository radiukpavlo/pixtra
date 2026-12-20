"""PI FINAL 20261117-1910 (P1b): the S04 qualification's models identity excludes exactly the two pin sections.

Both directions on the real 20 October attempt-3 record and its three evidence files, read as committed and copied
into ``tmp_path`` beside a visibly SYNTHETIC acceptance fixture (the committed record is never modified here):
pinning ``chexpert_pretrained_init`` and adding ``detector_initializers`` is admitted for every stage; any other
change to models.yaml, including one hidden by removing, renaming or moving a section, still refuses with "qualify
again". No Modal call, no new measurement."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from cxr_audit import config
from cxr_audit.cloud import budget
from cxr_audit.cloud import wave_journal as wj

REPO = Path(__file__).resolve().parents[1]
ATTEMPT = "cloud/qualification/S04-train-qualify-20261020T151228Z"
SYNTHETIC = "SYNTHETIC TEST FIXTURE: not an acceptance or review of the S04 record"
STAGES = ("S06", "S07", "S08", "S09")
REFUSED = "measured on other finetune/models/detector configs; qualify again"
PIN = {"sha256": "ab" * 32, "bytes": 123, "fit_id": "synthetic"}
V1 = {"init_weights_enum": "ResNet50_Weights.IMAGENET1K_V1", "file": "resnet50-0676ba61.pth", "sha256": "0676ba61" * 8,
      "bytes": 1}


def cloud():
    return config.load_v4("cloud", REPO)


def real_models():
    return copy.deepcopy(config.load_v4("models", REPO))


def hourly(cloud_cfg):
    modal = cloud_cfg["modal"]
    wave = budget.WaveSpec(wave_id="S04-pin-projection-rate", stage="S06", n_fits=1, est_hours_per_fit=1.0,
                           gpu=modal["gpu"], cpu_cores=float(modal["cpu"]), memory_gib=float(modal["memory_gib"]))
    return budget.hourly_rate(wave, budget.Rates.from_config(cloud_cfg))


@pytest.fixture()
def accepted(tmp_path):
    for role in wj.QUALIFICATION_EVIDENCE_ROLES:
        target = tmp_path / ATTEMPT / f"{role}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO / ATTEMPT / f"{role}.json").read_bytes())
    record = json.loads((REPO / ATTEMPT / "record.json").read_bytes())
    record.update(status="accepted", authorization=SYNTHETIC, review=SYNTHETIC, max_worst_case_fit_usd=17.25)
    path = tmp_path / wj.QUALIFICATION_PATH
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def require(path, models_cfg, stage, finetune_cfg=None):
    cfg = cloud()
    return wj.require_training_qualification(
        path, cfg, hourly_usd=hourly(cfg), repo=path.parents[2], stage=stage,
        finetune_cfg=finetune_cfg if finetune_cfg is not None else config.load_v4("finetune", REPO),
        models_cfg=models_cfg, detector_cfg=config.load_yaml(REPO / wj.DETECTOR_CONFIG))


def pinned():
    models = real_models()
    for key in models[wj.MODELS_PIN_SECTIONS[0]]:
        models[wj.MODELS_PIN_SECTIONS[0]][key] = dict(PIN, fit_id=key)
    models[wj.MODELS_PIN_SECTIONS[1]] = {"resnet50_v1": dict(V1)}
    return models


def test_the_recorded_hash_is_the_unpinned_form_of_the_measured_config():
    report = json.loads((REPO / ATTEMPT / "report.json").read_bytes())
    models = real_models()
    assert report["configs_sha256"]["models"] == wj.qualification_models_sha256(models)
    assert wj.qualification_models_sha256(models) == wj.qualification_models_sha256(pinned())
    assert wj.canonical_sha256(pinned()) != wj.qualification_models_sha256(pinned())


@pytest.mark.parametrize("stage", STAGES)
def test_pinning_only_the_two_sections_is_admitted(accepted, stage):
    out = require(accepted, pinned(), stage)
    assert out["timeout_s"] == 6844 and out["worst_case_fit_usd"] == pytest.approx(17.2407964444, abs=1e-9)


def _changed_value(models):
    models["backbones"]["resnet50"]["bytes"] += 1


def _same_level_key(models):
    models["undocumented_provenance_weights"] = "allowed"


def _new_top_level_key(models):
    models["extra_section"] = {"x": 1}


def _input_mean(models):
    models["input"]["mean"][0] = 0.4


def _remove_pin_parent(models):
    del models[wj.MODELS_PIN_SECTIONS[0]]


def _rename_pin_parent(models):
    models["chexpert_pretrained_init_v2"] = models.pop(wj.MODELS_PIN_SECTIONS[0])


def _move_backbones_under_detector_section(models):
    backbones = models.pop("backbones")
    backbones["resnet50"]["bytes"] += 1
    models[wj.MODELS_PIN_SECTIONS[1]]["backbones"] = backbones


def _hide_backbones_in_a_pin_entry(models):
    backbones = models.pop("backbones")
    models[wj.MODELS_PIN_SECTIONS[0]]["backbones"] = backbones


def _new_pin_entry(models):
    models[wj.MODELS_PIN_SECTIONS[0]]["convnext_tiny_seed99"] = dict(PIN)


def _renamed_pin_field(models):
    entry = models[wj.MODELS_PIN_SECTIONS[0]]["resnet50_seed17"]
    entry["digest"] = entry.pop("sha256")


def _pin_section_replaced_by_a_list(models):
    models[wj.MODELS_PIN_SECTIONS[0]] = list(models[wj.MODELS_PIN_SECTIONS[0]].values())


@pytest.mark.parametrize("edit", [_changed_value, _same_level_key, _new_top_level_key, _input_mean, _remove_pin_parent,
                                  _rename_pin_parent, _move_backbones_under_detector_section,
                                  _hide_backbones_in_a_pin_entry, _new_pin_entry, _renamed_pin_field,
                                  _pin_section_replaced_by_a_list])
def test_any_other_models_change_still_refuses(accepted, edit):
    models = pinned()
    edit(models)
    for stage in STAGES:
        with pytest.raises(wj.WaveJournalError, match=REFUSED):
            require(accepted, models, stage)


def test_finetune_identity_is_unchanged_and_still_refuses(accepted):
    finetune = copy.deepcopy(config.load_v4("finetune", REPO))
    finetune["__synthetic__"] = 1
    with pytest.raises(wj.WaveJournalError, match=REFUSED):
        require(accepted, pinned(), "S06", finetune_cfg=finetune)


def test_the_producer_records_the_same_identity():
    import inspect

    from cxr_audit.models import train_qualify
    source = inspect.getsource(train_qualify)
    assert '"models": qualification_models_sha256(models)' in source
    assert '"models": canonical_sha256(models)' not in source
