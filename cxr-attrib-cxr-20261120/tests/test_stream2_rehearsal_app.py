"""Rehearsal App specification (increment 2a): the REV3 section 3.1 constants as plain data and the strict comparator.
Generated mappings only; nothing here creates, introspects or contacts an App."""
from __future__ import annotations

import importlib
import json
import os
import sys

import pytest

import cxr_audit.cloud
from cxr_audit.cloud import rehearsal_app as app
from cxr_audit.cloud import rehearsal_terms as terms

REVIEWED = {"name": "rehearse_fit", "gpu": "L40S", "cpu": (4.0, 4.0), "memory": (16384, 16384), "retries": 0,
            "max_containers": 1, "min_containers": 0, "buffer_containers": 0, "scaledown_window": 2,
            "single_use_containers": True, "startup_timeout": 30, "timeout": 60}


def _refused(spec, reason):
    with pytest.raises(terms.RehearsalRefusal) as caught:
        app.check_function_spec(spec)
    assert caught.value.reason == reason


def test_constants_are_the_reviewed_values_and_the_accepted_timing():
    assert dict(app.FUNCTION_SPEC) == REVIEWED
    assert app.FUNCTION_SPEC["startup_timeout"] is terms.S_STARTUP
    assert app.FUNCTION_SPEC["timeout"] is terms.T_EXECUTION
    assert app.CLIENT_DEADLINE_S == terms.D_CLIENT == 105
    assert app.SOURCE_ALLOWLIST == ()


def test_the_specification_cannot_be_changed_in_place():
    with pytest.raises(TypeError):
        app.FUNCTION_SPEC["retries"] = 1                # type: ignore[index]


def test_the_comparator_accepts_exactly_the_reviewed_mapping():
    app.check_function_spec(dict(REVIEWED))
    app.check_function_spec(app.FUNCTION_SPEC)


@pytest.mark.parametrize(("key", "value"), [
    ("single_use_containers", 1),                       # a bool alias is not True
    ("retries", False),                                 # nor is False the integer 0
    ("max_containers", True),
    ("cpu", (4, 4)),                                    # 4 is not 4.0
    ("cpu", [4.0, 4.0]),                                # a list is not a tuple
    ("cpu", (4.0,)),
    ("cpu", (4.0, 8.0)),
    ("memory", (16384.0, 16384.0)),
    ("memory", (16384, 32768)),
    ("gpu", "A100"),
    ("gpu", "l40s"),
    ("name", "rehearse"),
    ("retries", 1),
    ("scaledown_window", 60),
    ("startup_timeout", 30.0),
    ("timeout", 61),
    ("min_containers", 1),
    ("buffer_containers", 1),
    ("single_use_containers", "True"),
])
def test_every_other_value_or_type_refuses(key, value):
    _refused({**REVIEWED, key: value}, "app_spec_mismatch")


@pytest.mark.parametrize("extra", [
    {"max_inputs": 1},                                  # the older single-use spelling is never translated
    {"volumes": {}},
    {"secrets": []},
    {"schedule": None},
    {"exit_handler": None},
    {"image": "generated"},
])
def test_extra_settings_refuse(extra):
    _refused({**REVIEWED, **extra}, "app_spec_mismatch")


@pytest.mark.parametrize("key", sorted(REVIEWED))
def test_a_missing_setting_refuses(key):
    _refused({name: value for name, value in REVIEWED.items() if name != key}, "app_spec_mismatch")


@pytest.mark.parametrize("spec", [None, [], list(REVIEWED.items()), "rehearse_fit", 1])
def test_a_non_mapping_refuses(spec):
    _refused(spec, "app_spec_invalid")


def test_the_spec_record_is_plain_json_values():
    record = app.spec_record()
    assert record == {**REVIEWED, "cpu": [4.0, 4.0], "memory": [16384, 16384]}
    assert json.loads(json.dumps(record)) == record


NEW_MODULES = ("rehearsal_app", "rehearsal_plan", "rehearsal_anchor")
HEAVY = {"torch", "torchvision", "modal", "numpy", "yaml"}


def test_importing_the_new_modules_loads_no_heavy_or_cloud_module_and_writes_nothing(tmp_path, monkeypatch):
    """In-process: modules already loaded by the session are not measured again; the candidate import trace is the
    cold check in a fresh interpreter."""
    monkeypatch.chdir(tmp_path)
    for short in NEW_MODULES:
        importlib.import_module(f"cxr_audit.cloud.{short}")             # their dependencies are loaded first
    for short in NEW_MODULES:
        monkeypatch.setattr(cxr_audit.cloud, short, getattr(cxr_audit.cloud, short))   # restored afterwards
        monkeypatch.delitem(sys.modules, f"cxr_audit.cloud.{short}")
    before = set(sys.modules)
    for short in NEW_MODULES:
        importlib.import_module(f"cxr_audit.cloud.{short}")
    loaded = set(sys.modules) - before
    assert {f"cxr_audit.cloud.{short}" for short in NEW_MODULES} <= loaded
    assert not {name.split(".")[0] for name in loaded} & HEAVY
    assert os.listdir(tmp_path) == []
