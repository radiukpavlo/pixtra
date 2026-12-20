"""Binding B3 commit 6 (PI FINAL 20261112-0918 Q17 = B and -0945; requests/20261112-074600Z item 4): the worker SDK
version reading in P, its fixed grammar and fixed refusal code, the /2 marker in P and F, the new P and F pins in
the launcher, and the measuring mode, which can never pass.

Fakes only. The reading tests place a stand-in module object named ``modal`` in ``sys.modules`` through
monkeypatch, which removes it after each test. No SDK is imported, and there is no network, credential or state
folder. The launcher's admission checks (measuring only while unbound, the identity grammar) and the full fit and
close flow are in tests/rehearsal_controls/rehearsal_launcher_controls.py (WorkerSdkControls)."""
from __future__ import annotations

import dataclasses
import hashlib
import sys
import time
import types
from pathlib import Path

import pytest

from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud import rehearsal_minimal_payload as payload
from cxr_audit.cloud import rehearsal_terms as terms
from cxr_rehearsal_launcher import launcher

RUN, FIT = "reh-20261112-a", "convnext_tiny"
OLD_P = ("00043fd30bd15d28a4eea47160703e8e125356516205d93b250b03cddf8508b7", 16194)
COMMIT6_P = ("38c423dd337e16cb61bd2430e323235682495f030f6e2406aa2d1c3e3b7a7630", 18404)   # commit 6, before Step A
STEPA_P = ("2fbd21c6623a0be97d6f32952e78ab7dea74be42fcf2b7a008c50e65746a1e41", 23518)   # P Step A, before Step B
STEPB_P = ("836bd2ff809e723b7d3d324f73523cb1307cb952ec46775a3a029ca84ee1d43a", 25275)   # P Step B, before Step C
NEW_P = ("c3857407945b60f55e64c82c85d54ec76f88ff2e8f9b95a0041d9e5967e56b6e", 27482)   # P Step C (FINAL 20261115-1744)
NEW_F = "71311be06eef37dc798ba9ece6a48925ddffce973c1abc893963f2243ef43e3d"
GOOD = ["0", "1.6.1", "10.20.30", "1" * 32, "1." * 15 + "1"]
BAD = ["", "1.6.1rc1", "v1.6.1", "1..6", ".1", "1.", " 1.6.1", "1.6.1\n", "1" * 33, "1.6-1", "1,6,1", chr(0x661)]
NOT_TEXT = [None, 161, 1.6, b"1.6.1", True, ["1.6.1"]]


# ---- the grammar ----

@pytest.mark.parametrize("value", GOOD)
def test_the_grammar_accepts_digits_and_dots_of_at_most_32_characters(value):
    assert payload._sdk_version(value) is True
    assert frame.worker_sdk_version_ok(value) is True


@pytest.mark.parametrize("value", BAD + NOT_TEXT, ids=repr)
def test_the_grammar_refuses_everything_else(value):
    assert payload._sdk_version(value) is False
    assert frame.worker_sdk_version_ok(value) is False


# ---- the reading in P: sys.modules only, one fixed refusal code ----

def _module(name: str = "modal", **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def test_the_reading_takes_the_preloaded_module_and_its_version(monkeypatch):
    fake = _module(__version__="1.6.1")
    monkeypatch.setitem(sys.modules, "modal", fake)
    module, version = payload._worker_sdk()
    assert module is fake
    assert version == "1.6.1"


def _unreadable_cases() -> list:
    cases = [("absent", None), ("none_sentinel", None), ("not_a_module", object()),
             ("wrong_name", _module("modal_other", __version__="1.6.1")), ("no_version", _module())]
    cases += [(f"version={value!r}", _module(__version__=value)) for value in BAD + NOT_TEXT]
    return cases


@pytest.mark.parametrize(("case", "value"), _unreadable_cases(), ids=[c for c, _ in _unreadable_cases()])
def test_an_absent_unexpected_or_malformed_sdk_refuses_with_the_fixed_code(monkeypatch, case, value):
    if case == "absent":
        monkeypatch.delitem(sys.modules, "modal", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "modal", value)
    with pytest.raises(payload.PayloadRefusal) as caught:
        payload._contained(payload._worker_sdk, fault=payload.WORKER_SDK_INVALID)
    exc = caught.value
    assert exc.reason == payload.WORKER_SDK_INVALID == "worker_sdk_invalid"
    assert str(exc) == f"worker_sdk_invalid: {payload._MESSAGES[payload.WORKER_SDK_INVALID]}"   # no value echoed
    assert exc.__cause__ is None
    assert exc.__context__ is None


def test_a_changed_module_or_version_before_the_return_refuses_runtime_changed(monkeypatch):
    fake = _module(__version__="1.6.1")
    monkeypatch.setitem(sys.modules, "modal", fake)
    bound = payload._worker_sdk()
    payload._recheck_sdk(bound)                                   # unchanged: passes
    for replacement in (_module(__version__="1.6.1"), _module(__version__="1.6.2")):
        monkeypatch.setitem(sys.modules, "modal", replacement)
        with pytest.raises(payload.PayloadRefusal) as caught:
            payload._contained(payload._recheck_sdk, bound, fault=payload.RUNTIME_CHANGED, keep=False)
        assert caught.value.reason == payload.RUNTIME_CHANGED


def test_p_never_imports_the_sdk():
    source = Path(payload.__file__).read_text(encoding="utf-8")
    for needle in ("import modal", "from modal", "importlib", "__import__", "exec(", "eval("):
        assert needle not in source
    assert source.count("sys.modules.get(SDK_MODULE)") == 1
    assert payload.SDK_MODULE == "modal"


# ---- the /2 marker in P and F ----

def _marker(**over) -> dict:
    doc = {"schema": frame.MARKER_SCHEMA_V2, "run_id": RUN, "fit": FIT, "task_id": "ta-1", "input_id": "in-1",
           "function_call_id": "fc-1", "container_utc": "2026-11-12T08:00:00Z", "nonce": "0" * 32,
           "worker_sdk_version": "1.6.1"}
    doc.update(over)
    return doc


def test_p_and_f_agree_on_the_v2_marker():
    assert payload.MARKER_SCHEMA == frame.MARKER_SCHEMA_V2 == "cxr_audit.rehearsal_attempt/2"
    assert payload.MARKER_FIELDS == frame.MARKER_FIELDS_V2 == frame.MARKER_FIELDS | {"worker_sdk_version"}
    payload._check_marker(_marker(), run_id=RUN, fit=FIT)
    assert frame.check_marker(_marker(), run_id=RUN, fit=FIT) == _marker()


@pytest.mark.parametrize("value", BAD + NOT_TEXT, ids=repr)
def test_a_v2_marker_with_a_malformed_version_refuses_worker_sdk_invalid(value):
    with pytest.raises(payload.PayloadRefusal) as caught:
        payload._check_marker(_marker(worker_sdk_version=value), run_id=RUN, fit=FIT)
    assert caught.value.reason == "worker_sdk_invalid"
    with pytest.raises(terms.RehearsalRefusal) as caught:
        frame.check_marker(_marker(worker_sdk_version=value), run_id=RUN, fit=FIT)
    assert caught.value.reason == "worker_sdk_invalid"


def test_mixed_schemas_and_field_sets_refuse_and_the_v1_marker_is_unchanged():
    without = {k: v for k, v in _marker().items() if k != "worker_sdk_version"}
    for doc in (without, _marker(schema=frame.MARKER_SCHEMA), {**without, "extra": 1}):
        with pytest.raises(terms.RehearsalRefusal) as caught:
            frame.check_marker(doc, run_id=RUN, fit=FIT)
        assert caught.value.reason == "marker_invalid"
    with pytest.raises(payload.PayloadRefusal) as caught:   # P builds and accepts only /2
        payload._check_marker({**without, "schema": frame.MARKER_SCHEMA}, run_id=RUN, fit=FIT)
    assert caught.value.reason == "marker_invalid"
    v1 = frame.make_marker(run_id=RUN, fit=FIT, task_id="ta-1", input_id=None, function_call_id=None,
                           container_utc="2026-11-12T08:00:00Z", nonce="0" * 32)
    assert (v1["schema"], set(v1)) == (frame.MARKER_SCHEMA, frame.MARKER_FIELDS)   # other users keep /1
    v2 = frame.make_marker(run_id=RUN, fit=FIT, task_id="ta-1", input_id="in-1", function_call_id="fc-1",
                           container_utc="2026-11-12T08:00:00Z", nonce="0" * 32, worker_sdk_version="1.6.1")
    assert v2 == _marker()


# ---- the new pins ----

def test_the_launcher_pins_the_new_p_and_f():
    root = Path(launcher.SRC_ROOT)
    raw = (root / launcher.PAYLOAD_REL).read_bytes()
    assert (hashlib.sha256(raw).hexdigest(), len(raw)) == NEW_P == (launcher.PAYLOAD_SHA256, launcher.PAYLOAD_SIZE)
    assert NEW_P not in (OLD_P, COMMIT6_P, STEPA_P, STEPB_P)
    f_raw = (root / "cxr_audit" / "cloud" / "rehearsal_frame.py").read_bytes()
    assert hashlib.sha256(f_raw).hexdigest() == NEW_F == launcher.REUSED_PINS["cxr_audit/cloud/rehearsal_frame.py"]
    launcher.verify_pins()


# ---- the measuring mode can never pass; the bound identity is compared after the collect ----

class _Fit:
    def __init__(self):
        self.call_id, self.run_id, self.fit = "fc-test", RUN, FIT
        self.unresolved = []
        self.records = []

    def record(self, phase, **fields):
        self.records.append((phase, fields))
        return fields


class _FrameAdapter:
    observed_host = None

    def __init__(self, raw: bytes):
        self.raw = raw

    def collect(self, *_args, **_kwargs):
        return self.raw


def _frame_bytes(version: str | None, cap: int = launcher.F_CAP) -> bytes:
    marker = frame.make_marker(run_id=RUN, fit=FIT, task_id="ta-1", input_id="in-1", function_call_id="fc-test",
                               container_utc="2026-11-12T08:00:00Z", nonce="0" * 32, worker_sdk_version=version)
    return frame.weight_frame(run_id=RUN, fit=FIT, marker=marker, weights=launcher.payload_bytes(RUN, FIT), f_cap=cap)


def _collect(raw: bytes, bindings: launcher.Bindings) -> tuple[int, list]:
    fit = _Fit()
    code = vars(launcher)["_collect"](fit, _FrameAdapter(raw), time.monotonic, time.monotonic() + 30.0, bindings)
    return code, fit.records


MEASURING = dataclasses.replace(launcher.DEFAULT_BINDINGS, measure_worker_sdk=True)
BOUND = dataclasses.replace(launcher.DEFAULT_BINDINGS, worker_sdk_identity="1.6.1")


def test_the_measuring_mode_is_off_by_default_and_its_code_is_not_a_pass():
    assert launcher.DEFAULT_BINDINGS.measure_worker_sdk is False
    assert (launcher.EXIT_MEASURED, launcher.MEASURED) == (4, "measured")
    assert launcher.EXIT_MEASURED not in (launcher.EXIT_VALID, *launcher.PI_STOP_CODES)


@pytest.mark.parametrize("cap", [launcher.F_CAP, 4096], ids=["weights", "payload_over_cap"])
@pytest.mark.parametrize("version", ["1.6.1", "0.0.0", "2"])
def test_the_measuring_mode_can_never_pass(version, cap):
    code, records = _collect(_frame_bytes(version, cap), MEASURING)
    assert code == launcher.EXIT_MEASURED
    assert code != launcher.EXIT_VALID
    [(phase, fields)] = records
    assert (phase, fields["status"], fields["worker_sdk_version"]) == (launcher.COLLECTED, launcher.MEASURED, version)


def test_a_bound_identity_equal_to_the_reported_version_passes_and_a_different_one_is_invalid():
    code, [(_, fields)] = _collect(_frame_bytes("1.6.1"), BOUND)
    assert (code, fields["status"], fields["worker_sdk_version"]) == (launcher.EXIT_VALID, "valid", "1.6.1")
    code, [(_, fields)] = _collect(_frame_bytes("1.6.2"), BOUND)
    assert (code, fields["status"], fields["reason"]) == (launcher.EXIT_INVALID, "invalid", "worker_sdk_mismatch")
    assert fields["worker_sdk_version"] == "1.6.2"


@pytest.mark.parametrize("bindings", [MEASURING, BOUND], ids=["measuring", "bound"])
def test_a_v1_marker_without_the_version_fails_the_collect(bindings):
    code, [(phase, fields)] = _collect(_frame_bytes(None), bindings)
    assert (code, phase, fields["reason"]) == (launcher.EXIT_COLLECT_FAILED, launcher.COLLECT_FAILED, "marker_schema")
