"""A1b gate binding (PI FINALs 20261113-0706 and 20261113-0832, Q32-Q36 = A; requests/20261113-063500Z): the six PI
gates and the PI close witness are bound to fixed pure verifiers that read only the PI witness from the launcher
argv (--pi-witness for a fit, --pi-close-witness for a close) and the container UTC clock. Each refusal keeps its
own typed reason and comes before any adapter call or write.

Fakes only: the clock seam launcher._utc_now is replaced by monkeypatch, the adapter is a fake whose version() is
the first SDK seam _admit reaches, and the state folder is a temp folder. No SDK, network, credential, billing read,
FINAL file read, ledger write or Modal contact. The full close flow with DEFAULT_BINDINGS is in
tests/rehearsal_controls/rehearsal_launcher_controls.py (test_close_bound_with_a_pi_close_witness_closes)."""
from __future__ import annotations

import dataclasses
import json
import time
from datetime import UTC, datetime, timedelta

import pytest

from cxr_audit.cloud import rehearsal_terms as terms
from cxr_rehearsal_launcher import bounded, launcher

FIT1, FIT2 = launcher.FITS
FINAL_SHA256 = "593bf6b2728a98e7e0c930e92e6ef2631e5eccf8fda82a4ea5b0ea65985b3526"
FIRST_USE = "requests/20261114-0700_PI_W_M1_first_use_FINAL.md"
CLOSE_ORIGIN = "requests/20261114-1000_PI_W_M1_close_read_FINAL.md"
NOW = datetime(2026, 11, 14, 8, 0, 0, tzinfo=UTC)   # 10:00 Kyiv (EET, +02:00)
APP = "ap-" + "A" * 22
STOP = "2026-11-14T07:45:00Z"   # the fit's stop record (close context stop_utc)


def witness(run_id="m1host", fit=FIT1, **over) -> dict:
    doc = {"v": 1, "window": "W-M1", "start_utc": "2026-11-14T07:00:00Z", "end_utc": "2026-11-14T09:00:00Z",
           "operator": "op1", "hg16_usd": "180.00", "hg16_read_utc": "2026-11-14T07:30:00Z",
           "credential": "token_v2", "first_use": FIRST_USE, "launch_spend_final_sha256": FINAL_SHA256,
           "run_id": run_id, "fit": fit}
    doc.update(over)
    return doc


def close_witness(**over) -> dict:
    """A1b FIX1 (Codex MEDIUM 2): the read lies before NOW (not in the future) and after STOP (the stop record)."""
    doc = {"v": 1, "run_id": "m1host", "fit": FIT1, "app_id": APP, "stopped": True, "running_containers": 0,
           "pi_cost_usd": "1.20", "read_utc": "2026-11-14T07:50:00Z", "origin": CLOSE_ORIGIN}
    doc.update(over)
    return doc


def ctx(doc, run_id="m1host", fit=FIT1) -> dict:
    raw = doc if isinstance(doc, str) else json.dumps(doc)
    return {"run_id": run_id, "fit": fit, "wave_id": f"w-{run_id}-{fit}", "pi_witness": raw}


def close_ctx(doc, run_id="m1host", fit=FIT1, app_id=APP, stop_utc=STOP) -> dict:
    raw = doc if isinstance(doc, str) else json.dumps(doc)
    return {"run_id": run_id, "fit": fit, "app_id": app_id, "stop_utc": stop_utc, "pi_close_witness": raw}


def verify(gate, context):
    return launcher.GATE_BINDINGS[gate].verify(gate, context)


def refused(fn, *args):
    with pytest.raises(terms.RehearsalRefusal) as caught:
        fn(*args)
    return caught.value.reason


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """The container clock seam; each test may move it with clock.set(...)."""
    class Clock:
        now = NOW

        def set(self, value):
            self.now = value

    c = Clock()
    monkeypatch.setattr(launcher, "_utc_now", lambda: c.now)
    return c


class FakeAdapter:
    def __init__(self):
        self.calls = []

    def version(self):
        self.calls.append("version")
        return "0.0.0-FAKE"   # never the pinned 1.6.1: an admitted fit stops at sdk_version_mismatch


# ---- the binding itself ----

def test_every_gate_and_the_close_are_bound_to_a_reviewed_verifier():
    assert tuple(launcher.GATE_BINDINGS) == launcher.PI_GATES
    for name, binding in launcher.GATE_BINDINGS.items():
        assert type(binding) is launcher.GateBinding
        assert binding.producer.startswith(f"A1b {name}: PI FINALs 20261113-0706 and 20261113-0832")
        assert callable(binding.verify)
    assert type(launcher.PI_CLOSE_BINDING) is launcher.GateBinding
    assert launcher.PI_CLOSE_BINDING.producer.startswith("A1b pi_close: ")
    assert launcher.DEFAULT_BINDINGS.gates is launcher.GATE_BINDINGS
    assert launcher.DEFAULT_BINDINGS.pi_close is launcher.PI_CLOSE_BINDING
    assert launcher.DEFAULT_BINDINGS.pi_witness is None
    assert launcher.DEFAULT_BINDINGS.pi_close_witness is None
    assert launcher.OPERATOR_LABEL == "op1"
    assert launcher.HG16_MAX_AGE_S == 7200
    assert dict(launcher.WINDOW_PLAN) == {"W-M1": (("m1host", FIT1),), "W-M2": (("m2sdk", FIT1),),
                                          "W-R": (("rehearsal", FIT1), ("rehearsal", FIT2)),
                                          "W-M1R": (("m1host2", FIT1),),   # PI FINAL 20261114-1823
                                          "W-M1R2": (("m1host3", FIT1),),  # PI FINAL 20261115-1126
                                          "W-M1R3": (("m1host4", FIT1),),  # PI FINAL 20261115-1744
                                          "W-M1R4": (("m1host5", FIT1),)}  # PI FINAL 20261116-1022


def test_a_valid_witness_passes_all_six_gates_in_order():
    got = launcher.require_gates(launcher.GATE_BINDINGS, ctx(witness()))
    assert tuple(got) == launcher.PI_GATES
    assert all(w["accepted"] is True for w in got.values())
    assert got["operator_a"]["operator"] == "op1"
    assert got["pi_window"]["checked_utc"] == "2026-11-14T08:00:00Z"
    assert got["hg16"] == {"accepted": True, "credits_remaining_usd": "180.00", "read_utc": "2026-11-14T07:30:00Z"}
    assert got["credential"]["credential"] == "token_v2"
    assert got["first_use"]["first_use"] == FIRST_USE
    assert got["spend_launch_final"]["line"] == "M1"
    assert got["spend_launch_final"]["spend_usd"] == "2.50"
    assert got["spend_launch_final"]["final_sha256"] == FINAL_SHA256


@pytest.mark.parametrize(("run_id", "fit", "window", "line"), [
    ("m1host", FIT1, "W-M1", "M1"), ("m2sdk", FIT1, "W-M2", "M2"),
    ("rehearsal", FIT1, "W-R", "R1"), ("rehearsal", FIT2, "W-R", "R2"), ("m1host2", FIT1, "W-M1R", "M1R"),
    ("m1host3", FIT1, "W-M1R2", "M1R2"), ("m1host4", FIT1, "W-M1R3", "M1R3"),
    ("m1host5", FIT1, "W-M1R4", "M1R4")])
def test_each_planned_fit_passes_in_its_window(run_id, fit, window, line):
    got = launcher.require_gates(launcher.GATE_BINDINGS, ctx(witness(run_id, fit, window=window), run_id, fit))
    assert got["spend_launch_final"]["line"] == line


def test_require_gates_keeps_each_verifier_typed_reason():
    reason = refused(launcher.require_gates, launcher.GATE_BINDINGS, ctx(witness(operator="op2")))
    assert reason == "operator_label_mismatch"
    reason = refused(launcher.require_gates, launcher.GATE_BINDINGS, ctx(witness(hg16_read_utc="2026-11-14T05:59:59Z")))
    assert reason == "hg16_stale"


def test_an_unbound_gate_still_refuses_gate_unbound():
    gates = dict(launcher.GATE_BINDINGS)
    gates["first_use"] = None
    assert refused(launcher.require_gates, gates, ctx(witness())) == "gate_unbound"


# ---- the witness schema (every gate reads it) ----

@pytest.mark.parametrize("gate", launcher.PI_GATES)
@pytest.mark.parametrize(("raw", "reason"), [
    ("", "pi_witness_missing"),
    (None, "pi_witness_missing"),
    ("not json", "pi_witness_invalid"),
    ("[1, 2]", "pi_witness_invalid"),
    ('{"v": 1, "v": 1}', "pi_witness_invalid"),
    ("{" + " " * 2050 + "}", "pi_witness_invalid"),
    ("NaN", "pi_witness_invalid"),
])
def test_a_missing_or_malformed_witness_refuses_at_every_gate(gate, raw, reason):
    context = ctx(witness())
    context["pi_witness"] = raw
    assert refused(verify, gate, context) == reason


def test_a_duplicate_key_or_non_ascii_witness_refuses():
    raw = json.dumps(witness())
    assert refused(verify, "operator_a", ctx(raw[:-1] + ', "operator": "op1"}')) == "pi_witness_invalid"
    assert refused(verify, "operator_a", ctx(raw.replace('"op1"', '"op\u0131"'))) == "pi_witness_invalid"
    assert len(json.dumps(witness(first_use="x" * 2100))) > launcher.PI_WITNESS_MAX
    assert refused(verify, "operator_a", ctx(witness(first_use="x" * 2100))) == "pi_witness_invalid"


@pytest.mark.parametrize("change", [
    {"v": 2}, {"v": True}, {"v": "1"}, {"hg16_usd": 180.0}, {"operator": None}, {"extra": "x"}])
def test_a_witness_outside_the_schema_refuses(change):
    assert refused(verify, "operator_a", ctx(witness(**change))) == "pi_witness_invalid"


def test_a_witness_with_a_missing_key_refuses():
    doc = witness()
    del doc["first_use"]
    assert refused(verify, "operator_a", ctx(doc)) == "pi_witness_invalid"


@pytest.mark.parametrize(("doc_run", "doc_fit"), [("m2sdk", FIT1), ("m1host", FIT2)])
def test_a_witness_for_another_run_or_fit_refuses(doc_run, doc_fit):
    assert refused(verify, "pi_window", ctx(witness(doc_run, doc_fit))) == "pi_witness_mismatch"


# ---- operator_a, credential, first_use, spend_launch_final ----

def test_operator_is_the_label_op1_only():
    assert verify("operator_a", ctx(witness()))["operator"] == "op1"
    for label in ("op2", "OP1", "", "Operator A"):
        assert refused(verify, "operator_a", ctx(witness(operator=label))) == "operator_label_mismatch"


def test_credential_is_the_token_method_v2_attestation_only():
    assert verify("credential", ctx(witness()))["credential"] == "token_v2"
    for value in ("token_v1", "MODAL_TOKEN_ID", ""):
        assert refused(verify, "credential", ctx(witness(credential=value))) == "credential_method_invalid"


@pytest.mark.parametrize("path", [
    "requests/20261114-0700_standin_integrator_to_Stream1_x.md", "requests/20261114-0700_PI_x_FINAL.txt",
    "__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261114-0700_PI_x_FINAL.md", "requests/../20261114-0700_PI_x_FINAL.md",
    "requests/2026111-0700_PI_x_FINAL.md", ""])
def test_first_use_must_be_a_pi_final_path(path):
    assert refused(verify, "first_use", ctx(witness(first_use=path))) == "first_use_invalid"


def test_first_use_accepts_pi_final_paths_with_and_without_a_z_stamp():
    for path in (FIRST_USE, "requests/20261114-070000Z_PI_W_R_first_use_FINAL.md"):
        assert verify("first_use", ctx(witness(first_use=path)))["first_use"] == path


def test_spend_launch_final_checks_the_final_0706_sha256():
    bad = ctx(witness(launch_spend_final_sha256="0" * 64))
    assert refused(verify, "spend_launch_final", bad) == "spend_final_mismatch"
    upper = ctx(witness(launch_spend_final_sha256=FINAL_SHA256.upper()))
    assert refused(verify, "spend_launch_final", upper) == "spend_final_mismatch"


def test_spend_launch_final_refuses_a_fit_without_a_spend_line():
    doc = witness("m1host", FIT2)
    assert refused(verify, "spend_launch_final", ctx(doc, "m1host", FIT2)) == "fit_not_allowlisted"


# ---- pi_window and the Kyiv clock ----

@pytest.mark.parametrize(("run_id", "fit", "window"), [
    ("m1host", FIT1, "W-R"), ("m1host", FIT1, "W-M2"), ("m2sdk", FIT1, "W-M1"), ("rehearsal", FIT1, "W-M1"),
    ("rehearsal", FIT2, "W-M2"), ("m1host", FIT1, "W-X"), ("m1host", FIT1, ""),
    ("m1host2", FIT1, "W-M1"), ("m1host2", FIT1, "W-M2"), ("m1host2", FIT1, "W-R"), ("m1host", FIT1, "W-M1R"),
    ("m2sdk", FIT1, "W-M1R"), ("rehearsal", FIT1, "W-M1R"),
    ("m1host3", FIT1, "W-M1R"), ("m1host3", FIT1, "W-M1"), ("m1host3", FIT1, "W-R"), ("m1host2", FIT1, "W-M1R2"),
    ("m1host", FIT1, "W-M1R2"), ("rehearsal", FIT2, "W-M1R2"),
    ("m1host4", FIT1, "W-M1R2"), ("m1host4", FIT1, "W-M1R"), ("m1host4", FIT1, "W-M1"), ("m1host3", FIT1, "W-M1R3"),
    ("m1host2", FIT1, "W-M1R3"), ("m2sdk", FIT1, "W-M1R3"),
    ("m1host5", FIT1, "W-M1R3"), ("m1host5", FIT1, "W-M1R2"), ("m1host5", FIT1, "W-M1"), ("m1host4", FIT1, "W-M1R4"),
    ("m1host3", FIT1, "W-M1R4"), ("rehearsal", FIT1, "W-M1R4")])
def test_a_fit_outside_its_planned_window_refuses(run_id, fit, window):
    doc = witness(run_id, fit, window=window)
    assert refused(verify, "pi_window", ctx(doc, run_id, fit)) == "pi_window_plan"


@pytest.mark.parametrize(("year", "march", "october"), [(2024, 31, 27), (2025, 30, 26), (2026, 29, 25)])
def test_last_sunday(year, march, october):
    assert launcher._last_sunday(year, 3) == march
    assert launcher._last_sunday(year, 10) == october


@pytest.mark.parametrize(("t", "hours"), [
    (datetime(2026, 1, 15, 12, 0, 0, tzinfo=UTC), 2),
    (datetime(2026, 3, 29, 0, 59, 59, tzinfo=UTC), 2),
    (datetime(2026, 3, 29, 1, 0, 0, tzinfo=UTC), 3),
    (datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC), 3),
    (datetime(2026, 10, 25, 0, 59, 59, tzinfo=UTC), 3),
    (datetime(2026, 10, 25, 1, 0, 0, tzinfo=UTC), 2),
    (datetime(2026, 11, 14, 8, 0, 0, tzinfo=UTC), 2),
    (datetime(2027, 3, 28, 1, 0, 0, tzinfo=UTC), 3),
])
def test_kyiv_offset_without_a_time_zone_database(t, hours):
    assert launcher.kyiv_offset(t) == timedelta(hours=hours)


@pytest.mark.parametrize(("now", "start", "end"), [
    ("2026-11-14T06:00:00Z", "2026-11-14T06:00:00Z", "2026-11-14T20:00:00Z"),   # 08:00-22:00 Kyiv, EET
    ("2026-11-14T20:00:00Z", "2026-11-14T06:00:00Z", "2026-11-14T20:00:00Z"),
    ("2026-07-01T05:00:00Z", "2026-07-01T05:00:00Z", "2026-07-01T19:00:00Z"),   # 08:00-22:00 Kyiv, EEST
])
def test_a_window_may_fill_08_00_to_22_00_kyiv(clock, now, start, end):
    clock.set(datetime.strptime(now, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC))
    got = verify("pi_window", ctx(witness(start_utc=start, end_utc=end)))
    assert got["checked_utc"] == now


@pytest.mark.parametrize(("start", "end"), [
    ("2026-11-14T05:59:59Z", "2026-11-14T09:00:00Z"),   # 07:59:59 Kyiv (EET)
    ("2026-11-14T07:00:00Z", "2026-11-14T20:00:01Z"),   # 22:00:01 Kyiv (EET)
    ("2026-07-01T04:59:59Z", "2026-07-01T08:00:00Z"),   # 07:59:59 Kyiv (EEST)
    ("2026-07-01T07:00:00Z", "2026-07-01T19:00:01Z"),   # 22:00:01 Kyiv (EEST)
    ("2026-11-14T09:00:00Z", "2026-11-14T07:00:00Z"),   # end before start
    ("2026-11-14T07:00:00Z", "2026-11-14T07:00:00Z"),   # empty span
    ("2026-11-14T07:00:00Z", "2026-11-15T07:00:00Z"),   # two Kyiv dates
    ("2026-11-14 07:00:00Z", "2026-11-14T09:00:00Z"),   # not ISO-8601 UTC
    ("2026-11-14T07:00:00+00:00", "2026-11-14T09:00:00Z"),
    ("2026-02-30T07:00:00Z", "2026-02-30T09:00:00Z"),   # not a real date
])
def test_an_invalid_window_refuses(start, end):
    assert refused(verify, "pi_window", ctx(witness(start_utc=start, end_utc=end))) == "pi_window_invalid"


@pytest.mark.parametrize("now", [datetime(2026, 11, 14, 6, 59, 59, tzinfo=UTC),
                                 datetime(2026, 11, 14, 9, 0, 1, tzinfo=UTC),
                                 datetime(2026, 11, 15, 8, 0, 0, tzinfo=UTC)])
def test_the_container_clock_outside_the_window_refuses(clock, now):
    clock.set(now)
    assert refused(verify, "pi_window", ctx(witness())) == "pi_window_closed"


def test_the_window_edges_are_inside(clock):
    for now in (datetime(2026, 11, 14, 7, 0, 0, tzinfo=UTC), datetime(2026, 11, 14, 9, 0, 0, tzinfo=UTC)):
        clock.set(now)
        assert verify("pi_window", ctx(witness()))["accepted"] is True


# ---- hg16 ----

def test_hg16_at_most_two_hours_old(clock):
    clock.set(datetime(2026, 11, 14, 9, 30, 0, tzinfo=UTC))
    assert verify("hg16", ctx(witness()))["credits_remaining_usd"] == "180.00"   # exactly 2 h
    clock.set(datetime(2026, 11, 14, 9, 30, 1, tzinfo=UTC))
    assert refused(verify, "hg16", ctx(witness())) == "hg16_stale"


def test_hg16_read_in_the_future_refuses(clock):
    clock.set(datetime(2026, 11, 14, 7, 29, 59, tzinfo=UTC))
    assert refused(verify, "hg16", ctx(witness())) == "hg16_invalid"


@pytest.mark.parametrize(("figure", "read"), [
    ("-1.00", "2026-11-14T07:30:00Z"), ("1e3", "2026-11-14T07:30:00Z"), ("", "2026-11-14T07:30:00Z"),
    ("180.00", "2026-11-14T07:30Z"), ("180.00", "yesterday")])
def test_hg16_figure_and_read_time_must_be_well_formed(figure, read):
    assert refused(verify, "hg16", ctx(witness(hg16_usd=figure, hg16_read_utc=read))) == "hg16_invalid"


# ---- the full admission with DEFAULT_BINDINGS (the fake adapter's version() is the first SDK seam) ----

def test_default_bindings_with_a_valid_witness_reach_the_first_sdk_seam(tmp_path):
    # Step E (PI FINAL 20261117-1056) binds WORKER_SDK_IDENTITY, so the measuring slot m1host reaches the SDK seam
    # only with the identity unbound again; with the bound default it refuses worker_sdk_already_bound before it
    adapter = FakeAdapter()
    b = dataclasses.replace(launcher.DEFAULT_BINDINGS, measure_worker_sdk=True, pi_witness=json.dumps(witness()),
                            worker_sdk_identity=None)
    assert refused(lambda: launcher.run_fit(tmp_path, "m1host", FIT1, adapter=adapter, bindings=b)) == \
        "sdk_version_mismatch"
    assert adapter.calls == ["version"]
    assert list(tmp_path.iterdir()) == []
    bound = dataclasses.replace(b, worker_sdk_identity=launcher.DEFAULT_BINDINGS.worker_sdk_identity)
    adapter = FakeAdapter()
    assert refused(lambda: launcher.run_fit(tmp_path, "m1host", FIT1, adapter=adapter, bindings=bound)) == \
        "worker_sdk_already_bound"
    assert adapter.calls == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("change", "reason"), [
    ({"operator": "op2"}, "operator_label_mismatch"), ({"window": "W-R"}, "pi_window_plan"),
    ({"hg16_read_utc": "2026-11-14T05:00:00Z"}, "hg16_stale"), ({"credential": "x"}, "credential_method_invalid"),
    ({"first_use": "requests/x.md"}, "first_use_invalid"), ({"launch_spend_final_sha256": "0" * 64},
                                                            "spend_final_mismatch")])
def test_default_bindings_refuse_typed_before_any_effect(tmp_path, change, reason):
    adapter = FakeAdapter()
    b = dataclasses.replace(launcher.DEFAULT_BINDINGS, measure_worker_sdk=True,
                            pi_witness=json.dumps(witness(**change)))
    assert refused(lambda: launcher.run_fit(tmp_path, "m1host", FIT1, adapter=adapter, bindings=b)) == reason
    assert adapter.calls == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("argv", [
    ["fit", "--pi-close-witness", "{}"], ["close", "--pi-witness", "{}"],
    ["fit", "--pi-witness", "{}", "--pi-close-witness", "{}"]])
def test_a_misplaced_witness_refuses_before_any_effect(tmp_path, capsys, argv):
    adapter = FakeAdapter()
    full = [argv[0], "--run", "m1host", "--fit", FIT1, "--state-dir", str(tmp_path), *argv[1:]]
    assert launcher.main(full, adapter=adapter, hold_after_commit=False) == launcher.EXIT_REFUSED
    assert capsys.readouterr().out.strip() == "launcher refused pi_witness_misplaced"
    assert adapter.calls == []
    assert list(tmp_path.iterdir()) == []


def test_the_cli_carries_the_witness_to_the_gates(tmp_path, capsys):
    # Step E: with the identity unbound the measuring CLI reaches the SDK seam as before; with the default (bound)
    # identity it passes every gate and then refuses worker_sdk_already_bound before any SDK call
    argv = ["fit", "--run", "m1host", "--fit", FIT1, "--state-dir", str(tmp_path), "--measure-worker-sdk",
            "--pi-witness", json.dumps(witness())]
    adapter = FakeAdapter()
    unbound = dataclasses.replace(launcher.DEFAULT_BINDINGS, worker_sdk_identity=None)
    assert launcher.main(argv, adapter=adapter, bindings=unbound, hold_after_commit=False) == launcher.EXIT_REFUSED
    assert capsys.readouterr().out.strip() == "launcher refused sdk_version_mismatch"
    assert adapter.calls == ["version"]
    adapter = FakeAdapter()
    assert launcher.main(argv, adapter=adapter, hold_after_commit=False) == launcher.EXIT_REFUSED
    assert capsys.readouterr().out.strip() == "launcher refused worker_sdk_already_bound"
    assert adapter.calls == []
    assert list(tmp_path.iterdir()) == []


def test_the_cli_without_a_witness_refuses_at_the_first_gate(tmp_path, capsys):
    adapter = FakeAdapter()
    argv = ["fit", "--run", "m1host", "--fit", FIT1, "--state-dir", str(tmp_path), "--measure-worker-sdk"]
    assert launcher.main(argv, adapter=adapter, hold_after_commit=False) == launcher.EXIT_REFUSED
    assert capsys.readouterr().out.strip() == "launcher refused pi_witness_missing"
    assert adapter.calls == []


# ---- the PI close witness ----

def close(context):
    return launcher.PI_CLOSE_BINDING.verify("pi_close", context)


def test_a_valid_close_witness_is_accepted():
    got = close(close_ctx(close_witness()))
    assert got == {"accepted": True, "stopped": True, "running_containers": 0, "app_id": APP, "pi_cost_usd": "1.20",
                   "origin": CLOSE_ORIGIN, "read_utc": "2026-11-14T07:50:00Z"}


def test_a_close_read_at_the_stop_second_is_accepted_and_one_second_earlier_refuses():
    assert close(close_ctx(close_witness(read_utc=STOP)))["read_utc"] == STOP
    early = close_ctx(close_witness(read_utc="2026-11-14T07:44:59Z"))
    assert refused(close, early) == "pi_close_read_before_stop"


@pytest.mark.parametrize("stop_utc", [None, "", "2026-11-14 07:45:00Z", "2026-02-30T07:45:00Z"])
def test_a_missing_or_malformed_stop_time_refuses(stop_utc):
    assert refused(close, close_ctx(close_witness(), stop_utc=stop_utc)) == "close_stop_utc_invalid"


def test_a_close_cost_above_the_cap_is_accepted_and_left_to_close_fit():
    assert close(close_ctx(close_witness(pi_cost_usd="2.51")))["pi_cost_usd"] == "2.51"


@pytest.mark.parametrize(("raw", "reason"), [
    ("", "pi_close_witness_missing"), (None, "pi_close_witness_missing"), ("{", "pi_close_witness_invalid"),
    ("[]", "pi_close_witness_invalid"), ('{"v": 1, "v": 1}', "pi_close_witness_invalid"),
    ("{" + " " * 2050 + "}", "pi_close_witness_invalid")])
def test_a_missing_or_malformed_close_witness_refuses(raw, reason):
    context = close_ctx(close_witness())
    context["pi_close_witness"] = raw
    assert refused(close, context) == reason


@pytest.mark.parametrize("change", [
    {"v": 2}, {"stopped": "true"}, {"stopped": 1}, {"running_containers": True}, {"running_containers": "0"},
    {"running_containers": 0.0}, {"pi_cost_usd": 1.2}, {"pi_cost_usd": "1,20"}, {"pi_cost_usd": "-0.10"},
    {"read_utc": "2026-11-14T09:30Z"}, {"origin": "requests/20261114-1000_standin_integrator_close.md"},
    {"origin": "requests/x.md"}, {"extra": 1}])
def test_a_close_witness_outside_the_schema_refuses(change):
    assert refused(close, close_ctx(close_witness(**change))) == "pi_close_witness_invalid"


def test_a_close_read_in_the_future_refuses(clock):
    clock.set(datetime(2026, 11, 14, 7, 49, 59, tzinfo=UTC))
    assert refused(close, close_ctx(close_witness())) == "pi_close_witness_invalid"
    clock.set(datetime(2026, 11, 14, 7, 50, 0, tzinfo=UTC))
    assert close(close_ctx(close_witness()))["accepted"] is True


@pytest.mark.parametrize("change", [{"run_id": "m2sdk"}, {"fit": FIT2}, {"app_id": "ap-" + "B" * 22}])
def test_a_close_witness_for_another_run_fit_or_app_refuses(change):
    assert refused(close, close_ctx(close_witness(**change))) == "pi_close_witness_mismatch"


@pytest.mark.parametrize("change", [{"stopped": False}, {"running_containers": 1}, {"running_containers": -1}])
def test_a_close_witness_not_stopped_with_zero_containers_refuses(change):
    assert refused(close, close_ctx(close_witness(**change))) == "pi_close_not_stopped"


# ---- A1b FIX1: the launch deadlines (the run_fit clock-advance controls are in rehearsal_launcher_controls.py) ----

def test_launch_deadlines_come_from_the_accepted_witnesses():
    got = launcher.require_gates(launcher.GATE_BINDINGS, ctx(witness()))
    window_by, hg16_by = launcher.launch_deadlines(got)
    assert launcher.HARD_BUDGET_S == 341.0
    assert window_by == datetime(2026, 11, 14, 8, 54, 19, tzinfo=UTC)   # 09:00:00Z - 341 s
    assert hg16_by == datetime(2026, 11, 14, 9, 30, 0, tzinfo=UTC)      # 07:30:00Z + 2 h


@pytest.mark.parametrize("witnesses", [
    {}, {"pi_window": {"accepted": True}, "hg16": {"accepted": True, "read_utc": "2026-11-14T07:30:00Z"}},
    {"pi_window": {"accepted": True, "end_utc": "2026-11-14T09:00:00Z"}, "hg16": {"accepted": True}},
    {"pi_window": {"end_utc": "2026-11-14 09:00:00Z"}, "hg16": {"read_utc": "2026-11-14T07:30:00Z"}},
    {"pi_window": None, "hg16": None}])
def test_launch_deadlines_missing_refuse(witnesses):
    assert refused(launcher.launch_deadlines, witnesses) == "launch_deadline_missing"


@pytest.mark.parametrize(("now", "reason"), [
    (datetime(2026, 11, 14, 8, 54, 19, tzinfo=UTC), None),
    (datetime(2026, 11, 14, 8, 54, 20, tzinfo=UTC), "launch_deadline_window"),
    (datetime(2026, 11, 14, 9, 30, 1, tzinfo=UTC), "launch_deadline_hg16"),   # both passed: HG-16 is named first
])
def test_launch_deadline_missed_edges(clock, now, reason):
    deadlines = (datetime(2026, 11, 14, 8, 54, 19, tzinfo=UTC), datetime(2026, 11, 14, 9, 30, 0, tzinfo=UTC))
    clock.set(now)
    assert launcher.launch_deadline_missed(deadlines) == reason


def test_launch_deadline_missed_hg16_before_the_window(clock):
    deadlines = (datetime(2026, 11, 14, 9, 0, 0, tzinfo=UTC), datetime(2026, 11, 14, 8, 0, 0, tzinfo=UTC))
    clock.set(datetime(2026, 11, 14, 8, 0, 1, tzinfo=UTC))
    assert launcher.launch_deadline_missed(deadlines) == "launch_deadline_hg16"
    assert launcher.launch_deadline_missed(None) is None


@pytest.mark.parametrize(("now", "reason"), [
    (datetime(2026, 11, 14, 8, 54, 20, tzinfo=UTC), "launch_deadline_window"),
    (datetime(2026, 11, 14, 9, 30, 1, tzinfo=UTC), "launch_deadline_hg16")])
def test_gated_rechecks_inside_the_bounded_worker(clock, now, reason):
    """A1b FIX2: the worker callable rechecks the deadlines before the SDK call; call_within hands the typed miss
    to the caller unchanged, and the SDK call never runs."""
    deadlines = (datetime(2026, 11, 14, 8, 54, 19, tzinfo=UTC), datetime(2026, 11, 14, 9, 30, 0, tzinfo=UTC))
    calls = []
    run = launcher._gated(deadlines, lambda: calls.append("sdk") or "ok")
    assert bounded.call_within(run, deadline=time.monotonic() + 5.0, op="t") == "ok"
    clock.set(now)
    with pytest.raises(launcher._LaunchDeadline) as caught:
        bounded.call_within(run, deadline=time.monotonic() + 5.0, op="t")
    assert caught.value.reason == reason
    assert calls == ["sdk"]
    assert launcher._gated(None, lambda: "skipped check")() == "skipped check"


def test_default_bindings_apply_the_deadlines():
    assert launcher.DEFAULT_BINDINGS.launch_deadlines is True
    assert launcher.Bindings({}, None, None, None, lambda raw: {}).launch_deadlines is True


# ---- A1b FIX1: each witness option once, in full spelling (reviewer 2 N1) ----

@pytest.mark.parametrize(("argv", "reason"), [
    (["fit", "--pi-witness", "{}", "--pi-witness", "{}"], "pi_witness_repeated"),
    (["close", "--pi-close-witness", "{}", "--pi-close-witness", "{}"], "pi_witness_repeated"),
    (["fit", "--pi-w", "{}"], "pi_witness_spelling"),
    (["fit", "--pi-wit", "{}"], "pi_witness_spelling"),
    (["close", "--pi-close", "{}"], "pi_witness_spelling"),
    (["fit", "--pi", "{}"], "pi_witness_spelling"),
    (["fit", "--pi-witness={}"], "pi_witness_spelling"),
    (["close", "--pi-close-witness={}"], "pi_witness_spelling"),
    (["fit", "--pi-witness", "{}", "--pi-w", "{}"], "pi_witness_spelling")])
def test_check_witness_argv_refuses(argv, reason):
    assert refused(launcher.check_witness_argv, argv) == reason


@pytest.mark.parametrize("argv", [
    ["fit", "--run", "m1host", "--fit", FIT1, "--state-dir", "/state", "--pi-witness", "{}"],
    ["close", "--run", "m1host", "--fit", FIT1, "--state-dir", "/state", "--pi-close-witness", "{}"],
    ["fit", "--run", "m1host", "--fit", FIT1, "--state-dir", "/state", "--measure-worker-sdk"],
    ["fit", "--pi-witness", "{}", "--pi-close-witness", "{}"]])   # misplacement is main's own later check
def test_check_witness_argv_accepts_each_option_once_in_full(argv):
    launcher.check_witness_argv(argv)


@pytest.mark.parametrize(("extra", "reason"), [
    (["--pi-witness", "{}", "--pi-witness", "{}"], "pi_witness_repeated"),
    (["--pi-w", "{}"], "pi_witness_spelling"),
    (["--pi-witness={}"], "pi_witness_spelling")])
def test_main_refuses_a_repeated_or_abbreviated_witness_before_any_effect(tmp_path, capsys, extra, reason):
    adapter = FakeAdapter()
    argv = ["fit", "--run", "m1host", "--fit", FIT1, "--state-dir", str(tmp_path), "--measure-worker-sdk", *extra]
    assert launcher.main(argv, adapter=adapter, hold_after_commit=False) == launcher.EXIT_REFUSED
    assert capsys.readouterr().out.strip() == f"launcher refused {reason}"
    assert adapter.calls == []
    assert list(tmp_path.iterdir()) == []
