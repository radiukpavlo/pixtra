"""A1 gate binding (PI FINAL 20261113-0706 condition 1; requests/20261113-051000Z): the launcher admits exactly the
four fits M1 (m1host, convnext_tiny), M2 (m2sdk, convnext_tiny), R1 (rehearsal, convnext_tiny) and R2 (rehearsal,
resnet50), each in its own mode and with its US$2.50 spend line. Any other pair, a hyphenated run id, and any
admission while a run folder holds a held record refuse, each with its own reason, before any adapter call or write.
FIX1 (requests/20261113-054500Z): a retained staged held record (Codex P1), an alias, non-directory or
uninspectable root (Codex P2) and an open chain (integrator item 3) refuse as well; the planned order is not blocked.
M1R slot (PI FINAL 20261114-1823; requests/20261114-162500Z): one more pair, M1R (m1host2, convnext_tiny), measuring
only, under the unchanged FINAL 0706 pin. Its ledger behaviour (m1host still refuses fit_consumed) is in
tests/rehearsal_controls/rehearsal_launcher_controls.py (M1RSlotControls).
M1R2 slot (PI FINAL 20261115-1126): one more pair, M1R2 (m1host3, convnext_tiny), measuring only, in W-M1R2
(M1R2SlotControls).
M1R3 slot (PI FINAL 20261115-1744): one more pair, M1R3 (m1host4, convnext_tiny), measuring only, in W-M1R3
(M1R3SlotControls).
M1R4 slot (PI FINAL 20261116-1022): one more pair, M1R4 (m1host5, convnext_tiny), measuring only, in W-M1R4
(M1R4SlotControls).

Fakes only: accepting fake gates, a fake adapter whose version() is the first SDK seam _admit reaches, and a temp
state folder. An admitted pair therefore stops at sdk_version_mismatch with exactly one version() call. No SDK,
network, credential, ledger write or Modal contact."""
from __future__ import annotations

import json
import os
from decimal import Decimal
from pathlib import Path

import pytest

from cxr_audit.cloud import rehearsal_terms as terms
from cxr_rehearsal_launcher import launcher, sdk_modal

FIT1, FIT2 = launcher.FITS
FINAL = ("requests/20261113-0706_PI_combined_launch_spend_FINAL_M1_M2_R1_R2_USD10_credits_P_38c423dd"
         "_three_windows_grant_extended_FINAL.md")
FINAL_SHA256 = "593bf6b2728a98e7e0c930e92e6ef2631e5eccf8fda82a4ea5b0ea65985b3526"
ALLOWED = [("m1host", FIT1, True, "M1"), ("m2sdk", FIT1, True, "M2"),
           ("rehearsal", FIT1, False, "R1"), ("rehearsal", FIT2, False, "R2"),
           ("m1host2", FIT1, True, "M1R"),   # PI FINAL 20261114-1823: the M1 re-run slot
           ("m1host3", FIT1, True, "M1R2"),  # PI FINAL 20261115-1126: the second M1 re-run slot
           ("m1host4", FIT1, True, "M1R3"),  # PI FINAL 20261115-1744: the third M1 re-run slot
           ("m1host5", FIT1, True, "M1R4")]  # PI FINAL 20261116-1022: the fourth M1 re-run slot


class FakeAdapter:
    def __init__(self):
        self.calls = []

    def version(self):
        self.calls.append("version")
        return "0.0.0-FAKE"   # never the pinned 1.6.1: an admitted pair stops at sdk_version_mismatch


def fake_gate():
    return launcher.GateBinding("FAKE A1 test only", lambda name, ctx: {"accepted": True,
                                                                       "credits_remaining_usd": "100.00"})


def bindings(measuring, allowlist=launcher.FIT_ALLOWLIST):
    return launcher.Bindings(gates={g: fake_gate() for g in launcher.PI_GATES}, pi_close=None,
                             image_id=launcher.IMAGE_ID, worker_sdk_identity=None if measuring else "1.6.1",
                             config_loader=lambda raw: {}, measure_worker_sdk=measuring, fit_allowlist=allowlist)


def listing(state: Path):
    return sorted(str(p.relative_to(state)) for p in state.rglob("*"))


def admit(state: Path, run_id, fit, measuring, allowlist=launcher.FIT_ALLOWLIST):
    """run_fit's admission; returns (refusal reason, adapter calls) and checks that nothing was written."""
    before = listing(state)
    adapter = FakeAdapter()
    with pytest.raises(terms.RehearsalRefusal) as caught:
        launcher.run_fit(state, run_id, fit, adapter=adapter, bindings=bindings(measuring, allowlist))
    assert listing(state) == before
    return caught.value.reason, adapter.calls


def write_chain(state: Path, run_id, fit, phases):
    """A record chain in read_chain's exact form; phases are (phase, extra fields)."""
    fdir = state / run_id / fit
    fdir.mkdir(parents=True)
    for seq, (phase, extra) in enumerate(phases):
        doc = {"schema": launcher.RECORD_SCHEMA, "run_id": run_id, "fit": fit, "seq": seq, "phase": phase, **extra}
        (fdir / f"{seq:02d}_{phase}.json").write_text(json.dumps(doc), encoding="utf-8")


def test_the_allowlist_is_exactly_the_four_fits_of_the_final():
    assert launcher.LAUNCH_SPEND_FINAL == FINAL
    assert launcher.LAUNCH_SPEND_FINAL_SHA256 == FINAL_SHA256
    assert set(launcher.FIT_ALLOWLIST) == {(run, fit) for run, fit, _m, _l in ALLOWED}
    for run, fit, measuring, line in ALLOWED:
        assert dict(launcher.FIT_ALLOWLIST[(run, fit)]) == {"line": line, "spend_usd": "2.50", "measuring": measuring}
    assert launcher.DEFAULT_BINDINGS.fit_allowlist is launcher.FIT_ALLOWLIST
    assert all("-" not in run for run, _fit in launcher.FIT_ALLOWLIST)


def test_nothing_else_changed():
    """FINAL 0706 Q-A2..A5 and the allocation's item 4: caps, ceiling, reservation, gates, identity, L6 list."""
    assert terms.FIT_USD_CAP == Decimal("2.50")
    assert terms.USD_CEILING == Decimal("5.00")
    assert launcher.RESERVATION_TEXT == "2.5000"
    # A1b binds the six PI gates and the PI close (FINAL 0832 Q32 = A); nothing else here moved.
    assert tuple(launcher.GATE_BINDINGS) == launcher.PI_GATES
    assert all(isinstance(v, launcher.GateBinding) for v in launcher.GATE_BINDINGS.values())
    assert isinstance(launcher.PI_CLOSE_BINDING, launcher.GateBinding)
    assert launcher.WORKER_SDK_IDENTITY == "1.6.1"   # Step E (PI FINAL 20261117-1056): bound to the measured version
    assert sdk_modal.L6_BLOB_HOSTS == frozenset({"duot2hadvvkdh.cloudfront.net"})   # Step D (PI FINAL 20261116-1022)
    assert sdk_modal.L6_SIGNED_QUERY is True


def test_default_bindings_without_a_pi_witness_refuse_before_any_effect(tmp_path):
    """A1b: the gates are bound, so the first gate (operator_a) refuses typed without a PI witness."""
    adapter = FakeAdapter()
    with pytest.raises(terms.RehearsalRefusal) as caught:
        launcher.run_fit(tmp_path, "m1host", FIT1, adapter=adapter, bindings=launcher.DEFAULT_BINDINGS)
    assert caught.value.reason == "pi_witness_missing"
    assert adapter.calls == []


@pytest.mark.parametrize(("run_id", "fit", "measuring", "line"), ALLOWED)
def test_each_allowed_pair_is_admitted(tmp_path, run_id, fit, measuring, line):
    assert admit(tmp_path, run_id, fit, measuring) == ("sdk_version_mismatch", ["version"])
    assert launcher.check_fit_allowed(tmp_path, run_id, fit, launcher.FIT_ALLOWLIST, measuring)["line"] == line


@pytest.mark.parametrize(("run_id", "fit", "measuring", "reason"), [
    ("m1host", FIT2, True, "fit_not_allowlisted"),
    ("m2sdk", FIT2, True, "fit_not_allowlisted"),
    ("m1host", FIT2, False, "fit_not_allowlisted"),
    ("fakerun1", FIT1, False, "fit_not_allowlisted"),
    ("m3extra", FIT1, True, "fit_not_allowlisted"),
    ("Rehearsal", FIT1, False, "fit_not_allowlisted"),
    ("m1host2", FIT2, True, "fit_not_allowlisted"),
    ("m1host6", FIT1, True, "fit_not_allowlisted"),
    ("m1host5", FIT2, True, "fit_not_allowlisted"),
    ("m1host5", FIT1, False, "fit_mode_not_allowlisted"),
    ("m1host3", FIT2, True, "fit_not_allowlisted"),
    ("m1host4", FIT2, True, "fit_not_allowlisted"),
    ("m1host4", FIT1, False, "fit_mode_not_allowlisted"),
    ("m1host3", FIT1, False, "fit_mode_not_allowlisted"),
    ("m1host2", FIT1, False, "fit_mode_not_allowlisted"),
    ("m1host-2", FIT1, True, "run_id_hyphenated"),
    ("re-hearsal", FIT1, False, "run_id_hyphenated"),
    ("rehearsal-", FIT2, False, "run_id_hyphenated"),
    ("m1host", FIT1, False, "fit_mode_not_allowlisted"),
    ("m2sdk", FIT1, False, "fit_mode_not_allowlisted"),
    ("rehearsal", FIT1, True, "fit_mode_not_allowlisted"),
    ("rehearsal", FIT2, True, "fit_mode_not_allowlisted"),
])
def test_every_other_pair_refuses_before_any_adapter_call(tmp_path, run_id, fit, measuring, reason):
    assert admit(tmp_path, run_id, fit, measuring) == (reason, [])


@pytest.mark.parametrize("phases", [
    [("held", {"reason": "FAKE"})],
    [("reserved", {}), ("held", {"reason": "FAKE"})],
    [("reserved", {}), ("stop_unknown", {"held": True})],
], ids=["held", "held_after_reserved", "stop_unknown_held"])
@pytest.mark.parametrize(("run_id", "fit", "measuring"), [("m2sdk", FIT1, True), ("rehearsal", FIT1, False),
                                                          ("rehearsal", FIT2, False)])
def test_a_held_record_in_another_run_folder_refuses(tmp_path, phases, run_id, fit, measuring):
    write_chain(tmp_path, "m1host", FIT1, phases)
    assert admit(tmp_path, run_id, fit, measuring) == ("held_record_present", [])


def test_a_held_record_in_the_same_run_refuses(tmp_path):
    write_chain(tmp_path, "rehearsal", FIT1, [("reserved", {}), ("stop_unknown", {"held": True})])
    assert admit(tmp_path, "rehearsal", FIT2, False) == ("held_record_present", [])


def test_records_without_a_held_record_admit(tmp_path):
    write_chain(tmp_path, "m1host", FIT1, [("reserved", {}), ("stop_requested", {"held": False}),
                                            ("closed", {"result": "invalid", "run_ended": False})])
    assert admit(tmp_path, "m2sdk", FIT1, True) == ("sdk_version_mismatch", ["version"])


def test_a_damaged_chain_in_any_run_folder_refuses_typed(tmp_path):
    fdir = tmp_path / "m1host" / FIT1
    fdir.mkdir(parents=True)
    (fdir / "00_held.json").write_text("not JSON", encoding="utf-8")
    assert admit(tmp_path, "m2sdk", FIT1, True) == ("record_chain_damaged", [])


def test_a_missing_state_folder_refuses_typed(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(terms.RehearsalRefusal) as caught:
        launcher.check_fit_allowed(missing, "m1host", FIT1, launcher.FIT_ALLOWLIST, True)
    assert caught.value.reason == "held_scan_failed"


def test_a_spend_line_other_than_the_cap_refuses(tmp_path):
    for spend in ("2.49", "2.5000x", 2.5, None):
        allowlist = {("m1host", FIT1): {"line": "M1", "spend_usd": spend, "measuring": True}}
        assert admit(tmp_path, "m1host", FIT1, True, allowlist) == ("spend_line_mismatch", [])


# ---- A1 FIX1 (requests/20261113-054500Z) ----

CLOSED_CHAIN = [("reserved", {}), ("pending", {}), ("spawned", {}), ("collect_failed", {}),
                ("stop_requested", {"held": False}), ("closed", {"result": "invalid", "run_ended": False})]
OPEN_PREFIXES = [CLOSED_CHAIN[:n] for n in range(1, 6)]   # ends at reserved, pending, spawned, collect, stop


def write_stage(state: Path, run_id, fit, records):
    """Retained staged records in the stage folder's form; records are (seq, phase, extra fields)."""
    stage = state / run_id / f"{fit}.stage"
    stage.mkdir(parents=True, exist_ok=True)
    for seq, phase, extra in records:
        doc = {"schema": launcher.RECORD_SCHEMA, "run_id": run_id, "fit": fit, "seq": seq, "phase": phase, **extra}
        (stage / f"{seq:02d}_{phase}.json").write_text(json.dumps(doc), encoding="utf-8")
    return stage


def scan_reason(state: Path):
    with pytest.raises(terms.RehearsalRefusal) as caught:
        launcher.check_state_liabilities(state)
    return caught.value.reason


def symlink_or_skip(target, link: Path, is_dir=False):
    try:
        os.symlink(target, link, target_is_directory=is_dir)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available to this test process")


def test_codex_p1_a_retained_staged_held_stop_record_refuses_another_run(tmp_path):
    """A valid non-held chain, NO chain HELD diagnostic, and a retained staged stop_unknown held=True."""
    write_chain(tmp_path, "m1host", FIT1, CLOSED_CHAIN[:4])
    write_stage(tmp_path, "m1host", FIT1, [(4, "stop_unknown", {"held": True})])
    for run_id, fit, measuring in [("m2sdk", FIT1, True), ("rehearsal", FIT1, False)]:
        assert admit(tmp_path, run_id, fit, measuring) == ("held_record_present", [])


def test_a_staged_held_record_refuses_even_beside_a_closed_chain(tmp_path):
    write_chain(tmp_path, "m1host", FIT1, CLOSED_CHAIN)
    write_stage(tmp_path, "m1host", FIT1, [(6, "held", {"reason": "FAKE"})])
    assert admit(tmp_path, "m2sdk", FIT1, True) == ("held_record_present", [])


def test_a_staged_closed_record_stays_non_admitting(tmp_path):
    """The CLOSED record never linked: the chain ends at stop_requested, so it is an open chain."""
    write_chain(tmp_path, "m1host", FIT1, CLOSED_CHAIN[:5])
    write_stage(tmp_path, "m1host", FIT1, [(5, "closed", {"result": "invalid", "run_ended": False})])
    assert admit(tmp_path, "m2sdk", FIT1, True) == ("open_chain_present", [])


def test_a_leftover_staged_copy_of_a_linked_non_held_record_admits(tmp_path):
    write_chain(tmp_path, "m1host", FIT1, CLOSED_CHAIN)
    write_stage(tmp_path, "m1host", FIT1, [(4, "stop_requested", {"held": False})])
    assert admit(tmp_path, "m2sdk", FIT1, True) == ("sdk_version_mismatch", ["version"])


@pytest.mark.parametrize("content", [b"not JSON", b"{}", json.dumps({"schema": "other"}).encode("utf-8")])
def test_a_malformed_staged_record_refuses(tmp_path, content):
    write_chain(tmp_path, "m1host", FIT1, CLOSED_CHAIN)
    stage = write_stage(tmp_path, "m1host", FIT1, [])
    (stage / "04_stop_unknown.json").write_bytes(content)
    assert admit(tmp_path, "m2sdk", FIT1, True) == ("stage_record_damaged", [])


def test_a_staged_record_of_another_fit_refuses(tmp_path):
    write_chain(tmp_path, "m1host", FIT1, CLOSED_CHAIN)
    stage = write_stage(tmp_path, "m1host", FIT1, [])
    doc = {"schema": launcher.RECORD_SCHEMA, "run_id": "m1host", "fit": FIT2, "seq": 4, "phase": "stop_requested"}
    (stage / "04_stop_requested.json").write_text(json.dumps(doc), encoding="utf-8")
    assert admit(tmp_path, "m2sdk", FIT1, True) == ("stage_record_damaged", [])


@pytest.mark.parametrize("phases", OPEN_PREFIXES, ids=[p[-1][0] for p in OPEN_PREFIXES])
def test_an_open_chain_in_another_run_refuses(tmp_path, phases):
    write_chain(tmp_path, "m1host", FIT1, phases)
    for run_id, fit, measuring in [("m2sdk", FIT1, True), ("rehearsal", FIT1, False), ("rehearsal", FIT2, False)]:
        assert admit(tmp_path, run_id, fit, measuring) == ("open_chain_present", [])


@pytest.mark.parametrize("phases", OPEN_PREFIXES, ids=[p[-1][0] for p in OPEN_PREFIXES])
def test_an_open_chain_in_the_same_run_refuses(tmp_path, phases):
    write_chain(tmp_path, "rehearsal", FIT1, phases)
    assert admit(tmp_path, "rehearsal", FIT2, False) == ("open_chain_present", [])


def test_a_held_record_takes_precedence_over_an_open_chain(tmp_path):
    write_chain(tmp_path, "m1host", FIT1, CLOSED_CHAIN[:3])
    write_chain(tmp_path, "m2sdk", FIT1, [("reserved", {}), ("held", {"reason": "FAKE"})])
    assert admit(tmp_path, "rehearsal", FIT1, False) == ("held_record_present", [])


def test_the_planned_order_is_not_blocked(tmp_path):
    """M1 closed before M2; M1 and M2 closed before R1; R1 CLOSED valid before R2. Each positive close leaves an
    empty stage folder; the top level also holds the ledger and the configuration."""
    for name in (launcher.LEDGER_NAME, launcher.CLOUD_CONFIG_NAME):
        (tmp_path / name).write_bytes(b"FAKE\n")
    assert admit(tmp_path, "m1host", FIT1, True) == ("sdk_version_mismatch", ["version"])
    write_chain(tmp_path, "m1host", FIT1, CLOSED_CHAIN)
    write_stage(tmp_path, "m1host", FIT1, [])
    assert admit(tmp_path, "m2sdk", FIT1, True) == ("sdk_version_mismatch", ["version"])
    write_chain(tmp_path, "m2sdk", FIT1, CLOSED_CHAIN)
    write_stage(tmp_path, "m2sdk", FIT1, [])
    assert admit(tmp_path, "rehearsal", FIT1, False) == ("sdk_version_mismatch", ["version"])
    valid = CLOSED_CHAIN[:3] + [("collected", {}), ("stop_requested", {"held": False}),
                                ("closed", {"result": "valid", "run_ended": False})]
    write_chain(tmp_path, "rehearsal", FIT1, valid)
    write_stage(tmp_path, "rehearsal", FIT1, [])
    assert admit(tmp_path, "rehearsal", FIT2, False) == ("sdk_version_mismatch", ["version"])


@pytest.mark.parametrize("where", [FIT1, f"{FIT1}.stage", FIT2, f"{FIT2}.stage"])
def test_a_regular_file_at_a_fit_or_stage_root_refuses(tmp_path, where):
    (tmp_path / "m1host").mkdir()
    (tmp_path / "m1host" / where).write_text(json.dumps({"phase": "held"}), encoding="utf-8")
    assert admit(tmp_path, "m2sdk", FIT1, True) == ("state_root_invalid", [])


@pytest.mark.parametrize("name", ["stray.txt", "-run", "a b"])
def test_an_unexpected_top_level_entry_refuses(tmp_path, name):
    if name.endswith(".txt"):
        (tmp_path / name).write_bytes(b"FAKE\n")
    else:
        (tmp_path / name).mkdir()
    assert scan_reason(tmp_path) == "state_root_invalid"


def test_the_expected_top_level_files_and_missing_fit_folders_are_accepted(tmp_path):
    for name in launcher.STATE_TOP_FILES:
        (tmp_path / name).write_bytes(b"FAKE\n")
    (tmp_path / "m1host").mkdir()   # a run folder with no fit or stage folder yet: empty chains
    launcher.check_state_liabilities(tmp_path)


@pytest.mark.parametrize("kind", ["dangling", "looping", "to_a_real_dir"])
@pytest.mark.parametrize("where", ["fit", "stage", "run"])
def test_an_alias_root_refuses_without_being_followed(tmp_path, kind, where):
    state = tmp_path / "state"
    state.mkdir()
    write_chain(tmp_path, "elsewhere", FIT1, [("held", {})])   # a real target OUTSIDE the scanned folder
    if where == "run":
        link = state / "m1host"
    else:
        (state / "m1host").mkdir()
        link = state / "m1host" / (FIT1 if where == "fit" else f"{FIT1}.stage")
    target = {"dangling": tmp_path / "missing_target", "looping": link, "to_a_real_dir": tmp_path / "elsewhere"}
    symlink_or_skip(target[kind], link, is_dir=True)
    assert scan_reason(state) == "state_root_invalid"


@pytest.mark.parametrize("where", ["run", "fit", "stage"])
def test_an_uninspectable_root_refuses(tmp_path, monkeypatch, where):
    write_chain(tmp_path, "m1host", FIT1, CLOSED_CHAIN)
    write_stage(tmp_path, "m1host", FIT1, [])
    target = {"run": tmp_path / "m1host", "fit": tmp_path / "m1host" / FIT1,
              "stage": tmp_path / "m1host" / f"{FIT1}.stage"}[where]
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        if Path(path) == target:
            raise PermissionError(13, "FAKE permission denied")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    assert scan_reason(tmp_path) == "state_root_invalid"


@pytest.mark.parametrize("where", ["state", "fit", "stage"])
def test_an_unlistable_folder_refuses(tmp_path, monkeypatch, where):
    write_chain(tmp_path, "m1host", FIT1, CLOSED_CHAIN)
    write_stage(tmp_path, "m1host", FIT1, [])
    target = {"state": tmp_path, "fit": tmp_path / "m1host" / FIT1,
              "stage": tmp_path / "m1host" / f"{FIT1}.stage"}[where]
    real_iterdir = Path.iterdir

    def iterdir(self):
        if self == target:
            raise PermissionError(13, "FAKE permission denied")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert scan_reason(tmp_path) == "held_scan_failed"


def test_bindings_without_an_allowlist_are_only_the_fake_gate_form():
    """The offline controls build Bindings with fake gates and no allowlist; the default form binds it."""
    assert bindings(True, None).fit_allowlist is None
    assert launcher.Bindings.__dataclass_fields__["fit_allowlist"].default is None
    assert launcher.DEFAULT_BINDINGS.fit_allowlist is launcher.FIT_ALLOWLIST
