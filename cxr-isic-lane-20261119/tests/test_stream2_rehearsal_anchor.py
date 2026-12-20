"""Generated L1 anchor (increment 2a, with the 0211 R-1 and R-3 corrections): one ``wave_submitted`` row in a generated
Modal ledger through one held descriptor under the fit's lock and the ledger lock, its read-back and bindings,
refusals before the append that leave every name unchanged, and preserved uncertainty under injected faults from the
append on. Every ledger, lock, wave and amount is a generated test value in ``tmp_path``; no project ledger is
located, read or written. The tests need Linux (``O_NOFOLLOW``, ``O_NONBLOCK``, ``os.pread``, FIFOs and links) and
belong in the isolated CPU test container."""
from __future__ import annotations

import contextlib
import dataclasses
import datetime
import errno
import functools
import json
import os
import re
import stat
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
import stream2_rehearsal_fixtures as fx
from stream2_rehearsal_fixtures import (
    APP_NAME,
    CLOUD_RAW,
    FIT,
    PROCESS,
    RUN,
    WAVE,
    WEIGHTS,
)

from cxr_audit import config
from cxr_audit.cloud import budget
from cxr_audit.cloud import rehearsal_anchor as anchor
from cxr_audit.cloud import rehearsal_authority as authority
from cxr_audit.cloud import rehearsal_store as store
from cxr_audit.cloud import rehearsal_terms as terms

CLOUD = config.load_v4("cloud")
CREDITS = 50.0                                         # a generated figure, not the dashboard's
EXACT = Decimal("0.123457")
CLIENT = "generated-test-client"
OTHER = {"pid": 999_999, "process_start": "12345", "boot_id": "generated-boot", "boot_scope": store.BOOT_SCOPE,
         "pid_namespace": "pid:[99999999999]"}
OTHER_WAVE = "REH-20261024T130000Z-convnext_tiny"
ORIGINAL_APPEND = budget.append_ledger
REAL_WRITE, REAL_FSYNC, REAL_PREAD = anchor._write, anchor._fsync, anchor._pread
LEGACY_IO = ("read_ledger", "append_ledger", "approve_wave", "record_submission", "ensure_ledger")


def _forbidden(*args, **kwargs):
    raise AssertionError("the anchor reopened the ledger through a legacy budget function")


def _setup(tmp_path: Path, *, mode: str = "rehearse") -> SimpleNamespace:
    root = tmp_path / "rehearsal"
    ledger = budget.ensure_ledger(tmp_path / "generated_modal_ledger.csv", budget.MODAL_LEDGER_COLUMNS)
    paths = store.fit_paths(root, RUN, FIT)
    own = store.acquire_lock(paths.locks, mode, process=PROCESS)
    return SimpleNamespace(base=tmp_path, root=root, ledger=ledger, paths=paths, own=own,
                           go=store.GoAhead(RUN, {FIT: (WAVE, APP_NAME)}))


def _wave(exact: Decimal = EXACT, **changes) -> budget.WaveSpec:
    values = {"wave_id": WAVE, "stage": "rehearsal", "n_fits": 1, "est_hours_per_fit": 0.001, "gpu": "L40S",
              "cpu_cores": 4.0, "memory_gib": 16.0, "fixed_usd": float(terms.ledger_reservation(exact))}
    values.update(changes)
    return budget.WaveSpec(**values)


def _predicted(wave: budget.WaveSpec) -> str:
    return f"{budget.project_wave(wave, budget.Rates.from_config(CLOUD)):.4f}"


PREDICTED = _predicted(_wave())


def _append(s, *, wave=None, exact=EXACT, credits=CREDITS, own=None, go_ahead=None, client=CLIENT) -> anchor.Anchor:
    return anchor.append_l1(s.ledger, root=s.root, run_id=RUN, fit=FIT, own=s.own if own is None else own,
                            go_ahead=s.go if go_ahead is None else go_ahead,
                            wave=_wave(exact) if wave is None else wave, exact_usd=exact, cloud_cfg=CLOUD,
                            credits_remaining_usd=credits, client=client)


def _ledger_lock(s) -> Path:
    return s.ledger.with_name(s.ledger.name + ".lock")


def _key(own: store.LockHandle) -> tuple[str, int, str]:
    return (str(own.directory), own.number, own.nonce)


def _snapshot(directory: Path) -> dict[str, tuple]:
    """Every name under ``directory``, observed without following a link or opening anything but a regular file."""
    out = {}
    for path in sorted(directory.rglob("*")):
        info = os.lstat(path)
        name = path.relative_to(directory).as_posix()
        if stat.S_ISLNK(info.st_mode):
            out[name] = ("link", os.readlink(path))
        elif stat.S_ISREG(info.st_mode):
            out[name] = ("file", path.read_bytes())
        elif stat.S_ISDIR(info.st_mode):
            out[name] = ("dir",)
        else:
            out[name] = ("other", stat.S_IFMT(info.st_mode))
    return out


def _without_locks(snapshot: dict[str, tuple]) -> dict[str, tuple]:
    return {name: value for name, value in snapshot.items() if not name.endswith(".lock")}


def _refused(s, reason: str, **kw) -> None:
    """A refusal before the append: no name under the test folder is created, changed or removed (the ledger lock
    included), and the lock handle is not spent."""
    before = _snapshot(s.base)
    with pytest.raises(terms.RehearsalRefusal) as caught:
        _append(s, **kw)
    assert caught.value.reason == reason
    assert _snapshot(s.base) == before
    assert _key(s.own if kw.get("own") is None else kw["own"]) not in anchor._SPENT


def _spy_open(monkeypatch, calls: list, before=None) -> None:
    real = os.open

    def spy(path, flags, *args, **kwargs):
        calls.append((os.fspath(path), flags))
        if before is not None:
            before(os.fspath(path), flags)
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy)


def _rows(s) -> list[dict[str, str]]:
    return budget.read_ledger(s.ledger, budget.MODAL_LEDGER_COLUMNS)


def _generated_row(wave_id: str = WAVE, run_id: str = RUN) -> dict:
    return {"action": "wave_submitted", "wave_id": wave_id, "stage": "rehearsal", "run_id": run_id, "n_fits": 1,
            "gpu": "L40S", "est_hours_per_fit": "0.001", "projected_usd": "0.2000", "client": "generated"}


# ---- the bound row ----

def test_one_bound_row_is_appended_through_one_held_descriptor(tmp_path, monkeypatch):
    s = _setup(tmp_path)
    header = s.ledger.read_bytes()
    for name in LEGACY_IO:
        monkeypatch.setattr(budget, name, _forbidden)
    calls = []
    _spy_open(monkeypatch, calls)
    wave = _wave()
    a = _append(s, wave=wave)
    monkeypatch.undo()
    (flags,) = [f for path, f in calls if path == str(s.ledger)]          # the name is opened exactly once
    assert flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK and flags & os.O_APPEND
    assert flags & os.O_ACCMODE == os.O_RDWR and not flags & (os.O_CREAT | os.O_TRUNC)
    raw = s.ledger.read_bytes()
    predicted = _predicted(wave)
    assert raw[:len(header)] == header and raw[len(header):] == a.row_bytes and raw.count(b"\n") == 2
    (row,) = _rows(s)
    assert {key: row[key] for key in budget.MODAL_LEDGER_COLUMNS if key not in ("utc", "note")} == {
        "action": "wave_submitted", "wave_id": WAVE, "stage": "rehearsal", "run_id": RUN, "n_fits": "1",
        "gpu": "L40S", "est_hours_per_fit": "0.001", "projected_usd": predicted, "actual_usd": "", "volume": "",
        "remote_path": "", "local_path": "", "bytes": "", "sha256": "", "client": CLIENT}
    assert row["note"] == "credits_remaining_usd=50.00"
    assert (a.run_id, a.fit, a.wave_id, a.app_name, a.exact_usd, a.reservation, a.recorded_utc) == (
        RUN, FIT, WAVE, APP_NAME, EXACT, predicted, row["utc"])
    assert Decimal(a.reservation) >= Decimal(terms.ledger_reservation(EXACT)) >= EXACT
    info = os.stat(s.ledger)
    assert (a.device, a.inode, a.size_before, a.size_after) == (info.st_dev, info.st_ino, len(header), len(raw))
    assert a.prefix_sha256 == terms.sha256_hex(header)
    assert a.ledger_row() == authority.LedgerRow(RUN, WAVE, APP_NAME, predicted, row["utc"])
    record = terms.parse_strict(a.evidence_bytes(), limit=terms.RECORD_MAX, canonical=True)
    assert record == a.record()
    assert (record["schema"], record["scope"], record["exact_usd"]) == (
        anchor.ANCHOR_SCHEMA, "GENERATED_LEDGER_ONLY", "0.123457")
    assert record["row_sha256"] == terms.sha256_hex(a.row_bytes)
    assert APP_NAME.encode() not in raw                # the ledger has no App-name column; the go-ahead binds it
    assert not s.paths.fit_dir.exists()                # no journal, J0 or App state
    assert not _ledger_lock(s).exists()
    assert _key(s.own) in anchor._SPENT
    store.require_lock(s.paths, s.own)                 # the fit's lock is kept; releasing it is the caller's


def test_the_ledger_lock_is_held_from_the_first_read_to_the_read_back(tmp_path, monkeypatch):
    s = _setup(tmp_path)
    seen = []
    real_read, real_approve, real_append = anchor._read_held, anchor.approve_rows, anchor._append_held

    def held_read(fd, identity, limit):
        seen.append(("read", _ledger_lock(s).exists()))
        return real_read(fd, identity, limit)

    def approve(*args, **kwargs):
        seen.append(("guard", _ledger_lock(s).exists()))
        return real_approve(*args, **kwargs)

    def append(fd, data):
        seen.append(("write", _ledger_lock(s).exists()))
        return real_append(fd, data)

    monkeypatch.setattr(anchor, "_read_held", held_read)
    monkeypatch.setattr(anchor, "approve_rows", approve)
    monkeypatch.setattr(anchor, "_append_held", append)
    _append(s)
    assert seen == [("read", True), ("guard", True), ("read", True), ("write", True), ("read", True)]
    assert not _ledger_lock(s).exists()


def test_the_held_writer_text_and_guard_are_the_legacy_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "utc_now", lambda: "2026-10-24T12:00:00Z")
    ledger = budget.ensure_ledger(tmp_path / "generated_modal_ledger.csv", budget.MODAL_LEDGER_COLUMNS)
    header = ledger.read_bytes()
    wave = _wave()
    projection = budget.approve_wave(wave, ledger, CLOUD, CREDITS)
    assert projection == budget.approve_rows(wave, [], CLOUD, CREDITS)
    row = budget.submission_row(wave, projection, [], run_id=RUN, client=CLIENT)
    text = budget.format_ledger_rows([row], budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)
    assert text == ("2026-10-24T12:00:00Z,wave_submitted," + WAVE + ",rehearsal," + RUN + ",1,L40S,0.001," + PREDICTED
                    + ",,,,,,," + CLIENT + ",credits_remaining_usd=50.00\n")   # bfe0600's legacy row, as a literal
    budget.record_submission(ledger, wave, projection, run_id=RUN, client=CLIENT)
    assert ledger.read_bytes() == header + text.encode("utf-8")
    rows = budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)
    with pytest.raises(budget.LedgerError):
        budget.submission_row(wave, projection, rows, run_id=RUN)
    other = _wave(wave_id=OTHER_WAVE)
    assert budget.approve_wave(other, ledger, CLOUD, CREDITS) == budget.approve_rows(other, rows, CLOUD, CREDITS)
    with pytest.raises(budget.BudgetExceeded):          # the legacy order: approval before any ledger read
        budget.record_submission(tmp_path / "missing.csv", wave, dataclasses.replace(projection, approved=False),
                                 run_id=RUN)


def _context(a: anchor.Anchor) -> authority.FitContext:
    """The checked fit context built from the anchor's generated evidence, with t0 one minute after the row."""
    t0 = (datetime.datetime.strptime(a.recorded_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.UTC)
          + datetime.timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
    row_raw = a.evidence_bytes()

    def ledger_row(raw: bytes) -> authority.LedgerRow:
        assert raw == row_raw                          # only this generated anchor's evidence is interpreted
        return a.ledger_row()

    raw_terms = fx.terms_raw()
    ev = fx.evidence(rate={"observed_date": t0[:10]})
    return authority.fit_context(run_id=RUN, fit=FIT, t0_utc=t0, weights_length=len(WEIGHTS), cloud_raw=CLOUD_RAW,
                                 terms_raw=raw_terms, terms_sha256=terms.sha256_hex(raw_terms),
                                 go_ahead_raw=ev["go_ahead"], ledger_row_raw=row_raw, source_raw=ev["source"],
                                 rate_raw=ev["rate"], inputs=fx.checked_inputs(fx.Clockwork(), ledger_row=ledger_row))


def test_the_anchor_supplies_a_row_the_checked_fit_context_accepts(tmp_path):
    exact = terms.fit_envelope(FIT, fx.read_terms(), Decimal("0.0007"), weights_length=len(WEIGHTS)).total_usd
    a = _append(_setup(tmp_path), exact=exact)
    context = _context(a)
    assert (context.wave_id, context.app_name, context.envelope.total_usd) == (WAVE, APP_NAME, exact)
    assert context.ledger_recorded_utc == a.recorded_utc


def test_the_fit_context_refuses_an_anchor_below_the_exact_envelope(tmp_path):
    a = _append(_setup(tmp_path), exact=Decimal("0.01"))
    with pytest.raises(terms.RehearsalRefusal) as caught:
        _context(a)
    assert caught.value.reason == "ledger_reservation_short"


# ---- R-1: the capability, and names that are not the regular file observed ----

@pytest.mark.parametrize(("name", "value"), [("O_NOFOLLOW", None), ("O_NOFOLLOW", 0), ("O_NOFOLLOW", True),
                                             ("O_NOFOLLOW", -1), ("O_NONBLOCK", None), ("O_NONBLOCK", 0),
                                             ("O_NONBLOCK", True), ("O_NONBLOCK", -1)])
def test_a_missing_or_unusable_capability_refuses_before_any_open(tmp_path, monkeypatch, name, value):
    s = _setup(tmp_path)
    calls = []
    _spy_open(monkeypatch, calls)
    if value is None:
        monkeypatch.delattr(os, name)
    else:
        monkeypatch.setattr(os, name, value)                   # a shim's zero or a boolean is not a capability
    _refused(s, "ledger_unreadable")
    assert calls == []                                         # not even the fit's lock was read


def test_a_missing_positional_read_refuses_before_any_open(tmp_path, monkeypatch):
    s = _setup(tmp_path)
    calls = []
    _spy_open(monkeypatch, calls)
    monkeypatch.setattr(anchor, "_pread", None)
    _refused(s, "ledger_unreadable")
    assert calls == []


@pytest.mark.parametrize("kind", ["fifo", "link", "directory"])
def test_a_non_regular_name_is_refused_before_it_is_opened(tmp_path, monkeypatch, kind):
    s = _setup(tmp_path)
    real = tmp_path / "generated_real_ledger.csv"
    os.replace(s.ledger, real)
    if kind == "fifo":
        os.mkfifo(s.ledger)                                    # opening it for reading without a writer would block
    elif kind == "link":
        os.symlink(real, s.ledger)
    else:
        s.ledger.mkdir()
    calls = []
    _spy_open(monkeypatch, calls)
    _refused(s, "ledger_unreadable")
    assert str(s.ledger) not in [path for path, _ in calls]


@pytest.mark.parametrize("kind", ["fifo", "link", "file"])
def test_a_name_swapped_after_observation_is_refused_without_blocking_or_writing(tmp_path, monkeypatch, kind):
    s = _setup(tmp_path)
    moved = tmp_path / "generated_moved_ledger.csv"
    swapped = []

    def swap(path, flags):
        if path != str(s.ledger) or swapped:
            return
        assert flags & os.O_NONBLOCK and flags & os.O_NOFOLLOW    # a blocking or link-following open never starts
        os.replace(s.ledger, moved)
        if kind == "fifo":
            os.mkfifo(s.ledger)
        elif kind == "link":
            os.symlink(moved, s.ledger)
        else:
            s.ledger.write_bytes(moved.read_bytes())
        swapped.append(_snapshot(tmp_path))

    _spy_open(monkeypatch, [], before=swap)
    with pytest.raises(terms.RehearsalRefusal) as caught:
        _append(s)
    assert caught.value.reason == "ledger_unreadable" and len(swapped) == 1
    assert _snapshot(tmp_path) == _without_locks(swapped[0])
    assert _key(s.own) not in anchor._SPENT


@pytest.mark.parametrize("raw", [b"utc,action\n", b"\xff\xfe\n", b"", b",".join(c.encode() for c in
                                 budget.MODAL_LEDGER_COLUMNS) + b"\ngenerated,short\n"])
def test_a_ledger_that_is_not_a_modal_ledger_refuses(tmp_path, raw):
    s = _setup(tmp_path)
    s.ledger.write_bytes(raw)
    _refused(s, "ledger_invalid")


def test_a_missing_ledger_is_never_created(tmp_path):
    s = _setup(tmp_path)
    s.ledger.unlink()
    _refused(s, "ledger_unreadable")
    assert not os.path.lexists(s.ledger)


def test_an_oversized_ledger_is_refused_before_any_byte_is_read(tmp_path, monkeypatch):
    s = _setup(tmp_path)
    reads = []
    monkeypatch.setattr(anchor, "LEDGER_READ_MAX", 8)
    monkeypatch.setattr(anchor, "_pread", lambda fd, n, offset: reads.append((offset, n)) or REAL_PREAD(fd, n, offset))
    _refused(s, "ledger_unreadable")
    assert reads == []


# ---- R-3: a fault after the first read and before the append refuses and writes nothing ----

def _fault(kind: str, s, tmp_path: Path) -> None:
    moved = tmp_path / "generated_moved_ledger.csv"
    if kind == "replacement":
        os.replace(s.ledger, moved)
        s.ledger.write_bytes(moved.read_bytes())
    elif kind == "link":
        target = tmp_path / "generated_link_target.csv"
        target.write_bytes(s.ledger.read_bytes())
        os.replace(s.ledger, moved)
        os.symlink(target, s.ledger)
    elif kind == "growth_over_cap":
        with open(s.ledger, "ab") as handle:
            handle.write(b"generated growth beyond the read cap\n" * 4)
    elif kind == "missing_name":
        os.replace(s.ledger, moved)
    else:                                                       # changed_prefix: same file and size, other bytes
        with open(s.ledger, "r+b") as handle:
            handle.write(b"X")


@pytest.mark.parametrize("boundary", ["approve_rows", "submission_row", "format_ledger_rows"])
@pytest.mark.parametrize("kind", ["replacement", "link", "growth_over_cap", "missing_name", "changed_prefix"])
def test_a_fault_before_the_append_refuses_and_writes_nothing(tmp_path, monkeypatch, boundary, kind):
    s = _setup(tmp_path)
    header = s.ledger.read_bytes()
    monkeypatch.setattr(anchor, "LEDGER_READ_MAX", len(header) + 16)
    reads = []
    monkeypatch.setattr(anchor, "_pread", lambda fd, n, offset: reads.append((offset, n)) or REAL_PREAD(fd, n, offset))
    for name in LEGACY_IO:
        monkeypatch.setattr(budget, name, _forbidden)           # the guard and the writer never reopen the name
    after_fault = []
    original = getattr(anchor, boundary)

    def at_boundary(*args, **kwargs):
        _fault(kind, s, tmp_path)
        after_fault.append(_snapshot(tmp_path))
        return original(*args, **kwargs)

    monkeypatch.setattr(anchor, boundary, at_boundary)
    with pytest.raises(terms.RehearsalRefusal) as caught:
        _append(s)
    assert caught.value.reason == "ledger_changed" and len(after_fault) == 1
    assert _snapshot(tmp_path) == _without_locks(after_fault[0])   # no alternate target or recreated name
    assert all(offset + n <= len(header) for offset, n in reads)    # never a byte beyond the first read
    assert _key(s.own) not in anchor._SPENT
    assert os.path.lexists(s.ledger) == (kind != "missing_name")
    store.require_lock(s.paths, s.own)


# ---- other refusals before the append ----

def test_a_row_for_the_wave_refuses(tmp_path):
    s = _setup(tmp_path)
    ORIGINAL_APPEND(s.ledger, [_generated_row()], budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)
    _refused(s, "ledger_row_exists")


def test_a_row_for_another_wave_of_the_fit_in_the_run_refuses(tmp_path):
    s = _setup(tmp_path)
    ORIGINAL_APPEND(s.ledger, [_generated_row(OTHER_WAVE)], budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)
    _refused(s, "ledger_row_exists")


@pytest.mark.parametrize(("go_ahead", "reason"), [
    (store.GoAhead("reh-other", {FIT: (WAVE, APP_NAME)}), "go_ahead_missing"),
    (store.GoAhead(RUN, {}), "go_ahead_missing"),
    ({"run_id": RUN, "waves": {FIT: (WAVE, APP_NAME)}}, "go_ahead_missing"),
    (store.GoAhead(RUN, {FIT: (WAVE, "cxr-reh-20261024T120000Z-resnet50-0a1b2c3d")}), "go_ahead_invalid"),
    (store.GoAhead(RUN, {FIT: ("REH-20261024T120000Z-resnet50", APP_NAME)}), "go_ahead_invalid"),
])
def test_the_go_ahead_must_name_this_run_and_fit(tmp_path, go_ahead, reason):
    _refused(_setup(tmp_path), reason, go_ahead=go_ahead)


@pytest.mark.parametrize("changes", [
    {"wave_id": OTHER_WAVE},
    {"wave_id": WAVE + "-p2"},
    {"n_fits": 2},
    {"n_fits": True},
    {"gpu": "A100"},
    {"cpu_cores": 8.0},
    {"memory_gib": 32.0},
    {"stage": "rehearsal\nsecond line"},
    {"stage": "rehearsal\r"},
    {"stage": ""},
])
def test_the_wave_must_be_the_go_ahead_wave_with_the_app_constants(tmp_path, changes):
    _refused(_setup(tmp_path), "wave_unbound", wave=_wave(**changes))


def test_a_wave_that_is_not_a_wave_spec_refuses(tmp_path):
    _refused(_setup(tmp_path), "wave_unbound", wave=SimpleNamespace(**vars(_wave())))


@pytest.mark.parametrize("credits", [None, 10.0, 0.0])
def test_the_project_guard_must_approve(tmp_path, credits):
    _refused(_setup(tmp_path), "project_guard", credits=credits)


@pytest.mark.parametrize(("exact", "changes"), [
    (EXACT, {"fixed_usd": 0.0}),                                # the projection is below the exact envelope
    (Decimal("0.12345"), {"fixed_usd": 0.12344, "est_hours_per_fit": 1e-9}),   # :.4f would round below it
])
def test_a_stored_string_below_the_exact_amount_refuses_before_the_write(tmp_path, exact, changes):
    wave = _wave(exact, **changes)
    assert Decimal(_predicted(wave)) < exact
    _refused(_setup(tmp_path), "ledger_reservation_short", exact=exact, wave=wave)


@pytest.mark.parametrize("exact", [0.123457, Decimal(0), Decimal("-0.1"), Decimal("NaN"), Decimal("Infinity"),
                                   "0.123457"])
def test_the_exact_amount_must_be_a_positive_decimal(tmp_path, exact):
    _refused(_setup(tmp_path), "money_invalid", exact=exact, wave=_wave())


@pytest.mark.parametrize("client", ["generated\nclient", "generated\rclient", 5])
def test_the_client_label_must_be_one_line(tmp_path, client):
    _refused(_setup(tmp_path), "client_invalid", client=client)


def test_a_forged_or_reconcile_lock_refuses(tmp_path):
    s = _setup(tmp_path)
    _refused(s, "lock_not_held", own=store.LockHandle(s.own.directory, s.own.number, "0" * 32, "rehearse"))
    _refused(s, "lock_not_held", own=store.LockHandle(tmp_path / "elsewhere", s.own.number, s.own.nonce, "rehearse"))
    r = _setup(tmp_path / "reconcile", mode="reconcile")
    _refused(r, "lock_not_held")


def test_an_earlier_unreleased_lock_of_unknown_liveness_refuses(tmp_path):
    earlier = store.acquire_lock(store.fit_paths(tmp_path / "rehearsal", RUN, FIT).locks, "rehearse", process=OTHER)
    record = json.loads((earlier.directory / f"lock_{earlier.number}.json").read_bytes())
    assert store.liveness(record, observer=PROCESS) is None      # another PID namespace: unknown, held as live
    _refused(_setup(tmp_path), "lock_unreleased")


def test_an_earlier_lock_released_at_or_after_L1_refuses(tmp_path):
    earlier = store.acquire_lock(store.fit_paths(tmp_path / "rehearsal", RUN, FIT).locks, "rehearse", process=OTHER)
    store.release_lock(earlier, "at_or_after_L1")
    _refused(_setup(tmp_path), "lock_after_L1")


def test_fit_history_refuses(tmp_path):
    s = _setup(tmp_path)
    s.paths.fit_dir.mkdir(parents=True)
    (s.paths.fit_dir / "generated").write_bytes(b"generated history\n")
    _refused(s, "fit_history")


def test_a_held_ledger_lock_refuses_and_is_left_in_place(tmp_path, monkeypatch):
    s = _setup(tmp_path)
    _ledger_lock(s).write_bytes(b"generated lock of another client\n")
    monkeypatch.setattr(anchor, "ledger_lock", functools.partial(budget.ledger_lock, timeout_s=0))
    _refused(s, "ledger_locked")
    assert _ledger_lock(s).read_bytes() == b"generated lock of another client\n"


def test_a_refusal_before_L1_can_be_released_and_a_new_lock_admitted(tmp_path):
    s = _setup(tmp_path)
    _refused(s, "project_guard", credits=None)
    store.release_lock(s.own, store.REFUSED_BEFORE_L1)
    again = store.acquire_lock(s.paths.locks, "rehearse", process=PROCESS)
    a = _append(s, own=again)
    assert a.wave_id == WAVE and len(_rows(s)) == 1


# ---- from the append on: uncertainty is kept, nothing is undone or retried ----

def _partial_then_error(fd, view):
    REAL_WRITE(fd, bytes(view[:20]))
    raise OSError(errno.EIO, "generated write failure")


def _two_rows(fd, view):
    REAL_WRITE(fd, bytes(view))
    REAL_WRITE(fd, bytes(view))
    return len(view)


def _changed(old: bytes, new: bytes):
    def write(fd, view):
        REAL_WRITE(fd, bytes(view).replace(old, new))
        return len(view)
    return write


def _bad_utc(fd, view):
    REAL_WRITE(fd, re.sub(rb"^([0-9-]{10})T", rb"\1 ", bytes(view)))
    return len(view)


def _raises_before_writing(fd, view):
    raise OSError(errno.EIO, "generated failure before any byte")


def _sync_error(error: OSError):
    def fsync(fd):
        raise error
    return fsync


def _after_fault(kind: str, s, tmp_path: Path):
    """The seam, the injected function and the reason a fresh lock's later attempt is refused with."""
    calls = []

    def short_write(fd, view):
        calls.append(len(view))
        return REAL_WRITE(fd, bytes(view[:20])) if len(calls) == 1 else 0

    def replaced_after_write(fd):
        REAL_FSYNC(fd)
        moved = tmp_path / "generated_moved_ledger.csv"
        os.replace(s.ledger, moved)
        s.ledger.write_bytes(moved.read_bytes())               # the same bytes under the name, in another file

    return {
        "partial_then_error": ("_write", _partial_then_error, "ledger_invalid"),
        "short_write": ("_write", short_write, "ledger_invalid"),
        "sync_failed": ("_fsync", _sync_error(OSError(errno.EIO, "generated fsync failure")), "ledger_row_exists"),
        "sync_unsupported": ("_fsync", _sync_error(OSError(errno.EINVAL, "generated unsupported fsync")),
                             "ledger_row_exists"),
        "replaced_after_write": ("_fsync", replaced_after_write, "ledger_row_exists"),
        "two_rows": ("_write", _two_rows, "ledger_row_exists"),
        "lower_amount": ("_write", _changed(PREDICTED.encode(), b"0.0001"), "ledger_row_exists"),
        "other_wave": ("_write", _changed(WAVE.encode(), OTHER_WAVE.encode()), "ledger_row_exists"),
        "bad_utc": ("_write", _bad_utc, "ledger_row_exists"),
        "other_client": ("_write", _changed(CLIENT.encode(), b"another-client"), "ledger_row_exists"),
        "raises_before_writing": ("_write", _raises_before_writing, "lock_after_L1"),
    }[kind]


@pytest.mark.parametrize("kind", ["partial_then_error", "short_write", "sync_failed", "sync_unsupported",
                                  "replaced_after_write", "two_rows", "lower_amount", "other_wave", "bad_utc",
                                  "other_client", "raises_before_writing"])
def test_a_fault_from_the_append_on_is_uncertain_and_never_undone(tmp_path, monkeypatch, kind):
    s = _setup(tmp_path)
    seam, function, later = _after_fault(kind, s, tmp_path)
    monkeypatch.setattr(anchor, seam, function)
    with pytest.raises(terms.RehearsalRefusal) as caught:
        _append(s)
    assert caught.value.reason == anchor.UNCERTAIN
    monkeypatch.setattr(anchor, seam, REAL_WRITE if seam == "_write" else REAL_FSYNC)
    kept = _snapshot(tmp_path)
    assert not _ledger_lock(s).exists() and not s.paths.fit_dir.exists()
    assert _key(s.own) in anchor._SPENT
    store.require_lock(s.paths, s.own)                 # never released here: the caller releases at_or_after_L1
    with pytest.raises(terms.RehearsalRefusal) as again:
        _append(s)                                     # the same handle is never retried, even with no bytes written
    assert again.value.reason == "l1_spent"
    store.release_lock(s.own, "at_or_after_L1")
    fresh = store.acquire_lock(s.paths.locks, "rehearse", process=PROCESS)
    expected = _snapshot(tmp_path)
    with pytest.raises(terms.RehearsalRefusal) as admitted:
        _append(s, own=fresh)
    assert admitted.value.reason == later
    assert _snapshot(tmp_path) == expected
    assert ({name: value for name, value in expected.items() if not name.startswith("rehearsal")}
            == {name: value for name, value in kept.items() if not name.startswith("rehearsal")})  # nothing restored


def test_a_ledger_lock_that_fails_before_the_append_refuses_unreadable(tmp_path, monkeypatch):
    s = _setup(tmp_path)

    @contextlib.contextmanager
    def failing(path):
        raise OSError(errno.EIO, "generated ledger-lock failure")
        yield path                                     # never reached

    calls = []
    _spy_open(monkeypatch, calls)
    monkeypatch.setattr(anchor, "ledger_lock", failing)
    _refused(s, "ledger_unreadable")
    assert str(s.ledger) not in [path for path, _ in calls]


def test_a_ledger_lock_that_fails_after_the_append_is_uncertain(tmp_path, monkeypatch):
    s = _setup(tmp_path)
    real = budget.ledger_lock

    @contextlib.contextmanager
    def failing_release(path):
        with real(path) as lock:
            yield lock
        raise OSError(errno.EIO, "generated ledger-lock release failure")

    monkeypatch.setattr(anchor, "ledger_lock", failing_release)
    with pytest.raises(terms.RehearsalRefusal) as caught:
        _append(s)
    assert caught.value.reason == anchor.UNCERTAIN
    assert len(_rows(s)) == 1 and not _ledger_lock(s).exists()     # the row stays; nothing is undone
    assert _key(s.own) in anchor._SPENT


def test_a_crash_between_L1_and_J0_leaves_an_orphan_that_admission_refuses(tmp_path):
    s = _setup(tmp_path)
    _append(s)
    kept = s.ledger.read_bytes()
    assert authority.orphan_status(_rows(s), None, run_id=RUN, fit=FIT) == "orphan_reservation"
    with pytest.raises(terms.RehearsalRefusal) as again:
        _append(s)
    assert again.value.reason == "l1_spent"
    store.release_lock(s.own, "at_or_after_L1")
    fresh = store.acquire_lock(s.paths.locks, "rehearse", process=PROCESS)
    with pytest.raises(terms.RehearsalRefusal) as admitted:
        _append(s, own=fresh)
    assert admitted.value.reason == "ledger_row_exists" and s.ledger.read_bytes() == kept
