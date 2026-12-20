"""Durable detached-wave journal (reviews 2325 finding 1 and 1103 finding 1): exclusive reservation, per-fit states,
fault injection at every boundary, the closed-wave handshake under the journal lock, reconciliation that declares a
fit absent only after the reserved app is verified stopped, the two-client budget race and the S04 training-step
qualification gate. Synthetic waves, fake spawn, outcome and Modal CLI outputs, ``tmp_path`` only; no Modal call."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from conftest import require_module

budget = require_module("cxr_audit.cloud.budget")
wj = require_module("cxr_audit.cloud.wave_journal")
fit_spec = require_module("cxr_audit.train.fit_spec")
config = require_module("cxr_audit.config")

RATES = config.load_v4("cloud")["rates_snapshot"]
APP = "ap-" + "Q" * 22                                       # the reserved Modal app of every synthetic wave


def lifecycle(app_id=APP, state="stopped", containers=(), stopped_at="2026-10-19T12:00:00+00:00", info_rc=0,
              containers_rc=0, info_stdout=None):
    """Raw outputs of modal app stop / app info --json / container list --json, as modal 1.6.1 prints them."""

    info = {"description": "cxr-train", "app_id": app_id,
            "lifecycle": {"state": state, "created_at": "2026-10-19T11:00:00+00:00", "created_by": "radiukp",
                          "deployed_at": None, "deployed_by": None, "version": None, "stopped_at": stopped_at,
                          "stopped_by": "radiukp"}, "functions": {}, "servers": {}}
    return {"stop": {"argv": ["modal", "app", "stop", app_id, "--env", "cxr", "--yes"], "returncode": 0,
                     "stdout": "", "stderr": ""},
            "info": {"argv": ["modal", "app", "info", app_id, "--env", "cxr", "--json"], "returncode": info_rc,
                     "stdout": json.dumps(info) if info_stdout is None else info_stdout, "stderr": ""},
            "containers": {"argv": ["modal", "container", "list", "--app-id", app_id, "--env", "cxr", "--json"],
                           "returncode": containers_rc, "stdout": json.dumps(list(containers)), "stderr": ""}}


class Crash(BaseException):
    """Stands in for a power cut or a killed client at an injected point."""


def cloud_cfg(cap=200.0, credits_only=False, timeout_s=7200, retries=3):
    return {"rates_snapshot": copy.deepcopy(RATES),
            "budget": {"cap_usd": cap, "safety_factor": 1.5, "storage_reserve_usd": 5.0, "credits_only": credits_only},
            "modal": {"gpu": "L40S", "timeout_s": timeout_s, "retries": retries}}


def payload(fits=("a", "b", "c"), wave_id="S06-W1-r1", run_id="r1", stage="S06"):
    specs = [{"fit_id": f"S06-{f}", "stage": stage, "run_id": run_id, "planned": i} for i, f in enumerate(fits)]
    return {"schema": wj.WAVE_SCHEMA, "stage": stage, "wave_id": wave_id, "run_id": run_id, "n_specs": len(specs),
            "specs": specs}


def spec_wave(doc, hours=0.5):
    return budget.WaveSpec(wave_id=doc["wave_id"], stage=doc["stage"], n_fits=len(doc["specs"]),
                           est_hours_per_fit=hours, gpu="L40S", cpu_cores=4.0, memory_gib=16.0)


class FakeModal:
    """Remote calls actually made; a call id per spawn; outcomes for collect."""

    def __init__(self, fail_at=None):
        self.calls, self.fail_at = [], fail_at

    def spawn(self, item):
        if self.fail_at is not None and item["fit_id"] == self.fail_at:
            raise ConnectionError("network dropped during spawn")
        self.calls.append(item["fit_id"])
        return f"fc-{len(self.calls):02d}"

    def outcome(self, call_id):
        return "completed", {"fit_id": self.calls[int(call_id[3:]) - 1], "status": "completed"}


@pytest.fixture()
def env(tmp_path):
    ledger = budget.ensure_ledger(tmp_path / "modal_ledger.csv", budget.MODAL_LEDGER_COLUMNS)
    return {"waves_root": tmp_path / "waves", "ledger": ledger, "cloud_cfg": cloud_cfg()}


def submit(env, doc, modal, **kw):
    kw.setdefault("app_id", APP)
    return wj.submit(doc, waves_root=env["waves_root"], ledger=env["ledger"], cloud_cfg=env["cloud_cfg"],
                     wave=spec_wave(doc), credits_remaining_usd=None, spawn=modal.spawn, client="test", **kw)


def collect(env, doc, modal):
    return wj.collect(doc, waves_root=env["waves_root"], outcome=modal.outcome, ledger=env["ledger"], client="test")


def rows(env, action=None):
    found = budget.read_ledger(env["ledger"], budget.MODAL_LEDGER_COLUMNS)
    return [r for r in found if action is None or r["action"] == action]


def test_wave_schema_matches_the_planner():
    assert wj.WAVE_SCHEMA == fit_spec.WAVE_SCHEMA


def test_a_clean_wave_is_reserved_spawned_once_and_collected(env):
    doc, modal = payload(), FakeModal()
    out = submit(env, doc, modal)
    assert out["spawned"] == ["S06-a", "S06-b", "S06-c"] and modal.calls == out["spawned"]
    journal = wj.WaveJournal(env["waves_root"], doc["wave_id"])
    reservation = journal.load_reservation(wj.wave_identity(doc))
    assert reservation["order"] == out["spawned"] and reservation["wave_sha256"] == out["wave_sha256"]
    assert [journal.state(f)["state"] for f in out["spawned"]] == ["spawned"] * 3
    assert [h["state"] for h in journal.state("S06-a")["history"]] == ["pending"]
    with pytest.raises(wj.WaveJournalError, match="already submitted"):
        submit(env, doc, modal)                                   # a second submission is refused
    assert len(modal.calls) == 3 and len(rows(env, "wave_submitted")) == 1
    summary = collect(env, doc, modal)
    assert summary["final"] and summary["counts"] == {"completed": 3} and len(summary["results"]) == 3
    assert len(rows(env, "wave_completed")) == 1
    collect(env, doc, modal)                                      # idempotent: no second completion row
    assert len(rows(env, "wave_completed")) == 1 and len(modal.calls) == 3


def test_duplicate_fit_ids_are_refused_before_anything_is_reserved(env):
    doc = payload(fits=("a", "a"))
    with pytest.raises(wj.WaveJournalError, match="unique"):
        submit(env, doc, FakeModal())
    assert not (env["waves_root"] / doc["wave_id"]).exists() and rows(env) == []


def test_crash_before_the_reservation_leaves_nothing_and_a_retry_succeeds(env, monkeypatch):
    doc, modal = payload(), FakeModal()

    def crash(*_args, **_kw):
        raise Crash
    monkeypatch.setattr(wj, "create_exclusive", crash)
    with pytest.raises(Crash):
        submit(env, doc, modal)
    assert not (env["waves_root"] / doc["wave_id"] / "reservation.json").exists()
    assert rows(env) == [] and modal.calls == []
    assert not (env["ledger"].parent / "modal_ledger.csv.lock").exists()        # the lock is released
    monkeypatch.undo()
    assert submit(env, doc, modal)["spawned"] == ["S06-a", "S06-b", "S06-c"]


def test_crash_after_the_reservation_spawns_nothing_and_cannot_be_resubmitted(env, monkeypatch):
    doc, modal = payload(), FakeModal()

    def crash(*_args, **_kw):
        raise Crash
    monkeypatch.setattr(budget, "record_submission", crash)
    with pytest.raises(Crash):
        submit(env, doc, modal)
    monkeypatch.undo()
    assert (env["waves_root"] / doc["wave_id"] / "reservation.json").is_file()
    assert rows(env) == [] and modal.calls == []
    with pytest.raises(wj.WaveJournalError, match="already submitted"):
        submit(env, doc, modal)
    summary = collect(env, doc, modal)
    assert summary["final"] and summary["unspawned"] == ["S06-a", "S06-b", "S06-c"]
    assert rows(env, "wave_completed") == []                       # never in the ledger, so nothing to complete
    retry = payload(wave_id="S06-W1-r1-retry")                     # closed and unspawned: a new wave may run them
    assert submit(env, retry, modal)["spawned"] == ["S06-a", "S06-b", "S06-c"]


def test_crash_between_spawn_and_record_leaves_an_ambiguous_fit_that_is_never_resubmitted(env, monkeypatch):
    doc, modal = payload(), FakeModal()
    original = wj.WaveJournal.set_state

    def set_state(self, fit_id, state, **fields):
        if fit_id == "S06-b" and state == "spawned":
            raise Crash                                         # the call reached Modal; its id was never written
        return original(self, fit_id, state, **fields)
    monkeypatch.setattr(wj.WaveJournal, "set_state", set_state)
    with pytest.raises(Crash):
        submit(env, doc, modal)
    monkeypatch.undo()
    journal = wj.WaveJournal(env["waves_root"], doc["wave_id"])
    assert modal.calls == ["S06-a", "S06-b"]
    assert journal.state("S06-a")["call_id"] == "fc-01" and journal.state("S06-b")["state"] == "pending"
    assert journal.state("S06-c") is None
    with pytest.raises(wj.WaveJournalError, match="already submitted"):
        submit(env, doc, modal)
    summary = collect(env, doc, modal)
    assert summary["status"] == {"S06-a": "completed", "S06-b": "ambiguous", "S06-c": "unspawned"}
    assert not summary["final"] and rows(env, "wave_completed") == []
    with pytest.raises(wj.WaveJournalError, match="S06-b"):            # the ambiguous fit cannot run again yet
        submit(env, payload(fits=("b",), wave_id="S06-retry-b"), modal)
    assert submit(env, payload(fits=("c",), wave_id="S06-retry-c"), modal)["spawned"] == ["S06-c"]
    with pytest.raises(wj.WaveJournalError, match="started"):
        wj.reconcile(doc, waves_root=env["waves_root"], fit_id="S06-b", absent=True, remote_entries=["fit_record.json"],
                     evidence="modal volume ls cxr-runs r1/S06-b", lifecycle=lifecycle())
    with pytest.raises(wj.WaveJournalError, match="not ambiguous"):
        wj.reconcile(doc, waves_root=env["waves_root"], fit_id="S06-a", call_id="fc-01", evidence="dashboard")
    state = wj.reconcile(doc, waves_root=env["waves_root"], fit_id="S06-b", call_id="fc-02",
                         evidence="call fc-02 in the app's dashboard, input S06-b")
    assert state["state"] == "spawned" and state["call_id"] == "fc-02"
    summary = collect(env, doc, modal)
    assert summary["final"] and summary["status"]["S06-b"] == "completed"
    assert len(rows(env, "wave_completed")) == 1 and modal.calls == ["S06-a", "S06-b", "S06-c"]


def test_an_ambiguous_fit_reconciled_absent_may_run_again_in_a_new_wave(env):
    doc, modal = payload(), FakeModal(fail_at="S06-b")
    with pytest.raises(ConnectionError):
        submit(env, doc, modal)
    with pytest.raises(wj.WaveJournalError, match="collect the wave first"):
        wj.reconcile(doc, waves_root=env["waves_root"], fit_id="S06-b", absent=True, remote_entries=[], evidence="x")
    assert collect(env, doc, modal)["ambiguous"] == ["S06-b"]
    with pytest.raises(wj.WaveJournalError, match="evidence"):
        wj.reconcile(doc, waves_root=env["waves_root"], fit_id="S06-b", absent=True, remote_entries=[], evidence=" ")
    with pytest.raises(wj.WaveJournalError, match="exactly one"):
        wj.reconcile(doc, waves_root=env["waves_root"], fit_id="S06-b", evidence="app stopped")
    wj.reconcile(doc, waves_root=env["waves_root"], fit_id="S06-b", absent=True, remote_entries=[],
                 evidence="app stopped; cxr-runs r1/S06-b does not exist", lifecycle=lifecycle())
    assert collect(env, doc, modal)["final"]
    modal.fail_at = None
    assert submit(env, payload(fits=("b",), wave_id="S06-retry-b"), modal)["spawned"] == ["S06-b"]


def test_a_torn_journal_write_keeps_every_earlier_call_id(env, monkeypatch):
    doc, modal = payload(), FakeModal()
    original = wj._tmp_file

    def torn(path, obj):
        if path.name == "S06-b.json":
            with open(path.with_name(".torn.tmp"), "wb") as handle:
                handle.write(b'{"schema": "cxr_audit.wave_fit')
            raise Crash
        return original(path, obj)
    monkeypatch.setattr(wj, "_tmp_file", torn)
    with pytest.raises(Crash):
        submit(env, doc, modal)
    monkeypatch.undo()
    journal = wj.WaveJournal(env["waves_root"], doc["wave_id"])
    assert modal.calls == ["S06-a"]                                 # pending was not durable, so no spawn happened
    assert journal.state("S06-a")["call_id"] == "fc-01" and journal.state("S06-b") is None
    summary = collect(env, doc, modal)
    assert summary["status"] == {"S06-a": "completed", "S06-b": "unspawned", "S06-c": "unspawned"}


def test_a_wave_closed_by_collect_withdraws_the_late_submitter(env):
    doc = payload()
    journal = wj.WaveJournal(env["waves_root"], doc["wave_id"])
    modal = FakeModal()
    original = modal.spawn

    def spawn_then_collect_closes(item):
        call = original(item)
        journal.close("collect")                                # collect runs while the submitter is still alive
        return call
    modal.spawn = spawn_then_collect_closes
    out = submit(env, doc, modal)
    assert out["spawned"] == ["S06-a"] and out["withdrawn"] == "S06-b" and modal.calls == ["S06-a"]
    summary = collect(env, doc, modal)
    assert summary["final"] and summary["status"] == {"S06-a": "completed", "S06-b": "withdrawn",
                                                       "S06-c": "unspawned"}


def test_collect_binds_the_reserved_wave_and_keeps_unknown_calls_spawned(env):
    doc, modal = payload(), FakeModal()
    submit(env, doc, modal)
    changed = copy.deepcopy(doc)
    changed["specs"][1]["planned"] = 99
    with pytest.raises(wj.WaveJournalError, match="differs from the reserved wave"):
        collect(env, changed, modal)

    def unreachable(call_id):
        raise TimeoutError("client lost the connection")
    summary = wj.collect(doc, waves_root=env["waves_root"], outcome=unreachable, ledger=env["ledger"])
    assert summary["counts"] == {"uncollected": 3} and not summary["final"]
    journal = wj.WaveJournal(env["waves_root"], doc["wave_id"])
    assert journal.state("S06-a")["state"] == "spawned"                       # never marked failed by a client error
    with pytest.raises(wj.WaveJournalError, match="S06-a"):
        submit(env, payload(fits=("a",), wave_id="S06-retry-a"), modal)

    def failed(call_id):
        return "failed", "RuntimeError: non-finite fine-tuning loss"
    summary = wj.collect(doc, waves_root=env["waves_root"], outcome=failed, ledger=env["ledger"])
    assert summary["final"] and summary["counts"] == {"failed": 3}
    assert submit(env, payload(fits=("a",), wave_id="S06-retry-a"), modal)["spawned"] == ["S06-a"]


def test_nothing_is_submitted_without_the_running_app_id(env):
    doc, modal = payload(), FakeModal()
    for app_id in (None, "", "ap-short", "fc-" + "Q" * 22):
        with pytest.raises(wj.WaveJournalError, match="app id"):
            submit(env, doc, modal, app_id=app_id)
    assert not (env["waves_root"] / doc["wave_id"]).exists() and rows(env) == [] and modal.calls == []


class QueuedModal(FakeModal):
    """The probe of review 1103: the remote call is accepted and queued, its reply is lost before a call id is
    recorded, and nothing has reached the runs volume yet. ``stop`` stands for ``modal app stop``."""

    def __init__(self):
        super().__init__()
        self.queued, self.events = [], []

    def spawn(self, item):
        if not self.events:                                  # the first call's reply is lost
            self.queued.append(item["fit_id"])
            self.events.append(f"queued {item['fit_id']}")
            raise ConnectionError("synthetic reply lost; the remote call is queued, no fit directory yet")
        self.events.append(f"spawn {item['fit_id']}")
        return super().spawn(item)

    def stop(self):
        self.events.append("stop")
        self.queued.clear()                                  # queued and in-flight inputs end with the app


def test_a_queued_call_with_a_lost_reply_stays_ambiguous_until_the_app_is_verified_stopped(env):
    doc, modal = payload(fits=("a",)), QueuedModal()
    with pytest.raises(ConnectionError):
        submit(env, doc, modal)
    assert collect(env, doc, modal)["ambiguous"] == ["S06-a"]
    root = env["waves_root"]

    def absent(**kw):
        return wj.reconcile(doc, waves_root=root, fit_id="S06-a", absent=True, remote_entries=[],
                            evidence="runs-volume directory is empty", **kw)
    with pytest.raises(wj.WaveJournalError, match="verified stop"):            # the 1103 probe: refused now
        absent()
    with pytest.raises(wj.WaveJournalError, match="S06-a"):                   # no second paid call meanwhile
        submit(env, payload(fits=("a",), wave_id="S06-retry"), modal)
    foreign = json.loads(lifecycle(app_id="ap-" + "R" * 22)["info"]["stdout"])
    bad = {
        "not 'stopped'": lifecycle(state="ephemeral (detached)"),
        "stopping": lifecycle(state="stopping..."),
        "stop time": lifecycle(stopped_at=None),
        "describes": lifecycle(info_stdout=json.dumps(foreign)),             # right command, another app's record
        "container": lifecycle(containers=[{"container_id": "ta-1", "app_id": APP}]),
        "exit 1": lifecycle(info_rc=1),
        "not JSON": lifecycle(info_stdout="App: cxr-train\nState: stopped\n"),
    }
    missing = lifecycle()
    del missing["containers"]
    bad["exactly the raw outputs"] = missing
    other = lifecycle()
    other["stop"]["argv"][3] = "ap-" + "R" * 22
    bad["another app"] = other
    for message, record in bad.items():
        with pytest.raises(wj.WaveJournalError, match=message):
            absent(lifecycle=record)
    journal = wj.WaveJournal(root, doc["wave_id"])
    assert journal.state("S06-a")["state"] == "pending" and not journal.lifecycle.exists()
    modal.stop()
    state = absent(lifecycle=lifecycle())
    assert state["state"] == "absent_reconciled" and state["absence"]["app_id"] == APP
    (record,) = journal.lifecycle.iterdir()
    assert state["absence"]["record"] == f"lifecycle/{record.name}"
    assert state["absence"]["record_sha256"] == hashlib.sha256(record.read_bytes()).hexdigest()
    kept = json.loads(record.read_text(encoding="utf-8"))
    assert kept["outputs"]["info"]["stdout"] == lifecycle()["info"]["stdout"]
    assert state["absence"]["stdout_sha256"]["info"] == hashlib.sha256(kept["outputs"]["info"]["stdout"].encode()).hexdigest()
    assert submit(env, payload(fits=("a",), wave_id="S06-retry"), modal)["spawned"] == ["S06-a"]
    assert modal.events == ["queued S06-a", "stop", "spawn S06-a"]             # the retry only after the verified stop


def test_absence_waits_until_every_other_fit_of_the_wave_is_collected(env):
    doc, modal = payload(fits=("a", "b")), FakeModal(fail_at="S06-b")
    with pytest.raises(ConnectionError):
        submit(env, doc, modal)

    def unreachable(call_id):
        raise TimeoutError("client lost the connection")
    summary = wj.collect(doc, waves_root=env["waves_root"], outcome=unreachable, ledger=env["ledger"])
    assert summary["status"] == {"S06-a": "uncollected", "S06-b": "ambiguous"}
    with pytest.raises(wj.WaveJournalError, match="still spawned"):          # stopping the app would kill S06-a
        wj.absence_preconditions(doc, waves_root=env["waves_root"], fit_id="S06-b")
    with pytest.raises(wj.WaveJournalError, match="still spawned"):
        wj.reconcile(doc, waves_root=env["waves_root"], fit_id="S06-b", absent=True, remote_entries=[],
                     evidence="x", lifecycle=lifecycle())
    collect(env, doc, modal)
    assert wj.absence_preconditions(doc, waves_root=env["waves_root"], fit_id="S06-b") == APP


def test_collect_waits_for_a_submitter_between_pending_and_spawned(env):
    doc, modal = payload(), FakeModal()
    inside, release, done = threading.Event(), threading.Event(), {}
    original = modal.spawn

    def slow_spawn(item):
        if item["fit_id"] == "S06-b":
            inside.set()
            release.wait(10)                             # the network call in flight, the journal lock held
        return original(item)
    modal.spawn = slow_spawn
    submitter = threading.Thread(target=lambda: done.setdefault("submit", submit(env, doc, modal)))
    submitter.start()
    assert inside.wait(10)
    collector = threading.Thread(target=lambda: done.setdefault("collect", collect(env, doc, modal)))
    collector.start()
    time.sleep(0.3)
    journal = wj.WaveJournal(env["waves_root"], doc["wave_id"])
    assert collector.is_alive() and not journal.is_closed()                  # close waits for the spawn record
    release.set()
    submitter.join(10)
    collector.join(10)
    status = done["collect"]["status"]
    assert status["S06-b"] == "completed" and "ambiguous" not in status.values()
    final_c = journal.state("S06-c")["state"]                                # spawned before the close, or withdrawn
    assert (status["S06-c"], final_c) in (("completed", "completed"), ("unspawned", "withdrawn"))
    spawned = [f for f in doc_fits(doc) if (journal.state(f) or {}).get("call_id")]
    assert spawned == modal.calls                                            # every remote call has its call id


def doc_fits(doc):
    return [s["fit_id"] for s in doc["specs"]]


def test_a_stale_journal_lock_blocks_close_and_reconcile_until_removed_by_hand(env, monkeypatch):
    doc, modal = payload(), FakeModal(fail_at="S06-b")
    with pytest.raises(ConnectionError):
        submit(env, doc, modal)
    lock = env["waves_root"] / doc["wave_id"] / "journal.lock"
    lock.write_text("pid=1 utc=2026-10-19T10:14:39Z\n", encoding="utf-8")   # the client died holding it
    monkeypatch.setattr(wj, "LOCK_TIMEOUT_S", 0.2)
    with pytest.raises(budget.LedgerError, match="held by another client"):
        collect(env, doc, modal)
    assert not wj.WaveJournal(env["waves_root"], doc["wave_id"]).is_closed()
    with pytest.raises(budget.LedgerError, match="held by another client"):
        wj.reconcile(doc, waves_root=env["waves_root"], fit_id="S06-b", call_id="fc-02", evidence="dashboard")
    lock.unlink()                                                            # checked: no submitter is running
    assert collect(env, doc, modal)["ambiguous"] == ["S06-b"]


def test_two_clients_cannot_both_approve_against_the_same_headroom(env, monkeypatch):
    env["cloud_cfg"] = cloud_cfg(cap=15.0)       # one 2-fit wave (guarded $6.80 + $5 reserve) fits, two do not
    original = budget.approve_wave

    def slow(*args, **kwargs):
        projection = original(*args, **kwargs)
        time.sleep(0.3)                          # widen the read-modify-write window
        return projection
    monkeypatch.setattr(budget, "approve_wave", slow)
    barrier, outcomes = threading.Barrier(2), {}

    def client(name, fits):
        doc = payload(fits=fits, wave_id=f"S06-{name}")
        barrier.wait()
        try:
            wj.submit(doc, waves_root=env["waves_root"], ledger=env["ledger"], cloud_cfg=env["cloud_cfg"],
                      wave=spec_wave(doc, hours=1.0), credits_remaining_usd=None, spawn=FakeModal().spawn, app_id=APP)
            outcomes[name] = "submitted"
        except budget.BudgetExceeded:
            outcomes[name] = "refused"
    threads = [threading.Thread(target=client, args=("one", ("a", "b"))),
               threading.Thread(target=client, args=("two", ("c", "d")))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(outcomes.values()) == ["refused", "submitted"]
    assert len(rows(env, "wave_submitted")) == 1


def test_the_ledger_lock_is_exclusive_and_times_out(env):
    with budget.ledger_lock(env["ledger"]) as lock:
        assert lock.is_file()
        with (pytest.raises(budget.LedgerError, match="held by another client"),
              budget.ledger_lock(env["ledger"], timeout_s=0.1)):
            pass
    assert not lock.exists()


# ----------------------------------------------------------------------------- S04 training-step qualification


FINETUNE, MODELS = config.load_v4("finetune"), config.load_v4("models")
DETECTOR = config.load_yaml(config.repo_root() / wj.DETECTOR_CONFIG)
HOURLY = 1.95 + 4 * 0.0473 + 16 * 0.008                     # L40S, 4 cores, 16 GiB at the 14 October snapshot
QDIR = "cloud/qualification/S04-train-qualify-20261020T095958Z"
TOTAL = 47695921152                                         # the L40S device memory reported on 19 October 2026


def _epochs(train_per_image, eval_per_image, checkpoint, first_excess=0.0):
    return [{"epoch": e, "optimizer_steps": 8, "train_images": 256,
             "train_seconds": 256 * train_per_image + (first_excess if e == 1 else 0.0), "eval_images": 64,
             "eval_seconds": 64 * eval_per_image, "checkpoint_seconds": checkpoint, "wall_seconds": 1.0}
            for e in (1, 2, 3)]


def _probes(candidates, peaks):
    """A memory probe per candidate, measured with its optimizer state initialized; ``None`` peaks raised."""

    out = []
    for mb, peak in zip(candidates, peaks, strict=True):
        if peak is None:
            out.append({"microbatch": mb, "images": 100, "fits": False, "error": "OutOfMemoryError: synthetic"})
        else:
            out.append({"microbatch": mb, "images": 100, "fits": peak <= 0.9 * TOTAL, "loss_finite": True,
                        "optimizer_state_initialized": True, "peak_memory_bytes": peak, "total_memory_bytes": TOTAL,
                        "seconds": 1.0})
    return out


def _documents():
    """A synthetic L40S report (ConvNeXt-T 3450 s, ResNet-50 2300 s and the 30-epoch detector 3330 s projected;
    binary-exact seconds) of all four cells and the detector, with their probes, its submission and collection.
    ConvNeXt-T's microbatch 16 exceeds the memory margin, so its qualified microbatch is 8."""

    cnxt, rn50 = _epochs(0.0234375, 0.0078125, 4.796875, first_excess=30.0), _epochs(0.015625, 0.00390625, 3.45703125)
    cnxt_probe = _probes([4, 8, 16], [9_000_000_000, 18_000_000_000, 44_000_000_000])
    rn50_probe = _probes([4, 8, 16], [6_000_000_000, 11_000_000_000, 21_000_000_000])
    cells = {"cnxt_grid": {"backbone": "convnext_tiny", "microbatch": 8, "setup_seconds": 100.0, "epochs": cnxt,
                           "probe": cnxt_probe, "peak_memory_bytes": 19_000_000_000},
             "cnxt_gap": {"backbone": "convnext_tiny", "microbatch": 8, "setup_seconds": 100.0, "epochs": cnxt,
                          "probe": copy.deepcopy(cnxt_probe), "peak_memory_bytes": 19_000_000_000},
             "rn50_grid": {"backbone": "resnet50", "microbatch": 16, "setup_seconds": 100.0, "epochs": rn50,
                           "probe": rn50_probe, "peak_memory_bytes": 22_000_000_000},
             "rn50_gap": {"backbone": "resnet50", "microbatch": 16, "setup_seconds": 100.0,
                          "epochs": copy.deepcopy(rn50), "probe": copy.deepcopy(rn50_probe),
                          "peak_memory_bytes": 22_000_000_000},
             "detector": {"backbone": "detector", "microbatch": 8, "setup_seconds": 120.0,
                          "epochs": _epochs(0.03125, 0.0078125, 3.9140625),
                          "probe": _probes([4, 8], [1_600_000_000, 2_500_000_000]), "peak_memory_bytes": 3_000_000_000}}
    report = {"schema": wj.QUALIFICATION_REPORT_SCHEMA, "passed": True, "failures": [], "ieee_fp32": True,
              "deterministic_algorithms": True, "device": "cuda", "total_memory_bytes": TOTAL,
              "settings": {"memory_fraction": 0.9},
              "configs_sha256": {"finetune": wj.canonical_sha256(FINETUNE), "models": wj.qualification_models_sha256(MODELS),
                                 "detector": wj.canonical_sha256(DETECTOR)},
              "recipe": {"max_epochs": FINETUNE["max_epochs"], "microbatch_candidates": [4, 8, 16],
                         "detector": {"epochs": DETECTOR["training"]["epochs"], "microbatch_candidates": [4, 8]}},
              "microbatch_by_backbone": {"convnext_tiny": 8, "resnet50": 16, "detector": 8}, "cells": cells,
              "numeric_environment": {"gpu_name": "NVIDIA L40S"}, "started_utc": "2026-10-20T10:00:00.000000Z",
              "phases": [{"phase": "probe:cnxt_grid", "utc": "2026-10-20T10:00:05.000000Z"},
                         {"phase": "fit:cnxt_grid", "utc": "2026-10-20T10:03:00.000000Z"}],
              "finished_utc": "2026-10-20T10:08:00.000000Z"}
    submission = {"schema": wj.QUALIFICATION_SUBMISSION_SCHEMA, "state": "spawned", "call_id": "fc-synthetic",
                  "app_id": "ap-" + "S" * 22, "pending_utc": "2026-10-20T09:59:57.700000Z",
                  "client_closed_utc": "2026-10-20T09:59:58.000000Z", "authorization": "synthetic test",
                  "wave_id": QDIR.rsplit("/", 1)[1]}
    collection = {"schema": wj.QUALIFICATION_COLLECTION_SCHEMA, "call_id": "fc-synthetic", "app_id": "ap-" + "C" * 22,
                  "outcome": "completed", "started_utc": "2026-10-20T10:00:10.000000Z",
                  "collected_utc": "2026-10-20T10:08:01.000000Z"}
    return {"report": report, "submission": submission, "collection": collection}


def _qualification(tmp_path, *, edit=None, accept=True, **changes):
    """The producer's record of synthetic evidence; ``edit(docs)`` changes the evidence before the derivation and
    ``changes`` change the record afterwards (``accept``: what the review and the PI add)."""

    docs = _documents()
    if edit is not None:
        edit(docs)
    folder = tmp_path / QDIR
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for role, doc in docs.items():
        paths[role] = folder / f"{role}.json"
        paths[role].write_text(json.dumps(doc), encoding="utf-8")
    measured = wj.training_qualification_measured(docs["report"], docs["submission"], docs["collection"],
                                                  finetune_cfg=FINETUNE, models_cfg=MODELS, detector_cfg=DETECTOR)
    record = wj.training_qualification_record(
        measured=measured, evidence=[wj.qualification_evidence(tmp_path, paths[r], r) for r in paths],
        authorization="synthetic test", cloud_cfg=cloud_cfg(), hourly_usd=HOURLY)
    if accept:
        record.update(status="accepted", review="synthetic review", max_worst_case_fit_usd=20.0)
    for key, value in changes.items():
        if key in record["measured"]:
            record["measured"][key] = value
        else:
            record[key] = value
    path = tmp_path / wj.QUALIFICATION_PATH
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _require(path, tmp_path, cfg=None, stage="S07", finetune=None, detector=None):
    return wj.require_training_qualification(path, cfg or cloud_cfg(), hourly_usd=HOURLY, repo=tmp_path, stage=stage,
                                             finetune_cfg=finetune or FINETUNE, models_cfg=MODELS,
                                             detector_cfg=detector or DETECTOR)


def _set(keys, value):
    def edit(docs):
        target = docs
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    return edit


def test_cross_app_collect_compares_workstation_times_only():
    """Attempt 2 of 20 Oct 2026: the collecting workstation's clock ran 2.2 s behind the container's, so the result was
    stamped before the report's finish. It was still another app's, started after the submitting client closed."""

    def measured(edit):
        docs = _documents()
        edit(docs)
        return wj.training_qualification_measured(docs["report"], docs["submission"], docs["collection"],
                                                  finetune_cfg=FINETUNE, models_cfg=MODELS, detector_cfg=DETECTOR)

    skewed = measured(_set(("collection", "collected_utc"), "2026-10-20T10:07:57.900000Z"))
    assert skewed["cross_app_collect_verified"] is True and skewed["detached_survival_verified"] is True
    for edit in (_set(("collection", "started_utc"), "2026-10-20T09:59:57.000000Z"),    # before the client closed
                 _set(("collection", "collected_utc"), "2026-10-20T10:00:09.000000Z"),  # before the collector started
                 _set(("collection", "outcome"), "failed"),
                 _set(("collection", "app_id"), "ap-" + "S" * 22)):                     # the submitting app
        assert measured(edit)["cross_app_collect_verified"] is False


def test_detached_survival_uses_elapsed_times_on_each_clock():
    """Review 1555 P1: the container's clock runs ``offset`` seconds ahead of the workstation's, the call starts 1 s
    after pending_utc and its work goes on ``survival`` seconds after the client closed. Only the elapsed times on
    each clock decide (the report runs 480 s, with a last phase 1 s before its finish)."""

    start = datetime(2026, 10, 20, 10, 0, tzinfo=UTC)

    def stamp(moment):
        return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def measured(offset, survival, edit=None):
        docs = _documents()
        docs["report"]["phases"].append({"phase": "done", "utc": "2026-10-20T10:07:59.000000Z"})
        began = start - timedelta(seconds=offset)                                   # on the workstation's clock
        closed = began + timedelta(seconds=480 - survival)
        docs["submission"].update(pending_utc=stamp(began - timedelta(seconds=1)), client_closed_utc=stamp(closed))
        docs["collection"].update(started_utc=stamp(closed + timedelta(seconds=1)),
                                  collected_utc=stamp(closed + timedelta(seconds=600)))
        if edit is not None:
            edit(docs)
        return wj.training_qualification_measured(docs["report"], docs["submission"], docs["collection"],
                                                  finetune_cfg=FINETUNE, models_cfg=MODELS, detector_cfg=DETECTOR)

    for offset in (0.0, 600.0, -600.0):
        for survival, verified in ((-10.0, False), (30.0, False), (60.5, False), (61.5, True), (100.0, True)):
            out = measured(offset, survival)
            assert out["detached_survival_verified"] is verified, (offset, survival)
            assert out["cross_app_collect_verified"] is True
    for message, edit in (("pending_utc has no UTC time", _set(("submission", "pending_utc"), None)),
                          ("precedes its pending_utc",
                           _set(("submission", "pending_utc"), "2026-10-20T10:30:00.000000Z")),
                          ("do not lie between", _set(("report", "started_utc"), "2026-10-20T10:00:06.000000Z")),
                          ("do not lie between", _set(("report", "finished_utc"), "2026-10-20T10:07:58.000000Z"))):
        with pytest.raises(wj.WaveJournalError, match=message):
            measured(0.0, 100.0, edit)


def test_the_producer_record_derives_both_backbones_and_waits_for_review(tmp_path):
    with pytest.raises(wj.WaveJournalError, match="missing"):
        _require(tmp_path / wj.QUALIFICATION_PATH, tmp_path)
    produced = json.loads(_qualification(tmp_path, accept=False).read_text(encoding="utf-8"))
    measured = produced["measured"]
    assert measured["fit_wall_seconds_by_backbone"] == {"convnext_tiny": 3450.0, "detector": 3330.0,
                                                        "resnet50": 2300.0}
    assert measured["microbatch_by_backbone"] == {"convnext_tiny": 8, "detector": 8, "resnet50": 16}
    assert measured["fit_wall_seconds_max"] == measured["fit_wall_seconds_by_backbone"]["convnext_tiny"]
    assert measured["proposed_timeout_s"] == 8625 == produced["proposal"]["timeout_s"]          # ceil(2.5 x 3450)
    rows = {"train_rows": 3185, "validation_select_rows": 455}
    assert measured["gpu"] == "L40S" and measured["plan"] == {"classifier": {"max_epochs": 40, **rows},
                                                              "detector": {"max_epochs": 30, **rows}}
    assert produced["proposal"]["worst_case_fit_usd"] == pytest.approx(4 * 8625 / 3600 * HOURLY)
    assert produced["status"] == "measured_pending_review" and produced["review"] is None
    assert produced["max_worst_case_fit_usd"] is None
    with pytest.raises(wj.WaveJournalError, match="status accepted"):                # the producer never accepts
        _require(tmp_path / wj.QUALIFICATION_PATH, tmp_path)
    ok = _require(_qualification(tmp_path), tmp_path)
    assert ok["hours_per_fit"] == pytest.approx(3450 / 3600)
    assert ok["worst_case_fit_usd"] == pytest.approx(4 * 2 * HOURLY)
    for stage in ("S06", "S08", "S09"):
        _require(tmp_path / wj.QUALIFICATION_PATH, tmp_path, stage=stage)
    for timeout, accepted in ((8625, True), (8626, False), (3450, False)):          # ceil(2.5 x longest) is the top
        path = _qualification(tmp_path, max_worst_case_fit_usd=25.0)
        if accepted:
            _require(path, tmp_path, cloud_cfg(timeout_s=timeout))
        else:
            with pytest.raises(wj.WaveJournalError, match="must exceed"):
                _require(path, tmp_path, cloud_cfg(timeout_s=timeout))


def test_fit_waves_are_refused_without_a_complete_training_step_qualification(tmp_path):
    record_changes = {"status": ("draft", "status accepted"), "review": (None, "review"),
                      "authorization": ("", "authorization"), "max_worst_case_fit_usd": (10.0, "approved bound"),
                      "fit_wall_seconds_max": (2000.0, "differ from those derived"),
                      "fit_wall_seconds_by_backbone": ({"convnext_tiny": 3450.0}, "differ from those derived"),
                      "proposed_timeout_s": (9000, "differ from those derived")}
    for key, (value, message) in record_changes.items():
        path = _qualification(tmp_path, **{key: value})
        with pytest.raises(wj.WaveJournalError, match=message):
            _require(path, tmp_path)
    evidence_edits = {
        "measured on": _set(("report", "numeric_environment", "gpu_name"), "NVIDIA A100-SXM4-40GB"),
        "strict_fp32_verified": _set(("report", "ieee_fp32"), False),
        "detached_survival_verified": _set(("submission", "client_closed_utc"), "2026-10-20T10:07:30.000000Z"),
        "cross_app_collect_verified": _set(("collection", "app_id"), "ap-" + "S" * 22)}
    for message, edit in evidence_edits.items():
        path = _qualification(tmp_path, edit=edit)
        with pytest.raises(wj.WaveJournalError, match=message):
            _require(path, tmp_path)
    with pytest.raises(wj.WaveJournalError, match="no training-step qualification rule"):
        _require(_qualification(tmp_path), tmp_path, stage="S05")
    other = copy.deepcopy(FINETUNE)
    other["max_epochs"] = 41
    detector = copy.deepcopy(DETECTOR)
    detector["training"]["epochs"] = 31
    for changed in ({"finetune": other}, {"detector": detector}):                       # qualify again after a change
        with pytest.raises(wj.WaveJournalError, match="other finetune/models/detector configs"):
            _require(_qualification(tmp_path), tmp_path, **changed)
    for cells in (("rn50_gap", "rn50_grid"), ("detector",)):                  # every entry, the detector included
        with pytest.raises(wj.WaveJournalError, match="no cell of backbone"):
            _qualification(tmp_path, edit=lambda docs, cells=cells: [docs["report"]["cells"].pop(c) for c in cells])
    with pytest.raises(wj.WaveJournalError, match="is not 8"):
        _qualification(tmp_path, edit=_set(("report", "microbatch_by_backbone", "detector"), None))
    with pytest.raises(wj.WaveJournalError, match="did not pass"):
        _qualification(tmp_path, edit=_set(("report", "passed"), False))


def test_the_qualification_evidence_is_hashed_complete_and_unambiguous(tmp_path):
    path = _qualification(tmp_path)
    report = tmp_path / QDIR / "report.json"
    original = report.read_text(encoding="utf-8")
    report.write_text(original.replace('"passed": true', '"passed": false'), encoding="utf-8")
    with pytest.raises(wj.WaveJournalError, match="differs from its recorded SHA-256"):
        _require(path, tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    for entry in record["evidence"]:                               # a re-hashed edit is caught by the derivation
        entry["sha256"] = hashlib.sha256((tmp_path / entry["path"]).read_bytes()).hexdigest()
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(wj.WaveJournalError, match="did not pass"):
        _require(path, tmp_path)
    report.write_text(original.replace('"passed": true', '"passed": false, "passed": true'), encoding="utf-8")
    for entry in record["evidence"]:
        entry["sha256"] = hashlib.sha256((tmp_path / entry["path"]).read_bytes()).hexdigest()
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(wj.WaveJournalError, match="duplicate keys"):
        _require(path, tmp_path)
    for evidence in (lambda e: [], lambda e: e[:2], lambda e: [e[0], e[0], e[1]], lambda e: [*e, e[0]]):
        path = _qualification(tmp_path)
        record = json.loads(path.read_text(encoding="utf-8"))
        record["evidence"] = evidence(record["evidence"])
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(wj.WaveJournalError, match="exactly one"):
            _require(path, tmp_path)


def test_the_launcher_runs_the_two_modal_clients():
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts" / "host" / "s04_training_qualification.ps1").read_bytes()
    assert script.isascii()                                      # Windows PowerShell 5.1 reads a BOM-less file as ANSI
    text = script.decode("ascii")
    assert "--detach --env cxr $entry --mode train-qualify --authorization" in text
    assert "--env cxr $entry --mode train-qualify-collect --submission $Submission" in text
    assert "TRAINING_QUALIFICATION_AUTHORIZATIONS" in text and "AuthorizedAttempts" not in text
    assert '$env:PYTHONUTF8 = "1"' in text and '$env:PYTHONIOENCODING = "utf-8"' in text   # redirected Modal output
    assert text.index("PYTHONIOENCODING") < text.index("& uvx")
    source = (root / "src" / "cxr_audit" / "cloud" / "modal_app.py").read_text(encoding="utf-8")
    assert 'mode == "train-qualify"' in source and 'mode == "train-qualify-collect"' in source
    assert 'mode == "train-qualify-reconcile"' in source and "@app.function(**QUALIFY_ARGS)" in source
    submit = source.split("def _train_qualify_submit", 1)[1].split("def _train_qualify_collect", 1)[0]
    assert "wave_journal.submit_training_qualification(" in submit
    assert ".spawn(" not in submit.replace("train_qualify.spawn(s)", "")          # the only spawn goes through it
    wave_mode = source.split('if mode == "wave":', 1)[1].split("outcome = wave_journal.submit(", 1)[0]
    assert "require_qualified_microbatch(payload" in wave_mode and "require_qualified_rows(payload" in wave_mode


def test_only_a_published_production_plan_is_submitted():
    code = {"commit": "a" * 40, "dirty": False, "branch": "main", "source_sha256": "5" * 64}
    doc = payload()
    with pytest.raises(wj.WaveJournalError, match="production plan"):
        wj.require_production_plan(doc)                                     # no planning record
    doc = {**payload(), "code": code, "planning": {"synthetic_overrides": ["code", "heads_frozen"]}}
    for spec in doc["specs"]:
        spec["code"] = dict(code)
    with pytest.raises(wj.WaveJournalError, match="production plan"):
        wj.require_production_plan(doc)
    doc["planning"]["synthetic_overrides"] = []
    wj.require_production_plan(doc)
    for change in ({"commit": "unknown"}, {"commit": None}, {"commit": "A" * 40}, {"commit": "g" * 40},  # request 1300
                   {"dirty": True}, {"dirty": "unknown"}):
        bad = {**doc, "code": {**code, **change}, "specs": [{**s, "code": {**code, **change}} for s in doc["specs"]]}
        with pytest.raises(wj.WaveJournalError, match="clean, known 40-hex commit"):
            wj.require_production_plan(bad)
    missing = {k: v for k, v in code.items() if k != "commit"}
    with pytest.raises(wj.WaveJournalError, match="clean, known 40-hex commit"):
        wj.require_production_plan({**doc, "code": missing, "specs": [{**s, "code": dict(missing)}
                                                                      for s in doc["specs"]]})
    doc["specs"][1]["code"] = {**code, "source_sha256": "6" * 64}
    with pytest.raises(wj.WaveJournalError, match="planned code identity"):
        wj.require_production_plan(doc)


# ----------------------------------------------------------------------------- review 2237: microbatch and memory


@pytest.mark.parametrize("microbatch", [0.5, 3, True, 8, 32], ids=["fractional", "noncandidate", "boolean", "smaller",
                                                                     "larger"])
def test_the_reported_microbatch_is_the_qualifying_integer_candidate_of_its_probes(tmp_path, microbatch):
    with pytest.raises(wj.WaveJournalError, match="is not 16"):
        _require(_qualification(tmp_path, edit=_set(("report", "microbatch_by_backbone", "resnet50"), microbatch)),
                 tmp_path)


def test_the_qualified_microbatch_and_peaks_follow_from_the_evidence(tmp_path):
    ok = _require(_qualification(tmp_path), tmp_path)
    assert ok["microbatch_by_backbone"] == {"convnext_tiny": 8, "detector": 8, "resnet50": 16}
    assert ok["plan"]["classifier"]["train_rows"] == wj.PLANNED_TRAIN_ROWS

    def drop_state(docs):
        del docs["report"]["cells"]["cnxt_gap"]["probe"][1]["optimizer_state_initialized"]

    def reorder(docs):
        docs["report"]["cells"]["rn50_grid"]["probe"].reverse()

    def extra_cell(docs):
        docs["report"]["cells"]["rn50_extra"] = copy.deepcopy(docs["report"]["cells"]["rn50_gap"])

    refused = {
        "convnext_tiny.*is not 8": _set(("report", "microbatch_by_backbone", "convnext_tiny"), 16),   # above the margin
        "optimizer state initialized": drop_state,
        "once, in order": reorder,
        "timed peak": _set(("report", "cells", "rn50_gap", "peak_memory_bytes"), 43_000_000_000),   # > 0.9 x TOTAL
        "timed peak None": _set(("report", "cells", "detector", "peak_memory_bytes"), None),
        "device memory": _set(("report", "total_memory_bytes"), None),
        "memory margin": _set(("report", "settings", "memory_fraction"), 0.95),
        "timed at the qualified microbatch": _set(("report", "cells", "rn50_grid", "microbatch"), 8),
        "other microbatch candidates": _set(("report", "recipe", "detector", "microbatch_candidates"), [4]),
        "exactly the cells": extra_cell,
    }
    for message, edit in refused.items():
        with pytest.raises(wj.WaveJournalError, match=message):
            _qualification(tmp_path, edit=edit)
    with pytest.raises(wj.WaveJournalError, match="exactly the cells"):
        _qualification(tmp_path, edit=lambda docs: docs["report"]["cells"].pop("cnxt_gap"))


# ----------------------------------------------------------------------------- review 2237: evidence containment


@pytest.mark.parametrize("form", ["absolute", "parent_relative", "inner_parent", "backslash", "other_role",
                                  "other_attempt"])
def test_qualification_evidence_outside_its_attempt_is_refused_before_any_byte_is_read(tmp_path, monkeypatch, form):
    """The reviewer's containment probe and its variants: only the placement changes, hash and measurements stay."""

    repo = tmp_path / "repo"
    repo.mkdir()
    record_path = _qualification(repo)
    _require(record_path, repo)                                         # the unchanged record is a valid control
    record = json.loads(record_path.read_text(encoding="utf-8"))
    entry = next(e for e in record["evidence"] if e["role"] == "report")
    original = repo / entry["path"]
    outside = tmp_path / "outside-report.json"
    outside.write_bytes(original.read_bytes())
    other = "cloud/qualification/S04-train-qualify-20261020T100000Z/report.json"
    entry["path"] = {"absolute": str(outside.resolve()), "parent_relative": "../outside-report.json",
                     "inner_parent": f"{QDIR}/../../../../outside-report.json",
                     "backslash": entry["path"].replace("/", "\\"), "other_role": f"{QDIR}/collection.json",
                     "other_attempt": other}[form]
    if form == "other_attempt":
        (repo / other).parent.mkdir(parents=True)
        (repo / other).write_bytes(original.read_bytes())
    record_path.write_text(json.dumps(record), encoding="utf-8")
    original.unlink()

    def opened(*args, **kwargs):
        raise AssertionError("an evidence byte was read before the path was checked")

    monkeypatch.setattr(wj, "file_sha256", opened)
    with pytest.raises(wj.WaveJournalError, match="is not cloud/qualification|different attempts"):
        _require(record_path, repo)


def test_qualification_evidence_through_a_link_is_refused(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    record_path = _qualification(repo)
    folder = repo / QDIR
    elsewhere = tmp_path / "elsewhere"
    folder.rename(elsewhere)
    try:
        os.symlink(elsewhere, folder, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this host cannot create a directory symlink")
    monkeypatch.setattr(wj, "file_sha256", lambda *a: (_ for _ in ()).throw(AssertionError("read through a link")))
    with pytest.raises(wj.WaveJournalError, match="passes through a link"):
        _require(record_path, repo)


# ----------------------------------------------------------------------------- review 2237: binding to the wave


QUALIFIED_MB = {"convnext_tiny": 8, "resnet50": 16, "detector": 8}


def _wave_specs(*specs, stage="S06"):
    return {"schema": wj.WAVE_SCHEMA, "stage": stage, "wave_id": f"{stage}-W-r1", "run_id": "r1",
            "specs": [{"fit_id": f"{stage}-{i}", "stage": stage, "run_id": "r1", **spec}
                      for i, spec in enumerate(specs)]}


def test_waves_run_only_at_the_qualified_microbatch_of_their_role():
    wj.require_qualified_microbatch(_wave_specs({"backbone": "resnet50", "microbatch": 16},
                                                {"backbone": "convnext_tiny", "microbatch": 8}), QUALIFIED_MB)
    for spec in ({"backbone": "resnet50", "microbatch": 8}, {"backbone": "resnet50", "microbatch": 32},
                 {"backbone": "resnet50", "microbatch": 16.0}, {"backbone": "convnext_tiny", "microbatch": True},
                 {"backbone": "vit", "microbatch": 8}):
        with pytest.raises(wj.WaveJournalError, match="qualified microbatch"):
            wj.require_qualified_microbatch(_wave_specs(spec), QUALIFIED_MB)
    detector = {"schema": wj.DETECTOR_SPEC_SCHEMA, "model": "frcnn_r50_fpn", "backbone": "resnet50"}
    wj.require_qualified_microbatch(_wave_specs({**detector, "microbatch": 8}, stage="S09"), QUALIFIED_MB)
    with pytest.raises(wj.WaveJournalError, match="qualified microbatch 8 of 'detector'"):
        # the detector's ResNet-50 trunk never borrows the classifier's resnet50 microbatch
        wj.require_qualified_microbatch(_wave_specs({**detector, "microbatch": 16}, stage="S09"), QUALIFIED_MB)
    for spec, stage in (({"backbone": "resnet50", "microbatch": 8}, "S09"), ({**detector, "microbatch": 8}, "S06")):
        with pytest.raises(wj.WaveJournalError, match="detector spec"):
            wj.require_qualified_microbatch(_wave_specs(spec, stage=stage), QUALIFIED_MB)


def test_waves_stay_within_the_qualified_rows():
    plan = wj.training_qualification_plan(FINETUNE, DETECTOR)
    doc = _wave_specs({"backbone": "resnet50", "microbatch": 16})
    with pytest.raises(wj.WaveJournalError, match="no accepted row counts"):
        wj.require_qualified_rows(doc, plan)
    for rows in ({"train_rows": 3185, "validation_select_rows": 455},
                 {"train_rows": 3000, "validation_select_rows": 1}):
        wj.require_qualified_rows({**doc, "planning": {"rows": rows}}, plan)
    for rows, message in (({"train_rows": 3186, "validation_select_rows": 455}, "exceed"),
                          ({"train_rows": 3185, "validation_select_rows": 456}, "exceed"),
                          ({"train_rows": 0, "validation_select_rows": 455}, "no accepted row counts"),
                          ({"train_rows": True, "validation_select_rows": 455}, "no accepted row counts"),
                          ({"train_rows": 3185.0, "validation_select_rows": 455}, "no accepted row counts")):
        with pytest.raises(wj.WaveJournalError, match=message):
            wj.require_qualified_rows({**doc, "planning": {"rows": rows}}, plan)


# ----------------------------------------------------------------------------- review 2237: attempts and envelope


AUTH = "synthetic test citing 20261019-2312 and 20261020-1025"


class FakeQualify:
    """Spawn calls actually made; ``fail`` raises once on the next spawn (a reply lost in transport)."""

    def __init__(self):
        self.calls, self.fail, self.gate = [], False, None

    def spawn(self, settings):
        if self.gate is not None:
            self.gate.wait(10)
        if self.fail:
            self.fail = False
            self.calls.append("lost")
            raise ConnectionError("synthetic transport interruption: remote acceptance unknown")
        self.calls.append(dict(settings))
        return f"fc-q{len(self.calls):02d}"


def _qwave(stamp, hours=None):
    return budget.WaveSpec(wave_id=f"S04-train-qualify-{stamp}", stage="S04", n_fits=1,
                           est_hours_per_fit=wj.TRAINING_QUALIFICATION_EST_HOURS if hours is None else hours,
                           gpu="L40S", cpu_cores=4.0, memory_gib=16.0)


def _qsubmit(repo, ledger, fake, stamp, **kw):
    options = {"credits_remaining_usd": None, "authorization": AUTH, "app_id": APP, "client": "test", "pid": 1,
               "settings": {"synthetic": True}, **kw}
    return wj.submit_training_qualification(repo, ledger=ledger, cloud_cfg=cloud_cfg(), wave=_qwave(stamp),
                                            spawn=fake.spawn, **options)


@pytest.fixture()
def qenv(tmp_path):
    ledger = budget.ensure_ledger(tmp_path / "cloud" / "modal_ledger.csv", budget.MODAL_LEDGER_COLUMNS)
    return tmp_path, ledger


def _finalize(repo, wave_id, note="synthetic collection finalized"):
    """The ``wave_completed`` row a collection writes last (review 1125 item 1)."""

    ledger = repo / "cloud" / "modal_ledger.csv"
    with budget.ledger_lock(ledger):
        budget.append_ledger(ledger, [{"action": "wave_completed", "wave_id": wave_id, "stage": "S04", "note": note}],
                             budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)


def _collected(repo, out, outcome="completed"):
    """A finished collection: its collection.json and then its finalizing ledger row."""

    folder = Path(out["submission"]).parent
    (folder / "collection.json").write_text(json.dumps({"schema": wj.QUALIFICATION_COLLECTION_SCHEMA,
                                                        "call_id": out["call_id"], "outcome": outcome}),
                                            encoding="utf-8")
    _finalize(repo, folder.name)


def test_one_qualification_attempt_is_bounded_reserved_and_spawned_once(qenv):
    repo, ledger = qenv
    assert wj.TRAINING_QUALIFICATION_TIMEOUT_S == 1800 and wj.TRAINING_QUALIFICATION_RETRIES == 0
    assert wj.TRAINING_QUALIFICATION_EST_HOURS == 0.5
    fake = FakeQualify()
    out = _qsubmit(repo, ledger, fake, "20261020T090000Z")
    doc = json.loads(Path(out["submission"]).read_text(encoding="utf-8"))
    assert doc["state"] == "spawned" and doc["call_id"] == "fc-q01" and doc["client_closed_utc"]
    assert doc["envelope"] == {"timeout_s": 1800, "retries": 0, "hourly_usd": pytest.approx(HOURLY),
                               "worst_case_usd": pytest.approx(0.5 * HOURLY)}                  # USD 1.1336
    submitted = rows({"ledger": ledger}, "wave_submitted")
    assert len(submitted) == 1 and float(submitted[0]["projected_usd"]) == pytest.approx(0.5 * HOURLY, abs=1e-4)
    with pytest.raises(wj.WaveJournalError, match="not closed.*not collected"):
        _qsubmit(repo, ledger, fake, "20261020T090100Z")                        # spawned, uncollected: collect it
    _collected(repo, out, "failed")
    _qsubmit(repo, ledger, fake, "20261020T090200Z")                            # a collected attempt is closed
    assert len(fake.calls) == 2


def test_an_ambiguous_attempt_blocks_a_fresh_paid_attempt_until_verified_absent(qenv):
    """Review 2237 item 1 (the reviewer's boundary probe): a spawn whose reply was lost leaves the attempt pending;
    no later attempt is submitted until it is reconciled against the stopped app's records."""

    repo, ledger = qenv
    fake = FakeQualify()
    fake.fail = True
    with pytest.raises(ConnectionError, match="transport interruption"):
        _qsubmit(repo, ledger, fake, "20261020T090000Z")
    submission = repo / "cloud/qualification/S04-train-qualify-20261020T090000Z/submission.json"
    assert json.loads(submission.read_text(encoding="utf-8"))["state"] == "pending"
    with pytest.raises(wj.WaveJournalError, match="pending: its spawn may have reached Modal"):
        _qsubmit(repo, ledger, fake, "20261020T090100Z")
    assert fake.calls == ["lost"] and len(rows({"ledger": ledger}, "wave_submitted")) == 1
    assert not (repo / "cloud/qualification/S04-train-qualify-20261020T090100Z").exists()
    with pytest.raises(wj.WaveJournalError, match="verified stop"):
        wj.reconcile_training_qualification(repo, submission, evidence="checked", absent=True)
    for bad in (lifecycle(state="running"), lifecycle(containers=[{"id": "ta-1"}]), lifecycle(app_id="ap-" + "Z" * 22)):
        with pytest.raises(wj.WaveJournalError):
            wj.reconcile_training_qualification(repo, submission, evidence="checked", absent=True, lifecycle=bad)
    doc = wj.reconcile_training_qualification(repo, submission, evidence="app list and dashboard checked",
                                              absent=True, lifecycle=lifecycle(), ledger=ledger, client="test")
    assert doc["state"] == "absent_reconciled" and doc["facts"]["n_containers"] == 0
    assert [r["wave_id"] for r in rows({"ledger": ledger}, "wave_completed")] == ["S04-train-qualify-20261020T090000Z"]
    out = _qsubmit(repo, ledger, fake, "20261020T090200Z")                      # now a new attempt may be made
    assert out["call_id"] == "fc-q02"


def test_a_found_call_reattaches_an_ambiguous_attempt(qenv):
    repo, ledger = qenv
    fake = FakeQualify()
    fake.fail = True
    with pytest.raises(ConnectionError):
        _qsubmit(repo, ledger, fake, "20261020T090000Z")
    submission = repo / "cloud/qualification/S04-train-qualify-20261020T090000Z/submission.json"
    with pytest.raises(wj.WaveJournalError, match="exactly one"):
        wj.reconcile_training_qualification(repo, submission, evidence="checked")
    doc = wj.reconcile_training_qualification(repo, submission, evidence="call found in the app", call_id="fc-found")
    assert doc["state"] == "spawned" and doc["call_id"] == "fc-found" and doc["client_closed_utc"]
    assert [h["state"] for h in doc["history"]] == ["pending"]
    with pytest.raises(wj.WaveJournalError, match="not collected"):
        _qsubmit(repo, ledger, fake, "20261020T090100Z")
    with pytest.raises(wj.WaveJournalError, match="not ambiguous"):
        wj.reconcile_training_qualification(repo, submission, evidence="again", call_id="fc-other")
    for outside in (repo / "elsewhere" / "submission.json",
                    repo / "cloud/qualification/S04-train-qualify-x/submission.json"):
        with pytest.raises(wj.WaveJournalError, match="is not the submission.json"):
            wj.qualification_submission(repo, outside)


def test_concurrent_qualification_submitters_are_serialized(qenv):
    repo, ledger = qenv
    first, second = FakeQualify(), FakeQualify()
    first.gate = threading.Event()
    done = {}
    thread = threading.Thread(target=lambda: done.update(out=_qsubmit(repo, ledger, first, "20261020T090000Z")))
    thread.start()
    deadline = time.monotonic() + 10
    while not (repo / "cloud/qualification/S04-train-qualify-20261020T090000Z/submission.json").exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    with pytest.raises(budget.LedgerError, match="held by another client"):
        _qsubmit(repo, ledger, second, "20261020T090001Z", lock_timeout_s=0.2)    # the first is inside its spawn
    first.gate.set()
    thread.join(10)
    assert done["out"]["call_id"] == "fc-q01" and second.calls == []
    with pytest.raises(wj.WaveJournalError, match="not collected"):
        _qsubmit(repo, ledger, second, "20261020T090002Z")
    assert second.calls == [] and len(rows({"ledger": ledger}, "wave_submitted")) == 1


def test_a_qualification_attempt_needs_its_authorization_app_and_whole_envelope(qenv):
    repo, ledger = qenv
    fake = FakeQualify()
    for changes, message in (({"authorization": " "}, "authorization"), ({"app_id": None}, "app id"),
                             ({"authorization": "synthetic, no request cited"}, "cite it"),
                             ({"wave": _qwave("20261020T090000Z", hours=0.25)}, "whole envelope"),
                             ({"wave": budget.WaveSpec(wave_id="S04-train-qualify-synthetic", stage="S04", n_fits=1,
                                                       est_hours_per_fit=0.5, gpu="L40S", cpu_cores=4.0,
                                                       memory_gib=16.0)}, "whole envelope")):
        wave = changes.pop("wave", _qwave("20261020T090000Z"))
        options = {"credits_remaining_usd": None, "authorization": AUTH, "app_id": APP, "client": "test", "pid": 1,
                   "settings": {}, **changes}
        with pytest.raises(wj.WaveJournalError, match=message):
            wj.submit_training_qualification(repo, ledger=ledger, cloud_cfg=cloud_cfg(), wave=wave, spawn=fake.spawn,
                                             **options)
    (repo / wj.QUALIFICATION_PATH).parent.mkdir(parents=True, exist_ok=True)
    (repo / wj.QUALIFICATION_PATH).write_text("{}", encoding="utf-8")
    with pytest.raises(wj.WaveJournalError, match="already recorded"):
        _qsubmit(repo, ledger, fake, "20261020T090000Z")
    assert fake.calls == [] and rows({"ledger": ledger}) == []


def test_the_recorded_pi_authorizations_bound_the_attempts_and_their_dollars(qenv):
    """The PI's note of 20 October 2026 (request 20261020-1025): after the first, failed wave (request 20261019-2312),
    at most two more attempts, USD 5 in total for those two. Attempts are counted from the ledger and the folders,
    whatever their outcome; the cap holds each earlier attempt's actual cost once reconciled (else its projected
    worst case) plus this attempt's guard reservation; a fourth attempt has no authorization."""

    assert wj.TRAINING_QUALIFICATION_AUTHORIZATIONS == (("20261019-2312", 1, None), ("20261020-1025", 2, 5.0))
    repo, ledger = qenv
    fake = FakeQualify()
    first = _qsubmit(repo, ledger, fake, "20261019T200757Z", authorization="PI 2026-10-19, request 20261019-2312")
    assert first["authorized"]["request"] == "20261019-2312" and first["authorized"]["remaining_attempts"] == 0
    _collected(repo, first)
    with pytest.raises(wj.WaveJournalError, match="covered by the PI authorization of request 20261020-1025"):
        _qsubmit(repo, ledger, fake, "20261020T090000Z", authorization="PI 2026-10-19, request 20261019-2312")
    note = "PI 2026-10-20 two more runs, USD 5, request 20261020-1025"
    second = _qsubmit(repo, ledger, fake, "20261020T090000Z", authorization=note)
    guarded = 1.5 * 0.5 * HOURLY                                             # USD 1.7004 reserved by the guard
    assert second["authorized"] == {"request": "20261020-1025", "attempt": 2, "attempt_under_request": 1,
                                    "attempts_under_request": 2, "remaining_attempts": 1, "cap_usd": 5.0,
                                    "committed_usd": 0.0, "reservation_usd": pytest.approx(guarded, abs=1e-4),
                                    "remaining_usd": pytest.approx(5.0 - guarded, abs=1e-4)}
    note_row = rows({"ledger": ledger}, "wave_submitted")[-1]["note"]
    assert "PI authorization 20261020-1025: attempt 1 of 2, 1 left" in note_row
    _collected(repo, second)
    with budget.ledger_lock(ledger):                                         # its reconciled actual cost: USD 3.40
        budget.append_ledger(ledger, [{"action": "wave_reconciled", "wave_id": "S04-train-qualify-20261020T090000Z",
                                       "actual_usd": "3.4000", "note": "synthetic usage report"}],
                             budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)
    with pytest.raises(wj.WaveJournalError, match=r"allows \$5.0 in total.*hold \$3.4000.*reserves \$1.700"):
        _qsubmit(repo, ledger, fake, "20261020T090100Z", authorization=note)    # 3.40 + 1.70 > 5: over the cap
    assert len(fake.calls) == 2 and not (repo / "cloud/qualification/S04-train-qualify-20261020T090100Z").exists()
    with budget.ledger_lock(ledger):                                         # a lower reconciled cost leaves room
        budget.append_ledger(ledger, [{"action": "wave_reconciled", "wave_id": "S04-train-qualify-20261020T090000Z",
                                       "actual_usd": "1.0000", "note": "synthetic corrected usage report"}],
                             budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)
    third = _qsubmit(repo, ledger, fake, "20261020T090200Z", authorization=note)
    assert third["authorized"]["attempt"] == 3 and third["authorized"]["remaining_attempts"] == 0
    assert third["authorized"]["committed_usd"] == pytest.approx(1.0)
    _collected(repo, third)
    with pytest.raises(wj.WaveJournalError, match="cover 3 attempts"):
        _qsubmit(repo, ledger, fake, "20261020T090300Z", authorization=note)    # a fourth attempt: no authorization
    assert len(fake.calls) == 3 and len(rows({"ledger": ledger}, "wave_submitted")) == 3


def test_an_attempt_folder_without_its_ledger_row_still_counts(qenv):
    repo, ledger = qenv
    folder = repo / "cloud/qualification/S04-train-qualify-20261019T200757Z"
    folder.mkdir(parents=True)
    (folder / "submission.json").write_text(json.dumps({                     # a crash after the folder, before the row
        "schema": wj.QUALIFICATION_SUBMISSION_SCHEMA, "wave_id": folder.name, "state": "spawned", "call_id": "fc-x",
        "client_closed_utc": "2026-10-19T20:08:00Z", "projection": {"projected_usd": 1.1336}}), encoding="utf-8")
    (folder / "collection.json").write_text(json.dumps({"call_id": "fc-x", "outcome": "completed"}), encoding="utf-8")
    with pytest.raises(wj.WaveJournalError, match="not finalized"):              # collected, its row never written
        _qsubmit(repo, ledger, FakeQualify(), "20261020T085900Z")
    _finalize(repo, folder.name)
    out = _qsubmit(repo, ledger, FakeQualify(), "20261020T090000Z")
    assert out["authorized"]["attempt"] == 2 and out["authorized"]["request"] == "20261020-1025"


# ----------------------------------------------------------------------------- review 1125: collection and containment


COLLECTOR_APP = "ap-" + "C" * 22


def _spawned(repo, ledger, stamp="20261020T095958Z"):
    """A spawned, closed attempt whose close precedes the synthetic report (as in :func:`_documents`)."""

    out = _qsubmit(repo, ledger, FakeQualify(), stamp)
    path = Path(out["submission"])
    sub = json.loads(path.read_text(encoding="utf-8"))
    sub.update(pending_utc="2026-10-20T09:59:57.700000Z", client_closed_utc="2026-10-20T09:59:58.000000Z")
    path.write_text(json.dumps(sub), encoding="utf-8")
    return path


def _collect(repo, ledger, submission, outcome=None, **kw):
    report = _documents()["report"]
    stamps = iter(["2026-10-20T10:08:10.000000Z", "2026-10-20T10:08:11.000000Z"] * 4)
    options = {"outcome": outcome or (lambda cid: ("completed", copy.deepcopy(report))), "ledger": ledger,
               "cloud_cfg": cloud_cfg(), "hourly_usd": HOURLY, "app_id": COLLECTOR_APP, "client": "collector",
               "pid": 2, "now": lambda: next(stamps), "finetune_cfg": FINETUNE, "models_cfg": MODELS,
               "detector_cfg": DETECTOR, **kw}
    return wj.collect_training_qualification(repo, submission, **options)


def _never(cid):
    raise AssertionError("a second outcome lookup was made")


def test_a_collection_is_published_once_and_closes_its_attempt_only_when_finalized(qenv):
    repo, ledger = qenv
    path = _spawned(repo, ledger)
    out = _collect(repo, ledger, path)
    assert out["established"] and not out["resumed"] and (repo / wj.QUALIFICATION_PATH).is_file()
    assert [r["wave_id"] for r in rows({"ledger": ledger}, "wave_completed")] == [path.parent.name]
    record = json.loads((repo / wj.QUALIFICATION_PATH).read_text(encoding="utf-8"))
    assert record == json.loads((path.parent / "record.json").read_text(encoding="utf-8"))
    for entry in record["evidence"]:
        assert hashlib.sha256((repo / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    with pytest.raises(wj.WaveJournalError, match="already collected"):           # finalized: nothing is rewritten
        _collect(repo, ledger, path, outcome=_never)
    with pytest.raises(wj.WaveJournalError, match="already recorded"):
        _qsubmit(repo, ledger, FakeQualify(), "20261020T110000Z")


def test_a_submit_during_a_collection_waits_for_its_finalization(qenv, monkeypatch):
    """Review 1125 item 1: a submitter racing a collection never sees it closed before its record and ledger row."""

    repo, ledger = qenv
    path = _spawned(repo, ledger)
    calls, seen = FakeQualify(), []
    real_record = wj.training_qualification_record

    def interleave(**kwargs):                                   # collection.json is durable; no record yet
        seen.append((path.parent / "collection.json").exists())
        with pytest.raises(budget.LedgerError, match="held by another client"):
            _qsubmit(repo, ledger, calls, "20261020T100000Z", lock_timeout_s=0.2)
        return real_record(**kwargs)

    monkeypatch.setattr(wj, "training_qualification_record", interleave)
    assert _collect(repo, ledger, path)["established"]
    assert seen == [True] and calls.calls == []
    with pytest.raises(wj.WaveJournalError, match="already recorded"):
        _qsubmit(repo, ledger, calls, "20261020T100100Z")
    assert calls.calls == []


def test_concurrent_collectors_never_overwrite_published_evidence(qenv):
    """Review 1125 item 2: the second collector passed its early checks, then finds the attempt finalized."""

    repo, ledger = qenv
    path = _spawned(repo, ledger)
    report = _documents()["report"]
    checked, release, errors = threading.Event(), threading.Event(), []

    def paused(cid):
        checked.set()
        assert release.wait(10)
        return "completed", copy.deepcopy(report)

    def second():
        try:
            _collect(repo, ledger, path, outcome=paused, app_id="ap-" + "D" * 22)
        except BaseException as exc:  # noqa: BLE001 -- recorded for the assertion below
            errors.append(f"{type(exc).__name__}: {exc}")

    thread = threading.Thread(target=second, daemon=True)
    thread.start()
    assert checked.wait(10)
    try:
        _collect(repo, ledger, path)
        record = json.loads((repo / wj.QUALIFICATION_PATH).read_text(encoding="utf-8"))
    finally:
        release.set()
        thread.join(10)
    digest = next(e["sha256"] for e in record["evidence"] if e["role"] == "collection")
    assert hashlib.sha256((path.parent / "collection.json").read_bytes()).hexdigest() == digest
    assert len(errors) == 1 and "already collected" in errors[0]
    assert len(rows({"ledger": ledger}, "wave_completed")) == 1


@pytest.mark.parametrize("crash_at", ["record", "canonical", "row"])
def test_an_interrupted_collection_stays_open_and_resumes_from_its_kept_bytes(qenv, monkeypatch, crash_at):
    repo, ledger = qenv
    path = _spawned(repo, ledger)
    real = {"record": wj.training_qualification_record, "canonical": wj._publish, "row": wj._completed_row}

    def crash(*args, **kwargs):
        if crash_at == "canonical" and not str(args[0]).endswith("training_step_qualification.json"):
            return real["canonical"](*args, **kwargs)
        raise Crash(crash_at)

    monkeypatch.setattr(wj, {"record": "training_qualification_record", "canonical": "_publish",
                             "row": "_completed_row"}[crash_at], crash)
    with pytest.raises(Crash):
        _collect(repo, ledger, path)
    monkeypatch.undo()
    kept = {n: (path.parent / n).read_bytes() for n in ("report.json", "collection.json")}
    fake = FakeQualify()
    with pytest.raises(wj.WaveJournalError, match="already recorded" if crash_at == "row" else "not finalized"):
        _qsubmit(repo, ledger, fake, "20261020T100000Z")                        # open: no fresh paid attempt
    assert fake.calls == []
    out = _collect(repo, ledger, path, outcome=_never, app_id="ap-" + "E" * 22)
    assert out["established"] and out["resumed"]
    assert {n: (path.parent / n).read_bytes() for n in kept} == kept             # the kept evidence, unchanged
    record = json.loads((repo / wj.QUALIFICATION_PATH).read_text(encoding="utf-8"))
    for entry in record["evidence"]:
        assert hashlib.sha256((repo / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    assert len(rows({"ledger": ledger}, "wave_completed")) == 1


def test_a_kept_record_that_differs_is_never_replaced(qenv, monkeypatch):
    repo, ledger = qenv
    path = _spawned(repo, ledger)
    monkeypatch.setattr(wj, "_completed_row", lambda *a, **k: (_ for _ in ()).throw(Crash("row")))
    with pytest.raises(Crash):
        _collect(repo, ledger, path)
    monkeypatch.undo()
    record = path.parent / "record.json"
    doc = json.loads(record.read_text(encoding="utf-8"))
    doc["authorization"] = "edited after the crash"
    record.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(wj.WaveJournalError, match="other content"):
        _collect(repo, ledger, path, outcome=_never)
    assert json.loads(record.read_text(encoding="utf-8"))["authorization"] == "edited after the crash"
    assert rows({"ledger": ledger}, "wave_completed") == []


def test_failed_and_unestablished_collections_are_finalized_and_keep_their_evidence(qenv):
    repo, ledger = qenv
    path = _spawned(repo, ledger)
    out = _collect(repo, ledger, path, outcome=lambda cid: ("failed", "FunctionTimeoutError: synthetic"))
    assert out["outcome"] == "failed" and out["error"].startswith("FunctionTimeoutError")
    assert json.loads((path.parent / "collection.json").read_text(encoding="utf-8"))["outcome"] == "failed"
    assert not (path.parent / "report.json").exists() and not (repo / wj.QUALIFICATION_PATH).exists()
    second = _spawned(repo, ledger, "20261020T100500Z")                         # the failed attempt is closed
    bad = _documents()["report"]
    bad["passed"] = False
    out = _collect(repo, ledger, second, outcome=lambda cid: ("completed", copy.deepcopy(bad)))
    assert out["measured"] is None and "did not pass" in out["error"]
    assert (second.parent / "report.json").is_file() and not (second.parent / "record.json").exists()
    assert [r["note"] for r in rows({"ledger": ledger}, "wave_completed")] == [
        "training-step qualification failed remotely", "training-step qualification not established"]
    assert wj.open_qualification_attempts(repo, ledger) == []


def test_the_canonical_record_through_a_link_is_refused_before_it_is_read(tmp_path, monkeypatch):
    """Review 1125 item 3 (record case)."""

    repo = tmp_path / "repo"
    repo.mkdir()
    record = _qualification(repo)
    _require(record, repo)                                                       # the contained control
    outside = tmp_path / "outside-record.json"
    record.rename(outside)
    try:
        record.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("this host cannot create a symlink")
    reads = []
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: reads.append(str(self)) or real(self, *a, **k))
    with pytest.raises(wj.WaveJournalError, match="passes through a link"):
        _require(record, repo)
    assert reads == []
    with pytest.raises(wj.WaveJournalError, match="is not cloud/qualification/training_step_qualification.json"):
        _require(outside, repo)


@pytest.mark.parametrize("linked", ["cloud", "cloud/qualification", "attempt", "submission"])
def test_a_submission_through_a_linked_ancestor_is_refused_before_it_is_read(qenv, monkeypatch, linked):
    """Review 1125 item 3 (submission case): every component below the repository root is checked first."""

    repo, ledger = qenv
    path = _spawned(repo, ledger)
    target = {"cloud": repo / "cloud", "cloud/qualification": repo / wj.QUALIFICATION_DIR, "attempt": path.parent,
              "submission": path}[linked]
    outside = repo.parent / f"outside-{linked.replace('/', '-')}"
    target.rename(outside)
    try:
        target.symlink_to(outside, target_is_directory=outside.is_dir())
    except (OSError, NotImplementedError):
        pytest.skip("this host cannot create a symlink")
    reads = []
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: reads.append(str(self)) or real(self, *a, **k))
    with pytest.raises(wj.WaveJournalError, match="passes through a link"):
        wj.qualification_submission(repo, path)
    with pytest.raises(wj.WaveJournalError, match="passes through a link"):
        _collect(repo, ledger, path, outcome=_never)
    assert not any(r.endswith("submission.json") for r in reads)


def test_linked_or_misnamed_attempt_entries_are_open_and_never_read(qenv, monkeypatch):
    repo, ledger = qenv
    root = repo / wj.QUALIFICATION_DIR
    root.mkdir(parents=True)
    elsewhere = repo.parent / "elsewhere-attempt"
    elsewhere.mkdir()
    (elsewhere / "submission.json").write_text("{}", encoding="utf-8")
    try:
        (root / "S04-train-qualify-20261020T080000Z").symlink_to(elsewhere, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this host cannot create a symlink")
    (root / "S04-train-qualify-misnamed").mkdir()
    reads = []
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: reads.append(str(self)) or real(self, *a, **k))
    found = wj.open_qualification_attempts(repo, ledger)
    assert len(found) == 2 and all("never read" in f for f in found)
    assert not any("elsewhere" in r for r in reads)
    fake = FakeQualify()
    with pytest.raises(wj.WaveJournalError, match="not closed"):
        _qsubmit(repo, ledger, fake, "20261020T090000Z")
    assert fake.calls == []


def test_a_linked_qualification_folder_is_refused_before_any_write(qenv):
    repo, ledger = qenv
    outside = repo.parent / "outside-qualification"
    outside.mkdir()
    try:
        (repo / wj.QUALIFICATION_DIR).symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this host cannot create a symlink")
    fake = FakeQualify()
    with pytest.raises(wj.WaveJournalError, match="passes through a link"):
        _qsubmit(repo, ledger, fake, "20261020T090000Z")
    assert list(outside.iterdir()) == [] and fake.calls == [] and rows({"ledger": ledger}) == []
    with pytest.raises(wj.WaveJournalError, match="passes through a link"):
        wj.open_qualification_attempts(repo, ledger)
