"""Reviews 1125 (d6c9923) and 1258 (911bb86): Codex's independent synthetic probes, kept as regressions; no Modal
import or call.

Ported from ``cxr-coordination/evidence/20261020_stream2_d6c9923_s04_probes/test_s04_corrections.py`` (SHA-256
bf7fdb3f66628f96c8c5f10f7adbd6f39b9035de1fab8d61f106660cb4f669c3), where these expected-safety assertions failed on
d6c9923. Changes: the repository root is this checkout instead of ``/workspace``; the probe of self-reported
``planning.rows`` is left out because it documents the retained population hold (the production planner records no
accepted row counts, so every real wave stays refused; its control below still runs), not a defect to fix here.
All writable fixtures are under pytest tmp_path.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cxr_audit import config
from cxr_audit.cloud import budget
from cxr_audit.cloud import wave_journal as wj
from cxr_audit.train import fit_spec

SRC = Path(__file__).resolve().parents[1]
FINETUNE, MODELS = config.load_v4("finetune"), config.load_v4("models")
DETECTOR = config.load_yaml(SRC / wj.DETECTOR_CONFIG)
CLOUD = config.load_v4("cloud")
QDIR = "cloud/qualification/S04-train-qualify-20261020T095958Z"
TOTAL = 47695921152
HOURLY = 2.2672
APP_S, APP_C, APP_D = ("ap-" + c * 22 for c in ("S", "C", "D"))
AUTH = "synthetic references 20261019-2312 and 20261020-1025"

# Reuse only the author's literal synthetic report generators, not its test outcomes.
tree = ast.parse((SRC / "tests/test_wave_journal.py").read_text(encoding="utf-8"))
helpers = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)
                          and n.name in {"_epochs", "_probes", "_documents"}], type_ignores=[])
fixtures = {"wj": wj, "FINETUNE": FINETUNE, "MODELS": MODELS, "DETECTOR": DETECTOR,
            "QDIR": QDIR, "TOTAL": TOTAL, "copy": copy}
exec(compile(ast.fix_missing_locations(helpers), "author_synthetic_generators", "exec"), fixtures)  # noqa: S102 - test helpers
documents = fixtures["_documents"]

# Compile only pure local collector/helper bodies; never import modal_app or its cloud initializers.
modal_tree = ast.parse((SRC / "src/cxr_audit/cloud/modal_app.py").read_text(encoding="utf-8"))
collector_ast = ast.Module(body=[n for n in modal_tree.body if isinstance(n, ast.FunctionDef)
                                and n.name in {"_wave", "_completed_row", "_train_qualify_collect"}],
                           type_ignores=[])
collector_code = compile(ast.fix_missing_locations(collector_ast), "exact_modal_app_local_bodies", "exec")

def collector(repo, outcome, *, app_id=APP_C, stamp="2026-10-20T10:08:10.000000Z"):
    ns = {"Path": Path, "Any": Any, "json": json, "os": os, "REPO": repo, "PINNED_GPU": "L40S",
          "MODAL_CFG": CLOUD["modal"], "CLOUD": CLOUD, "app": SimpleNamespace(app_id=app_id),
          "_utc_precise": lambda: stamp, "_outcome": outcome}
    exec(collector_code, ns)  # noqa: S102 - the exact local bodies of modal_app, without its Modal initializers
    return ns["_train_qualify_collect"]

def cfg_stand_ins(monkeypatch):
    old_load_yaml = config.load_yaml
    monkeypatch.setattr(config, "load_v4",
                        lambda name, root=None: copy.deepcopy({"finetune": FINETUNE, "models": MODELS,
                                                              "cloud": CLOUD}[name]))
    monkeypatch.setattr(config, "load_yaml", lambda p: copy.deepcopy(DETECTOR)
                        if Path(p).name == "detector.yaml" else old_load_yaml(p))

def require_record(repo):
    return wj.require_training_qualification(repo / wj.QUALIFICATION_PATH, CLOUD,
        hourly_usd=HOURLY, repo=repo, stage="S06", finetune_cfg=FINETUNE,
        models_cfg=MODELS, detector_cfg=DETECTOR)

def accepted_fixture(repo):
    docs = documents()
    folder = repo / QDIR
    folder.mkdir(parents=True)
    evidence = []
    for role, doc in docs.items():
        target = folder / f"{role}.json"
        target.write_text(json.dumps(doc), encoding="utf-8")
        evidence.append(wj.qualification_evidence(repo, target, role))
    measured = wj.training_qualification_measured(**docs, finetune_cfg=FINETUNE,
                                                 models_cfg=MODELS, detector_cfg=DETECTOR)
    record = wj.training_qualification_record(measured=measured, evidence=evidence,
                    authorization=AUTH, cloud_cfg=CLOUD, hourly_usd=HOURLY)
    record.update(status="accepted", review="synthetic only", max_worst_case_fit_usd=25.0)
    record_path = repo / wj.QUALIFICATION_PATH
    record_path.write_text(json.dumps(record), encoding="utf-8")
    return record_path

def wave(stamp):
    return budget.WaveSpec(wave_id=f"S04-train-qualify-{stamp}", stage="S04", n_fits=1,
                est_hours_per_fit=wj.TRAINING_QUALIFICATION_EST_HOURS,
                gpu="L40S", cpu_cores=4.0, memory_gib=16.0)

def submit(repo, ledger, stamp, calls):
    return wj.submit_training_qualification(repo, ledger=ledger, cloud_cfg=CLOUD,
        wave=wave(stamp), credits_remaining_usd=100.0, authorization=AUTH,
        app_id=APP_S, client="synthetic", pid=1, settings=wj.TRAINING_QUALIFICATION_SETTINGS,
        spawn=lambda settings: calls.append(dict(settings)) or "fc-synthetic")

def pending_collection_fixture(repo):
    ledger = budget.ensure_ledger(repo / "cloud/modal_ledger.csv", budget.MODAL_LEDGER_COLUMNS)
    original_calls = []
    first = submit(repo, ledger, "20261020T095958Z", original_calls)
    path = Path(first["submission"])
    sub = json.loads(path.read_text(encoding="utf-8"))
    sub.update(pending_utc="2026-10-20T09:59:57.700000Z", client_closed_utc="2026-10-20T09:59:58.000000Z")
    path.write_text(json.dumps(sub), encoding="utf-8")
    return path, ledger, documents()["report"]

def test_control_unchanged_contained_record_is_accepted(tmp_path):
    repo = tmp_path / "repo"
    accepted_fixture(repo)
    out = require_record(repo)
    assert out["microbatch_by_backbone"] == {"convnext_tiny": 8, "resnet50": 16, "detector": 8}

def test_canonical_record_link_is_refused_before_any_outside_record_read(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    path = accepted_fixture(repo)
    outside = tmp_path / "outside-record.json"
    path.rename(outside)
    path.symlink_to(outside)
    opened = []
    read_text = Path.read_text
    def tracked(self, *args, **kwargs):
        if self == path or self == outside:
            opened.append(str(self))
        return read_text(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", tracked)
    refused = False
    try:
        require_record(repo)
    except wj.WaveJournalError:
        refused = True
    assert refused and not opened, {"refused": refused, "record_reads": opened,
                                  "outside": str(path.resolve())}

def test_submission_linked_ancestor_is_refused_before_outside_submission_read(tmp_path, monkeypatch):
    repo, outside = tmp_path / "repo", tmp_path / "outside-qualification"
    (repo / "cloud").mkdir(parents=True)
    folder = outside / QDIR.rsplit("/", 1)[1]
    folder.mkdir(parents=True)
    (folder / "submission.json").write_text(json.dumps({"schema": "synthetic-invalid"}), encoding="utf-8")
    (repo / "cloud/qualification").symlink_to(outside, target_is_directory=True)
    path = repo / QDIR / "submission.json"
    opened = []
    read_text = Path.read_text
    def tracked(self, *args, **kwargs):
        if self.name == "submission.json":
            opened.append(str(self))
        return read_text(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", tracked)
    refused = False
    try:
        collector(repo, lambda cid: pytest.fail("must not reach an outcome lookup"))(
            budget, wj, ledger=repo / "unused.csv", client="synthetic", submission=str(path))
    except wj.WaveJournalError:
        refused = True
    except SystemExit:
        pass  # the malformed outside JSON was opened, then rejected for content instead of containment
    assert refused and not opened, {"containment_refused": refused, "submission_reads": opened}

def test_control_uncollected_attempt_refuses_another_synthetic_spawn(tmp_path):
    _path, ledger, _report = pending_collection_fixture(tmp_path)
    calls = []
    with pytest.raises(wj.WaveJournalError, match="not collected"):
        submit(tmp_path, ledger, "20261020T100000Z", calls)
    assert calls == []

def test_successful_collect_and_submission_are_serialized(tmp_path, monkeypatch):
    path, ledger, report = pending_collection_fixture(tmp_path)
    cfg_stand_ins(monkeypatch)
    calls, reentries = [], []
    actual_measured = wj.training_qualification_measured
    def interleave(*args, **kwargs):
        # Exact pause point: collection.json is durable, global qualification does not yet exist.
        reentries.append((path.parent.joinpath("collection.json").exists(),
                          (tmp_path / wj.QUALIFICATION_PATH).exists()))
        try:
            submit(tmp_path, ledger, "20261020T100000Z", calls)
        except (wj.WaveJournalError, budget.LedgerError):
            pass
        return actual_measured(*args, **kwargs)
    monkeypatch.setattr(wj, "training_qualification_measured", interleave)
    collector(tmp_path, lambda cid: ("completed", copy.deepcopy(report)))(
        budget, wj, ledger=ledger, client="collector-C", submission=str(path))
    assert (tmp_path / wj.QUALIFICATION_PATH).exists()
    assert calls == [], {"spawn_calls": len(calls), "pause_states_collection_record": reentries}

def test_concurrent_collect_does_not_overwrite_established_evidence(tmp_path, monkeypatch):
    path, ledger, report = pending_collection_fixture(tmp_path)
    cfg_stand_ins(monkeypatch)
    second_checked, allow_second = threading.Event(), threading.Event()
    errors = []
    def paused_outcome(cid):
        second_checked.set()  # pre-existence checks already passed in the actual collector
        assert allow_second.wait(10), "synthetic test synchronization failed"
        return "completed", copy.deepcopy(report)
    collect_second = collector(tmp_path, paused_outcome, app_id=APP_D,
                               stamp="2026-10-20T10:08:20.000000Z")
    def second():
        try:
            collect_second(budget, wj, ledger=ledger, client="collector-D", submission=str(path))
        except BaseException as exc:  # noqa: BLE001 -- recorded for the assertion below
            errors.append(type(exc).__name__ + ": " + str(exc))
    thread = threading.Thread(target=second, daemon=True)
    thread.start()
    assert second_checked.wait(10), "second collector did not reach its bounded pause"
    try:
        collector(tmp_path, lambda cid: ("completed", copy.deepcopy(report)))(
            budget, wj, ledger=ledger, client="collector-C", submission=str(path))
        record = json.loads((tmp_path / wj.QUALIFICATION_PATH).read_text(encoding="utf-8"))
        digest = next(e["sha256"] for e in record["evidence"] if e["role"] == "collection")
    finally:
        allow_second.set()
        thread.join(10)
    assert not thread.is_alive(), "synthetic collector did not finish"
    actual = hashlib.sha256((path.parent / "collection.json").read_bytes()).hexdigest()
    assert actual == digest, {"established_collection_sha": digest, "now_collection_sha": actual,
                              "second_collector_errors": errors}

def real_producer_wave():
    # Actual producer method, with a synthetic in-memory context; no data adapter or publication bypass.
    ctx = object.__new__(fit_spec.PlanContext)
    ctx.synthetic_overrides, ctx.code, ctx.hashes = [], {}, {}
    spec = {"fit_id": "synthetic-fit", "stage": "S06", "platform": "modal", "run_id": "synthetic"}
    return ctx.wave(stage="S06", label="W1", run_id="synthetic", platform="modal", specs=[spec])

def test_control_actual_wave_producer_keeps_population_route_held():
    payload = real_producer_wave()
    assert payload["planning"] == {"synthetic_overrides": []}
    with pytest.raises(wj.WaveJournalError, match="no accepted row counts"):
        wj.require_qualified_rows(payload, wj.training_qualification_plan(FINETUNE, DETECTOR))


# ----------------------------------------------------------------------------- review 1258 (911bb86) probes
# Ported unchanged in substance from cxr-coordination/evidence/20261020_stream2_911bb86_probes/test_s04_corrections.py
# (SHA-256 f023326c7b6e19203fdf1b15dc87b74ad169e6c4aaf9cf4e225bb4c01fb2573e), where both expected-safety assertions
# failed on 911bb86: a stable replacement of the attempt folder by a link during a blocking step (the outcome wait;
# the attempts.lock wait), not an attacker polling loop. Both locations hold only this test's generated JSON.

def _outside_reads(monkeypatch, outside):
    reads = []
    read_text = Path.read_text
    def tracked(self, *args, **kwargs):
        if self.resolve(strict=False).is_relative_to(outside):
            reads.append(str(self))
        return read_text(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", tracked)
    return reads

def _files(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}

def _outcome_of_refusal(refusal, reads, before, after):
    return {"refusal": None if refusal is None else type(refusal).__name__ + ": " + str(refusal),
            "outside_reads": reads, "outside_files_before": sorted(before), "outside_files_after": sorted(after),
            "outside_files_changed": sorted(k for k in before.keys() & after.keys() if before[k] != after[k])}

def test_submission_ancestry_is_rechecked_after_the_outcome_wait(tmp_path, monkeypatch):
    repo, outside = tmp_path / "repo", tmp_path / "outside-attempt"
    path, ledger, report = pending_collection_fixture(repo)
    cfg_stand_ins(monkeypatch)
    reads, before = _outside_reads(monkeypatch, outside), {}
    def replaced_during_wait(call_id):
        path.parent.rename(outside)
        path.parent.symlink_to(outside, target_is_directory=True)
        before.update(_files(outside))
        return "completed", copy.deepcopy(report)
    refusal = None
    try:
        collector(repo, replaced_during_wait)(
            budget, wj, ledger=ledger, client="synthetic-wait", submission=str(path))
    except BaseException as exc:  # noqa: BLE001 - the probe records whatever stopped the collector
        refusal = exc
    after = _files(outside)
    assert isinstance(refusal, wj.WaveJournalError) and not reads and after == before, \
        _outcome_of_refusal(refusal, reads, before, after)

def test_submission_ancestry_is_rechecked_after_reconciliation_lock_wait(tmp_path, monkeypatch):
    import contextlib
    repo, outside = tmp_path / "repo", tmp_path / "outside-reconciliation"
    path, ledger, _report = pending_collection_fixture(repo)
    sub = json.loads(path.read_text(encoding="utf-8"))
    sub.update(state="pending")
    sub.pop("call_id", None)
    sub.pop("client_closed_utc", None)
    path.write_text(json.dumps(sub), encoding="utf-8")
    before, real_lock = {}, budget.ledger_lock
    @contextlib.contextmanager
    def replaced_during_lock_wait(lock_path, **kwargs):
        with real_lock(lock_path, **kwargs) as acquired:
            if Path(lock_path).name == "attempts" and not outside.exists():
                path.parent.rename(outside)
                path.parent.symlink_to(outside, target_is_directory=True)
                before.update(_files(outside))
            yield acquired
    reads = _outside_reads(monkeypatch, outside)
    monkeypatch.setattr(budget, "ledger_lock", replaced_during_lock_wait)
    refusal = None
    try:
        wj.reconcile_training_qualification(repo, path, evidence="synthetic lookup only",
            call_id="fc-synthetic-recovered", ledger=ledger, client="synthetic")
    except BaseException as exc:  # noqa: BLE001 - the probe records whatever stopped the reconciliation
        refusal = exc
    after = _files(outside)
    assert isinstance(refusal, wj.WaveJournalError) and not reads and after == before, \
        _outcome_of_refusal(refusal, reads, before, after)

def test_control_unchanged_pending_attempt_is_still_reconciled(tmp_path):
    repo = tmp_path / "repo"
    path, ledger, _report = pending_collection_fixture(repo)
    sub = json.loads(path.read_text(encoding="utf-8"))
    sub.update(state="pending")
    sub.pop("call_id", None)
    sub.pop("client_closed_utc", None)
    path.write_text(json.dumps(sub), encoding="utf-8")
    out = wj.reconcile_training_qualification(repo, path, evidence="synthetic lookup only",
                                              call_id="fc-synthetic-recovered", ledger=ledger, client="synthetic")
    assert out["state"] == "spawned" and out["call_id"] == "fc-synthetic-recovered"
    assert json.loads(path.read_text(encoding="utf-8"))["call_id"] == "fc-synthetic-recovered"
