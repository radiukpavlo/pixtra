"""The real trace child (D-F of the 0918 ruling): the one test that starts the actual trace child, only in the isolated
Linux CPU test container. It uses this process's real hold list and the real fixed fence, and nothing here resets,
replaces or cleans either: an unknown end left by the first child operation refuses the second, and the runner's later
trace interpreter in the same container, before any child.

T-1 of ``reviews/20261026_78ca1f3_REV6_Codex_integrator_OTHER_VENDOR_SOURCE_AUTHOR_review.md``: both real child
operations, with all their assertions, run in order inside one collected test, so that two test workers never claim
the one real fence at the same time. Nothing is skipped or retried."""
from __future__ import annotations

import json
import os
import sys

import stream2_rehearsal_fixtures as fx
from stream2_rehearsal_fixtures import WEIGHTS

from cxr_audit import cli
from cxr_audit.cloud import budget
from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud import rehearsal_plan as plan
from cxr_audit.cloud import rehearsal_store as store
from cxr_audit.cloud import rehearsal_terms as terms


def _forbidden(*args, **kwargs):
    raise AssertionError("the plan reached an operation it must never perform")


def _write_terms(workdir) -> list[str]:
    raw = fx.terms_raw()
    (workdir / "terms.json").write_bytes(raw)
    return ["--terms", "terms.json", "--terms-sha256", terms.sha256_hex(raw)]


def _no_operation(monkeypatch) -> None:
    for name in ("append_ledger", "ensure_ledger", "record_submission", "approve_wave", "ledger_lock"):
        monkeypatch.setattr(budget, name, _forbidden)
    for name in ("acquire_lock", "make_journal_dir", "mkdir_exclusive", "release_lock"):
        monkeypatch.setattr(store, name, _forbidden)


def test_the_real_trace_child_operations_run_in_order_in_one_unit(tmp_path, capsys, monkeypatch):
    _the_candidate_trace_lists_the_project_files_the_entries_load()
    capsys.readouterr()                                              # the second operation reads only its own output
    monkeypatch.chdir(tmp_path)
    _the_plan_writes_the_candidate_trace_once(tmp_path, capsys, monkeypatch)


def _the_candidate_trace_lists_the_project_files_the_entries_load():
    assert plan.TRACE_FENCE == "/tmp/cxr_audit_trace_fence"          # the real fixed fence, never redirected here
    report = plan.candidate_import_trace()
    paths = [entry["path"] for entry in report["project_files"]]
    assert {"cxr_audit/__init__.py", "cxr_audit/cloud/__init__.py", "cxr_audit/cloud/rehearsal_app.py",
            "cxr_audit/cloud/rehearsal_frame.py", "cxr_audit/cloud/rehearsal_terms.py"} <= set(paths)
    assert paths == sorted(paths) and all(path.startswith("cxr_audit/") for path in paths)
    root = plan._source_root()
    assert all(entry["sha256"] == terms.sha256_hex((root / entry["path"]).read_bytes())
               for entry in report["project_files"])
    assert not {"torch", "torchvision", "modal", "numpy", "yaml"} & set(report["excluded_top_level_modules"])
    assert (report["schema"], report["status"], report["entries"], report["production_allowlist"]) == (
        plan.TRACE_SCHEMA, plan.TRACE_STATUS, list(plan.TRACE_ENTRIES), [])
    assert report["runtime"]["implementation"] == sys.implementation.name
    assert terms.canonical_bytes(report, newline=True)


def _the_plan_writes_the_candidate_trace_once(workdir, capsys, monkeypatch):
    args = _write_terms(workdir)
    monkeypatch.setattr(frame, "generated_weights_length", lambda fit: len(WEIGHTS))
    _no_operation(monkeypatch)
    argv = ["rehearsal", "--mode", "plan", *args, "--trace-report", "trace.json"]
    assert cli.main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    raw = (workdir / "trace.json").read_bytes()
    assert report["candidate_import_trace"] == {"status": plan.TRACE_STATUS, "sha256": terms.sha256_hex(raw),
                                                "bytes": len(raw)}
    assert terms.parse_strict(raw, limit=terms.RECORD_MAX, canonical=True)["status"] == plan.TRACE_STATUS
    assert cli.main(argv) == cli.EXIT_REFUSED
    assert capsys.readouterr().err == "rehearsal plan refused: trace_exists\n"
    assert (workdir / "trace.json").read_bytes() == raw
    assert sorted(os.listdir(workdir)) == ["terms.json", "trace.json"]
