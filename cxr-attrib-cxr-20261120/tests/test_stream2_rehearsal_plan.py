"""Rehearsal plan (increment 2a, with the 0211 R-2 and D-9, the 0535 S-1 and the 0918 D-F and D-O corrections):
conditional exact arithmetic from a pinned generated terms record, the CLI route that never operates, and the candidate
import trace with its fenced, bounded, supervised child. A generated written-provider terms record never clears
BLOCKED_PROVIDER_TERMS; the M-4 basis (REV5) is reported ASSUMED_UNDER_M4 in test_stream2_rehearsal_rev5.
Every test here uses generated stand-ins with real pipes, a generated fence under its own tmp_path and a fresh
in-process hold list, and starts no process: the autouse fixture replaces only those module attributes (restored
afterwards) and forbids a real Popen by default. The two tests that start the real trace child, with the real hold and
the real fixed fence, are in test_stream2_rehearsal_trace_child.py. Every test belongs only in the isolated Linux CPU
test container."""
from __future__ import annotations

import errno
import json
import os
import selectors
import stat
import subprocess
import sys
import time
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path

import pytest
import stream2_rehearsal_fixtures as fx
from stream2_rehearsal_fixtures import CLOUD_RAW, WEIGHTS

from cxr_audit import cli, config
from cxr_audit.cloud import budget
from cxr_audit.cloud import rehearsal_app as app
from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud import rehearsal_plan as plan
from cxr_audit.cloud import rehearsal_store as store
from cxr_audit.cloud import rehearsal_terms as terms

LENGTHS = {fit: len(WEIGHTS) for fit in terms.FITS}
LAZY = ("cxr_audit.cloud.rehearsal_plan", "cxr_audit.cloud.rehearsal_anchor", "cxr_audit.cloud.rehearsal_frame")
HEAVY_OR_ROUTE = ("cxr_audit", "torch", "modal", "yaml", "subprocess")
REAL_HELD, REAL_FENCE, REAL_PUBLISH = plan._HELD, plan.TRACE_FENCE, plan._fence_publish   # taken before any fixture


def _forbidden(*args, **kwargs):
    raise AssertionError("the plan reached an operation it must never perform")


def _report(*, sha256: str | None = None, cloud_raw: bytes = CLOUD_RAW, lengths=LENGTHS, **overrides) -> dict:
    raw = fx.terms_raw(**overrides)
    return plan.plan_report(terms_raw=raw, terms_sha256=terms.sha256_hex(raw) if sha256 is None else sha256,
                            cloud_raw=cloud_raw, weights_lengths=lengths)


def _refused(reason: str, **kwargs) -> None:
    with pytest.raises(terms.RehearsalRefusal) as caught:
        _report(**kwargs)
    assert caught.value.reason == reason


# ---- the conditional arithmetic ----

def test_the_plan_is_the_accepted_arithmetic_at_the_configured_rate_and_never_authorizes():
    report = _report()
    configured = terms.pinned_configured_rate(CLOUD_RAW)
    envelopes = {fit: terms.fit_envelope(fit, fx.read_terms(), configured, weights_length=len(WEIGHTS))
                 for fit in terms.FITS}
    assert report["fits"] == {fit: envelope.to_record() for fit, envelope in envelopes.items()}
    total = sum((envelope.total_usd for envelope in envelopes.values()), Decimal(0))
    assert Decimal(report["usd_total_at_configured_rate"]) == total <= terms.USD_CEILING
    assert (report["usd_ceiling"], report["fit_usd_cap"]) == ("5.00", "2.50")
    assert report["terms"] == fx.read_terms().basis_record() and report["assumption"] is None
    assert (report["schema"], report["state"], report["provider_terms"], report["launch_authorized"]) == (
        plan.PLAN_SCHEMA, "NOT_LAUNCHED", "BLOCKED_PROVIDER_TERMS", False)
    assert report["rate"]["configured_usd_per_s"] == format(configured, "f")
    assert report["terms_record_sha256"] == terms.sha256_hex(fx.terms_raw())
    assert report["app_spec"] == app.spec_record()
    assert report["production_allowlist"] == [] and report["unavailable"] == list(plan.UNAVAILABLE)
    assert "candidate_import_trace" not in report
    assert json.loads(json.dumps(report)) == report


def test_the_plan_refuses_an_unpinned_terms_record_or_cloud_configuration():
    _refused("terms_unpinned", sha256="0" * 64)
    _refused("terms_unpinned", sha256="not a digest")
    _refused("cloud_config_unbound", cloud_raw=CLOUD_RAW + b"\n")


@pytest.mark.parametrize("lengths", [{fx.FIT: len(WEIGHTS)}, {**LENGTHS, "other": 1}, list(LENGTHS.items()), None])
def test_the_plan_needs_one_weight_length_per_fit(lengths):
    _refused("term_invalid", lengths=lengths)


def test_the_plan_refuses_as_the_accepted_functions_do():
    _refused("seconds_ceiling", n_w=3)
    _refused("fit_usd_cap", retention_usd="2.40")
    # Two fits within US$2.50 each cannot exceed US$5.00 in the plan; ceiling_check keeps the total check for closed
    # actuals and unclosed envelopes (test_stream2_rehearsal_terms).


# ---- the CLI: plan only; every cloud route refuses first ----

@pytest.fixture
def workdir(tmp_path, monkeypatch):
    work = tmp_path / "work"                           # the generated fence is tmp_path / "fence", outside it
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def _write_terms(workdir, raw: bytes | None = None) -> list[str]:
    raw = fx.terms_raw() if raw is None else raw
    (workdir / "terms.json").write_bytes(raw)
    return ["--terms", "terms.json", "--terms-sha256", terms.sha256_hex(raw)]


def _no_operation(monkeypatch) -> None:
    for name in ("append_ledger", "ensure_ledger", "record_submission", "approve_wave", "ledger_lock"):
        monkeypatch.setattr(budget, name, _forbidden)
    for name in ("acquire_lock", "make_journal_dir", "mkdir_exclusive", "release_lock"):
        monkeypatch.setattr(store, name, _forbidden)


@pytest.mark.parametrize("argv", [
    ["--mode", "rehearse"],
    ["--mode", "rehearse", "--fit", "convnext_tiny"],
    ["--mode", "reconcile", "--fit", "resnet50"],
    ["--mode", "rehearse", "--fit", "resnet50", "--terms", "terms.json", "--terms-sha256", "0" * 64,
     "--trace-report", "trace.json"],
])
def test_every_cloud_route_refuses_before_any_import_read_or_write(workdir, capsys, monkeypatch, argv):
    for name in LAZY:
        monkeypatch.delitem(sys.modules, name, raising=False)
    _no_operation(monkeypatch)
    before = set(sys.modules)
    assert cli.main(["rehearsal", *argv]) == cli.EXIT_REFUSED
    out = capsys.readouterr()
    assert (out.out, out.err) == ("", "rehearsal refused: cloud_route_disabled\n")
    loaded = set(sys.modules) - before
    assert not [name for name in loaded if name.startswith(HEAVY_OR_ROUTE)]
    assert not [name for name in LAZY if name in sys.modules]
    assert os.listdir(workdir) == []


@pytest.mark.parametrize("fit", ["convnext_tiny", "resnet50"])
def test_the_plan_refuses_a_fit_before_any_import_or_read(workdir, capsys, monkeypatch, fit):
    args = _write_terms(workdir)
    for name in LAZY:
        monkeypatch.delitem(sys.modules, name, raising=False)
    _no_operation(monkeypatch)
    before = set(sys.modules)
    assert cli.main(["rehearsal", "--mode", "plan", "--fit", fit, *args, "--trace-report", "trace.json"]) == 4
    out = capsys.readouterr()
    assert (out.out, out.err) == ("", "rehearsal plan refused: fit_not_applicable\n")
    loaded = set(sys.modules) - before
    assert not [name for name in loaded if name.startswith(HEAVY_OR_ROUTE)]
    assert not [name for name in LAZY if name in sys.modules]
    assert os.listdir(workdir) == ["terms.json"]


@pytest.mark.parametrize("argv", [[], ["--terms", "terms.json"], ["--terms-sha256", "0" * 64]])
def test_the_plan_without_a_pinned_terms_record_refuses(workdir, capsys, monkeypatch, argv):
    monkeypatch.setattr(frame, "generated_weights_length", _forbidden)
    assert cli.main(["rehearsal", "--mode", "plan", *argv]) == cli.EXIT_REFUSED
    out = capsys.readouterr()
    assert (out.out, out.err) == ("", "rehearsal plan refused: terms_missing\n")
    assert os.listdir(workdir) == []


def test_the_plan_prints_the_report_and_writes_nothing(workdir, capsys, monkeypatch):
    args = _write_terms(workdir)
    monkeypatch.setattr(frame, "generated_weights_length", lambda fit: len(WEIGHTS))
    monkeypatch.setattr(plan, "candidate_import_trace", _forbidden)
    _no_operation(monkeypatch)
    assert cli.main(["rehearsal", "--mode", "plan", *args]) == 0
    out = capsys.readouterr()
    assert out.err == "" and json.loads(out.out) == json.loads(json.dumps(_report()))
    assert os.listdir(workdir) == ["terms.json"] and (workdir / "terms.json").read_bytes() == fx.terms_raw()


def test_the_plan_refuses_unpinned_terms_before_any_weight_length(workdir, capsys, monkeypatch):
    _write_terms(workdir)
    monkeypatch.setattr(frame, "generated_weights_length", _forbidden)
    assert cli.main(["rehearsal", "--mode", "plan", "--terms", "terms.json", "--terms-sha256", "0" * 64]) == 4
    assert capsys.readouterr().err == "rehearsal plan refused: terms_unpinned\n"


def test_the_plan_refuses_another_cloud_configuration_before_any_weight_length(workdir, capsys, monkeypatch):
    args = _write_terms(workdir)
    other = workdir / "generated_cloud.yaml"
    other.write_bytes(CLOUD_RAW + b"\n")
    monkeypatch.setattr(config, "v4_config_path", lambda name: other)
    monkeypatch.setattr(frame, "generated_weights_length", _forbidden)
    assert cli.main(["rehearsal", "--mode", "plan", *args]) == cli.EXIT_REFUSED
    assert capsys.readouterr().err == "rehearsal plan refused: cloud_config_unbound\n"


def test_an_existing_report_path_refuses_and_is_left_unchanged(workdir, capsys, monkeypatch):
    args = _write_terms(workdir)
    (workdir / "report.json").write_bytes(b"generated existing file\n")
    monkeypatch.setattr(frame, "generated_weights_length", _forbidden)
    monkeypatch.setattr(plan, "candidate_import_trace", _forbidden)
    assert cli.main(["rehearsal", "--mode", "plan", *args, "--trace-report", "report.json"]) == cli.EXIT_REFUSED
    assert capsys.readouterr().err == "rehearsal plan refused: trace_exists\n"
    assert (workdir / "report.json").read_bytes() == b"generated existing file\n"
    assert sorted(os.listdir(workdir)) == ["report.json", "terms.json"]


# ---- the candidate import trace: report handling, with no child started ----

@pytest.mark.parametrize("entries", [(), plan.TRACE_ENTRIES[:1], ("os",), (*plan.TRACE_ENTRIES, "json"),
                                     list(plan.TRACE_ENTRIES), tuple(reversed(plan.TRACE_ENTRIES))])
def test_only_the_fixed_entries_are_accepted(monkeypatch, entries):
    monkeypatch.setattr(plan, "_run_child", _forbidden)
    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    with pytest.raises(terms.RehearsalRefusal) as caught:
        plan.candidate_import_trace(entries)
    assert caught.value.reason == "trace_entry_invalid"


def _listing(*loaded) -> bytes:
    return json.dumps({"loaded": list(loaded), "implementation": "cpython", "version": [3, 12, 0]}).encode()


def test_the_report_classifies_a_generated_import_list(monkeypatch):
    root = plan._source_root()
    app_file = root / "cxr_audit" / "cloud" / "rehearsal_app.py"
    stdout = _listing(["cxr_audit.cloud.rehearsal_app", str(app_file)], ["json.decoder", str(root.parent / "json.py")],
                      ["builtins", None], ["generated_namespace", None])
    calls = []

    def run_child(argv, *, cwd, env):
        calls.append((argv, cwd, env))
        return plan._facts(None, returncode=0, termination="observed"), stdout, b""

    monkeypatch.setattr(plan, "_run_child", run_child)
    report = plan.candidate_import_trace()
    assert report["project_files"] == [{"path": "cxr_audit/cloud/rehearsal_app.py",
                                        "sha256": terms.sha256_hex(app_file.read_bytes())}]
    assert report["excluded_top_level_modules"] == ["builtins", "generated_namespace", "json"]
    assert (report["status"], report["production_allowlist"]) == (plan.TRACE_STATUS, [])
    assert "no rehearsal, plan or GPU function body" in report["scope"]
    [(argv, cwd, env)] = calls
    assert argv[:3] == [sys.executable, "-B", "-c"] and tuple(argv[4:]) == plan.TRACE_ENTRIES and cwd == root
    assert env == {"PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
                   "PYTHONNOUSERSITE": "1"}


@pytest.mark.parametrize("stdout", [b"not json", b"{}", b"[]",
                                    b'{"loaded": 5, "implementation": "cpython", "version": [3, 12, 0]}',
                                    b'{"loaded": [["x"]], "implementation": "cpython", "version": [3, 12, 0]}'])
def test_an_import_listing_that_is_not_the_fixed_report_refuses(monkeypatch, stdout):
    exited = plan._facts(None, returncode=0, termination="observed")
    monkeypatch.setattr(plan, "_run_child", lambda argv, *, cwd, env: (exited, stdout, b""))
    with pytest.raises(terms.RehearsalRefusal) as caught:
        plan.candidate_import_trace()
    assert caught.value.reason == "trace_failed"


# ---- the bounded, supervised child, with generated stand-ins: real pipes, no process ----

@pytest.fixture(autouse=True)
def _generated_trace_state(monkeypatch, tmp_path):
    """Each test here gets its own in-process hold list and its own generated fence, and no real Popen. monkeypatch
    replaces the module attributes and restores the original objects afterwards: the real list and the real fixed
    fence are never mutated, cleared or written here. The child-context selector is removed for each test, so every
    exact four-key assertion here is the legacy branch whatever context the worker itself runs under; a test that needs
    an owner context builds its own generated one under its tmp_path."""
    monkeypatch.setattr(plan, "_HELD", [])
    monkeypatch.setattr(plan, "TRACE_FENCE", str(tmp_path / "fence"))
    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    monkeypatch.delenv(plan.CHILD_CONTEXT_KEY, raising=False)


class FakeChild:
    """A generated stand-in for the trace child: real pipes holding generated bytes, a scripted exit, scripted faults
    of the exit wait, the kill and the stop's wait, and a record of every wait and kill. No process is started."""

    pid = 4242

    def __init__(self, stdout: bytes = b"", stderr: bytes = b"", *, eof: bool = True, exit_code: int = 0,
                 exits: bool = True, ends_after_kill: bool = True, exit_raises: BaseException | None = None,
                 kill_raises: BaseException | None = None, wait_raises: BaseException | None = None):
        self.returncode = None
        self.waits: list = []
        self.kills = 0
        self.exit_code, self.exits, self.ends_after_kill = exit_code, exits, ends_after_kill
        self.exit_raises, self.kill_raises, self.wait_raises = exit_raises, kill_raises, wait_raises
        self.writers: list[int] = []
        self.stdout = self._pipe(stdout, eof)
        self.stderr = self._pipe(stderr, eof)

    def _pipe(self, data: bytes, eof: bool):
        read, write = os.pipe()
        os.write(write, data)                          # generated bytes, well below a pipe's capacity
        if eof:
            os.close(write)
        else:
            self.writers.append(write)
        return open(read, "rb", buffering=0)

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if not self.kills and self.exit_raises is not None:
            raise self.exit_raises
        if self.kills and self.wait_raises is not None:
            raise self.wait_raises
        if (self.kills and not self.ends_after_kill) or (not self.kills and not self.exits):
            raise subprocess.TimeoutExpired(["generated"], timeout)
        self.returncode = -9 if self.kills else self.exit_code
        return self.returncode

    def kill(self):
        self.kills += 1
        if self.kill_raises is not None:
            raise self.kill_raises


REAL_SELECTOR = selectors.DefaultSelector


class FaultySelector:
    """The real default selector with one generated fault: at construction, at registration or at close."""

    def __init__(self, fault_at: str):
        if fault_at == "construct":
            raise OSError(errno.EMFILE, "generated selector construction failure")
        self.real, self.fault_at, self.closed = REAL_SELECTOR(), fault_at, False

    def register(self, *args, **kwargs):
        if self.fault_at == "register":
            raise ValueError("generated registration failure")
        return self.real.register(*args, **kwargs)

    def unregister(self, fileobj):
        return self.real.unregister(fileobj)

    def select(self, timeout=None):
        return self.real.select(timeout)

    def get_map(self):
        return self.real.get_map()

    def close(self):
        self.closed = True
        self.real.close()
        if self.fault_at == "close":
            raise OSError(errno.EIO, "generated selector close failure")


class FaultyPipe:
    """A real pipe whose close closes it and then raises one generated fault."""

    def __init__(self, real, exc: BaseException):
        self.real, self.exc = real, exc

    def fileno(self):
        return self.real.fileno()

    @property
    def closed(self):
        return self.real.closed

    def close(self):
        self.real.close()
        raise self.exc


@pytest.fixture
def child_factory(monkeypatch):
    made = []

    def use(child: FakeChild) -> list:
        made.append(child)
        started = []

        def popen(argv, **kwargs):
            started.append((argv, kwargs))
            return child

        monkeypatch.setattr(subprocess, "Popen", popen)
        return started

    yield use
    for child in made:
        for fd in child.writers:
            os.close(fd)


def _reads(monkeypatch) -> list[tuple[int, int]]:
    """Every pipe read the collector asks for: (bytes requested, bytes returned)."""
    calls, real = [], plan._read

    def read(fd, n):
        data = real(fd, n)
        calls.append((n, len(data)))
        return data

    monkeypatch.setattr(plan, "_read", read)
    return calls


def _raising_read(monkeypatch, exc: BaseException, before=None) -> None:
    def read(fd, n):
        if before is not None:
            before()
        raise exc

    monkeypatch.setattr(plan, "_read", read)


def _failure(**kwargs) -> plan.TraceFailure:
    """The refusal of one trace: ``trace_held`` exactly when its facts hold, and ``trace_failed`` otherwise."""
    with pytest.raises(plan.TraceFailure) as caught:
        plan.candidate_import_trace(**kwargs)
    assert caught.value.reason == ("trace_failed" if caught.value.diagnostics["hold"] is None else "trace_held")
    return caught.value


def _interrupted() -> Mapping:
    """The facts an interruption carries when it is re-raised."""
    with pytest.raises(KeyboardInterrupt) as caught:
        plan.candidate_import_trace()
    return caught.value.trace_supervision


def _small_deadline(monkeypatch) -> None:
    monkeypatch.setattr(plan, "TRACE_KILL_OBSERVE_S", 0.3)
    monkeypatch.setattr(plan, "TRACE_TIMEOUT_S", 1.0)


def _new_process(monkeypatch) -> None:
    """A simulated fresh process: no in-process hold, the same fence."""
    monkeypatch.setattr(plan, "_HELD", [])


def _assert_held(started: list, held: Mapping, monkeypatch) -> None:
    """An unknown end holds this process and the fence: the next trace here, and the next one in a fresh process,
    refuses ``trace_held`` before any child, naming the held attempt."""
    assert held["termination"] == "unknown" and held["hold"] == plan.TRACE_HOLD
    assert plan._HELD == [held]
    again = _failure()
    assert again.reason == "trace_held"
    assert (again.diagnostics["stage"], again.diagnostics["termination"]) == ("held", "not_started")
    assert again.diagnostics["held_by"] == held and again.diagnostics["hold"] == plan.TRACE_HOLD
    _new_process(monkeypatch)
    fresh = _failure()
    assert (fresh.reason, fresh.diagnostics["stage"], fresh.diagnostics["held_attempt"]) == (
        "trace_held", "held", held["attempt"])
    assert len(started) == 1                                   # no second child, silent or otherwise


def test_the_child_is_started_once_with_the_fixed_argv_environment_and_pipes(monkeypatch, child_factory):
    root = plan._source_root()
    app_file = root / "cxr_audit" / "cloud" / "rehearsal_app.py"
    child = FakeChild(_listing(["cxr_audit.cloud.rehearsal_app", str(app_file)]))
    started = child_factory(child)
    report = plan.candidate_import_trace()
    assert [entry["path"] for entry in report["project_files"]] == ["cxr_audit/cloud/rehearsal_app.py"]
    [(argv, kwargs)] = started
    assert argv[:3] == [sys.executable, "-B", "-c"] and tuple(argv[4:]) == plan.TRACE_ENTRIES
    assert kwargs == {"cwd": root, "env": {"PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1",
                                           "PYTHONHASHSEED": "0", "PYTHONNOUSERSITE": "1"},
                      "stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
                      "close_fds": True}
    assert child.kills == 0 and len(child.waits) == 1
    assert 0 <= child.waits[0] <= plan.TRACE_TIMEOUT_S - plan.TRACE_KILL_OBSERVE_S
    assert child.stdout.closed and child.stderr.closed and plan._HELD == []


@pytest.mark.parametrize(("stdout", "stderr"), [(b"o" * 120, b""), (b"", b"e" * 120), (b"o" * 60, b"e" * 60)],
                         ids=["stdout_overflow", "stderr_only_overflow", "simultaneous_overflow"])
def test_output_over_the_combined_budget_is_never_kept(monkeypatch, child_factory, stdout, stderr):
    monkeypatch.setattr(plan, "TRACE_OUTPUT_MAX", 100)
    reads = _reads(monkeypatch)
    child = FakeChild(stdout, stderr, exits=False)
    child_factory(child)
    failure = _failure()
    d = failure.diagnostics
    assert (d["stage"], d["pid"], d["primary_fault"], d["cleanup_faults"], d["hold"]) == (
        "output_limit", FakeChild.pid, None, (), None)
    assert d["stdout_bytes"] + d["stderr_bytes"] <= 100
    returned = 0
    for requested, got in reads:                       # no read ever asks beyond the remaining budget plus one byte
        assert requested <= 100 - returned + 1
        returned += got
    assert returned <= 101
    assert child.kills == 1 and (d["termination"], d["returncode"]) == ("observed", -9)
    assert child.waits == [plan.TRACE_KILL_OBSERVE_S] == [d["observe_timeout_s"]]   # never an unbounded wait or drain
    assert child.stdout.closed and child.stderr.closed
    assert _record("attempt-1.end.json")["observe_timeout_s"] == "5"                  # an int travels as its digits


def test_a_child_that_overruns_the_deadline_is_killed_and_its_end_observed(monkeypatch, child_factory):
    _small_deadline(monkeypatch)
    child = FakeChild(b"partial", eof=False, exits=False)
    child_factory(child)
    d = _failure().diagnostics
    assert (d["stage"], d["termination"], d["returncode"], d["stdout_bytes"]) == ("deadline", "observed", -9, 7)
    assert child.kills == 1 and len(child.waits) == 1                                   # the remaining time only
    assert 0 <= child.waits[0] <= plan.TRACE_KILL_OBSERVE_S
    end = _record("attempt-1.end.json")                 # a float travels as its shortest round-trip decimal text
    assert type(d["observe_timeout_s"]) is float and end["observe_timeout_s"] == repr(d["observe_timeout_s"])


def test_a_child_that_closes_its_pipes_but_never_exits_is_killed(monkeypatch, child_factory):
    _small_deadline(monkeypatch)
    child = FakeChild(b"", exits=False)
    child_factory(child)
    d = _failure().diagnostics
    assert (d["stage"], d["termination"]) == ("deadline", "observed")
    assert child.kills == 1 and len(child.waits) == 2
    assert 0 <= child.waits[0] <= plan.TRACE_TIMEOUT_S - plan.TRACE_KILL_OBSERVE_S
    assert 0 <= child.waits[1] <= plan.TRACE_KILL_OBSERVE_S


def test_an_end_that_cannot_be_observed_is_unknown_and_holds_the_process(monkeypatch, child_factory):
    _small_deadline(monkeypatch)
    started = child_factory(FakeChild(eof=False, exits=False, ends_after_kill=False))
    first = _failure()
    assert (first.diagnostics["stage"], first.diagnostics["returncode"]) == ("deadline", None)
    assert first.diagnostics["pid"] == FakeChild.pid                    # the identity is kept with the hold
    _assert_held(started, first.diagnostics, monkeypatch)


def test_a_nonzero_exit_refuses_with_bounded_diagnostics(monkeypatch, child_factory):
    monkeypatch.setattr(plan, "TRACE_DIAGNOSTIC_MAX", 8)
    child = FakeChild(b"", b"generated failure text\n", exit_code=3)
    child_factory(child)
    failure = _failure()
    assert dict(failure.diagnostics) == {
        "stage": "exit", "entries": plan.TRACE_ENTRIES, "attempt": 1, "pid": FakeChild.pid, "returncode": 3,
        "termination": "observed", "primary_fault": None, "cleanup_faults": (), "observe_timeout_s": None,
        "deadline_overrun": False, "child_record": "written", "fence_claim": "published", "fence_end": "published",
        "stdout_bytes": 0,
        "stderr_bytes": len(b"generated failure text\n"), "stderr_head": "generate", "hold": None}
    assert child.kills == 0 and plan._HELD == []


@pytest.mark.parametrize("fault_at", ["construct", "register"])
def test_a_selector_that_cannot_be_set_up_still_stops_the_owned_child(monkeypatch, child_factory, fault_at):
    made = []

    def factory():
        made.append(FaultySelector(fault_at))
        return made[-1]

    monkeypatch.setattr(selectors, "DefaultSelector", factory)
    child = FakeChild(b"generated")
    child_factory(child)
    failure = _failure()
    d = failure.diagnostics
    expected = "OSError" if fault_at == "construct" else "ValueError"
    assert (d["stage"], d["primary_fault"], d["termination"], d["returncode"]) == ("setup", expected, "observed", -9)
    assert type(failure.__cause__).__name__ == expected
    assert child.kills == 1 and child.waits == [plan.TRACE_KILL_OBSERVE_S]
    assert child.stdout.closed and child.stderr.closed
    assert [s.closed for s in made] == ([] if fault_at == "construct" else [True])


def test_a_finalization_fault_keeps_the_observed_exit_and_is_never_a_trace(monkeypatch, child_factory):
    monkeypatch.setattr(selectors, "DefaultSelector", lambda: FaultySelector("close"))
    child = FakeChild(_listing())
    child_factory(child)
    d = _failure().diagnostics
    assert (d["stage"], d["termination"], d["returncode"], d["primary_fault"]) == ("finalize", "observed", 0, None)
    assert d["cleanup_faults"] == (("selector_close", "OSError"),) and d["hold"] is None
    assert child.kills == 0 and child.stdout.closed and child.stderr.closed    # the remaining closes still ran


def test_a_collection_error_with_an_unobserved_stop_keeps_both_and_holds(monkeypatch, child_factory):
    _raising_read(monkeypatch, RuntimeError("generated collector failure"))
    started = child_factory(FakeChild(b"generated", ends_after_kill=False))
    first = _failure()
    d = first.diagnostics
    assert (d["stage"], d["primary_fault"], d["returncode"]) == ("collect", "RuntimeError", None)
    assert isinstance(first.__cause__, RuntimeError)                     # the primary fault is preserved
    _assert_held(started, first.diagnostics, monkeypatch)


@pytest.mark.parametrize(("kill_raises", "wait_raises", "ends_after_kill", "faults", "termination"), [
    (OSError(errno.EPERM, "generated kill failure"), None, True, (("kill", "PermissionError"),), "observed"),
    (OSError(errno.EPERM, "generated kill failure"), None, False, (("kill", "PermissionError"),), "unknown"),
    (None, ChildProcessError("generated wait failure"), True, (("wait", "ChildProcessError"),), "unknown"),
], ids=["kill_error_then_observed", "kill_error_then_unknown", "wait_error"])
def test_a_cleanup_fault_is_recorded_and_never_turns_unknown_into_observed(monkeypatch, child_factory, kill_raises,
                                                                          wait_raises, ends_after_kill, faults,
                                                                          termination):
    _small_deadline(monkeypatch)
    child = FakeChild(eof=False, exits=False, ends_after_kill=ends_after_kill, kill_raises=kill_raises,
                      wait_raises=wait_raises)
    started = child_factory(child)
    failure = _failure()
    d = failure.diagnostics
    assert (d["stage"], d["cleanup_faults"], d["termination"]) == ("deadline", faults, termination)
    assert child.kills == 1 and len(child.waits) == 1                                  # one stop, never retried
    assert 0 <= child.waits[0] <= plan.TRACE_KILL_OBSERVE_S
    assert child.stdout.closed and child.stderr.closed
    if termination == "unknown":
        assert d["returncode"] is None
        _assert_held(started, d, monkeypatch)
    else:
        assert d["returncode"] == -9 and plan._HELD == []


def test_an_interruption_from_the_stop_leaves_the_end_unknown_held_and_re_raised(monkeypatch, child_factory):
    _small_deadline(monkeypatch)
    child = FakeChild(eof=False, exits=False, wait_raises=KeyboardInterrupt())
    started = child_factory(child)
    d = _interrupted()
    assert (d["stage"], d["cleanup_faults"], d["termination"], d["returncode"], d["pid"]) == (
        "deadline", (("wait", "KeyboardInterrupt"),), "unknown", None, FakeChild.pid)
    assert child.kills == 1 and len(child.waits) == 1 and child.stdout.closed and child.stderr.closed
    _assert_held(started, d, monkeypatch)


@pytest.mark.parametrize(("pipe", "exc"), [("stdout", OSError(errno.EIO, "generated close failure")),
                                           ("stderr", OSError(errno.EIO, "generated close failure")),
                                           ("stdout", KeyboardInterrupt())],
                         ids=["stdout_fault", "stderr_fault", "stdout_interruption"])
def test_a_pipe_close_fault_is_recorded_and_the_other_close_still_runs(monkeypatch, child_factory, pipe, exc):
    child = FakeChild(_listing())
    setattr(child, pipe, FaultyPipe(getattr(child, pipe), exc))
    child_factory(child)
    d = _failure().diagnostics if isinstance(exc, Exception) else _interrupted()
    assert (d["stage"], d["termination"], d["returncode"], d["hold"]) == ("finalize", "observed", 0, None)
    assert d["cleanup_faults"] == (("close_" + pipe, type(exc).__name__),)
    assert child.kills == 0 and child.stdout.closed and child.stderr.closed and plan._HELD == []


@pytest.mark.parametrize(("exc", "ends_after_kill", "termination"), [
    (ChildProcessError("generated exit wait failure"), True, "observed"),
    (KeyboardInterrupt(), True, "observed"),
    (KeyboardInterrupt(), False, "unknown"),
], ids=["fault_then_observed", "interruption_then_observed", "interruption_then_unknown"])
def test_a_fault_while_waiting_for_the_exit_stops_the_child_and_keeps_the_facts(monkeypatch, child_factory, exc,
                                                                               ends_after_kill, termination):
    child = FakeChild(_listing(), exit_raises=exc, ends_after_kill=ends_after_kill)
    started = child_factory(child)
    if isinstance(exc, Exception):
        failure = _failure()
        d = failure.diagnostics
        assert failure.__cause__ is exc
    else:
        d = _interrupted()
    assert (d["stage"], d["primary_fault"], d["termination"]) == ("exit", type(exc).__name__, termination)
    assert child.kills == 1 and child.waits[1:] == [plan.TRACE_KILL_OBSERVE_S]
    assert child.stdout.closed and child.stderr.closed
    if termination == "unknown":
        assert d["returncode"] is None
        _assert_held(started, d, monkeypatch)
    else:
        assert d["returncode"] == -9 and plan._HELD == []


def test_an_interruption_during_cleanup_is_re_raised_with_the_facts(monkeypatch, child_factory):
    _small_deadline(monkeypatch)
    child = FakeChild(eof=False, exits=False, kill_raises=KeyboardInterrupt())
    child_factory(child)
    with pytest.raises(KeyboardInterrupt) as caught:
        plan.candidate_import_trace()
    d = caught.value.trace_supervision
    assert (d["stage"], d["cleanup_faults"], d["termination"], d["returncode"]) == (
        "deadline", (("kill", "KeyboardInterrupt"),), "observed", -9)
    assert child.kills == 1 and child.stdout.closed and child.stderr.closed and plan._HELD == []


def test_an_interruption_while_collecting_stops_the_child_and_keeps_the_facts(monkeypatch, child_factory):
    _raising_read(monkeypatch, KeyboardInterrupt())
    child = FakeChild(b"generated")
    child_factory(child)
    with pytest.raises(KeyboardInterrupt) as caught:
        plan.candidate_import_trace()
    d = caught.value.trace_supervision
    assert (d["stage"], d["primary_fault"], d["termination"], d["returncode"]) == (
        "collect", "KeyboardInterrupt", "observed", -9)
    assert child.kills == 1 and child.waits == [plan.TRACE_KILL_OBSERVE_S]
    assert child.stdout.closed and child.stderr.closed


@pytest.mark.parametrize(("now", "ends_after_kill", "timeout", "overrun", "termination"), [
    (218.0, True, 2.0, False, "observed"),
    (221.0, True, 0.0, True, "observed"),
    (221.0, False, 0.0, True, "unknown"),
], ids=["two_seconds_left", "exhausted_then_observed", "exhausted_then_unknown"])
def test_the_stop_uses_only_the_time_left_before_the_one_deadline(monkeypatch, child_factory, now, ends_after_kill,
                                                                 timeout, overrun, termination):
    clock = [100.0]                                    # the deadline is 100 + TRACE_TIMEOUT_S = 220
    monkeypatch.setattr(plan, "_monotonic", lambda: clock[0])
    _raising_read(monkeypatch, RuntimeError("generated collector failure"), before=lambda: clock.__setitem__(0, now))
    child = FakeChild(b"generated", ends_after_kill=ends_after_kill)
    started = child_factory(child)
    failure = _failure()
    d = failure.diagnostics
    assert child.waits == [timeout] and d["observe_timeout_s"] == timeout
    assert (d["deadline_overrun"], d["termination"], d["stage"]) == (overrun, termination, "collect")
    if termination == "unknown":
        _assert_held(started, d, monkeypatch)
    else:
        assert d["returncode"] == -9 and plan._HELD == []


def test_a_child_that_cannot_start_refuses_with_its_start_fault(monkeypatch):
    def popen(argv, **kwargs):
        raise OSError("generated failure to start")

    monkeypatch.setattr(subprocess, "Popen", popen)
    failure = _failure()
    d = failure.diagnostics
    assert (d["stage"], d["primary_fault"], d["termination"], d["pid"], d["hold"]) == (
        "start", "OSError", "not_started", None, None)
    assert isinstance(failure.__cause__, OSError) and failure.reason == "trace_failed" and plan._HELD == []


@pytest.mark.parametrize("exc", [ValueError("generated start fault"), KeyboardInterrupt()],
                         ids=["other_fault", "interruption"])
def test_a_start_fault_popen_does_not_report_leaves_creation_unknown_and_holds(monkeypatch, exc):
    started = []

    def popen(argv, **kwargs):
        started.append(argv)
        raise exc

    monkeypatch.setattr(subprocess, "Popen", popen)
    if isinstance(exc, Exception):
        failure = _failure()
        d = failure.diagnostics
        assert failure.__cause__ is exc and failure.reason == "trace_held"
    else:
        d = _interrupted()
    assert (d["stage"], d["primary_fault"], d["pid"], d["returncode"], d["cleanup_faults"]) == (
        "start", type(exc).__name__, None, None, ())
    _assert_held(started, d, monkeypatch)


def test_a_platform_other_than_linux_refuses_before_any_child(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    monkeypatch.setattr(plan.sys, "platform", "win32")
    with pytest.raises(terms.RehearsalRefusal) as caught:
        plan.candidate_import_trace()
    assert caught.value.reason == "trace_unsupported"


# ---- the trace fence (D-F), with a generated fence under each test's own tmp_path; no process is started ----

def _fence_files() -> dict[str, bytes]:
    fence = Path(plan.TRACE_FENCE)
    return {path.name: path.read_bytes() for path in sorted(fence.iterdir())} if fence.is_dir() else {}


def _record(name: str) -> dict:
    raw = (Path(plan.TRACE_FENCE) / name).read_bytes()
    return terms.parse_strict(raw, limit=plan.TRACE_FENCE_RECORD_MAX, canonical=True)


def _trace_ok(child_factory) -> dict:
    child_factory(FakeChild(_listing()))
    return plan.candidate_import_trace()


def _refusal() -> terms.RehearsalRefusal:
    with pytest.raises(terms.RehearsalRefusal) as caught:
        plan.candidate_import_trace()
    return caught.value


def _failing_publish(monkeypatch, kind: str, error: BaseException, *, publish_first: bool = False,
                     partial: bool = False) -> None:
    """One generated publication fault for the record of ``kind``: before publication, or after the record was
    published in full (``publish_first``), optionally leaving a generated staging file (``partial``)."""
    def publish(fence, name, data):
        if name.endswith(f".{kind}.json"):
            if publish_first:
                REAL_PUBLISH(fence, name, data)
            if partial:
                (Path(plan.TRACE_FENCE) / f".{name}.generated.part").write_bytes(b"generated partial\n")
            raise error
        return REAL_PUBLISH(fence, name, data)

    monkeypatch.setattr(plan, "_fence_publish", publish)


def _snapshot():
    """The generated fence path as found: its type and mode, and each entry's bytes or type (never opening a FIFO)."""
    info = os.lstat(plan.TRACE_FENCE)
    if not stat.S_ISDIR(info.st_mode):
        return stat.S_IFMT(info.st_mode), Path(plan.TRACE_FENCE).read_bytes() if stat.S_ISREG(info.st_mode) else None
    entries = {}
    for name in sorted(os.listdir(plan.TRACE_FENCE)):
        entry = os.lstat(os.path.join(plan.TRACE_FENCE, name))
        entries[name] = (Path(plan.TRACE_FENCE, name).read_bytes() if stat.S_ISREG(entry.st_mode)
                         else stat.S_IFMT(entry.st_mode))
    return stat.S_IFMT(info.st_mode), stat.S_IMODE(info.st_mode), entries


def test_the_generated_fixture_replaces_only_its_own_state():
    assert plan._HELD is not REAL_HELD and REAL_FENCE == "/tmp/cxr_audit_trace_fence" != plan.TRACE_FENCE
    assert subprocess.Popen is _forbidden and plan._fence_publish is REAL_PUBLISH


def test_a_generated_unknown_end_never_touches_the_real_hold_or_fence(monkeypatch, child_factory):
    real_held, real_exists = list(REAL_HELD), os.path.lexists(REAL_FENCE)
    _small_deadline(monkeypatch)
    child_factory(FakeChild(eof=False, exits=False, ends_after_kill=False))
    assert _failure().reason == "trace_held" and _record("attempt-1.end.json")["termination"] == "unknown"
    assert list(REAL_HELD) == real_held and os.path.lexists(REAL_FENCE) == real_exists


def test_a_successful_trace_records_its_claim_child_and_end_in_the_fence(child_factory):
    _trace_ok(child_factory)
    files = _fence_files()
    assert sorted(files) == ["attempt-1.child.json", "attempt-1.claim.json", "attempt-1.end.json"]
    assert stat.S_IMODE(os.lstat(plan.TRACE_FENCE).st_mode) == 0o700
    assert all(stat.S_IMODE(os.lstat(Path(plan.TRACE_FENCE, name)).st_mode) == 0o600 for name in files)
    assert all(len(raw) <= plan.TRACE_FENCE_RECORD_MAX for raw in files.values())
    claim, child, end = (_record(f"attempt-1.{kind}.json") for kind in ("claim", "child", "end"))
    assert (claim["schema"], claim["attempt"], len(claim["nonce"])) == (plan.CLAIM_SCHEMA, 1, 32)
    assert claim["binding"] == plan._binding(plan._trace_argv())
    assert claim["binding"]["entries"] == list(plan.TRACE_ENTRIES)
    assert claim["binding"]["constants"] == {"trace_timeout_s": "120", "kill_observe_s": "5",
                                             "output_max": str(1 << 20), "max_attempts": "8"}
    assert [relative for relative, _ in claim["binding"]["source_files"]] == list(plan._BOUND_SOURCES)
    assert claim["process"]["pid"] == os.getpid() and set(claim["process"]) == set(plan._PROCESS_KEYS)
    assert child == {"schema": plan.CHILD_SCHEMA, "attempt": 1, "nonce": claim["nonce"], "pid": FakeChild.pid}
    assert (end["schema"], end["nonce"], end["termination"], end["returncode"], end["pid"]) == (
        plan.END_SCHEMA, claim["nonce"], "observed", 0, FakeChild.pid)
    assert (end["stage"], end["child_record"], end["observe_timeout_s"], end["cleanup_faults"]) == (
        None, "written", None, [])
    assert end["stderr_sha256"] == terms.sha256_hex(b"") and plan._HELD == []
    _trace_ok(child_factory)                           # the next attempt is allowed; every earlier record is kept
    again = _fence_files()
    assert {name: again[name] for name in files} == files and len(again) == 6
    assert _record("attempt-2.claim.json")["nonce"] != claim["nonce"]


def test_an_unknown_end_holds_a_fresh_process_and_the_cli_before_any_child(monkeypatch, child_factory, workdir,
                                                                          capsys):
    _small_deadline(monkeypatch)
    started = child_factory(FakeChild(eof=False, exits=False, ends_after_kill=False))
    assert _failure().reason == "trace_held"
    files = _fence_files()
    _new_process(monkeypatch)
    again = _failure()
    d = again.diagnostics
    assert (again.reason, d["stage"], d["held_attempt"], d["termination"], d["pid"]) == (
        "trace_held", "held", 1, "not_started", None)
    assert dict(d["held_by"]) == {"attempt": 1, "pid": FakeChild.pid, "termination": "unknown", "stage": "deadline"}
    assert len(started) == 1 and _fence_files() == files
    for trace in (["--trace-report", "trace.json"], []):  # a plan with no trace requested is held as well (F-6)
        _new_process(monkeypatch)
        monkeypatch.setattr(frame, "generated_weights_length", _forbidden)
        assert cli.main(["rehearsal", "--mode", "plan", *_write_terms(workdir), *trace]) == cli.EXIT_REFUSED
        first_line, facts_line, *rest = capsys.readouterr().err.split("\n")
        assert first_line == "rehearsal plan refused: trace_held" and rest == [""]
        assert facts_line.startswith("rehearsal trace facts: ") and len(facts_line.encode()) <= 2048
        facts = json.loads(facts_line.removeprefix("rehearsal trace facts: "))
        assert set(facts) == {*cli._TRACE_FACT_KEYS, "held", "cleanup_faults", "cleanup_fault_count"}
        assert (facts["stage"], facts["held_attempt"], facts["held"], facts["pid"]) == ("held", 1, True, None)
        assert len(started) == 1 and _fence_files() == files and os.listdir(workdir) == ["terms.json"]


def test_an_end_record_that_is_not_published_holds_even_an_observed_exit(monkeypatch, child_factory):
    _failing_publish(monkeypatch, "end", plan.FenceWriteError("open", False, OSError("generated")))
    child = FakeChild(_listing())
    started = child_factory(child)
    failure = _failure()
    d = failure.diagnostics
    assert (failure.reason, d["stage"], d["termination"], d["returncode"], d["fence_end"]) == (
        "trace_held", "fence_end", "observed", 0, "not_established")
    assert d["cleanup_faults"] == (("fence_end", "FenceWriteError"),) and plan._HELD == [d]
    assert sorted(_fence_files()) == ["attempt-1.child.json", "attempt-1.claim.json"]
    _new_process(monkeypatch)
    held_by = _failure().diagnostics["held_by"]
    assert dict(held_by) == {"attempt": 1, "pid": FakeChild.pid, "termination": "no_end", "stage": None}
    assert len(started) == 1 and child.kills == 0


def test_a_claim_without_a_child_or_an_end_holds_with_no_pid(monkeypatch):
    _failing_publish(monkeypatch, "end", plan.FenceWriteError("open", False, OSError("generated")))

    def popen(argv, **kwargs):
        raise ValueError("generated start fault")

    monkeypatch.setattr(subprocess, "Popen", popen)
    assert _failure().reason == "trace_held"
    assert sorted(_fence_files()) == ["attempt-1.claim.json"]
    _new_process(monkeypatch)
    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    held_by = _failure().diagnostics["held_by"]
    assert dict(held_by) == {"attempt": 1, "pid": None, "termination": "no_end", "stage": None}


@pytest.mark.parametrize("error", [plan.FenceWriteError("close", True, OSError("generated")), KeyboardInterrupt()],
                         ids=["close_fault", "interruption"])
def test_a_published_end_whose_publication_then_failed_releases_only_the_reader(monkeypatch, child_factory, error):
    _failing_publish(monkeypatch, "end", error, publish_first=True)
    child_factory(FakeChild(_listing()))
    if isinstance(error, Exception):
        failure = _failure()
        d = failure.diagnostics
        assert failure.reason == "trace_failed"                 # the trace itself still fails
    else:
        d = _interrupted()
    assert (d["stage"], d["fence_end"], d["termination"], d["returncode"], d["hold"]) == (
        "fence_end", "published_with_fault", "observed", 0, None)
    assert d["cleanup_faults"] == (("fence_end", type(error).__name__),) and plan._HELD == []
    end = _record("attempt-1.end.json")                         # its facts as observed before the publication
    assert (end["stage"], end["cleanup_faults"], end["termination"]) == (None, [], "observed")
    monkeypatch.setattr(plan, "_fence_publish", REAL_PUBLISH)
    _new_process(monkeypatch)
    _trace_ok(child_factory)                                    # the reader's end is known: attempt 2 may claim
    assert "attempt-2.end.json" in _fence_files()


def test_a_published_end_that_left_a_partial_is_not_established(monkeypatch, child_factory):
    _failing_publish(monkeypatch, "end", plan.FenceWriteError("dir_sync", True, OSError("generated")),
                     publish_first=True, partial=True)
    child_factory(FakeChild(_listing()))
    failure = _failure()
    d = failure.diagnostics
    assert (failure.reason, d["fence_end"], d["termination"], d["returncode"]) == (
        "trace_held", "not_established", "observed", 0)
    before = _snapshot()
    _new_process(monkeypatch)
    monkeypatch.setattr(plan, "_fence_publish", REAL_PUBLISH)
    assert _refusal().reason == "trace_fence_invalid" and _snapshot() == before      # the partial is never removed


def test_a_start_popen_reports_failed_releases_the_fence(monkeypatch, child_factory):
    def popen(argv, **kwargs):
        raise OSError("generated failure to start")

    monkeypatch.setattr(subprocess, "Popen", popen)
    assert _failure().reason == "trace_failed"
    end = _record("attempt-1.end.json")
    assert (end["termination"], end["stage"], end["pid"], end["child_record"], end["primary_fault"]) == (
        "not_started", "start", None, "not_attempted", "OSError")
    assert "attempt-1.child.json" not in _fence_files()
    _new_process(monkeypatch)
    _trace_ok(child_factory)
    assert "attempt-2.end.json" in _fence_files()


@pytest.mark.parametrize("publish_first", [False, True], ids=["before_publication", "after_publication"])
def test_a_child_record_that_cannot_be_written_stops_the_owned_child(monkeypatch, child_factory, publish_first):
    error = plan.FenceWriteError("close" if publish_first else "open", publish_first, OSError("generated"))
    _failing_publish(monkeypatch, "child", error, publish_first=publish_first)
    child = FakeChild(_listing())
    child_factory(child)
    failure = _failure()
    d = failure.diagnostics
    assert (failure.reason, d["stage"], d["primary_fault"], d["child_record"], d["termination"], d["returncode"]) == (
        "trace_failed", "child_record", "FenceWriteError", "failed", "observed", -9)
    assert failure.__cause__ is error and plan._HELD == []
    assert child.kills == 1 and child.stdout.closed and child.stderr.closed
    end = _record("attempt-1.end.json")
    assert (end["child_record"], end["pid"], end["stage"], end["termination"]) == (
        "failed", FakeChild.pid, "child_record", "observed")
    assert ("attempt-1.child.json" in _fence_files()) is publish_first
    monkeypatch.setattr(plan, "_fence_publish", REAL_PUBLISH)
    _new_process(monkeypatch)
    _trace_ok(child_factory)


@pytest.mark.parametrize(("error", "reason"), [
    (plan.FenceWriteError("link", False, FileExistsError("generated")), "trace_held"),
    (plan.FenceWriteError("write", False, OSError("generated")), "trace_fence_invalid"),
], ids=["claim_race", "claim_write_fault"])
def test_a_claim_that_cannot_be_written_refuses_before_any_child(monkeypatch, error, reason):
    _failing_publish(monkeypatch, "claim", error)
    with pytest.raises(plan.TraceFailure) as caught:
        plan.candidate_import_trace()
    d = caught.value.diagnostics
    assert (caught.value.reason, d["stage"], d["termination"], d["pid"], d["fence_end"], d["fence_claim"]) == (
        reason, "claim_record", "not_started", None, None, "failed_unpublished")
    assert caught.value.__cause__ is error and plan._HELD == [d] and _fence_files() == {}


def test_a_fence_record_is_published_exclusively_and_never_replaced():
    fence = plan._fence_open(create=True)
    try:
        plan._fence_publish(fence, "attempt-1.claim.json", b"generated first\n")
        with pytest.raises(plan.FenceWriteError) as caught:
            plan._fence_publish(fence, "attempt-1.claim.json", b"generated second\n")
    finally:
        os.close(fence.fd)
    assert (caught.value.step, caught.value.published, caught.value.cause) == ("link", False, "FileExistsError")
    names = sorted(os.listdir(plan.TRACE_FENCE))
    assert (Path(plan.TRACE_FENCE) / "attempt-1.claim.json").read_bytes() == b"generated first\n"
    assert len(names) == 2 and names[0].startswith(".attempt-1.claim.json.") and names[0].endswith(".part")


def _make(mode: int = 0o700) -> Path:
    os.mkdir(plan.TRACE_FENCE, mode)
    os.chmod(plan.TRACE_FENCE, mode)
    return Path(plan.TRACE_FENCE)


def _many(tmp_path):
    fence = _make()
    for number in range(plan.TRACE_FENCE_MAX_NAMES + 1):
        (fence / f"generated-{number:02d}").write_bytes(b"x")


def _over_total(tmp_path):
    fence = _make()
    for number in range(1, 7):
        for kind in ("claim", "child", "end"):
            (fence / f"attempt-{number}.{kind}.json").write_bytes(b"x" * 3700)


def _linked(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    os.symlink(elsewhere, plan.TRACE_FENCE)


STRUCTURAL = {
    "linked_directory": _linked,
    "regular_file": lambda tmp_path: Path(plan.TRACE_FENCE).write_bytes(b"generated\n"),
    "open_to_others": lambda tmp_path: _make(0o755),
    "unexpected_name": lambda tmp_path: (_make() / "generated.txt").write_bytes(b"generated\n"),
    "staging_partial": lambda tmp_path: (_make() / ".attempt-1.claim.json.1.generated.part").write_bytes(b"x"),
    "fifo_record": lambda tmp_path: os.mkfifo(_make() / "attempt-1.claim.json"),
    "oversized_record": lambda tmp_path: (_make() / "attempt-1.claim.json").write_bytes(b"x" * 4097),
    "records_over_total": _over_total,
    "end_without_claim": lambda tmp_path: (_make() / "attempt-1.end.json").write_bytes(b"{}\n"),
    "attempt_beyond_max": lambda tmp_path: (_make() / "attempt-9.claim.json").write_bytes(b"{}\n"),
    "too_many_entries": _many,
}


@pytest.mark.parametrize("case", sorted(STRUCTURAL))
def test_a_fence_that_is_not_exactly_the_expected_directory_refuses_before_any_child(tmp_path, case):
    STRUCTURAL[case](tmp_path)
    before = _snapshot()
    refusal = _refusal()
    assert refusal.reason == "trace_fence_invalid" and plan._HELD == [] and _snapshot() == before
    with pytest.raises(terms.RehearsalRefusal) as caught:   # the plan's read-only check refuses the same
        plan._fence_precheck(for_trace=False)
    assert caught.value.reason == "trace_fence_invalid" and _snapshot() == before
    if case == "too_many_entries":
        assert "too many" in str(refusal)


def _rewrite(name: str, change) -> None:
    """Change the generated fence's own record and re-encode it canonically."""
    path = Path(plan.TRACE_FENCE) / name
    record = terms.parse_strict(path.read_bytes(), limit=plan.TRACE_FENCE_RECORD_MAX, canonical=True)
    change(record)
    path.write_bytes(terms.canonical_bytes(record, newline=True))


def _replace_bytes(name: str, old: bytes, new: bytes) -> None:
    path = Path(plan.TRACE_FENCE) / name
    raw = path.read_bytes()
    assert raw.count(old) >= 1
    path.write_bytes(raw.replace(old, new, 1))


def _shift_attempt(monkeypatch):
    for kind in ("claim", "child", "end"):
        os.rename(Path(plan.TRACE_FENCE) / f"attempt-1.{kind}.json", Path(plan.TRACE_FENCE) / f"attempt-2.{kind}.json")


HISTORY = {
    "not_canonical": lambda monkeypatch: _replace_bytes("attempt-1.end.json", b",", b", "),
    "float_value": lambda monkeypatch: _replace_bytes("attempt-1.end.json", b'"stderr_bytes":0', b'"stderr_bytes":0.0'),
    "missing_key": lambda monkeypatch: _rewrite("attempt-1.end.json", lambda r: r.pop("child_record")),
    "nonce_mismatch": lambda monkeypatch: _rewrite("attempt-1.end.json", lambda r: r.update(nonce="0" * 32)),
    "pid_mismatch": lambda monkeypatch: _rewrite("attempt-1.end.json", lambda r: r.update(pid=FakeChild.pid + 1)),
    "observed_without_exit": lambda monkeypatch: _rewrite("attempt-1.end.json", lambda r: r.update(returncode=None)),
    "boolean_attempt": lambda monkeypatch: _rewrite("attempt-1.child.json", lambda r: r.update(attempt=True)),
    "padded_timeout": lambda monkeypatch: _rewrite("attempt-1.end.json", lambda r: r.update(observe_timeout_s="5.00")),
    "unknown_stage": lambda monkeypatch: _rewrite("attempt-1.end.json", lambda r: r.update(stage="held")),
    "success_with_a_fault": lambda monkeypatch: _rewrite(
        "attempt-1.end.json", lambda r: r.update(primary_fault="OSError")),
    "overrun_without_its_flag": lambda monkeypatch: _rewrite("attempt-1.end.json", lambda r: r.update(stage="overrun")),
    "observed_at_the_start_stage": lambda monkeypatch: _rewrite(
        "attempt-1.end.json", lambda r: r.update(stage="start", primary_fault="OSError")),
    "attempt_gap": _shift_attempt,
    "binding_changed": lambda monkeypatch: monkeypatch.setattr(plan, "TRACE_TIMEOUT_S", 119),
    "source_root_changed": lambda monkeypatch: _rewrite(
        "attempt-1.claim.json", lambda r: r["binding"].update(source_root="/generated")),
}


@pytest.mark.parametrize("case", sorted(HISTORY))
def test_a_history_that_is_not_exact_and_consistent_refuses_before_any_child(monkeypatch, child_factory, case):
    _trace_ok(child_factory)
    HISTORY[case](monkeypatch)
    before = _snapshot()
    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    _new_process(monkeypatch)
    assert _refusal().reason == "trace_fence_invalid" and _snapshot() == before and plan._HELD == []


def test_a_fence_with_no_attempt_left_refuses(monkeypatch, child_factory):
    for _ in range(plan.TRACE_FENCE_MAX_ATTEMPTS):
        _trace_ok(child_factory)
    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    assert _refusal().reason == "trace_fence_full" and len(_fence_files()) == plan.TRACE_FENCE_MAX_NAMES


def test_a_deadline_spent_by_the_fence_work_refuses_before_any_child(monkeypatch, child_factory):
    readings = [100.0]                                 # the anchor, then every later reading at 300 (deadline 220)

    def monotonic():
        value = readings[0]
        readings[0] = 300.0
        return value

    monkeypatch.setattr(plan, "_monotonic", monotonic)
    failure = _failure()
    d = failure.diagnostics
    assert (failure.reason, d["stage"], d["termination"], d["pid"], d["primary_fault"], d["fence_end"]) == (
        "trace_failed", "pre_start_deadline", "not_started", None, None, "published")
    assert failure.__cause__ is None and plan._HELD == []
    end = _record("attempt-1.end.json")
    assert (end["termination"], end["stage"], end["primary_fault"], end["deadline_overrun"]) == (
        "not_started", "pre_start_deadline", None, True)
    monkeypatch.setattr(plan, "_monotonic", time.monotonic)
    _trace_ok(child_factory)                           # a truthful no-start end releases the fence


# ---- an overrun observed only at the end (D-O) ----

@pytest.mark.parametrize(("final", "refused"), [(230.0, True), (219.999, False)], ids=["final_overrun", "within"])
def test_an_overrun_observed_only_at_the_end_refuses_and_publishes_nothing(monkeypatch, child_factory, workdir, capsys,
                                                                          final, refused):
    clock = [100.0]                                    # the deadline is 100 + TRACE_TIMEOUT_S = 220
    monkeypatch.setattr(plan, "_monotonic", lambda: clock[0])
    real_finalize = plan._finalize

    def finalize(child, selector, fault):
        clock[0] = final                               # the finalization crosses, or nearly reaches, the deadline
        real_finalize(child, selector, fault)

    monkeypatch.setattr(plan, "_finalize", finalize)
    monkeypatch.setattr(frame, "generated_weights_length", lambda fit: len(WEIGHTS))
    _no_operation(monkeypatch)
    child = FakeChild(_listing())
    child_factory(child)
    code = cli.main(["rehearsal", "--mode", "plan", *_write_terms(workdir), "--trace-report", "trace.json"])
    err = capsys.readouterr().err
    assert child.kills == 0 and plan._HELD == []
    end = _record("attempt-1.end.json")
    if refused:
        assert code == cli.EXIT_REFUSED and err.startswith("rehearsal plan refused: trace_failed\n")
        facts = json.loads(err.split("\n")[1].removeprefix("rehearsal trace facts: "))
        assert (facts["stage"], facts["termination"], facts["returncode"], facts["pid"], facts["held"]) == (
            "overrun", "observed", 0, FakeChild.pid, False)
        assert facts["deadline_overrun"] is True and os.listdir(workdir) == ["terms.json"]
        assert (end["stage"], end["deadline_overrun"], end["termination"]) == ("overrun", True, "observed")
    else:
        assert code == 0 and err == "" and sorted(os.listdir(workdir)) == ["terms.json", "trace.json"]
        assert (end["stage"], end["deadline_overrun"], end["termination"]) == (None, False, "observed")


# ---- held-descriptor, publisher and self-check cases (0918 static review) ----

def _move_fence_after(monkeypatch, kind: str) -> None:
    """Replace the generated fence path by a new private directory right after the record of ``kind`` is published."""
    def publish(fence, name, data):
        REAL_PUBLISH(fence, name, data)
        if name.endswith(f".{kind}.json"):
            os.rename(plan.TRACE_FENCE, plan.TRACE_FENCE + ".moved")
            os.mkdir(plan.TRACE_FENCE, 0o700)

    monkeypatch.setattr(plan, "_fence_publish", publish)


def test_a_fence_replaced_after_the_claim_holds_before_any_child(monkeypatch):
    _move_fence_after(monkeypatch, "claim")
    failure = _failure()
    d = failure.diagnostics
    assert (failure.reason, d["stage"], d["termination"], d["pid"], d["fence_claim"], d["fence_end"]) == (
        "trace_held", "pre_start_fence", "not_started", None, "published", "not_established")
    assert d["cleanup_faults"] == (("fence_path", "FenceReplaced"),) and plan._HELD == [d]
    assert os.listdir(plan.TRACE_FENCE) == []
    assert sorted(os.listdir(plan.TRACE_FENCE + ".moved")) == ["attempt-1.claim.json", "attempt-1.end.json"]


def test_a_fence_replaced_after_the_end_was_published_holds_an_observed_exit(monkeypatch, child_factory):
    _move_fence_after(monkeypatch, "end")
    started = child_factory(FakeChild(_listing()))
    failure = _failure()
    d = failure.diagnostics
    assert (failure.reason, d["stage"], d["termination"], d["returncode"], d["fence_end"]) == (
        "trace_held", "fence_end", "observed", 0, "not_established")
    assert d["cleanup_faults"] == (("fence_path", "FenceReplaced"),) and plan._HELD == [d] and len(started) == 1


def test_missing_held_directory_capabilities_refuse_and_create_nothing(monkeypatch):
    monkeypatch.setattr(plan, "_fence_capable", lambda: False)
    assert _refusal().reason == "trace_fence_invalid"
    assert not os.path.lexists(plan.TRACE_FENCE) and plan._HELD == []


@pytest.mark.parametrize("swap", ["fifo", "regular_file"])
def test_a_record_replaced_between_its_observation_and_its_open_refuses_without_blocking(swap):
    fence = plan._fence_open(create=True)
    try:
        path = Path(plan.TRACE_FENCE) / "attempt-1.claim.json"
        path.write_bytes(b"generated\n")
        info = os.stat(path.name, dir_fd=fence.fd, follow_symlinks=False)
        other = Path(plan.TRACE_FENCE) / "generated.swap"     # made while the original exists: a new inode
        if swap == "fifo":
            os.mkfifo(other, 0o600)
        else:
            other.write_bytes(b"generated\n")
        os.replace(other, path)
        with pytest.raises(terms.RehearsalRefusal) as caught:
            plan._fence_read(fence, path.name, info)
    finally:
        os.close(fence.fd)
    assert caught.value.reason == "trace_fence_invalid"


def _os_fault(monkeypatch, name: str, when) -> None:
    """One generated fault of the named os call whenever ``when`` accepts its positional arguments."""
    real = getattr(os, name)

    def call(*args, **kwargs):
        if when(*args):
            raise OSError(errno.EIO, f"generated {name} failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(os, name, call)


def _is_file(fd) -> bool:
    return stat.S_ISREG(os.fstat(fd).st_mode)


def _is_dir(fd) -> bool:
    return stat.S_ISDIR(os.fstat(fd).st_mode)


PUBLISH_FAULTS = {
    "file_sync": ("fsync", _is_file, "fsync", False),
    "link": ("link", lambda *args: True, "link", False),
    "dir_sync": ("fsync", _is_dir, "dir_sync", True),
    "cleanup": ("unlink", lambda *args: True, "cleanup", True),
}


@pytest.mark.parametrize("case", sorted(PUBLISH_FAULTS))
def test_a_real_publication_fault_names_its_step_and_keeps_the_staging_file(monkeypatch, case):
    name, when, step, published = PUBLISH_FAULTS[case]
    fence = plan._fence_open(create=True)
    _os_fault(monkeypatch, name, when)
    try:
        with pytest.raises(plan.FenceWriteError) as caught:
            plan._fence_publish(fence, "attempt-1.claim.json", b"generated\n")
    finally:
        os.close(fence.fd)
    assert (caught.value.step, caught.value.published, caught.value.cause) == (step, published, "OSError")
    names = os.listdir(plan.TRACE_FENCE)
    assert ("attempt-1.claim.json" in names) is published
    assert len([n for n in names if n.startswith(".attempt-1.claim.json.") and n.endswith(".part")]) == 1


def test_a_claim_published_before_its_publication_failed_holds_and_says_so(monkeypatch):
    real_fsync = os.fsync
    _os_fault(monkeypatch, "fsync", _is_dir)
    with pytest.raises(plan.TraceFailure) as caught:
        plan.candidate_import_trace()
    d = caught.value.diagnostics
    assert (caught.value.reason, d["stage"], d["fence_claim"], d["pid"], d["fence_end"]) == (
        "trace_fence_invalid", "claim_record", "failed_published", None, None)
    assert plan._HELD == [d] and "attempt-1.claim.json" in _fence_files()
    monkeypatch.setattr(os, "fsync", real_fsync)
    _new_process(monkeypatch)
    assert _refusal().reason == "trace_fence_invalid"         # its staging file is kept: nothing is released


class NoStatusChild(FakeChild):
    """A generated child whose exit wait returns something that is not an exit status."""

    def wait(self, timeout=None):
        if not self.kills:
            self.waits.append(timeout)
            return None
        return super().wait(timeout)


def test_an_exit_wait_without_an_exit_status_is_never_an_observed_end(child_factory):
    child = NoStatusChild(_listing())
    child_factory(child)
    failure = _failure()
    d = failure.diagnostics
    assert (failure.reason, d["stage"], d["primary_fault"], d["termination"], d["returncode"]) == (
        "trace_failed", "exit", "ReturnCodeInvalid", "observed", -9)
    assert child.kills == 1 and plan._HELD == []
    assert _record("attempt-1.end.json")["primary_fault"] == "ReturnCodeInvalid"


def test_an_end_record_its_reader_would_refuse_is_never_published(monkeypatch, child_factory):
    monkeypatch.setattr(plan, "_end_ok", lambda *args: False)
    started = child_factory(FakeChild(_listing()))
    failure = _failure()
    d = failure.diagnostics
    assert (failure.reason, d["stage"], d["termination"], d["fence_end"]) == (
        "trace_held", "fence_end", "observed", "not_established")
    assert d["cleanup_faults"] == (("fence_end", "EndInconsistent"),) and plan._HELD == [d]
    assert sorted(_fence_files()) == ["attempt-1.child.json", "attempt-1.claim.json"] and len(started) == 1


def test_a_no_start_end_that_reports_output_refuses(monkeypatch):
    readings = [100.0]                                 # the anchor, then every later reading at 300 (deadline 220)

    def monotonic():
        value = readings[0]
        readings[0] = 300.0
        return value

    monkeypatch.setattr(plan, "_monotonic", monotonic)
    assert _failure().diagnostics["stage"] == "pre_start_deadline"
    _rewrite("attempt-1.end.json", lambda r: r.update(stdout_bytes=1))
    monkeypatch.setattr(plan, "_monotonic", time.monotonic)
    _new_process(monkeypatch)
    assert _refusal().reason == "trace_fence_invalid"


# ---- whole-fence release, present records and the late deadline (1022 R-1 to R-3) ----

@pytest.mark.parametrize("publish_first", [False, True], ids=["before_publication", "after_publication"])
def test_a_child_record_partial_holds_even_after_a_clean_end_publication(monkeypatch, child_factory, publish_first):
    error = plan.FenceWriteError("close" if publish_first else "write", publish_first, OSError("generated"))
    _failing_publish(monkeypatch, "child", error, publish_first=publish_first, partial=True)
    child = FakeChild(_listing())
    started = child_factory(child)
    failure = _failure()
    d = failure.diagnostics
    assert (failure.reason, d["stage"], d["primary_fault"], d["child_record"], d["termination"], d["returncode"]) == (
        "trace_held", "child_record", "FenceWriteError", "failed", "observed", -9)
    assert (d["fence_end"], d["cleanup_faults"]) == ("not_established", (("fence_end", "FenceInvalid"),))
    assert failure.__cause__ is error and plan._HELD == [d]
    assert child.kills == 1 and child.stdout.closed and child.stderr.closed
    files = _fence_files()
    assert ".attempt-1.child.json.generated.part" in files and "attempt-1.end.json" in files
    assert ("attempt-1.child.json" in files) is publish_first
    before = _snapshot()
    monkeypatch.setattr(plan, "_fence_publish", REAL_PUBLISH)
    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    _new_process(monkeypatch)
    assert _refusal().reason == "trace_fence_invalid" and _snapshot() == before and len(started) == 1


def _no_start_then_null_child(monkeypatch, child_factory) -> None:
    readings = [100.0]                                 # the anchor, then every later reading at 300 (deadline 220)

    def monotonic():
        value = readings[0]
        readings[0] = 300.0
        return value

    monkeypatch.setattr(plan, "_monotonic", monotonic)
    assert _failure().diagnostics["termination"] == "not_started"
    monkeypatch.setattr(plan, "_monotonic", time.monotonic)
    (Path(plan.TRACE_FENCE) / "attempt-1.child.json").write_bytes(b"null\n")


def _success_then_null_end(monkeypatch, child_factory) -> None:
    _trace_ok(child_factory)
    (Path(plan.TRACE_FENCE) / "attempt-1.end.json").write_bytes(b"null\n")


PRESENT_NULL = {"null_child_with_a_no_start_end": _no_start_then_null_child, "null_end": _success_then_null_end}


@pytest.mark.parametrize("case", sorted(PRESENT_NULL))
def test_a_present_null_record_is_invalid_and_never_an_absent_record(monkeypatch, child_factory, workdir, capsys,
                                                                     case):
    PRESENT_NULL[case](monkeypatch, child_factory)
    before = _snapshot()
    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    _new_process(monkeypatch)
    assert _refusal().reason == "trace_fence_invalid" and plan._HELD == []
    monkeypatch.setattr(frame, "generated_weights_length", _forbidden)
    capsys.readouterr()
    assert cli.main(["rehearsal", "--mode", "plan", *_write_terms(workdir)]) == cli.EXIT_REFUSED
    assert capsys.readouterr().err == "rehearsal plan refused: trace_fence_invalid\n"
    assert _snapshot() == before and os.listdir(workdir) == ["terms.json"]


@pytest.mark.parametrize(("final", "refused"), [(230.0, True), (219.999, False)], ids=["late_end_record", "within"])
def test_an_overrun_during_the_end_record_refuses_and_keeps_both_observations(monkeypatch, child_factory, workdir,
                                                                             capsys, final, refused):
    clock = [100.0]                                    # the deadline is 100 + TRACE_TIMEOUT_S = 220
    monkeypatch.setattr(plan, "_monotonic", lambda: clock[0])

    def publish(fence, name, data):
        REAL_PUBLISH(fence, name, data)
        if name.endswith(".end.json"):
            clock[0] = final                           # the end record's publication crosses, or nearly reaches, it

    monkeypatch.setattr(plan, "_fence_publish", publish)
    monkeypatch.setattr(frame, "generated_weights_length", lambda fit: len(WEIGHTS))
    _no_operation(monkeypatch)
    child = FakeChild(_listing())
    child_factory(child)
    code = cli.main(["rehearsal", "--mode", "plan", *_write_terms(workdir), "--trace-report", "trace.json"])
    err = capsys.readouterr().err
    end = _record("attempt-1.end.json")                # its own pre-publication observation, never rewritten
    assert child.kills == 0 and plan._HELD == [] and (end["stage"], end["deadline_overrun"]) == (None, False)
    if refused:
        assert code == cli.EXIT_REFUSED and err.startswith("rehearsal plan refused: trace_failed\n")
        facts = json.loads(err.split("\n")[1].removeprefix("rehearsal trace facts: "))
        assert (facts["stage"], facts["deadline_overrun"], facts["termination"], facts["returncode"]) == (
            "overrun", True, "observed", 0)
        assert (facts["fence_end"], facts["held"]) == ("published", False) and os.listdir(workdir) == ["terms.json"]
    else:
        assert code == 0 and err == "" and sorted(os.listdir(workdir)) == ["terms.json", "trace.json"]


# ---- the child's context (B4 of the 1757 ruling): legacy without the selector, one checked owner context with it ----

CONTEXT_INSTANCE = "generated-1"
CONTEXT_SELECTOR = ("CXR_TRACE_CHILD_CONTEXT", "cxr_audit.trace_child_context/1")
CONTEXT_FIXED = ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED", "PYTHONNOUSERSITE")
CONTEXT_TMP = (("MPLCONFIGDIR", "mpl"), ("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
               ("XDG_RUNTIME_DIR", "runtime"))
CONTEXT_CACHE = (("XDG_CACHE_HOME", "xdg"), ("UV_CACHE_DIR", "uv"), ("TORCH_HOME", "torch"), ("RUFF_CACHE_DIR", "ruff"))
CONTEXT_KEYS = ("TMPDIR", "TMP", "TEMP", "HOME", *(key for key, _ in CONTEXT_TMP), *(key for key, _ in CONTEXT_CACHE))
SENTINELS = {"GENERATED_SENTINEL_SECRET": "generated-not-a-secret", "HTTPS_PROXY": "http://generated.invalid:1",
             "LD_PRELOAD": "/generated/none.so", "PYTHONSTARTUP": "/generated/startup.py",
             "PYTHONHOME": "/generated/home", "GIT_CONFIG_GLOBAL": "/generated/gitconfig", "OMP_NUM_THREADS": "64",
             "CUDA_VISIBLE_DEVICES": "0"}


def _external(value) -> bytes:
    """The bootstrap's record encoding, written here independently of the module under test."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def _private(path: Path, mode: int = 0o700) -> Path:
    path.mkdir()
    path.chmod(mode)                                   # independent of the umask
    return path


def _owner_context(tmp_path, monkeypatch, *, home: str = "root", pid: int | None = None,
                   program: str = "generated") -> dict[str, str]:
    """A generated owner context under tmp_path, laid out as the external bootstrap lays one out, with the module's
    fixed bases replaced for this test only; sets the selector and the twelve values and returns the values."""
    pid = os.getpid() if pid is None else pid
    leaf = f"worker_{'a' * 32}_gw0_{pid}"
    bases = {root: _private(tmp_path / f"base_{root}") for root in ("tmp", "cache", "root")}
    monkeypatch.setattr(plan, "CHILD_CONTEXT_BASES", {root: str(path) for root, path in bases.items()})
    binding = {"profile": "author8", "instance": CONTEXT_INSTANCE, "source": "generated", "program": program,
               "writer": "controller_setup"}
    owner = {"binding": binding, "role": "worker", "runuid": "a" * 32, "workerid": "gw0", "pid": pid}
    owners = {}
    for root in ("tmp", "cache", "root") if home == "root" else ("tmp", "cache"):
        top = _private(bases[root] / f"cxr_{CONTEXT_INSTANCE}")
        (top / "binding").write_bytes(_external(binding))
        owners[root] = _private(top / leaf)
        (owners[root] / "owner").write_bytes(_external(owner))
    values = dict.fromkeys(("TMPDIR", "TMP", "TEMP"), str(owners["tmp"] / "tmp"))
    values.update({key: str(owners["tmp"] / name) for key, name in CONTEXT_TMP})
    values.update({key: str(owners["cache"] / name) for key, name in CONTEXT_CACHE})
    values["HOME"] = str(owners[home] / "home")
    for value in sorted(set(values.values())):
        _private(Path(value))
    monkeypatch.setenv(*CONTEXT_SELECTOR)
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return values


def _child_env(child_factory) -> dict[str, str]:
    """The environment the one generated child is started with (no process is started)."""
    root = plan._source_root()
    started = child_factory(FakeChild(_listing(["cxr_audit.cloud.rehearsal_app",
                                                str(root / "cxr_audit" / "cloud" / "rehearsal_app.py")])))
    plan.candidate_import_trace()
    [(argv, kwargs)] = started
    assert argv[:3] == [sys.executable, "-B", "-c"] and tuple(argv[4:]) == plan.TRACE_ENTRIES and kwargs["cwd"] == root
    assert plan._HELD == []
    return kwargs["env"]


def _fixed() -> dict[str, str]:
    return {"PYTHONPATH": str(plan._source_root()), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
            "PYTHONNOUSERSITE": "1"}


def _context_refused(reason: str) -> None:
    """A refusal before any fence work or child: the default Popen stand-in is never reached, no fence exists and
    nothing is held."""
    with pytest.raises(terms.RehearsalRefusal) as caught:
        plan.candidate_import_trace()
    assert type(caught.value) is terms.RehearsalRefusal and caught.value.reason == reason
    assert plan._HELD == [] and not os.path.lexists(plan.TRACE_FENCE)


def test_the_context_contract_is_finite_and_disjoint_from_the_fixed_values():
    assert (plan.CHILD_CONTEXT_KEY, plan.CHILD_CONTEXT_CONTRACT) == CONTEXT_SELECTOR
    assert plan.CHILD_CONTEXT_KEYS == CONTEXT_KEYS and len(set(CONTEXT_KEYS)) == 12
    assert not set(CONTEXT_KEYS) & {*CONTEXT_FIXED, plan.CHILD_CONTEXT_KEY}
    assert dict(plan.CHILD_CONTEXT_BASES) == {"tmp": "/tmp", "cache": "/cache", "root": "/root"}


@pytest.mark.parametrize("home", ["root", "tmp"])
def test_a_checked_owner_context_reaches_the_child_exactly_with_the_fixed_values_last(tmp_path, monkeypatch,
                                                                                    child_factory, home):
    values = _owner_context(tmp_path, monkeypatch, home=home)
    for key, value in SENTINELS.items():
        monkeypatch.setenv(key, value)
    for key in CONTEXT_FIXED:
        monkeypatch.setenv(key, "generated-override")  # an inherited fixed value never replaces the fixed one
    assert _child_env(child_factory) == {**values, **_fixed()}


def test_without_the_selector_the_child_keeps_the_legacy_four_keys_whatever_else_is_set(tmp_path, monkeypatch,
                                                                                        child_factory):
    _owner_context(tmp_path, monkeypatch)
    monkeypatch.delenv(CONTEXT_SELECTOR[0])
    for key, value in SENTINELS.items():
        monkeypatch.setenv(key, value)
    assert _child_env(child_factory) == _fixed()


@pytest.mark.parametrize("selector", ["", "1", "true", "cxr_audit.trace_child_context/2",
                                      "cxr_audit.trace_child_context/1 ", "legacy_four_key"])
def test_a_selector_that_is_not_the_contract_refuses(tmp_path, monkeypatch, selector):
    _owner_context(tmp_path, monkeypatch)
    monkeypatch.setenv(CONTEXT_SELECTOR[0], selector)
    _context_refused("trace_context_invalid")


@pytest.mark.parametrize("how", ["absent", "empty"])
@pytest.mark.parametrize("key", CONTEXT_KEYS)
def test_a_partial_owner_context_refuses_and_never_falls_back(tmp_path, monkeypatch, key, how):
    _owner_context(tmp_path, monkeypatch)
    if how == "absent":
        monkeypatch.delenv(key)
    else:
        monkeypatch.setenv(key, "")
    _context_refused("trace_context_invalid")


@pytest.mark.parametrize(("key", "bend"), [
    ("TMP", lambda values: values["TMPDIR"] + "/other"),
    ("TEMP", lambda values: values["MPLCONFIGDIR"]),
    ("MPLCONFIGDIR", lambda values: values["MPLCONFIGDIR"] + "/other"),
    ("XDG_CACHE_HOME", lambda values: values["TORCH_HOME"]),
    ("HOME", lambda values: values["TMPDIR"]),
    ("UV_CACHE_DIR", lambda values: "relative/uv"),
    ("RUFF_CACHE_DIR", lambda values: values["RUFF_CACHE_DIR"].replace("/ruff", "/./ruff")),
    ("TORCH_HOME", lambda values: values["TORCH_HOME"] + "/" + "x" * 600),
    ("TMPDIR", lambda values: values["TMPDIR"] + "/"),
], ids=["tmp_differs", "temp_elsewhere", "mpl_elsewhere", "cache_swapped", "home_elsewhere", "relative",
        "dot_component", "too_long", "trailing_slash"])
def test_a_malformed_owner_context_refuses(tmp_path, monkeypatch, key, bend):
    values = _owner_context(tmp_path, monkeypatch)
    monkeypatch.setenv(key, bend(values))
    _context_refused("trace_context_invalid")


def _tmp_owner(values) -> Path:
    return Path(values["TMPDIR"]).parent


def _cache_owner(values) -> Path:
    return Path(values["UV_CACHE_DIR"]).parent


def _rewrite_context_record(path: Path, **changes) -> None:
    path.write_bytes(_external({**json.loads(path.read_bytes()), **changes}))


def _relink(path: Path) -> None:
    """Replace a directory by a link to another private directory of this user."""
    other = _private(path.with_name(path.name + "-other"))
    path.rmdir()
    path.symlink_to(other)


FOREIGN = {
    "owner_of_another_pid": lambda values: _rewrite_context_record(_tmp_owner(values) / "owner", pid=os.getpid() + 1),
    "owner_of_another_role": lambda values: _rewrite_context_record(_cache_owner(values) / "owner", role="controller"),
    "binding_of_another_program": lambda values: _rewrite_context_record(_cache_owner(values).parent / "binding", program="other"),
    "binding_of_another_instance": lambda values: _rewrite_context_record(_tmp_owner(values).parent / "binding", instance="other"),
    "owner_not_canonical": lambda values: (_tmp_owner(values) / "owner").write_bytes(
        json.dumps(json.loads((_tmp_owner(values) / "owner").read_bytes()), indent=1).encode()),
    "owner_absent": lambda values: (_cache_owner(values) / "owner").unlink(),
    "leaf_open_to_others": lambda values: _cache_owner(values).chmod(0o755),
    "value_is_a_link": lambda values: _relink(Path(values["MPLCONFIGDIR"])),
    "value_absent": lambda values: Path(values["TORCH_HOME"]).rmdir(),
}


@pytest.mark.parametrize("case", sorted(FOREIGN))
def test_a_foreign_or_unbacked_owner_context_refuses(tmp_path, monkeypatch, case):
    values = _owner_context(tmp_path, monkeypatch)
    FOREIGN[case](values)
    _context_refused("trace_context_invalid")


@pytest.mark.parametrize("held", [False, True], ids=["no_hold", "held"])
@pytest.mark.parametrize("record", [b"[" * 2000 + b"]" * 2000 + b"\n", b'{"a":[[[[1]]]]}\n'],
                         ids=["nested_4001_bytes", "depth_5"])
def test_a_too_deeply_nested_record_refuses_with_no_child_no_fence_and_an_unchanged_hold(tmp_path, monkeypatch,
                                                                                        record, held):
    values = _owner_context(tmp_path, monkeypatch)
    (_tmp_owner(values) / "owner").write_bytes(record)
    before = [plan._frozen(plan._facts("in_flight", termination="unknown", hold=plan.TRACE_HOLD, attempt=1))]
    before = before if held else []
    plan._HELD.extend(before)
    with pytest.raises(terms.RehearsalRefusal) as caught:
        plan.candidate_import_trace()
    assert type(caught.value) is terms.RehearsalRefusal and caught.value.reason == "trace_context_invalid"
    assert plan._HELD == before and not os.path.lexists(plan.TRACE_FENCE)


def test_brackets_inside_record_strings_are_not_nesting(tmp_path, monkeypatch, child_factory):
    values = _owner_context(tmp_path, monkeypatch, program="[[[[[[{{{{generated\"]]")
    assert _child_env(child_factory) == {**values, **_fixed()}


def test_the_owner_context_of_another_process_is_stale(tmp_path, monkeypatch):
    _owner_context(tmp_path, monkeypatch, pid=os.getpid() + 1)
    _context_refused("trace_context_stale")


@pytest.mark.parametrize("change", ["directory_replaced", "selector_removed"])
def test_a_context_that_changes_between_its_validation_and_the_handoff_refuses(tmp_path, monkeypatch, change):
    values = _owner_context(tmp_path, monkeypatch)
    real, results = plan._child_context, []

    def checked():
        results.append(real())
        if len(results) == 1 and change == "directory_replaced":
            moved = Path(values["TORCH_HOME"])
            moved.rename(moved.with_name("torch-before"))
            _private(moved)                            # the same path now names another private directory
        elif len(results) == 1:
            monkeypatch.delenv(CONTEXT_SELECTOR[0])
        return results[-1]

    monkeypatch.setattr(plan, "_child_context", checked)
    _context_refused("trace_context_changed")
    assert len(results) == 2 and results[0][0] == "owner_context"


def test_a_checked_owner_context_never_releases_a_held_process(tmp_path, monkeypatch):
    _owner_context(tmp_path, monkeypatch)
    held = plan._frozen(plan._facts("in_flight", termination="unknown", hold=plan.TRACE_HOLD, attempt=1))
    plan._HELD.append(held)
    failure = _failure()
    assert (failure.reason, failure.diagnostics["stage"], failure.diagnostics["held_by"]) == ("trace_held", "held",
                                                                                           held)
    assert plan._HELD == [held] and not os.path.lexists(plan.TRACE_FENCE)
