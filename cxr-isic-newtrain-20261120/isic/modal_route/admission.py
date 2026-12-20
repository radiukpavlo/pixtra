"""In-container step runner of the ISIC Modal route: the Modal counterpart of isic/slurm/run_step.sh (allocation
20261119-114150Z item A). Pure Python, no Modal import; the Volume commit is passed in. Exploratory, not
pre-registered.

Modal restarts a pre-empted input on the same input and cannot be told not to (memory note 2026-10-23), and Modal has
no SLURM_RESTART_COUNT. So every start of a submission is recorded on the Volume BEFORE any step starts:
``<run root>/modal_runs/<submission id>/attempts.json``. The submission id is an argument of the input, so a provider
restart, a Modal retry and a cooperative requeue all see the same file; a new submission (a new go) starts at 0, as a
new Slurm job does. The restart count of an attempt is the number of attempts recorded before it.

Exit semantics (the same as run_step.sh):

* 97: ADMISSION refused before any step starts, when the restart count exceeds ``max_restarts`` (3), whatever caused
  the restarts; also when the submission's step-clock budget (``hours_cap``) is used up.
* 99 from a step (it abandoned its epoch or stage on SIGTERM; ``last.pt`` holds the previous epoch): at a count AT the
  bound (or with the budget used up) the runner returns 97 (STOP); below it the result says ``requeue`` and the Modal
  function raises, so Modal retries the same input (``modal.Retries``), which is then admitted with count + 1. This is
  the counterpart of ``scontrol requeue``; the result is never a success.
* 2: the runner itself could not record the attempt, commit the Volume or verify the code: nothing (more) started.
* Any other step exit code is passed on unchanged: a STOP reported to the integrator before any resubmission.

Signals: the step runs in its own session; SIGTERM or SIGINT delivered to the runner (pre-emption) is forwarded to the
step as SIGTERM once. The runner itself sends SIGTERM ``deadline_margin_s`` before the attempt's limit, the minimum
of Modal's timeout and the remaining budget (as ``--signal=B:USR1@600``). A heartbeat with a Volume commit every
``heartbeat_s`` keeps ``last.pt`` and the attempt record durable.
"""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

EXIT_STOP = 97
EXIT_REQUEUE = 99
EXIT_RUNNER = 2
ATTEMPTS_SCHEMA = "isic2017.modal_attempts/1"
_SID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")


class RequeueRequested(RuntimeError):
    """Raised by a Modal function for a cooperative requeue (exit 99 below the cap), so Modal retries the input."""


def attempts_file(root: str | os.PathLike, submission_id: str) -> Path:
    if not _SID.match(submission_id):
        raise ValueError(f"invalid submission id {submission_id!r}")
    return Path(root) / "modal_runs" / submission_id / "attempts.json"


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rec = json.loads(path.read_text(encoding="utf-8"))
    if not (isinstance(rec, dict) and rec.get("schema") == ATTEMPTS_SCHEMA and isinstance(rec.get("attempts"), list)):
        raise ValueError(f"{path} is not an attempts record")
    return rec["attempts"]


def _save(path: Path, sid: str, attempts: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"schema": ATTEMPTS_SCHEMA, "submission_id": sid, "attempts": attempts}, fh, indent=2,
                  sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def used_seconds(attempts: list[dict]) -> float:
    """Step-clock seconds of all attempts (end, else the last heartbeat: a killed attempt counts up to it)."""
    return sum(float(a.get("end_ts") or a.get("heartbeat_ts") or a["start_ts"]) - float(a["start_ts"])
               for a in attempts)


def step_env(restart_count: int, sid: str) -> dict:
    env = dict(os.environ)
    env.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
               ISIC_MODAL_RESTART_COUNT=str(restart_count), ISIC_MODAL_SUBMISSION=sid)
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("MKL_NUM_THREADS", "8")
    return env


def run_step(commands: list[list[str]], *, root: str | os.PathLike, code_dir: str | os.PathLike,
             manifest: str | os.PathLike, submission_id: str, timeout_s: float, hours_cap: float,
             max_restarts: int = 3, commit: Callable[[], None] = lambda: None, heartbeat_s: float = 60,
             margin_s: float = 600, call_id: str | None = None, python: str = sys.executable,
             popen: Callable[..., subprocess.Popen] = subprocess.Popen, clock: Callable[[], float] = time.time,
             sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print) -> dict:
    """Admit, record and run ``commands`` (each a step argv relative to ``code_dir``) in order; stop at the first
    non-zero exit. Returns {"exit", "requeue", "restart_count", "reason", "attempts", "submission_id"}."""
    path = attempts_file(root, submission_id)
    cap_s = float(hours_cap) * 3600

    def result(code: int, reason: str, attempts: list[dict], count: int, requeue: bool = False) -> dict:
        log(f"RUN_RESULT exit {code} requeue {requeue} restart {count}: {reason}")
        return {"exit": code, "requeue": requeue, "restart_count": count, "reason": reason, "attempts": attempts,
                "submission_id": submission_id}

    try:
        attempts = _load(path)
    except (OSError, ValueError) as exc:
        return result(EXIT_RUNNER, f"attempts record unreadable: {exc}", [], -1)
    count = len(attempts)
    if count > max_restarts:
        return result(EXIT_STOP, f"restart count {count} exceeds the bound {max_restarts}; nothing started",
                      attempts, count)
    left = cap_s - used_seconds(attempts)
    if left < margin_s + 60:
        return result(EXIT_STOP, f"step-clock budget used ({cap_s - left:.0f} of {cap_s:.0f} s); nothing started",
                      attempts, count)
    start = clock()
    me = {"n": count, "start_ts": start, "heartbeat_ts": start, "end_ts": None, "exit": None, "call_id": call_id,
          "host": socket.gethostname(), "commands": [c[0] for c in commands]}
    attempts.append(me)
    try:
        _save(path, submission_id, attempts)
        commit()                                   # the attempt is durable before any step starts
    except Exception as exc:  # noqa: BLE001 - any failure here must refuse, never start
        return result(EXIT_RUNNER, f"attempt record not committed: {type(exc).__name__}: {exc}", attempts, count)

    def finish(code: int, reason: str, requeue: bool = False) -> dict:
        me.update(end_ts=clock(), exit=code)
        try:
            _save(path, submission_id, attempts)
            commit()
        except Exception as exc:  # noqa: BLE001 - recorded; the exit code already tells the outcome
            reason += f"; final commit failed: {type(exc).__name__}"
        return result(code, reason, attempts, count, requeue)

    verify = popen([python, "-I", "-B", "isic/scripts/code_archive.py", "verify", "--code-dir", str(code_dir),
                    "--manifest", str(manifest)], cwd=str(code_dir))
    if verify.wait() != 0:
        return finish(EXIT_RUNNER, "code folder does not verify against its manifest")

    deadline = start + min(float(timeout_s), left) - margin_s
    provider = threading.Event()
    old = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            old[sig] = signal.signal(sig, lambda *_: provider.set())
    try:
        rc = 0
        for argv in commands:
            log(f"step start {' '.join(argv)} restart {count}")
            child = popen([python, "-B", *argv], cwd=str(code_dir), env=step_env(count, submission_id),
                          start_new_session=True)
            signalled, beat = False, clock()
            while True:
                rc = child.poll()
                if rc is not None:
                    break
                now = clock()
                if not signalled and (provider.is_set() or now >= deadline):
                    child.send_signal(signal.SIGTERM)          # the step abandons its epoch and exits 99
                    signalled = True
                    log("SIGTERM sent to the step (" + ("provider signal" if provider.is_set() else "deadline") + ")")
                if now - beat >= heartbeat_s:
                    beat = now
                    me["heartbeat_ts"] = now
                    try:
                        _save(path, submission_id, attempts)
                        commit()
                    except Exception as exc:  # noqa: BLE001 - a missed heartbeat is logged, the step goes on
                        log(f"heartbeat commit failed: {type(exc).__name__}: {exc}")
                sleep(1.0)
            if rc != 0:
                break
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)
    if rc == EXIT_REQUEUE:
        if count >= max_restarts:
            return finish(EXIT_STOP, f"requeue requested at the restart bound ({count} >= {max_restarts})")
        if cap_s - used_seconds(attempts[:-1]) - (clock() - start) < margin_s + 60:
            return finish(EXIT_STOP, "requeue requested but the step-clock budget is used up")
        return finish(EXIT_REQUEUE, "requeue requested: the next attempt resumes from last.pt", requeue=True)
    return finish(rc, "completed" if rc == 0 else f"step exit {rc}: STOP, report before any resubmission")
