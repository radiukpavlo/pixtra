#!/usr/bin/env python3
"""The 96 node-hour stop of the ISIC study on MeluXina (integrator 20261119-144500Z ruling 1 and addendum
20261119-144800Z; review 20261119-143820Z H1 fixes 2 and 4; MeluXina plan sections 6.1 and 8, M4 = 96). NOT RUN in
phase 1. Read-only apart from ``scancel`` of seed 2-3 jobs and THE single not-run declaration it then writes
(``isic2017.declaration``): it reads Slurm accounting fields only (``sacct``: job id, state, elapsed and time limit,
nodes) and the stored projection, never a training metric, loss, score or any log content.

**Committed node-hours** (whole-node wall time; the gpu partition bills whole nodes):

    committed = used_before + used_packed + remaining + non_fit

* ``used_before``: the projection's ``used`` items (access test, smoke, smoke requeue, memory probe; measured);
* ``used_packed``: the elapsed node-hours of every run of every packed job in the submission records
  (``sacct -X --duplicates``, so each earlier run of a requeued job counts);
* ``remaining``: per active run (pending, running, ...) its time limit minus its elapsed time; a recorded job that
  ``sacct`` does not list yet counts its whole recorded ``--time``;
* ``non_fit``: the projection's cache, validation and test items as stated; an opening item with ``time_minutes``
  counts that ``--time`` (``submit_packed.other_ceiling``, N-L1).

The projection is the copy that ``submit_packed.py`` stored next to the submission records
(``<root>/logs/pack_submissions/projection_<sha256>.json``), of the latest record.

**The declaration** (row l.144 allows ONE; addendum 144800Z): the cap stop writes the one file
``<root>/logs/declarations/NOT_RUN_DECLARATION.json`` first (exclusively; a second declaration is refused), with the
basis "measured node-hours (sacct) plus the projection and the remaining ceilings only" and the committed numbers,
the projection's sha256 and the cancelled job ids as evidence, then cancels every pending or running seed 2-3 job
together in one ``scancel``. The integrator's manual declaration (``declare``; basis "elapsed time and projected
finish only") uses the same file and the same refusal, so the two can never both happen. After a declaration no
seed 2-3 job is submitted (``submit_packed.py``) or started or requeued (``fit_pack.sbatch``).

Commands (exit codes):

* ``check`` (the lane runs it at every monitoring check): when ``committed`` is ABOVE the cap (exactly 96 is within
  it; integrator 20261119-153600Z item 2) and no declaration exists, the declaration is written and every active
  seed 2-3 job cancelled: 5 (report to the integrator). 0: within the cap, nothing done; 6: above the cap and a
  declaration exists already (nothing more to cancel; report); 2: STOP, the check could not run (nothing cancelled).
  Comparisons with the cap allow 1e-9 node-hours of floating-point noise, as the submission guard does.
* ``requeue-check --job <id>`` (``fit_pack.sbatch``, before a seed 1 requeue): ``committed`` with this job's active
  run replaced by a fresh run of its whole time limit. Within the cap: 0, the requeue may proceed. Above it: the
  declaration and the cancel as for ``check`` (if none exists yet), and the sum recomputed: 0 if it now fits, else 1
  (no requeue; the job ends 97 and is reported). 2: STOP, the check could not run (no requeue). A job that sacct
  does not yet list as active (a fresh rerun recorded late) is asked again, 3 tries 30 s apart, then 2.
* ``declare --declared-by <who> [--note <text>]`` (the integrator's manual declaration on elapsed time and projected
  finish): writes the declaration and cancels every active seed 2-3 job. 0: done; 2: refused (one exists) or STOP.

Exploratory, not pre-registered.

    python isic/scripts/cap_monitor.py check --root <ISIC_ROOT>
    python isic/scripts/cap_monitor.py requeue-check --root <ISIC_ROOT> --job <SLURM_JOB_ID>
    python isic/scripts/cap_monitor.py declare --root <ISIC_ROOT> --declared-by "stand-in integrator" [--note T]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import submit_packed as SP  # the cap, the record and projection paths
from isic2017 import declaration as DECL

ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "RESIZING", "REQUEUE_HOLD",
          "REQUEUE_FED", "SIGNALING", "STAGE_OUT"}
SACCT_FORMAT = "JobIDRaw,State,ElapsedRaw,TimelimitRaw,NNodes"
DECLARED_BY = "cap monitor (ISIC code lane)"
EPS = 1e-9                            # floating-point noise only, as submit_packed.check_projection
ACTIVE_TRIES, ACTIVE_WAIT_S = 3, 30   # integrator 20261119-161800Z section 2 (fix-check 161330Z N2-L1)


def within_cap(total: float) -> bool:
    """At most 96 node-hours (integrator 20261119-153600Z item 2: exactly 96 is within the cap)."""
    return total <= SP.CAP_NODE_HOURS + EPS


class MonitorStop(RuntimeError):
    """The check cannot run (records, projection or accounting unreadable); nothing is cancelled."""


def _run(argv: list[str]) -> str:
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=120).stdout


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_records(root: Path) -> tuple[dict, dict, str]:
    """({slurm job id: {"seed", "job", "time"}}, the projection of the latest record, its sha256)."""
    folder = root / "logs" / "pack_submissions"
    jobs, latest = {}, None
    for s in SP.SEEDS:
        for partial in (False, True):
            p = SP.record_path(root, s, partial)
            if not p.exists():
                continue
            try:
                rec = json.loads(p.read_bytes())
                times = rec.get("times") or {}
                for job_id, jid in rec["jobs"].items():
                    if not str(jid).isdigit():
                        raise ValueError(f"job id {jid!r}")
                    jobs[str(jid)] = {"seed": int(rec["seed"]), "job": job_id, "time": times.get(job_id)}
                key = (rec.get("utc", ""), s)
                if latest is None or key > latest[0]:
                    latest = (key, rec["projection_sha256"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise MonitorStop(f"{p.name}: unreadable submission record: {exc}") from None
    if not jobs:
        raise MonitorStop("no submission record: nothing was submitted")
    proj_path = folder / f"projection_{latest[1]}.json"
    try:
        raw = proj_path.read_bytes()
    except OSError as exc:
        raise MonitorStop(f"the stored projection is missing: {exc}") from None
    if hashlib.sha256(raw).hexdigest() != latest[1]:
        raise MonitorStop(f"{proj_path.name} does not match its sha256")
    return jobs, json.loads(raw), latest[1]


def _hours(hms: str | None) -> float:
    h, m, s = (int(x) for x in (hms or "0:0:0").split(":"))
    return h + m / 60 + s / 3600


def accounting(jids: list[str], run=_run) -> list[dict]:
    """One row per run of each job (``sacct -X --duplicates``)."""
    try:
        out = run([os.environ.get("ISIC_SACCT", "sacct"), "-X", "-n", "-P", "--duplicates",
                   "-j", ",".join(jids), f"--format={SACCT_FORMAT}"])
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        raise MonitorStop(f"sacct failed: {exc}") from None
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = line.split("|")
        try:
            jid, state, elapsed, limit, nodes = parts[:5]
            if jid not in jids:
                continue
            rows.append({"jid": jid, "state": state.split()[0] if state.strip() else "UNKNOWN",
                         "elapsed_h": int(elapsed) / 3600, "limit_h": int(limit) / 60, "nodes": int(nodes)})
        except (ValueError, IndexError):
            raise MonitorStop(f"unreadable sacct line {line!r}") from None
    return rows


def committed(jobs: dict, proj: dict, rows: list[dict], fresh_run_of: str | None = None,
              ended: frozenset[str] = frozenset()) -> dict:
    """The committed node-hours (module docstring). ``fresh_run_of``: that job's active run is counted as a new run
    of its whole time limit (a requeue). ``ended``: jobs just cancelled (no remaining time)."""
    items = proj.get("items") or []
    used_before = sum(float(i["node_hours"]) for i in items if i.get("kind") == "used")
    non_fit = sum(SP.other_ceiling(i) for i in items if i.get("kind") in ("cache", "validation", "test"))  # N-L1
    used_packed = remaining = 0.0
    listed = {r["jid"] for r in rows}
    for r in rows:
        used_packed += r["nodes"] * r["elapsed_h"]
        if r["state"] in ACTIVE and r["jid"] not in ended:
            left = r["limit_h"] if r["jid"] == fresh_run_of else max(0.0, r["limit_h"] - r["elapsed_h"])
            remaining += r["nodes"] * left
    for jid, j in jobs.items():
        if jid not in listed and jid not in ended:
            remaining += _hours(j["time"]) if j["time"] else float("inf")
    total = used_before + used_packed + remaining + non_fit
    return {"used_before": used_before, "used_packed": used_packed, "remaining": remaining, "non_fit": non_fit,
            "committed": total, "cap": SP.CAP_NODE_HOURS}


def active_sensitivity_jobs(jobs: dict, rows: list[dict]) -> list[str]:
    active = {r["jid"] for r in rows if r["state"] in ACTIVE}
    listed = {r["jid"] for r in rows}
    return sorted(jid for jid, j in jobs.items() if j["seed"] != 1 and (jid in active or jid not in listed))


def declare_and_cancel(root: Path, ids: list[str], declared_by: str, basis: str, evidence: dict | None,
                       note: str, run=_run, log=print) -> dict:
    """THE declaration first (exclusive: a second one raises DECL.DeclarationError, nothing is cancelled), then one
    ``scancel`` of every active seed 2-3 job."""
    d = DECL.write(root, _now(), declared_by, basis, evidence, note)
    log(f"NOT_RUN_DECLARED {d['file']} sha256 {d['sha256']} utc {d['utc']} by {declared_by}")
    if ids:
        try:
            run([os.environ.get("ISIC_SCANCEL", "scancel"), *ids])
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            raise MonitorStop(f"the declaration is written but scancel failed: {exc}") from None
    log(f"CAP_MONITOR_CANCELLED seeds 2-3 jobs {' '.join(ids) or 'none active'}")
    return d


def _cap_stop(root: Path, jobs: dict, rows: list[dict], c: dict, sha: str, reason: str, run, log) -> list[str]:
    ids = active_sensitivity_jobs(jobs, rows)
    evidence = {**{k: c[k] for k in DECL.CAP_EVIDENCE}, "projection_sha256": sha, "cancelled_jobs": ids,
                "sacct_jobs": sorted(jobs)}
    declare_and_cancel(root, ids, DECLARED_BY, DECL.CAP_BASIS, evidence, reason, run, log)
    return ids


def check(root: Path, run=_run, log=print) -> int:
    jobs, proj, sha = load_records(root)
    rows = accounting(sorted(jobs), run)
    c = committed(jobs, proj, rows)
    log("CAP_MONITOR " + json.dumps(c, sort_keys=True))
    if within_cap(c["committed"]):
        return 0
    if DECL.exists(root):
        log("CAP_MONITOR above the cap; the single not-run declaration exists already: report to the integrator")
        return 6
    _cap_stop(root, jobs, rows, c, sha, f"committed {c['committed']:.4f} node-hours exceed the cap", run, log)
    return 5


def requeue_check(root: Path, job: str, run=_run, log=print, sleep=time.sleep) -> int:
    jobs, proj, sha = load_records(root)
    if job not in jobs or jobs[job]["seed"] != 1:
        raise MonitorStop(f"job {job} is not a recorded seed 1 job")
    for attempt in range(1, ACTIVE_TRIES + 1):   # N2-L1: slurmdbd may list a fresh rerun late; bounded, then STOP
        rows = accounting(sorted(jobs), run)
        if any(r["jid"] == job and r["state"] in ACTIVE for r in rows):
            break
        if attempt == ACTIVE_TRIES:
            raise MonitorStop(f"job {job} has no active run in sacct after {ACTIVE_TRIES} tries "
                              f"{ACTIVE_WAIT_S} s apart")
        log(f"CAP_REQUEUE_CHECK job {job} not yet active in sacct (try {attempt}/{ACTIVE_TRIES}); "
            f"again in {ACTIVE_WAIT_S} s")
        sleep(ACTIVE_WAIT_S)
    c = committed(jobs, proj, rows, fresh_run_of=job)
    log("CAP_REQUEUE_CHECK " + json.dumps(c, sort_keys=True))
    if within_cap(c["committed"]):
        return 0
    ids = [] if DECL.exists(root) else _cap_stop(
        root, jobs, rows, c, sha, f"a seed 1 requeue of job {job} would pass the cap ({c['committed']:.2f} "
        "node-hours)", run, log)
    c = committed(jobs, proj, rows, fresh_run_of=job, ended=frozenset(ids))
    log("CAP_REQUEUE_CHECK after the seed 2-3 stop " + json.dumps(c, sort_keys=True))
    return 0 if within_cap(c["committed"]) else 1


def declare(root: Path, declared_by: str, note: str = "", run=_run, log=print) -> int:
    """The integrator's manual declaration (elapsed time and projected finish only), same file and refusal."""
    jobs, _, _ = load_records(root)
    rows = accounting(sorted(jobs), run)
    declare_and_cancel(root, active_sensitivity_jobs(jobs, rows), declared_by, DECL.INTEGRATOR_BASIS, None, note,
                       run, log)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("--root", required=True)
    p = sub.add_parser("requeue-check")
    p.add_argument("--root", required=True)
    p.add_argument("--job", required=True)
    p = sub.add_parser("declare")
    p.add_argument("--root", required=True)
    p.add_argument("--declared-by", required=True)
    p.add_argument("--note", default="")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            return check(Path(a.root))
        if a.cmd == "declare":
            return declare(Path(a.root), a.declared_by, a.note)
        return requeue_check(Path(a.root), a.job)
    except (MonitorStop, DECL.DeclarationError, OSError) as exc:
        print(f"CAP_MONITOR_STOP {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
