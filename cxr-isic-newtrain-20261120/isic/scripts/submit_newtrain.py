#!/usr/bin/env python3
"""Packed submission of the ISIC new training on MeluXina (PI FINAL 20261120-1655 items 14, 17, 18; plan
20261120-150815Z section 8; integrator 20261120-153530Z Q2, Q3, Q5). NOT RUN until Claude main's go; the ISIC lane is
the operator (login node, from the unpacked code folder, one connection per step).

**Plan per seed** (``seed_jobs``): 30 fold fits in 8 node jobs (grid8 first, so the deletion-heavy fits share few
jobs), J9 the four grid full fits and J10 the two CBM full fits (each ``afterok`` J1-J8), and A1 the seed's analysis
(``afterok`` J1-J10).

**Time limits** (``--time`` = the job's ceiling): every seed uses the main study's reviewed smoke-based worst case of
seed 1, fold jobs 01:36:00, full-train jobs 01:50:00, the analysis 02:00:00 (PI FINAL 20261121-0646 decision 2: 1108
min per seed, 36.933333 node-h for seeds 2-3). Seeds 2-3 of attempt 1 used seed 1's measured time x 1.25; the pack
job's USR1 lead (600 s before the limit) fell inside those limits and stopped every fold job, so ``--measured-seed1``
is now refused.

**Every job:** ``--no-requeue``, ``--nice=10000`` (seed 1 included: new fits are last in priority, item 12) and
``ISIC_MAX_RESTARTS=0`` exported; the call refuses unless its own environment has ``ISIC_MAX_RESTARTS=0``.

**Cap guard** before any ``sbatch``: ``--used-node-hours`` (the project's measured usage from sacct, all lanes, read
by the operator) + ``--reserved-node-hours`` (the remaining ceilings of every other lane's active or reserved jobs)
+ the ceilings of this call's jobs must be at most 96 node-hours; otherwise nothing is submitted (exit 2).

**Order:** seed 1 alone first. Seeds 2 and 3 together, in one later call, only after seed 1's submission record exists;
never after the new training's not-run declaration. A seed is never submitted twice: its exclusive record
``<tree>/logs/submissions/seed<n>.json`` is created BEFORE the first sbatch of the call.

**Trees** (PI FINAL 20261121-0646 decisions 3-4): seed 1's tree is ``<root>/newtrain1655``. Seeds 2-3 run as attempt 2
(``SEEDS23_ATTEMPT``) in the fresh tree ``<root>/newtrain1655/seeds23_attempt2`` (``SEEDS23_TREE``, the same name as
``isic/newtrain/guard.py``), whose first component differs from every folder of seed 1 and of attempt 1 (``logs``,
``artifacts``, ``ckpt``, ``results``): its records, job folder, fits and analysis never equal or sit inside an
attempt-1 path, and attempt 1 (``<root>/newtrain1655/logs/submissions/seed2.json``, ``seed3.json`` and their outputs)
is never read or written. The call refuses when that tree exists already (a file, folder or link): so a second
attempt-2 submission is refused, and an attempt 3 needs a new code change.

**Working folder** (integrator 20261120-174119Z, STOP-1): every job runs with ``--chdir`` and ``--output`` in
``<tree>/logs/jobs`` (created before the first sbatch), never in the code folder. The job output files, the
pack exit folder and the slot logs would otherwise land in ``<root>/code/<commit>/``, where run_step.sh's code check
refuses any file beyond the manifest; the main study's submit_packed.py does the same with ``<root>/logs``.

Without ``--submit`` the call only prints the sbatch lines (dry run). Exit codes: 0 done; 2 refused before any
sbatch; 4 STOP, an sbatch failed after earlier jobs of the call were submitted (the partial ids are recorded).
Exploratory, post hoc.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

CAP_NODE_HOURS = 96.0
SEED1_MINUTES = {"fold": 96, "full": 110, "analysis": 120}     # integrator Q5; PI FINAL 20261121-0646: every seed
SEEDS23_ATTEMPT = 2                                            # PI FINAL 20261121-0646: the seeds 2-3 attempt run here
SEEDS23_TREE = "seeds23_attempt2"                              # = isic/newtrain/guard.py SEEDS23_TREE
FOLD_CELL_ORDER = ("cnxt_grid8", "rn50_grid8", "cnxt_grid2", "cnxt_cbm", "rn50_grid2", "rn50_cbm")
GRID_CELLS = ("cnxt_grid8", "rn50_grid8", "cnxt_grid2", "rn50_grid2")
CBM_CELLS = ("cnxt_cbm", "rn50_cbm")
PACK_SCRIPT = "isic/slurm/newtrain_pack.sbatch"
ANALYZE_SCRIPT = "isic/slurm/newtrain_analyze.sbatch"
SUBMISSION_SCHEMA = "isic2017.newtrain_submission/1"


class Refused(RuntimeError):
    """A condition that refuses the call before any sbatch."""


def seed_jobs(seed: int) -> list[dict]:
    """The 10 fit jobs and the analysis job of one seed: id, kind, slots, dependencies (job ids of this seed)."""
    folds = [f"{c}:{k}:{seed}" for c in FOLD_CELL_ORDER for k in range(5)]
    packs = [folds[i:i + 4] for i in range(0, len(folds), 4)]
    jobs = [{"id": f"J{i + 1}", "kind": "fold", "slots": p, "after": []} for i, p in enumerate(packs)]
    fold_ids = [j["id"] for j in jobs]
    jobs.append({"id": "J9", "kind": "full", "slots": [f"{c}:full:{seed}" for c in GRID_CELLS], "after": fold_ids})
    jobs.append({"id": "J10", "kind": "full", "slots": [f"{c}:full:{seed}" for c in CBM_CELLS], "after": fold_ids})
    jobs.append({"id": "A1", "kind": "analysis", "slots": [], "after": [*fold_ids, "J9", "J10"]})
    return jobs


def time_minutes(job: dict) -> int:
    """Seed 1's limit of the job's kind, for every seed (PI FINAL 20261121-0646 decision 2)."""
    return SEED1_MINUTES[job["kind"]]


def hhmmss(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def plan(seeds: list[int]) -> list[dict]:
    out = []
    for s in seeds:
        for j in seed_jobs(s):
            out.append({**j, "seed": s, "time_minutes": time_minutes(j)})
    return out


def ceiling_node_hours(jobs: list[dict]) -> float:
    return sum(j["time_minutes"] for j in jobs) / 60.0


def check_cap(used: float, reserved: float, jobs: list[dict]) -> dict:
    if used < 0 or reserved < 0:
        raise Refused("used and reserved node-hours must be non-negative")
    ceil = ceiling_node_hours(jobs)
    total = used + reserved + ceil
    rec = {"used_node_hours": used, "reserved_node_hours": reserved, "ceiling_node_hours": round(ceil, 6),
           "total_node_hours": round(total, 6), "cap_node_hours": CAP_NODE_HOURS}
    if total > CAP_NODE_HOURS:
        raise Refused(f"cap guard: {total:.6f} node-hours > {CAP_NODE_HOURS}")
    return rec


def tree(root: str | Path, seed: int) -> Path:
    """The new-training tree of a seed: seed 1's ``<root>/newtrain1655``; seeds 2-3 attempt 2's fresh subtree."""
    base = Path(root) / "newtrain1655"
    return base if seed == 1 else base / SEEDS23_TREE


def jobs_dir(root: str | Path, seed: int = 1) -> str:
    """The working and output folder of every new-training job of the seed (POSIX form, as sbatch gets it)."""
    return (tree(root, seed) / "logs" / "jobs").as_posix()


def job_name(job: dict) -> str:
    seed = job["seed"]
    return f"isic-newtrain-s{seed}{'' if seed == 1 else f'a{SEEDS23_ATTEMPT}'}-{job['id'].lower()}"


def sbatch_argv(job: dict, dep_ids: list[str], work_dir: str) -> list[str]:
    seed = job["seed"]
    argv = ["sbatch", "--parsable", f"--time={hhmmss(job['time_minutes'])}", "--nice=10000", "--no-requeue",
            f"--job-name={job_name(job)}", f"--chdir={work_dir}",
            f"--output={work_dir}/%x_%j.out"]
    if dep_ids:
        argv.append("--dependency=afterok:" + ":".join(dep_ids))
    if job["kind"] == "analysis":
        argv += [f"--export=ALL,NEWTRAIN_SEED={seed},ISIC_MAX_RESTARTS=0", ANALYZE_SCRIPT]
    else:
        argv += [f"--export=ALL,PACK_FITS={'+'.join(job['slots'])},ISIC_MAX_RESTARTS=0", PACK_SCRIPT]
    return argv


def _write(path: Path, body: dict, exclusive: bool = False) -> None:
    with open(path, "x" if exclusive else "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(body, indent=2, sort_keys=True) + "\n")


def submit(jobs: list[dict], sub_dir: Path, guard_rec: dict, work_dir: str, run=subprocess.run) -> dict:
    """One exclusive record ``seed<n>.json`` per seed of the call, all created BEFORE the first sbatch (a seed is never
    submitted twice); then the jobs' working folder; then the sbatch calls in plan order; then the job ids in every
    record."""
    seeds = sorted({j["seed"] for j in jobs})
    records = {s: sub_dir / f"seed{s}.json" for s in seeds}
    if any(p.exists() for p in records.values()):
        raise FileExistsError("a submission record of this call's seeds exists")
    sub_dir.mkdir(parents=True, exist_ok=True)
    bodies = {s: {"schema": SUBMISSION_SCHEMA, "seed": s, "attempt": 1 if s == 1 else SEEDS23_ATTEMPT,
                  "call_seeds": seeds, "guard": guard_rec,
                  "jobs": [{k: j[k] for k in ("id", "kind", "slots", "time_minutes")} for j in jobs if j["seed"] == s],
                  "job_ids": {}, "status": "started", "label": "exploratory, post hoc"} for s in seeds}
    for s, p in records.items():
        _write(p, bodies[s], exclusive=True)
    ids: dict[str, str] = {}
    status = "submitted"
    try:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
        for j in jobs:
            key = f"s{j['seed']}_{j['id']}"
            deps = [ids[f"s{j['seed']}_{d}"] for d in j["after"]]
            p = run(sbatch_argv(j, deps, work_dir), capture_output=True, text=True)
            jid = (p.stdout or "").strip().split(";")[0]
            if p.returncode != 0 or not jid.isdigit():
                status = f"STOP: sbatch failed at {key}"
                raise RuntimeError(f"sbatch failed at {key}")
            ids[key] = jid
            print(f"SUBMITTED {key} job {jid}")
    finally:
        for s, p in records.items():
            bodies[s].update(job_ids={k: v for k, v in ids.items() if k.startswith(f"s{s}_")}, status=status)
            _write(p, bodies[s])
    return {"job_ids": ids, "status": status}


def main(argv: list[str] | None = None, run=subprocess.run) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True, choices=(1, 2, 3))
    ap.add_argument("--used-node-hours", type=float, required=True)
    ap.add_argument("--reserved-node-hours", type=float, required=True)
    ap.add_argument("--measured-seed1", help="refused: every seed uses seed 1's limits (PI FINAL 20261121-0646)")
    ap.add_argument("--root", default=os.environ.get("ISIC_ROOT"))
    ap.add_argument("--submit", action="store_true", help="run sbatch (default: print the lines only)")
    a = ap.parse_args(argv)
    try:
        seeds = sorted(set(a.seeds))
        if os.environ.get("ISIC_MAX_RESTARTS") != "0":
            raise Refused("the environment must have ISIC_MAX_RESTARTS=0")
        if not a.root:
            raise Refused("ISIC_ROOT (or --root) is not set")
        if not Path(a.root).is_absolute():
            raise Refused("ISIC_ROOT (or --root) must be an absolute path")
        if a.measured_seed1:
            raise Refused("every seed uses seed 1's limits (PI FINAL 20261121-0646); --measured-seed1 is refused")
        logs = tree(a.root, 1) / "logs"
        if 1 in seeds and seeds != [1]:
            raise Refused("seed 1 is submitted alone, first")
        if seeds != [1]:
            if seeds != [2, 3]:
                raise Refused(f"attempt {SEEDS23_ATTEMPT} submits seeds 2 and 3 together, in one call")
            if not (logs / "submissions" / "seed1.json").is_file():
                raise Refused("seeds 2-3 need seed 1's submission record")
            if (logs / "declarations" / "NOT_RUN_DECLARATION.json").exists():
                raise Refused("the new training's not-run declaration exists: no seed 2-3 job is submitted")
            if os.path.lexists(tree(a.root, 2)):
                raise Refused(f"the attempt {SEEDS23_ATTEMPT} tree of seeds 2-3 exists: it is submitted once only; "
                              "another attempt needs a new code change")
        jobs = plan(seeds)
        guard_rec = check_cap(a.used_node_hours, a.reserved_node_hours, jobs)
    except Refused as exc:
        print(f"SUBMIT_REFUSED {exc}")
        return 2
    print(f"CAP_GUARD used {guard_rec['used_node_hours']} + reserved {guard_rec['reserved_node_hours']} + ceilings "
          f"{guard_rec['ceiling_node_hours']} = {guard_rec['total_node_hours']} <= {CAP_NODE_HOURS}")
    if not a.submit:
        for j in jobs:
            deps = [f"<s{j['seed']}_{d}>" for d in j["after"]]
            print("DRY_RUN " + shlex.join(sbatch_argv(j, deps, jobs_dir(a.root, seeds[0]))))
        return 0
    try:
        submit(jobs, tree(a.root, seeds[0]) / "logs" / "submissions", guard_rec, jobs_dir(a.root, seeds[0]), run)
    except FileExistsError:
        print("SUBMIT_REFUSED this seed's submission record exists: a seed is never submitted twice")
        return 2
    except RuntimeError as exc:
        print(f"SUBMIT_STOP {exc}; partial ids recorded; report before anything else")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
