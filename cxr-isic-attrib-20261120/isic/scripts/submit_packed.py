#!/usr/bin/env python3
"""Packed submission of the ISIC fits on MeluXina (PI FINAL 20261119-1526 decision 2; MeluXina plan 5.4 and 6.1):
4 fits per node job (``isic/slurm/fit_pack.sbatch``, one fit per GPU), seed 1 first, seeds 2-3 only within the
96 node-hour cap. NOT RUN in phase 1; run on the login node from the unpacked code folder only after the
integrator's go (``isic/slurm/submit_study.sh`` calls it).

**Plan** (``seed_jobs``): per seed 6 node jobs of 4 fits. The 20 fold fits, in the order cnxt_grid 0-4, cnxt_gap 0-4,
rn50_grid 0-4, rn50_gap 0-4, fill jobs p1-p5 four at a time (so ConvNeXt and ResNet-50 share a node only in p3);
job p6 holds the four full-train fits and waits (``afterok``) for p1-p5, as the unpacked scripts made each full-train
fit wait for its cell's fold array. Per-backbone limits of ``--time`` (``limit_h``): 8 h if the job holds a ConvNeXt
fold, else 3 h; 10 h for p6 (the limits of the unpacked scripts).

**--time is the job's ceiling** (integrator 20261119-144500Z ruling 1(1), review 20261119-143820Z H1): from its
projection item's 30-epoch worst case, ``ceil(worst_case_node_hours x 1.1)`` in whole minutes, refused when above
the job's per-backbone limit. Slurm ends a job at its ``--time``, so a job never uses more than its ceiling per run.

**Order, flag and priority** (ruling 2, review M1): a call submits seed 1 first (unless its submission record
exists). Seeds 2 and 3 are submitted only with ``--include-seeds-2-3``, and in the same call only when the cap guard
passes for ALL seeds; when it fails only on the cap and seed 1 is still to be submitted, seed 1 alone is submitted
and seeds 2-3 are deferred (exit 3) to a later call with measured seed 1 usage. Once THE not-run declaration
exists (``isic2017.declaration``; row l.144 allows one; addendum 20261119-144800Z), no seed 2-3 job is ever
submitted again: a call that would submit one is refused (exit 2). Every seed 2-3 job carries
``--nice=10000`` (it can backfill free nodes but never outranks seed 1) and ``ISIC_MAX_RESTARTS=0`` (ruling 1(2): a
time-limit or pre-emption ends it as 97, reported as not run, so its ceiling is exact). Seed 1 runs without requeues
too (option A, integrator 20261119-194300Z: MeluXina disables requeue): a call that submits seed 1 is refused
unless its environment has ``ISIC_MAX_RESTARTS=0``, and every seed 1 job exports ``ISIC_MAX_RESTARTS=0`` explicitly
and records it (record fix (b), integrator 20261119-200600Z). Each seed's job ids and ``--time`` values
go to an exclusive record ``<root>/logs/pack_submissions/seed<n>.json``; a seed is never submitted twice. The
projection itself is stored there as ``projection_<sha256>.json`` for the cap monitor.

**Cap guard** (``check_projection``), before any ``sbatch`` of the call; any failure refuses (exit 2, nothing
submitted), except the deferral above. The projection (schema below) must cover the measured usage so far, the
cache, validation and test jobs and the six packed jobs of every seed that is or has been submitted, and both

* the estimate: every ``used`` and other non-fit item + each packed job's ``node_hours``, and
* the ceiling: every ``used`` and other non-fit item + each packed job's ceiling (its ``--time``; a finished job,
  basis measured, counts its measured ``node_hours``)

must be at most ``CAP_NODE_HOURS`` (96 MeluXina GPU node-hours, whole-node wall time): over seed 1 alone
(``totals.seed_1``) for a seed 1 call, over seeds 1-3 (``totals.all_seeds``) when seeds 2-3 are submitted. When
seeds 2-3 go in a LATER call, the jobs already recorded also count as sacct shows them (``check_live``; fix-check
20261119-155030Z N-M1, option a): ``cap_monitor.committed`` of the recorded jobs (every run's elapsed, active
remaining, the recorded ``--time`` of jobs not yet listed) with this projection's used and non-fit items, plus the
new seeds' ceilings, must be within 96; a ``measured`` item of a recorded job is accepted only if sacct shows it ended.

**Projection file** (JSON, written by the ISIC code lane from the smoke timing, the access-test billing and sacct,
before any study submission; sent to the integrator with it)::

    {"schema": "isic2017.node_hour_projection/2", "created_utc": "...Z", "written_by": "ISIC code lane",
     "source": "smoke job <id> epoch timing; access test 5473821 billing (whole node); sacct",
     "cap_node_hours": 96, "unit": "node_hours_whole_node_wall", "fits_per_job": 4,
     "items": [
       {"id": "used_access_test", "kind": "used", "node_hours": 0.1, "basis": "measured", "note": "sacct 5473821"},
       {"id": "used_smoke", "kind": "used", "node_hours": 0.4, "basis": "measured"},
       {"id": "cache_train", "kind": "cache", "node_hours": 0.5, "basis": "estimated"},
       {"id": "validation_pass", "kind": "validation", "node_hours": 1.0, "basis": "estimated"},
       {"id": "test_opening", "kind": "test", "node_hours": 1.0, "basis": "estimated"},
       {"id": "s1_p1", "kind": "fit_pack", "seed": 1, "fits": ["cnxt_grid/0", "cnxt_grid/1", "cnxt_grid/2",
        "cnxt_grid/3"], "node_hours": 3.0, "worst_case_node_hours": 5.0, "basis": "estimated",
        "per_fit_hours": {"cnxt_grid/0": 3.0, ...}},
       ... one item per packed job of each projected seed ...],
     "totals": {"seed_1": 21.4, "all_seeds": 59.8}}

``kind`` ``used`` (at least one, basis ``measured``) is node-hours already spent outside the packed jobs and the
other items (access test, smoke, smoke requeue, memory probe), from sacct. ``basis`` is ``measured`` (a finished
job's elapsed time) or ``estimated`` (from the smoke epoch timing). ``node_hours`` of a packed job is its expected
whole-node wall time, the longest of its four fits; ``worst_case_node_hours`` (required unless measured; at least
``node_hours``) its wall time if every fit runs all 30 epochs; ``per_fit_hours`` is optional detail (each at most
the job's ``node_hours``). ``totals`` are the estimate sums and must equal the sums the guard recomputes (a total is
null when its seeds are not all projected); the ceilings are recomputed by the guard and recorded.

**Opening jobs (N-L1, second reviewer 20261119-155521Z).** The ``validation_pass`` (kind validation) and
``test_opening`` (kind test) items are estimates; an item may add ``"time_minutes": <int>``, the opening job's
``--time``, which the guard then counts as that item's ceiling (``other_ceiling``; at least ``node_hours``).
``--opening-argv validation_pass|test_opening`` only PRINTS the opening job's sbatch line (``opening_argv``): its
``--time`` is ``time_minutes`` or floor(node_hours x 60), so it is never more than the guard counts; nothing is
submitted or recorded.

Exit codes: 0 submitted; 2 refused before any sbatch; 3 seed 1 submitted and seeds 2-3 deferred by the cap guard;
4 STOP: an sbatch failed after earlier jobs of the call were submitted (the partial job ids are written to
``seed<n>.partial.json`` and printed; nothing is retried).

Exploratory, not pre-registered.

    python isic/scripts/submit_packed.py --root <ISIC_ROOT> --commit <COMMIT> --projection <file>
        [--include-seeds-2-3] [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
# isic/ (the isic2017 package) and isic/scripts/ (cap_monitor, imported by check_live): `python -I` (submit_study.sh)
# puts neither on sys.path (fix-check 20261119-161330Z N2-M1)
for _p in (str(ISIC), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# the single not-run declaration (addendum 20261119-144800Z)
from isic2017 import declaration as DECL

CAP_NODE_HOURS = 96.0                 # PI FINAL 20261119-1526 decision 2 (was 64)
PROJECTION_SCHEMA = "isic2017.node_hour_projection/2"
RECORD_SCHEMA = "isic2017.pack_submission/2"
SEEDS = (1, 2, 3)
FITS_PER_JOB = 4
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
FOLDS = ("0", "1", "2", "3", "4")
OTHER_KINDS = ("used", "cache", "validation", "test")
BASES = ("measured", "estimated")
LIMIT_CNXT_FOLD_H, LIMIT_RN50_FOLD_H, LIMIT_FULL_H = 8, 3, 10
CEILING_FACTOR = 1.1                  # integrator 20261119-144500Z ruling 1(1)
SENSITIVITY_NICE = 10000              # ruling 2 (review M1)
SENSITIVITY_MAX_RESTARTS = 0          # ruling 1(2)
SEED1_MAX_RESTARTS = 0                # option A (integrator 20261119-194300Z): MeluXina disables requeue
LABEL = "exploratory, not pre-registered"
# N-L1 (second reviewer 20261119-155521Z): the opening items and the fixed part of their sbatch line
OPENING_ITEMS = {"validation_pass": "validation", "test_opening": "test"}
OPENING_SBATCH = ("--account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__", "--partition=gpu", "--qos=default", "--nodes=1", "--ntasks=1", "--gres=gpu:1",
                  "--cpus-per-task=16", "--no-requeue")
# Stage 6 (design plan 10; integrator 20261120-011620Z): the cross-fitted train analyses run as two GPU-node jobs (__PIXTRA_HPC_ACCOUNT_965B93152EC6__
# has no CPU allocation) inside the projection item below, in this order: analyze_train (seed 1, primary; the
# validation pass admits only its receipt, review M2), then analyze_seeds (seeds 2-3, sensitivity; it verifies the
# analyze_train receipt). The item's ceiling (floor of node_hours x 60 minutes) is split 1:2, so each job gets the
# same time per cell analysis (analyze_train: 4 cells; analyze_seeds: 2 seeds x 4 cells).
STAGE6_ITEM = ("cpu_analyses_on_gpu_nodes", "validation")
STAGE6_STEPS = ("analyze_train", "analyze_seeds")


class SubmitStop(RuntimeError):
    """The submission is refused (cap, order, projection or record); nothing of the call is submitted."""


class CapExceeded(SubmitStop):
    """A well-formed projection whose estimate or ceiling passes the cap."""


def seed_jobs(seed: int) -> list[dict]:
    """The six packed jobs of one seed (module docstring)."""
    if seed not in SEEDS:
        raise SubmitStop(f"seed {seed!r} is not one of {list(SEEDS)}")
    folds = [(c, f) for c in CELLS for f in FOLDS]
    jobs = []
    for i in range(0, len(folds), FITS_PER_JOB):
        fits = folds[i:i + FITS_PER_JOB]
        jobs.append({"id": f"s{seed}_p{i // FITS_PER_JOB + 1}", "seed": seed, "fits": [f"{c}/{f}" for c, f in fits],
                     "limit_h": LIMIT_CNXT_FOLD_H if any(c.startswith("cnxt") for c, _ in fits) else LIMIT_RN50_FOLD_H,
                     "after": []})
    jobs.append({"id": f"s{seed}_p6", "seed": seed, "fits": [f"{c}/full" for c in CELLS], "limit_h": LIMIT_FULL_H,
                 "after": [j["id"] for j in jobs]})
    return jobs


def pack_fits(job: dict) -> str:
    """The launcher's PACK_FITS value: ``cell:fold:seed`` joined by ``+`` (no comma: it travels in --export)."""
    return "+".join(f"{f.replace('/', ':')}:{job['seed']}" for f in job["fits"])


def _number(x, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or float(x) < 0:
        raise SubmitStop(f"{what} is not a finite number >= 0: {x!r}")
    return float(x)


def ceiling_minutes(worst_h: float) -> int:
    """``ceil(worst x 1.1)`` in whole minutes (the job's ``--time``)."""
    return max(1, math.ceil(round(worst_h * CEILING_FACTOR * 60, 6)))


def slurm_time(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def other_ceiling(it: dict) -> float:
    """N-L1 (second reviewer 20261119-155521Z): the ceiling of a non-fit item. An opening item (``validation_pass``,
    ``test_opening``) may carry ``time_minutes``, its job's ``--time``: then that time is its ceiling (at least its
    ``node_hours``). Without it the ceiling is ``node_hours`` and ``opening_minutes`` gives the job a ``--time`` of at
    most that (floor of node_hours x 60), so an opening job never runs longer than the guard counts."""
    h = _number(it.get("node_hours"), f"{it.get('id')}: node_hours")
    if "time_minutes" not in it:
        return h
    m = it["time_minutes"]
    if it.get("id") not in OPENING_ITEMS or it.get("kind") != OPENING_ITEMS[it["id"]]:
        raise SubmitStop(f"{it.get('id')}: time_minutes is given only for the opening items {sorted(OPENING_ITEMS)}")
    if isinstance(m, bool) or not isinstance(m, int) or m < 1 or m / 60 < h:
        raise SubmitStop(f"{it['id']}: time_minutes must be a whole number of minutes, at least node_hours x 60")
    return m / 60


def opening_minutes(proj: dict, step: str) -> int:
    """N-L1: the ``--time`` minutes of an opening job from its projection item: ``time_minutes`` when given (counted
    as the ceiling by ``other_ceiling``), else floor(node_hours x 60), never more than the item."""
    if not isinstance(proj, dict) or proj.get("schema") != PROJECTION_SCHEMA:
        raise SubmitStop(f"the projection is not a {PROJECTION_SCHEMA} file")
    if step not in OPENING_ITEMS:
        raise SubmitStop(f"{step!r} is not an opening ({sorted(OPENING_ITEMS)})")
    its = [i for i in proj.get("items") or [] if isinstance(i, dict) and i.get("id") == step]
    if len(its) != 1 or its[0].get("kind") != OPENING_ITEMS[step]:
        raise SubmitStop(f"the projection needs exactly one {step} item of kind {OPENING_ITEMS[step]}")
    ceiling_h = other_ceiling(its[0])
    minutes = its[0]["time_minutes"] if "time_minutes" in its[0] else math.floor(ceiling_h * 60 + 1e-9)
    if minutes < 1 or minutes / 60 > ceiling_h + 1e-9:
        raise SubmitStop(f"{step}: the projection item gives no --time within its node_hours")
    return minutes


def opening_argv(root: Path, commit: str, proj: dict, step: str, figure_record: str | None = None,
                 declaration: str | None = None) -> list[str]:
    """N-L1: the sbatch line of an opening job (printed only; never submitted here): one GPU node of the gpu partition,
    ``--no-requeue``, ``ISIC_MAX_RESTARTS=0``, ``--time`` from ``opening_minutes`` and the step through
    ``run_step.sh``. The validation pass needs the admitted figure-selection record (and the not-run declaration when
    one exists); the test opening takes neither."""
    if not commit or any(ch in commit for ch in ",+ /"):
        raise SubmitStop("--commit must be the code commit folder name")
    minutes = opening_minutes(proj, step)
    args = ["--config", "isic/configs/isic2017.yaml", "--run-config", "isic/configs/isic2017_run.yaml"]
    if step == "validation_pass":
        if not figure_record:
            raise SubmitStop("the validation pass needs --figure-record (the admitted figure-selection record)")
        args += ["--code-commit", commit, "--figure-record", figure_record]
        if declaration:
            args += ["--sensitivity-declaration", declaration]
    elif figure_record or declaration:
        raise SubmitStop("the test opening takes no figure record and no declaration")
    r = root.as_posix()
    wrap = " ".join(["exec", "bash", f"{r}/code/{commit}/isic/slurm/run_step.sh", f"isic/steps/{step}.py", *args])
    return ["sbatch", "--parsable", f"--export=ALL,ISIC_ROOT={r},ISIC_COMMIT={commit},ISIC_MAX_RESTARTS=0",
            f"--job-name=isic-{step.replace('_', '-')}", f"--time={slurm_time(minutes)}", f"--chdir={r}/logs",
            f"--output={r}/logs/%x_%j.out", *OPENING_SBATCH, f"--wrap={wrap}"]


def stage6_minutes(proj: dict) -> dict[str, int]:
    """The ``--time`` minutes of the two stage 6 jobs from the projection item ``cpu_analyses_on_gpu_nodes``: its
    ceiling (``other_ceiling``; the item carries no ``time_minutes``) as whole minutes, split 1:2 between
    analyze_train and analyze_seeds. The sum never exceeds the item's ceiling, so the guard that counts the item
    counts both jobs."""
    if not isinstance(proj, dict) or proj.get("schema") != PROJECTION_SCHEMA:
        raise SubmitStop(f"the projection is not a {PROJECTION_SCHEMA} file")
    item_id, kind = STAGE6_ITEM
    its = [i for i in proj.get("items") or [] if isinstance(i, dict) and i.get("id") == item_id]
    if len(its) != 1 or its[0].get("kind") != kind:
        raise SubmitStop(f"the projection needs exactly one {item_id} item of kind {kind}")
    ceiling_h = other_ceiling(its[0])
    total = math.floor(ceiling_h * 60 + 1e-9)
    train = total // 3
    out = {"analyze_train": train, "analyze_seeds": total - train}
    if min(out.values()) < 1 or sum(out.values()) / 60 > ceiling_h + 1e-9:
        raise SubmitStop(f"{item_id}: the projection item gives no --time for both stage 6 jobs within its node_hours")
    return out


def stage6_argv(root: Path, commit: str, proj: dict, step: str) -> list[str]:
    """The sbatch line of a stage 6 job (printed only; never submitted here), in the form of ``opening_argv``: one GPU
    node of the gpu partition, ``--no-requeue``, ``ISIC_MAX_RESTARTS=0``, ``--time`` from ``stage6_minutes`` and the
    step through ``run_step.sh`` with the study configs (the fits are verified on their device, cuda)."""
    if step not in STAGE6_STEPS:
        raise SubmitStop(f"{step!r} is not a stage 6 job ({list(STAGE6_STEPS)})")
    if not commit or any(ch in commit for ch in ",+ /"):
        raise SubmitStop("--commit must be the code commit folder name")
    minutes = stage6_minutes(proj)[step]
    r = root.as_posix()
    wrap = " ".join(["exec", "bash", f"{r}/code/{commit}/isic/slurm/run_step.sh", f"isic/steps/{step}.py",
                     "--config", "isic/configs/isic2017.yaml", "--run-config", "isic/configs/isic2017_run.yaml"])
    return ["sbatch", "--parsable", f"--export=ALL,ISIC_ROOT={r},ISIC_COMMIT={commit},ISIC_MAX_RESTARTS=0",
            f"--job-name=isic-{step.replace('_', '-')}", f"--time={slurm_time(minutes)}", f"--chdir={r}/logs",
            f"--output={r}/logs/%x_%j.out", *OPENING_SBATCH, f"--wrap={wrap}"]


def check_projection(proj: dict, seeds: tuple[int, ...]) -> dict:
    """The cap guard (module docstring): validates the projection and returns the recomputed estimate totals, the
    ceilings and each packed job's ``--time``; raises SubmitStop when it is malformed or does not cover ``seeds`` and
    every other job, and CapExceeded when the estimate or the ceiling exceeds the cap."""
    if not isinstance(proj, dict) or proj.get("schema") != PROJECTION_SCHEMA:
        raise SubmitStop(f"the projection is not a {PROJECTION_SCHEMA} file")
    if _number(proj.get("cap_node_hours"), "cap_node_hours") != CAP_NODE_HOURS:
        raise SubmitStop(f"the projection is written for a cap of {proj.get('cap_node_hours')}, not {CAP_NODE_HOURS}")
    if proj.get("unit") != "node_hours_whole_node_wall" or proj.get("fits_per_job") != FITS_PER_JOB:
        raise SubmitStop("the projection must count whole-node wall hours of jobs with 4 fits each")
    items = proj.get("items")
    if not isinstance(items, list) or not items:
        raise SubmitStop("the projection has no items")
    ids, other, packs, ceils, times, measured = set(), 0.0, {}, {}, {}, set()
    other_ceil = 0.0
    kinds = set()
    for it in items:
        if not isinstance(it, dict) or not isinstance(it.get("id"), str) or it["id"] in ids:
            raise SubmitStop(f"a projection item has no id or a duplicate id: {it!r}")
        ids.add(it["id"])
        if it.get("basis") not in BASES:
            raise SubmitStop(f"{it['id']}: basis must be one of {list(BASES)}")
        h = _number(it.get("node_hours"), f"{it['id']}: node_hours")
        kind = it.get("kind")
        if kind in OTHER_KINDS:
            if kind == "used" and it["basis"] != "measured":
                raise SubmitStop(f"{it['id']}: a used item is measured (sacct), not {it['basis']}")
            kinds.add(kind)
            other += h
            other_ceil += other_ceiling(it)                   # N-L1: an opening's --time counts as its ceiling
        elif kind == "fit_pack":
            seed = it.get("seed")
            plan = {j["id"]: j for j in seed_jobs(seed)} if seed in SEEDS else {}
            if it["id"] not in plan or it.get("fits") != plan[it["id"]]["fits"]:
                raise SubmitStop(f"{it['id']}: not a packed job of the plan (id, seed and its four fits)")
            for f, fh in (it.get("per_fit_hours") or {}).items():
                if f not in it["fits"] or _number(fh, f"{it['id']}: {f}") > h:
                    raise SubmitStop(f"{it['id']}: per_fit_hours[{f}] is not a fit of the job or exceeds node_hours")
            if it["basis"] == "measured":
                measured.add(it["id"])
                ceils.setdefault(seed, {})[it["id"]] = h
            else:
                worst = _number(it.get("worst_case_node_hours"), f"{it['id']}: worst_case_node_hours")
                if worst < h:
                    raise SubmitStop(f"{it['id']}: worst_case_node_hours {worst} is below node_hours {h}")
                minutes = ceiling_minutes(worst)
                if minutes > plan[it["id"]]["limit_h"] * 60:
                    raise SubmitStop(f"{it['id']}: the ceiling {slurm_time(minutes)} (worst case {worst} x "
                                     f"{CEILING_FACTOR}) is above the job's limit of {plan[it['id']]['limit_h']} h")
                times[it["id"]] = slurm_time(minutes)
                ceils.setdefault(seed, {})[it["id"]] = minutes / 60
            packs.setdefault(seed, {})[it["id"]] = h
        else:
            raise SubmitStop(f"{it['id']}: unknown kind {kind!r}")
    missing = [k for k in OTHER_KINDS if k not in kinds]
    if missing:
        raise SubmitStop(f"the projection does not cover every job: no {missing} item")
    complete = {s for s in SEEDS if set(packs.get(s, {})) == {j["id"] for j in seed_jobs(s)}}
    partial = sorted(set(packs) - complete)
    if partial:
        raise SubmitStop(f"the projection covers only some packed jobs of seed(s) {partial}")
    totals = {"seed_1": other + sum(packs[1].values()) if 1 in complete else None,
              "all_seeds": other + sum(sum(packs[s].values()) for s in SEEDS) if complete == set(SEEDS) else None}
    ceilings = {"seed_1": other_ceil + sum(ceils[1].values()) if 1 in complete else None,
                "all_seeds": other_ceil + sum(sum(ceils[s].values()) for s in SEEDS) if complete == set(SEEDS) else None}
    stated = proj.get("totals")
    if not isinstance(stated, dict) or set(stated) != set(totals):
        raise SubmitStop("the projection's totals must be {seed_1, all_seeds}")
    for k, v in totals.items():
        if (v is None) != (stated[k] is None) or (v is not None and abs(_number(stated[k], k) - v) > 1e-6):
            raise SubmitStop(f"the projection's totals.{k} ({stated[k]}) differs from the sum of its items ({v})")
    need = "all_seeds" if any(s != 1 for s in seeds) else "seed_1"
    if totals[need] is None:
        raise SubmitStop("the projection does not cover every packed job of "
                         f"{'seeds 1-3' if need == 'all_seeds' else 'seed 1'}")
    done = sorted(j for s in seeds for j in (x["id"] for x in seed_jobs(s)) if j in measured)
    if done:
        raise SubmitStop(f"jobs to be submitted have measured items (already run?): {done}")
    if totals[need] > CAP_NODE_HOURS:
        raise CapExceeded(f"projected {totals[need]:.2f} node-hours ({need}) exceed the cap of {CAP_NODE_HOURS:g}")
    if ceilings[need] > CAP_NODE_HOURS + 1e-9:
        raise CapExceeded(f"the ceilings ({need}: used, non-fit items and every packed job's --time) sum to "
                          f"{ceilings[need]:.2f} node-hours, above the cap of {CAP_NODE_HOURS:g}")
    return {**totals, "ceiling_seed_1": ceilings["seed_1"], "ceiling_all_seeds": ceilings["all_seeds"],
            "ceilings_by_seed": {str(s): sum(ceils[s].values()) for s in sorted(complete)},
            "checked": need, "cap_node_hours": CAP_NODE_HOURS, "times": times, "measured_ids": sorted(measured)}


def check_live(root: Path, proj: dict, seeds: tuple[int, ...], checked: dict, sacct_run=None) -> dict:
    """Fix-check 20261119-155030Z N-M1, option (a) (integrator 20261119-155600Z ruling 2): when seeds 2-3 are
    submitted while earlier seeds are recorded, the recorded jobs count as ``cap_monitor.committed`` computes them
    from sacct (every run's elapsed, active remaining, the recorded --time of jobs not yet listed), plus this
    projection's ``used`` and non-fit items, plus the ceilings of the seeds now submitted; that must be within 96. A
    ``measured`` packed item of a recorded job is accepted only when sacct shows that job ended. Raises SubmitStop or
    CapExceeded; returns the live figures."""
    import cap_monitor as CAPM  # isic/scripts/cap_monitor.py (it imports this module; hence imported here)
    try:
        jobs, _, _ = CAPM.load_records(root)
        rows = CAPM.accounting(sorted(jobs), sacct_run or CAPM._run)
    except CAPM.MonitorStop as exc:
        raise SubmitStop(f"the recorded jobs cannot be read from sacct: {exc}") from None
    by_job = {(j["seed"], j["job"]): jid for jid, j in jobs.items()}
    for item_id in checked["measured_ids"]:
        seed = int(item_id[1:].split("_", 1)[0])
        jid = by_job.get((seed, item_id))
        runs = [r for r in rows if r["jid"] == jid]
        if jid is None or not runs or any(r["state"] in CAPM.ACTIVE for r in runs):
            raise SubmitStop(f"{item_id}: a measured item is accepted only for a recorded job that sacct shows ended")
    live = CAPM.committed(jobs, proj, rows)
    new = sum(checked["ceilings_by_seed"][str(s)] for s in seeds)
    total = live["committed"] + new
    if not CAPM.within_cap(total):
        raise CapExceeded(f"the recorded jobs as sacct shows them ({live['committed']:.2f} node-hours with this "
                          f"projection's used and non-fit items) plus the new seeds' ceilings ({new:.2f}) sum to "
                          f"{total:.2f}, above the cap of {CAP_NODE_HOURS:g}")
    return {"recorded_committed": live["committed"], "new_ceilings": new, "live_total": total}


def record_path(root: Path, seed: int, partial: bool = False) -> Path:
    return root / "logs" / "pack_submissions" / f"seed{seed}{'.partial' if partial else ''}.json"


def projection_copy(root: Path, sha: str) -> Path:
    return root / "logs" / "pack_submissions" / f"projection_{sha}.json"


def _write_exclusive(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(body, indent=2, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def store_projection(root: Path, raw: bytes, sha: str) -> None:
    """The projection next to the records, for the cap monitor (written once; an existing copy must be equal)."""
    p = projection_copy(root, sha)
    if p.exists():
        if p.read_bytes() != raw:
            raise SubmitStop(f"{p.name} exists with other content")
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "xb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())


def sbatch_argv(root: Path, commit: str, job: dict, after: list[str], time: str) -> list[str]:
    exp = f"ALL,ISIC_ROOT={root.as_posix()},ISIC_COMMIT={commit},PACK_FITS={pack_fits(job)}"
    exp += f",ISIC_MAX_RESTARTS={SENSITIVITY_MAX_RESTARTS if job['seed'] != 1 else SEED1_MAX_RESTARTS}"
    argv = ["sbatch", "--parsable", f"--export={exp}", f"--job-name=isic-{job['id'].replace('_', '-')}",
            f"--time={time}", f"--chdir={(root / 'logs').as_posix()}"]
    if job["seed"] != 1:
        argv.append(f"--nice={SENSITIVITY_NICE}")
    if after:
        argv.append("--dependency=afterok:" + ":".join(after))
    return [*argv, (root / "code" / commit / "isic" / "slurm" / "fit_pack.sbatch").as_posix()]


def _sbatch(argv: list[str]) -> str:
    return subprocess.run(argv, check=True, capture_output=True, text=True).stdout


def plan_seeds(root: Path, include_2_3: bool) -> tuple[int, ...]:
    """The seeds this call submits, in order (module docstring); raises SubmitStop."""
    done = {s for s in SEEDS if record_path(root, s).exists() or record_path(root, s, True).exists()}
    seeds = [] if 1 in done else [1]
    if include_2_3:
        seeds += [s for s in SEEDS[1:] if s not in done]
    if not seeds:
        raise SubmitStop("nothing to submit: seed 1 is already submitted; seeds 2-3 need --include-seeds-2-3"
                         if not include_2_3 else "nothing to submit: every seed is already submitted")
    return tuple(seeds)


def check_seed1_restarts(env=None) -> int:
    """Option A (integrator 20261119-194300Z; record fix 200600Z): MeluXina disables requeue, so a call that submits
    seed 1 requires ISIC_MAX_RESTARTS=0 in its environment; anything else (unset included) refuses before any
    sbatch. The value is exported explicitly to every seed 1 job and recorded."""
    got = (os.environ if env is None else env).get("ISIC_MAX_RESTARTS")
    if got != str(SEED1_MAX_RESTARTS):
        raise SubmitStop(f"seed 1 requires ISIC_MAX_RESTARTS={SEED1_MAX_RESTARTS} (option A: no requeue on "
                         f"MeluXina; integrator 20261119-194300Z), not {got!r}")
    return SEED1_MAX_RESTARTS


def submit(root: Path, commit: str, projection: Path, include_2_3: bool, dry_run: bool = False,
           runner=_sbatch, log=print, sacct_run=None, env=None) -> dict:
    """Checks everything, then submits seed by seed (seed 1 first). Raises SubmitStop before any sbatch."""
    if not commit or any(ch in commit for ch in ",+ /"):
        raise SubmitStop("--commit must be the code commit folder name")
    try:
        raw = projection.read_bytes()
        proj = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise SubmitStop(f"the projection file cannot be read: {exc}") from None
    seeds = plan_seeds(root, include_2_3)
    if 1 in seeds:
        check_seed1_restarts(env)
    if any(s != 1 for s in seeds) and DECL.exists(root):
        raise SubmitStop(f"the not-run declaration {DECL.FILE_NAME} exists: no seed 2-3 job is submitted after it "
                         "(row l.144; addendum 20261119-144800Z)")
    deferred = None
    recorded = any(record_path(root, s).exists() or record_path(root, s, True).exists() for s in SEEDS)
    if any(s != 1 for s in seeds):
        try:
            totals = check_projection(proj, seeds)
            if recorded:                                   # N-M1: the recorded jobs as sacct shows them
                totals["live"] = check_live(root, proj, tuple(s for s in seeds if s != 1), totals, sacct_run)
        except CapExceeded as exc:
            if 1 not in seeds:
                raise
            totals, seeds, deferred = check_projection(proj, (1,)), (1,), str(exc)
    else:
        totals = check_projection(proj, (1,))
    times = totals.pop("times")
    totals.pop("measured_ids")
    sha = hashlib.sha256(raw).hexdigest()
    log(f"PACK_PLAN seeds {list(seeds)} totals {json.dumps(totals, sort_keys=True)} projection {sha}")
    if deferred:
        log(f"SEEDS_2_3_DEFERRED {deferred}; seed 1 only in this call (integrator 20261119-144500Z ruling 2)")
    out = {"seeds": list(seeds), "totals": totals, "projection_sha256": sha, "jobs": {}, "deferred": deferred}
    if not dry_run:
        store_projection(root, raw, sha)
    for s in seeds:
        ids: dict[str, str] = {}
        for job in seed_jobs(s):
            argv = sbatch_argv(root, commit, job, [ids[a] for a in job["after"]], times[job["id"]])
            if dry_run:
                ids[job["id"]] = f"DRY{len(ids) + 1}"
                log("DRY_RUN " + " ".join(argv))
                continue
            try:
                jid = runner(argv).strip().split(";")[0]
                if not jid.isdigit():
                    raise ValueError(f"unexpected sbatch output {jid!r}")
            except (subprocess.CalledProcessError, OSError, ValueError) as exc:
                _write_exclusive(record_path(root, s, True), {"schema": RECORD_SCHEMA, "seed": s, "jobs": ids,
                                                              "times": {j: times[j] for j in ids},
                                                              "failed_job": job["id"], "error": str(exc),
                                                              "projection_sha256": sha, "label": LABEL,
                                                              "utc": _dt.datetime.now(_dt.UTC).strftime(
                                                                  "%Y-%m-%dT%H:%M:%SZ")})
                log(f"PACK_SUBMIT_STOP seed {s} job {job['id']}: {exc}; submitted so far {ids}")
                out["jobs"][s], out["stopped"] = ids, job["id"]
                return out
            ids[job["id"]] = jid
            log(f"SUBMITTED {job['id']} {jid} time {times[job['id']]} fits {pack_fits(job)}")
        out["jobs"][s] = ids
        if not dry_run:
            _write_exclusive(record_path(root, s), {
                "schema": RECORD_SCHEMA, "seed": s, "jobs": ids, "plan": seed_jobs(s), "commit": commit,
                "times": {j["id"]: times[j["id"]] for j in seed_jobs(s)},
                "nice": SENSITIVITY_NICE if s != 1 else 0,
                "max_restarts": SENSITIVITY_MAX_RESTARTS if s != 1 else SEED1_MAX_RESTARTS,
                "projection_sha256": sha, "totals": totals,
                "utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "label": LABEL})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--projection", required=True)
    ap.add_argument("--include-seeds-2-3", action="store_true",
                    help="also submit seeds 2 and 3 (only if the estimate and the ceiling of all seeds are within "
                         "the cap; otherwise seed 1 alone, exit 3)")
    ap.add_argument("--dry-run", action="store_true", help="print the sbatch lines; submit and record nothing")
    ap.add_argument("--opening-argv", choices=sorted(OPENING_ITEMS), default=None,
                    help="N-L1: only print the sbatch line of that opening job (--time from its projection item); "
                         "nothing is submitted or recorded")
    ap.add_argument("--figure-record", default=None, help="with --opening-argv validation_pass")
    ap.add_argument("--sensitivity-declaration", default=None, help="with --opening-argv validation_pass")
    ap.add_argument("--stage6-argv", choices=STAGE6_STEPS, default=None,
                    help="only print the sbatch line of that stage 6 job (--time from the cpu_analyses_on_gpu_nodes "
                         "item); nothing is submitted or recorded")
    a = ap.parse_args(argv)
    if a.stage6_argv:
        if a.opening_argv or a.figure_record or a.sensitivity_declaration:
            print("STAGE6_ARGV_REFUSED a stage 6 line takes no opening, figure record or declaration")
            return 2
        try:
            line = stage6_argv(Path(a.root), a.commit, json.loads(Path(a.projection).read_bytes()), a.stage6_argv)
        except (OSError, ValueError) as exc:
            print(f"STAGE6_ARGV_REFUSED the projection file cannot be read: {exc}")
            return 2
        except SubmitStop as exc:
            print(f"STAGE6_ARGV_REFUSED {exc}")
            return 2
        print("STAGE6_ARGV " + json.dumps(line))
        return 0
    if a.opening_argv:
        try:
            proj = json.loads(Path(a.projection).read_bytes())
            line = opening_argv(Path(a.root), a.commit, proj, a.opening_argv, a.figure_record,
                                a.sensitivity_declaration)
        except (OSError, ValueError) as exc:
            print(f"OPENING_ARGV_REFUSED the projection file cannot be read: {exc}")
            return 2
        except SubmitStop as exc:
            print(f"OPENING_ARGV_REFUSED {exc}")
            return 2
        print("OPENING_ARGV " + json.dumps(line))
        return 0
    try:
        out = submit(Path(a.root), a.commit, Path(a.projection), a.include_seeds_2_3, a.dry_run)
    except SubmitStop as exc:
        print(f"PACK_SUBMIT_REFUSED {exc}")
        return 2
    return 4 if "stopped" in out else 3 if out["deferred"] else 0


if __name__ == "__main__":
    sys.exit(main())
