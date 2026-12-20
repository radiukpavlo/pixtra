"""Synthetic controls of PI FINAL 20261119-1526 decision 2 (three seeds, a 96 node-hour cap, 4 fits per node): the
seed config and fit identities, the packing launcher ``isic/slurm/fit_pack.sbatch`` with 4 GPUs mocked (stub
interpreter and stub scontrol; no Slurm, no GPU), the packed submission order and the cap guard
(``isic/scripts/submit_packed.py`` with a stub sbatch), the completion verifier (seed 1 required, seeds 2-3 reported)
and the split between the primary analysis (seed 1) and the sensitivity block (seeds 2-3). The study is the synthetic
one of ``inc3_study`` (tiny CPU network) plus the six fits of one cell under seed 2. No ISIC data, no network.
Exploratory, not pre-registered."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC.parent / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts"), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_seeds as AS
import analyze_train as AT
import cap_monitor as CAPM
import fit as FIT
import fit_start as FST
import inc3_study as ST
import numpy as np
import pytest
import submit_packed as SP
import torch
import validation_pass as VP
import yaml
from isic2017 import adapter as AD
from isic2017 import analysis as AN
from isic2017 import common as CM
from isic2017 import declaration as DECL
from isic2017 import fit_admission as FA
from isic2017 import sealing as SE
from isic2017 import train as T
from test_isic2017_inc2 import _usable_bash

CPU = torch.device("cpu")
CFG = yaml.safe_load((ISIC / "configs" / "isic2017.yaml").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _seed1_option_a(monkeypatch):
    """Option A (integrator 194300Z): a seed 1 submit_packed call runs with ISIC_MAX_RESTARTS=0 in its environment."""
    monkeypatch.setenv("ISIC_MAX_RESTARTS", "0")


def _no_restart_env(env: dict) -> dict:
    """os.environ without the option A variable, so the fit_pack/run_step tests set the bound themselves."""
    env.pop("ISIC_MAX_RESTARTS", None)
    return env


# ------------------------------------------------------------------------------------------------ seeds and identities
def test_seed_config_and_folders():
    assert CFG["seeds"]["values"] == {1: 17, 2: 117, 3: 217} and CFG["seeds"]["primary"] == 1
    assert all(v == 17 + 100 * (n - 1) for n, v in CFG["seeds"]["values"].items())     # the declared rule
    assert CFG["classifier"]["seed"] == CFG["seeds"]["values"][1] == 17                 # seed 1 unchanged
    assert CFG["seeds"]["sensitivity"] == [2, 3] and FIT.SEEDS == (1, 2, 3)
    cfg = copy.deepcopy(CFG)
    assert FIT.seed_of(cfg) == 1 and FIT.fit_dirs(cfg, "rn50_gap", "0", False)[0].as_posix().endswith(
        "artifacts/rn50_gap/fold0")
    c2 = FIT.seeded(cfg, 2)
    assert c2["classifier"]["seed"] == 117 and c2["_seed"] == 2 and cfg["classifier"]["seed"] == 17
    out, ck = FIT.fit_dirs(c2, "rn50_gap", "full", False)
    assert out.as_posix().endswith("artifacts/rn50_gap/seed2/full") and ck.as_posix().endswith("ckpt/rn50_gap/seed2/full")
    assert FIT.fit_dirs(FIT.seeded(cfg, 1), "rn50_gap", "0", False) == FIT.fit_dirs(cfg, "rn50_gap", "0", False)
    with pytest.raises(RuntimeError, match="seed 1 only"):
        FIT.fit_dirs(c2, "rn50_gap", "0", True)
    with pytest.raises(RuntimeError):
        FIT.seeded(c2, 3)                                    # only from the config as loaded
    bad = copy.deepcopy(cfg)
    bad["classifier"]["seed"] = 18
    with pytest.raises(RuntimeError, match="declared value"):
        FIT.seed_of(bad)
    with pytest.raises(SystemExit):
        FIT.main(["--config", "x", "--run-config", "y", "--cell", "rn50_gap", "--smoke", "8", "--seed", "2"])


def test_fit_identities_differ_only_by_the_seed():
    cfg = {**copy.deepcopy(CFG), "_run": yaml.safe_load((ISIC / "configs" / "isic2017_run.yaml").read_text())["run"],
           "_config_sha256": "c" * 64}
    ids = {s: FIT.make_identity(FIT.seeded(cfg, s), "rn50_gap", "0", None, CPU, 16, 2, None, {"x": 1}, None)
           for s in FIT.SEEDS}
    assert [ids[s]["seed"] for s in FIT.SEEDS] == [1, 2, 3]
    assert [ids[s]["classifier"]["seed"] for s in FIT.SEEDS] == [17, 117, 217]
    for s in (2, 3):
        a, b = copy.deepcopy(ids[1]), copy.deepcopy(ids[s])
        assert a != b
        for d in (a, b):
            d.pop("seed")
            d["classifier"].pop("seed")
        assert a == b                                        # nothing else differs
    base = FIT.make_identity(cfg, "rn50_gap", "0", None, CPU, 16, 2, None, {"x": 1}, None)
    assert base == ids[1]                                    # the config as loaded is seed 1


# ------------------------------------------------------------------------------------------------ packing launcher
_STUB_PY = r"""#!/bin/bash
# stub interpreter: the code check passes; a fit records its slot and device, then follows $STUB_DIR/<key>.rc
case "$*" in *code_archive.py*) exit 0 ;; esac
cell=""; fold=""; seed=""
while [ $# -gt 0 ]; do
    case "$1" in --cell) cell=$2; shift ;; --fold) fold=$2; shift ;; --seed) seed=$2; shift ;; esac
    shift
done
key="${cell}_${fold}_${seed}"
echo "start $key gpu=$CUDA_VISIBLE_DEVICES slot=$ISIC_PACK_SLOT restart=$SLURM_RESTART_COUNT" >> "$STUB_LOG"
if [ -f "$STUB_DIR/$key.done" ]; then echo "verified $key" >> "$STUB_LOG"; exit 0; fi
rc=0
if [ -f "$STUB_DIR/$key.rc" ]; then rc=$(cat "$STUB_DIR/$key.rc"); fi
if [ "$rc" = "wait" ]; then
    trap 'echo "signalled $key" >> "$STUB_LOG"; exit 99' USR1
    while :; do sleep 0.1; done
fi
if [ "$rc" = "0" ]; then echo receipt > "$STUB_DIR/$key.done"; fi
exit "$rc"
"""
_STUB_SCONTROL = """#!/bin/bash
echo "scontrol $*" >> "$STUB_LOG"
exit "${STUB_SC_RC:-0}"
"""
_STUB_CAP = """#!/bin/bash
echo "capcheck $*" >> "$STUB_LOG"
exit "${STUB_CAP_RC:-0}"
"""
FOUR = "cnxt_grid:0:1+cnxt_grid:1:1+cnxt_grid:2:1+cnxt_grid:3:1"


@pytest.fixture()
def pack(tmp_path):
    root = tmp_path / "root"
    code = root / "code" / "abc"
    (code / "isic" / "slurm").mkdir(parents=True)
    shutil.copyfile(ISIC / "slurm" / "run_step.sh", code / "isic" / "slurm" / "run_step.sh")
    (tmp_path / "stub").mkdir()
    (tmp_path / "logs").mkdir()
    py, sc, cap = tmp_path / "py.sh", tmp_path / "sc.sh", tmp_path / "cap.sh"
    py.write_bytes(_STUB_PY.encode())
    sc.write_bytes(_STUB_SCONTROL.encode())
    cap.write_bytes(_STUB_CAP.encode())
    env = _no_restart_env({**os.environ, "ISIC_ROOT": root.as_posix(), "ISIC_COMMIT": "abc", "ISIC_PYTHON": py.as_posix(),
           "ISIC_SCONTROL": sc.as_posix(), "ISIC_CAP_PYTHON": cap.as_posix(),
           "STUB_LOG": (tmp_path / "stub.log").as_posix(),
           "STUB_DIR": (tmp_path / "stub").as_posix(), "SLURM_JOB_ID": "4242", "CUDA_VISIBLE_DEVICES": "0,1,2,3"})
    bash = _usable_bash()

    def run(fits=FOUR, count=0, rcs=None, script=None, **extra):
        for key, rc in (rcs or {}).items():
            (tmp_path / "stub" / f"{key}.rc").write_text(str(rc))
        e = {**env, "PACK_FITS": fits, "SLURM_RESTART_COUNT": str(count), **extra}
        cmd = [bash, (ISIC / "slurm" / "fit_pack.sbatch").as_posix()] if script is None else \
            [bash, "-c", script, "x", (ISIC / "slurm" / "fit_pack.sbatch").as_posix(), env["STUB_LOG"]]
        r = subprocess.run(cmd, cwd=tmp_path / "logs", env=e, capture_output=True, text=True, check=False, timeout=120)
        log = (tmp_path / "stub.log").read_text().splitlines() if (tmp_path / "stub.log").exists() else []
        (tmp_path / "stub.log").unlink(missing_ok=True)
        return r, log
    return run, tmp_path


def _starts(log):
    return sorted(ln.split()[1:3] for ln in log if ln.startswith("start "))


def test_pack_runs_one_process_per_gpu_with_its_own_receipts(pack):
    run, tmp = pack
    r, log = run()
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert _starts(log) == [[f"cnxt_grid_{k}_1", f"gpu={k}"] for k in range(4)]   # exactly one device each
    assert {ln.split()[3] for ln in log if ln.startswith("start ")} == {f"slot={k}" for k in range(4)}
    assert sorted(p.name for p in (tmp / "stub").glob("*.done")) == [f"cnxt_grid_{k}_1.done" for k in range(4)]
    assert len(list((tmp / "logs").glob("slot_4242_r0_*_seed1.out"))) == 4             # one log per fit
    assert "PACK_DONE all 4 fits" in r.stdout and not any(ln.startswith("scontrol") for ln in log)
    r, log = run(fits="rn50_gap:full:2", CUDA_VISIBLE_DEVICES="3", ISIC_MAX_RESTARTS="0")   # a short job; seed 2
    assert r.returncode == 0 and _starts(log) == [["rn50_gap_full_2", "gpu=3"]]


def test_pack_requeue_of_one_fit_resumes_the_completed_fits_as_done(pack):
    run, tmp = pack
    r, log = run(rcs={"cnxt_grid_2_1": 99})
    assert r.returncode == 99, (r.stdout, r.stderr)
    assert [ln for ln in log if ln.startswith("scontrol")] == ["scontrol requeue 4242"]   # the whole job, once
    cap = [ln for ln in log if ln.startswith("capcheck")]                                  # the cap check first
    assert len(cap) == 1 and cap[0].endswith("isic/scripts/cap_monitor.py requeue-check --root "
                                             f"{(tmp / 'root').as_posix()} --job 4242")
    assert log.index(cap[0]) < log.index("scontrol requeue 4242")
    assert "PACK_SLOT 2 cnxt_grid:2:1 gpu 2 exit 99" in r.stdout
    assert sorted(p.name for p in (tmp / "stub").glob("*.done")) == [f"cnxt_grid_{k}_1.done" for k in (0, 1, 3)]
    (tmp / "stub" / "cnxt_grid_2_1.rc").write_text("0")                                  # the rerun completes it
    r, log = run(count=1)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert sorted(ln.split()[1] for ln in log if ln.startswith("verified")) == [f"cnxt_grid_{k}_1" for k in (0, 1, 3)]
    assert len(list((tmp / "stub").glob("*.done"))) == 4 and not any(ln.startswith("scontrol") for ln in log)


def test_pack_a_hard_failure_is_never_masked(pack):
    run, tmp = pack
    r, log = run(rcs={"cnxt_grid_1_1": 5, "cnxt_grid_2_1": 99})
    assert r.returncode == 96, (r.stdout, r.stderr)
    assert "PACK_STOP hard failure in slot(s) 1" in r.stdout and not any(ln.startswith("scontrol") for ln in log)
    assert sorted(p.name for p in (tmp / "stub").glob("*.done")) == ["cnxt_grid_0_1.done", "cnxt_grid_3_1.done"]
    r, log = run(rcs={"cnxt_grid_1_1": 0, "cnxt_grid_2_1": 2})                          # a refused start (exit 2)
    assert r.returncode == 96 and "slot(s) 2" in r.stdout
    (tmp / "root" / "code" / "abc" / "isic" / "slurm" / "run_step.sh").unlink()         # no exit record at all
    r, log = run(fits="rn50_gap:0:1")
    assert r.returncode == 96 and "exit none" in r.stdout and log == []


def test_pack_restart_bound_per_fit(pack):
    run, tmp = pack
    r, log = run(count=4)                                                               # above the bound
    assert r.returncode == 97 and log == [] and "nothing started" in r.stdout
    r, log = run(count=3, rcs={"cnxt_grid_0_1": 99})                                   # a requeue at the bound
    assert r.returncode == 97, (r.stdout, r.stderr)
    assert len(_starts(log)) == 4 and not any(ln.startswith("scontrol") for ln in log)
    (tmp / "stub" / "cnxt_grid_0_1.rc").write_text("99")
    r, log = run(count=2, STUB_SC_RC="1")                                               # the requeue request fails
    assert r.returncode == 98 and [ln for ln in log if ln.startswith("scontrol")] == ["scontrol requeue 4242"]


@pytest.mark.parametrize(("fits", "gpus"), [
    ("", "0,1,2,3"), (FOUR + "+rn50_gap:0:1", "0,1,2,3"), ("cnxt_grid:5:1", "0"), ("cnxt_grid:0:4", "0"),
    ("cnxt_grid:0:1+cnxt_grid:0:1", "0,1"), ("cnxt_grid,0,1", "0"), (FOUR, "0,1,2")])
def test_pack_refuses_a_malformed_job_before_any_fit(pack, fits, gpus):
    run, _ = pack
    r, log = run(fits=fits, CUDA_VISIBLE_DEVICES=gpus)
    assert r.returncode in (95, 1) and log == [], (r.stdout, r.stderr)                 # 1: PACK_FITS empty (:?)
    assert r.returncode == (1 if fits == "" else 95)


def test_pack_forwards_usr1_to_every_fit(pack):
    run, _ = pack
    script = ('bash "$1" & P=$!; for _ in $(seq 1 300); do grep -q "start cnxt_grid_1_1" "$2" 2>/dev/null && break; '
              'sleep 0.1; done; sleep 0.5; kill -USR1 "$P"; wait "$P"; rc=$?; '
              'while kill -0 "$P" 2>/dev/null; do wait "$P"; rc=$?; done; exit "$rc"')
    r, log = run(rcs={"cnxt_grid_1_1": "wait"}, script=script)
    assert r.returncode == 99, (r.stdout, r.stderr, log)
    assert "signalled cnxt_grid_1_1" in log and "scontrol requeue 4242" in log


def test_run_step_defers_the_requeue_to_the_packing_launcher(pack):
    _, tmp = pack
    bash = _usable_bash()
    (tmp / "stub" / "x_0_1.rc").write_text("99")
    script = ('export ISIC_REQUEUE_BY_PARENT=1; exec bash "$1" isic/steps/fit_start.py --cell x --fold 0 --seed 1')
    r = subprocess.run([bash, "-c", script, "x", (ISIC / "slurm" / "run_step.sh").as_posix()],
                       env=_no_restart_env({**os.environ, "ISIC_ROOT": (tmp / "root").as_posix(),
                            "ISIC_COMMIT": "abc", "ISIC_PYTHON": (tmp / "py.sh").as_posix(),
                            "ISIC_SCONTROL": (tmp / "sc.sh").as_posix(), "STUB_LOG": (tmp / "s.log").as_posix(),
                            "STUB_DIR": (tmp / "stub").as_posix(), "SLURM_JOB_ID": "7", "SLURM_RESTART_COUNT": "1"}),
                       capture_output=True, text=True, check=False, timeout=60)
    assert r.returncode == 99 and "deferred to the packing launcher" in r.stdout
    assert "scontrol" not in (tmp / "s.log").read_text()


def test_pack_cap_check_refusal_ends_a_seed_1_job_as_97_without_requeue(pack):
    """Ruling 1(2): above the cap even after cancelling seeds 2-3, or when the check cannot run, no requeue."""
    run, _ = pack
    for rc in ("1", "2"):
        r, log = run(rcs={"cnxt_grid_2_1": 99}, STUB_CAP_RC=rc)
        assert r.returncode == 97, (r.stdout, r.stderr)
        assert f"the cap check refused the requeue (exit {rc})" in r.stdout
        assert any(ln.startswith("capcheck") for ln in log) and not any(ln.startswith("scontrol") for ln in log)


def test_pack_a_seed_1_rerun_passes_the_cap_check_before_any_slot(pack):
    """Fix-check 20261119-155030Z N-H1 (ruling 155600Z 1): a rerun (count > 0, e.g. Slurm's own requeue after a node
    failure) of a seed 1 job runs requeue-check before any slot; refused -> 97, nothing started; a first run
    (count 0) makes no call."""
    run, tmp = pack
    for rc in ("1", "2"):
        r, log = run(count=1, STUB_CAP_RC=rc)
        assert r.returncode == 97 and "refused this seed 1 rerun" in r.stdout, (r.stdout, r.stderr)
        assert [ln.split()[-4:] for ln in log] == [["--root", (tmp / "root").as_posix(), "--job", "4242"]]
        assert _starts(log) == []
    r, log = run(count=1)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert log[0].startswith("capcheck ") and "requeue-check" in log[0] and len(_starts(log)) == 4
    r, log = run()
    assert r.returncode == 0 and not any(ln.startswith("capcheck") for ln in log)


def test_pack_seeds_2_3_never_requeue_and_one_seed_per_job(pack):
    """Ruling 1(2): a seed 2-3 job runs only with ISIC_MAX_RESTARTS=0; its 99 ends as 97 (not run), with no cap
    check and no requeue; a job never mixes seeds."""
    run, _ = pack
    two = "cnxt_grid:0:2+cnxt_grid:1:2+cnxt_grid:2:2+cnxt_grid:3:2"
    r, log = run(fits=two)                                                              # default bound 3: refused
    assert r.returncode == 95 and log == [] and "ISIC_MAX_RESTARTS=0" in r.stdout
    r, log = run(fits=two, rcs={"cnxt_grid_1_2": 99}, ISIC_MAX_RESTARTS="0")
    assert r.returncode == 97 and "restart bound reached" in r.stdout, (r.stdout, r.stderr)
    assert not any(ln.startswith(("capcheck", "scontrol")) for ln in log)
    r, log = run(fits=two, count=1, ISIC_MAX_RESTARTS="0")                              # a pre-emption requeue
    assert r.returncode == 97 and log == [] and "nothing started" in r.stdout
    r, log = run(fits="cnxt_grid:0:1+cnxt_grid:1:2", ISIC_MAX_RESTARTS="0")
    assert r.returncode == 95 and log == [] and "one seed only" in r.stdout


def test_pack_job_file_header():
    text = (ISIC / "slurm" / "fit_pack.sbatch").read_text(encoding="ascii")
    for line in ("#SBATCH --requeue", "#SBATCH --gres=gpu:4", "#SBATCH --signal=B:USR1@600",
                 "#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__"):
        assert line in text
    assert text.index("exit 97") < text.index('bash "$RUN_STEP" isic/steps/fit_start.py')
    assert "ISIC_REQUEUE_BY_PARENT=1" in text and '--seed "$seed"' in text and "ISIC_EXIT_FILE=" in text
    run = (ISIC / "slurm" / "run_step.sh").read_text(encoding="ascii")
    assert run.index("trap 'echo \"$?\" > \"$ISIC_EXIT_FILE\"' EXIT") < run.index("exit 97")
    sub = (ISIC / "slurm" / "submit_study.sh").read_text(encoding="ascii")
    assert "isic/scripts/submit_packed.py" in sub and "fit_fold.sbatch" not in sub


# ------------------------------------------------------------------------------------------------ order and cap guard
def _projection(path: Path, per_job: float, seeds=(1, 2, 3), other: float = 1.0, worst: float = 1.0,
                **over) -> Path:
    """A synthetic projection: ``per_job`` node-hours for a ConvNeXt or full-train job, half of it for a ResNet-50
    fold job (limit 3 h); worst case = ``worst`` x node_hours; one item of each non-fit kind with ``other`` hours.
    Per seed: estimate 5 x per_job, ceiling about 5.5 x per_job x worst."""
    items = [{"id": i, "kind": k, "node_hours": other, "basis": "measured" if k == "used" else "estimated"}
             for i, k in (("used_smoke", "used"), ("cache_train", "cache"), ("validation_pass", "validation"),
                          ("test_opening", "test"))]
    for s in seeds:
        for j in SP.seed_jobs(s):
            h = per_job / 2 if j["limit_h"] == 3 else per_job
            items.append({"id": j["id"], "kind": "fit_pack", "seed": s, "fits": j["fits"], "node_hours": h,
                          "worst_case_node_hours": h * worst, "basis": "estimated",
                          "per_fit_hours": {f: h for f in j["fits"]}})
    packs = {s: sum(i["node_hours"] for i in items if i.get("seed") == s) for s in seeds}
    totals = {"seed_1": 4 * other + packs[1] if 1 in seeds else None,
              "all_seeds": 4 * other + sum(packs.values()) if set(seeds) == {1, 2, 3} else None}
    body = {"schema": SP.PROJECTION_SCHEMA, "created_utc": "2026-11-21T05:00:00Z", "written_by": "ISIC code lane",
            "source": "synthetic", "cap_node_hours": 96, "unit": "node_hours_whole_node_wall", "fits_per_job": 4,
            "items": items, "totals": totals, **over}
    path.write_text(json.dumps(body))
    return path


class _Sbatch:
    def __init__(self):
        self.calls = []

    def __call__(self, argv):
        self.calls.append(argv)
        return f"{1000 + len(self.calls)};meluxina\n"


def _seed(argv) -> str:
    """The seed of an sbatch line, from its PACK_FITS export."""
    return argv[2].split("PACK_FITS=", 1)[1].split(",", 1)[0].rsplit(":", 1)[1]


def _opt(argv, name):
    return next((a.split("=", 1)[1] for a in argv if a.startswith(f"--{name}=")), None)


def test_seed_jobs_pack_24_fits_into_6_node_jobs():
    for s in SP.SEEDS:
        jobs = SP.seed_jobs(s)
        assert len(jobs) == 6 and all(len(j["fits"]) == 4 and j["seed"] == s for j in jobs)
        fits = [f for j in jobs for f in j["fits"]]
        assert sorted(fits) == sorted(f"{c}/{k}" for c in T.CELL_IDS for k in FIT.FITS)
        assert jobs[-1]["fits"] == [f"{c}/full" for c in T.CELL_IDS]
        assert jobs[-1]["after"] == [j["id"] for j in jobs[:5]] and all(not j["after"] for j in jobs[:5])
        assert [j["limit_h"] for j in jobs] == [8, 8, 8, 3, 3, 10]
    assert SP.pack_fits(SP.seed_jobs(2)[0]) == "cnxt_grid:0:2+cnxt_grid:1:2+cnxt_grid:2:2+cnxt_grid:3:2"


def test_h1_time_is_the_ceiling_from_the_worst_case_never_above_the_limit(tmp_path):
    """Review 20261119-143820Z H1 fix 1: --time = ceil(worst case x 1.1) in minutes; above a per-backbone limit the
    projection is refused; the ceiling sum (used + non-fit + every --time) must be within 96 as well."""
    root, sb = tmp_path / "root", _Sbatch()
    out = SP.submit(root, "abc", _projection(tmp_path / "p.json", 4.0, worst=1.2), False, runner=sb,
                    log=lambda *_: None)
    # cnxt: 4.0 x 1.2 x 1.1 = 5.28 h = 316.8 -> 317 min; rn50: 2.0 x 1.2 x 1.1 = 2.64 h = 158.4 -> 159 min;
    # full: as cnxt
    assert [_opt(c, "time") for c in sb.calls] == ["05:17:00"] * 3 + ["02:39:00"] * 2 + ["05:17:00"]
    assert out["totals"]["ceiling_seed_1"] == pytest.approx(4 + (4 * 317 + 2 * 159) / 60)
    rec = json.loads(SP.record_path(root, 1).read_text())
    assert rec["times"]["s1_p4"] == "02:39:00" and rec["max_restarts"] == 0 and rec["nice"] == 0
    assert SP.projection_copy(root, out["projection_sha256"]).read_bytes() == (tmp_path / "p.json").read_bytes()
    with pytest.raises(SP.SubmitStop, match="above the job's limit of 3 h"):          # rn50: 2.75 x 1.1 > 3 h
        SP.check_projection(json.loads(_projection(tmp_path / "q.json", 5.5).read_text()), (1,))
    with pytest.raises(SP.SubmitStop, match="below node_hours"):
        SP.check_projection(json.loads(_projection(tmp_path / "r.json", 4.0, worst=0.9).read_text()), (1,))
    body = json.loads(_projection(tmp_path / "s.json", 4.0).read_text())
    del body["items"][4]["worst_case_node_hours"]
    with pytest.raises(SP.SubmitStop, match="worst_case_node_hours"):
        SP.check_projection(body, (1,))
    # estimate within the cap (12 + 75 = 87) but ceilings above it (12 + 3 x 30 = 102): refused for all seeds
    over = json.loads(_projection(tmp_path / "t.json", 5.0, other=3.0, worst=1.09).read_text())
    with pytest.raises(SP.CapExceeded, match="ceilings .*above the cap"):
        SP.check_projection(over, (1, 2, 3))
    assert SP.check_projection(over, (1,))["ceiling_seed_1"] == pytest.approx(42.0)


def test_h1_used_items_are_measured_and_required(tmp_path):
    """Review H1 fix 3: the node-hours already spent (access test, smoke, ...) are a required ``used`` item."""
    body = json.loads(_projection(tmp_path / "p.json", 4.0).read_text())
    body["items"][0]["basis"] = "estimated"
    with pytest.raises(SP.SubmitStop, match="a used item is measured"):
        SP.check_projection(body, (1,))
    body = json.loads(_projection(tmp_path / "p.json", 4.0).read_text())
    body["items"] = body["items"][1:]
    body["totals"] = {"seed_1": body["totals"]["seed_1"] - 1, "all_seeds": body["totals"]["all_seeds"] - 1}
    with pytest.raises(SP.SubmitStop, match="no \\['used'\\] item"):
        SP.check_projection(body, (1,))


def test_seed_1_first_then_seeds_2_3_only_behind_the_flag_and_the_cap(tmp_path):
    root, sb = tmp_path / "root", _Sbatch()
    ok = _projection(tmp_path / "ok.json", 5.0)                       # all seeds: 4 + 75 = 79; ceilings 86.5
    over = _projection(tmp_path / "over.json", 5.0, other=6.0)        # seed 1: 49; all seeds: 24 + 75 = 99 > 96
    logs = []
    out = SP.submit(root, "abc", over, True, runner=sb, log=logs.append)      # ruling 2: seed 1 alone, 2-3 deferred
    assert out["seeds"] == [1] and len(sb.calls) == 6 and "exceed the cap" in out["deferred"]
    assert any(m.startswith("SEEDS_2_3_DEFERRED") for m in logs)
    assert [c[-1].endswith("isic/slurm/fit_pack.sbatch") for c in sb.calls] == [True] * 6
    assert all("PACK_FITS=" in c[2] and ":1+" in c[2] for c in sb.calls)
    assert sb.calls[5][-2] == "--dependency=afterok:1001:1002:1003:1004:1005"
    rec = json.loads(SP.record_path(root, 1).read_text())
    assert rec["jobs"] == {f"s1_p{k}": str(1000 + k) for k in range(1, 7)} and rec["totals"]["checked"] == "seed_1"
    with pytest.raises(SP.SubmitStop, match="already submitted"):    # no flag: seeds 2-3 are never submitted
        SP.submit(root, "abc", ok, False, runner=sb, log=lambda *_: None)
    with pytest.raises(SP.CapExceeded, match="exceed the cap"):        # seed 1 is in: over the cap refuses
        SP.submit(root, "abc", over, True, runner=sb, log=lambda *_: None)
    assert len(sb.calls) == 6
    done = _Slurm({str(1000 + k): [("COMPLETED", 3 * 3600, 330)] for k in range(1, 7)})   # seed 1: 6 x 3 h used
    out = SP.submit(root, "abc", ok, True, runner=sb, log=lambda *_: None, sacct_run=done)
    assert out["seeds"] == [2, 3] and len(sb.calls) == 18 and out["totals"]["all_seeds"] == pytest.approx(79.0)
    assert out["totals"]["live"]["live_total"] == pytest.approx(1 + 18 + 3 + 2 * 27.5)    # N-M1: sacct, not estimates
    assert [_seed(c) for c in sb.calls[6:]] == ["2"] * 6 + ["3"] * 6
    assert sb.calls[11][-2] == "--dependency=afterok:1007:1008:1009:1010:1011"
    with pytest.raises(SP.SubmitStop, match="every seed is already submitted"):
        SP.submit(root, "abc", ok, True, runner=sb, log=lambda *_: None)
    assert SP.main(["--root", str(tmp_path / "r2"), "--commit", "abc", "--projection", str(over),
                    "--include-seeds-2-3", "--dry-run"]) == 3                 # exit 3: seeds 2-3 deferred


def test_m1_seeds_2_3_carry_nice_every_seed_carries_no_requeue(tmp_path):
    """Review M1 / ruling 2: every seed 2-3 sbatch line has --nice=10000 (no seed 1 line). Option A (194300Z) and
    record fix (b) (200600Z): every line, seed 1 included, exports ISIC_MAX_RESTARTS=0, and each record says 0."""
    root, sb = tmp_path / "root", _Sbatch()
    out = SP.submit(root, "abc", _projection(tmp_path / "ok.json", 5.0), True, runner=sb, log=lambda *_: None)
    assert out["seeds"] == [1, 2, 3] and len(sb.calls) == 18
    seed_of = [_seed(c) for c in sb.calls]
    assert seed_of == ["1"] * 6 + ["2"] * 6 + ["3"] * 6                             # seed 1 first
    for c, s in zip(sb.calls, seed_of, strict=True):
        assert c[2].endswith(",ISIC_MAX_RESTARTS=0") and c[2].count("ISIC_MAX_RESTARTS") == 1
        assert ("--nice=10000" in c) == (s != "1")
    for s in SP.SEEDS:
        assert json.loads(SP.record_path(root, s).read_text())["max_restarts"] == 0


@pytest.mark.parametrize("value", [None, "", "3", "00", " 0", "1"])
def test_option_a_a_seed_1_call_without_isic_max_restarts_0_is_refused(tmp_path, monkeypatch, value):
    """Record fix (b) (integrator 20261119-200600Z): a call that submits seed 1 requires ISIC_MAX_RESTARTS=0 in its
    environment; unset or any other value refuses before any sbatch, dry run included, and main exits 2."""
    if value is None:
        monkeypatch.delenv("ISIC_MAX_RESTARTS", raising=False)
    else:
        monkeypatch.setenv("ISIC_MAX_RESTARTS", value)
    root, sb = tmp_path / "root", _Sbatch()
    ok = _projection(tmp_path / "ok.json", 5.0)
    for dry in (True, False):
        with pytest.raises(SP.SubmitStop, match="seed 1 requires ISIC_MAX_RESTARTS=0"):
            SP.submit(root, "abc", ok, True, dry_run=dry, runner=sb, log=lambda *_: None)
    assert sb.calls == [] and not SP.record_path(root, 1).exists()
    assert SP.main(["--root", str(root), "--commit", "abc", "--projection", str(ok), "--dry-run"]) == 2
    assert SP.check_seed1_restarts({"ISIC_MAX_RESTARTS": "0"}) == 0               # the env parameter, explicitly
    with pytest.raises(SP.SubmitStop, match="not None"):
        SP.check_seed1_restarts({})


def test_option_a_a_later_seeds_2_3_call_does_not_need_the_seed_1_variable(tmp_path, monkeypatch):
    """The seed 1 requirement applies only to a call that submits seed 1; seeds 2-3 export their own 0."""
    root, sb = tmp_path / "root", _Sbatch()
    ok = _projection(tmp_path / "ok.json", 5.0)
    SP.submit(root, "abc", ok, False, runner=sb, log=lambda *_: None)
    monkeypatch.delenv("ISIC_MAX_RESTARTS")
    done = _Slurm({str(1000 + k): [("COMPLETED", 3 * 3600, 330)] for k in range(1, 7)})
    out = SP.submit(root, "abc", ok, True, runner=sb, log=lambda *_: None, sacct_run=done)
    assert out["seeds"] == [2, 3] and all(c[2].endswith(",ISIC_MAX_RESTARTS=0") for c in sb.calls[6:])


def test_seeds_1_to_3_in_one_call_and_dry_run(tmp_path):
    root, sb = tmp_path / "root", _Sbatch()
    ok = _projection(tmp_path / "ok.json", 5.0)
    assert SP.submit(root, "abc", ok, True, dry_run=True, runner=sb, log=lambda *_: None)["seeds"] == [1, 2, 3]
    assert sb.calls == [] and not SP.record_path(root, 1).exists() and not (root / "logs").exists()
    out = SP.submit(root, "abc", ok, True, runner=sb, log=lambda *_: None)
    assert out["seeds"] == [1, 2, 3] and len(sb.calls) == 18 and out["deferred"] is None


@pytest.mark.parametrize(("over", "match"), [
    ({"cap_node_hours": 128}, "cap of 128"),
    ({"totals": {"seed_1": 1.0, "all_seeds": 94.0}}, "differs from the sum"),
    ({"unit": "gpu_hours"}, "whole-node"),
    ({"schema": "isic2017.node_hour_projection/1"}, "is not a"),
])
def test_cap_guard_refuses_a_bad_projection(tmp_path, over, match):
    sb = _Sbatch()
    p = _projection(tmp_path / "p.json", 5.0, **over)
    with pytest.raises(SP.SubmitStop, match=match):
        SP.submit(tmp_path / "root", "abc", p, False, runner=sb, log=lambda *_: None)
    assert sb.calls == []


def test_cap_guard_coverage_rules(tmp_path):
    seed1 = _projection(tmp_path / "s1.json", 5.0, seeds=(1,), other=17.0)          # 68 + 25 = 93
    assert SP.check_projection(json.loads(seed1.read_text()), (1,))["seed_1"] == pytest.approx(93.0)
    with pytest.raises(SP.SubmitStop, match="every packed job of seeds 1-3"):        # seeds 2-3 not projected
        SP.check_projection(json.loads(seed1.read_text()), (2, 3))
    with pytest.raises(SP.SubmitStop, match="exceed the cap"):
        SP.check_projection(json.loads(_projection(tmp_path / "x.json", 5.0, seeds=(1,), other=18.0).read_text()),
                            (1,))
    body = json.loads(_projection(tmp_path / "y.json", 1.0).read_text())
    body["items"] = [i for i in body["items"] if i["kind"] != "test"]
    with pytest.raises(SP.SubmitStop, match="no \\['test'\\] item"):
        SP.check_projection(body, (1,))
    body = json.loads(_projection(tmp_path / "z.json", 1.0).read_text())
    body["items"] = [i for i in body["items"] if i["id"] != "s2_p4"]
    with pytest.raises(SP.SubmitStop, match="only some packed jobs"):
        SP.check_projection(body, (1,))
    body = json.loads(_projection(tmp_path / "w.json", 1.0).read_text())
    body["items"][5]["fits"] = list(reversed(body["items"][5]["fits"]))
    with pytest.raises(SP.SubmitStop, match="not a packed job of the plan"):
        SP.check_projection(body, (1,))
    body = json.loads(_projection(tmp_path / "v.json", 1.0).read_text())
    body["items"][1]["basis"] = "guessed"
    with pytest.raises(SP.SubmitStop, match="basis"):
        SP.check_projection(body, (1,))
    body = json.loads(_projection(tmp_path / "u.json", 1.0).read_text())
    body["items"][4]["basis"] = "measured"                                            # s1_p1 already run?
    with pytest.raises(SP.SubmitStop, match="measured items"):
        SP.check_projection(body, (1,))


def test_a_failed_sbatch_stops_and_records_the_partial_seed(tmp_path):
    root, n = tmp_path / "root", []

    def flaky(argv):
        n.append(argv)
        if len(n) == 3:
            raise subprocess.CalledProcessError(1, argv)
        return str(500 + len(n))
    out = SP.submit(root, "abc", _projection(tmp_path / "p.json", 5.0), False, runner=flaky, log=lambda *_: None)
    assert out["stopped"] == "s1_p3" and out["jobs"][1] == {"s1_p1": "501", "s1_p2": "502"}
    part = json.loads(SP.record_path(root, 1, True).read_text())
    assert part["failed_job"] == "s1_p3" and set(part["times"]) == {"s1_p1", "s1_p2"}
    with pytest.raises(SP.SubmitStop, match="already submitted"):              # never resubmitted by itself
        SP.submit(root, "abc", _projection(tmp_path / "p.json", 5.0), False, runner=flaky, log=lambda *_: None)


# ------------------------------------------------------------------------------------------------ cap monitor (H1 2, 4)
class _Slurm:
    """A synthetic sacct/scancel: ``rows`` maps a job id to its runs (state, elapsed s, limit min)."""

    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def __call__(self, argv):
        self.calls.append(argv)
        if argv[0] == "scancel":
            for jid in argv[1:]:
                self.rows[jid] = [(("CANCELLED" if st in CAPM.ACTIVE else st), e, lim) for st, e, lim in self.rows[jid]]
            return ""
        ids = argv[argv.index("-j") + 1].split(",")
        return "".join(f"{jid}|{st}|{e}|{lim}|1\n" for jid in ids for st, e, lim in self.rows.get(jid, []))


def _submitted(tmp_path, other=1.0):
    root, sb = tmp_path / "root", _Sbatch()
    SP.submit(root, "abc", _projection(tmp_path / "p.json", 4.0, other=other), True, runner=sb, log=lambda *_: None)
    jids = {s: json.loads(SP.record_path(root, s).read_text())["jobs"] for s in SP.SEEDS}
    return root, jids


def test_cap_monitor_cancels_seeds_2_3_at_the_cap_with_a_declaration(tmp_path):
    root, jids = _submitted(tmp_path)                       # ceilings per seed: 4 x 4.4 + 2 x 2.2 = 22 h
    rows = {j: [("PENDING", 0, 264 if not k.endswith(("p4", "p5")) else 132)] for s in SP.SEEDS
            for k, j in jids[s].items()}
    slurm, out = _Slurm(rows), []
    assert CAPM.check(root, run=slurm, log=out.append) == 0                          # 4 + 66 = 70 < 96
    assert not any(c[0] == "scancel" for c in slurm.calls)
    # seed 1's p1 was requeued twice at its full limit (2 x 4.4 h used) and runs again: 4 + 8.8 + 66 = 78.8
    p1 = jids[1]["s1_p1"]
    rows[p1] = [("REQUEUED", 264 * 60, 264), ("REQUEUED", 264 * 60, 264), ("RUNNING", 0, 264)]
    assert CAPM.check(root, run=slurm, log=out.append) == 0
    rows[p1] += [("REQUEUED", 264 * 60, 264)] * 4                                   # + 17.6 h: 96.4 >= 96
    rc = CAPM.check(root, run=slurm, log=out.append)
    assert rc == 5, out
    cancelled = next(c for c in slurm.calls if c[0] == "scancel")[1:]
    assert sorted(cancelled) == sorted([*jids[2].values(), *jids[3].values()])      # never a seed 1 job
    assert [p.name for p in (root / "logs" / "declarations").iterdir()] == [DECL.FILE_NAME]   # the single file
    d = DECL.load(DECL.path(root))
    assert d["seeds"] == [2, 3] and d["declared_by"] == "cap monitor (ISIC code lane)"
    # addendum 20261119-144800Z: the basis is measured usage plus the projection and the ceilings only
    assert d["basis"] == DECL.CAP_BASIS == ("measured node-hours (sacct) plus the projection and the remaining "
                                             "ceilings only")
    ev = d["evidence"]
    assert ev["committed"] == pytest.approx(96.4) and ev["used_packed"] == pytest.approx(26.4)
    assert ev["used_before"] == 1.0 and ev["non_fit"] == 3.0 and ev["cap"] == 96.0
    assert ev["projection_sha256"] == json.loads(SP.record_path(root, 1).read_text())["projection_sha256"]
    assert sorted(ev["cancelled_jobs"]) == sorted(cancelled) and set(ev) == {
        *DECL.CAP_EVIDENCE, "projection_sha256", "cancelled_jobs", "sacct_jobs"}       # no metric, loss or log
    assert CAPM.check(root, run=slurm, log=out.append) == 0                          # 4 + 26.4 + 22 = 52.4
    rows[p1] += [("REQUEUED", 264 * 60, 264)] * 10                                  # at the cap again
    n = len(slurm.calls)
    assert CAPM.check(root, run=slurm, log=out.append) == 6                          # never a second declaration
    assert not any(c[0] == "scancel" for c in slurm.calls[n:]) and DECL.load(DECL.path(root)) == d
    with pytest.raises(DECL.DeclarationError, match="exists already"):              # the integrator's: refused too
        CAPM.declare(root, "stand-in integrator", run=slurm, log=out.append)
    assert CAPM.main(["declare", "--root", str(root), "--declared-by", "stand-in integrator"]) == 2


def test_n_m1_a_later_seeds_2_3_call_counts_seed_1_as_sacct_shows_it(tmp_path):
    """Fix-check 20261119-155030Z N-M1 (option a; ruling 155600Z 2): seed 1's part comes from sacct and the recorded
    --time, not from the later projection's (smaller) worst cases; a measured item needs a job sacct shows ended."""
    root, sb = tmp_path / "root", _Sbatch()
    SP.submit(root, "abc", _projection(tmp_path / "first.json", 5.0), False, runner=sb, log=lambda *_: None)
    jids = json.loads(SP.record_path(root, 1).read_text())["jobs"]
    later = _projection(tmp_path / "later.json", 4.0)            # projection ceilings 4 + 3 x 22 = 70: would pass
    # seed 1 still running at its real limits (330 min for 5.5 h, 165 for 2.75 h): 1 + 3 + 27.5 + 2 x 22 = 75.5 <= 96
    running = {j: [("RUNNING", 0, 165 if k.endswith(("p4", "p5")) else 330)] for k, j in jids.items()}
    # the same jobs after two node-failure reruns each at the full limit: + 2 x 27.5 used = 130.5 > 96
    rerun = {j: [("NODE_FAIL", lim * 60, lim)] * 2 + [("RUNNING", 0, lim)]
             for j, ((_, _, lim),) in running.items()}
    with pytest.raises(SP.CapExceeded, match="as sacct shows them"):
        SP.submit(root, "abc", later, True, runner=sb, log=lambda *_: None, sacct_run=_Slurm(rerun))
    assert len(sb.calls) == 6 and not SP.record_path(root, 2).exists()
    assert SP.main(["--root", str(root), "--commit", "abc", "--projection", str(later),
                    "--include-seeds-2-3", "--dry-run"]) == 2                       # no sacct here: refused, exit 2
    body = json.loads(later.read_text())
    body["items"][4]["basis"] = "measured"                                         # s1_p1, but sacct: still running
    (tmp_path / "m.json").write_text(json.dumps(body))
    with pytest.raises(SP.SubmitStop, match="measured item is accepted only"):
        SP.submit(root, "abc", tmp_path / "m.json", True, runner=sb, log=lambda *_: None, sacct_run=_Slurm(running))
    out = SP.submit(root, "abc", later, True, runner=sb, log=lambda *_: None, sacct_run=_Slurm(running))
    assert out["seeds"] == [2, 3] and out["totals"]["live"]["live_total"] == pytest.approx(75.5)


def test_n2_m1_a_later_seeds_2_3_call_runs_check_live_under_python_isolated(tmp_path):
    """Fix-check 20261119-161330Z N2-M1: submit_study.sh runs `python -I -B isic/scripts/submit_packed.py`, which
    puts no script folder on sys.path; check_live's cap_monitor import must still work. With a seed 1 record and no
    sacct, the later seeds 2-3 call is refused with exit 2 (sacct unreadable), never a traceback with exit 1."""
    root, sb = tmp_path / "root", _Sbatch()
    proj = _projection(tmp_path / "p.json", 5.0)
    SP.submit(root, "abc", proj, False, runner=sb, log=lambda *_: None)
    env = {**os.environ, "ISIC_SACCT": (tmp_path / "no-such-sacct").as_posix()}
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, "-I", "-B", (ISIC / "scripts" / "submit_packed.py").as_posix(),
                        "--root", str(root), "--commit", "abc", "--projection", str(proj), "--include-seeds-2-3",
                        "--dry-run"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 2, (r.stdout, r.stderr)
    assert "PACK_SUBMIT_REFUSED the recorded jobs cannot be read from sacct" in r.stdout and "Traceback" not in r.stderr


def test_n2_l1_the_rerun_check_asks_sacct_again_before_refusing(tmp_path):
    """Fix-check 161330Z N2-L1 (integrator 161800Z section 2): a rerun that sacct does not list as active yet is
    asked again, 3 tries 30 s apart, before the check refuses (exit 2 -> 97 in fit_pack)."""
    root, jids = _submitted(tmp_path)
    p1 = jids[1]["s1_p1"]
    late = {j: [("PENDING", 0, 264)] for s in SP.SEEDS for j in jids[s].values()}
    late[p1] = [("REQUEUED", 600, 264)]                          # the rerun's run not recorded yet
    slurm, waits, out = _Slurm(late), [], []

    def sleep(s):
        waits.append(s)
        if len(waits) == 2:
            late[p1].append(("RUNNING", 5, 264))                 # recorded before the third try

    assert CAPM.requeue_check(root, p1, run=slurm, log=out.append, sleep=sleep) == 0
    assert waits == [30, 30] and sum("not yet active" in m for m in out) == 2
    late[p1] = [("REQUEUED", 600, 264)]
    waits.clear()
    with pytest.raises(CAPM.MonitorStop, match="after 3 tries 30 s apart"):
        CAPM.requeue_check(root, p1, run=slurm, log=out.append, sleep=lambda s: waits.append(s))
    assert waits == [30, 30]


def test_exactly_96_is_within_the_cap_and_one_second_more_is_not(tmp_path):
    """Integrator 20261119-153600Z item 2: a ceiling sum of exactly 96 passes submission and the first check cancels
    nothing; 96 node-hours plus one second triggers the single declaration and the cancel."""
    root, sb = tmp_path / "root", _Sbatch()
    proj = _projection(tmp_path / "p.json", 4.0, other=7.5)       # ceilings 4 x 7.5 + 3 x 22 = 96; estimate 90
    out = SP.submit(root, "abc", proj, True, runner=sb, log=lambda *_: None)
    assert out["seeds"] == [1, 2, 3] and out["totals"]["ceiling_all_seeds"] == pytest.approx(96.0)
    jids = {s: json.loads(SP.record_path(root, s).read_text())["jobs"] for s in SP.SEEDS}
    rows = {j: [("PENDING", 0, 264 if not k.endswith(("p4", "p5")) else 132)] for s in SP.SEEDS
            for k, j in jids[s].items()}
    slurm, msgs = _Slurm(rows), []
    assert CAPM.check(root, run=slurm, log=msgs.append) == 0                       # exactly 96: no cancel
    assert not any(c[0] == "scancel" for c in slurm.calls) and not DECL.exists(root)
    p1 = jids[1]["s1_p1"]
    rows[p1] = [("RUNNING", 1, 264)]                                               # one second used, none left over
    assert CAPM.check(root, run=slurm, log=msgs.append) == 0                       # still exactly 96 committed
    rows[p1] = [("REQUEUED", 1, 264), ("PENDING", 0, 264)]                         # + 1 s: 96.0003 > 96
    assert CAPM.check(root, run=slurm, log=msgs.append) == 5
    assert DECL.load(DECL.path(root))["evidence"]["committed"] == pytest.approx(96 + 1 / 3600)
    assert sum(c[0] == "scancel" for c in slurm.calls) == 1


def test_after_the_declaration_no_seed_2_3_job_is_submitted_or_started(tmp_path, pack):
    """Addendum 20261119-144800Z: the integrator's manual declaration is the same single file; after it seeds 2-3
    are refused by submit_packed (submission) and fit_pack.sbatch (start, rerun or requeue); seed 1 still runs."""
    root, sb = tmp_path / "root", _Sbatch()
    proj = _projection(tmp_path / "p.json", 4.0)
    SP.submit(root, "abc", proj, False, runner=sb, log=lambda *_: None)                 # seed 1 only
    jids = json.loads(SP.record_path(root, 1).read_text())["jobs"]
    slurm, out = _Slurm({j: [("RUNNING", 600, 264)] for j in jids.values()}), []
    assert CAPM.declare(root, "stand-in integrator", "elapsed time", run=slurm, log=out.append) == 0
    d = DECL.load(DECL.path(root))
    assert d["basis"] == DECL.INTEGRATOR_BASIS and d["seeds"] == [2, 3] and d["evidence"] is None
    assert not any(c[0] == "scancel" for c in slurm.calls)                          # no seed 2-3 job was active
    with pytest.raises(SP.SubmitStop, match="no seed 2-3 job is submitted after it"):
        SP.submit(root, "abc", proj, True, runner=sb, log=lambda *_: None)
    assert len(sb.calls) == 6
    with pytest.raises(DECL.DeclarationError, match="exists already"):              # the cap stop cannot add one
        DECL.write(root, "2026-11-23T11:00:00Z", "cap monitor (ISIC code lane)", DECL.CAP_BASIS,
                   {**dict.fromkeys(DECL.CAP_EVIDENCE, 1.0), "projection_sha256": "0" * 64})
    run, tmp = pack                                                                     # the launcher's refusal
    assert tmp / "root" == root and DECL.path(root).is_file()                           # the same study root
    two = "cnxt_grid:0:2+cnxt_grid:1:2+cnxt_grid:2:2+cnxt_grid:3:2"
    r, log = run(fits=two, ISIC_MAX_RESTARTS="0")                                       # a start: refused
    assert r.returncode == 97 and log == [] and "the not-run declaration exists" in r.stdout
    r, log = run(fits=two, count=1, ISIC_MAX_RESTARTS="0")                              # a rerun: the bound 0 first
    assert r.returncode == 97 and log == [] and "nothing started" in r.stdout
    r, log = run()                                                                      # seed 1 is unaffected
    assert r.returncode == 0 and len(_starts(log)) == 4


def test_cap_monitor_requeue_check_gives_seed_1_priority(tmp_path):
    root, jids = _submitted(tmp_path, other=4.0)            # 16 + 3 x 22 = 82 committed at submission
    rows = {j: [("PENDING", 0, 264 if not k.endswith(("p4", "p5")) else 132)] for s in SP.SEEDS
            for k, j in jids[s].items()}
    p1 = jids[1]["s1_p1"]
    rows[p1] = [("RUNNING", 264 * 60 - 600, 264)]
    slurm, out = _Slurm(rows), []
    assert CAPM.requeue_check(root, p1, run=slurm, log=out.append) == 0             # 82 + 4.4 = 86.4: fits
    assert not any(c[0] == "scancel" for c in slurm.calls)
    rows[p1] = [("REQUEUED", 264 * 60, 264)] * 3 + [("RUNNING", 264 * 60 - 600, 264)]   # + 13.2 used: 99.6
    assert CAPM.requeue_check(root, p1, run=slurm, log=out.append) == 0             # seeds 2-3 cancelled first
    assert sorted(next(c for c in slurm.calls if c[0] == "scancel")[1:]) == sorted(
        [*jids[2].values(), *jids[3].values()])
    assert DECL.load(DECL.path(root))["basis"] == DECL.CAP_BASIS                      # the single declaration
    rows[p1] = [("REQUEUED", 264 * 60, 264)] * 20 + [("RUNNING", 264 * 60 - 600, 264)]   # far above even then
    assert CAPM.requeue_check(root, p1, run=slurm, log=out.append) == 1             # no second declaration
    assert sum(c[0] == "scancel" for c in slurm.calls) == 1
    with pytest.raises(CAPM.MonitorStop, match="not a recorded seed 1 job"):
        CAPM.requeue_check(root, jids[2]["s2_p1"], run=slurm, log=out.append)
    (SP.projection_copy(root, json.loads(SP.record_path(root, 1).read_text())["projection_sha256"])).write_text("{}")
    with pytest.raises(CAPM.MonitorStop, match="does not match its sha256"):
        CAPM.check(root, run=slurm, log=out.append)


# ------------------------------------------------------------------------------------------------ study: seeds 1 and 2
@pytest.fixture(scope="module")
def study(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    try:
        s = ST.make_study(tmp_path_factory.mktemp("seeds"))
        ST.analyse(s)                                                    # the primary (seed 1) analyses
        s["primary_outputs"] = {p.name: CM.file_sha256(p)
                                for p in sorted((s["tmp"] / "results" / "train_analysis").glob("*.json"))}
        ST.run_seed_fits(s, 2)                                           # one cell under seed 2: a partial seed
        yield s
    finally:
        mp.undo()


def _cfg(study) -> dict:
    return FIT.load_all(str(study["cfg_path"]), str(study["run_path"]))


def test_seed_2_fits_share_the_folds_and_differ_by_identity(study):
    cfg = _cfg(study)
    c2 = FIT.seeded(cfg, 2)
    for fit in FIT.FITS:
        o1, _ = FIT.fit_dirs(cfg, "rn50_gap", fit, False)
        o2, _ = FIT.fit_dirs(c2, "rn50_gap", fit, False)
        assert o2 == o1.parent / "seed2" / o1.name
        t1, t2 = (json.loads((o / "train_done.json").read_text()) for o in (o1, o2))
        assert (t1["fit_n"], t1["select_n"]) == (t2["fit_n"], t2["select_n"])         # the same fold rows
        assert np.array_equal(np.load(o1 / "rows.npy"), np.load(o2 / "rows.npy"))
        assert not np.array_equal(np.load(o1 / "A.npy"), np.load(o2 / "A.npy"))       # another seed, another model
        r1, r2 = (json.loads((o / "stage_complete.json").read_text())["identity"] for o in (o1, o2))
        assert (r1["seed"], r1["classifier"]["seed"], r2["seed"], r2["classifier"]["seed"]) == (1, 17, 2, 117)
        assert CM.file_sha256(o1 / "stage_complete.json") != CM.file_sha256(o2 / "stage_complete.json")
        if fit != "full":                                                # the same select rows and train index
            c1, c2_ = (json.loads((o / "calibration.json").read_text()) for o in (o1, o2))
            assert c1["ordered_id_sha256"] == c2_["ordered_id_sha256"] and c1["fit_on"] == c2_["fit_on"]
    f1 = FIT.verify_study_complete(cfg, CPU)["fits"]
    f2 = FIT.verify_study_complete(c2, CPU, ("rn50_gap",))["fits"]
    assert set(f2) == {f"rn50_gap/{f}" for f in FIT.FITS} and all(f2[k] != f1[k] for k in f2)


def test_start_records_of_seed_2_are_reported_apart(study):
    cfg = _cfg(study)
    fs = FA.check_starts(cfg, FA.verify_witness(cfg), VP.study_fit_keys())
    assert fs["sensitivity_started"] == {"seed2": [f"rn50_gap/{f}" for f in sorted(FIT.FITS)], "seed3": []}
    assert len(fs["sensitivity_files"]) == 6 and all("_seed2_" in Path(f).name for f in fs["sensitivity_files"])
    assert not set(fs["sensitivity_files"]) & set(fs["bound_files"]) and len(fs["bound_files"]) == 25
    for f in fs["sensitivity_files"]:
        assert json.loads(Path(f).read_text())["seed"] == 2


def test_completion_verifier_seed_1_required_seeds_2_3_reported(study, tmp_path):
    cfg = _cfg(study)
    v = VP.verify_completion(cfg, CPU)
    assert set(v["primary"]["fits"]) == VP.study_fit_keys()
    sens = v["sensitivity"]
    assert sens["primary_seed"] == 1 and "sensitivity analysis only" in sens["role"] and sens["declaration"] is None
    s2, s3 = sens["seeds"]["seed2"], sens["seeds"]["seed3"]
    assert s2["status"] == "partial" and s2["counts"] == {"complete": 6, "incomplete": 0, "not_run": 18}
    assert all(s2["fits"][f"rn50_gap/{f}"]["status"] == "complete" for f in FIT.FITS)
    assert s3["status"] == "not_run" and s3["counts"]["not_run"] == 24 and s3["seed_value"] == 217
    # a seed-2 fit that started but is not complete: refused unless THE single not-run declaration exists (review L2;
    # addendum 20261119-144800Z), which must then be given, and no other file
    root = Path(cfg["paths"]["root"])
    stray = Path(cfg["paths"]["artifacts"]) / "cnxt_gap" / "seed2" / "fold3"
    stray.mkdir(parents=True)
    try:
        with pytest.raises(SE.SealStop, match="single not-run declaration"):
            VP.verify_completion(cfg, CPU)
        assert VP.load_declaration(cfg, None) is None
        d = DECL.write(root, "2026-11-23T10:00:00Z", "stand-in integrator", DECL.INTEGRATOR_BASIS)
        with pytest.raises(SE.SealStop, match="never left out"):
            VP.load_declaration(cfg, None)
        with pytest.raises(SE.SealStop, match="exactly the study's single"):
            VP.verify_completion(cfg, CPU)
        other = tmp_path / DECL.FILE_NAME
        other.write_text(json.dumps({**json.loads(DECL.path(root).read_text()), "note": "another"}))
        with pytest.raises(SE.SealStop, match="must be the study's single declaration"):
            VP.load_declaration(cfg, other)
        with pytest.raises(DECL.DeclarationError, match="exists already"):          # a second one is refused
            DECL.write(root, "2026-11-23T11:00:00Z", "stand-in integrator", DECL.INTEGRATOR_BASIS)
        v = VP.verify_completion(cfg, CPU, VP.load_declaration(cfg, DECL.path(root)))
        sens = v["sensitivity"]
        s2 = sens["seeds"]["seed2"]
        assert s2["fits"]["cnxt_gap/3"]["status"] == "not_run_declared" and s2["status"] == "partial"
        assert s2["counts"] == {"complete": 6, "incomplete": 0, "not_run": 17, "not_run_declared": 1}
        assert sens["seeds"]["seed3"]["status"] == "not_run"
        assert sens["declaration"] == d and d["seeds"] == [2, 3] and d["basis"] == DECL.INTEGRATOR_BASIS
        assert {"sha256", "utc", "declared_by", "basis", "evidence"} <= set(sens["declaration"])
        # seed 1 incomplete still refuses
        rec = Path(cfg["paths"]["artifacts"]) / "rn50_grid" / "fold2" / "stage_complete.json"
        rec.rename(rec.with_suffix(".moved"))
        try:
            with pytest.raises(AD.AdapterError, match="rn50_grid 2"):
                VP.verify_completion(cfg, CPU, d)
        finally:
            rec.with_suffix(".moved").rename(rec)
    finally:
        shutil.rmtree(stray.parent)
        DECL.path(root).unlink(missing_ok=True)                                         # the study fixture is shared
    good = json.loads((tmp_path / DECL.FILE_NAME).read_text())
    for change, match in (({"basis": "training loss"}, "the basis must be exactly"), ({"seeds": [2]}, "seeds must"),
                          ({"utc": "23 Nov"}, "utc must"), ({"extra": 1}, "the keys must"),
                          ({"basis": DECL.CAP_BASIS}, "carries evidence")):
        with pytest.raises(DECL.DeclarationError, match=match):
            DECL.check({**good, **change})


def test_primary_is_seed_1_only_and_seeds_2_3_are_a_sensitivity_block(study):
    cfg = _cfg(study)
    assert AS.main(["--config", str(study["cfg_path"]), "--run-config", str(study["run_path"]),
                    "--fit-device", "cpu"]) == 0
    res = study["tmp"] / "results"
    assert {p.name: CM.file_sha256(p) for p in sorted((res / "train_analysis").glob("*.json"))} == \
        study["primary_outputs"]                                                       # seed 1 untouched
    st = AN.settings(cfg)
    _, _, _, inputs = FIT.load_inputs(cfg)
    AT.verify_receipt(cfg, st, inputs, FIT.verify_study_complete(cfg, CPU)["fits"])    # still the current receipt
    rec = json.loads((res / "seed_sensitivity" / AS.RECEIPT).read_text())
    assert rec["primary"]["seed"] == 1 and rec["primary"]["analyze_train_receipt_sha256"] == CM.file_sha256(
        res / "train_analysis" / AT.RECEIPT)
    cells2 = rec["seeds"]["seed2"]["cells"]
    assert cells2["rn50_gap"]["status"] == "estimated" and len(cells2["rn50_gap"]["fold_complete_receipts_sha256"]) == 5
    assert {c: e["status"] for c, e in cells2.items() if c != "rn50_gap"} == dict.fromkeys(
        ("cnxt_grid", "cnxt_gap", "rn50_grid"), "not_run")
    assert rec["seeds"]["seed3"]["fit_status"] == "not_run" and rec["seeds"]["seed2"]["fit_status"] == "partial"
    assert rec["seeds"]["seed2"]["factorial_backbones"] == [] and "SENSITIVITY" in rec["label"]
    assert sorted(rec["outputs"]) == ["RANGE_TABLE.json", "seed2/rn50_gap.json"]
    out = json.loads((res / "seed_sensitivity" / "seed2" / "rn50_gap.json").read_text())
    assert out["role"] == "sensitivity" and out["seed"] == 2 and out["seed_value"] == 117
    table = json.loads((res / "seed_sensitivity" / AS.RANGE_TABLE).read_text())
    assert "no pooling" in table["label"] and table["seed_status"]["seed3"]["fit_status"] == "not_run"
    rows = {(r["file"], r["path"]): r for r in table["rows"]}
    rho = rows[("rn50_gap.json", "/rho_mae/aggregate/rho/value")]
    v1 = json.loads((res / "train_analysis" / "rn50_gap.json").read_text())["rho_mae"]["aggregate"]["rho"]["value"]
    assert rho["values"]["seed1"] == v1 and rho["values"]["seed2"] == out["rho_mae"]["aggregate"]["rho"]["value"]
    assert rho["values"]["seed3"] is None and set(rho["seeds_with_estimate"]) <= {"seed1", "seed2"}
    if len(rho["seeds_with_estimate"]) == 2:
        assert rho["range"] == pytest.approx(abs(rho["values"]["seed1"] - rho["values"]["seed2"]))
    other = [r for r in table["rows"] if r["file"] in ("cnxt_grid.json", "factorial.json")]
    assert other and all(r["values"]["seed2"] is None and r["values"]["seed3"] is None and r["range"] is None
                         for r in other)
    art = study["tmp"] / "artifacts"
    assert (art / "analysis_sensitivity" / "seed2" / "rn50_gap" / "fold0" / "decision_record.json").is_file()
    assert not list((art / "analysis").rglob("seed*"))                                 # no seed-2 record in primary


def test_no_fit_starts_after_the_validation_opening(study, tmp_path, capsys):
    cfg = copy.deepcopy(study["cfg"])
    cfg["paths"]["artifacts"] = str(tmp_path / "artifacts")
    started, _ = SE.records(cfg, SE.VALIDATION_PASS)
    started.parent.mkdir(parents=True)
    started.write_text("{}")
    cp, rp = ST.write_cfg(tmp_path / "c", cfg, study["run_path"])
    for seed in ("1", "2"):
        assert FST.main(["--config", str(cp), "--run-config", str(rp), "--cell", "rn50_gap", "--fold", "0",
                         "--seed", seed, "--allow-cpu"]) == FST.REFUSED
        assert "the validation pass has started" in capsys.readouterr().out
    assert FST.main(["--config", str(cp), "--run-config", str(rp), "--cell", "rn50_gap", "--fold", "0", "--seed", "4",
                     "--allow-cpu"]) == FST.REFUSED
    assert FST.main(["--config", str(cp), "--run-config", str(rp), "--cell", "rn50_gap", "--fold", "0", "--seed", "2",
                     "--smoke", "8", "--allow-cpu"]) == FST.REFUSED
    assert not (tmp_path / "artifacts" / "sealing" / FA.STARTS).exists()


# ------------------------------------------------------------------------------------------------ N-L1 (opening jobs)
def test_n_l1_an_opening_job_never_runs_longer_than_the_guard_counts(tmp_path, capsys):
    """N-L1 (second reviewer 20261119-155521Z): the opening job's --time comes from its projection item: floor of
    node_hours x 60 without time_minutes (never above the item), or time_minutes, which the guard then counts as the
    item's ceiling (check_projection and cap_monitor.committed alike). The argv is printed only."""
    root = tmp_path / "root"
    body = json.loads(_projection(tmp_path / "p.json", 5.0, other=1.25).read_text())
    t = SP.opening_argv(root, "abc", body, "test_opening")
    assert _opt(t, "time") == "01:15:00" and "--no-requeue" in t and "--gres=gpu:1" in t   # floor(1.25 x 60) = 75
    assert t[2].endswith(",ISIC_COMMIT=abc,ISIC_MAX_RESTARTS=0") and "--signal" not in " ".join(t)
    assert t[-1].startswith("--wrap=exec bash ") and t[-1].endswith(
        "isic/steps/test_opening.py --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml")
    with pytest.raises(SP.SubmitStop, match="needs --figure-record"):
        SP.opening_argv(root, "abc", body, "validation_pass")
    with pytest.raises(SP.SubmitStop, match="takes no figure record"):
        SP.opening_argv(root, "abc", body, "test_opening", "fig.json")
    v = SP.opening_argv(root, "abc", body, "validation_pass", "fig.json", "decl.json")
    assert v[-1].endswith("--code-commit abc --figure-record fig.json --sensitivity-declaration decl.json")
    base = SP.check_projection(body, (1,))
    for it in body["items"]:
        if it["id"] == "test_opening":
            it["time_minutes"] = 180                                   # a 3 h --time: counted as the ceiling
    assert _opt(SP.opening_argv(root, "abc", body, "test_opening"), "time") == "03:00:00"
    got = SP.check_projection(body, (1,))
    assert got["seed_1"] == pytest.approx(base["seed_1"])              # the estimate is unchanged
    assert got["ceiling_seed_1"] == pytest.approx(base["ceiling_seed_1"] + 3.0 - 1.25)
    assert CAPM.committed({}, body, [])["non_fit"] == pytest.approx(1.25 + 1.25 + 3.0)
    p = tmp_path / "t.json"
    p.write_text(json.dumps(body))
    assert SP.main(["--root", str(root), "--commit", "abc", "--projection", str(p), "--opening-argv",
                    "test_opening"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("OPENING_ARGV ") and json.loads(printed.split(" ", 1)[1])[4] == "--time=03:00:00"
    assert not (root / "logs").exists()                                # nothing submitted or recorded
    for bad, match in ((60, "at least node_hours"), (True, "whole number"), (75.0, "whole number")):
        for it in body["items"]:
            if it["id"] == "test_opening":
                it["time_minutes"] = bad
        with pytest.raises(SP.SubmitStop, match=match):
            SP.check_projection(body, (1,))
    for it in body["items"]:
        it.pop("time_minutes", None)
        if it["id"] == "cache_train":
            it["time_minutes"] = 90
    with pytest.raises(SP.SubmitStop, match="only for the opening items"):
        SP.check_projection(body, (1,))
    body["items"] = [i for i in body["items"] if i["id"] != "test_opening"]
    with pytest.raises(SP.SubmitStop, match="exactly one test_opening item"):
        SP.opening_minutes(body, "test_opening")
    assert SP.main(["--root", str(root), "--commit", "abc", "--projection", str(tmp_path / "none.json"),
                    "--opening-argv", "test_opening"]) == 2
