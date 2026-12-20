"""Tests of the ISIC new training's packing, time limits, cap guard and submission records
(``isic/scripts/submit_newtrain.py``), and of the admission checks of its job files (``isic/slurm/newtrain_*.sbatch``,
synthetic environment, nothing submitted). Integrator 20261120-153530Z Q3, Q5; PI FINAL 20261121-0646 (seeds 2-3
attempt 2: seed 1's limits, a fresh tree disjoint from attempt 1, never twice)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import code_archive as CA
import pytest
import submit_newtrain as SN
from newtrain import guard as G
from newtrain import models as NM

REPO = ISIC.parent
ATTEMPT1_DIRS = ("logs", "artifacts", "ckpt", "results")   # the first folders of seed 1 and attempt 1 in newtrain1655


def test_the_packing_holds_every_fit_once_one_seed_per_job():
    jobs = SN.seed_jobs(2)
    assert [j["id"] for j in jobs] == [f"J{i}" for i in range(1, 11)] + ["A1"]
    assert [len(j["slots"]) for j in jobs] == [4, 4, 4, 4, 4, 4, 4, 2, 4, 2, 0]
    slots = [s for j in jobs for s in j["slots"]]
    assert len(slots) == len(set(slots)) == 36
    assert Counter(s.split(":")[0] for s in slots) == Counter({c: 6 for c in NM.NEW_CELL_IDS})
    assert all(s.endswith(":2") for s in slots)
    assert jobs[0]["slots"] == [f"cnxt_grid8:{k}:2" for k in range(4)]          # the deletion-heavy fits first
    folds = [j["id"] for j in jobs[:8]]
    assert jobs[8]["after"] == jobs[9]["after"] == folds and jobs[10]["after"] == [*folds, "J9", "J10"]


def test_every_seed_uses_seed_1s_limits():
    """PI FINAL 20261121-0646 decision 2: fold 96, full 110, analysis 120 min for seeds 1, 2 and 3."""
    for seeds in ([1], [2, 3]):
        jobs = SN.plan(seeds)
        assert {(j["kind"], j["time_minutes"]) for j in jobs} == {("fold", 96), ("full", 110), ("analysis", 120)}
    assert abs(SN.ceiling_node_hours(SN.plan([1])) - 1108 / 60) < 1e-12                 # 18.466667 node-h
    rec = SN.check_cap(0.0, 0.0, SN.plan([2, 3]))
    assert rec["ceiling_node_hours"] == 36.933333 == round(2 * 1108 / 60, 6)
    assert not hasattr(SN, "MEASURED_FACTOR") and not hasattr(SN, "load_measured")


def test_the_usr1_lead_leaves_at_least_an_hour_in_every_fit_job():
    """The attempt-1 failure: the pack job's USR1 lead fell inside ceil(measured x 1.25) limits. With seed 1's limits
    every fit job keeps at least 60 min of work before USR1 (seed 1's longest fit job took about 32 min)."""
    text = (ISIC / "slurm" / "newtrain_pack.sbatch").read_text(encoding="utf-8")
    leads = re.findall(r"^#SBATCH --signal=B:USR1@(\d+)$", text, flags=re.MULTILINE)
    assert leads == ["600"]
    for j in SN.plan([2, 3]):
        if j["kind"] != "analysis":
            assert j["time_minutes"] * 60 - int(leads[0]) >= 3600, j["id"]


def test_the_cap_guard_counts_used_reserved_and_ceilings():
    jobs = SN.plan([1])
    rec = SN.check_cap(12.283056, 30.0, jobs)
    assert rec["total_node_hours"] <= 96
    with pytest.raises(SN.Refused):
        SN.check_cap(80.0, 0.0, jobs)


def _env(monkeypatch, tmp_path, restarts="0"):
    monkeypatch.setenv("ISIC_MAX_RESTARTS", restarts)
    monkeypatch.setenv("ISIC_ROOT", str(tmp_path))


def test_the_dry_run_prints_no_requeue_nice_and_restarts_0(monkeypatch, tmp_path, capsys):
    _env(monkeypatch, tmp_path)
    assert SN.main(["--seeds", "1", "--used-node-hours", "12.283056", "--reserved-node-hours", "12.5"]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("DRY_RUN ")]
    assert len(lines) == 11
    for ln in lines:
        assert "--no-requeue" in ln and "--nice=10000" in ln and "ISIC_MAX_RESTARTS=0" in ln
    assert sum("--time=01:36:00" in ln for ln in lines) == 8 and sum("--time=01:50:00" in ln for ln in lines) == 2
    assert not (tmp_path / "newtrain1655").exists()                   # a dry run writes nothing


@pytest.mark.parametrize("case", ["restarts", "seed1_with_2", "seed23_first", "measured_for_seed1",
                                  "measured_for_seed23", "seed2_alone", "seed3_alone", "tree_exists", "tree_is_a_file",
                                  "relative_root", "cap"])
def test_refusals_before_any_sbatch(monkeypatch, tmp_path, case):
    _env(monkeypatch, tmp_path, "3" if case == "restarts" else "0")
    if case == "relative_root":
        monkeypatch.setenv("ISIC_ROOT", "relative/root")
    if case not in ("seed23_first", "relative_root"):
        (tmp_path / "newtrain1655" / "logs" / "submissions").mkdir(parents=True)
        (tmp_path / "newtrain1655" / "logs" / "submissions" / "seed1.json").write_text("{}")
    if case == "tree_exists":
        (tmp_path / "newtrain1655" / SN.SEEDS23_TREE).mkdir()
    if case == "tree_is_a_file":
        (tmp_path / "newtrain1655" / SN.SEEDS23_TREE).write_text("")
    m = tmp_path / "m.json"
    m.write_text("{}")
    s23 = ["--seeds", "2", "3"]
    args = {"restarts": ["--seeds", "1"], "seed1_with_2": ["--seeds", "1", "2"], "seed23_first": s23,
            "measured_for_seed1": ["--seeds", "1", "--measured-seed1", str(m)],
            "measured_for_seed23": [*s23, "--measured-seed1", str(m)], "seed2_alone": ["--seeds", "2"],
            "seed3_alone": ["--seeds", "3"], "tree_exists": s23, "tree_is_a_file": s23, "relative_root": s23,
            "cap": s23}[case]
    used = "60" if case == "cap" else "12.283056"          # 60 + 0 + 36.933333 > 96
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    calls = []
    for extra in ([], ["--submit"]):
        rc = SN.main([*args, "--used-node-hours", used, "--reserved-node-hours", "0", *extra],
                     run=lambda *a, **k: calls.append(a))
        assert rc == 2 and calls == []
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == before


def _fake_sbatch(fail_at: int | None = None):
    calls = []

    def run(argv, capture_output, text):
        calls.append(argv)
        if fail_at is not None and len(calls) == fail_at:
            return SimpleNamespace(returncode=1, stdout="")
        return SimpleNamespace(returncode=0, stdout=f"{5480000 + len(calls)}\n")
    return run, calls


def _attempt1(tmp_path: Path) -> dict[str, bytes]:
    """Synthetic attempt-1 files of seeds 2-3 at their 3ba7cf3 paths (records, job outputs, fits, start records)."""
    nt = tmp_path / "newtrain1655"
    files = {nt / "logs" / "submissions" / "seed2.json": b"{}", nt / "logs" / "submissions" / "seed3.json": b"{}",
             nt / "logs" / "jobs" / "isic-newtrain-s2-j1_5478255.out": b"x",
             nt / "logs" / "jobs" / "newtrain_pack_5478255.exit" / "0": b"97",
             nt / "logs" / "starts" / "cnxt_grid8_0_seed2_x.json": b"{}",
             nt / "artifacts" / "cnxt_grid8" / "seed2" / "fold0" / "fit.log": b"x",
             nt / "ckpt" / "cnxt_grid8" / "seed3" / "fold0" / "last.pt": b"x"}
    for p, data in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return {p.relative_to(tmp_path).as_posix(): data for p, data in files.items()}


def test_submission_records_dependencies_and_never_twice(monkeypatch, tmp_path):
    """Seed 1, then attempt 2 of seeds 2-3 beside attempt 1's files: attempt 1 is untouched, attempt 2 lands in its
    own tree, and a second attempt-2 call (an attempt 3) is refused before any sbatch."""
    _env(monkeypatch, tmp_path)
    run, calls = _fake_sbatch()
    base = ["--used-node-hours", "12.283056", "--reserved-node-hours", "12.5", "--submit"]
    assert SN.main(["--seeds", "1", *base], run=run) == 0
    assert len(calls) == 11
    rec = json.loads((tmp_path / "newtrain1655" / "logs" / "submissions" / "seed1.json").read_text())
    assert rec["status"] == "submitted" and len(rec["job_ids"]) == 11 and rec["attempt"] == 1
    j9 = calls[8]
    assert any(a.startswith("--dependency=afterok:" + ":".join(str(5480001 + i) for i in range(8))) for a in j9)
    assert SN.main(["--seeds", "1", *base], run=run) == 2 and len(calls) == 11            # never twice
    seed1 = (tmp_path / "newtrain1655" / "logs" / "submissions" / "seed1.json").read_bytes()
    att1 = _attempt1(tmp_path)
    old = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")}
    assert SN.main(["--seeds", "2", "3", *base], run=run) == 0
    assert len(calls) == 33
    t2 = tmp_path / "newtrain1655" / SN.SEEDS23_TREE
    for s in (2, 3):
        r = json.loads((t2 / "logs" / "submissions" / f"seed{s}.json").read_text())
        assert r["status"] == "submitted" and r["attempt"] == 2 and all(k.startswith(f"s{s}_") for k in r["job_ids"])
        assert {j["time_minutes"] for j in r["jobs"]} == {96, 110, 120}
    assert {p: (tmp_path / p).read_bytes() for p in att1} == att1                          # attempt 1 untouched
    assert (tmp_path / "newtrain1655" / "logs" / "submissions" / "seed1.json").read_bytes() == seed1
    new = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")} - old
    assert new and all(p.startswith(f"newtrain1655/{SN.SEEDS23_TREE}") for p in new)
    for c in calls[11:]:
        assert _flag(c, "chdir") == [(t2 / "logs" / "jobs").as_posix()]
        assert re.fullmatch(r"isic-newtrain-s[23]a2-(j\d+|a1)", _flag(c, "job-name")[0])
        assert _flag(c, "time")[0] in ("01:36:00", "01:50:00", "02:00:00")
    for again in (["--seeds", "2", "3"], ["--seeds", "2"], ["--seeds", "3"]):
        assert SN.main([*again, *base], run=run) == 2 and len(calls) == 33                  # never a third attempt


def test_a_failed_sbatch_is_a_stop_with_the_partial_ids_recorded(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path)
    run, calls = _fake_sbatch(fail_at=3)
    rc = SN.main(["--seeds", "1", "--used-node-hours", "1", "--reserved-node-hours", "0", "--submit"], run=run)
    assert rc == 4 and len(calls) == 3
    rec = json.loads((tmp_path / "newtrain1655" / "logs" / "submissions" / "seed1.json").read_text())
    assert rec["status"].startswith("STOP") and len(rec["job_ids"]) == 2


def _flag(argv: list[str], name: str) -> list[str]:
    return [a.split("=", 1)[1] for a in argv if a.startswith(f"--{name}=")]


def test_attempt_2_paths_are_disjoint_from_attempt_1_and_seed_1(monkeypatch, tmp_path, capsys):
    """PI FINAL 20261121-0646 decision 3: no attempt-2 path equals or sits inside an attempt-1 (or seed-1) folder, and
    no attempt-1 folder sits inside the attempt-2 tree; the submit script and the read guard name the same tree."""
    assert SN.SEEDS23_TREE == G.SEEDS23_TREE and SN.SEEDS23_ATTEMPT == G.SEEDS23_ATTEMPT == 2
    assert SN.SEEDS23_TREE not in ATTEMPT1_DIRS and "/" not in SN.SEEDS23_TREE and ".." not in SN.SEEDS23_TREE
    nt = tmp_path / "newtrain1655"
    t2 = SN.tree(tmp_path, 2)
    assert SN.tree(tmp_path, 3) == t2 and SN.tree(tmp_path, 1) == nt and t2.parent == nt
    assert G.new_tree({"paths": {"root": str(nt)}}, 2) == t2 and G.new_tree({"paths": {"root": str(nt)}}, 1) == nt
    att1 = [nt / d for d in ATTEMPT1_DIRS]
    for p in (t2, Path(SN.jobs_dir(tmp_path, 2)), t2 / "logs" / "submissions"):
        assert not any(p == a or p.is_relative_to(a) or a.is_relative_to(p) for a in att1)
    (nt / "logs" / "submissions").mkdir(parents=True)
    (nt / "logs" / "submissions" / "seed1.json").write_text("{}")
    _env(monkeypatch, tmp_path)
    assert SN.main(["--seeds", "2", "3", "--used-node-hours", "25.665555", "--reserved-node-hours", "12.5"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "CAP_GUARD used 25.665555 + reserved 12.5 + ceilings 36.933333 = 75.098888 <= 96.0" in out
    lines = [shlex.split(ln[len("DRY_RUN "):]) for ln in out if ln.startswith("DRY_RUN ")]
    assert len(lines) == 22
    for argv in lines:
        assert _flag(argv, "chdir") == [SN.jobs_dir(tmp_path, 2)]
        assert _flag(argv, "output") == [SN.jobs_dir(tmp_path, 2) + "/%x_%j.out"]
    assert not t2.exists()                                            # a dry run writes nothing


def test_every_job_works_and_writes_in_the_jobs_folder_outside_the_code_folder(monkeypatch, tmp_path, capsys):
    """Integrator 20261120-174119Z STOP-1: --chdir and --output on every line, in <root>/newtrain1655/logs/jobs."""
    _env(monkeypatch, tmp_path)
    work = (tmp_path / "newtrain1655" / "logs" / "jobs").as_posix()
    assert SN.jobs_dir(tmp_path) == work
    assert SN.main(["--seeds", "1", "--used-node-hours", "12.283056", "--reserved-node-hours", "12.5"]) == 0
    lines = [shlex.split(ln[len("DRY_RUN "):]) for ln in capsys.readouterr().out.splitlines()
             if ln.startswith("DRY_RUN ")]
    assert len(lines) == 11
    for argv in lines:
        assert _flag(argv, "chdir") == [work] and _flag(argv, "output") == [f"{work}/%x_%j.out"]
        assert argv[-1] in (SN.PACK_SCRIPT, SN.ANALYZE_SCRIPT)
        for p in (Path(work), Path(_flag(argv, "output")[0]).parent):
            assert not p.resolve().is_relative_to((tmp_path / "code").resolve())
            assert not p.resolve().is_relative_to(REPO.resolve())
    assert not (tmp_path / "newtrain1655").exists()                   # a dry run still writes nothing
    run, calls = _fake_sbatch()
    assert SN.main(["--seeds", "1", "--used-node-hours", "1", "--reserved-node-hours", "0", "--submit"], run=run) == 0
    assert Path(work).is_dir() and len(calls) == 11
    assert all(_flag(c, "chdir") == [work] and _flag(c, "output") == [f"{work}/%x_%j.out"] for c in calls)


def test_seeds_2_3_refuse_after_the_not_run_declaration(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path)
    logs = tmp_path / "newtrain1655" / "logs"
    (logs / "submissions").mkdir(parents=True)
    (logs / "submissions" / "seed1.json").write_text("{}")
    (logs / "declarations").mkdir()
    (logs / "declarations" / "NOT_RUN_DECLARATION.json").write_text("{}")
    assert SN.main(["--seeds", "2", "3", "--used-node-hours", "1", "--reserved-node-hours", "0"]) == 2


# ------------------------------------------------------------------------------------------------ job files
def _bash():
    b = shutil.which("bash")
    if b is None:
        pytest.skip("no bash")
    try:
        if subprocess.run([b, "-c", "true"], capture_output=True, timeout=30, check=False).returncode != 0:
            pytest.skip("bash does not run")
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("bash does not run")
    return b


def test_the_job_files_parse_and_refuse_bad_admissions(tmp_path):
    b = _bash()
    pack = (ISIC / "slurm" / "newtrain_pack.sbatch").as_posix()
    for f in ("newtrain_pack.sbatch", "newtrain_analyze.sbatch"):
        text = (ISIC / "slurm" / f).read_text(encoding="utf-8")
        assert "#SBATCH --no-requeue" in text and "#SBATCH --requeue" not in text
        assert subprocess.run([b, "-n", (ISIC / "slurm" / f).as_posix()], capture_output=True, check=False).returncode == 0
    base = {"ISIC_ROOT": tmp_path.as_posix(), "ISIC_COMMIT": "abc", "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "PATH": "/usr/bin:/bin"}
    cases = [({"ISIC_MAX_RESTARTS": "3", "PACK_FITS": "cnxt_grid2:0:1"}, 95),
             ({"PACK_FITS": "cnxt_grid2:0:1"}, 95),
             ({"ISIC_MAX_RESTARTS": "0", "SLURM_RESTART_COUNT": "1", "PACK_FITS": "cnxt_grid2:0:1"}, 97),
             ({"ISIC_MAX_RESTARTS": "0", "PACK_FITS": "cnxt_grid:0:1"}, 95),
             ({"ISIC_MAX_RESTARTS": "0", "PACK_FITS": "cnxt_grid2:0:1+rn50_cbm:1:2"}, 95),
             ({"ISIC_MAX_RESTARTS": "0", "PACK_FITS": "cnxt_grid2:0:1+cnxt_grid2:0:1"}, 95),
             ({"ISIC_MAX_RESTARTS": "0", "PACK_FITS": "+".join(f"rn50_cbm:{k}:1" for k in range(5))}, 95)]
    for extra, want in cases:
        p = subprocess.run([b, pack], env={**base, **extra}, capture_output=True, text=True, cwd=tmp_path, check=False)
        assert p.returncode == want, (extra, p.stdout)
        assert "PACK_STOP" in p.stdout and not list(tmp_path.glob("newtrain_slot_*"))


def test_the_pack_job_writes_only_in_its_working_folder_and_the_code_check_stays_clean(tmp_path):
    """Integrator 20261120-174119Z STOP-1, end to end in a synthetic code folder: the real pack wrapper, the real
    run_step.sh and the real code_archive.py verify, with a stub fit step. Run from the jobs folder (as --chdir sets it)
    the job ends PACK_DONE and the code folder verifies clean; run from the code folder (the c5c3a5c defect) its slot
    logs make the code check refuse every slot."""
    b = _bash()
    root, commit = tmp_path / "root", "abc"
    code = root / "code" / commit
    members = {"isic/slurm/run_step.sh": (ISIC / "slurm" / "run_step.sh").read_bytes(),
               "isic/scripts/code_archive.py": (ISIC / "scripts" / "code_archive.py").read_bytes(),
               "isic/steps/newtrain_fit_start.py": b"import sys\nsys.exit(0)\n"}
    for name, data in members.items():
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        (code / name).write_bytes(data)
    (code / "CODE_COMMIT").write_text(commit + "\n", encoding="utf-8", newline="\n")
    manifest = root / "code" / f"isic-code-{commit[:12]}.tar.manifest.json"
    manifest.write_text(json.dumps({"schema": CA.SCHEMA, "commit": commit, "members": {
        n: hashlib.sha256(d).hexdigest() for n, d in members.items()}}), encoding="utf-8")
    assert CA.verify_tree(code, manifest) == commit
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ISIC_", "SLURM_", "PACK_", "NEWTRAIN_"))}
    env.update(ISIC_ROOT=root.as_posix(), ISIC_COMMIT=commit, ISIC_MAX_RESTARTS="0", CUDA_VISIBLE_DEVICES="0,1",
               PACK_FITS="cnxt_grid2:0:1+rn50_cbm:1:1", ISIC_PYTHON=Path(sys.executable).as_posix(),
               SLURM_JOB_ID="4242")
    pack = (ISIC / "slurm" / "newtrain_pack.sbatch").as_posix()
    work = Path(SN.jobs_dir(root))
    work.mkdir(parents=True)
    before = sorted(p.relative_to(code).as_posix() for p in code.rglob("*"))
    p = subprocess.run([b, pack], env=env, cwd=work, capture_output=True, text=True, check=False, timeout=300)
    assert p.returncode == 0 and "PACK_DONE" in p.stdout, p.stdout
    assert sorted(q.relative_to(code).as_posix() for q in code.rglob("*")) == before
    assert CA.verify_tree(code, manifest) == commit
    assert len(list(work.glob("newtrain_slot_4242_*_seed1.out"))) == 2 and (work / "newtrain_pack_4242.exit").is_dir()
    p = subprocess.run([b, pack], env=env, cwd=code, capture_output=True, text=True, check=False, timeout=300)
    assert p.returncode == 96 and "PACK_STOP hard failure" in p.stdout, p.stdout
    with pytest.raises(CA.ArchiveStop):
        CA.verify_tree(code, manifest)
