"""Stage 6 job lines and the admission chain of the openings (integrator 20261120-011620Z, after the M2 STOP of
validation job 5475714: ANALYZE_TRAIN_RECEIPT.json was absent because stage 6 had not run).

1. ``submit_packed.stage6_argv``: the two stage 6 lines (analyze_train, then analyze_seeds) have the form of the
   opening lines (one GPU node, ``--no-requeue``, ``ISIC_MAX_RESTARTS=0``, ``run_step.sh``) and their ``--time`` values
   sum to at most the ceiling of the projection item ``cpu_analyses_on_gpu_nodes``; printed only.
2. One synthetic study (no ISIC data; the real fit step on the CPU with a tiny stand-in network) with the 24 seed 1
   fits, the six seed 2 fits of one cell and the validation cache, but NO stage 6: the validation pass refuses with
   M2 before STARTED (as job 5475714 did); analyze_seeds refuses before analyze_train; then the steps the two job
   lines wrap run in that order, the analyze_train receipt satisfies ``verify_receipt``, and both openings pass their
   whole admission chain and reach COMPLETED. Exploratory, not pre-registered."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts"), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_seeds as AS
import analyze_train as AT
import fit as FIT
import inc3_study as ST
import pytest
import submit_packed as SP
import test_opening as TO
import torch
import validation_pass as VP
from isic2017 import analysis as AN
from isic2017 import cache as C
from isic2017 import common as CM
from isic2017 import sealing as SE
from isic2017 import train as T

CPU = torch.device("cpu")
ROOT = Path("__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017")
STUDY_CONFIGS = ("isic/configs/isic2017.yaml", "isic/configs/isic2017_run.yaml")


def _proj(*items: dict) -> dict:
    return {"schema": SP.PROJECTION_SCHEMA, "items": list(items)}


def _cpu_item(h: float, **extra) -> dict:
    return {"id": "cpu_analyses_on_gpu_nodes", "kind": "validation", "node_hours": h, "basis": "estimated", **extra}


def _opt(argv, name):
    return next((a.split("=", 1)[1] for a in argv if a.startswith(f"--{name}=")), None)


def _minutes(t: str) -> int:
    h, m, s = (int(x) for x in t.split(":"))
    assert s == 0
    return h * 60 + m


# ------------------------------------------------------------------------------------------------ 1. the job lines
def test_stage6_lines_have_the_opening_form_and_stay_inside_the_ceiling():
    proj = _proj(_cpu_item(10.0), {"id": "validation_pass", "kind": "validation", "node_hours": 2.0,
                                   "time_minutes": 360})
    assert SP.stage6_minutes(proj) == {"analyze_train": 200, "analyze_seeds": 400}     # 600 min split 1:2
    lines = {s: SP.stage6_argv(ROOT, "abc", proj, s) for s in SP.STAGE6_STEPS}
    assert list(lines) == ["analyze_train", "analyze_seeds"]                            # the order of the steps
    assert _opt(lines["analyze_train"], "time") == "03:20:00" and _opt(lines["analyze_seeds"], "time") == "06:40:00"
    assert sum(_minutes(_opt(v, "time")) for v in lines.values()) <= 10.0 * 60
    opening = SP.opening_argv(ROOT, "abc", proj, "validation_pass", "fig.json")
    for step, v in lines.items():
        export = f"--export=ALL,ISIC_ROOT={ROOT.as_posix()},ISIC_COMMIT=abc,ISIC_MAX_RESTARTS=0"
        assert v[:3] == opening[:3] == ["sbatch", "--parsable", export]
        assert v[3] == f"--job-name=isic-{step.replace('_', '-')}"
        assert v[5:-1] == opening[5:-1]                     # chdir, output and the fixed part (gpu, --no-requeue)
        assert "--no-requeue" in v and "--gres=gpu:1" in v and "--partition=gpu" in v and "--qos=default" in v
        assert "--signal" not in " ".join(v) and "--dependency" not in " ".join(v)
        assert v[-1] == (f"--wrap=exec bash {ROOT.as_posix()}/code/abc/isic/slurm/run_step.sh isic/steps/{step}.py "
                         f"--config {STUDY_CONFIGS[0]} --run-config {STUDY_CONFIGS[1]}")
        assert (REPO / f"isic/steps/{step}.py").is_file()
    assert all((REPO / c).is_file() for c in STUDY_CONFIGS)
    odd = SP.stage6_minutes(_proj(_cpu_item(10.51)))                                    # floor(630.6) = 630
    assert odd == {"analyze_train": 210, "analyze_seeds": 420} and sum(odd.values()) / 60 <= 10.51


@pytest.mark.parametrize(("proj", "match"), [
    (_proj(), "exactly one cpu_analyses_on_gpu_nodes item"),
    (_proj(_cpu_item(10.0), _cpu_item(10.0)), "exactly one cpu_analyses_on_gpu_nodes item"),
    (_proj({**_cpu_item(10.0), "kind": "test"}), "exactly one cpu_analyses_on_gpu_nodes item"),
    (_proj(_cpu_item(0.02)), "no --time for both stage 6 jobs"),                         # 1 minute in all
    (_proj(_cpu_item(10.0, time_minutes=600)), "time_minutes is given only for the opening items"),
    (_proj(_cpu_item(-1.0)), "not a finite number"),
    ({"schema": "other", "items": [_cpu_item(10.0)]}, "is not a isic2017.node_hour_projection/2 file"),
])
def test_stage6_lines_refuse_a_projection_without_a_usable_item(proj, match):
    with pytest.raises(SP.SubmitStop, match=match):
        SP.stage6_argv(ROOT, "abc", proj, "analyze_train")


def test_stage6_cli_prints_one_lf_line_and_submits_nothing(tmp_path, capsys):
    p = tmp_path / "p.json"
    p.write_text(json.dumps(_proj(_cpu_item(10.0))))
    root = tmp_path / "root"
    base = ["--root", str(root), "--commit", "abc", "--projection", str(p)]
    for step in SP.STAGE6_STEPS:
        assert SP.main([*base, "--stage6-argv", step]) == 0
        out = capsys.readouterr().out
        assert out.startswith("STAGE6_ARGV ") and out.endswith("\n") and out.count("\n") == 1 and "\r" not in out
        assert json.loads(out.split(" ", 1)[1]) == SP.stage6_argv(root, "abc", _proj(_cpu_item(10.0)), step)
    for extra in (["--figure-record", "f.json"], ["--opening-argv", "validation_pass"],
                  ["--sensitivity-declaration", "d.json"]):
        assert SP.main([*base, "--stage6-argv", "analyze_train", *extra]) == 2
        assert capsys.readouterr().out.startswith("STAGE6_ARGV_REFUSED ")
    for bad in (["--commit", "a,b"], ["--projection", str(tmp_path / "missing.json")]):
        args = [*base, "--stage6-argv", "analyze_seeds"]
        args[args.index(bad[0]) + 1] = bad[1]
        assert SP.main(args) == 2 and capsys.readouterr().out.startswith("STAGE6_ARGV_REFUSED ")
    with pytest.raises(SystemExit):
        SP.main([*base, "--stage6-argv", "validation_pass"])                            # not a stage 6 job
    capsys.readouterr()
    assert not root.exists()                                                            # nothing submitted or recorded


# ------------------------------------------------------------------------------------------------ 2. the chain
def _step_args(line: list[str], s: dict) -> tuple[str, list[str]]:
    """The step and its arguments as the job line wraps them, with the study configs swapped for the synthetic ones
    and the fits verified on the CPU."""
    toks = line[-1].removeprefix("--wrap=").split(" ")
    i = next(k for k, t in enumerate(toks) if t.endswith("/isic/slurm/run_step.sh"))
    step, args = toks[i + 1], toks[i + 2:]
    assert args == ["--config", STUDY_CONFIGS[0], "--run-config", STUDY_CONFIGS[1]]
    return step, ["--config", str(s["cfg_path"]), "--run-config", str(s["run_path"]), "--fit-device", "cpu"]


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    s = ST.make_study(tmp_path_factory.mktemp("stage6"), 40, 12, 12)
    ST.run_seed_fits(s, 2)                                     # seed 2: rn50_gap complete; seed 3: not run
    cfg = FIT.load_all(str(s["cfg_path"]), str(s["run_path"]))
    tmp = s["tmp"]
    adm = C.check_partition("validation", tmp / "artifacts", lambda: FIT.verify_study_complete(cfg, CPU))
    C.build_cache(CM.load_config(s["cfg_path"]), "validation", C.split_inputs(tmp / "extracted", "validation"),
                  tmp / "cache", 1, tmp / "artifacts", {"x": "y"}, admission=adm)
    s["cfg"] = cfg
    yield s
    mp.undo()


def test_stage6_chain_m2_refusal_then_the_two_jobs_then_both_openings_complete(study):
    s, cfg = study, study["cfg"]
    vp_args = ["--config", str(s["cfg_path"]), "--run-config", str(s["run_path"]), "--allow-cpu", "--fit-device",
               "cpu"]
    started, completed = SE.records(cfg, SE.VALIDATION_PASS)
    # the state of job 5475714: every earlier precondition holds, stage 6 has not run -> M2, before STARTED
    with pytest.raises(SE.SealStop, match=r"^M2: ANALYZE_TRAIN_RECEIPT.json is absent: the cross-fitted train "
                                          r"analyses \(stage 6\) must precede validation$"):
        VP.main([*vp_args, "--code-commit", "abc", "--figure-record", str(s["figure_record"])])
    assert not started.exists() and not completed.exists()
    lines = {st: SP.stage6_argv(ROOT, "abc", _proj(_cpu_item(10.0)), st) for st in SP.STAGE6_STEPS}
    mains = {"isic/steps/analyze_train.py": AT.main, "isic/steps/analyze_seeds.py": AS.main}
    # analyze_seeds before analyze_train refuses (it verifies the primary receipt): the order is fixed
    step, args = _step_args(lines["analyze_seeds"], s)
    with pytest.raises(AT.ReceiptStop, match="is absent"):
        mains[step](args)
    for name in SP.STAGE6_STEPS:                               # the two job lines, in their order
        step, args = _step_args(lines[name], s)
        assert mains[step](args) == 0
    res = Path(cfg["paths"]["results"])
    st = AN.settings(cfg)
    _, _, _, inputs = FIT.load_inputs(cfg)
    atr = AT.verify_receipt(cfg, st, inputs, VP.verify_full_study(cfg, CPU)["fits"])   # M2 now holds
    seeds = json.loads((res / "seed_sensitivity" / AS.RECEIPT).read_text())
    assert seeds["primary"]["analyze_train_receipt_sha256"] == atr["sha256"]
    assert seeds["validation_opening_cut"] is False                                     # run before the opening
    assert seeds["seeds"]["seed2"]["cells"]["rn50_gap"]["status"] == "estimated"
    # the whole admission chain of the validation pass now holds: STARTED, the opening and COMPLETED
    assert VP.main([*vp_args, "--code-commit", "abc", "--figure-record", str(s["figure_record"])]) == 0
    body = json.loads(started.read_text())
    assert body["analyze_train_receipt_sha256"] == atr["sha256"] == CM.file_sha256(res / "train_analysis" / AT.RECEIPT)
    assert {k: v["status"] for k, v in body["sensitivity_seeds"]["seeds"]["seed2"]["fits"].items()
            if k.startswith("rn50_gap/")} == dict.fromkeys((f"rn50_gap/{f}" for f in FIT.FITS), "complete")
    assert completed.is_file()
    # and the test opening's: the freeze verifies, then STARTED and COMPLETED
    assert TO.main(vp_args) == 0
    assert all(p.is_file() for p in SE.records(cfg, SE.TEST_OPENING))
