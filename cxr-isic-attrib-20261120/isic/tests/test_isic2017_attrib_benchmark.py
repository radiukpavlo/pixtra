"""PI FINAL 20261120-1655 items 5-7, 30: the ISIC attribution benchmark (``scripts/attrib_benchmark.py``; NEW LANE 2
plan 20261120-150812Z, accepted for code by the integrator's 20261120-153500Z).

One synthetic study (no ISIC data; the fixture of ``test_isic2017_gradcam_dry_run.py``: the real fit step on the CPU
with the tiny stand-in network of ``inc3_study``, the train analyses, the validation cache and the real validation
pass). The benchmark runs through its ``main`` with ``--allow-cpu``; the children run in-process (``spawn_children``
replaced) so the tiny network patch applies. A Python audit hook records every open and every file-system change:

* 4 of 4 cells PASS; every train image is scored out of fold by its fold model (the 20 seed-1 fold checkpoints, never
  ``full``); the recomputed Grad-CAM and grid contributions reproduce the fit's stored held-out maps;
* the outputs are the cell files, the benchmark, the receipt (whose hashes match) and the words-only result, all
  under the out-dir; nothing in the code folder or any study folder;
* reads: no validation, test, extracted, raw or results file; in the cache only the train members; in artifacts only
  the admission records and the fold folders' stored held-out maps;
* the output is words only; a checkpoint that differs, a reproduction that differs and a broken exact decomposition
  FAIL with the class name only; refusals write nothing and exit 2.

Exploratory, post hoc."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts"), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import attrib_benchmark as AB
import fit as FIT
import inc3_study as ST
import pytest
import torch
import validation_pass as VP
from isic2017 import adapter as AD
from isic2017 import cache as C
from isic2017 import common as CM
from isic2017 import infer as INF
from isic2017 import train as T

METHODS_FILE = ISIC / "isic2017" / "attrib_methods.py"
REAL_SPAWN = AB.spawn_children                          # the study fixture replaces it with in-process children
SEED2_CELLS = ("rn50_gap", "cnxt_grid")
CPU = torch.device("cpu")
_EVENTS: list | None = None
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_CHANGE_EVENTS = {"os.mkdir", "os.rmdir", "os.remove", "os.rename", "os.replace", "os.truncate", "os.chmod",
                  "os.utime", "os.symlink", "os.link", "shutil.rmtree", "shutil.copyfile", "shutil.move"}


def _hook(event: str, args: tuple) -> None:
    if _EVENTS is None:
        return
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if isinstance(path, (str, bytes, os.PathLike)):
            write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                    (isinstance(flags, int) and bool(flags & _WRITE_FLAGS))
            _EVENTS.append(("write" if write else "read", os.path.abspath(os.fsdecode(path))))
    elif event in _CHANGE_EVENTS:
        for a in args[:2]:
            if isinstance(a, (str, bytes, os.PathLike)):
                _EVENTS.append(("write", os.path.abspath(os.fsdecode(a))))


sys.addaudithook(_hook)


def _in_process(a, cells, gpus):
    """The children in-process and one after the other (the tiny network patch only exists in this process)."""
    rcs = {}
    for cell in cells:
        argv = AB.child_argv(a, cell)[4:]                       # drop python -I -B <script>
        rcs[cell] = AB.main(argv)
    return rcs


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    mp.setattr(AB, "spawn_children", _in_process)
    s = ST.make_study(tmp_path_factory.mktemp("attrib"), 40, 12, 12)
    ST.run_seed_fits(s, 2, cells=SEED2_CELLS)
    ST.analyse(s)
    cfg = FIT.load_all(str(s["cfg_path"]), str(s["run_path"]))
    tmp = s["tmp"]
    adm = C.check_partition("validation", tmp / "artifacts", lambda: FIT.verify_study_complete(cfg, CPU))
    C.build_cache(CM.load_config(s["cfg_path"]), "validation", C.split_inputs(tmp / "extracted", "validation"),
                  tmp / "cache", 1, tmp / "artifacts", {"x": "y"}, admission=adm)
    args = ["--config", str(s["cfg_path"]), "--run-config", str(s["run_path"]), "--allow-cpu", "--fit-device", "cpu"]
    assert VP.main([*args, "--code-commit", "abc", "--figure-record", str(s["figure_record"])]) == 0
    s["cfg"] = cfg
    s["root"] = Path(cfg["paths"]["root"])
    s["n_runs"] = 0
    yield s
    mp.undo()


def _out(s: dict) -> Path:
    s["n_runs"] += 1
    d = s["root"] / "records" / f"attrib{s['n_runs']}"
    d.mkdir(parents=True)
    return d


def _argv(s: dict, out: Path, *extra: str) -> list[str]:
    return ["--pack", "--code-dir", str(REPO), "--config", str(s["cfg_path"]), "--run-config", str(s["run_path"]),
            "--out-dir", str(out), "--methods-file", str(METHODS_FILE), "--expect", "4", "--ig-batch", "8",
            "--amendment-row", "row-ref", "--plan", "plan-ref", "--allow-cpu", *extra]


def _run(argv: list[str]) -> tuple[int, list[str], list[tuple[str, str]]]:
    global _EVENTS
    buf = io.StringIO()
    _EVENTS = []
    try:
        with contextlib.redirect_stdout(buf):
            rc = AB.main(argv)
    finally:
        events, _EVENTS = _EVENTS, None
    return rc, buf.getvalue().splitlines(), events


def _under(path: str, parent: Path) -> bool:
    return AB.inside(Path(path), parent)


@pytest.fixture(scope="module")
def good(study):
    out = _out(study)
    calls = []
    real = INF.load_model
    mp = pytest.MonkeyPatch()
    mp.setattr(INF, "load_model", lambda cfg, cell, fit, dev: calls.append((cell, fit)) or real(cfg, cell, fit, dev))
    try:
        rc, lines, events = _run(_argv(study, out))
    finally:
        mp.undo()
    return {"rc": rc, "lines": lines, "events": events, "out": out, "calls": calls}


def test_four_cells_pass_out_of_fold_with_the_fold_models(good):
    assert good["rc"] == 0, good["lines"]
    assert good["lines"][-1] == "ATTRIB_OK 4 of 4 PASS fail=0"
    cells = [ln for ln in good["lines"] if ln.startswith("CELL ") and " FOLD " not in ln]
    assert sorted(ln.split()[1] for ln in cells) == sorted(T.CELL_IDS)
    assert all(ln.split()[2] == "PASS" and "reproduction=equal" in ln and "exact_check=passed" in ln for ln in cells)
    folds = [ln for ln in good["lines"] if " FOLD " in ln]
    assert len(folds) == 20 and all(ln.endswith(" DONE") for ln in folds)
    assert sorted(good["calls"]) == sorted((c, str(k)) for c in T.CELL_IDS for k in range(5))   # never "full"


def test_outputs_benchmark_receipt_and_result(study, good):
    out = good["out"]
    files = sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file())
    assert files == sorted([AB.RESULT, f"{AB.SUBDIR}/{AB.BENCHMARK}", f"{AB.SUBDIR}/{AB.RECEIPT}",
                            *(f"{AB.SUBDIR}/{AB.CELLS_DIR}/{c}.json" for c in T.CELL_IDS)])
    rec = json.loads((out / AB.SUBDIR / AB.RECEIPT).read_text(encoding="ascii"))
    for rel, sha in rec["outputs"].items():
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == sha
    assert rec["amendment_row"] == "row-ref" and rec["plan"] == "plan-ref" and rec["label"] == "Exploratory, post hoc."
    assert rec["methods_sha256"] == hashlib.sha256(METHODS_FILE.read_bytes()).hexdigest()
    bench = json.loads((out / AB.SUBDIR / AB.BENCHMARK).read_text(encoding="ascii"))
    assert bench["seed"] == 1 and bench["baseline"] == "zero_normalised_input" and set(bench["cells"]) == set(T.CELL_IDS)
    regions = {"lesion", *AD.PATTERNS}
    for cell, c in bench["cells"].items():
        assert c["n_images"] == 40 and c["exact_method"] == ("exact_grid" if cell.endswith("_grid") else "exact_cam")
        assert set(c["methods"]) == {"exact", "gradcam", "gradcampp", "ig", "occlusion"}
        assert set(c["paired_minus_exact"]) == {"gradcam", "gradcampp", "ig", "occlusion"}
        for m in c["methods"].values():
            assert set(m["regions"]) == regions and m["regions"]["lesion"]["n_images"] == 40
            assert {"value", "ci95", "n_ne"} <= set(m["deletion_auc"])
        assert c["ig_completeness"]["n_images"] == 40
    res = json.loads((out / AB.RESULT).read_text(encoding="ascii"))
    assert res["verdict"] == "ATTRIB_OK" and all(isinstance(v["verdict"], str) for v in res["cells"].values())


def test_writes_only_under_the_out_dir(study, good):
    writes = [p for kind, p in good["events"] if kind == "write"]
    assert writes
    for p in writes:
        assert _under(p, good["out"]), p
        assert not _under(p, REPO), p
        for k in AB.STUDY_DIRS:
            assert not _under(p, Path(study["cfg"]["paths"][k])), p


def test_reads_only_train_admission_checkpoints_and_stored_heldout_maps(study, good):
    p = {k: Path(v) for k, v in study["cfg"]["paths"].items()}
    allowed_admission = {os.path.normcase(str((p["artifacts"] / f).resolve())) for f in
                         ("sealing/VALIDATION_PASS_COMPLETED.json", "frozen/FREEZE_RECEIPT.json",
                          f"frozen/sensitivity/{VP.SENSITIVITY_FREEZE}")}
    reads = [x for kind, x in good["events"] if kind == "read"]
    assert any(_under(x, p["ckpt"]) for x in reads)
    assert any(Path(x).name == "gradcam_heldout.npy" for x in reads)
    for x in reads:
        for k in ("extracted", "raw", "results"):
            assert not _under(x, p[k]), x
        if _under(x, p["cache"]):
            assert Path(x).name.startswith(("train_", "CACHE_RECEIPT_train")), x
        if _under(x, p["artifacts"]):
            ok = os.path.normcase(str(Path(x).resolve())) in allowed_admission or (
                Path(x).name in ("gradcam_heldout.npy", "gradcam_rows.npy", "grid_contrib_heldout.npy")
                and re.fullmatch(r"fold[0-4]", Path(x).parent.name))
            assert ok, x
        if _under(x, study["tmp"]):
            assert "validation_" not in Path(x).name and "test" not in Path(x).name, x


def test_output_is_words_only(good):
    for ln in good["lines"]:
        assert not re.search(r"\d\.\d", ln), ln
        if ln.startswith("CELL "):
            assert re.fullmatch(r"CELL [a-z0-9_]+ (FOLD [0-4] DONE|PASS( [a-z_]+=[a-z_]+)+|FAIL error=[A-Za-z]+)", ln)
    res = json.loads((good["out"] / AB.RESULT).read_text(encoding="ascii"))
    for v in res["cells"].values():
        assert all(isinstance(x, str) for x in v.values())


def test_a_checkpoint_that_differs_fails_that_cell(study, monkeypatch):
    target = str(INF.ckpt_file(study["cfg"], "rn50_gap", "2"))
    real = AB.sha256_file
    monkeypatch.setattr(AB, "sha256_file", lambda f: "0" * 64 if str(f) == target else real(f))
    out = _out(study)
    rc, lines, _ = _run(_argv(study, out))
    assert rc == 1 and lines[-1] == "ATTRIB_FAIL 3 of 4 PASS fail=1"
    assert "CELL rn50_gap FAIL error=SealStop" in lines
    assert not (out / AB.SUBDIR / AB.BENCHMARK).exists() and not (out / AB.SUBDIR / AB.RECEIPT).exists()


def test_a_reproduction_that_differs_fails(study, monkeypatch):
    real = AB._stored
    monkeypatch.setattr(AB, "_stored", lambda p: real(p) + (0.5 if p.name != "gradcam_rows.npy" else 0))
    rc, lines, _ = _run(_argv(study, _out(study)))
    assert rc == 1 and lines[-1] == "ATTRIB_FAIL 0 of 4 PASS fail=4"
    assert sum(ln.endswith("FAIL error=CheckFailed") for ln in lines) == 4


def test_a_broken_exact_decomposition_fails_with_the_class_name_only(study, monkeypatch):
    real = AB.load_methods

    def broken(path, expect):
        mod, sha = real(path, expect)

        def boom(ct, const, logit):
            raise mod.ExactnessError("the exact contributions do not add up to the logit")
        mod.check_exact = boom
        return mod, sha
    monkeypatch.setattr(AB, "load_methods", broken)
    rc, lines, _ = _run(_argv(study, _out(study)))
    assert rc == 1 and sum(ln.endswith("FAIL error=ExactnessError") for ln in lines) == 4
    assert all("add up" not in ln for ln in lines)


@pytest.mark.parametrize("case", ["code_dir", "study_folder", "records_itself", "missing", "methods_pin",
                                  "no_row", "freeze_pin", "restart", "seed2"])
def test_refusals_write_nothing(study, case, monkeypatch):
    out = _out(study)
    argv = _argv(study, out)
    if case == "code_dir":
        argv[argv.index("--out-dir") + 1] = str(ISIC)
    elif case == "study_folder":
        argv[argv.index("--out-dir") + 1] = study["cfg"]["paths"]["artifacts"]
    elif case == "records_itself":
        argv[argv.index("--out-dir") + 1] = str(study["root"] / "records")
    elif case == "missing":
        argv[argv.index("--out-dir") + 1] = str(study["root"] / "records" / "no_such_folder")
    elif case == "methods_pin":
        argv += ["--expect-methods-sha256", "0" * 64]
    elif case == "no_row":
        argv[argv.index("--amendment-row") + 1] = ""
    elif case == "freeze_pin":
        argv += ["--expect-freeze-sha256", "0" * 64]
    elif case == "restart":
        monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    elif case == "seed2":
        monkeypatch.setattr(FIT, "seed_of", lambda cfg: 2)
    rc, lines, events = _run(argv)
    assert rc == 2 and len(lines) == 1 and lines[0].startswith("ATTRIB_REFUSED ")
    assert not [p for kind, p in events if kind == "write"]


def test_a_second_run_into_a_used_folder_is_refused(study, good):
    rc, lines, events = _run(_argv(study, good["out"]))
    assert rc == 2 and lines == ["ATTRIB_REFUSED Refused"] and not [p for k, p in events if k == "write"]


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU and GPU-count refusals")
def test_the_cpu_and_too_few_gpus_are_refused(study, monkeypatch):
    argv = [x for x in _argv(study, _out(study)) if x != "--allow-cpu"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    rc, lines, events = _run(argv)
    assert rc == 2 and lines == ["ATTRIB_REFUSED Refused"] and not [p for k, p in events if k == "write"]


def test_child_argv_and_one_gpu_per_child(monkeypatch, tmp_path):
    a = AB.argparse.Namespace(code_dir="/c", config=None, run_config=None, out_dir="/o", methods_file="/m.py",
                              expect_methods_sha256="ab", expect_freeze_sha256="cd", expect_sensitivity_sha256=None,
                              ig_batch=8, amendment_row="r", plan="p", allow_cpu=False)
    argv = AB.child_argv(a, "cnxt_grid")
    assert argv[1:3] == ["-I", "-B"] and argv[3].endswith("attrib_benchmark.py")
    assert "--pack" not in argv and argv[argv.index("--cell") + 1] == "cnxt_grid"
    assert argv[argv.index("--expect-methods-sha256") + 1] == "ab" and "--expect-sensitivity-sha256" not in argv
    seen = []

    class Fake:
        def __init__(self, argv, env):
            seen.append((argv[argv.index("--cell") + 1], env["CUDA_VISIBLE_DEVICES"]))

        def wait(self):
            return 0
    monkeypatch.setattr(AB.subprocess, "Popen", Fake)
    cells = list(T.CELL_IDS)
    assert REAL_SPAWN(a, cells, ["4", "5", "6", "7"]) == {c: 0 for c in cells}
    assert seen == list(zip(cells, ["4", "5", "6", "7"], strict=True))


def test_the_script_and_the_module_are_not_frozen_code():
    for name in ("attrib_benchmark", "attrib_methods"):
        assert not any(name in f for f in VP.FROZEN_CODE_FILES)
