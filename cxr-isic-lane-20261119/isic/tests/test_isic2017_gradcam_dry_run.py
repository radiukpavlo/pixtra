"""PI FINAL 20261120-1439: the Grad-CAM dry run of the full-train models on TRAIN images (``scripts/gradcam_dry_run.py``),
before the single TEST opening.

One synthetic study (no ISIC data; the real fit step on the CPU with the tiny stand-in network of ``inc3_study``): the
24 seed 1 fits, the six seed 2 fits of ``rn50_gap`` (GAP) and ``cnxt_grid`` (grid), no seed 3 fit, the train
analyses, the validation cache and the real validation pass (freeze receipt and sensitivity freeze). The dry run then
runs on it through its ``main`` with ``--allow-cpu``. A Python audit hook records every file open and every file-system
change while it runs, so the tests show what it reads and writes:

* it passes the 4 seed 1 cells and the 2 evaluated seed 2 models through the production ``cell_inference`` /
  ``full_model_inference`` with maps and randomisation, and skips the not-run seed 2-3 cells;
* it writes only ``<root>/records/<folder>/DRYRUN_RESULT.json`` and a temporary copy outside the study, which it
  removes; nothing in the code folder or any study folder;
* it reads no validation or test file, nothing extracted or raw, no results and no artifact other than the
  VALIDATION_PASS_COMPLETED record and the two freezes;
* its output is words only (no number with a decimal point);
* refusals (paths, device, restart, pins, a second run) write nothing and exit 2;
* a checkpoint that differs before inference, and the grid-sum RuntimeError of ``train.attribution_maps``, are FAILs
  (class name only) and the run exits 1.

Exploratory, not pre-registered."""
from __future__ import annotations

import contextlib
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

import fit as FIT
import gradcam_dry_run as GD
import inc3_study as ST
import pytest
import torch
import validation_pass as VP
from isic2017 import cache as C
from isic2017 import common as CM
from isic2017 import infer as INF
from isic2017 import train as T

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


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    s = ST.make_study(tmp_path_factory.mktemp("gcdry"), 40, 12, 12)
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
    s["tmp_base"] = tmp_path_factory.mktemp("gcdry_tmpbase")
    s["n_runs"] = 0
    yield s
    mp.undo()


def _out(s: dict) -> Path:
    s["n_runs"] += 1
    d = s["root"] / "records" / f"dryrun{s['n_runs']}"
    d.mkdir(parents=True)
    return d


def _argv(s: dict, out: Path, *extra: str) -> list[str]:
    return ["--code-dir", str(REPO), "--config", str(s["cfg_path"]), "--run-config", str(s["run_path"]),
            "--out-dir", str(out), "--tmp-base", str(s["tmp_base"]), "--expect", "6", "--allow-cpu", *extra]


def _run(s: dict, argv: list[str]) -> tuple[int, list[str], list[tuple[str, str]]]:
    global _EVENTS
    buf = io.StringIO()
    _EVENTS = []
    try:
        with contextlib.redirect_stdout(buf):
            rc = GD.main(argv)
    finally:
        events, _EVENTS = _EVENTS, None
    return rc, buf.getvalue().splitlines(), events


def _under(path: str, parent: Path) -> bool:
    return GD.inside(Path(path), parent)


@pytest.fixture(scope="module")
def good(study):
    out = _out(study)
    rc, lines, events = _run(study, _argv(study, out))
    return {"rc": rc, "lines": lines, "events": events, "out": out}


def test_all_evaluated_full_train_models_pass_and_not_run_cells_are_skipped(study, good):
    assert good["rc"] == 0
    models = [ln for ln in good["lines"] if ln.startswith("MODEL ")]
    passed = [ln.split()[1:3] for ln in models if ln.split()[3] == "PASS"]
    assert sorted(map(tuple, passed)) == sorted([("seed1", c) for c in T.CELL_IDS] +
                                                [("seed2", c) for c in SEED2_CELLS])
    skipped = [ln for ln in models if ln.split()[3] == "SKIPPED"]
    assert len(skipped) == 6 and not [ln for ln in models if ln.split()[3] == "FAIL"]
    assert good["lines"][-1] == "DRYRUN_OK 6 of 6 PASS fail=0 skipped=6"
    for ln in models:
        if ln.split()[3] == "PASS":
            assert "ckpt_before=equal" in ln and "ckpt_inference=equal" in ln and "finite_logits=yes" in ln
            assert "finite_gradcam=yes" in ln and "finite_randomisation=yes" in ln
            grid = ln.split()[2].endswith("_grid")
            assert ("gridsum_check=passed" in ln) == grid and ("finite_grid=yes" in ln) == grid
            assert ("finite_grid=not_applicable" in ln) == (not grid)
    res = json.loads((good["out"] / GD.RESULT).read_text(encoding="ascii"))
    assert res["verdict"] == "DRYRUN_OK" and res["n_pass"] == 6 and res["temporary_copy_removed"] is True


def test_the_exact_production_calls_with_maps_and_randomisation(study, monkeypatch):
    calls = []
    real_cell, real_full = INF.cell_inference, INF.full_model_inference

    def spy_cell(cfg, cell, npy, n, dev, maps, *a, **k):
        calls.append(("cell", cell, maps, k.get("rand_rows") is not None))
        return real_cell(cfg, cell, npy, n, dev, maps, *a, **k)

    def spy_full(cfg, cell, ckpt, npy, n, dev, maps, *a, **k):
        calls.append(("full", cell, maps, k.get("rand_rows") is not None))
        return real_full(cfg, cell, ckpt, npy, n, dev, maps, *a, **k)
    monkeypatch.setattr(INF, "cell_inference", spy_cell)
    monkeypatch.setattr(INF, "full_model_inference", spy_full)
    rc, _, _ = _run(study, _argv(study, _out(study)))
    assert rc == 0
    assert sorted(calls) == sorted([("cell", c, True, True) for c in T.CELL_IDS] +
                                   [("full", c, True, True) for c in SEED2_CELLS])


def test_writes_only_the_result_file_and_a_removed_temporary_copy(study, good):
    tmp, root = study["tmp"], study["root"]
    writes = [p for kind, p in good["events"] if kind == "write"]
    assert writes
    for p in writes:
        assert _under(p, good["out"]) or _under(p, study["tmp_base"]), p
        assert not _under(p, REPO), p
        for k in GD.STUDY_DIRS:
            assert not _under(p, Path(study["cfg"]["paths"][k])), p
    in_out = {os.path.normcase(str(Path(p).resolve())) for p in writes if _under(p, good["out"])}
    assert in_out == {os.path.normcase(str((good["out"] / GD.RESULT).resolve()))}
    assert list(study["tmp_base"].iterdir()) == []                      # the temporary copy is gone
    assert sorted(x.name for x in good["out"].iterdir()) == [GD.RESULT]
    assert root.is_dir() and tmp.is_dir()


def test_reads_no_validation_test_extracted_raw_or_results_file(study, good):
    cfg = study["cfg"]
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    allowed_artifacts = {os.path.normcase(str((p["artifacts"] / f).resolve())) for f in
                         ("sealing/VALIDATION_PASS_COMPLETED.json", "frozen/FREEZE_RECEIPT.json",
                          f"frozen/sensitivity/{VP.SENSITIVITY_FREEZE}")}
    reads = [x for kind, x in good["events"] if kind == "read"]
    assert any(_under(x, p["ckpt"]) for x in reads)
    assert any(Path(x).name == "train_canvas_512.npy" for x in reads)
    for x in reads:
        for k in ("extracted", "raw", "results"):
            assert not _under(x, p[k]), x
        if _under(x, p["cache"]):
            assert Path(x).name.startswith(("train_", "CACHE_RECEIPT_train")), x
        if _under(x, p["artifacts"]):
            assert os.path.normcase(str(Path(x).resolve())) in allowed_artifacts, x
        if _under(x, study["tmp"]):                                     # the study (the code folder has
            assert "validation_" not in Path(x).name and "test" not in Path(x).name, x  # validation_pass.py)


def test_output_is_words_only(good):
    assert good["lines"]
    for ln in good["lines"]:
        assert not re.search(r"\d\.\d", ln), ln
        if ln.startswith("MODEL "):
            assert re.fullmatch(r"MODEL seed\d [a-z0-9_]+ (PASS|FAIL|SKIPPED)( [a-z_]+=[A-Za-z_]+)+", ln), ln
    res = json.loads((good["out"] / GD.RESULT).read_text(encoding="ascii"))
    for m in res["models"]:
        assert all(isinstance(v, str) for v in m.values())


def test_a_checkpoint_that_differs_fails_before_inference(study, monkeypatch):
    target = str(INF.ckpt_file(study["cfg"], "rn50_gap", "full"))
    real = GD.sha256_file
    monkeypatch.setattr(GD, "sha256_file", lambda f: "0" * 64 if str(f) == target else real(f))
    called = []
    real_cell = INF.cell_inference
    monkeypatch.setattr(INF, "cell_inference",
                        lambda cfg, cell, *a, **k: called.append(cell) or real_cell(cfg, cell, *a, **k))
    rc, lines, _ = _run(study, _argv(study, _out(study)))
    assert rc == 1 and lines[-1].startswith("DRYRUN_FAIL 5 of 6 PASS fail=1")
    bad = [ln for ln in lines if ln.startswith("MODEL seed1 rn50_gap ")]
    assert bad and " FAIL " in bad[0] and "error=SealStop" in bad[0] and "ckpt_before=differs" in bad[0]
    assert "rn50_gap" not in called


def test_the_grid_sum_runtime_error_is_a_fail_with_its_class_name_only(study, monkeypatch):
    real = T.attribution_maps
    msg = "grid contributions do not add up to the core logit"

    def boom(model, *a, **k):
        if model.is_grid:
            raise RuntimeError(msg)
        return real(model, *a, **k)
    monkeypatch.setattr(T, "attribution_maps", boom)
    rc, lines, _ = _run(study, _argv(study, _out(study)))
    assert rc == 1 and lines[-1].startswith("DRYRUN_FAIL")
    grid = [ln for ln in lines if ln.startswith("MODEL ") and ln.split()[2].endswith("_grid") and " SKIPPED" not in ln]
    assert len(grid) == 3 and all(" FAIL " in ln and "error=RuntimeError" in ln for ln in grid)
    assert all(msg not in ln for ln in lines)


@pytest.mark.parametrize("case", ["code_dir", "study_folder", "records_itself", "missing", "tmp_in_root",
                                  "tmp_in_code"])
def test_forbidden_paths_are_refused_and_nothing_is_written(study, case):
    cfg, root = study["cfg"], study["root"]
    out, tmp_base = _out(study), study["tmp_base"]
    if case == "code_dir":
        out = ISIC
    elif case == "study_folder":
        out = Path(cfg["paths"]["artifacts"])
    elif case == "records_itself":
        out = root / "records"
    elif case == "missing":
        out = root / "records" / "no_such_folder"
    elif case == "tmp_in_root":
        tmp_base = root
    elif case == "tmp_in_code":
        tmp_base = ISIC
    argv = _argv(study, out)
    argv[argv.index("--tmp-base") + 1] = str(tmp_base)
    rc, lines, events = _run(study, argv)
    assert rc == 2 and lines == ["DRYRUN_REFUSED Refused"]
    assert not [p for kind, p in events if kind == "write"]


def test_an_output_folder_inside_a_study_folder_is_refused(tmp_path):
    root = tmp_path / "root"
    (root / "records" / "inner" / "x").mkdir(parents=True)
    cfg = {"paths": {"root": str(root), "cache": str(root / "records" / "inner"), "artifacts": str(root / "a")}}
    with pytest.raises(GD.Refused):
        GD.guard_paths(cfg, tmp_path / "code", root / "records" / "inner" / "x", tmp_path)


def test_a_second_run_into_the_same_folder_is_refused(study, good):
    rc, lines, events = _run(study, _argv(study, good["out"]))
    assert rc == 2 and lines == ["DRYRUN_REFUSED Refused"] and not [p for k, p in events if k == "write"]


def test_a_wrong_freeze_pin_is_refused_before_any_model(study):
    rc, lines, _ = _run(study, _argv(study, _out(study), "--expect-freeze-sha256", "0" * 64))
    assert rc == 2 and lines == ["DRYRUN_REFUSED SealStop"]


def test_a_slurm_restart_is_refused(study, monkeypatch):
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    rc, lines, _ = _run(study, _argv(study, _out(study)))
    assert rc == 2 and lines == ["DRYRUN_REFUSED Refused"]


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU refusal")
def test_the_cpu_is_refused_without_allow_cpu(study):
    argv = [a for a in _argv(study, _out(study)) if a != "--allow-cpu"]
    rc, lines, _ = _run(study, argv)
    assert rc == 2 and lines == ["DRYRUN_REFUSED Refused"]


def test_the_script_is_not_frozen_code():
    assert "isic/scripts/gradcam_dry_run.py" not in VP.FROZEN_CODE_FILES
    assert not any("gradcam_dry_run" in f for f in VP.FROZEN_CODE_FILES)
