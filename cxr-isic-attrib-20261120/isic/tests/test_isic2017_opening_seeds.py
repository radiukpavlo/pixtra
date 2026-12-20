"""PI FINAL 20261119-1642 (B) opening change: the seed 2-3 full-train models are evaluated as SENSITIVITY inside the
single validation pass and the single test opening, and the seed 1 outputs are BYTE-IDENTICAL with and without that
part (condition 1; integrator 20261119-144330Z requirement 2).

One synthetic study (no ISIC data; the real fit step on the CPU with a tiny stand-in network; synthetic validation and
test splits made by ``inc3_study``): the 24 seed 1 fits, the six seed 2 fits of two cells (``rn50_gap``, a GAP cell,
and ``cnxt_grid``, a grid cell), no seed 3 fit, the train analyses and the validation cache. Its folder is copied, the
validation pass and the test opening run end to end WITHOUT the seed 2-3 part (``sensitivity_freeze``,
``verify_sensitivity_freeze`` and ``sensitivity_test`` replaced by no-ops), the folder is restored from the copy, and
both openings run again WITH it. Every clock the openings read is fixed, so the records are comparable. Every seed 1
output (frozen payloads, freeze receipt, figure record copy, both results files, both STARTED records, the test cache
receipt) must be byte-identical between the two runs; the sensitivity outputs exist only in the second. With
``ISIC_BYTE_IDENTITY_OUT=<folder>`` the comparison manifest and the compared files of both runs are copied there as
evidence. Exploratory, not pre-registered."""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import shutil
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC.parent / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts"), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit as FIT
import inc3_study as ST
import pytest
import test_opening as TO
import torch
import validation_pass as VP
from isic2017 import analysis as AN
from isic2017 import cache as C
from isic2017 import common as CM
from isic2017 import infer as INF
from isic2017 import sealing as SE
from isic2017 import train as T

N_TRAIN, N_VAL, N_TEST = 40, 12, 12
SEED2_CELLS = ("rn50_gap", "cnxt_grid")
FIXED_UTC = "2026-11-20T00:00:00Z"
CPU = torch.device("cpu")
FROZEN_FILES = ("decision_record.json", "transition.npz", "rulebook.json", "rule_anchors.npz")


def seed1_outputs() -> list[str]:
    """Every seed 1 output of the two openings, relative to the study folder."""
    out = [f"artifacts/frozen/{c}/{f}" for c in T.CELL_IDS for f in FROZEN_FILES]
    out += ["artifacts/frozen/FREEZE_RECEIPT.json", f"artifacts/frozen/{VP.FIGURE_RECORD}",
            f"results/validation_pass/{VP.RESULTS}", f"results/test_opening/{TO.RESULTS}",
            "artifacts/sealing/VALIDATION_PASS_STARTED.json", "artifacts/sealing/TEST_OPENING_STARTED.json",
            f"cache/{C.receipt_name('test')}"]
    return out


def sensitivity_outputs() -> list[str]:
    out = [f"artifacts/frozen/sensitivity/seed2/{c}/{f}" for c in SEED2_CELLS for f in FROZEN_FILES]
    return out + [f"artifacts/frozen/sensitivity/{VP.SENSITIVITY_FREEZE}",
                  f"results/validation_pass/{VP.SENSITIVITY_RESULTS}", f"results/test_opening/{TO.SENSITIVITY_RESULTS}"]


def _open(s: dict, with_seeds: bool, inject=None) -> tuple[dict[str, bytes], dict[str, BaseException]]:
    """Both openings, end to end, with every opening clock fixed; ``with_seeds`` False replaces the seed 2-3 part by
    no-ops; ``inject(mp)`` may patch a failure into the seed 2-3 part. The test opening runs only after a completed
    validation pass. Returns (the bytes of every seed 1 and sensitivity output that exists, the error of each opening
    that raised)."""
    mp = pytest.MonkeyPatch()
    for mod in (SE, C, FIT):
        mp.setattr(mod, "now_utc", lambda: FIXED_UTC)
    if not with_seeds:
        mp.setattr(VP, "sensitivity_freeze", lambda *a, **k: {})
        mp.setattr(VP, "verify_sensitivity_freeze", lambda *a, **k: None)
        mp.setattr(TO, "sensitivity_test", lambda *a, **k: {})
    if inject is not None:
        inject(mp)
    errors: dict[str, BaseException] = {}
    args = ["--config", str(s["cfg_path"]), "--run-config", str(s["run_path"]), "--allow-cpu", "--fit-device", "cpu"]
    try:
        try:
            if VP.main([*args, "--code-commit", "abc", "--figure-record", str(s["figure_record"])]) != 0:
                raise RuntimeError("the validation pass returned non-zero")
        except Exception as exc:  # noqa: BLE001 - recorded for the test's assertions
            errors["validation"] = exc
        if not errors:
            try:
                if TO.main(args) != 0:
                    raise RuntimeError("the test opening returned non-zero")
            except Exception as exc:  # noqa: BLE001
                errors["test"] = exc
    finally:
        mp.undo()
    tmp = s["tmp"]
    got = {f: (tmp / f).read_bytes() for f in [*seed1_outputs(), *sensitivity_outputs()] if (tmp / f).is_file()}
    return got, errors


def _vp_freeze_cells(s: dict) -> dict:
    """The per-seed entries of the sensitivity freeze of the current study folder."""
    return json.loads((s["tmp"] / "artifacts" / "frozen" / "sensitivity" / VP.SENSITIVITY_FREEZE).read_text())[
        "per_seed"]


def _completed(s: dict, name: str) -> bool:
    return SE.records(FIT.load_all(str(s["cfg_path"]), str(s["run_path"])), name)[1].is_file()


def _started(s: dict, name: str) -> bool:
    return SE.records(FIT.load_all(str(s["cfg_path"]), str(s["run_path"])), name)[0].is_file()


def _release_files() -> None:
    """Windows keeps open files undeletable: close every logging FileHandler (it reopens on its next record) and
    collect unreachable memory maps, so the study folder can be restored."""
    loggers = [logging.getLogger(), *(lg for lg in logging.Logger.manager.loggerDict.values()
                                      if isinstance(lg, logging.Logger))]
    for lg in loggers:
        for h in lg.handlers:
            if isinstance(h, logging.FileHandler):
                h.close()
    gc.collect()


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    s = ST.make_study(tmp_path_factory.mktemp("o1642"), N_TRAIN, N_VAL, N_TEST)
    ST.run_seed_fits(s, 2, cells=SEED2_CELLS)                  # seed 2: two cells complete; seed 3: not run
    ST.analyse(s)
    cfg = FIT.load_all(str(s["cfg_path"]), str(s["run_path"]))
    tmp = s["tmp"]
    adm = C.check_partition("validation", tmp / "artifacts", lambda: FIT.verify_study_complete(cfg, CPU))
    C.build_cache(CM.load_config(s["cfg_path"]), "validation", C.split_inputs(tmp / "extracted", "validation"),
                  tmp / "cache", 1, tmp / "artifacts", {"x": "y"}, admission=adm)
    snap = tmp.parent / f"{tmp.name}_before_openings"
    shutil.copytree(tmp, snap)

    def restore():                                              # the same study, before any opening
        _release_files()
        shutil.rmtree(tmp)
        shutil.copytree(snap, tmp)

    # 1. without the seed 2-3 part
    without, err = _open(s, with_seeds=False)
    assert err == {}
    # 2. with it, and a NON-INTEGRITY failure injected (L1): seed 2 rn50_gap non-finite at validation, seed 2
    #    cnxt_grid CUDA out of memory at test; both openings must reach COMPLETED
    restore()

    def failures(mp):
        real = INF.full_model_inference

        def fake(cfg_, cell, ckpt, npy, n, dev, maps, *a, **k):
            if cell == "rn50_gap" and not maps:
                raise INF.NonFiniteOutput("synthetic non-finite logits")
            if cell == "cnxt_grid" and maps:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (synthetic)")
            return real(cfg_, cell, ckpt, npy, n, dev, maps, *a, **k)
        mp.setattr(INF, "full_model_inference", fake)
    failed, err = _open(s, with_seeds=True, inject=failures)
    assert err == {}
    failed_state = {"vp_cells": _vp_freeze_cells(s), "vp_completed": _completed(s, SE.VALIDATION_PASS),
                    "to_completed": _completed(s, SE.TEST_OPENING),
                    "test": json.loads(failed[f"results/test_opening/{TO.SENSITIVITY_RESULTS}"]),
                    "validation": json.loads(failed[f"results/validation_pass/{VP.SENSITIVITY_RESULTS}"])}
    # 3. an integrity error inside the validation seed part still stops (STARTED without COMPLETED)
    restore()

    def vp_integrity(mp):
        def boom(*a, **k):
            raise AN.DecisionRecordError("synthetic: decision_record.json differs from its bound SHA-256")
        mp.setattr(VP, "freeze_seed_cell", boom)
    _, err_vp = _open(s, with_seeds=True, inject=vp_integrity)
    stop_vp = {"errors": err_vp, "started": _started(s, SE.VALIDATION_PASS),
               "completed": _completed(s, SE.VALIDATION_PASS),
               "seed1_receipt": (tmp / "artifacts" / "frozen" / "FREEZE_RECEIPT.json").is_file()}
    # 4. an integrity error inside the test seed part still stops
    restore()

    def to_integrity(mp):
        def boom(*a, **k):
            raise SE.SealStop("synthetic: the rulebook differs from the sensitivity-frozen one")
        mp.setattr(TO, "seed_context", boom)
    _, err_to = _open(s, with_seeds=True, inject=to_integrity)
    stop_to = {"errors": err_to, "vp_completed": _completed(s, SE.VALIDATION_PASS),
               "started": _started(s, SE.TEST_OPENING), "completed": _completed(s, SE.TEST_OPENING)}
    # 5. with the seed 2-3 part (the state the remaining tests read)
    restore()
    with_, err = _open(s, with_seeds=True)
    assert err == {}
    manifest = {f: {"without": hashlib.sha256(without[f]).hexdigest() if f in without else None,
                    "with": hashlib.sha256(with_[f]).hexdigest() if f in with_ else None,
                    "with_seed_failures": hashlib.sha256(failed[f]).hexdigest() if f in failed else None}
                for f in [*seed1_outputs(), *sensitivity_outputs()]}
    for v in manifest.values():
        v["equal"] = v["without"] == v["with"]
        v["equal_with_seed_failures"] = v["without"] == v["with_seed_failures"]
    s.update(cfg_full=cfg, without=without, with_=with_, failed=failed, failed_state=failed_state, stop_vp=stop_vp,
             stop_to=stop_to, manifest=manifest)
    out = os.environ.get("ISIC_BYTE_IDENTITY_OUT")
    if out:                                                     # evidence for the review (synthetic data only)
        dest = Path(out)
        for tag, run in (("without_seeds_2_3", without), ("with_seeds_2_3", with_),
                         ("with_seed_failures_l1", failed)):
            for f, data in run.items():
                p = dest / tag / f
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
        (dest / "byte_identity_manifest.json").write_text(json.dumps(
            {"fixed_utc": FIXED_UTC, "seed1_outputs": seed1_outputs(), "sensitivity_outputs": sensitivity_outputs(),
             "files": manifest,
             "seed1_all_equal": all(manifest[f]["equal"] for f in seed1_outputs()),
             "seed1_all_equal_with_seed_failures": all(manifest[f]["equal_with_seed_failures"]
                                                        for f in seed1_outputs()),
             "integrity_stop_validation": {k: (type(v).__name__ if k == "errors" else v) for k, v in
                                           {**stop_vp, "errors": next(iter(err_vp.values()), None)}.items()},
             "integrity_stop_test": {k: (type(v).__name__ if k == "errors" else v) for k, v in
                                     {**stop_to, "errors": next(iter(err_to.values()), None)}.items()}},
            indent=1, sort_keys=True)
            + "\n", encoding="ascii", newline="\n")
    yield s
    mp.undo()


def test_seed_1_outputs_are_byte_identical_with_and_without_the_seed_2_3_part(runs):
    """Condition 1 of PI FINAL 20261119-1642: no seed 1 computation changes; every seed 1 output byte-identical."""
    differ = [f for f in seed1_outputs() if runs["without"][f] != runs["with_"][f]]
    assert differ == []
    assert len(seed1_outputs()) == 4 * 4 + 7
    assert all(f not in runs["without"] for f in sensitivity_outputs())        # the part really was absent
    assert all(f in runs["with_"] for f in sensitivity_outputs())


def test_seed_2_3_full_train_models_are_evaluated_as_sensitivity_and_not_run_fits_reported(runs):
    """B: the seed 2 full-train models of the two fitted cells are frozen with their own validation temperatures and
    thresholds and estimated on test (classification and calibration, localisation, rules); every other seed 2-3
    full fit is reported as not run, and both openings complete."""
    tmp = runs["tmp"]
    val = json.loads((tmp / "results" / "validation_pass" / VP.SENSITIVITY_RESULTS).read_text())
    assert val["class"] == VP.SENSITIVITY_CLASS and val["primary_seed"] == 1
    for cell in T.CELL_IDS:
        v2, v3 = val["seeds"]["seed2"]["cells"][cell], val["seeds"]["seed3"]["cells"][cell]
        assert v3 == {"status": "not_run", "evaluated": False}
        if cell in SEED2_CELLS:
            assert v2["status"] == "evaluated" and set(v2["variants"]) == set(INF.FULL_VARIANTS)
            assert set(v2["validation_agreement"]) == {"full_split", "clean_subset"}
        else:
            assert v2 == {"status": "not_run", "evaluated": False}
    assert val["seeds"]["seed2"]["seed_status"] == "partial" and val["seeds"]["seed3"]["seed_status"] == "not_run"
    test = json.loads((tmp / "results" / "test_opening" / TO.SENSITIVITY_RESULTS).read_text())
    assert test["class"] == VP.SENSITIVITY_CLASS
    for subset in TO.SUBSETS:
        cells = test["results"][subset]["seeds"]["seed2"]["cells"]
        for cell in SEED2_CELLS:
            c = cells[cell]
            assert c["status"] == "evaluated" and set(c["classification"]) == set(INF.FULL_VARIANTS)
            assert ("grid" in c["localisation"]) == cell.endswith("_grid")
            assert "randomisation_gradcam" in c["localisation"] and set(c["rules"]["baselines"]) == set(TO.BASELINES)
        assert cells["cnxt_gap"] == {"status": "not_run", "evaluated": False}
        assert all(v == {"status": "not_run", "evaluated": False}
                   for v in test["results"][subset]["seeds"]["seed3"]["cells"].values())
    cfg = runs["cfg_full"]
    vp_done = json.loads(SE.records(cfg, SE.VALIDATION_PASS)[1].read_text())
    to_done = json.loads(SE.records(cfg, SE.TEST_OPENING)[1].read_text())
    freeze = tmp / "artifacts" / "frozen" / "sensitivity" / VP.SENSITIVITY_FREEZE
    assert vp_done["sensitivity_freeze_sha256"] == to_done["sensitivity_freeze_sha256"] == CM.file_sha256(freeze)
    assert to_done["sensitivity_results_sha256"] == CM.file_sha256(
        tmp / "results" / "test_opening" / TO.SENSITIVITY_RESULTS)
    body = json.loads(freeze.read_text())
    seed1 = json.loads((tmp / "artifacts" / "frozen" / "FREEZE_RECEIPT.json").read_text())
    assert body["freeze_receipt_sha256"] == vp_done["freeze_receipt_sha256"]
    assert not any("sensitivity" in f for f in seed1["bound_files"])           # the seed 1 receipt never binds it
    # each seed 2 model has its own calibration (its own decision record, never seed 1's)
    for cell in SEED2_CELLS:
        e = body["per_seed"]["seed2"][cell]
        assert e["decision_record_sha256"] != seed1["per_cell"][cell]["decision_record_sha256"]
        assert e["ckpt_sha256"]["full"] != seed1["per_cell"][cell]["ckpt_sha256"]["full"]


def test_the_sensitivity_freeze_is_verified_before_the_test_opening(runs):
    """The test admission refuses a sensitivity freeze that is not the completed one or whose bound file changed."""
    cfg = runs["cfg_full"]
    vp_done = json.loads(SE.records(cfg, SE.VALIDATION_PASS)[1].read_text())
    ok = VP.verify_sensitivity_freeze(cfg, vp_done["freeze_receipt_sha256"])
    assert ok["sha256"] == vp_done["sensitivity_freeze_sha256"]
    with pytest.raises(SE.SealStop, match="names another freeze receipt"):
        VP.verify_sensitivity_freeze(cfg, "0" * 64)
    f = runs["tmp"] / "artifacts" / "frozen" / "sensitivity" / "seed2" / "rn50_gap" / "rulebook.json"
    raw = f.read_bytes()
    try:
        f.write_bytes(raw + b" ")
        with pytest.raises(SE.SealStop, match="sensitivity-frozen file differs"):
            VP.verify_sensitivity_freeze(cfg, vp_done["freeze_receipt_sha256"])
    finally:
        f.write_bytes(raw)


# ------------------------------------------------------------------------------------------------ ruling L1
def test_l1_a_non_integrity_seed_failure_is_recorded_and_both_openings_complete(runs):
    """Integrator 20261119-233710Z ruling L1: a seed 2-3 non-integrity failure (non-finite output at validation, CUDA
    out of memory at test) is recorded as evaluation_failed with its class name only, the other seed model is still
    evaluated, both openings reach COMPLETED, and every seed 1 output stays byte-identical to the run without the
    seed 2-3 part."""
    f = runs["failed_state"]
    assert f["vp_completed"] and f["to_completed"]
    nf = {"status": "evaluation_failed", "evaluated": False, "error_class": "NonFiniteOutput"}
    oom = {"status": "evaluation_failed", "evaluated": False, "error_class": "OutOfMemoryError"}
    assert f["vp_cells"]["seed2"]["rn50_gap"] == nf and f["validation"]["seeds"]["seed2"]["cells"]["rn50_gap"] == nf
    assert f["vp_cells"]["seed2"]["cnxt_grid"]["status"] == "evaluated"
    for subset in TO.SUBSETS:
        cells = f["test"]["results"][subset]["seeds"]["seed2"]["cells"]
        assert cells["rn50_gap"] == nf and cells["cnxt_grid"] == oom
    assert "synthetic" not in json.dumps(f["test"]) + json.dumps(f["validation"])   # class name only, no message
    differ = [p for p in seed1_outputs() if runs["failed"][p] != runs["without"][p]]
    assert differ == []


def test_l1_integrity_errors_inside_the_seed_part_still_stop(runs):
    """L1: an integrity error (a decision-record hash mismatch at validation, a SealStop at test) is never recorded
    as a seed failure: the opening stops with STARTED and without COMPLETED, as before."""
    v = runs["stop_vp"]
    assert isinstance(v["errors"].get("validation"), AN.DecisionRecordError) and "test" not in v["errors"]
    assert v["started"] and not v["completed"] and v["seed1_receipt"]
    t = runs["stop_to"]
    assert isinstance(t["errors"].get("test"), SE.SealStop) and "validation" not in t["errors"]
    assert t["vp_completed"] and t["started"] and not t["completed"]


@pytest.mark.parametrize(("exc", "name"), [
    (INF.NonFiniteOutput("x"), "NonFiniteOutput"),
    (torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"), "OutOfMemoryError"),
    (RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"), "RuntimeError"),
    (RuntimeError("[enforce fail at alloc_cpu.cpp:83] DefaultCPUAllocator: can't allocate memory"), "RuntimeError"),
    (RuntimeError("misshaped logits"), None),
    (SE.SealStop("out of memory"), None),
    (AN.DecisionRecordError("differs from its bound SHA-256"), None),
    (AN.AnalysisStop("the calibration set lacks a class"), None),
    (ValueError("out of memory"), None),
    (OSError("missing frozen file"), None),
])
def test_l1_exactly_these_errors_are_recorded_as_seed_failures(exc, name):
    assert VP.seed_failure(exc) == name
    if name:
        assert VP.failed_entry(name) == {"status": "evaluation_failed", "evaluated": False, "error_class": name}
