#!/usr/bin/env python3
"""Grad-CAM dry run of the 12 full-train models on TRAIN images, before the single TEST opening (PI FINAL
20261120-1439; Claude main's admission map 20261120-123630Z risk 3). NOT part of the frozen code: a stand-alone
script, hash-pinned and run from its own ``records/`` folder on MeluXina with the frozen code folder
(``code/<commit>``) on ``sys.path``; nothing is written into that folder.

What it runs (the EXACT production calls of ``steps/test_opening.py`` at 554392175b00, l.375 and l.443):

* the four seed 1 cells: ``infer.cell_inference(cfg, cell, npy, n, dev, maps=True, rand_rows=rows)`` (the full-train
  model with Grad-CAM, grid contributions and the randomisation control, plus the five fold models' logits);
* every seed 2-3 full-train model the sensitivity freeze evaluated: ``infer.full_model_inference(cfg, cell,
  Path(entry["ckpt_file"]), npy, n, dev, maps=True, rand_rows=rows)``;
* the same model factory (``train.build_isic_cell``, which hash-checks the ImageNet weight file) and the same
  checkpoint loading (inside those two functions), and afterwards the production comparison of the returned
  checkpoint hashes with the frozen ones.

On what: the first ``--n-images`` rows (default 17: one partial Grad-CAM batch of 16 plus one row, one partial
evaluation batch) of the admitted TRAIN canvas cache (``cache.verify_cache(cache, "train")`` first). Those rows are
copied into a temporary ``.npy`` OUTSIDE the study root (``--tmp-base``, default the node's temporary folder),
because the two functions infer every row of the array they are given; the temporary folder is removed at the end.
The randomisation rows are all of those rows: no label is read (the TEST opening uses its melanoma positives; the
randomisation code path does not depend on which rows are given).

Before any inference (read-only): the VALIDATION_PASS_COMPLETED record binds the freeze receipt and the sensitivity
freeze; both pass their own body hash and schema, name the current config, and (``--expect-*``) equal the pinned
SHA-256; the frozen code files equal the freeze receipt's code hashes; each model's checkpoint file(s) re-hash equal
to the freeze entry and to the receipt's bound-file hash. No other frozen file, no validation and no test file is
read; no ZIP, extracted folder or raw archive is touched.

Writes: only ``<out-dir>/DRYRUN_RESULT.json`` (exclusive; words, counts and SHA-256 only) and the temporary copy.
``--out-dir`` must exist under ``<root>/records/`` and outside the code folder and every study folder (artifacts,
cache, ckpt, results, extracted, raw, weights); ``--tmp-base`` must be outside the study root, the study folders and
the code folder. A refused path, a non-CUDA device without ``--allow-cpu``, a Slurm restart, or a failed admission
exits 2 with ``DRYRUN_REFUSED`` and writes nothing.

Output, words only (no value, image, map, label or identifier): per model PASS, FAIL or SKIPPED (not evaluated in the
sensitivity freeze), the exception class name, the checkpoint comparisons, the grid-sum check outcome
(``train.attribution_maps`` raises RuntimeError when the grid contributions do not add up to the core logit; GAP
cells have no grid) and the finiteness of the logits, the Grad-CAM, the grid contributions and the randomisation maps.
The last line is ``DRYRUN_OK <n> of <expect> PASS`` (exit 0) or ``DRYRUN_FAIL ...`` (exit 1). A FAIL is a STOP to the
PI (FINAL 1439 item 7). Exploratory, not pre-registered.

    python -I -B gradcam_dry_run.py --code-dir <root>/code/<commit> --out-dir <root>/records/<folder> --expect 12
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True          # with -B: no __pycache__ anywhere, in particular not in the code folder

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import tempfile
import types
from pathlib import Path

SCHEMA = "isic2017.gradcam_dry_run/1"
RESULT = "DRYRUN_RESULT.json"
STUDY_DIRS = ("artifacts", "cache", "ckpt", "results", "extracted", "raw", "weights")
DEFAULT_N_IMAGES = 17


class Refused(Exception):
    """A guard or admission refusal: nothing is inferred and nothing is written."""


def now_utc() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def inside(path: Path, parent: Path) -> bool:
    p, q = path.resolve(), parent.resolve()
    return p == q or q in p.parents


def load_modules(code_dir: Path) -> types.SimpleNamespace:
    """The frozen code, imported from ``code_dir`` exactly as ``steps/test_opening.py`` puts it on ``sys.path``."""
    isic = code_dir / "isic"
    if not (isic / "steps" / "test_opening.py").is_file():
        raise Refused("the code folder has no isic/steps/test_opening.py")
    for p in (str(code_dir / "src"), str(isic), str(isic / "steps"), str(isic / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import fit as FIT
    import numpy as np
    import torch
    import validation_pass as VP
    from isic2017 import cache as C
    from isic2017 import common as CM
    from isic2017 import infer as INF
    from isic2017 import sealing as SE
    from isic2017 import train as T
    return types.SimpleNamespace(FIT=FIT, np=np, torch=torch, VP=VP, C=C, CM=CM, INF=INF, SE=SE, T=T)


def guard_paths(cfg: dict, code_dir: Path, out_dir: Path, tmp_base: Path) -> None:
    """FINAL 1439 item 3: the only writes are ``out_dir`` (under <root>/records/) and the temporary copy outside the
    study; anything else is refused before any read of a model or an image."""
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    records = p["root"] / "records"
    forbidden = [code_dir, *(p[k] for k in STUDY_DIRS if k in p)]
    if not out_dir.is_dir():
        raise Refused("the output folder does not exist")
    if not inside(out_dir, records) or out_dir.resolve() == records.resolve():
        raise Refused("the output folder is not a folder under <root>/records/")
    if any(inside(out_dir, f) for f in forbidden):
        raise Refused("the output folder is inside the code folder or a study folder")
    if (out_dir / RESULT).exists():
        raise Refused("the result file already exists (one dry run per folder)")
    if not tmp_base.is_dir():
        raise Refused("the temporary base folder does not exist")
    if any(inside(tmp_base, f) for f in (p["root"], *forbidden)):
        raise Refused("the temporary base folder is inside the study root, a study folder or the code folder")


def admit(M, cfg: dict, expect_freeze: str | None, expect_sensitivity: str | None) -> dict:
    """Read-only admission: the two freezes as bound by VALIDATION_PASS_COMPLETED, and the frozen code. Raises."""
    SE, VP = M.SE, M.VP
    _, completed = SE.records(cfg, SE.VALIDATION_PASS)
    if not completed.is_file():
        raise SE.SealStop("no VALIDATION_PASS_COMPLETED record")
    comp = json.loads(completed.read_bytes())
    fpath = SE.frozen_dir(cfg) / SE.FREEZE_NAME
    fraw = fpath.read_bytes()
    fsha = hashlib.sha256(fraw).hexdigest()
    if comp.get("freeze_receipt_sha256") != fsha or (expect_freeze and fsha != expect_freeze):
        raise SE.SealStop("the freeze receipt differs from the completed / pinned one")
    body = json.loads(fraw)
    if body.get("schema") != SE.FREEZE_SCHEMA or body.get("body_sha256") != SE.body_sha256(body):
        raise SE.SealStop("the freeze receipt fails its own hash")
    if body.get("config_sha256") != cfg["_config_sha256"]:
        raise SE.SealStop("the current config differs from the frozen config")
    files = list(VP.FROZEN_CODE_FILES)
    if sorted(body.get("code_sha256", {})) != sorted(files) or body["code_sha256"] != M.CM.code_sha256(files):
        raise SE.SealStop("the current code differs from the frozen code")
    spath = VP.sensitivity_dir(cfg) / VP.SENSITIVITY_FREEZE
    sraw = spath.read_bytes()
    ssha = hashlib.sha256(sraw).hexdigest()
    if comp.get("sensitivity_freeze_sha256") != ssha or (expect_sensitivity and ssha != expect_sensitivity):
        raise SE.SealStop("the sensitivity freeze differs from the completed / pinned one")
    sbody = json.loads(sraw)
    if sbody.get("schema") != VP.SENSITIVITY_SCHEMA or sbody.get("body_sha256") != SE.body_sha256(sbody):
        raise SE.SealStop("the sensitivity freeze fails its own hash")
    if sbody.get("freeze_receipt_sha256") != fsha or sbody.get("config_sha256") != cfg["_config_sha256"]:
        raise SE.SealStop("the sensitivity freeze names another freeze receipt or config")
    return {"body": body, "sbody": sbody, "freeze_sha256": fsha, "sensitivity_sha256": ssha}


def planned_models(M, adm: dict) -> list[dict]:
    """The four seed 1 cells, then every seed 2-3 cell of the sensitivity freeze (in its order)."""
    out = [{"seed": "seed1", "cell": c, "kind": "cell", "entry": adm["body"]["per_cell"][c]} for c in M.T.CELL_IDS]
    for seed_key, cells in adm["sbody"]["per_seed"].items():
        for cell, entry in cells.items():
            out.append({"seed": seed_key, "cell": cell, "kind": "full", "entry": entry})
    return out


def ckpt_before(M, cfg: dict, m: dict, bound: dict) -> bool:
    """Every checkpoint file the model's production call loads re-hashes equal to the freeze entry and to the
    receipt's bound-file hash (read-only)."""
    entry = m["entry"]
    if m["kind"] == "cell":
        pairs = [(M.INF.ckpt_file(cfg, m["cell"], fit), entry["ckpt_sha256"].get(fit))
                 for fit in ("full", *M.INF.FOLD_FITS)]
    else:
        pairs = [(Path(entry["ckpt_file"]), entry["ckpt_sha256"].get("full"))]
    for f, want in pairs:
        if not Path(f).is_file():
            return False
        got = sha256_file(Path(f))
        if got != want or bound.get(str(f)) != want:
            return False
    return True


def finite(M, a, shape) -> bool:
    return a is not None and tuple(a.shape) == tuple(shape) and bool(M.np.isfinite(a).all())


def check_outputs(M, inf: dict, cell: str, n: int, rows) -> dict:
    """Words: the finiteness (and shape) of every output of the Grad-CAM path; no value is kept."""
    np, heads = M.np, len(M.INF.AD.HEADS)
    grid_cell = cell.endswith("_grid")          # cnxt_grid, rn50_grid: grid bottleneck (train.IsicCell.is_grid)
    w = {"finite_logits": all(finite(M, v, (n, heads)) for v in inf["variants"].values()),
         "finite_gradcam": finite(M, inf["gradcam"], (n, 16, 16))}
    if grid_cell:
        w["finite_grid"] = finite(M, inf["grid"], (n, 4, 4))
    else:
        w["finite_grid"] = "not_applicable" if inf["grid"] is None else False
    rnd = inf["randomisation"]
    ok = rnd is not None and np.array_equal(rnd["rows"], np.sort(rows))
    if ok:
        k = len(rows)
        for v in M.INF.RAND_VARIANTS:
            ok = ok and finite(M, rnd["gradcam"][v], (k, 16, 16))
            ok = ok and (finite(M, rnd["grid"][v], (k, 4, 4)) if grid_cell else rnd["grid"] is None)
    w["finite_randomisation"] = ok
    w["gridsum_check"] = "passed" if grid_cell else "not_applicable"
    return w


def run_model(M, cfg: dict, m: dict, bound: dict, npy: Path, n: int, rows, dev) -> dict:
    """One model through its production call. Every exception is reported by its class name only."""
    rec = {"seed": m["seed"], "cell": m["cell"], "verdict": "FAIL", "error": "none", "ckpt_before": "not_checked",
           "ckpt_inference": "not_checked", "gridsum_check": "not_reached", "finite_logits": "not_reached",
           "finite_gradcam": "not_reached", "finite_grid": "not_reached", "finite_randomisation": "not_reached"}
    if m["kind"] == "full" and m["entry"].get("status") != "evaluated":
        rec.update(verdict="SKIPPED", error="none", status=str(m["entry"].get("status")))
        return rec
    try:
        if not ckpt_before(M, cfg, m, bound):
            rec["ckpt_before"] = "differs"
            raise M.SE.SealStop("a checkpoint differs from the freeze before inference")
        rec["ckpt_before"] = "equal"
        if m["kind"] == "cell":                                   # test_opening.py l.375
            inf = M.INF.cell_inference(cfg, m["cell"], npy, n, dev, maps=True, rand_rows=rows)
        else:                                                     # test_opening.py l.443
            inf = M.INF.full_model_inference(cfg, m["cell"], Path(m["entry"]["ckpt_file"]), npy, n, dev,
                                             maps=True, rand_rows=rows)
        rec["ckpt_inference"] = "equal" if inf["ckpt_sha256"] == m["entry"]["ckpt_sha256"] else "differs"
        words = check_outputs(M, inf, m["cell"], n, rows)
        rec.update({k: (v if isinstance(v, str) else ("yes" if v else "no")) for k, v in words.items()})
        good = rec["ckpt_inference"] == "equal" and all(
            rec[k] in ("yes", "not_applicable") for k in ("finite_logits", "finite_gradcam", "finite_grid",
                                                          "finite_randomisation"))
        rec["verdict"] = "PASS" if good else "FAIL"
        del inf
    except Exception as exc:  # noqa: BLE001 - the class name is the report (FINAL 1439 item 5)
        rec["error"] = type(exc).__name__
        rec["verdict"] = "FAIL"
    finally:
        M.INF.release_memory()
    return rec


def line(rec: dict) -> str:
    keys = ("error", "ckpt_before", "ckpt_inference", "gridsum_check", "finite_logits", "finite_gradcam",
            "finite_grid", "finite_randomisation")
    extra = f" status={rec['status']}" if "status" in rec else ""
    return (f"MODEL {rec['seed']} {rec['cell']} {rec['verdict']}" + extra + "".join(f" {k}={rec[k]}" for k in keys))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--code-dir", required=True, help="the frozen code folder, <root>/code/<commit>")
    ap.add_argument("--config", default=None, help="default <code-dir>/isic/configs/isic2017.yaml")
    ap.add_argument("--run-config", default=None, help="default <code-dir>/isic/configs/isic2017_run.yaml")
    ap.add_argument("--out-dir", required=True, help="an existing folder under <root>/records/")
    ap.add_argument("--tmp-base", default=None, help="outside the study root (default: the system temporary folder)")
    ap.add_argument("--n-images", type=int, default=DEFAULT_N_IMAGES)
    ap.add_argument("--expect", type=int, required=True, help="the number of models that must PASS (12 on MeluXina)")
    ap.add_argument("--expect-freeze-sha256", default=None)
    ap.add_argument("--expect-sensitivity-sha256", default=None)
    ap.add_argument("--allow-cpu", action="store_true", help="synthetic CPU tests only")
    a = ap.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    code_dir = Path(a.code_dir)
    out_dir, tmp_base = Path(a.out_dir), Path(a.tmp_base or tempfile.gettempdir())
    started = now_utc()
    try:
        if os.environ.get("SLURM_RESTART_COUNT", "0") not in ("", "0"):
            raise Refused("a Slurm restart: the dry run never runs twice in one job")
        if a.n_images < 1:
            raise Refused("--n-images must be at least 1")
        M = load_modules(code_dir)
        cfg = M.FIT.load_all(a.config or str(code_dir / "isic/configs/isic2017.yaml"),
                             a.run_config or str(code_dir / "isic/configs/isic2017_run.yaml"))
        guard_paths(cfg, code_dir, out_dir, tmp_base)
        dev = M.torch.device("cuda" if M.torch.cuda.is_available() else "cpu")
        if dev.type != "cuda" and not a.allow_cpu:
            raise Refused("the dry run runs on the GPU (--allow-cpu: synthetic tests only)")
        M.torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
        M.T.set_determinism(int(cfg["classifier"]["seed"]))
        adm = admit(M, cfg, a.expect_freeze_sha256, a.expect_sensitivity_sha256)
        cache = Path(cfg["paths"]["cache"])
        train_ident = M.C.verify_cache(cache, "train")
        canvas = M.np.load(cache / "train_canvas_512.npy", mmap_mode="r")
        if canvas.shape[0] < a.n_images:
            raise Refused("the train cache has fewer rows than --n-images")
    except Exception as exc:  # noqa: BLE001 - class name only; nothing was written
        print(f"DRYRUN_REFUSED {type(exc).__name__}")
        return 2
    print(f"ADMITTED freeze={adm['freeze_sha256']} sensitivity={adm['sensitivity_sha256']} "
          f"train_cache_receipt={train_ident['receipt_sha256']} device={dev.type} n_images={a.n_images}")
    n = int(a.n_images)
    rows = M.np.arange(n)
    bound = {**adm["body"].get("bound_files", {}), **adm["sbody"].get("bound_files", {})}
    tmpd = Path(tempfile.mkdtemp(prefix="isic_gradcam_dryrun_", dir=str(tmp_base)))
    recs = []
    try:
        npy = tmpd / "train_rows.npy"
        M.np.save(npy, M.np.ascontiguousarray(canvas[:n]))
        del canvas
        for m in planned_models(M, adm):
            rec = run_model(M, cfg, m, bound, npy, n, rows, dev)
            recs.append(rec)
            print(line(rec), flush=True)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
    removed = not tmpd.exists()
    n_pass = sum(r["verdict"] == "PASS" for r in recs)
    n_fail = sum(r["verdict"] == "FAIL" for r in recs)
    n_skip = sum(r["verdict"] == "SKIPPED" for r in recs)
    ok = n_fail == 0 and n_pass == a.expect and removed
    verdict = "DRYRUN_OK" if ok else "DRYRUN_FAIL"
    result = {"schema": SCHEMA, "started_utc": started, "ended_utc": now_utc(), "verdict": verdict,
              "n_pass": n_pass, "n_fail": n_fail, "n_skipped": n_skip, "expect": a.expect, "n_images": n,
              "rows": "the first n_images rows of the admitted train canvas cache; randomisation on all of them "
                      "(no label read)", "device": dev.type, "temporary_copy_removed": removed,
              "freeze_receipt_sha256": adm["freeze_sha256"], "sensitivity_freeze_sha256": adm["sensitivity_sha256"],
              "train_cache_receipt_sha256": train_ident["receipt_sha256"], "models": recs,
              "label": "dry run on train images; words only; exploratory, not pre-registered"}
    with open(out_dir / RESULT, "x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(f"TEMP_REMOVED {'yes' if removed else 'no'}")
    print(f"{verdict} {n_pass} of {a.expect} PASS fail={n_fail} skipped={n_skip}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
