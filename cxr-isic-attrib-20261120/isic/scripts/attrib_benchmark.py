#!/usr/bin/env python3
"""ISIC attribution benchmark (PI FINAL 20261120-1655 items 5-7, 30; NEW LANE 2 plan 20261120-150812Z, accepted for
code by the integrator's 20261120-153500Z with Q1-Q7 answered). NOT part of the frozen code: a stand-alone script,
hash-pinned and run from its own ``records/`` folder on MeluXina with the frozen code folder (``code/<commit>``) on
``sys.path``; nothing is written into that folder. Its admission, write-guard and words-only patterns are those of
the reviewed ``gradcam_dry_run.py`` (6092a249), copied here because the frozen code folder does not hold that script.

What it computes: for each of the 4 seed-1 cells and each outer fold k, the fold-k model scores the TRAIN images held
out in fold k (``role_f<k> == "heldout"``; every train image is held out in exactly one fold), so every image is scored
out of fold once per cell. Per image, through ``attrib_methods`` (loaded by file path, ``--methods-file``, sha256
pinned): the six methods of item 5 for the melanoma head (exact grid or exact CAM, Grad-CAM, Grad-CAM++, Integrated
Gradients, 4 x 4 occlusion), their 4 x 4 maps, and the deletion and insertion curves (plus a random order). Per cell:
lesion and pattern-region mass share and pointing at 4 x 4 (``analysis.regions`` / ``mass_share`` / ``pointing``),
deletion and insertion AUC, and the paired differences against ``exact``; group-weighted means with the A.3 group
bootstrap intervals (``analysis.bootstrap``, A8 weights), no multiplicity adjustment. Seed 1 only (integrator Q2).

Reads (read only): VALIDATION_PASS_COMPLETED and the two freezes (admission); the TRAIN cache (verified first); the 20
seed-1 fold checkpoints (each re-hashed equal to the freeze entry and the receipt's bound-file hash before loading);
and, for the reproduction check, each fold's stored ``gradcam_heldout.npy``, ``gradcam_rows.npy`` and (grid cells)
``grid_contrib_heldout.npy``. No validation or test file, ZIP, extracted folder or raw archive is opened.

Reproduction check (words): the recomputed Grad-CAM and grid contributions of the held-out rows equal the fit's
stored maps (``np.allclose`` with rtol 1e-3, atol 1e-4 x max(1, max |stored|)); otherwise the cell FAILs before any
aggregate is written.

Writes, all create-only, only under ``--out-dir`` (an existing folder under ``<root>/records/``, outside the code folder
and every study folder): ``attribution/cells/<cell>.json`` (one per child; aggregates only), then
``attribution/ATTRIBUTION_BENCHMARK.json``, ``attribution/ATTRIBUTION_RECEIPT.json`` and ``ATTRIB_RESULT.json`` (words,
counts and SHA-256). No per-image array is written anywhere (in memory only).

Modes: ``--pack`` (the job's process) admits, then starts one child per cell, each with one GPU
(``CUDA_VISIBLE_DEVICES`` = the i-th entry of the job's list), waits for all and merges; ``--cell <cell>`` is one child.
A refused path, a non-CUDA device without ``--allow-cpu``, a Slurm restart or a failed admission exits 2 with
``ATTRIB_REFUSED <Class>`` and writes nothing. The last line is ``ATTRIB_OK <n> of <expect> PASS fail=0`` (exit 0) or
``ATTRIB_FAIL ...`` (exit 1: a STOP to the PI, no retry). Words only: no value, image, map, label or identifier is
printed. Exploratory, post hoc.

    python -I -B attrib_benchmark.py --pack --code-dir <root>/code/<commit> --out-dir <root>/records/<folder> \
        --methods-file <root>/records/<folder>/attrib_methods.py --expect 4 --amendment-row <ref> --plan <ref>
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True          # with -B: no __pycache__ anywhere, in particular not in the code folder

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import types
from pathlib import Path

SCHEMA = "isic2017.attrib_benchmark/1"
CELL_SCHEMA = "isic2017.attrib_benchmark_cell/1"
RECEIPT_SCHEMA = "isic2017.attrib_benchmark_receipt/1"
RESULT = "ATTRIB_RESULT.json"
SUBDIR = "attribution"
CELLS_DIR = "cells"
BENCHMARK = "ATTRIBUTION_BENCHMARK.json"
RECEIPT = "ATTRIBUTION_RECEIPT.json"
STUDY_DIRS = ("artifacts", "cache", "ckpt", "results", "extracted", "raw", "weights")
HEAD = 0                                 # melanoma, the audited core head
REPRO_RTOL, REPRO_ATOL = 1e-3, 1e-4
DEFAULT_IG_BATCH = 8


class Refused(Exception):
    """A guard or admission refusal: nothing is inferred and nothing is written."""


class CheckFailed(RuntimeError):
    """A reproduction, partition or output check failed (a FAIL of the cell, words only)."""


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
    import pandas as pd
    import torch
    import validation_pass as VP
    from isic2017 import adapter as AD
    from isic2017 import analysis as AN
    from isic2017 import cache as C
    from isic2017 import common as CM
    from isic2017 import infer as INF
    from isic2017 import sealing as SE
    from isic2017 import train as T
    return types.SimpleNamespace(FIT=FIT, np=np, pd=pd, torch=torch, VP=VP, AD=AD, AN=AN, C=C, CM=CM, INF=INF, SE=SE,
                                 T=T)


def load_methods(path: Path, expect: str | None):
    """``attrib_methods`` by file path (it is not in the frozen code folder); its sha256 must equal ``expect``."""
    if not path.is_file():
        raise Refused("the methods file does not exist")
    sha = sha256_file(path)
    if expect and sha != expect:
        raise Refused("the methods file differs from the pinned sha256")
    spec = importlib.util.spec_from_file_location("attrib_methods", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, sha


def guard_paths(cfg: dict, code_dir: Path, out_dir: Path) -> None:
    """The only writes are under ``out_dir`` (under <root>/records/, outside the code folder and the study folders)."""
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    records = p["root"] / "records"
    forbidden = [code_dir, *(p[k] for k in STUDY_DIRS if k in p)]
    if not out_dir.is_dir():
        raise Refused("the output folder does not exist")
    if not inside(out_dir, records) or out_dir.resolve() == records.resolve():
        raise Refused("the output folder is not a folder under <root>/records/")
    if any(inside(out_dir, f) for f in forbidden):
        raise Refused("the output folder is inside the code folder or a study folder")
    if (out_dir / RESULT).exists() or (out_dir / SUBDIR / BENCHMARK).exists():
        raise Refused("a result already exists (one benchmark per folder)")


def admit(M, cfg: dict, expect_freeze: str | None, expect_sensitivity: str | None) -> dict:
    """Read-only admission, as gradcam_dry_run.admit: the two freezes as bound by VALIDATION_PASS_COMPLETED, and the
    frozen code. Raises."""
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


def load_train(M, cfg: dict) -> dict:
    """The verified TRAIN cache as arrays in index order (as analyze_train.load_train, without the validation audit);
    the outer folds must partition the rows (each held out exactly once)."""
    np, pd = M.np, M.pd
    cache = Path(cfg["paths"]["cache"])
    ident = M.C.verify_cache(cache, "train")
    idx = pd.read_parquet(cache / "train_index.parquet")
    M.AD.assert_split(idx["split"], "train")
    if M.CM.hash_ids(list(idx["image_id"])) != ident["ordered_id_sha256"]:
        raise M.SE.SealStop("the train index differs from the cache receipt")
    bdf = pd.read_parquet(cache / "train_B.parquet")
    if bdf["image_id"].tolist() != idx["image_id"].tolist():
        raise M.SE.SealStop("train_B is not in index order")
    B = bdf[list(M.AN.TARGETS)].to_numpy(dtype=np.float64)
    k = int(cfg["folds"]["n_outer"])
    roles = np.stack([idx[f"role_f{f}"].astype(str).to_numpy() for f in range(k)], axis=1)
    if not ((roles == "heldout").sum(axis=1) == 1).all():
        raise M.SE.SealStop("the outer folds do not hold out every train image exactly once")
    n = len(idx)
    npy = cache / "train_canvas_512.npy"
    if np.load(npy, mmap_mode="r").shape != (n, 512, 512, 3):
        raise M.SE.SealStop("the canvas array does not match the index")
    return {"n": n, "k": k, "roles": roles, "groups": idx["group_id"].astype(str).to_numpy(), "npy": npy,
            "lesion64": np.load(cache / "train_lesion_cov64.npy"), "pattern64": np.load(cache / "train_pattern_cov64.npy"),
            "present": B[:, [M.AN.TIDX[t] for t in M.AN.PRESENCE]], "ident": ident}


def ckpt_check(M, cfg: dict, cell: str, fold: str, entry: dict, bound: dict) -> str:
    """The fold checkpoint re-hashes equal to the freeze entry and the bound-file hash (read-only); returns it."""
    f = M.INF.ckpt_file(cfg, cell, fold)
    want = entry["ckpt_sha256"].get(fold)
    if not Path(f).is_file() or sha256_file(Path(f)) != want or bound.get(str(f)) != want:
        raise M.SE.SealStop("a checkpoint differs from the freeze before inference")
    return want


def _stored(path: Path):
    """One of the fit's stored held-out map files (read only)."""
    import numpy
    return numpy.load(path)


def reproduce(M, cfg: dict, cell: str, fold: str, held, gc16, grid4) -> None:
    """The recomputed held-out Grad-CAM (and grid contributions) equal the fit's stored maps."""
    np = M.np
    out, _ = M.FIT.fit_dirs(cfg, cell, fold, False)
    rows = _stored(out / "gradcam_rows.npy")
    if not np.array_equal(np.sort(rows), np.sort(held)):
        raise CheckFailed("the stored held-out rows differ")
    order = np.argsort(held)
    pairs = [(_stored(out / "gradcam_heldout.npy"), gc16[order])]
    if grid4 is not None:
        pairs.append((_stored(out / "grid_contrib_heldout.npy"), grid4[order]))
    srt = np.argsort(rows)
    for stored, new in pairs:
        stored = np.asarray(stored, dtype=np.float64)[srt]
        tol = REPRO_ATOL * max(1.0, float(np.abs(stored).max()) if stored.size else 1.0)
        if stored.shape != new.shape or not np.allclose(new, stored, rtol=REPRO_RTOL, atol=tol):
            raise CheckFailed("the recomputed maps differ from the stored held-out maps")


def score_cell(M, AM, cfg: dict, cell: str, adm: dict, data: dict, dev, ig_batch: int, say) -> dict:
    """Every fold model on its held-out rows; per-image arrays in memory only. Returns the per-image arrays."""
    np, T = M.np, M.T
    n, run, im = data["n"], cfg["_run"], cfg["imaging"]
    entry = adm["body"]["per_cell"][cell]
    bound = {**adm["body"].get("bound_files", {}), **adm["sbody"].get("bound_files", {})}
    maps4 = {m: np.full((n, AM.GRID, AM.GRID), np.nan) for m in AM.METHODS}
    dauc = {o: np.full(n, np.nan) for o in AM.ORDERS}
    iauc = {o: np.full(n, np.nan) for o in AM.ORDERS}
    ig_over = np.zeros(n, dtype=bool)
    done = np.zeros(n, dtype=bool)
    y0 = np.zeros((n, len(M.AD.HEADS)), np.float32)              # labels never reach the model
    for k in range(data["k"]):
        fold = str(k)
        want = ckpt_check(M, cfg, cell, fold, entry, bound)
        model, sha = M.INF.load_model(cfg, cell, fold, dev)
        if sha != want:
            raise M.SE.SealStop("the loaded checkpoint differs from the freeze")
        held = np.flatnonzero(data["roles"][:, k] == "heldout")
        gc16 = np.full((len(held), 16, 16), np.nan)
        grid4 = np.full((len(held), AM.GRID, AM.GRID), np.nan) if model.is_grid else None
        pos = {int(r): i for i, r in enumerate(held)}
        dl = T.loader(T.CanvasRGBSet(data["npy"], held, y0, 0, False), int(run["gradcam_batch"]), run)
        for x, _, r in dl:
            x = T.normalise_rgb(x.to(dev), im["imagenet_mean"], im["imagenet_std"])
            rr = r.numpy()
            out = AM.attribute(model.cell, x, HEAD, [str(int(i)) for i in rr], ig_batch, int(run["eval_batch"]))
            for m in AM.METHODS:
                maps4[m][rr] = out["maps4"][m]
            for o in AM.ORDERS:
                dauc[o][rr], iauc[o][rr] = out["del_auc"][o], out["ins_auc"][o]
            ig_over[rr] = out["ig_over"]
            done[rr] = True
            li = [pos[int(i)] for i in rr]
            gc16[li] = out["gradcam16"]
            if grid4 is not None:
                grid4[li] = out["exact_native"]
        reproduce(M, cfg, cell, fold, held, gc16, grid4)
        del model
        M.INF.release_memory()
        say(f"CELL {cell} FOLD {fold} DONE")
    if not done.all():
        raise CheckFailed("not every train image was scored")
    for m in AM.METHODS:
        if not np.isfinite(maps4[m]).all():
            raise CheckFailed("a non-finite attribution map")
    return {"maps4": maps4, "del_auc": dauc, "ins_auc": iauc, "ig_over": ig_over}


def aggregate(M, AM, cfg: dict, cell: str, data: dict, s: dict) -> dict:
    """Aggregates only: per method x region mass share and pointing; deletion / insertion AUC; paired differences
    against ``exact``; group-weighted means (A8) with the A.3 group bootstrap; NE counts beside every summary."""
    np, AN = M.np, M.AN
    st = AN.settings(cfg)
    bs = AN.bootstrap(data["groups"], st)
    regs = AN.regions(data["lesion64"], data["pattern64"], data["present"], AM.GRID)
    allrows = np.ones(data["n"], dtype=bool)
    ms = {m: {r: AN.mass_share(s["maps4"][m], cov) for r, (cov, _, _) in regs.items()} for m in AM.METHODS}
    pt = {m: {r: AN.pointing(s["maps4"][m], cov) for r, (cov, _, _) in regs.items()} for m in AM.METHODS}
    methods = {}
    for m in AM.METHODS:
        methods[m] = {"regions": {r: {"n_images": int(sel.sum()), "mass_share": AN._gw_ne(bs, ms[m][r], sel),
                                      "pointing": AN._gw_ne(bs, pt[m][r], sel)} for r, (_, sel, _) in regs.items()},
                      "deletion_auc": AN._gw_ne(bs, s["del_auc"][m], allrows),
                      "insertion_auc": AN._gw_ne(bs, s["ins_auc"][m], allrows)}
    paired = {}
    for m in AM.METHODS:
        if m == "exact":
            continue
        paired[m] = {"regions": {r: {"n_images": int(sel.sum()),
                                     "mass_share": AN._gw_ne(bs, ms[m][r] - ms["exact"][r], sel),
                                     "pointing": AN._gw_ne(bs, pt[m][r] - pt["exact"][r], sel)}
                                 for r, (_, sel, _) in regs.items()},
                     "deletion_auc": AN._gw_ne(bs, s["del_auc"][m] - s["del_auc"]["exact"], allrows),
                     "insertion_auc": AN._gw_ne(bs, s["ins_auc"][m] - s["ins_auc"]["exact"], allrows)}
    return {"schema": CELL_SCHEMA, "cell": cell, "label": AM.LABEL, "seed": 1, "n_images": int(data["n"]),
            "n_folds": int(data["k"]), "exact_method": "exact_grid" if cell.endswith("_grid") else "exact_cam",
            "methods": methods,
            "random_order": {"deletion_auc": AN._gw_ne(bs, s["del_auc"]["random"], allrows),
                             "insertion_auc": AN._gw_ne(bs, s["ins_auc"]["random"], allrows),
                             "role": "descriptive comparator; no paired test"},
            "paired_minus_exact": paired,
            "ig_completeness": {"tolerance_relative": AM.IG_TOLERANCE, "n_images": int(data["n"]),
                                "n_over_tolerance": int(s["ig_over"].sum())}}


def write_json_x(path: Path, obj: dict) -> str:
    raw = (json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("ascii")
    with open(path, "xb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def _clean(obj):
    """NaN / inf -> None (strict JSON)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def prepare(a) -> tuple:
    """Load, guard and admit (shared by the parent and every child). Raises Refused / SealStop."""
    if os.environ.get("SLURM_RESTART_COUNT", "0") not in ("", "0"):
        raise Refused("a Slurm restart: the benchmark never runs twice in one job")
    code_dir, out_dir = Path(a.code_dir), Path(a.out_dir)
    M = load_modules(code_dir)
    cfg = M.FIT.load_all(a.config or str(code_dir / "isic/configs/isic2017.yaml"),
                         a.run_config or str(code_dir / "isic/configs/isic2017_run.yaml"))
    if M.FIT.seed_of(cfg) != M.FIT.PRIMARY_SEED:
        raise Refused("seed 1 only")
    guard_paths(cfg, code_dir, out_dir)
    AM, msha = load_methods(Path(a.methods_file), a.expect_methods_sha256)
    adm = admit(M, cfg, a.expect_freeze_sha256, a.expect_sensitivity_sha256)
    data = load_train(M, cfg)
    return M, cfg, code_dir, out_dir, AM, msha, adm, data


def run_child(a) -> int:
    """One cell (one GPU)."""
    try:
        M, cfg, _code_dir, out_dir, AM, _msha, adm, data = prepare(a)
        if a.cell not in M.T.CELL_IDS:
            raise Refused("unknown cell")
        cell_file = out_dir / SUBDIR / CELLS_DIR / f"{a.cell}.json"
        if not cell_file.parent.is_dir() or cell_file.exists():
            raise Refused("the cell output folder is missing or the cell file exists")
        dev = M.torch.device("cuda" if M.torch.cuda.is_available() else "cpu")
        if dev.type != "cuda" and not a.allow_cpu:
            raise Refused("the benchmark runs on the GPU (--allow-cpu: synthetic tests only)")
        M.torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
        M.T.set_determinism(int(cfg["classifier"]["seed"]))
    except Exception as exc:  # noqa: BLE001 - class name only; nothing was written
        print(f"ATTRIB_REFUSED {type(exc).__name__}", flush=True)
        return 2
    try:
        s = score_cell(M, AM, cfg, a.cell, adm, data, dev, int(a.ig_batch), lambda t: print(t, flush=True))
        agg = _clean(aggregate(M, AM, cfg, a.cell, data, s))
        write_json_x(cell_file, agg)
    except Exception as exc:  # noqa: BLE001 - the class name is the report
        print(f"CELL {a.cell} FAIL error={type(exc).__name__}", flush=True)
        return 1
    print(f"CELL {a.cell} PASS ckpt_before=equal reproduction=equal exact_check=passed finite=yes "
          f"ig_completeness=recorded", flush=True)
    return 0


def child_argv(a, cell: str) -> list[str]:
    """The child's argv: the parent's own options with ``--cell`` in place of ``--pack``."""
    out = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--cell", cell]
    for flag, val in (("--code-dir", a.code_dir), ("--config", a.config), ("--run-config", a.run_config),
                      ("--out-dir", a.out_dir), ("--methods-file", a.methods_file),
                      ("--expect-methods-sha256", a.expect_methods_sha256),
                      ("--expect-freeze-sha256", a.expect_freeze_sha256),
                      ("--expect-sensitivity-sha256", a.expect_sensitivity_sha256), ("--ig-batch", str(a.ig_batch)),
                      ("--amendment-row", a.amendment_row), ("--plan", a.plan)):
        if val is not None:
            out += [flag, str(val)]
    if a.allow_cpu:
        out.append("--allow-cpu")
    return out


def spawn_children(a, cells: list[str], gpus: list[str]) -> dict[str, int]:
    """One process per cell, all at once, each with one GPU; waits for every child."""
    procs = {}
    for i, cell in enumerate(cells):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpus[i] if gpus else ""
        procs[cell] = subprocess.Popen(child_argv(a, cell), env=env)
    return {cell: p.wait() for cell, p in procs.items()}


def run_parent(a) -> int:
    started = now_utc()
    try:
        M, _cfg, code_dir, out_dir, AM, msha, adm, data = prepare(a)
        if not a.amendment_row or not a.plan:
            raise Refused("the amendment row and the reviewed plan must be named")
        gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
        cells = list(M.T.CELL_IDS)
        if len(gpus) < len(cells) and not a.allow_cpu:
            raise Refused("fewer visible GPUs than cells")
        (out_dir / SUBDIR / CELLS_DIR).mkdir(parents=True, exist_ok=False)
    except Exception as exc:  # noqa: BLE001 - class name only; nothing was written
        print(f"ATTRIB_REFUSED {type(exc).__name__}", flush=True)
        return 2
    print(f"ADMITTED freeze={adm['freeze_sha256']} sensitivity={adm['sensitivity_sha256']} "
          f"train_cache_receipt={data['ident']['receipt_sha256']} methods={msha} cells={len(cells)}", flush=True)
    rcs = spawn_children(a, cells, gpus)
    cell_dir = out_dir / SUBDIR / CELLS_DIR
    per_cell, outputs = {}, {}
    for cell in cells:
        f = cell_dir / f"{cell}.json"
        ok = rcs.get(cell) == 0 and f.is_file()
        per_cell[cell] = {"verdict": "PASS" if ok else "FAIL", "exit": "zero" if rcs.get(cell) == 0 else "nonzero"}
        if ok:
            outputs[f"{SUBDIR}/{CELLS_DIR}/{cell}.json"] = sha256_file(f)
    n_pass = sum(v["verdict"] == "PASS" for v in per_cell.values())
    ok = n_pass == a.expect and n_pass == len(cells)
    if ok:
        bench = {"schema": SCHEMA, "label": AM.LABEL, "study": "isic2017", "seed": 1, "head": "melanoma",
                 "methods": list(AM.METHODS), "orders": list(AM.ORDERS), "baseline": AM.BASELINE,
                 "ig_steps": AM.IG_STEPS, "deletion_definition": AM.DELETION_DEFINITION,
                 "statistics": {"bootstrap": "A.3 group bootstrap (analysis.bootstrap), group-weighted means (A8)",
                                "intervals": "95 percent percentile", "paired_against": "exact",
                                "multiplicity_adjustment": "none (exploratory)"},
                 "rows": "every train image, scored out of fold by its held-out fold model (seed 1)",
                 "cells": {c: json.loads((cell_dir / f"{c}.json").read_text(encoding="ascii")) for c in cells}}
        outputs[f"{SUBDIR}/{BENCHMARK}"] = write_json_x(out_dir / SUBDIR / BENCHMARK, bench)
        receipt = {"schema": RECEIPT_SCHEMA, "created_utc": now_utc(), "label": AM.LABEL, "outputs": outputs,
                   "script_sha256": sha256_file(Path(__file__).resolve()), "methods_sha256": msha,
                   "code_dir": code_dir.name, "freeze_receipt_sha256": adm["freeze_sha256"],
                   "sensitivity_freeze_sha256": adm["sensitivity_sha256"],
                   "train_cache_receipt_sha256": data["ident"]["receipt_sha256"],
                   "amendment_row": a.amendment_row, "plan": a.plan}
        write_json_x(out_dir / SUBDIR / RECEIPT, receipt)
    verdict = "ATTRIB_OK" if ok else "ATTRIB_FAIL"
    result = {"schema": SCHEMA + "/result", "started_utc": started, "ended_utc": now_utc(), "verdict": verdict,
              "n_pass": n_pass, "n_fail": len(cells) - n_pass, "expect": a.expect, "cells": per_cell,
              "label": "words, counts and sha256 only; exploratory, post hoc"}
    write_json_x(out_dir / RESULT, result)
    print(f"{verdict} {n_pass} of {a.expect} PASS fail={len(cells) - n_pass}", flush=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pack", action="store_true", help="the job's process: one child per cell and GPU")
    mode.add_argument("--cell", default=None, help="one child (one cell)")
    ap.add_argument("--code-dir", required=True, help="the frozen code folder, <root>/code/<commit>")
    ap.add_argument("--config", default=None, help="default <code-dir>/isic/configs/isic2017.yaml")
    ap.add_argument("--run-config", default=None, help="default <code-dir>/isic/configs/isic2017_run.yaml")
    ap.add_argument("--out-dir", required=True, help="an existing folder under <root>/records/")
    ap.add_argument("--methods-file", required=True, help="attrib_methods.py (loaded by file path)")
    ap.add_argument("--expect-methods-sha256", default=None)
    ap.add_argument("--expect", type=int, default=4, help="the number of cells that must PASS (4)")
    ap.add_argument("--expect-freeze-sha256", default=None)
    ap.add_argument("--expect-sensitivity-sha256", default=None)
    ap.add_argument("--ig-batch", type=int, default=DEFAULT_IG_BATCH, help="IG backward chunk (whole-trunk backward)")
    ap.add_argument("--amendment-row", default=None, help="the dated amendment row (named in the receipt)")
    ap.add_argument("--plan", default=None, help="the reviewed plan (file name and sha256; named in the receipt)")
    ap.add_argument("--allow-cpu", action="store_true", help="synthetic CPU tests only")
    a = ap.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return run_parent(a) if a.pack else run_child(a)


if __name__ == "__main__":
    sys.exit(main())
