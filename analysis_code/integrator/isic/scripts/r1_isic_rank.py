"""Round 1 PH-2 rank agreement with the existing two randomization controls."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
EXPORT = "554392175b0086f9091bee7f4f165c125c902777"
TRAIN_RECEIPT = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
CONFIG = "88895be9dad0925efb3235541afdec45c84a4b73026bf35e1987226ff26f6f6d"
RUNTIME = "0f84b3ab697b758016b569b3dd454ac2be80a87d40ebffc96cd5e4c757435f44"
METHODS_PIN = "5dd004d3e1b94169024b486f10b38e9d032bae21ea785923cbebc4a330387369"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
VIEWS = ("trained", "head", "head-last-stage")


def pinned(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("named input digest differs")
    return path


def load_methods(path):
    spec = importlib.util.spec_from_file_location("r1_pinned_attribution_methods", pinned(path, METHODS_PIN))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_maps(methods, model, x, ig_batch, eval_batch):
    cell = model.cell
    with torch.no_grad():
        fmap = cell.feature_map(x)
    cam, campp, logit = methods.gradient_maps(cell, fmap, 0)
    exact, constant = methods.exact_native(cell, fmap, 0)
    methods.check_exact(exact, constant, logit)
    maps = {
        "exact": methods.to_grid("exact", exact.double().cpu().numpy()),
        "gradcam": methods.to_grid("gradcam", cam.double().cpu().numpy()),
        "gradcampp": methods.to_grid("gradcampp", campp.double().cpu().numpy()),
        "ig": methods.to_grid("ig", np.stack([methods.integrated_gradients(cell, item, 0, ig_batch) for item in x])),
        "occlusion": np.stack([methods.occlusion(cell, item, 0, eval_batch, float(logit[i])) for i, item in enumerate(x)]),
    }
    if any(value.shape != (len(x), 4, 4) or not np.isfinite(value).all() for value in maps.values()):
        raise ValueError("common-resolution map check failed")
    return maps


def spatial_rank(left, right):
    p, q = [rankdata(x.reshape(-1, 16), axis=1, nan_policy="propagate") for x in (left, right)]
    p -= p.mean(axis=1, keepdims=True)
    q -= q.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1)
    return np.divide((p * q).sum(axis=1), norms, out=np.full(len(p), np.nan), where=norms > 0)


def run_fold(cfg, cell, fold, pinned_checkpoint, rows, canvas, dummy, mode, train, infer, methods, device):
    train.set_determinism(int(cfg["classifier"]["seed"]))
    model, observed = infer.load_model(cfg, cell, str(fold), device)
    if observed != pinned_checkpoint:
        raise ValueError("checkpoint pin differs")
    settings, im = cfg["_run"], cfg["imaging"]
    if mode != "trained":
        torch.manual_seed(int(settings["randomization_seed"]))
        train.reinit_(model.cell.head)
        if mode == "head-last-stage":
            train.reinit_(train.last_stage(model))
    model.eval()
    batches = train.loader(train.CanvasRGBSet(canvas, rows, dummy, 0, False), int(settings["gradcam_batch"]), settings)
    output = {method: [] for method in methods.METHODS}
    order = []
    for image, _, positions in batches:
        x = train.normalise_rgb(image.to(device), im["imagenet_mean"], im["imagenet_std"])
        maps = score_maps(methods, model, x, 8, int(settings["eval_batch"]))
        order.append(positions.numpy())
        for method, mapped in maps.items():
            output[method].append(mapped)
    if not np.array_equal(np.concatenate(order), rows):
        raise ValueError("rank analysis row order differs")
    del model
    infer.release_memory()
    return {method: np.concatenate(parts) for method, parts in output.items()}


def run(i, out, runner_sha, amendment):
    code, cell = ROOT / "code" / EXPORT, CELLS[i]
    receipt = json.loads(pinned(ROOT / "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json", TRAIN_RECEIPT).read_bytes())
    for name, digest in receipt["code_sha256"].items():
        pinned(code / name, digest)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from isic2017 import adapter, analysis, cache, infer, train
    from isic2017.common import hash_ids
    from steps import fit

    methods = load_methods(ROOT / "records/window3_attrib1655/attrib_methods.py")
    cfg = fit.load_all(str(pinned(code / "isic/configs/isic2017.yaml", CONFIG)),
                       str(pinned(code / "isic/configs/isic2017_run.yaml", RUNTIME)))
    inp, cache_root = receipt["train_inputs"], ROOT / "cache"
    identity = cache.verify_cache(cache_root, "train")
    if identity["receipt_sha256"] != inp["receipt_sha256"]:
        raise ValueError("training canvas receipt differs")
    roles = [f"role_f{fold}" for fold in range(5)]
    index = pd.read_parquet(pinned(cache_root / "train_index.parquet", inp["members"]["train_index.parquet"]),
                            columns=["image_id", "group_id", "split", *roles])
    if (not index["split"].eq("train").all() or hash_ids(index["image_id"]) != receipt["train_ordered_id_sha256"]
            or not index[roles].eq("heldout").sum(axis=1).eq(1).all()):
        raise ValueError("unexpected training fold cohort")
    groups = index["group_id"].astype(str).to_numpy()
    allowed = np.zeros(len(index), dtype=bool)
    dummy = np.zeros((len(index), len(adapter.HEADS)), dtype=np.float32)
    merged = {mode: {method: np.full(len(index), np.nan) for method in methods.METHODS} for mode in VIEWS[1:]}
    canvas = cache_root / "train_canvas_512.npy"
    if not torch.cuda.is_available():
        raise RuntimeError("rank comparison needs GPU")
    device = torch.device("cuda")
    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    fold_pins = receipt["fold_complete_receipts_sha256"][cell]
    if len(fold_pins) != 5:
        raise ValueError("unexpected frozen fold set")
    for fold, pin in enumerate(fold_pins):
        path = ROOT / "artifacts" / cell / f"fold{fold}"
        done = json.loads(pinned(path / "stage_complete.json", pin).read_bytes())
        if done["schema"] != "isic2017.stage/1" or done["stage"] != "complete":
            raise ValueError("frozen fold receipt incomplete")
        mem = done["members"]
        for name in fit.CODE_FILES:
            pinned(code / name, done["identity"]["code_sha256"][name])

        def array(name):
            return np.load(pinned(path / name, mem[name]), allow_pickle=False)

        rows = array("rand_rows.npy")
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or (rows < 0).any() or (rows >= len(index)).any()
                or not np.array_equal(rows, np.unique(rows)) or not index[roles[fold]].eq("heldout").to_numpy()[rows].all()
                or allowed[rows].any()):
            raise ValueError("randomization cohort differs")
        if not len(rows):
            continue
        allowed[rows] = True
        ckpt = infer.ckpt_file(cfg, cell, str(fold))
        ckpt_pin = mem[str(ckpt)]
        pinned(ckpt, ckpt_pin)
        trained = run_fold(cfg, cell, fold, ckpt_pin, rows, canvas, dummy, "trained", train, infer, methods, device)
        for mode in VIEWS[1:]:
            observed = run_fold(cfg, cell, fold, ckpt_pin, rows, canvas, dummy, mode, train, infer, methods, device)
            old = array(f"gradcam_rand_{mode.replace('-', '_')}.npy")
            expected = methods.to_grid("gradcam", old)
            if not np.allclose(observed["gradcam"], expected, atol=1e-4, rtol=1e-4):
                raise ValueError("randomization control does not reproduce the retained Grad-CAM")
            for method in methods.METHODS:
                merged[mode][method][rows] = spatial_rank(trained[method], observed[method])
        print("PH-2 rank fold finished", flush=True)
    if not allowed.any():
        raise ValueError("randomization cohort is empty")
    bs = analysis.bootstrap(groups, receipt["settings"])
    estimates = {mode: {name: analysis._gw_ne(bs, v, allowed) for name, v in results.items()}
                 for mode, results in merged.items()}
    doc = {"schema": "pixtra.r1.isic_rank/1", "cell": cell, "scope": "frozen heldout randomization cohort",
           "source_receipt_sha256": TRAIN_RECEIPT, "methods_sha256": METHODS_PIN, "runner_sha256": runner_sha,
           "fold_receipts_sha256": fold_pins, "amendment_sha256": amendment, "estimates": estimates}
    with (out / f"{cell}_RANK.json").open("x", encoding="ascii", newline="\n") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    try:
        run(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    except Exception as exc:
        loc = traceback.extract_tb(exc.__traceback__)[-1]
        print(f"PH-2 rank STOP: {type(exc).__name__} at {Path(loc.filename).name}:{loc.lineno}", file=sys.stderr)
        sys.exit(1)
    print("PH-2 all-method rank cell OK")
