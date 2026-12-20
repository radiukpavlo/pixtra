"""Regenerate chest development reset maps for the approved P1 endpoints."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path[:0] = ["/code/src", "/code/pilot", "/code/pilot/steps", "/runner"]
from cxr_attrib import attrib_methods as methods
from cxr_audit.config import load_v4
from cxr_audit.models.factory import build_cell
from cxr_pilot.common import load_config
from cxr_pilot.model import normalise, set_determinism
from cxr_pilot.prelim import PrelimCell, backbone_of, canvas_payload_sha256, last_stage, reinit_
from s03_gpu_fold import CanvasSet, loader

import r1_cxr_ph2_cpu as retained

CODE = Path("/code")
ART = retained.ROOT
CANVAS = ART / "cache/canvas_512.npy"
DEVICE = torch.device("cuda:0")
CONFIG = CODE / "pilot/configs/prelim01.yaml"
MAP_SOURCE = CODE / "pilot/cxr_attrib/attrib_methods.py"


def require(condition):
    if not condition:
        raise ValueError("P1 parity or admission failed")


def load_array(path, expected):
    return np.load(retained.pin(path, expected), allow_pickle=False)


def cohort(seals):
    pins = {record["cohort_copies_sha256"]["cohort_Y"] for record in seals.values()}
    require(len(pins) == 1)
    file = ART / "cnxt_grid/cohort/Y_cohort_padchest_gr_train.parquet"
    frame = pd.read_parquet(retained.pin(file, pins.pop()),
                            columns=["sample_id", "patient_id", "split", *retained.ROLES])
    require(frame["split"].eq("train").all() and frame["sample_id"].is_unique
            and frame["patient_id"].notna().all()
            and frame[retained.ROLES].eq("heldout").sum(axis=1).eq(1).all())
    return frame


def model_for(cfg, cell, fold, s03):
    checkpoint = Path(f"/ckpt/prelim01/{cell}/fold{fold}/best.pt")
    state = torch.load(retained.pin(checkpoint, s03["members"][str(checkpoint)]),
                       map_location="cpu", weights_only=True)
    n_heads = state["cell.head.linear.bias"].numel()
    settings = load_v4("models")["backbones"][backbone_of(cell)]
    model = PrelimCell(build_cell(cell, n_heads, None, execution_form=settings.get("execution_form"),
                                 stochastic_depth_prob=float(settings.get("stochastic_depth_prob", 0.1))))
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval(), n_heads


def maps_for(cfg, original, n_heads, n_rows, rows, selected, cell, mode, new):
    classifier, imaging = cfg["classifier"], cfg["imaging"]
    model = deepcopy(original)
    torch.manual_seed(int(classifier["randomization_seed"]))
    reinit_(model.cell.head)
    if mode == "head_last_stage":
        reinit_(last_stage(model))
    model.eval()
    grid = cell.endswith("_grid")
    take = set(selected.tolist())
    dataset = CanvasSet(CANVAS, rows, np.zeros((n_rows, n_heads), dtype=np.float32), 0, False)
    outputs = {}
    for images, _, order in loader(dataset, int(classifier["gradcam_batch"]), cfg):
        x = normalise(images.to(DEVICE), imaging["imagenet_mean"], imaging["imagenet_std"])
        with torch.no_grad():
            fmap = model.cell.feature_map(x)
        cam, campp, logit = methods.gradient_maps(model.cell, fmap, 0)
        if grid or new:
            exact, const = methods.exact_native(model.cell, fmap, 0)
            methods.check_exact(exact, const, logit)
        for j, row in enumerate(order.tolist()):
            if row not in take:
                continue
            if not new:
                outputs[row] = (cam[j].double().cpu().numpy(), exact[j].double().cpu().numpy() if grid else None)
                continue
            batch = int(classifier["eval_batch"])
            result = {
                "gradcampp": methods.to_grid("gradcampp", campp[j].double().cpu().numpy()[None])[0],
                "ig": methods.to_grid("ig", methods.integrated_gradients(model.cell, x[j], 0, batch)[None])[0],
                "occlusion": methods.occlusion(model.cell, x[j], 0, batch, float(logit[j])),
            }
            if not grid:
                result["exact-cam"] = methods.to_grid("exact", exact[j].double().cpu().numpy()[None])[0]
            require(all(page.shape == (4, 4) and np.isfinite(page).all() for page in result.values()))
            outputs[row] = result
    require(set(outputs) == take)
    return [outputs[row] for row in selected.tolist()]


def close_maps(new, old):
    scale = max(1.0, float(np.abs(old).max()))
    return new.shape == old.shape and np.isfinite(new).all() and np.isfinite(old).all() \
        and np.allclose(new, old, rtol=1e-3, atol=1e-4 * scale)


def run(amendment):
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and "GTX 1080" in torch.cuda.get_device_name(0))
    source, seals, folds = retained.inventories()
    cfg = load_config(retained.pin(CONFIG, retained.CONFIG))
    retained.pin(MAP_SOURCE, source["methods_sha256"])
    int_n = len(index := cohort(seals))
    canvas_pins = {s03["identity"]["inputs"]["canvas_payload"] for _, s03 in folds.values()}
    require(len(canvas_pins) == 1)
    canvas = np.load(CANVAS, mmap_mode="r", allow_pickle=False)
    require(len(canvas) == int_n and canvas_payload_sha256(canvas) == canvas_pins.pop())
    del canvas
    set_determinism(int(cfg["classifier"]["seed"]))
    selections = {}
    for (cell, fold), (s18, s03) in folds.items():
        old = ART / cell / f"fold{fold}"
        prior = ART / "attrib1655" / cell / f"fold{fold}"
        eligible = retained.fold_rows(prior / "rows.npy", s18["members"]["rows.npy"], index, fold)
        reset_rows = retained.fold_rows(old / "rand_rows.npy", s03["members"]["rand_rows.npy"], index, fold)
        take = np.searchsorted(reset_rows, eligible)
        require(len(eligible) >= 2 and (take < len(reset_rows)).all() and np.array_equal(reset_rows[take], eligible))
        selections[cell, fold] = (eligible, reset_rows)
        model, n_heads = model_for(cfg, cell, fold, s03)
        for mode in retained.MODES:
            got = maps_for(cfg, model, n_heads, int_n, reset_rows, eligible, cell, mode, False)
            for j, prefix in enumerate(("gradcam", "grid_contrib")):
                if j == 1 and not cell.endswith("_grid"):
                    continue
                member = f"{prefix}_rand_{mode}.npy"
                arr = load_array(old / member, s03["members"][member])
                require(close_maps(np.stack([row[j] for row in got]), arr[take]))
        del model
    print("P1 retained-map parity PASS", flush=True)

    all_values = {}
    for cell in seals:
        groups = []
        comparisons = {}
        for fold in retained.FOLDS:
            eligible, reset_rows = selections[cell, fold]
            s18, s03 = folds[cell, fold]
            prior = ART / "attrib1655" / cell / f"fold{fold}"
            maps = load_array(prior / "maps4.npy", s18["members"]["maps4.npy"])
            require(maps.shape == (len(eligible), len(methods.METHODS), 4, 4) and np.isfinite(maps).all())
            groups.append(index["patient_id"].to_numpy()[eligible])
            model, n_heads = model_for(cfg, cell, fold, s03)
            for mode in retained.MODES:
                result = maps_for(cfg, model, n_heads, int_n, reset_rows, eligible, cell, mode, True)
                for key in result[0]:
                    base = methods.METHODS.index("exact" if key == "exact-cam" else key)
                    comparisons.setdefault((key, mode), []).append(
                        retained.rank(maps[:, base], np.stack([row[key] for row in result])))
            del model
        pooled = np.concatenate(groups)
        require(len(set(pooled)) >= 2)
        bs = retained.ev.PatientBootstrap(pooled, retained.N_BOOT, retained.BOOT_SEED + 17)
        for (method, mode), values in sorted(comparisons.items()):
            joined = np.concatenate(values)
            if np.isfinite(joined).sum() < 2:
                joined = np.full_like(joined, np.nan)
            slot = f"r1-pointing-cxr-{cell.replace('_','-')}-rankcorr-{method}-{mode.replace('_','-')}"
            all_values[slot] = retained.summarize(bs, joined)
    retained.ASSET = "r1_cxr_p1_rank_values.tex"
    retained.write_outputs(all_values, amendment)
    print("P1 aggregate stage PASS", flush=True)


if __name__ == "__main__":
    try:
        run(sys.argv[1])
    except Exception as exc:
        print("P1 STOP " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
