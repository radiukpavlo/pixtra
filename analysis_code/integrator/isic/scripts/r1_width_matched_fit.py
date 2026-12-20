"""PH-7 width-matched pooling control on the frozen five ISIC training folds."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import logging
from pathlib import Path
import sys
from types import FunctionType

import numpy as np
import torch
from torch import nn

TRAIN_RECEIPT_SHA = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
CODE_COMMIT = "554392175b0086f9091bee7f4f165c125c902777"
CONFIG_SHA = "88895be9dad0925efb3235541afdec45c84a4b73026bf35e1987226ff26f6f6d"
RUN_CONFIG_SHA = "0f84b3ab697b758016b569b3dd454ac2be80a87d40ebffc96cd5e4c757435f44"
FIT_SHA = "e331e308fc1944dc2cd7186867c353c41f5f417fc79aacbd72e04700b994b7cf"
MEMPROBE_SHA = {
    "convnext_tiny": "f101d850dbfce71f1e3bf2dc4697488994ee0414d4bc74b5e5c136993ac18fcd",
    "resnet50": "2ea60987defaaaaa1580036f681520f7b90bd80743f2dad83f0eedec38548937",
}
ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
CELLS = ("cnxt_grid", "rn50_grid")
WIDTH = 32


class WidthMatchedHead(nn.Module):
    """Keep the original grid projection and average its activation globally."""

    def __init__(self, grid):
        super().__init__()
        if grid.channels != WIDTH:
            raise ValueError("the original projection width differs")
        self.conv, self.bn, self.relu = grid.conv, grid.bn, grid.relu
        self.linear = nn.Linear(WIDTH, grid.linear.out_features)

    @property
    def a_dim(self):
        return WIDTH

    def latent(self, fmap):
        return self.relu(self.bn(self.conv(fmap))).mean(dim=(2, 3))

    def forward(self, fmap):
        return self.linear(self.latent(fmap))


class TrainWithWidthMatchedBuilder:
    """A per-function training namespace. Leave frozen modules and guards intact."""

    def __init__(self, api):
        self.api = api

    def __getattr__(self, name):
        return getattr(self.api, name)

    def build_isic_cell(self, *args):
        model = self.api.build_isic_cell(*args)
        cell = model.cell
        cell.head = WidthMatchedHead(cell.head)
        cell.spec = replace(cell.spec, a_dim=WIDTH, bottleneck="width_matched_gap")
        return model


def verified_sha(path: Path, expected: str) -> str:
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected:
        raise ValueError("input pin differs: " + path.name)
    return digest


def fit_one(index: int, run: Path, script_sha: str, amendment_sha: str) -> None:
    if not 0 <= index < len(CELLS) * 5:
        raise ValueError("only the five out-of-fold models per backbone are allowed")
    cell, fold = CELLS[index // 5], str(index % 5)
    code = ROOT / "code" / CODE_COMMIT
    verified_sha(code / "isic/steps/fit.py", FIT_SHA)
    config = code / "isic/configs/isic2017.yaml"
    runtime = code / "isic/configs/isic2017_run.yaml"
    verified_sha(config, CONFIG_SHA)
    verified_sha(runtime, RUN_CONFIG_SHA)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from isic2017.adapter import HEADS
    from isic2017.common import StageStore, atomic_save_npy, atomic_write_json, hash_ids
    from steps import fit as frozen

    stage_receipt = ROOT / "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json"
    verified_sha(stage_receipt, TRAIN_RECEIPT_SHA)
    analysis = json.loads(stage_receipt.read_bytes())
    if analysis["schema"] != "isic2017.analyze_train/1" or analysis["config_sha256"] != CONFIG_SHA:
        raise ValueError("analysis receipt differs")
    original_fit = ROOT / "artifacts" / cell / f"fold{fold}" / "stage_complete.json"
    original_fit_sha = analysis["fold_complete_receipts_sha256"][cell][int(fold)]
    verified_sha(original_fit, original_fit_sha)
    original = json.loads(original_fit.read_bytes())
    if original["schema"] != "isic2017.stage/1" or original["stage"] != "complete":
        raise ValueError("original fold receipt differs")
    for name in frozen.CODE_FILES:
        verified_sha(code / name, original["identity"]["code_sha256"][name])

    cfg = frozen.load_all(str(config), str(runtime))
    if Path(cfg["paths"]["cache"]) != ROOT / "cache" or Path(cfg["paths"]["ckpt"]) != ROOT / "ckpt":
        raise ValueError("training input roots differ")
    if frozen.seed_of(cfg) != frozen.PRIMARY_SEED or int(cfg["folds"]["n_outer"]) != 5:
        raise ValueError("fixed folds or primary seed differs")
    frame, targets, canvas, inputs = frozen.load_inputs(cfg)
    if inputs != analysis["train_inputs"] or inputs != original["identity"]["inputs"]:
        raise ValueError("training admission pins differ")
    if hash_ids(frame["image_id"]) != analysis["train_ordered_id_sha256"]:
        raise ValueError("training input order differs")

    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    if not torch.cuda.is_available():
        raise RuntimeError("the control fit requires a GPU")
    dev = torch.device("cuda")
    ck_root = Path(cfg["paths"]["ckpt"])
    backbone = frozen.T.backbone_of(cell)
    mb, accum, probe = frozen.microbatch(cfg, cell, ck_root, dev)
    if probe != MEMPROBE_SHA[backbone]:
        raise ValueError("the frozen microbatch choice differs")

    parent = frozen.make_identity(cfg, cell, fold, None, dev, mb, accum, probe, inputs, None)
    if parent != original["identity"]:
        raise ValueError("baseline fit identity differs")
    identity = {**parent, "post_hoc": True, "variant": "width_matched_gap", "width": WIDTH,
                "original_fold_sha256": original_fit_sha, "runner_sha256": script_sha,
                "amendment_sha256": amendment_sha}
    out = run / f"{cell}-fold{fold}"
    out.mkdir()
    ck = out / "checkpoint"
    ck.mkdir()

    fit_rows, select_rows, heldout, rows = frozen.fit_rows_of(frame, targets, fold, None)
    if not len(heldout) or not len(select_rows):
        raise ValueError("a fixed fold has an empty scoring or select role")
    api = TrainWithWidthMatchedBuilder(frozen.T)
    recipe = frozen.train
    fit = FunctionType(recipe.__code__, {**recipe.__globals__, "T": api},
                       recipe.__name__, recipe.__defaults__, recipe.__closure__)
    log = logging.getLogger("pixtra-r1-fit")
    flag = frozen.T.RequeueFlag().install()
    fit(fold, cell, cfg, targets, (fit_rows, select_rows, heldout, rows, canvas),
        out, ck, identity, None, mb, accum, log, dev, flag, None)

    frozen.T.set_determinism(int(cfg["classifier"]["seed"]))
    model = api.build_isic_cell(cell, len(HEADS), *frozen.weights_of(cfg, cell)).to(dev)
    model.load_state_dict(torch.load(ck / "best.pt", map_location="cpu", weights_only=True))
    batch = int(cfg["_run"]["eval_batch"])
    loader = frozen.T.loader(frozen.T.CanvasRGBSet(canvas, rows, targets, 0, False),
                             batch, cfg["_run"])
    logits, activations, row_order = frozen.T.predict(model, loader, cfg["imaging"], dev, flag)
    order = np.argsort(row_order)
    logits, activations, row_order = logits[order], activations[order], row_order[order]
    if not np.array_equal(row_order, rows) or activations.shape != (len(rows), WIDTH):
        raise ValueError("control extraction is misaligned")
    if not np.isfinite(activations).all() or not np.isfinite(logits).all():
        raise ValueError("control extraction has non-finite values")
    temps = np.array([frozen.T.fit_temperature(logits[select_rows, h], targets[select_rows, h])
                      for h in range(len(HEADS))])
    if not np.isfinite(temps).all() or not (temps > 0).all():
        raise ValueError("control temperature is invalid")
    probs = 1.0 / (1.0 + np.exp(-logits / temps))
    for name, array in (("A", activations.astype(np.float32)), ("rows", row_order), ("probs", probs)):
        atomic_save_npy(out / (name + ".npy"), array)
    atomic_write_json(out / "calibration.json", {"fit_on": "select", "ordered_id_sha256": hash_ids(frame["image_id"]),
                                                 "temperatures": dict(zip(HEADS, temps, strict=True))})
    StageStore(out, identity).commit("complete", [
        out / "train_done.json", out / "A.npy", out / "rows.npy", out / "probs.npy",
        out / "calibration.json", ck / "best.pt",
    ])


if __name__ == "__main__":
    try:
        fit_one(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    except Exception as error:
        print("PH-7 STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
    print("PH-7 control fold OK")
