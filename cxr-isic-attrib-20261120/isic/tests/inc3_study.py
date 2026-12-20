"""Synthetic study builder for the increment 3 tests (helper module, not collected): three synthetic official splits
(train and validation as extracted folders, test as sealed archives behind a file:// download; the raw TRAIN Part 2
ZIP and Part 3 CSV are real archives of the synthetic train split, the other train and validation raw files are
placeholders), the train cache and the label-free validation audit, the A.8 figure-selection record made by the real
producer with a stubbed licence service (no network), its admission before any fit (review R-M1a), a smoke fit and
the 24 STUDY fits run through the reviewed start wrapper (``steps/fit_start.py``) by the real fit step on the CPU with
a tiny stand-in network (``TinyCell``: the reviewed v4 heads on a one-layer trunk) in place of the ImageNet trunks,
so that every identity, receipt and output of ``isic/steps/fit.py`` is the real one at smoke size. The study fits
are seed 1 (the primary run); ``run_seed_fits`` adds a few fits of a sensitivity seed. No ISIC data; never
results."""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch import nn

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import download_isic2017 as DL
import fit as FIT
import fit_start as FST
from isic2017 import adapter as AD
from isic2017 import cache as C
from isic2017 import common as CM
from isic2017 import figure_select as FS
from isic2017 import fit_admission as FA
from isic2017 import train as T

from cxr_audit.models import heads as H

CFG_PATH = ISIC / "configs" / "isic2017.yaml"
RUN_PATH = ISIC / "configs" / "isic2017_run.yaml"
SPLIT_START = {"train": 0, "validation": 1000, "test": 2000}


class TinyTrunk(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer4 = nn.Conv2d(3, 8, kernel_size=1)          # "last stage" for the randomisation control

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer4(F.avg_pool2d(x, 32))               # (N, 8, 16, 16) from a 512-pixel canvas


class TinyCell(nn.Module):
    """The AuditCell interface the ISIC code uses, with the reviewed grid / GAP heads on a tiny trunk."""

    def __init__(self, cell_id: str, n_heads: int) -> None:
        super().__init__()
        grid = cell_id.endswith("_grid")
        self.trunk = TinyTrunk()
        self.head = H.GridBottleneckHead(8, n_heads, channels=2) if grid else H.GAPHead(8, n_heads)
        self.spec = SimpleNamespace(cell_id=cell_id, bottleneck="grid" if grid else "gap", a_dim=self.head.a_dim)

    @property
    def cell_id(self) -> str:
        return self.spec.cell_id

    @property
    def a_dim(self) -> int:
        return self.spec.a_dim

    def feature_map(self, x):
        return self.trunk(x)

    def logits_from_map(self, fmap):
        return self.head.linear(self.head.latent(fmap))

    def latent_and_logits(self, x):
        a = self.head.latent(self.trunk(x))
        return a, self.head.linear(a)


def tiny_builder(cell_id, n_heads, weights_path, weights_sha256, stochastic_depth_prob=0.1):
    if cell_id not in T.CELL_IDS or not weights_sha256:
        raise KeyError(cell_id)
    return T.IsicCell(TinyCell(cell_id, n_heads))


# ------------------------------------------------------------------------------------------------ synthetic splits
def _diagnosis(k: int) -> str:
    return "melanoma" if k % 3 == 0 else ("seborrheic_keratosis" if k % 5 == 1 else "nevus")


def _diagnosis_no_sk(k: int) -> str:
    """A label set without seborrheic keratosis (a degenerate second head)."""
    return "melanoma" if k % 3 == 0 else "nevus"


def write_case(root: Path, iid: str, k: int, seed_iid: str | None = None) -> None:
    """One synthetic case; ``seed_iid`` draws the image and annotations of another id (an exact duplicate of it)."""
    rng = np.random.default_rng(int((seed_iid or iid)[5:]) + 7)
    h, w = 30, 40
    Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)).save(root / "data" / f"{iid}.jpg",
                                                                              quality=95)
    yy, xx = np.mgrid[0:h, 0:w]
    idx = (yy >= h // 2).astype(np.int64) * 2 + (xx >= w // 2)          # four quadrant superpixels
    rgb = np.stack([idx & 255, (idx >> 8) & 255, (idx >> 16) & 255], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(root / "data" / f"{iid}_superpixels.png")
    m = np.zeros((h, w), dtype=np.uint8)
    m[4:26, 4:36] = 255
    Image.fromarray(m).save(root / "part1" / f"{iid}_segmentation.png")
    feats = {key: [int(v) for v in (rng.uniform(size=4) < q)]
             for key, q in zip(AD.PATTERN_KEYS, (0.5, 0.3, 0.3, 0.4), strict=True)}
    if int((seed_iid or iid)[5:]) % 7 == 3:                             # some images without any pattern (A.8)
        feats = {key: [0] * 4 for key in feats}
    (root / "part2" / f"{iid}.json").write_text(json.dumps(feats), encoding="utf-8")


def write_split(folder: Path, split: str, n: int, mirror: str | None = None, no_sk: bool = False) -> list[str]:
    """``folder/{data,part1,part2}/<top>/...`` and ``folder/part3.csv`` (one top folder, as in the archives).
    ``mirror``: every image is an exact copy of the image with the same position in that split (all linked);
    ``no_sk``: no seborrheic keratosis label."""
    tops = {d: folder / d / f"ISIC-2017_{split}_{d}" for d in ("data", "part1", "part2")}
    tmp = folder / "_tmp"
    for d in tops:
        (tmp / d).mkdir(parents=True, exist_ok=True)
    rows, ids = [], []
    for k in range(n):
        iid = f"ISIC_{SPLIT_START[split] + k:07d}"
        ids.append(iid)
        write_case(tmp, iid, k, f"ISIC_{SPLIT_START[mirror] + k:07d}" if mirror else None)
        diag = (_diagnosis_no_sk if no_sk else _diagnosis)(k)
        rows.append(f"{iid},{int(diag == 'melanoma')},{int(diag == 'seborrheic_keratosis')}")
    for d, top in tops.items():
        top.parent.mkdir(parents=True, exist_ok=True)
        (tmp / d).replace(top)
    shutil.rmtree(tmp)
    (folder / "part3.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return ids


def _zip_dir(src: Path, dest: Path) -> None:
    with zipfile.ZipFile(dest, "w") as z:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(src).as_posix())


def make_raw(tmp: Path, n_test: int, test_linked: bool = False, n_train: int = 40) -> dict[str, Path]:
    """The 12 raw files behind file:// URLs: the four TEST files are real archives of a synthetic test split (read
    only by the test-opening job); the TRAIN Part 2 ZIP and Part 3 CSV are real archives of the synthetic train split
    (the A.8 figure selection reads them in memory); the other train and the validation files are placeholders (only
    hashed and listed). ``test_linked``: every test image duplicates a train image (empty clean subset) and test has
    no seborrheic keratosis label (a degenerate second head)."""
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    src = tmp / "rawsrc"
    src.mkdir()
    staged = {"test": tmp / "_test_split", "train": tmp / "_train_split"}
    write_split(staged["test"], "test", n_test, "train" if test_linked else None, no_sk=test_linked)
    write_split(staged["train"], "train", n_train)                        # identical to the extracted train split
    out = {}
    for split, kinds in cfg["data"]["files"].items():
        for kind, f in kinds.items():
            p = src / f["name"]
            real = split == "test" or (split == "train" and kind in ("part2", "part3"))
            if real and kind == "part3":
                shutil.copyfile(staged[split] / "part3.csv", p)
            elif real:
                _zip_dir(staged[split] / kind, p)
            elif kind == "part3":
                p.write_text("ISIC_0000000,0,0\n", encoding="utf-8")
            else:
                with zipfile.ZipFile(p, "w") as z:
                    z.writestr(f"{p.stem}/placeholder.txt", b"synthetic")
            out[f["name"]] = p
    for d in staged.values():
        shutil.rmtree(d)
    return out


def configure(tmp: Path, pins: dict[str, dict]) -> tuple[Path, Path, dict]:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    for k in ("root", "raw", "extracted", "cache", "weights", "artifacts", "ckpt", "results"):
        cfg["paths"][k] = str(tmp / k)
    cfg["data"]["expected_images"] = {"train": None, "validation": None, "test": None}
    cfg["folds"]["support_minimum_melanoma"] = {"fit": 1, "select": 1, "heldout": 1}
    cfg["classifier"].update(max_epochs=2, patience=1)
    cfg["evaluation"]["n_boot"] = 40
    cfg["analysis"]["rules"]["stability"]["n_boot"] = 10
    for kinds in cfg["data"]["files"].values():
        for f in kinds.values():
            f.update(pins[f["name"]])
    p = tmp / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    run = yaml.safe_load(RUN_PATH.read_text(encoding="utf-8"))
    run["run"].update(microbatch={"resnet50": 4, "convnext_tiny": 4}, eval_batch=4, gradcam_batch=4, num_workers=0,
                      torch_threads=2, cache_workers=1)
    run["download"]["base_url"] = "https://example.invalid/isic2017/"
    r = tmp / "run.yaml"
    r.write_text(yaml.safe_dump(run, sort_keys=False), encoding="utf-8")
    return p, r, cfg


def stub_fetch(over: dict | None = None):
    """The injected licence service (no network): a JSON image record per id, CC-BY with an attribution unless
    ``over`` maps the id to a ``FetchResult`` or to {"lic": ..., "att": ...}."""
    over = over or {}

    def fetch(url, *, user_agent, timeout):
        i = url.rstrip("/").rsplit("/", 1)[-1]
        o = over.get(i, {})
        if isinstance(o, FS.FetchResult):
            return o
        body = {"isic_id": i, "copyright_license": o.get("lic", "CC-BY"),
                "attribution": o.get("att", "Synthetic contributor")}
        return FS.FetchResult(200, json.dumps(body).encode("utf-8"), "application/json")
    return fetch


def make_base(tmp: Path, n_train: int = 40, n_val: int = 12, n_test: int = 12, test_linked: bool = False) -> dict:
    """Everything BEFORE the first fit: download (file://), config with pins, extracted train and validation, the
    train cache, the label-free validation audit and the A.8 figure-selection record (real producer, stubbed licence
    service). Nothing is admitted and no fit has run."""
    if test_linked and n_test > n_train:
        raise ValueError("a linked test split mirrors train images")
    raw_src = make_raw(tmp, n_test, test_linked, n_train)
    items = [{"split": s, "kind": k, "name": f["name"], "url": raw_src[f["name"]].as_uri(),
              "published_size": f["published_size"], "pinned": {"bytes": None, "sha256": None}}
             for s, kinds in yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))["data"]["files"].items()
             for k, f in kinds.items()]
    (tmp / "root" / "receipts").mkdir(parents=True)
    rec = DL.download(items, tmp / "raw", tmp / "root" / "receipts", log=lambda *_: None)
    pins = {n: {"bytes": e["bytes"], "sha256": e["sha256"]} for n, e in rec["files"].items()}
    cfg_path, run_path, cfg = configure(tmp, pins)
    ext = tmp / "extracted"
    train_ids = write_split(ext / "train", "train", n_train)
    val_ids = write_split(ext / "validation", "validation", n_val)
    full = CM.load_config(cfg_path)
    C.build_cache(full, "train", C.split_inputs(ext, "train"), tmp / "cache", 1, tmp / "artifacts", {"x": "y"})
    C.audit_validation_links(full, ext, tmp / "cache", 1)
    (tmp / "records").mkdir()
    record = tmp / "records" / "figure_selection.json"
    FS.select(full, tmp / "raw", record, fetch=stub_fetch(), sleep=lambda s: None)
    return {"tmp": tmp, "cfg": cfg, "cfg_path": cfg_path, "run_path": run_path, "train_ids": train_ids,
            "val_ids": val_ids, "figure_record": record}


def fit_args(s: dict, cell: str, fold: str, *extra: str) -> list[str]:
    return ["--config", str(s["cfg_path"]), "--run-config", str(s["run_path"]), "--cell", cell, "--fold", fold,
            "--allow-cpu", *extra]


def make_study(tmp: Path, n_train: int = 40, n_val: int = 12, n_test: int = 12, cells=T.CELL_IDS,
               test_linked: bool = False) -> dict:
    """``make_base``, then the figure admission (before any fit), a smoke fit and the 24 study fits, all through the
    reviewed start wrapper (call with ``T.build_isic_cell`` patched to ``tiny_builder``). Validation labels exist on
    disk but nothing here reads them."""
    s = make_base(tmp, n_train, n_val, n_test, test_linked)
    s["admission"] = FA.admit(CM.load_config(s["cfg_path"]), s["figure_record"])
    if FST.main(fit_args(s, "rn50_gap", "0", "--smoke", "8", "--smoke-epochs", "1")) != 0:
        raise RuntimeError("synthetic smoke fit failed")
    for cell in cells:
        for fold in FIT.FITS:
            if FST.main(fit_args(s, cell, fold)) != 0:
                raise RuntimeError(f"synthetic fit {cell} {fold} failed")
    s["cells"] = tuple(cells)
    return s


def run_seed_fits(s: dict, seed: int, cells=("rn50_gap",), fits=FIT.FITS) -> None:
    """Fits of a sensitivity seed (PI FINAL 20261119-1526) through the start wrapper, after ``make_study``: a small
    multi-seed case (one cell by default), never all 48."""
    for cell in cells:
        for fold in fits:
            if FST.main(fit_args(s, cell, fold, "--seed", str(seed))) != 0:
                raise RuntimeError(f"synthetic seed-{seed} fit {cell} {fold} failed")


def train_diagnosis(n_train: int) -> dict[str, str]:
    return {f"ISIC_{SPLIT_START['train'] + k:07d}": _diagnosis(k) for k in range(n_train)}


def analyse(study: dict) -> None:
    """Stage 6: the cross-fitted train analyses of all four cells (ANALYZE_TRAIN_RECEIPT.json)."""
    import analyze_train as AT
    if AT.main(["--config", str(study["cfg_path"]), "--run-config", str(study["run_path"]), "--fit-device",
                "cpu"]) != 0:
        raise RuntimeError("synthetic train analyses failed")


def write_cfg(tmp: Path, cfg: dict, run_path: Path) -> tuple[Path, Path]:
    """A copy of a study config (e.g. with other paths); the run config is reused."""
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p, run_path


def walk_numbers(obj, path=""):
    """Yields (path, list) for every list in a JSON object (aggregate checks)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk_numbers(v, f"{path}/{k}")
    elif isinstance(obj, list):
        yield path, obj
        for i, v in enumerate(obj):
            yield from walk_numbers(v, f"{path}[{i}]")
