"""The read guard of the ISIC new training (PI FINAL 20261120-1655 item 13): the ISIC test split is never read again,
and no validation image, label or result is read; only the label-free cross-split audit record and pairs file are
opened at fit admission, through the frozen loader. Three layers:

1. **An allowlist, not a denylist.** Every path inside a study data root (the main config's ``paths.*`` and the new
   output tree) is denied unless it is on the allowlist: the train cache files the main fit step reads, the main
   study's TRAIN fold-fit folders (artifacts and ckpt, folds 0-4 of every seed; out-of-fold training outputs), the
   two microbatch choice files, the two weight files, the main study's cross-fitted TRAIN aggregates of its four cells
   (for the comparator check), and the new output tree of the run's seed (the only place that may be written). The code
   folder of this checkout is readable. Paths outside the data roots (libraries, temporary folders) are not judged.
   **Seeds 2-3 (PI FINAL 20261121-0646):** their tree is the fresh subtree ``<new root>/seeds23_attempt2``
   (:func:`new_tree`, attempt 2); a seed 2-3 guard admits reads and writes in the new output tree only inside it, so
   attempt 1's paths (``<new root>/{logs,artifacts,ckpt,results}/...``) and seed 1's new outputs refuse.
2. **A Python audit hook** (``sys.addaudithook``, installed once, inactive until ``activated``): ``open``,
   ``os.listdir``, ``os.scandir`` and the file-changing ``os`` events are checked against the allowlist; a denied
   path raises :class:`TestSplitGuardStop` before the file is opened. The message never names the path (a path can
   hold an image identifier); the denied paths are kept in memory only, for the tests.
3. **Reads below the hook** (pyarrow opens files in C++) go only through :func:`read_parquet`, which checks first; the
   new modules read files only through the helpers here (a static test proves it).

Exploratory, post hoc.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRAIN_CACHE_FILES = ("train_index.parquet", "train_canvas_512.npy", "train_lesion_cov64.npy",
                     "train_pattern_cov64.npy", "train_B.parquet", "train_geometry.parquet", "train_qc.parquet",
                     "train_dhash_d4.npy", "train_centre_hits.npy", "CACHE_RECEIPT_train.json",
                     "CROSS_SPLIT_AUDIT_validation.json", "cross_split_links_validation.parquet")
MAIN_CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
MAIN_BACKBONES = ("convnext_tiny", "resnet50")
SEEDS = (1, 2, 3)
N_OUTER = 5
SEEDS23_ATTEMPT = 2                       # PI FINAL 20261121-0646: the attempt of seeds 2-3 this code runs
SEEDS23_TREE = "seeds23_attempt2"         # its fresh subtree of the new root; = submit_newtrain.py SEEDS23_TREE
_WRITE_EVENTS = ("os.rename", "os.remove", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod", "os.link",
                 "os.symlink", "shutil.rmtree", "shutil.move", "shutil.copyfile")


class TestSplitGuardStop(RuntimeError):
    """A path inside a study data root that is not on the new training's allowlist."""

    __test__ = False                       # not a pytest test class


def _norm(p) -> str:
    return os.path.normcase(os.path.abspath(os.fsdecode(os.fspath(p))))


def _under(p: str, d: str) -> bool:
    return p == d or p.startswith(d.rstrip(os.sep) + os.sep)


class Guard:
    def __init__(self, roots, read_files, read_dirs, write_dirs) -> None:
        self.roots = sorted({_norm(r) for r in roots})
        self.read_files = {_norm(f) for f in read_files}
        self.read_dirs = sorted({_norm(d) for d in read_dirs})
        self.write_dirs = sorted({_norm(d) for d in write_dirs})
        self.denied: list[tuple[str, str]] = []          # (kind, path): memory only, never written or logged
        self.checked = 0

    def judged(self, p: str) -> bool:
        return any(_under(p, r) for r in self.roots) and not _under(p, _norm(REPO))

    def allowed(self, path, kind: str) -> bool:
        """``kind``: read, write or list."""
        p = _norm(path)
        if not self.judged(p):
            return True
        self.checked += 1
        if any(_under(p, d) for d in self.write_dirs):
            return True
        if kind == "write":
            return False
        if kind == "list":
            return any(_under(p, d) for d in self.read_dirs)
        return p in self.read_files or any(_under(p, d) for d in self.read_dirs)

    def check(self, path, kind: str) -> None:
        if not self.allowed(path, kind):
            self.denied.append((kind, _norm(path)))
            raise TestSplitGuardStop(f"TEST_SPLIT_GUARD: a {kind} of a path inside a study data root that is not on "
                                     "the new training's allowlist was refused (path not shown)")


_STATE = threading.local()
_ACTIVE: list[Guard] = []
_INSTALLED = [False]


def _paths(args) -> list:
    return [a for a in args if isinstance(a, (str, bytes, os.PathLike))]


def _hook(event: str, args) -> None:
    if not _ACTIVE or getattr(_STATE, "busy", False):
        return
    if event != "open" and event not in ("os.listdir", "os.scandir") and event not in _WRITE_EVENTS:
        return
    g = _ACTIVE[-1]
    _STATE.busy = True
    try:
        if event == "open":
            path, mode, flags = (list(args) + [None, None, None])[:3]
            if not isinstance(path, (str, bytes, os.PathLike)):
                return
            if isinstance(mode, str):
                write = any(c in mode for c in "wax+")
            else:
                w = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
                write = bool((flags or 0) & w)
            g.check(path, "write" if write else "read")
        elif event in ("os.listdir", "os.scandir"):
            for p in _paths(args[:1]):
                g.check(p, "list")
        else:
            for p in _paths(args):
                g.check(p, "write")
    finally:
        _STATE.busy = False


def install() -> None:
    if not _INSTALLED[0]:
        sys.addaudithook(_hook)
        _INSTALLED[0] = True


@contextlib.contextmanager
def activated(guard: Guard):
    """Install the hook (once per process) and make ``guard`` the active guard inside the block."""
    install()
    _ACTIVE.append(guard)
    try:
        yield guard
    finally:
        _ACTIVE.pop()


def active() -> Guard | None:
    return _ACTIVE[-1] if _ACTIVE else None


def require_active() -> Guard:
    g = active()
    if g is None:
        raise TestSplitGuardStop("TEST_SPLIT_GUARD: the new training runs only with its read guard active")
    return g


def new_tree(ncfg: dict, seed: int) -> Path:
    """The new output tree of a seed: seed 1 the new root; seeds 2-3 attempt 2's subtree ``<new root>/seeds23_attempt2``
    (never equal to or inside a folder of seed 1 or attempt 1)."""
    root = Path(ncfg["paths"]["root"])
    if seed not in SEEDS:
        raise ValueError(f"seed {seed!r} is not one of {list(SEEDS)}")
    return root if seed == SEEDS[0] else root / SEEDS23_TREE


def build_guard(cfg: dict, ncfg: dict, seed: int | None = None) -> Guard:
    """The allowlist of the new training from the main config (``cfg``) and the new config (``ncfg``). With ``seed`` 2
    or 3 the writable (and, in the new tree, readable) folder is that seed's attempt-2 tree only; with seed 1 or none,
    the whole new tree (unchanged)."""
    p = cfg["paths"]
    new_root = Path(ncfg["paths"]["root"])
    roots = [p[k] for k in ("root", "raw", "extracted", "cache", "weights", "artifacts", "ckpt", "results")] + [
        new_root]
    cache, art, ck, res = (Path(p[k]) for k in ("cache", "artifacts", "ckpt", "results"))
    files = [cache / f for f in TRAIN_CACHE_FILES]
    files += [Path(p["weights"]) / w["file"] for w in cfg["classifier"]["weights"].values()]
    files += [ck / f"microbatch_choice_{bb}.json" for bb in MAIN_BACKBONES]
    files += [res / "train_analysis" / f"{c}.json" for c in MAIN_CELLS]
    files += [res / "seed_sensitivity" / f"seed{s}" / f"{c}.json" for s in SEEDS[1:] for c in MAIN_CELLS]
    dirs = []
    for c in MAIN_CELLS:
        for k in range(N_OUTER):
            dirs += [art / c / f"fold{k}", ck / c / f"fold{k}"]
            dirs += [base / c / f"seed{s}" / f"fold{k}" for s in SEEDS[1:] for base in (art, ck)]
    dirs.append(REPO)
    return Guard(roots, files, dirs, [new_root if seed is None else new_tree(ncfg, seed)])


# ------------------------------------------------------------------------------------------------ guarded readers
def checked(path, kind: str = "read") -> Path:
    """Checks ``path`` against the active guard (refuses when none is active) and returns it."""
    require_active().check(path, kind)
    return Path(path)


def read_parquet(path):
    import pandas as pd
    return pd.read_parquet(checked(path))


def np_load(path, mmap_mode: str | None = None):
    import numpy as np
    return np.load(checked(path), mmap_mode=mmap_mode)


def torch_load(path, weights_only: bool = True):
    import torch
    return torch.load(checked(path), map_location="cpu", weights_only=weights_only)


def read_json(path):
    return json.loads(checked(path).read_text(encoding="utf-8"))


def exclusive_write_json(path, obj) -> None:
    """Create ``path`` (never overwrite): the start and submission records."""
    p = checked(path, "write")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
