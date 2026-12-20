#!/usr/bin/env python3
"""Step 3 (GPU, isolated): for one outer fold train the classifier on the fold's `fit` patients, early-stop and
calibrate on `select`, then extract matrix A, logits and calibrated probabilities for every train image, and
Grad-CAM maps of the core head for the held-out fold. Each stage is skipped when its outputs exist (resumable).

    docker compose run -d --name cxr-pilot-gpu cxr bash pilot/run_gpu_all.sh
    docker compose run --rm cxr python pilot/steps/s03_gpu_fold.py --fold 0 [--smoke]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Sampler  # noqa: E402

from cxr_pilot.common import (ensure_dirs, get_logger, hash_ids, load_config, now_utc, read_json,  # noqa: E402
                              sha256_file, write_json, write_manifest)
from cxr_pilot.model import MultiHeadResNet, normalise, set_determinism  # noqa: E402


class CanvasSet(Dataset):
    def __init__(self, npy: Path, rows: np.ndarray, y: np.ndarray, seed: int, augment: bool, scale=(0.95, 1.05)):
        self.npy, self.rows, self.y, self.seed, self.augment, self.scale = str(npy), rows, y, seed, augment, scale
        self.mm = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item):
        # the epoch travels with the index: persistent workers hold their own copy of the dataset
        k, epoch = item if isinstance(item, tuple) else (item, 0)
        if self.mm is None:
            self.mm = np.load(self.npy, mmap_mode="r")
        r = int(self.rows[k])
        x = np.array(self.mm[r], dtype=np.float32)[None]
        if self.augment:   # intensity-only augmentation (SPECIFICATION.md 8.2 step 6), seeded per epoch and row
            f = np.random.default_rng([self.seed, int(epoch), r]).uniform(*self.scale)
            x = np.clip(x * np.float32(f), 0.0, 1.0)
        return torch.from_numpy(x), torch.from_numpy(self.y[r].copy()), r


class EpochSampler(Sampler):
    """Deterministic permutation re-seeded per epoch so a resumed run replays exactly."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch = n, seed, 0

    def set_epoch(self, e: int) -> None:
        self.epoch = e

    def __iter__(self):
        perm = np.random.default_rng([self.seed, 1000 + self.epoch]).permutation(self.n)
        return iter([(int(k), self.epoch) for k in perm])

    def __len__(self) -> int:
        return self.n


def _worker_init(wid: int) -> None:
    np.random.seed(17 + wid)
    torch.manual_seed(17 + wid)


def loader(ds: Dataset, bs: int, cfg: dict, sampler=None) -> DataLoader:
    c = cfg["classifier"]
    return DataLoader(ds, batch_size=bs, sampler=sampler, shuffle=False, num_workers=c["num_workers"],
                      persistent_workers=True, prefetch_factor=c["prefetch_factor"], pin_memory=False,
                      worker_init_fn=_worker_init, drop_last=False)


@torch.no_grad()
def predict(model, dl, cfg, dev) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    im = cfg["imaging"]
    L, A, R = [], [], []
    for x, _, r in dl:
        logits, a = model(normalise(x.to(dev), im["imagenet_mean"], im["imagenet_std"]))
        L.append(logits.double().cpu().numpy()); A.append(a.float().cpu().numpy()); R.append(r.numpy())
    return np.concatenate(L), np.concatenate(A), np.concatenate(R)


def masked_bce(logits: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m = torch.isfinite(y)
    yt = torch.where(m, y, torch.zeros_like(y))
    l = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="none")
    return (l * m).sum(), m.sum()


def train(fold, cfg, coh, Y, heads, out, log, dev, smoke: bool) -> None:
    c = cfg["classifier"]
    role = coh[f"role_f{fold}"].to_numpy()
    fit_rows = np.flatnonzero(role == "fit")
    sel_rows = np.flatnonzero(role == "select")
    if smoke:
        fit_rows, sel_rows = fit_rows[:48], sel_rows[:24]
    set_determinism(c["seed"])
    npy = Path(cfg["paths"]["cache"]) / "canvas_512.npy"
    model = MultiHeadResNet(len(heads), cfg["paths"]["imagenet_v2"], cfg["imagenet_v2_sha256"],
                            cfg["paths"]["deterministic_ops"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    ds = CanvasSet(npy, fit_rows, Y, c["seed"], True, tuple(c["intensity_scale"]))
    samp = EpochSampler(len(ds), c["seed"])
    dl = loader(ds, c["microbatch"], cfg, samp)
    dl_sel = loader(CanvasSet(npy, sel_rows, Y, c["seed"], False), c["eval_batch"], cfg)
    accum = c["effective_batch"] // c["microbatch"]
    ck_last, ck_best = out / "last.pt", out / "best.pt"
    state = {"epoch": 0, "best": -np.inf, "best_epoch": -1, "bad": 0, "history": []}
    if ck_last.exists():
        ck = torch.load(ck_last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        torch.set_rng_state(ck["rng_cpu"])
        if torch.cuda.is_available() and ck["rng_cuda"] is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"])
        log.info("resumed fold %d at epoch %d (best AP %.4f at %d)", fold, state["epoch"], state["best"], state["best_epoch"])
    im = cfg["imaging"]
    max_epochs = 1 if smoke else c["max_epochs"]
    while state["epoch"] < max_epochs and state["bad"] < c["patience"]:
        e = state["epoch"]
        samp.set_epoch(e)
        model.train()
        t0, seen, tot, cnt = time.time(), 0, 0.0, 0
        opt.zero_grad(set_to_none=True)
        n_mb = len(dl)
        for k, (x, y, _) in enumerate(dl):
            group_start = (k // accum) * accum
            group_len = min(accum, n_mb - group_start)
            logits, _ = model(normalise(x.to(dev), im["imagenet_mean"], im["imagenet_std"]))
            s, m = masked_bce(logits, y.to(dev))
            loss = s / m.clamp(min=1)
            (loss / group_len).backward()
            tot += float(s.detach()); cnt += int(m); seen += x.shape[0]
            if (k + 1) % accum == 0 or k + 1 == n_mb:
                opt.step()
                opt.zero_grad(set_to_none=True)
        dt = time.time() - t0
        lg, _, rr = predict(model, dl_sel, cfg, dev)
        ysel = Y[rr, 0]
        ap = float(average_precision_score(ysel, lg[:, 0])) if 0 < ysel.sum() < len(ysel) else float("nan")
        auc = float(roc_auc_score(ysel, lg[:, 0])) if 0 < ysel.sum() < len(ysel) else float("nan")
        rec = {"epoch": e, "train_loss": tot / max(cnt, 1), "select_core_ap": ap, "select_core_auroc": auc,
               "seconds": dt, "img_per_s": seen / dt, "max_mem_reserved_gib": (torch.cuda.max_memory_reserved() / 2**30) if torch.cuda.is_available() else 0.0}
        state["history"].append(rec)
        improved = np.isfinite(ap) and ap > state["best"] + c["min_delta"]
        if improved:
            state.update(best=ap, best_epoch=e, bad=0)
            torch.save(model.state_dict(), ck_best)
        else:
            state["bad"] += 1
        state["epoch"] = e + 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state,
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, ck_last)
        log.info("fold %d epoch %2d loss %.4f select AP %.4f AUROC %.4f %.1f img/s %.2f GiB%s", fold, e,
                 rec["train_loss"], ap, auc, rec["img_per_s"], rec["max_mem_reserved_gib"], " *" if improved else "")
    write_json(out / "train_done.json", {"finished_utc": now_utc(), "fit_n": len(fit_rows), "select_n": len(sel_rows),
                                         "execution_form": model.changed, **state})


def fit_temperature(logit: np.ndarray, y: np.ndarray) -> float:
    def nll(logT):
        z = logit / np.exp(logT)
        return float(np.mean(np.logaddexp(0, z) - y * z))
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded").x))


def max_f1_threshold(p: np.ndarray, y: np.ndarray) -> float:
    best, t_best = -1.0, 0.5
    for t in np.unique(p):
        pred = p >= t
        tp = float((pred & (y == 1)).sum()); fp = float((pred & (y == 0)).sum()); fn = float((~pred & (y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0
        if f1 > best or (f1 == best and t > t_best):      # ties broken toward the larger threshold
            best, t_best = f1, float(t)
    return t_best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch, output to fold<k>_smoke")
    a = ap.parse_args()
    cfg = load_config(a.config)
    p = ensure_dirs(cfg)
    out = p["artifacts"] / (f"fold{a.fold}_smoke" if a.smoke else f"fold{a.fold}")
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"s03f{a.fold}", out / "s03.log")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device %s; torch %s", dev, torch.__version__)
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    heads = read_json(p["artifacts"] / "cohort" / "heads.json")["heads"]
    Y = coh[heads].to_numpy(dtype=np.float32)
    idx = pd.read_parquet(p["cache"] / "canvas_512_index.parquet")
    if idx["sample_id"].tolist() != coh["sample_id"].tolist() or not idx["qc_decode_ok"].all():
        raise RuntimeError("canvas cache misaligned or has decode failures")

    if not (out / "train_done.json").exists():
        train(a.fold, cfg, coh, Y, heads, out, log, dev, a.smoke)
    set_determinism(cfg["classifier"]["seed"])
    model = MultiHeadResNet(len(heads), cfg["paths"]["imagenet_v2"], cfg["imagenet_v2_sha256"],
                            cfg["paths"]["deterministic_ops"]).to(dev)
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    npy = p["cache"] / "canvas_512.npy"
    role = coh[f"role_f{a.fold}"].to_numpy()
    rows_all = np.arange(len(coh))
    if a.smoke:
        rows_all = np.concatenate([np.flatnonzero(role == r)[:16] for r in ("fit", "select", "gate", "heldout")])

    if not (out / "A.npy").exists():
        t0 = time.time()
        dl = loader(CanvasSet(npy, rows_all, Y, 0, False), cfg["classifier"]["eval_batch"], cfg)
        L, A, R = predict(model, dl, cfg, dev)
        order = np.argsort(R)
        L, A, R = L[order], A[order], R[order]
        if not np.isfinite(A).all() or A.shape[1] != 2048:
            raise RuntimeError("non-finite or wrong-width activations")
        sel = role[R] == "select"
        temps = [fit_temperature(L[sel, h], Y[R[sel], h]) for h in range(len(heads))]
        P = 1.0 / (1.0 + np.exp(-L / np.asarray(temps)[None, :]))
        t_model = max_f1_threshold(P[sel, 0], Y[R[sel], 0])
        np.save(out / "A.npy", A.astype(np.float32)); np.save(out / "logits.npy", L); np.save(out / "probs.npy", P)
        np.save(out / "rows.npy", R)
        write_json(out / "calibration.json", {"temperatures": dict(zip(heads, temps)), "t_model": t_model,
                                              "fit_on": "select", "ordered_id_sha256": hash_ids(coh["sample_id"].iloc[R])})
        log.info("extracted A for %d images in %.1fs; t_model = %.4f", len(R), time.time() - t0, t_model)

    if not (out / "gradcam_heldout.npy").exists():
        t0 = time.time()
        hrows = rows_all[role[rows_all] == "heldout"]
        dl = loader(CanvasSet(npy, hrows, Y, 0, False), 8, cfg)
        im = cfg["imaging"]
        cams, rr = [], []
        for x, _, r in dl:
            x = normalise(x.to(dev), im["imagenet_mean"], im["imagenet_std"])
            fmap, logits = model.layer4_forward(x)
            (g,) = torch.autograd.grad(logits[:, 0].sum(), fmap)
            w = g.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((w * fmap).sum(1)).detach().float().cpu().numpy()
            cams.append(cam); rr.append(r.numpy())
        cams, rr = np.concatenate(cams), np.concatenate(rr)
        order = np.argsort(rr)
        np.save(out / "gradcam_heldout.npy", cams[order].astype(np.float32)); np.save(out / "gradcam_rows.npy", rr[order])
        log.info("Grad-CAM for %d held-out images in %.1fs", len(rr), time.time() - t0)

    write_manifest(out / "MANIFEST.s03.json", cfg, f"s03_gpu_fold{a.fold}",
                   inputs={"canvas_index": sha256_file(p["cache"] / "canvas_512_index.parquet"),
                           "cohort": sha256_file(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")},
                   outputs={f.name: sha256_file(f) for f in sorted(out.glob("*.npy")) + [out / "best.pt"]},
                   extra={"smoke": a.smoke, "isolation_check": (out / "isolation_check.txt").read_text(encoding="utf-8", errors="replace")
                          if (out / "isolation_check.txt").exists() else "not recorded for this fold directory"})
    log.info("fold %d complete", a.fold)


if __name__ == "__main__":
    main()
