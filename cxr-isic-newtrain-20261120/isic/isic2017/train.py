"""Training, inference and attribution library of the ISIC fit step. PORTED from the pilot (integrator decision O1,
20261119-073245Z: never import pilot/); each piece names its source at commit 6a0dbecf. The model cells are built by
the reviewed v4 factory ``cxr_audit.models.factory.build_cell`` (a read-only, side-effect-free import of src/; listed
in the increment 2 return) from the hash-pinned ImageNet weights. Exploratory, not pre-registered.

Changes against the CXR source, all from the ISIC design plan: RGB uint8 canvases (no grey replication, divide by
255); the dihedral group D4 plus the intensity factor as training augmentation; a cooperative requeue flag
(SIGUSR1/SIGTERM) that aborts the running epoch so the job resumes from the last epoch checkpoint.
"""
from __future__ import annotations

import signal
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

CELL_IDS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
REQUEUE_EXIT = 99           # the job wrapper turns this exit code into `scontrol requeue`
D4_ORDER = 8


class RequeueRequested(Exception):
    """Raised inside a stage when SIGUSR1/SIGTERM arrived; nothing of the running epoch or stage is kept."""


class RequeueFlag:
    """Sets a flag on SIGUSR1 (Slurm ``--signal``) and SIGTERM; the training and extraction loops poll it."""

    def __init__(self) -> None:
        self.set = False

    def install(self) -> RequeueFlag:
        for name in ("SIGUSR1", "SIGTERM"):
            sig = getattr(signal, name, None)
            if sig is not None:
                signal.signal(sig, self._handler)
        return self

    def _handler(self, signum, frame) -> None:
        self.set = True

    def check(self) -> None:
        if self.set:
            raise RequeueRequested()


NO_FLAG = RequeueFlag()


# ------------------------------------------------------------------------------------------------ geometry of D4
def d4_numpy(x: np.ndarray, k: int) -> np.ndarray:
    """Element k (0-7) of D4 on an (H, W, ...) array: rotation by k mod 4 quarter turns (counter-clockwise), then a
    left-right reflection when k >= 4. Square canvases map onto themselves exactly (no interpolation)."""
    if not 0 <= k < D4_ORDER:
        raise ValueError("k must be in 0..7")
    out = np.rot90(x, k % 4, axes=(0, 1))
    if k >= 4:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def d4_torch(x: torch.Tensor, k: int) -> torch.Tensor:
    """The same element on an (N, C, H, W) tensor (dims 2, 3 = H, W)."""
    if not 0 <= k < D4_ORDER:
        raise ValueError("k must be in 0..7")
    out = torch.rot90(x, k % 4, dims=(2, 3))
    return torch.flip(out, dims=(3,)) if k >= 4 else out


# ------------------------------------------------------------------------------------------------ data
class CanvasRGBSet(Dataset):
    """Ported from pilot/steps/s03_gpu_fold.py CanvasSet (6a0dbecf): uint8 RGB canvases (N, S, S, 3) instead of float
    grey canvases. Augmentation, seeded per (seed, epoch, row): a D4 element and an intensity factor."""

    def __init__(self, npy: Path, rows: np.ndarray, y: np.ndarray, seed: int, augment: bool,
                 scale: tuple[float, float] = (0.95, 1.05), d4: bool = True):
        self.npy, self.rows, self.y, self.seed = str(npy), np.asarray(rows), y, seed
        self.augment, self.scale, self.d4 = augment, scale, d4
        self.mm = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item):
        k, epoch = item if isinstance(item, tuple) else (item, 0)
        if self.mm is None:
            self.mm = np.load(self.npy, mmap_mode="r")
        r = int(self.rows[k])
        x = np.asarray(self.mm[r], dtype=np.float32) / np.float32(255.0)
        if self.augment:
            rng = np.random.default_rng([self.seed, int(epoch), r])
            g = int(rng.integers(D4_ORDER)) if self.d4 else 0
            f = rng.uniform(*self.scale)
            x = np.clip(d4_numpy(x, g) * np.float32(f), 0.0, 1.0)
        x = np.ascontiguousarray(x.transpose(2, 0, 1))
        return torch.from_numpy(x), torch.from_numpy(self.y[r].copy()), r


class EpochSampler(Sampler):
    """Ported from pilot/steps/s03_gpu_fold.py EpochSampler (6a0dbecf): a permutation re-seeded per epoch."""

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


def loader(ds: Dataset, bs: int, run: dict, sampler=None) -> DataLoader:
    """Ported from pilot/steps/s03_gpu_fold.py loader (6a0dbecf); ``num_workers`` 0 is allowed (tests)."""
    nw = int(run["num_workers"])
    kw = {"persistent_workers": True, "prefetch_factor": int(run["prefetch_factor"])} if nw > 0 else {}
    return DataLoader(ds, batch_size=bs, sampler=sampler, shuffle=False, num_workers=nw, pin_memory=False,
                      worker_init_fn=_worker_init, drop_last=False, **kw)


# ------------------------------------------------------------------------------------------------ model
def set_determinism(seed: int) -> None:
    """Ported from pilot/cxr_pilot/model.py set_determinism (6a0dbecf)."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def normalise_rgb(x: torch.Tensor, mean, std) -> torch.Tensor:
    """Ported from pilot/cxr_pilot/model.py normalise (6a0dbecf): (N, 3, H, W) in [0, 1], three real channels."""
    if x.dim() != 4 or x.shape[1] != 3:
        raise ValueError(f"expected (N, 3, H, W), got {tuple(x.shape)}")
    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


class IsicCell(nn.Module):
    """Ported from pilot/cxr_pilot/prelim.py PrelimCell (6a0dbecf): wraps an ``AuditCell``; forward -> (logits, A)."""

    def __init__(self, cell: nn.Module) -> None:
        super().__init__()
        self.cell = cell

    @property
    def cell_id(self) -> str:
        return self.cell.cell_id

    @property
    def a_dim(self) -> int:
        return self.cell.a_dim

    @property
    def is_grid(self) -> bool:
        return self.cell.spec.bottleneck == "grid"

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, logits = self.cell.latent_and_logits(x)
        return logits, a

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.cell.feature_map(x)

    def logits_from_map(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.cell.logits_from_map(fmap)

    def contributions_from_map(self, fmap: torch.Tensor) -> torch.Tensor:
        if not self.is_grid:
            raise TypeError(f"{self.cell_id}: exact grid attribution needs a grid cell")
        head = self.cell.head
        return head.contributions_from_latent(head.latent(fmap))


def backbone_of(cell_id: str) -> str:
    from cxr_audit.models.factory import CELLS
    return CELLS[cell_id].backbone


def build_isic_cell(cell_id: str, n_heads: int, weights_path: str | Path, weights_sha256: str,
                    stochastic_depth_prob: float = 0.1) -> IsicCell:
    """ImageNet initialisation (FINAL item 6): ``build_cell`` verifies the weight file's SHA-256 against
    ``weights_sha256`` before loading it (WeightsHashMismatch otherwise). ResNet-50 uses the factory's default
    deterministic execution form."""
    from cxr_audit.models.factory import build_cell

    if cell_id not in CELL_IDS:
        raise KeyError(f"unknown cell {cell_id!r}; expected one of {CELL_IDS}")
    if not weights_sha256:
        raise ValueError("an ImageNet weight file needs its pinned SHA-256")
    return IsicCell(build_cell(cell_id, n_heads, weights_path, weights_sha256=weights_sha256,
                               stochastic_depth_prob=stochastic_depth_prob))


def reinit_(module: nn.Module) -> None:
    """Ported from pilot/cxr_pilot/prelim.py reinit_ (6a0dbecf): cascading model-randomisation control."""
    for m in module.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    for name, p in module.named_parameters():
        if name.endswith("layer_scale"):
            with torch.no_grad():
                p.fill_(1e-6)


def last_stage(cell: IsicCell) -> nn.Module:
    """Ported from pilot/cxr_pilot/prelim.py last_stage (6a0dbecf): ResNet-50 ``layer4``; ConvNeXt-T ``features[7]``."""
    trunk = cell.cell.trunk
    if hasattr(trunk, "layer4"):
        return trunk.layer4
    return trunk.features[7]


# ------------------------------------------------------------------------------------------------ loss, calibration
def masked_bce(logits: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ported from pilot/steps/s03_gpu_fold.py masked_bce (6a0dbecf): (sum of losses over observed labels, count)."""
    m = torch.isfinite(y)
    yt = torch.where(m, y, torch.zeros_like(y))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="none")
    return (loss * m).sum(), m.sum()


def fit_temperature(logit: np.ndarray, y: np.ndarray) -> float:
    """Ported from pilot/steps/s03_gpu_fold.py fit_temperature (6a0dbecf): NLL-optimal T in [0.05, 20]."""
    from scipy.optimize import minimize_scalar

    def nll(log_t):
        z = logit / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - y * z))
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded").x))


def max_f1_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """Ported from pilot/steps/s03_gpu_fold.py max_f1_threshold (6a0dbecf); ties go to the larger threshold."""
    best, t_best = -1.0, 0.5
    for t in np.unique(p):
        pred = p >= t
        tp = float((pred & (y == 1)).sum())
        fp = float((pred & (y == 0)).sum())
        fn = float((~pred & (y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0
        if f1 > best or (f1 == best and t > t_best):
            best, t_best = f1, float(t)
    return t_best


# ------------------------------------------------------------------------------------------------ inference
@torch.no_grad()
def predict(model, dl, im: dict, dev, flag: RequeueFlag = NO_FLAG, tta: bool = False):
    """Ported from pilot/steps/s03_gpu_fold.py predict (6a0dbecf). Returns (logits float64, A float32, rows). With
    ``tta`` the logits are the mean over the 8 D4 views; A always comes from the identity view (design plan 11)."""
    model.eval()
    L, A, R = [], [], []
    for x, _, r in dl:
        flag.check()
        x = normalise_rgb(x.to(dev), im["imagenet_mean"], im["imagenet_std"])
        logits, a = model(x)
        if tta:
            logits = torch.stack([model(d4_torch(x, k))[0] for k in range(D4_ORDER)]).mean(0)
        L.append(logits.double().cpu().numpy())
        A.append(a.float().cpu().numpy())
        R.append(r.numpy())
    return np.concatenate(L), np.concatenate(A), np.concatenate(R)


def attribution_maps(model, rows, npy, Y, im: dict, run: dict, dev, bs: int, flag: RequeueFlag = NO_FLAG):
    """Ported from pilot/steps/s03_prelim_fold.py attribution_maps (6a0dbecf): Grad-CAM of the core head (head 0,
    melanoma) on the last-stage map and, for grid cells, the exact per-cell contributions of head 0 (checked to add up
    to the logit). Identity view only."""
    dl = loader(CanvasRGBSet(npy, rows, Y, 0, False), bs, run)
    cams, contribs, rr = [], [], []
    for x, _, r in dl:
        flag.check()
        x = normalise_rgb(x.to(dev), im["imagenet_mean"], im["imagenet_std"])
        with torch.no_grad():
            fmap = model.feature_map(x)
        fmap = fmap.detach().requires_grad_(True)
        logits = model.logits_from_map(fmap)
        (g,) = torch.autograd.grad(logits[:, 0].sum(), fmap)
        w = g.mean(dim=(2, 3), keepdim=True)
        cams.append(torch.relu((w * fmap).sum(1)).detach().float().cpu().numpy())
        if model.is_grid:
            with torch.no_grad():
                ct = model.contributions_from_map(fmap.detach())[:, 0]
                bias = model.cell.head.linear.bias[0]
                if not torch.allclose(ct.sum(dim=(-2, -1)) + bias, logits[:, 0].detach(), atol=1e-4, rtol=1e-5):
                    raise RuntimeError("grid contributions do not add up to the core logit")
            contribs.append(ct.float().cpu().numpy())
        rr.append(r.numpy())
    if not rr:
        empty = np.zeros((0, 16, 16), np.float32)
        return empty, (np.zeros((0, 4, 4), np.float32) if model.is_grid else None), np.zeros(0, np.int64)
    rr = np.concatenate(rr)
    order = np.argsort(rr)
    cams = np.concatenate(cams)[order].astype(np.float32)
    ct = np.concatenate(contribs)[order].astype(np.float32) if model.is_grid else None
    return cams, ct, rr[order]
