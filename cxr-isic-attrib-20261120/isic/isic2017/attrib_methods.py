"""Attribution methods of the PI FINAL 20261120-1655 attribution benchmark (items 5, 7, 30; NEW LANE 2 plan
20261120-150812Z, accepted for code by the integrator's 20261120-153500Z). Exploratory, post hoc.

ONE module, byte-identical in the ISIC commit (isic/isic2017/attrib_methods.py) and the CXR commit
(pilot/cxr_pilot/attrib_methods.py). Pure torch and numpy: no file, path, config, logging or job-level side effect, so
other reviewed steps (the ISIC case figure, new lane 1) may import it or load it by file path.

``cell`` is the inner AuditCell-like module of both wrappers (``IsicCell.cell``, ``PrelimCell.cell``): it has
``feature_map(x)`` (the last-stage map), ``logits_from_map(fmap)`` and ``head`` (``GridBottleneckHead`` or
``GAPHead``). ``x`` is the NORMALISED model input (N, 3, S, S) with S divisible by 4; the baseline (fill) is the zero
normalised input, i.e. the ImageNet mean colour (integrator Q4). One head ``h`` is scored; labels never enter.

The methods (item 5) and their 4 x 4 maps (the common resolution of every comparison):

* ``exact``: grid heads, the exact per-cell contributions of head h (``contributions_from_latent``); GAP heads, exact
  CAM per position, block-summed to 4 x 4. Both add up, with a constant, to the logit (checked; ``ExactnessError``).
  GAP without a norm (ResNet-50): c(h, w) = w . f(h, w) / HW, constant b. GAP with the pretrained LayerNorm2d after
  the pooling (ConvNeXt-T): with p the pooled vector and s = sqrt(var_c(p) + eps) its per-image LayerNorm scale,
  c(h, w) = (w * gamma) . (f(h, w) - mean_c f(h, w)) / (HW s), constant b + w . beta. This is exact because the
  LayerNorm centring is linear in p (the channel mean of the pooled vector is the pooled channel mean) and s is one
  scalar per image.
* ``gradcam``: ReLU(sum_c mean_hw(g) A) on the last-stage map, as ``train.attribution_maps`` / ``s03``; then the 4 x 4
  block mean.
* ``gradcampp``: Grad-CAM++ closed form on the same map and gradient: alpha = g^2 / (2 g^2 + sum_hw(A) g^3) (0 where
  that denominator is 0), weights = sum_hw(alpha ReLU(g)), map = ReLU(sum_c weights A); then the 4 x 4 block mean.
* ``ig``: Integrated Gradients from the zero baseline, ``IG_STEPS`` midpoint steps, summed over the input channels;
  then 4 x 4 block sums. Completeness |sum IG - (logit(x) - logit(0))| <= ``IG_TOLERANCE`` max(1, |difference|) is
  recorded per image (a flag, never a stop).
* ``occlusion``: each of the 16 blocks replaced by the fill; attribution = logit(x) - logit(occluded).

Signed maps (exact, ig, occlusion) are aggregated to 4 x 4 BEFORE any positive part; Grad-CAM and Grad-CAM++ are ReLU
at the map resolution by definition and are then block-averaged (never interpolated).

Deletion and insertion at 4 x 4 (item 7): ``DELETION_DEFINITION`` below is the single definition (new lane 1 adopts
it verbatim, integrator 153500Z section 2).
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

GRID = 4                                     # the 4 x 4 comparison grid
N_BLOCKS = GRID * GRID
IG_STEPS = 32
IG_TOLERANCE = 0.05
EXACT_ATOL, EXACT_RTOL = 1e-4, 1e-5          # the existing grid-sum check of train.attribution_maps / s03
METHODS = ("exact", "gradcam", "gradcampp", "ig", "occlusion")
ORDERS = (*METHODS, "random")                # deletion / insertion orders; "random" is a descriptive comparator
SIGNED_METHODS = ("exact", "ig", "occlusion")
RELU_METHODS = ("gradcam", "gradcampp")
BASELINE = "zero_normalised_input"
RANDOM_SALT = "pi1655-attrib-random-order-v1"
LABEL = "Exploratory, post hoc."

DELETION_DEFINITION: dict[str, str] = {
    "grid": "4x4 equal blocks of the model input canvas (side S/4 pixels; 128 at S = 512)",
    "fill": "the zero normalised input (after the ImageNet normalisation: the ImageNet mean colour)",
    "order": "the method's signed 4x4 attribution, descending; ties to the lowest row-major block index (stable sort)",
    "curve_value": "the logit (pre-sigmoid) of the scored head; model in eval mode; identity view",
    "deletion": "x with its top k blocks replaced by the fill, k = 0..16 (k = 0 is x, k = 16 is the fill)",
    "insertion": "the fill with the top k blocks of x revealed, k = 0..16 (k = 0 is the fill, k = 16 is x)",
    "auc_axis": "k / 16 on [0, 1]; trapezoid rule over the 17 points; logit units",
    "random_order": "one permutation per image: numpy default_rng seeded by the first 8 bytes (little endian) of "
                    "SHA-256(RANDOM_SALT + newline + key)",
}


class ExactnessError(RuntimeError):
    """The exact contributions (grid or CAM) plus their constant do not equal the logit."""


# ------------------------------------------------------------------------------------------------ 4 x 4 reductions
def _blocks(m: np.ndarray, r: int) -> tuple[np.ndarray, int]:
    s = m.shape[-1]
    if m.shape[-2] != s or s % r:
        raise ValueError("a map must be square with a side divisible by the grid")
    f = s // r
    return m.reshape(*m.shape[:-2], r, f, r, f), f


def block_sum(m: np.ndarray, r: int = GRID) -> np.ndarray:
    """(..., s, s) -> (..., r, r) exact block sums."""
    b, _ = _blocks(np.asarray(m), r)
    return b.sum(axis=(-3, -1))


def block_mean(m: np.ndarray, r: int = GRID) -> np.ndarray:
    """(..., s, s) -> (..., r, r) exact block means (never interpolated)."""
    b, _ = _blocks(np.asarray(m), r)
    return b.mean(axis=(-3, -1))


def to_grid(method: str, native: np.ndarray) -> np.ndarray:
    """The 4 x 4 map of ``method`` from its native map (signed: block sums; ReLU methods: block means)."""
    native = np.asarray(native, dtype=np.float64)
    if native.shape[-1] == GRID and method in SIGNED_METHODS:
        return native
    if method in SIGNED_METHODS:
        return block_sum(native)
    if method in RELU_METHODS:
        return block_mean(native)
    raise KeyError(method)


def normalised_positive(m4: np.ndarray) -> np.ndarray:
    """Each map's positive part divided by its positive mass (item 16 aggregate grids); zero mass -> NaN (NE)."""
    pos = np.maximum(np.asarray(m4, dtype=np.float64), 0.0)
    tot = pos.sum(axis=(-2, -1), keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, pos / np.where(tot > 0, tot, 1.0), np.nan)


# ------------------------------------------------------------------------------------------------ exact
def is_grid_head(head) -> bool:
    return hasattr(head, "contributions_from_latent")


def exact_native(cell, fmap: torch.Tensor, h: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(contributions (N, r, r) at the head's native resolution, constant (N,)) of head ``h``; no gradient."""
    head = cell.head
    with torch.no_grad():
        if is_grid_head(head):
            ct = head.contributions_from_latent(head.latent(fmap))[:, h]
            return ct, head.linear.bias[h].expand(ct.shape[0])
        n, c, hh, ww = fmap.shape                                # exact CAM in float64 (the sum check is FP32-tight)
        f64 = fmap.double()
        w, b = head.linear.weight[h].double(), head.linear.bias[h].double()
        norm = getattr(head, "norm", None)
        if norm is None:
            ct = torch.einsum("nchw,c->nhw", f64, w) / (hh * ww)
            return ct, b.expand(n)
        if type(norm).__name__ != "LayerNorm2d" or tuple(norm.normalized_shape) != (c,):
            raise TypeError("exact CAM supports a GAP head with no norm or a channel LayerNorm2d only")
        pooled = f64.mean(dim=(2, 3))
        s = torch.sqrt(pooled.var(dim=1, unbiased=False) + norm.eps)
        centred = f64 - f64.mean(dim=1, keepdim=True)
        ct = torch.einsum("nchw,c->nhw", centred, w * norm.weight.double()) / (hh * ww * s[:, None, None])
        return ct, (b + (w * norm.bias.double()).sum()).expand(n)


def check_exact(ct: torch.Tensor, const: torch.Tensor, logit: torch.Tensor) -> None:
    total = (ct.sum(dim=(-2, -1)) + const).double()
    if not torch.allclose(total, logit.double(), atol=EXACT_ATOL, rtol=EXACT_RTOL):
        raise ExactnessError("the exact contributions do not add up to the logit")


# ------------------------------------------------------------------------------------------------ gradient maps
def gradient_maps(cell, fmap: torch.Tensor, h: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(Grad-CAM, Grad-CAM++, logits of head h) on the last-stage map; one gradient of the head only."""
    f = fmap.detach().requires_grad_(True)
    logits = cell.logits_from_map(f)
    (g,) = torch.autograd.grad(logits[:, h].sum(), f)
    f, g = f.detach(), g.detach()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * f).sum(1))
    g2 = g * g
    denom = 2 * g2 + f.sum(dim=(2, 3), keepdim=True) * g2 * g
    nz = denom != 0
    alpha = torch.where(nz, g2 / torch.where(nz, denom, torch.ones_like(denom)), torch.zeros_like(denom))
    wpp = (alpha * torch.relu(g)).sum(dim=(2, 3), keepdim=True)
    campp = torch.relu((wpp * f).sum(1))
    return cam, campp, logits.detach()[:, h]


# ------------------------------------------------------------------------------------------------ input methods
def head_logits(cell, xs: torch.Tensor, h: int, batch: int) -> np.ndarray:
    """Head-h logits of a stack of inputs, in chunks of ``batch`` (float64)."""
    out = []
    with torch.no_grad():
        for i in range(0, xs.shape[0], batch):
            out.append(cell.logits_from_map(cell.feature_map(xs[i:i + batch]))[:, h].double().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def integrated_gradients(cell, xi: torch.Tensor, h: int, batch: int, steps: int = IG_STEPS) -> np.ndarray:
    """IG of ONE input (3, S, S) from the zero baseline with ``steps`` midpoint steps, summed over channels: (S, S)."""
    alphas = (torch.arange(steps, dtype=xi.dtype, device=xi.device) + 0.5) / steps
    acc = torch.zeros_like(xi)
    for i in range(0, steps, batch):
        xa = (alphas[i:i + batch, None, None, None] * xi[None]).requires_grad_(True)
        out = cell.logits_from_map(cell.feature_map(xa))[:, h]
        (g,) = torch.autograd.grad(out.sum(), xa)
        acc += g.detach().sum(0)
    return (xi * acc / steps).sum(0).double().cpu().numpy()


def keep_masks(keep4: torch.Tensor, side: int) -> torch.Tensor:
    """(K, 4, 4) bool -> (K, side, side): True keeps the input block, False puts the fill."""
    f = side // GRID
    return keep4.repeat_interleave(f, dim=-2).repeat_interleave(f, dim=-1)


def compose(xi: torch.Tensor, keep4: torch.Tensor) -> torch.Tensor:
    """(K, 3, S, S): ``xi`` where ``keep4`` holds, the zero fill elsewhere."""
    m = keep_masks(keep4, xi.shape[-1]).to(xi.device)
    return torch.where(m[:, None], xi[None], torch.zeros_like(xi)[None])


def _one_hot_blocks(device) -> torch.Tensor:
    return torch.eye(N_BLOCKS, dtype=torch.bool, device=device).reshape(N_BLOCKS, GRID, GRID)


def occlusion(cell, xi: torch.Tensor, h: int, fwd_batch: int, logit_x: float) -> np.ndarray:
    """(4, 4): logit(x) - logit(x with that block replaced by the fill)."""
    occ = head_logits(cell, compose(xi, ~_one_hot_blocks(xi.device)), h, fwd_batch)
    return (logit_x - occ).reshape(GRID, GRID)


def block_order(m4: np.ndarray) -> np.ndarray:
    """The 16 block indices by the signed attribution, descending, ties to the lowest row-major index."""
    return np.argsort(-np.asarray(m4, dtype=np.float64).reshape(-1), kind="stable")


def random_order(key: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256((RANDOM_SALT + "\n" + key).encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(seed).permutation(N_BLOCKS)


def curves(cell, xi: torch.Tensor, order: np.ndarray, h: int, fwd_batch: int, logit_x: float,
           logit_fill: float) -> tuple[np.ndarray, np.ndarray]:
    """(deletion (17,), insertion (17,)) head-h logits; the endpoints are the given logit(x) and logit(fill)."""
    rank = np.empty(N_BLOCKS, dtype=np.int64)
    rank[np.asarray(order)] = np.arange(N_BLOCKS)
    k = np.arange(1, N_BLOCKS)[:, None]
    top = torch.from_numpy((rank[None, :] < k).reshape(-1, GRID, GRID)).to(xi.device)      # (15, 4, 4)
    mid = head_logits(cell, compose(xi, torch.cat([~top, top])), h, fwd_batch)
    dele = np.concatenate([[logit_x], mid[:N_BLOCKS - 1], [logit_fill]])
    ins = np.concatenate([[logit_fill], mid[N_BLOCKS - 1:], [logit_x]])
    return dele, ins


def auc(curve: np.ndarray) -> float:
    """Trapezoid area over k / 16, k = 0..16."""
    c = np.asarray(curve, dtype=np.float64)
    return float((c[:-1] + c[1:]).sum() / 2.0 / (len(c) - 1))


# ------------------------------------------------------------------------------------------------ one batch
def attribute(cell, x: torch.Tensor, h: int, keys: list[str], batch: int, fwd_batch: int | None = None,
              ig_steps: int = IG_STEPS) -> dict:
    """Every method, map and curve of head ``h`` for a batch of normalised inputs ``x`` (N, 3, S, S); ``keys`` name
    the images for the random order; ``batch`` chunks the IG backward passes, ``fwd_batch`` (default ``batch``) the
    gradient-free forwards. Returns numpy arrays (the caller keeps them in memory or on its own volume):

    ``maps4`` {method: (N, 4, 4)}; ``gradcam16`` / ``gradcampp16`` / ``exact_native`` (native maps); ``deletion`` and
    ``insertion`` {order: (N, 17)}; ``del_auc`` / ``ins_auc`` {order: (N,)}; ``logit``, ``logit_fill``, ``ig_gap``,
    ``ig_over`` (N,). Raises ``ExactnessError`` when the exact decomposition fails."""
    if x.dim() != 4 or x.shape[1] != 3 or x.shape[-1] != x.shape[-2] or x.shape[-1] % GRID:
        raise ValueError("expected normalised inputs (N, 3, S, S) with S divisible by 4")
    if len(keys) != x.shape[0]:
        raise ValueError("one key per image")
    n, fb = x.shape[0], int(fwd_batch or batch)
    with torch.no_grad():
        fmap = cell.feature_map(x)
    cam, campp, logit_t = gradient_maps(cell, fmap, h)
    ct, const = exact_native(cell, fmap, h)
    check_exact(ct, const, logit_t)
    logit = logit_t.double().cpu().numpy()
    fill = head_logits(cell, torch.zeros_like(x[:1]), h, 1)[0]
    native = {"exact": ct.double().cpu().numpy(), "gradcam": cam.double().cpu().numpy(),
              "gradcampp": campp.double().cpu().numpy()}
    ig = np.stack([integrated_gradients(cell, x[i], h, batch, ig_steps) for i in range(n)])
    gap = np.abs(ig.sum(axis=(-2, -1)) - (logit - fill))
    occ = np.stack([occlusion(cell, x[i], h, fb, float(logit[i])) for i in range(n)])
    maps4 = {"exact": to_grid("exact", native["exact"]), "gradcam": to_grid("gradcam", native["gradcam"]),
             "gradcampp": to_grid("gradcampp", native["gradcampp"]), "ig": to_grid("ig", ig), "occlusion": occ}
    dele = {o: np.full((n, N_BLOCKS + 1), np.nan) for o in ORDERS}
    ins = {o: np.full((n, N_BLOCKS + 1), np.nan) for o in ORDERS}
    for i in range(n):
        for o in ORDERS:
            if o == "random":
                order = random_order(keys[i])
            elif np.isfinite(maps4[o][i]).all():
                order = block_order(maps4[o][i])
            else:
                continue                                         # a non-finite map has no curve (NE)
            dele[o][i], ins[o][i] = curves(cell, x[i], order, h, fb, float(logit[i]), float(fill))
    return {"maps4": maps4, "gradcam16": native["gradcam"], "gradcampp16": native["gradcampp"],
            "exact_native": native["exact"], "deletion": dele, "insertion": ins,
            "del_auc": {o: np.array([auc(c) if np.isfinite(c).all() else np.nan for c in dele[o]]) for o in ORDERS},
            "ins_auc": {o: np.array([auc(c) if np.isfinite(c).all() else np.nan for c in ins[o]]) for o in ORDERS},
            "logit": logit, "logit_fill": np.full(n, fill), "ig_gap": gap,
            "ig_over": gap > IG_TOLERANCE * np.maximum(1.0, np.abs(logit - fill))}
