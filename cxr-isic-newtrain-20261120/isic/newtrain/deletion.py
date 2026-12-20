"""Deletion and insertion curves of the ISIC new training (PI FINAL 20261120-1655 items 7, 26).

The definition is new lane 2's 4x4 definition (its plan 20261120-150812Z section 1, adopted by the integrator's
answer Q1, 20261120-153530Z), applied at the grid's own resolution g (K = g^2 canvas blocks of 512 / g pixels):

* the blocks are ordered by the signed g x g attribution, descending; ties to the lowest row-major index;
* deletion replaces the top k blocks by the baseline; insertion reveals the top k blocks on the baseline; k = 0..K;
* the baseline is the zero normalised input (the ImageNet mean colour);
* the head 0 (melanoma) logit is recorded, identity view; AUC = the trapezoid over k / K;
* the two shared endpoints (the image itself and the all-baseline input) are computed once;
* a ``random`` order comparator: one fixed permutation per image from a salted SHA-256 of its row position.

The whole definition sits behind :func:`curves` and :data:`DEFINITION`; when lane 2's shared module is committed,
its function replaces this one in a single change. Exploratory, post hoc.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

RANDOM_SALT = "isic2017-newtrain1655-deletion-random|"
DEFINITION = {"source": "new lane 2 plan 20261120-150812Z section 1 (4x4), at the native grid resolution g",
              "order": "signed_attribution_descending_ties_lowest_row_major_index",
              "baseline": "zero_normalised_input_imagenet_mean", "curve_value": "head0_logit_identity_view",
              "steps": "k_0_to_K_blocks_K_g_squared", "auc": "trapezoid_over_k_over_K",
              "shared_endpoints": "computed_once", "random_order": "salted_sha256_of_row_position",
              "random_salt": RANDOM_SALT}


def attribution_order(maps: np.ndarray) -> np.ndarray:
    """(n, g, g) finite maps -> (n, g^2) block indices, descending value, ties to the lowest row-major index."""
    m = np.asarray(maps, dtype=np.float64)
    if m.ndim != 3 or m.shape[1] != m.shape[2] or not np.isfinite(m).all():
        raise ValueError("attribution maps must be finite (n, g, g)")
    flat = m.reshape(m.shape[0], -1)
    return np.argsort(-flat, axis=1, kind="stable")


def random_order(rows: np.ndarray, k_blocks: int, salt: str = RANDOM_SALT) -> np.ndarray:
    """One fixed permutation of the K blocks per image, seeded by the salted SHA-256 of its row position."""
    out = np.empty((len(rows), k_blocks), dtype=np.int64)
    for i, r in enumerate(np.asarray(rows)):
        seed = int.from_bytes(hashlib.sha256(f"{salt}{int(r)}".encode()).digest()[:8], "big")
        out[i] = np.random.default_rng(seed).permutation(k_blocks)
    return out


def block_mask(order: torch.Tensor, k: int, g: int, size: int) -> torch.Tensor:
    """(B, 1, size, size) bool: True on the top-k blocks of each image's order."""
    b = order.shape[0]
    m = torch.zeros(b, g * g, dtype=torch.bool, device=order.device)
    if k > 0:
        m.scatter_(1, order[:, :k], True)
    s = size // g
    return m.reshape(b, 1, g, g).repeat_interleave(s, dim=2).repeat_interleave(s, dim=3)


def _logit0(model, x: torch.Tensor) -> torch.Tensor:
    return model(x)[0][:, 0].double()


@torch.no_grad()
def curves(model, x: torch.Tensor, order: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``x``: (B, 3, S, S) NORMALISED inputs; ``order``: (B, K) block indices. Returns the deletion and insertion
    curves (B, K + 1) of the head 0 logit."""
    b, _, size, _ = x.shape
    k_all = g * g
    if size % g or order.shape != (b, k_all):
        raise ValueError("the canvas side must be divisible by g and every order must hold the K blocks")
    base = torch.zeros_like(x)
    full, empty = _logit0(model, x), _logit0(model, base)
    dele = torch.empty(b, k_all + 1, dtype=torch.float64, device=x.device)
    ins = torch.empty_like(dele)
    dele[:, 0], ins[:, k_all] = full, full
    dele[:, k_all], ins[:, 0] = empty, empty
    for k in range(1, k_all):
        m = block_mask(order, k, g, size)
        dele[:, k] = _logit0(model, torch.where(m, base, x))
        ins[:, k] = _logit0(model, torch.where(m, x, base))
    return dele, ins


def auc(curve: np.ndarray) -> np.ndarray:
    """Trapezoid over x = k / K of (n, K + 1) curves; a row with a non-finite value is NaN (NE)."""
    c = np.asarray(curve, dtype=np.float64)
    k_all = c.shape[1] - 1
    return ((c[:, :-1] + c[:, 1:]) / 2.0).sum(axis=1) / k_all
