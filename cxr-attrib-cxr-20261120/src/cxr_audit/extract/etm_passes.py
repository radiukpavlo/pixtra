"""Perturbed forward passes for ETM (SPECIFICATION.md §10.1 "Renderer", §10.2 "Homogeneous representation and
generators"; ``configs/etm.yaml``): translation (primary) and small rotation (secondary) of the canvas with the pinned
renderer, clipped transforms rejected, horizontal flip only for the flip-consistency diagnostic (§10.5). Workstation
GPU in the study; the tests run on the CPU.

Renderer: the per-image intensity transform and a resize of the long side to exactly 480 pixels
(``cxr_audit.data.canvas.to_canvas(arr, size=480)``), centred on a zero-padded 512 x 512 canvas (16-pixel margin) with
the native-to-canvas affine map recorded; the action about (256, 256) by inverse-grid bilinear sampling
(``align_corners=False``, zero padding); then the frozen channel normalisation (3-channel replication, ``mean`` and
``std`` of the encoder's config), without refitting percentiles. A trial is rejected when the transformed content
rectangle or any reference polygon would leave the canvas. Steps are physical: ``k/512`` canvas units for ``k``
pixels, radians for rotation.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from cxr_audit.etm.core import rotate, translate
from cxr_audit.extract.latents import require_frozen_checkpoint
from cxr_audit.provenance.gating import require_partition_access

ETM_LONG_SIDE = 480
CANVAS = 512
MARGIN = (CANVAS - ETM_LONG_SIDE) // 2
FAMILIES = ("translation_x", "translation_y", "rotation")


def etm_canvas(arr: np.ndarray) -> tuple[np.ndarray, dict]:
    """(512 x 512 float32 canvas, geometry) of one decoded native image under the ETM renderer."""

    from cxr_audit.data.canvas import to_canvas

    small, geom = to_canvas(arr, size=ETM_LONG_SIDE)
    canvas = np.zeros((CANVAS, CANVAS), dtype=np.float32)
    canvas[MARGIN:MARGIN + ETM_LONG_SIDE, MARGIN:MARGIN + ETM_LONG_SIDE] = small
    ox, oy = MARGIN + geom["pad_x"], MARGIN + geom["pad_y"]
    geom = {**geom, "etm_offset_x": ox, "etm_offset_y": oy,
            "content_box": [ox, oy, ox + geom["canvas_w"], oy + geom["canvas_h"]],
            "native_to_canvas": [[geom["scale_x"], 0.0, ox], [0.0, geom["scale_y"], oy]]}
    return canvas, geom


def physical_step(family: str, amount: float) -> float:
    """Pixels to normalised canvas units (translation) or degrees to radians (rotation)."""

    if family not in FAMILIES:
        raise ValueError(f"unknown ETM family {family!r}; expected one of {FAMILIES}")
    return amount / CANVAS if family != "rotation" else float(np.deg2rad(amount))


def _theta(family: str, amount: float):
    """``affine_grid`` matrix mapping output to input normalised coordinates (the inverse action)."""

    import torch

    if family == "translation_x":
        m = [[1.0, 0.0, -2.0 * amount / CANVAS], [0.0, 1.0, 0.0]]
    elif family == "translation_y":
        m = [[1.0, 0.0, 0.0], [0.0, 1.0, -2.0 * amount / CANVAS]]
    else:
        t = np.deg2rad(amount)
        m = [[np.cos(t), np.sin(t), 0.0], [-np.sin(t), np.cos(t), 0.0]]
    return torch.tensor(m, dtype=torch.float32)


def transform_canvas(x, family: str, amount: float):
    """Apply the action (pixels or degrees) to an (N, C, 512, 512) tensor about (256, 256)."""

    import torch
    import torch.nn.functional as F

    physical_step(family, amount)
    theta = _theta(family, amount).to(x.device).expand(x.shape[0], 2, 3)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x.to(torch.float32), grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def flip_canvas(x):
    """Horizontal flip, for the §10.5 flip-consistency diagnostic only (never an augmentation or ETM action)."""

    return x.flip(-1)


def transform_points(points: np.ndarray, family: str, amount: float) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if family == "translation_x":
        return translate(pts, amount, 0.0)
    if family == "translation_y":
        return translate(pts, 0.0, amount)
    return rotate(pts, np.deg2rad(amount), (CANVAS / 2, CANVAS / 2))


def is_clipped(content_box: Sequence[float], family: str, amount: float,
               polygons: Sequence[np.ndarray] = ()) -> bool:
    """True when the content rectangle or a reference polygon would leave the canvas under the action."""

    x0, y0, x1, y1 = content_box
    shapes = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64), *polygons]
    for s in shapes:
        moved = transform_points(s, family, amount)
        if (moved < 0).any() or (moved > CANVAS).any():
            return True
    return False


def to_model_input(gray, mean: Sequence[float], std: Sequence[float]):
    """(N, 1, H, W) canvases in [0, 1] to the encoder input: 3-channel replication and the frozen normalisation."""

    import torch

    m = torch.tensor(mean, dtype=torch.float32, device=gray.device)[None, :, None, None]
    s = torch.tensor(std, dtype=torch.float32, device=gray.device)[None, :, None, None]
    return (gray.expand(-1, 3, -1, -1) - m) / s


@dataclass
class PerturbedLatents:
    family: str
    step_amount: float                 # pixels or degrees
    step_physical: float               # normalised canvas units or radians
    sample_ids: tuple[str, ...]
    a_identity: np.ndarray
    a_plus: np.ndarray
    a_minus: np.ndarray
    rejected_ids: tuple[str, ...] = ()
    checks: dict = field(default_factory=dict)

    def central_difference(self) -> np.ndarray:
        """(E9) on the reduced-free latents; the caller applies the frozen preprocessing first when required."""

        return (self.a_plus.astype(np.float64) - self.a_minus.astype(np.float64)) / (2.0 * self.step_physical)


def perturbed_latents(model, canvases: Sequence[tuple[str, object]], *, family: str, step: float, partition: str,
                      run_root: str | os.PathLike[str], fit_id: str, checkpoint_sha256: str,
                      content_boxes: dict[str, Sequence[float]], mean: Sequence[float], std: Sequence[float],
                      polygons: dict[str, Sequence[np.ndarray]] | None = None, batch_size: int = 8,
                      device: str = "cpu") -> PerturbedLatents:
    """Latents of ``g(+step) x``, ``g(-step) x`` and ``x`` for the frozen encoder; clipped trials are rejected.

    ``canvases`` yields ``(sample_id, canvas)`` with the 512 x 512 ETM canvas in [0, 1] (before normalisation).
    """

    import torch

    require_frozen_checkpoint(run_root, fit_id, checkpoint_sha256)
    require_partition_access(partition, run_root, purpose="latents")
    eps = physical_step(family, step)
    polygons = polygons or {}
    items = sorted(((str(s), c) for s, c in canvases), key=lambda t: t[0])
    if len({s for s, _ in items}) != len(items):
        raise ValueError("duplicate sample ids in the ETM input")
    keep, rejected = [], []
    for s, c in items:
        clipped = any(is_clipped(content_boxes[s], family, sign * step, polygons.get(s, ())) for sign in (1, -1))
        (rejected if clipped else keep).append((s, c))
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    was_training = model.training
    model.eval()
    torch.use_deterministic_algorithms(True, warn_only=False)                   # strict inside, never warn-only
    parts: dict[str, list[np.ndarray]] = {"0": [], "+": [], "-": []}
    try:
        with torch.no_grad():
            for start in range(0, len(keep), batch_size):
                gray = torch.stack([torch.as_tensor(c, dtype=torch.float32).reshape(1, CANVAS, CANVAS)
                                    for _, c in keep[start:start + batch_size]]).to(device)
                for key, amount in (("0", 0.0), ("+", step), ("-", -step)):
                    moved = gray if key == "0" else transform_canvas(gray, family, amount)
                    parts[key].append(model.latent(to_model_input(moved, mean, std)).float().cpu().numpy())
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])  # the caller's switch and flag
        model.train(was_training)

    def cat(key):
        return np.concatenate(parts[key]) if parts[key] else np.zeros((0, model.a_dim), dtype=np.float32)

    a0, ap, am = cat("0"), cat("+"), cat("-")
    finite = np.isfinite(a0).all(1) & np.isfinite(ap).all(1) & np.isfinite(am).all(1)
    if not finite.all():
        raise ValueError("non-finite latents in a perturbed pass")
    return PerturbedLatents(family, float(step), eps, tuple(s for s, _ in keep), a0, ap, am,
                            tuple(s for s, _ in rejected),
                            {"rejected": len(rejected), "kept": len(keep),
                             "rejection_rate": len(rejected) / len(items) if items else 0.0})
