"""ETM renderer and perturbed passes (SPECIFICATION.md §10.1-§10.2) on synthetic canvases and a tiny encoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import deterministic_state
from torch import nn

from cxr_audit.etm import core
from cxr_audit.extract import etm_passes as ep
from cxr_audit.models.factory import ALL_CELLS, AuditCell
from cxr_audit.models.heads import GridBottleneckHead
from cxr_audit.provenance import gating

H = "a" * 64
FIT = "S06-cnxt_grid-s17-lr1e-04"                     # the selected S06 fit: the seed-17 full-train encoder


class Pool(nn.Module):
    """A 512-pixel canvas to the 16 x 16 map the grid head needs."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)

    def forward(self, x):
        return self.conv(nn.functional.avg_pool2d(x, 32))


def tiny_grid_model():
    torch.manual_seed(0)
    return AuditCell(ALL_CELLS["cnxt_grid"], Pool(), GridBottleneckHead(4, 2)).eval()


def test_renderer_places_a_480_long_side_on_the_512_canvas():
    arr = np.tile(np.linspace(0, 255, 300, dtype=np.uint8), (200, 1))
    canvas, geom = ep.etm_canvas(arr)
    assert canvas.shape == (512, 512) and geom["canvas_w"] == 480 and geom["canvas_h"] == 320
    x0, y0, x1, y1 = geom["content_box"]
    assert (x0, x1) == (16, 496) and (y0, y1) == (96, 416)
    assert canvas[:, :16].max() == 0 and canvas[y0:y1, x0:x1].max() > 0


def test_translation_moves_content_by_whole_pixels_and_rotation_matches_the_polygon_action():
    x = torch.zeros(1, 1, 512, 512)
    x[..., 200:240, 100:180] = 1.0
    moved = ep.transform_canvas(x, "translation_x", 2)
    assert torch.allclose(moved[..., 200:240, 102:182], x[..., 200:240, 100:180], atol=1e-6)
    rot = ep.transform_canvas(x, "rotation", 1.0)[0, 0].numpy().astype(np.float64)
    ys, xs = np.mgrid[0:512, 0:512] + 0.5
    cx, cy = (rot * xs).sum() / rot.sum(), (rot * ys).sum() / rot.sum()
    poly = np.array([[100, 200], [180, 200], [180, 240], [100, 240]], dtype=float)
    expected = core.homogeneous_vector(ep.transform_points(poly, "rotation", 1.0)) * 512
    assert cx == pytest.approx(expected[0], abs=0.05) and cy == pytest.approx(expected[1], abs=0.05)
    assert ep.physical_step("translation_y", 2) == 2 / 512 and ep.physical_step("rotation", 1.0) == np.deg2rad(1.0)
    with pytest.raises(ValueError):
        ep.transform_canvas(x, "scale", 1.0)


def test_clipped_trials_are_detected():
    assert not ep.is_clipped([16, 16, 496, 496], "translation_x", 2)
    assert ep.is_clipped([0, 16, 496, 496], "translation_x", -1)
    assert ep.is_clipped([16, 16, 496, 496], "rotation", 1.0, [np.array([[0.5, 0.5], [10, 0.5], [10, 10]])])


def _etm_inputs(tmp_path):
    g = torch.Generator().manual_seed(1)
    canvases = [(f"s{i}", torch.rand(512, 512, generator=g)) for i in range(3)]
    boxes = {"s0": [16, 16, 496, 496], "s1": [16, 16, 496, 496], "s2": [0, 16, 496, 496]}
    kw = {"family": "translation_x", "step": 1, "partition": "train", "run_root": tmp_path, "fit_id": FIT,
          "checkpoint_sha256": H, "content_boxes": boxes, "mean": [0.5] * 3, "std": [0.25] * 3}
    return canvases, kw


def _freeze(tmp_path):
    gating.write_marker(tmp_path, gating.ProtocolTagMarker(tag="protocol-v4.0.0", tag_commit="c" * 40,
                                                           osf_registration_id="osf-abc12"))
    gating.write_marker(tmp_path, gating.FrozenEncodersMarker(checkpoints={FIT: H}))


def test_perturbed_latents_are_gated_rejected_and_differenced(tmp_path, deterministic_entry):
    model = tiny_grid_model()
    inside = []
    model.trunk.register_forward_pre_hook(lambda module, args: inside.append(deterministic_state()))
    canvases, kw = _etm_inputs(tmp_path)
    with pytest.raises(gating.MarkerMissing):
        ep.perturbed_latents(model, canvases, **kw)
    assert deterministic_state() == deterministic_entry and not inside
    _freeze(tmp_path)
    out = ep.perturbed_latents(model, canvases, **kw)
    assert out.sample_ids == ("s0", "s1") and out.rejected_ids == ("s2",)
    assert out.a_plus.shape == (2, 512) and out.checks["rejection_rate"] == pytest.approx(1 / 3)
    np.testing.assert_allclose(out.central_difference(), (out.a_plus - out.a_minus) / (2 / 512), rtol=1e-6)
    assert inside and set(inside) == {(True, False)}                                   # strict, never warn-only
    assert model.training is False and deterministic_state() == deterministic_entry


def test_a_failing_pass_hands_back_the_entry_state(tmp_path, deterministic_entry, monkeypatch):
    model = tiny_grid_model().train()
    canvases, kw = _etm_inputs(tmp_path)
    _freeze(tmp_path)

    def failing_latent(x):
        assert deterministic_state() == (True, False) and not model.training          # strict and eval inside
        raise RuntimeError("synthetic failure inside the pass")

    monkeypatch.setattr(model, "latent", failing_latent)
    with pytest.raises(RuntimeError, match="synthetic failure inside the pass"):
        ep.perturbed_latents(model, canvases, **kw)
    assert model.training is True and deterministic_state() == deterministic_entry
