"""The shared attribution methods (``isic2017/attrib_methods.py``; PI FINAL 20261120-1655 items 5, 7; NEW LANE 2 plan
20261120-150812Z). Synthetic tensors and randomly initialised networks only; no ISIC data.

* exact: the grid contributions and exact CAM (GAP without a norm, GAP with the ConvNeXt LayerNorm2d) add up to the
  logit, on the real factory cells too; a broken decomposition raises ``ExactnessError``;
* Grad-CAM is the ``train.attribution_maps`` definition; for a GAP head without a norm it equals ReLU(exact CAM);
* Grad-CAM++ follows the closed form; IG is complete for a model linear in its input; occlusion of a linear model
  equals its per-block contributions;
* the 4 x 4 reductions, the block order (ties to the lowest index), the random order, the deletion / insertion
  curves and their AUC follow ``DELETION_DEFINITION``;
* the module has no I/O and no job-level side effect (it is shared with the CXR commit, byte-identical).

Exploratory, post hoc."""
from __future__ import annotations

import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pytest
import torch
from isic2017 import attrib_methods as AM
from isic2017 import train as T
from torch import nn
from torchvision.models.convnext import LayerNorm2d

from cxr_audit.models import heads as H
from cxr_audit.models.factory import build_cell

MODULE = ISIC / "isic2017" / "attrib_methods.py"


class Trunk(nn.Module):
    """A tiny trunk: (N, 3, 512, 512) -> (N, C, 16, 16)."""

    def __init__(self, c: int = 6, relu: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, c, kernel_size=1)
        self.relu = relu

    def forward(self, x):
        z = self.conv(torch.nn.functional.avg_pool2d(x, 32))
        return torch.relu(z) if self.relu else z


class Cell(nn.Module):
    def __init__(self, head: nn.Module, trunk: nn.Module | None = None) -> None:
        super().__init__()
        self.trunk, self.head = trunk or Trunk(), head

    def feature_map(self, x):
        return self.trunk(x)

    def logits_from_map(self, fmap):
        return self.head.linear(self.head.latent(fmap))


def _seeded(m: nn.Module, seed: int = 0) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    return m.eval()


def _cells() -> dict[str, Cell]:
    return {"gap": _seeded(Cell(H.GAPHead(6, 2))),
            "gap_ln": _seeded(Cell(H.GAPHead(6, 2, norm=LayerNorm2d(6, eps=1e-6)))),
            "grid": _seeded(Cell(H.GridBottleneckHead(6, 2, channels=3)))}


def _x(n: int = 3, seed: int = 1) -> torch.Tensor:
    return torch.randn(n, 3, 512, 512, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("kind", ["gap", "gap_ln", "grid"])
@pytest.mark.parametrize("h", [0, 1])
def test_exact_contributions_add_up_to_the_logit(kind, h):
    cell, x = _cells()[kind], _x()
    with torch.no_grad():
        f = cell.feature_map(x)
        logit = cell.logits_from_map(f)[:, h]
    ct, const = AM.exact_native(cell, f, h)
    assert tuple(ct.shape[-2:]) == ((4, 4) if kind == "grid" else (16, 16))
    AM.check_exact(ct, const, logit)
    assert torch.allclose((ct.sum((-2, -1)) + const).double(), logit.double(), atol=1e-9, rtol=1e-6)


@pytest.mark.parametrize("cell_id", ["cnxt_gap", "rn50_gap", "cnxt_grid", "rn50_grid"])
def test_exact_contributions_on_the_real_factory_cells(cell_id):
    torch.manual_seed(0)
    cell = build_cell(cell_id, 2, None).eval()
    if cell_id == "cnxt_gap":                                    # the ConvNeXt GAP head has the pretrained LayerNorm2d
        assert type(cell.head.norm).__name__ == "LayerNorm2d"
    if cell_id == "rn50_gap":
        assert cell.head.norm is None
    with torch.no_grad():
        for p in cell.head.parameters():
            p.normal_(0.0, 0.5)
        f = cell.feature_map(_x(2))
        logit = cell.logits_from_map(f)[:, 0]
    ct, const = AM.exact_native(cell, f, 0)
    AM.check_exact(ct, const, logit)


def test_a_broken_decomposition_raises_exactness_error():
    cell, x = _cells()["gap_ln"], _x()
    with torch.no_grad():
        f = cell.feature_map(x)
        logit = cell.logits_from_map(f)[:, 0]
    ct, const = AM.exact_native(cell, f, 0)
    with pytest.raises(AM.ExactnessError):
        AM.check_exact(ct, const + 1.0, logit)


def test_an_unsupported_gap_norm_is_refused():
    cell = _seeded(Cell(H.GAPHead(6, 2, norm=nn.BatchNorm2d(6))))
    with torch.no_grad(), pytest.raises(TypeError):
        AM.exact_native(cell, cell.feature_map(_x(1)), 0)


@pytest.mark.parametrize("kind", ["gap", "gap_ln", "grid"])
def test_gradcam_is_the_train_attribution_maps_definition(kind):
    cell, x = _cells()[kind], _x()
    with torch.no_grad():
        f = cell.feature_map(x)
    cam, _, logit = AM.gradient_maps(cell, f, 0)
    fr = f.detach().requires_grad_(True)                         # train.attribution_maps, l.293-298
    lg = cell.logits_from_map(fr)
    (g,) = torch.autograd.grad(lg[:, 0].sum(), fr)
    ref = torch.relu((g.mean(dim=(2, 3), keepdim=True) * fr).sum(1)).detach()
    assert torch.equal(cam, ref) and torch.equal(logit, lg.detach()[:, 0])


def test_for_a_gap_head_without_norm_gradcam_is_relu_of_exact_cam():
    cell = _cells()["gap"]
    with torch.no_grad():
        f = cell.feature_map(_x())
    cam, _, _ = AM.gradient_maps(cell, f, 0)
    ct, _ = AM.exact_native(cell, f, 0)
    assert torch.allclose(cam.double(), torch.relu(ct), atol=1e-6, rtol=1e-5)


def test_gradcampp_closed_form():
    cell = _cells()["grid"]
    with torch.no_grad():
        f = cell.feature_map(_x(2))
    _, pp, _ = AM.gradient_maps(cell, f, 1)
    fr = f.detach().double().requires_grad_(True)
    cell64 = Cell(cell.head, cell.trunk).double()
    (g,) = torch.autograd.grad(cell64.logits_from_map(fr)[:, 1].sum(), fr)
    fd = fr.detach()
    ref = torch.zeros(pp.shape, dtype=torch.float64)
    for i in range(fd.shape[0]):
        for c in range(fd.shape[1]):
            gg, a = g[i, c], fd[i, c]
            den = 2 * gg ** 2 + a.sum() * gg ** 3
            al = torch.where(den != 0, gg ** 2 / torch.where(den != 0, den, torch.ones_like(den)), 0 * den)
            ref[i] += (al * torch.relu(gg)).sum() * a
    cell.float()
    assert torch.allclose(pp.double(), torch.relu(ref), atol=1e-4, rtol=1e-3)
    assert (pp >= 0).all()


def test_integrated_gradients_are_complete_for_a_linear_model():
    head = H.GAPHead(6, 2)
    cell = _seeded(Cell(head, Trunk(relu=False)))                # logit is affine in x: IG is exact
    xi = _x(1)[0]
    ig = AM.integrated_gradients(cell, xi, 0, batch=5, steps=8)
    fill = AM.head_logits(cell, torch.zeros_like(xi)[None], 0, 1)[0]
    lx = AM.head_logits(cell, xi[None], 0, 1)[0]
    assert ig.shape == (512, 512)
    assert abs(ig.sum() - (lx - fill)) < 1e-3 * max(1.0, abs(lx - fill))


def test_occlusion_of_a_linear_model_equals_its_block_contributions():
    cell = _seeded(Cell(H.GAPHead(6, 2), Trunk(relu=False)))
    xi = _x(1)[0]
    lx = float(AM.head_logits(cell, xi[None], 0, 1)[0])
    occ = AM.occlusion(cell, xi, 0, 4, lx)
    ig = AM.integrated_gradients(cell, xi, 0, batch=8, steps=4)
    assert occ.shape == (4, 4)
    assert np.allclose(occ, AM.block_sum(ig), atol=1e-3, rtol=1e-3)


def test_reductions_and_to_grid():
    m = np.arange(16 * 16, dtype=np.float64).reshape(16, 16)
    assert AM.block_sum(m).sum() == m.sum() and AM.block_sum(m).shape == (4, 4)
    assert np.allclose(AM.block_mean(m), AM.block_sum(m) / 16)
    assert np.array_equal(AM.to_grid("exact", m), AM.block_sum(m))
    assert np.array_equal(AM.to_grid("ig", np.ones((512, 512))), np.full((4, 4), 128.0 * 128.0))
    assert np.array_equal(AM.to_grid("gradcam", m), AM.block_mean(m))
    g4 = np.eye(4)
    assert np.array_equal(AM.to_grid("exact", g4), g4) and np.array_equal(AM.to_grid("occlusion", g4), g4)
    with pytest.raises(ValueError):
        AM.block_sum(np.zeros((6, 6)))
    with pytest.raises(KeyError):
        AM.to_grid("layercam", m)


def test_normalised_positive():
    m = np.array([[[-1.0, 1.0, 3.0, 0.0]] * 4, [[-1.0] * 4] * 4])
    out = AM.normalised_positive(m)
    assert np.isclose(np.nansum(out[0]), 1.0) and (out[0] >= 0).all()
    assert np.isnan(out[1]).all()


def test_block_order_ties_go_to_the_lowest_index():
    m = np.zeros((4, 4))
    m[2, 1] = m[0, 3] = 5.0
    m[3, 3] = -1.0
    order = AM.block_order(m)
    assert list(order[:2]) == [3, 9] and order[-1] == 15 and sorted(order) == list(range(16))


def test_random_order_is_a_fixed_permutation_per_key():
    a, b = AM.random_order("17"), AM.random_order("17")
    assert np.array_equal(a, b) and sorted(a) == list(range(16))
    assert not all(np.array_equal(a, AM.random_order(str(k))) for k in range(5))


def test_curves_follow_the_deletion_definition():
    cell, xi = _cells()["grid"], _x(1)[0]
    lx = float(AM.head_logits(cell, xi[None], 0, 1)[0])
    lf = float(AM.head_logits(cell, torch.zeros_like(xi)[None], 0, 1)[0])
    order = AM.random_order("3")
    d, i = AM.curves(cell, xi, order, 0, 7, lx, lf)
    assert d.shape == i.shape == (17,)
    assert d[0] == lx and d[-1] == lf and i[0] == lf and i[-1] == lx
    for k in (1, 7, 15):                                        # deletion step k: top k blocks put to the fill
        keep = np.ones(16, dtype=bool)
        keep[order[:k]] = False
        xd = AM.compose(xi, torch.from_numpy(keep.reshape(1, 4, 4)))
        xin = AM.compose(xi, torch.from_numpy(~keep.reshape(1, 4, 4)))
        assert np.isclose(d[k], AM.head_logits(cell, xd, 0, 1)[0], atol=1e-6)
        assert np.isclose(i[k], AM.head_logits(cell, xin, 0, 1)[0], atol=1e-6)
    xd = AM.compose(xi, torch.zeros(1, 4, 4, dtype=torch.bool))
    assert torch.count_nonzero(xd) == 0                          # the fill is the zero normalised input
    assert AM.auc(np.full(17, 2.5)) == pytest.approx(2.5)
    assert AM.auc(np.linspace(0.0, 1.0, 17)) == pytest.approx(0.5)


def test_deletion_definition_is_complete():
    assert set(AM.DELETION_DEFINITION) == {"grid", "fill", "order", "curve_value", "deletion", "insertion",
                                           "auc_axis", "random_order"}
    assert AM.BASELINE == "zero_normalised_input" and AM.IG_STEPS == 32 and AM.METHODS == (
        "exact", "gradcam", "gradcampp", "ig", "occlusion")


@pytest.mark.parametrize("kind", ["gap", "gap_ln", "grid"])
def test_attribute_returns_every_method_and_order(kind):
    cell, x = _cells()[kind], _x(2)
    out = AM.attribute(cell, x, 0, ["a", "b"], batch=8, fwd_batch=9, ig_steps=4)
    assert set(out["maps4"]) == set(AM.METHODS)
    assert all(v.shape == (2, 4, 4) and np.isfinite(v).all() for v in out["maps4"].values())
    for o in AM.ORDERS:
        assert out["deletion"][o].shape == (2, 17) and np.isfinite(out["del_auc"][o]).all()
        assert np.isfinite(out["ins_auc"][o]).all()
        assert np.allclose(out["deletion"][o][:, 0], out["logit"]) and np.allclose(out["insertion"][o][:, -1], out["logit"])
    assert out["gradcam16"].shape == (2, 16, 16) and out["ig_over"].dtype == bool
    exact4 = out["maps4"]["exact"]
    assert np.allclose(exact4.sum((-2, -1)), out["exact_native"].sum((-2, -1)))


def test_attribute_raises_on_a_broken_exact_check(monkeypatch):
    cell = _cells()["grid"]
    real = AM.exact_native
    def shifted(c, f, h):
        ct, const = real(c, f, h)
        return ct, const + 1.0
    monkeypatch.setattr(AM, "exact_native", shifted)
    with pytest.raises(AM.ExactnessError):
        AM.attribute(cell, _x(1), 0, ["a"], batch=4, ig_steps=2)


def test_attribute_refuses_bad_inputs():
    cell = _cells()["gap"]
    with pytest.raises(ValueError):
        AM.attribute(cell, torch.zeros(1, 1, 512, 512), 0, ["a"], batch=4)
    with pytest.raises(ValueError):
        AM.attribute(cell, _x(2), 0, ["a"], batch=4)


def test_the_isic_wrapper_cell_is_accepted():
    isic_cell = T.IsicCell(_cells()["grid"])
    out = AM.attribute(isic_cell.cell, _x(1), 0, ["k"], batch=4, ig_steps=2)
    assert out["maps4"]["exact"].shape == (1, 4, 4)


def test_the_module_has_no_io_and_no_side_effects():
    src = MODULE.read_text(encoding="ascii")
    for bad in ("import os", "import json", "import pathlib", "from pathlib", "open(", "print(", "import logging",
                "sys.path", "torch.manual_seed", "use_deterministic"):
        assert bad not in src, bad
    assert "\r" not in src
