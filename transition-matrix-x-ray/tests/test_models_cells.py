"""The four v4 cells (ADR-0004 decisions 3-4): shapes, A dimensions, the grid flatten order, the exact grid
attribution identity, no bypass, hash-verified weights and the S04 qualification on CPU. CPU only; random weights.
"""
from __future__ import annotations

import copy

import pytest
from conftest import require_module

torch = pytest.importorskip("torch")
factory = require_module("cxr_audit.models.factory")
heads = require_module("cxr_audit.models.heads")
backbones = require_module("cxr_audit.models.backbones")

N_HEADS = 3
A_DIMS = {"cnxt_grid": 512, "cnxt_gap": 768, "rn50_grid": 512, "rn50_gap": 2048}


@pytest.fixture(scope="module")
def batch():
    gen = torch.Generator().manual_seed(17)
    return torch.randn(2, 3, 512, 512, generator=gen)


@pytest.fixture(scope="module", params=sorted(A_DIMS))
def cell_out(request, batch):
    torch.manual_seed(0)
    model = factory.build_cell(request.param, N_HEADS).eval()
    with torch.no_grad():
        a, logits = model.latent_and_logits(batch)
        forward = model(batch)
        contrib = model.cell_contributions(batch) if model.spec.bottleneck == "grid" else None
    return request.param, model, a, logits, forward, contrib


def test_cells_match_the_adr():
    assert factory.CELL_IDS == ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
    assert {k: v.a_dim for k, v in factory.CELLS.items()} == A_DIMS
    assert factory.PRIMARY_CELL == "cnxt_grid"


def test_v3_reference_cell_is_outside_the_factorial():
    assert "rn50_gap_v3ref" not in factory.CELL_IDS
    spec = factory.ALL_CELLS["rn50_gap_v3ref"]
    assert (spec.backbone, spec.bottleneck, spec.a_dim, spec.init) == ("resnet50", "gap", 2048, "imagenet_only")
    assert all(s.init == "chexpert_pretrained" for s in factory.CELLS.values())
    model = factory.build_cell("rn50_gap_v3ref", 2).eval()
    with torch.no_grad():
        assert model.latent(torch.zeros(1, 3, 64, 64)).shape == (1, 2048)


def test_forward_shapes_and_latent_dimension(cell_out):
    cell_id, model, a, logits, forward, _ = cell_out
    assert logits.shape == (2, N_HEADS) and forward.shape == (2, N_HEADS)
    assert a.shape == (2, A_DIMS[cell_id]) and model.a_dim == A_DIMS[cell_id]
    assert torch.equal(forward, logits)


def test_logits_are_a_function_of_a_only(cell_out):
    _, model, a, logits, _, _ = cell_out
    with torch.no_grad():
        assert torch.equal(model.logits_from_latent(a), logits)
    assert isinstance(model.head.linear, torch.nn.Linear) and model.head.linear.in_features == model.a_dim


def test_exact_grid_attribution_identity(cell_out):
    _, model, a, logits, _, contrib = cell_out
    if contrib is None:
        with pytest.raises(TypeError):
            model.cell_contributions(torch.zeros(1, 3, 512, 512))
        return
    assert contrib.shape == (2, N_HEADS, 4, 4)
    total = contrib.sum(dim=(-2, -1)) + model.head.linear.bias
    assert torch.allclose(total, logits, rtol=1e-5, atol=1e-5)
    head64 = copy.deepcopy(model.head).double()
    with torch.no_grad():  # exact in float64
        a64 = a.double()
        exact = head64.contributions_from_latent(a64).sum(dim=(-2, -1)) + head64.linear.bias
        assert torch.allclose(exact, head64.linear(a64), rtol=0, atol=1e-10)


def test_grid_flatten_order_is_channel_row_column():
    torch.manual_seed(1)
    head = heads.GridBottleneckHead(in_channels=8, n_heads=2).eval()
    fmap = torch.randn(1, 8, 16, 16)
    with torch.no_grad():
        grid = head.grid(fmap)
        a = head.latent(fmap)
        post = head.relu(head.bn(head.conv(fmap)))
    assert grid.shape == (1, 32, 4, 4) and a.shape == (1, 512)
    for c, r, col in [(0, 0, 0), (5, 1, 2), (31, 3, 3), (17, 2, 0)]:
        assert a[0, c * 16 + r * 4 + col] == grid[0, c, r, col]
        block = post[0, c, 4 * r:4 * r + 4, 4 * col:4 * col + 4].mean()
        assert torch.allclose(grid[0, c, r, col], block, atol=1e-6)
    # a change confined to map position (row 13, column 2) moves only grid cell (row 3, column 0)
    bumped = fmap.clone()
    bumped[0, :, 13, 2] += 5.0
    with torch.no_grad():
        delta = (head.latent(bumped) - a).reshape(32, 4, 4).abs().sum(dim=0)
    changed = {(int(r), int(c)) for r, c in torch.nonzero(delta > 0)}
    assert changed == {(3, 0)}


def test_grid_rejects_a_map_that_is_not_16x16():
    head = heads.GridBottleneckHead(in_channels=8, n_heads=2)
    with pytest.raises(ValueError):
        head.latent(torch.zeros(1, 8, 8, 8))


def test_no_download_and_hash_verified_weights(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("weights must never be downloaded at run time")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", refuse)
    factory.build_cell("rn50_gap", 2)
    fake = tmp_path / "resnet50-fake.pth"
    fake.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError):
        backbones.build_backbone("resnet50", fake)                      # a file needs its pinned hash
    with pytest.raises(backbones.WeightsHashMismatch):
        backbones.build_backbone("resnet50", fake, "0" * 64)
    with pytest.raises(FileNotFoundError):
        backbones.build_backbone("convnext_tiny", tmp_path / "absent.pth", "0" * 64)


def test_resnet_execution_form_is_the_same_map():
    torch.manual_seed(2)
    stock = backbones.build_backbone("resnet50", execution_form=None)
    trunk = stock.trunk.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        before = trunk(x)
        changed = backbones.subsample_strided_downsample(trunk)
        after = trunk(x)
    assert changed == ["layer2.0.downsample.0", "layer3.0.downsample.0", "layer4.0.downsample.0"]
    # the same map up to float re-association: relative to the output scale
    assert (after - before).abs().max() <= 1e-5 * before.abs().max()


def test_cpu_qualification_is_deterministic():
    qualify = require_module("cxr_audit.models.qualify")
    saved = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
             torch.backends.cudnn.benchmark, torch.get_float32_matmul_precision())
    try:
        report = qualify.run_qualification("cpu", cells=("rn50_gap", "cnxt_gap"), canvas=64, batch=2, steps=2,
                                           bench_steps=1, n_heads=3)
    finally:
        torch.use_deterministic_algorithms(saved[0])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[1], saved[2]
        torch.set_float32_matmul_precision(saved[3])
    assert report["passed"] is True and report["ieee_fp32"] is True
    for entry in report["cells"].values():
        assert entry["deterministic"] is True and entry["throughput"]["images_per_second"] > 0
    with pytest.raises(PermissionError):
        qualify.qualify_stage(device="cuda")            # a GPU job needs the isolation check first
