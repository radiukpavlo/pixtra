"""Unit tests of the ISIC new training (PI FINAL 20261120-1655): the new heads and cells, the deletion/insertion
definition, the new config's binding, the read guard (allowlist, audit hook, static and import checks) and the proof
that no frozen file of the main study changed. Synthetic tensors only; no ISIC data."""
from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit as FIT
import newtrain_fit as NF
import numpy as np
import pytest
import torch
import validation_pass as VP
import yaml
from isic2017 import analysis as AN
from isic2017.common import file_sha256
from newtrain import deletion as DL
from newtrain import guard as G
from newtrain import models as NM

from cxr_audit.models import heads as H

BASE_COMMIT = "6092a24920e38374ba52aeed02471d909de11c03"
# SHA-256 of each file at the base commit, from the git blobs (`git show 6092a249:<path> | sha256sum`), not from the
# working tree: every member of the main study's FROZEN_CODE_FILES, its configs and its job and submission files.
FROZEN_AT_BASE = {
    "isic/isic2017/adapter.py": "db1a221815ba9dc6eeb7f9f4adf0e7d9514f195a9c0bcd93b5a03b2c96849ac9",
    "isic/isic2017/analysis.py": "02df0d76b7bb688b723c5eb42f4cf2cca679a66be0c7776091f8a90a94b98c24",
    "isic/isic2017/cache.py": "e23a7609e0c7e6b51f39956a88d28b2a08482172f93a1170e5564a0b7b5fe486",
    "isic/isic2017/common.py": "d07abe946d6d443c5ebd71bd0b0253e837c2986a30beee0f10f7367232e228fe",
    "isic/isic2017/declaration.py": "2bf3ee5a7d1d8ab30a9f8302cbb1bd95669382c07080611c0a318ed99f75dc2f",
    "isic/isic2017/evaluate.py": "4b83eeed364953358b04b433d0685fed1a33e919d4a5544f19d3bdf644433f8c",
    "isic/isic2017/figures.py": "968491a334e098af0f14f8fa1b7428cf638c433c9e16b78e37c92d888b1981dc",
    "isic/isic2017/fit_admission.py": "cee8d3835e0d25873078a616924c3cae2ac439bdd6ba293371d58a0f7796bd47",
    "isic/isic2017/infer.py": "00ffc1bfcdd48c7982a212a985d1493ca742f1e4b7d483a769f784e73c87ad94",
    "isic/isic2017/sealing.py": "9b040c04387cf8e9701a9de20d094416b1d199d000f5fdadd94d0610a8408a72",
    "isic/isic2017/semtra.py": "51ac74508bbd377d8ab87545060d00a4b3cb6f2a52e84400409988827b8e1f52",
    "isic/isic2017/train.py": "09a60dbaf415ff9aa8c989038371c18b3275fed3a65d2bbe7cbdb39402cc162d",
    "isic/isic2017/transition.py": "88af228bd61540a468f07be25771ea368d30b20171fc0d647b0e67c0091b826d",
    "isic/scripts/download_isic2017.py": "89afcc2af0e61b6eccd27c5bfc2ff0efffdd15e3e7f64d9c586f77e933568e2f",
    "isic/steps/analyze_train.py": "a0c41041b079da4c63643acfb7040ff8ceac1ad5ab4eff852e9bee64aec432dc",
    "isic/steps/figure_admission.py": "a8ade8e4e4987df9290c79a0b50576ec64a3792dd72b20ca86469652b4dfbd87",
    "isic/steps/fit.py": "e331e308fc1944dc2cd7186867c353c41f5f417fc79aacbd72e04700b994b7cf",
    "isic/steps/fit_start.py": "9258b3601a63596a4733935cc09707aa2f4b0c9407f7a5ec5ee23c88e8a6f8a0",
    "isic/steps/test_opening.py": "063b4a04b47622c2345995d26310a7fe565dc6a367f4f20c721a03e2cfcbcfbd",
    "isic/steps/validation_pass.py": "8ab4ea4210a948feacb4c10b13b426879244bac27acf2678f7a84ca949539bf6",
    "src/cxr_audit/models/backbones.py": "b3f14bf9f1a936f7af2b2405befb5cb7bad26d4e30cf6ee75b05f41361304e23",
    "src/cxr_audit/models/factory.py": "4db8223466a07c5f0f007648009e7d573dc8c5a77985049ce337e91f213fc491",
    "src/cxr_audit/models/heads.py": "e4f3ece6c64485070f44533194f9fad776f12f100ca79817c6c1f8aeb2c44f32",
    "src/cxr_audit/provenance/hashing.py": "7b7740d43409b0f212e43276fdd2f3d4db7bae6d87d42173d8e2a75d7863c034",
    "isic/configs/isic2017.yaml": "88895be9dad0925efb3235541afdec45c84a4b73026bf35e1987226ff26f6f6d",
    "isic/configs/isic2017_run.yaml": "0f84b3ab697b758016b569b3dd454ac2be80a87d40ebffc96cd5e4c757435f44",
    "isic/configs/isic2017_analysis_decisions.yaml": "973fd38cb50ed7e9a1f6e1e1541d8a1a103e257a3bfa3c95e401193bdb9c4889",
    "isic/slurm/run_step.sh": "c98d64142f59fe7dc5e789e27f73fe25430f7084337ff9d300c2b9f8832af51e",
    "isic/slurm/fit_pack.sbatch": "6a572e9acaa84014f0ef510f25063910f3ab5bfc2f6ff532af53ccebea386783",
    "isic/scripts/submit_packed.py": "c0dc5ab25b7f2c28bd791020070dc1af2261ef8234795701624592807bb7ec8e",
    "isic/scripts/cap_monitor.py": "0c589ef904e6dbe361f96e5ed79392762397fc768a8e1fa9fb8e446bc67d77c7",
    "isic/steps/analyze_seeds.py": "ac863209d3e538028b00869f012c7fcf0ceef21a737adaba59f32da1cc48d261",
    "isic/tests/inc3_study.py": "d76f761486e786fc8151678d0ccfdd81ae71930864c5681e2fb904d684a35335",
}
NEW_MODULES = sorted([*(ISIC / "newtrain").glob("*.py"), ISIC / "steps" / "newtrain_fit.py",
                      ISIC / "steps" / "newtrain_fit_start.py", ISIC / "steps" / "newtrain_analyze.py"])


# ------------------------------------------------------------------------------------------------ frozen files
def test_every_frozen_code_file_is_byte_identical_to_the_base_commit():
    assert set(VP.FROZEN_CODE_FILES) <= set(FROZEN_AT_BASE)
    changed = [f for f, digest in FROZEN_AT_BASE.items() if file_sha256(REPO / f) != digest]
    assert changed == []


def test_the_change_only_adds_files():
    git = shutil.which("git")
    if git is None or not (REPO / ".git").exists():
        pytest.skip("no git checkout")
    for rng in ([BASE_COMMIT], [BASE_COMMIT, "HEAD"]):
        p = subprocess.run([git, "-C", str(REPO), "--no-optional-locks", "diff", "--name-status", *rng, "--"],
                           capture_output=True, text=True, check=True)
        bad = [ln for ln in p.stdout.splitlines() if ln and not ln.startswith("A\t")]
        assert bad == []


# ------------------------------------------------------------------------------------------------ heads and cells
def test_grid_head_g4_is_the_frozen_head_exactly():
    torch.manual_seed(5)
    frozen = H.GridBottleneckHead(8, 2, channels=2)
    torch.manual_seed(5)
    new = NM.GridHeadG(8, 2, 4, channels=2)
    for (n1, p1), (n2, p2) in zip(frozen.state_dict().items(), new.state_dict().items(), strict=True):
        assert n1 == n2 and torch.equal(p1, p2)
    frozen.eval()
    new.eval()
    fmap = torch.randn(3, 8, 16, 16)
    a1, a2 = frozen.latent(fmap), new.latent(fmap)
    assert torch.equal(a1, a2) and torch.equal(frozen(fmap), new(fmap))
    assert torch.equal(frozen.contributions_from_latent(a1), new.contributions_from_latent(a2))


@pytest.mark.parametrize("g", [2, 8])
def test_grid_head_g_is_exact_and_has_the_planned_width(g):
    torch.manual_seed(1)
    head = NM.GridHeadG(8, 2, g).eval()
    fmap = torch.randn(4, 8, 16, 16)
    a = head.latent(fmap)
    assert a.shape == (4, 32 * g * g) and head.a_dim == 32 * g * g
    ct = head.contributions_from_latent(a)
    assert ct.shape == (4, 2, g, g)
    assert torch.allclose(ct.sum(dim=(-2, -1)) + head.linear.bias, head(fmap), atol=1e-5)
    with pytest.raises(ValueError):
        head.latent(torch.randn(1, 8, 8, 8))
    with pytest.raises(ValueError):
        NM.GridHeadG(8, 2, 3)


def test_cbm_head_decomposes_exactly_over_the_four_concepts():
    torch.manual_seed(2)
    head = NM.CBMHead(8, 2).eval()
    fmap = torch.randn(5, 8, 16, 16)
    a = head.latent(fmap)
    assert torch.equal(a, fmap.mean(dim=(2, 3)))
    c = head.concepts(a)
    assert c.shape == (5, 4)
    assert torch.allclose(head.linear(c), head(fmap))
    assert torch.allclose(head.concept_contributions(a).sum(-1) + head.linear.bias, head(fmap), atol=1e-6)


@pytest.mark.parametrize("cell", NM.NEW_CELL_IDS)
def test_the_six_new_cells_on_the_real_trunks(cell):
    torch.manual_seed(0)
    m = NM.build_new_cell(cell, 2, None, "unused-without-a-weight-file").eval()
    spec = NM.NEW_CELLS[cell]
    width = {"grid": 32 * (spec.grid or 0) ** 2, "cbm": 768 if spec.backbone == "convnext_tiny" else 2048}[spec.kind]
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        logits, a = m(x)
        lg, a2, c = m.forward_all(x)
        assert a.shape == (1, width) and m.a_dim == width and logits.shape == (1, 2)
        assert torch.allclose(lg, logits) and torch.equal(a, a2)
        if spec.kind == "cbm":
            assert c.shape == (1, 4) and not m.is_grid
            assert spec.backbone != "convnext_tiny" or m.head.norm is not None
        else:
            assert c is None and m.is_grid
            ct = m.contributions_from_map(m.feature_map(x))
            assert ct.shape == (1, 2, spec.grid, spec.grid)
            assert torch.allclose(ct.sum(dim=(-2, -1)) + m.head.linear.bias, logits, atol=1e-4)
    assert m.cell is m


def test_build_new_cell_refuses_unknown_cells_and_missing_hashes():
    with pytest.raises(KeyError):
        NM.build_new_cell("cnxt_grid", 2, None, "x")
    with pytest.raises(ValueError):
        NM.build_new_cell("cnxt_grid2", 2, None, "")


# ------------------------------------------------------------------------------------------------ deletion
def test_attribution_order_descends_with_ties_to_the_lowest_index():
    m = np.array([[[1.0, 3.0], [3.0, -1.0]]])
    assert DL.attribution_order(m).tolist() == [[1, 2, 0, 3]]
    assert DL.attribution_order(np.zeros((1, 2, 2))).tolist() == [[0, 1, 2, 3]]
    with pytest.raises(ValueError):
        DL.attribution_order(np.full((1, 2, 2), np.nan))


def test_random_order_is_a_fixed_permutation_per_row():
    a, b = DL.random_order(np.array([3, 7]), 16), DL.random_order(np.array([3, 7]), 16)
    assert np.array_equal(a, b) and sorted(a[0]) == list(range(16)) and not np.array_equal(a[0], a[1])
    assert not np.array_equal(DL.random_order(np.array([3]), 16, "other|")[0], a[0])


class _BlockModel(torch.nn.Module):
    """logit0 = sum over the g x g blocks of w_b x (mean of channel 0 in block b): linear, so the curves are known."""

    def __init__(self, w: torch.Tensor, g: int) -> None:
        super().__init__()
        self.w, self.g = w, g

    def forward(self, x):
        m = torch.nn.functional.avg_pool2d(x[:, :1], x.shape[-1] // self.g).flatten(1)
        lg = (m.double() * self.w).sum(1, keepdim=True)
        return torch.cat([lg, lg], 1).float(), m


@pytest.mark.parametrize("g", [2, 4])
def test_curves_follow_the_definition_on_a_linear_model(g):
    torch.manual_seed(3)
    k_all = g * g
    w = torch.randn(k_all, dtype=torch.float64)
    x = torch.randn(2, 3, 32, 32)
    model = _BlockModel(w, g)
    blocks = torch.nn.functional.avg_pool2d(x[:, :1], 32 // g).flatten(1).double()
    contrib = blocks * w
    order = torch.from_numpy(DL.attribution_order(contrib.reshape(2, g, g).numpy()))
    dele, ins = DL.curves(model, x, order, g)
    for i in range(2):
        cs = contrib[i][order[i]]
        total = float(cs.sum())
        for k in range(k_all + 1):
            assert abs(float(dele[i, k]) - (total - float(cs[:k].sum()))) < 1e-4
            assert abs(float(ins[i, k]) - float(cs[:k].sum())) < 1e-4
    assert DL.auc(np.ones((1, k_all + 1))).tolist() == [1.0]
    assert abs(DL.auc(np.array([[0.0, 1.0]]))[0] - 0.5) < 1e-12


# ------------------------------------------------------------------------------------------------ config
def _real_cfgs():
    cfg = FIT.load_all(str(ISIC / "configs" / "isic2017.yaml"), str(ISIC / "configs" / "isic2017_run.yaml"))
    return cfg, ISIC / "configs" / "isic2017_newtrain.yaml"


def test_the_shipped_new_config_binds_the_shipped_main_config():
    cfg, p = _real_cfgs()
    n = NF.load_newtrain(p, cfg)
    assert n["binds"]["main_config_sha256"] == FROZEN_AT_BASE["isic/configs/isic2017.yaml"] == cfg["_config_sha256"]
    assert float(n["cbm"]["concept_loss_weight"]) == NF.CONCEPT_LOSS_WEIGHT == 1.0
    assert list(n["cells"]) == list(NM.NEW_CELL_IDS) and n["cbm"]["concepts"] == list(AN.PRESENCE)


@pytest.mark.parametrize("change", ["lambda", "binding", "root", "salt", "test"])
def test_a_changed_new_config_refuses(tmp_path, change):
    cfg, p = _real_cfgs()
    n = yaml.safe_load(p.read_text(encoding="utf-8"))
    if change == "lambda":
        n["cbm"]["concept_loss_weight"] = 0.5
    elif change == "binding":
        n["binds"]["main_config_sha256"] = "0" * 64
    elif change == "root":
        n["paths"]["root"] = cfg["paths"]["artifacts"] + "/newtrain"
    elif change == "salt":
        n["deletion"]["random_salt"] = "x|"
    else:
        n["evaluation"]["test"] = "read"
    q = tmp_path / "n.yaml"
    q.write_text(yaml.safe_dump(n, sort_keys=False), encoding="utf-8")
    with pytest.raises(NF.NewtrainConfigError):
        NF.load_newtrain(q, cfg)


# ------------------------------------------------------------------------------------------------ guard
def _toy_guard(tmp: Path):
    roots = {k: tmp / k for k in ("root", "raw", "extracted", "cache", "weights", "artifacts", "ckpt", "results")}
    for d in roots.values():
        d.mkdir()
    cfg = {"paths": {k: str(v) for k, v in roots.items()},
           "classifier": {"weights": {"resnet50": {"file": "r.pth"}, "convnext_tiny": {"file": "c.pth"}}}}
    ncfg = {"paths": {"root": str(tmp / "newtrain")}}
    (tmp / "extracted" / "test").mkdir()
    (tmp / "extracted" / "test" / "ISIC_9999999.jpg").write_bytes(b"sentinel")
    (tmp / "cache" / "train_index.parquet").write_bytes(b"ok")
    (tmp / "cache" / "test_canvas_512.npy").write_bytes(b"sentinel")
    (tmp / "artifacts" / "cnxt_grid" / "fold0").mkdir(parents=True)
    (tmp / "artifacts" / "cnxt_grid" / "fold0" / "A.npy").write_bytes(b"ok")
    (tmp / "artifacts" / "cnxt_grid" / "full").mkdir(parents=True)
    (tmp / "artifacts" / "cnxt_grid" / "full" / "A.npy").write_bytes(b"no")
    (tmp / "results" / "VALIDATION_PASS_RESULTS.json").write_bytes(b"sentinel")
    return G.build_guard(cfg, ncfg)


def test_the_guard_allows_only_the_allowlist(tmp_path):
    g = _toy_guard(tmp_path)
    assert g.allowed(tmp_path / "cache" / "train_index.parquet", "read")
    assert g.allowed(tmp_path / "artifacts" / "cnxt_grid" / "fold0" / "A.npy", "read")
    assert g.allowed(tmp_path / "newtrain" / "x" / "y.npy", "write")
    assert g.allowed(tmp_path.parent / "elsewhere" / "lib.py", "read")           # outside every data root
    for p in (tmp_path / "extracted" / "test" / "ISIC_9999999.jpg", tmp_path / "cache" / "test_canvas_512.npy",
              tmp_path / "results" / "VALIDATION_PASS_RESULTS.json", tmp_path / "artifacts" / "cnxt_grid" / "full"
              / "A.npy", tmp_path / "extracted" / "validation" / "part3.csv", tmp_path / "raw" / "any.zip"):
        assert not g.allowed(p, "read")
    assert not g.allowed(tmp_path / "artifacts" / "cnxt_grid" / "fold0" / "A.npy", "write")
    assert not g.allowed(tmp_path / "extracted", "list") and not g.allowed(tmp_path / "cache", "list")


def test_the_audit_hook_refuses_before_the_file_is_read(tmp_path):
    g = _toy_guard(tmp_path)
    sentinel = tmp_path / "extracted" / "test" / "ISIC_9999999.jpg"
    with G.activated(g):
        with pytest.raises(G.TestSplitGuardStop) as e:
            open(sentinel, "rb")                      # noqa: SIM115 (the refusal is the point)
        assert "ISIC_9999999" not in str(e.value) and str(tmp_path) not in str(e.value)
        with pytest.raises(G.TestSplitGuardStop):
            np.load(tmp_path / "cache" / "test_canvas_512.npy")
        with pytest.raises(G.TestSplitGuardStop):
            os.listdir(tmp_path / "extracted")
        with pytest.raises(G.TestSplitGuardStop):
            (tmp_path / "artifacts" / "cnxt_grid" / "fold0" / "new.txt").write_text("x")
        with pytest.raises(G.TestSplitGuardStop):
            G.read_parquet(tmp_path / "cache" / "test_canvas_512.npy")
        assert (tmp_path / "cache" / "train_index.parquet").read_bytes() == b"ok"
        (tmp_path / "newtrain").mkdir()
        (tmp_path / "newtrain" / "w.txt").write_text("ok")
        assert len(g.denied) == 5
    assert G.active() is None
    assert sentinel.read_bytes() == b"sentinel"                       # inactive outside the block


def test_the_guarded_readers_refuse_without_an_active_guard(tmp_path):
    p = tmp_path / "a.json"
    p.write_text("{}")
    with pytest.raises(G.TestSplitGuardStop):
        G.read_json(p)


def _calls(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                yield f.id
            elif isinstance(f, ast.Attribute):
                base = f.value.id if isinstance(f.value, ast.Name) else "?"
                yield f"{base}.{f.attr}"


def test_new_modules_read_data_only_through_the_guard():
    banned = {"open", "np.load", "numpy.load", "torch.load", "pd.read_parquet", "pandas.read_parquet",
              "np.memmap", "pd.read_csv", "os.listdir", "os.scandir", "glob.glob"}
    found = {}
    for f in NEW_MODULES:
        if f.name == "guard.py":
            continue
        hits = sorted(c for c in _calls(ast.parse(f.read_text(encoding="utf-8"))) if c in banned)
        if hits:
            found[f.name] = hits
    assert found == {}


def test_no_new_module_imports_an_opening_or_sealing_module():
    banned = {"test_opening", "validation_pass", "sealing", "audit_validation", "download_isic2017"}
    seen = {}
    for f in NEW_MODULES:
        names = set()
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[-1] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names |= {(node.module or "").split(".")[-1], *(a.name for a in node.names)}
        if names & banned:
            seen[f.name] = sorted(names & banned)
    assert seen == {}


def test_new_files_are_ascii_and_lf():
    files = [*NEW_MODULES, ISIC / "configs" / "isic2017_newtrain.yaml", ISIC / "slurm" / "newtrain_pack.sbatch",
             ISIC / "slurm" / "newtrain_analyze.sbatch", ISIC / "scripts" / "submit_newtrain.py",
             *(ISIC / "tests").glob("test_newtrain_*.py")]
    for f in files:
        raw = f.read_bytes()
        assert b"\r" not in raw and all(b < 128 for b in raw), f.name
