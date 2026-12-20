"""Synthetic controls for ISIC increment 2: ported utilities, the training library, the cache step, the fit step
(CPU, random-weight ResNet-50 file standing in for the pinned ImageNet file), the download script (file:// URLs only),
the code archive and the Slurm files. No ISIC data; never study results."""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import code_archive as CA
import download_isic2017 as DL
import fit as FIT
from isic2017 import adapter as AD
from isic2017 import cache as C
from isic2017 import common as CM
from isic2017 import train as T

CFG_PATH = ISIC / "configs" / "isic2017.yaml"
RUN_PATH = ISIC / "configs" / "isic2017_run.yaml"


# ------------------------------------------------------------------------------------------------ common
def test_stage_store_roundtrip_and_identity(tmp_path):
    f = tmp_path / "a.npy"
    CM.atomic_save_npy(f, np.arange(5))
    s = CM.StageStore(tmp_path, {"x": 1, "t": (1, 2)})
    assert not s.done("st", [f])
    s.commit("st", [f])
    assert s.done("st", [f])
    assert not s.done("st", [f, tmp_path / "missing.npy"])          # a different member set
    CM.atomic_save_npy(f, np.arange(6))
    assert not s.done("st", [f])                                     # a changed member
    with pytest.raises(RuntimeError):
        CM.StageStore(tmp_path, {"x": 2}).done("st", [f])            # another identity never reuses the stage


def test_atomic_json_numpy_and_nan(tmp_path):
    CM.atomic_write_json(tmp_path / "a.json", {"i": np.int64(3), "f": np.float32(0.5), "n": np.float64("nan")})
    assert json.loads((tmp_path / "a.json").read_text()) == {"f": 0.5, "i": 3, "n": None}
    assert not list(tmp_path.glob("*.tmp"))


# ------------------------------------------------------------------------------------------------ train library
def test_d4_group_numpy_torch_agree():
    x = np.random.default_rng(0).integers(0, 255, size=(6, 6, 3)).astype(np.uint8)
    views = [T.d4_numpy(x, k) for k in range(8)]
    assert len({v.tobytes() for v in views}) == 8                    # eight distinct elements
    assert np.array_equal(T.d4_numpy(T.d4_numpy(x, 1), 3), x)       # rotations compose
    assert np.array_equal(T.d4_numpy(T.d4_numpy(x, 4), 4), x)       # a reflection is an involution
    xt = torch.from_numpy(x.transpose(2, 0, 1).copy())[None]
    for k in range(8):
        assert np.array_equal(T.d4_torch(xt, k)[0].numpy().transpose(1, 2, 0), views[k])
    with pytest.raises(ValueError):
        T.d4_numpy(x, 8)


def test_canvas_set_augmentation_is_seeded(tmp_path):
    arr = np.random.default_rng(1).integers(0, 256, size=(3, 8, 8, 3)).astype(np.uint8)
    np.save(tmp_path / "c.npy", arr)
    Y = np.zeros((3, 2), np.float32)
    plain = T.CanvasRGBSet(tmp_path / "c.npy", np.arange(3), Y, 17, False)
    x, _, r = plain[(1, 0)]
    assert x.shape == (3, 8, 8) and r == 1 and torch.allclose(x, torch.from_numpy((arr[1].transpose(2, 0, 1) / 255.0).astype(np.float32)))
    aug = T.CanvasRGBSet(tmp_path / "c.npy", np.arange(3), Y, 17, True)
    a1, a2, a3 = aug[(2, 5)][0], aug[(2, 5)][0], aug[(2, 6)][0]
    assert torch.equal(a1, a2) and not torch.equal(a1, a3)
    assert 0.0 <= float(a1.min()) and float(a1.max()) <= 1.0


def test_calibration_helpers_and_loss():
    rng = np.random.default_rng(2)
    z = rng.normal(size=20000) * 3
    y = (rng.uniform(size=z.size) < 1 / (1 + np.exp(-z / 2.0))).astype(float)
    assert abs(T.fit_temperature(z, y) - 2.0) < 0.15
    assert T.max_f1_threshold(np.array([0.2, 0.6, 0.6, 0.9]), np.array([0, 1, 1, 1])) == 0.6
    s, m = T.masked_bce(torch.zeros(2, 2), torch.tensor([[1.0, float("nan")], [0.0, 1.0]]))
    assert int(m) == 3 and abs(float(s) - 3 * np.log(2)) < 1e-6


def test_requeue_flag_and_normalise():
    f = T.RequeueFlag()
    f.check()
    f.set = True
    with pytest.raises(T.RequeueRequested):
        f.check()
    with pytest.raises(ValueError):
        T.normalise_rgb(torch.zeros(1, 1, 4, 4), [0, 0, 0], [1, 1, 1])


class _MeanModel(torch.nn.Module):
    """A D4-invariant toy model: logits and A from the per-channel image mean."""

    def forward(self, x):
        a = x.mean(dim=(2, 3))
        return a[:, :2] * 3.0, a


def test_tta_is_identity_for_an_invariant_model(tmp_path):
    arr = np.random.default_rng(3).integers(0, 256, size=(4, 8, 8, 3)).astype(np.uint8)
    np.save(tmp_path / "c.npy", arr)
    ds = T.CanvasRGBSet(tmp_path / "c.npy", np.arange(4), np.zeros((4, 2), np.float32), 0, False)
    run = {"num_workers": 0, "prefetch_factor": 2}
    im = {"imagenet_mean": [0.485, 0.456, 0.406], "imagenet_std": [0.229, 0.224, 0.225]}
    L0, A0, _ = T.predict(_MeanModel(), T.loader(ds, 2, run), im, torch.device("cpu"))
    L1, A1, _ = T.predict(_MeanModel(), T.loader(ds, 2, run), im, torch.device("cpu"), tta=True)
    assert np.allclose(L0, L1) and np.array_equal(A0, A1)


# ------------------------------------------------------------------------------------------------ synthetic study
def _write_case(root: Path, iid: str, k: int) -> None:
    rng = np.random.default_rng(100 + k)
    h, w = 30, 40
    Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)).save(root / "data" / f"{iid}.jpg",
                                                                              quality=95)
    idx = np.zeros((h, w), dtype=np.int64)
    idx[:, w // 2:] = 1
    rgb = np.stack([idx & 255, (idx >> 8) & 255, (idx >> 16) & 255], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(root / "data" / f"{iid}_superpixels.png")
    m = np.zeros((h, w), dtype=np.uint8)
    m[5:25, 5:35] = 255
    Image.fromarray(m).save(root / "part1" / f"{iid}_segmentation.png")
    feats = {key: [0, 0] for key in AD.PATTERN_KEYS}
    feats["pigment_network"] = [0, k % 2]
    (root / "part2" / f"{iid}.json").write_text(json.dumps(feats), encoding="utf-8")


def _make_split(ext: Path, n: int) -> None:
    root = ext / "train"
    for d in ("data", "part1", "part2"):
        (root / d / "inner").mkdir(parents=True)                     # one top folder, as in the archives
    rows = []
    for k in range(n):
        iid = f"ISIC_{k:07d}"
        inner = {d: root / d / "inner" for d in ("data", "part1", "part2")}
        tmp = root / "_tmp"
        tmp.mkdir(exist_ok=True)
        for d, p in inner.items():
            (tmp / d).mkdir(exist_ok=True)
        _write_case(tmp, iid, k)
        for d, p in inner.items():
            for f in (tmp / d).iterdir():
                f.replace(p / f.name)
        diag = "melanoma" if k % 3 == 0 else ("seborrheic_keratosis" if k % 5 == 1 else "nevus")
        rows.append(f"{iid},{int(diag == 'melanoma')},{int(diag == 'seborrheic_keratosis')}")
    shutil.rmtree(root / "_tmp")
    (root / "part3.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _cfg(tmp: Path, weights_sha: str | None = None) -> dict:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    for k in ("root", "raw", "extracted", "cache", "weights", "artifacts", "ckpt", "results"):
        cfg["paths"][k] = str(tmp / k)
    cfg["data"]["expected_images"]["train"] = None
    cfg["folds"]["support_minimum_melanoma"] = {"fit": 1, "select": 1, "heldout": 1}   # synthetic: 10 melanoma
    if weights_sha:
        cfg["classifier"]["weights"]["resnet50"]["sha256"] = weights_sha
    return cfg


def _write_cfg(tmp: Path, cfg: dict) -> tuple[Path, Path]:
    p = tmp / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    run = yaml.safe_load(RUN_PATH.read_text(encoding="utf-8"))
    run["run"].update(microbatch={"resnet50": 4, "convnext_tiny": 4}, eval_batch=4, gradcam_batch=4, num_workers=0,
                      torch_threads=2, cache_workers=1)
    r = tmp / "run.yaml"
    r.write_text(yaml.safe_dump(run, sort_keys=False), encoding="utf-8")
    return p, r


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("study")
    _make_split(tmp / "extracted", 30)
    wdir = tmp / "weights"
    wdir.mkdir()
    torch.manual_seed(0)
    import torchvision
    torch.save(torchvision.models.resnet50(weights=None).state_dict(), wdir / "resnet50-11ad3fa6.pth")
    sha = CM.file_sha256(wdir / "resnet50-11ad3fa6.pth")
    cfg = _cfg(tmp, sha)
    cfg_path, run_path = _write_cfg(tmp, cfg)
    full = CM.load_config(cfg_path)
    rec = C.build_cache(full, "train", C.split_inputs(tmp / "extracted", "train"), tmp / "cache", 1,
                        tmp / "artifacts", {"x": "y"})
    vdir = tmp / "extracted" / "validation" / "data" / "inner"         # validation IMAGES only (label-free audit)
    vdir.mkdir(parents=True)
    rng = np.random.default_rng(900)
    for k in (900, 901):
        Image.fromarray(rng.integers(0, 256, size=(30, 40, 3), dtype=np.uint8)).save(vdir / f"ISIC_0000{k}.jpg")
    audit = C.audit_validation_links(full, tmp / "extracted", tmp / "cache", 1)
    return {"tmp": tmp, "cfg": cfg, "cfg_path": cfg_path, "run_path": run_path, "receipt": rec, "audit": audit}


def test_cache_receipt_and_verification(study):
    tmp, rec = study["tmp"], study["receipt"]
    assert rec["aggregates"]["n_images"] == 30 and rec["aggregates"]["n_groups"] == 30
    assert rec["aggregates"]["pattern_present_counts"]["pigment_network"] == 15
    assert set(rec["members"]) == set(C.member_names("train"))
    assert np.load(tmp / "cache" / "train_dhash_d4.npy").shape == (30, 8, 256)
    assert rec["aggregates"]["fold_melanoma_support"]["f0"]["fit"] >= 1
    assert set(rec["aggregates"]["fold_role_counts"]["f0"]) <= {"fit", "select", "gate", "heldout"}
    ident = C.verify_cache(tmp / "cache", "train")
    assert ident["members"] == rec["members"]
    canvas = np.load(tmp / "cache" / "train_canvas_512.npy", mmap_mode="r")
    assert canvas.shape == (30, 512, 512, 3) and canvas.dtype == np.uint8
    with pytest.raises(AD.AdapterError):                              # never rebuilt in place
        C.build_cache(CM.load_config(study["cfg_path"]), "train", C.split_inputs(tmp / "extracted", "train"),
                      tmp / "cache", 1, tmp / "artifacts", {})


def test_cache_tamper_is_detected(study, tmp_path):
    d = tmp_path / "c"
    shutil.copytree(study["tmp"] / "cache", d)
    q = d / "train_B.parquet"
    q.write_bytes(q.read_bytes() + b"x")
    with pytest.raises(AD.AdapterError):
        C.verify_cache(d, "train")


def test_partition_rules(tmp_path):
    assert C.check_partition("train", tmp_path) is None
    with pytest.raises(AD.AdapterError):
        C.check_partition("validation", tmp_path)                    # no completion verifier
    with pytest.raises(AD.AdapterError):
        C.check_partition("test", tmp_path, dict)

    def boom():
        raise RuntimeError("fold 2 incomplete")
    with pytest.raises(AD.AdapterError, match="do not verify"):
        C.check_partition("validation", tmp_path, boom)
    with pytest.raises(AD.AdapterError, match="all 24"):                # a summary that is not the verifier's
        C.check_partition("validation", tmp_path, lambda: {"verified_by": C.ADMISSION_BY, "fits": {"a": "b"}})
    with pytest.raises(AD.AdapterError):                              # the library refuses validation without it
        C.build_cache({}, "validation", {}, tmp_path, 1, tmp_path, {}, admission=None)


def test_coverage64_exact():
    cov = np.zeros((512, 512), np.float32)
    cov[:8, :4] = 1.0
    out = C.coverage64(cov)
    assert out.shape == (64, 64) and out[0, 0] == 0.5 and out.sum() == 0.5


def _fit_args(study, extra=()):
    return ["--config", str(study["cfg_path"]), "--run-config", str(study["run_path"]), "--cell", "rn50_grid",
            "--fold", "0", "--allow-cpu", "--smoke", "6", "--smoke-epochs", "2", *extra]


class _FlagAfter(T.RequeueFlag):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n

    def check(self) -> None:
        self.n -= 1
        if self.n < 0:
            raise T.RequeueRequested()


def test_fit_end_to_end_with_requeue_and_resume(study, tmp_path):
    # run A: uninterrupted, in the study tree
    assert FIT.main(_fit_args(study)) == 0
    out, ck = FIT.fit_dirs(CM.load_config(study["cfg_path"]), "rn50_grid", "0", True)
    assert (out / "stage_complete.json").is_file() and (ck / "best.pt").is_file()
    assert np.load(out / "grid_contrib_heldout.npy").shape[1:] == (4, 4)
    cal = json.loads((out / "calibration.json").read_text())
    assert set(cal["temperatures"]) == set(AD.HEADS) and 0 < cal["t_model"] <= 1
    assert FIT.main(_fit_args(study)) == 0                           # a rerun only verifies the receipts
    # run B: a copy of the configuration with its own artifact and checkpoint folders; interrupted in epoch 2
    cfg_b = copy.deepcopy(study["cfg"])
    cfg_b["paths"].update(artifacts=str(tmp_path / "art"), ckpt=str(tmp_path / "ck"), cache=str(study["tmp"] / "cache"))
    cb, rb = _write_cfg(tmp_path, cfg_b)
    args_b = ["--config", str(cb), "--run-config", str(rb), *_fit_args(study)[4:]]
    a = FIT.argparse.Namespace(cell="rn50_grid", fold="0", smoke=6, smoke_epochs=2)
    full_b = FIT.load_all(str(cb), str(rb))
    with pytest.raises(T.RequeueRequested):                          # 2 microbatches of epoch 0, select, then stop
        FIT.run_fit(a, full_b, CM.get_logger("t_b1"), torch.device("cpu"), _FlagAfter(4))
    out_b, ck_b = FIT.fit_dirs(full_b, "rn50_grid", "0", True)
    assert (ck_b / "last.pt").is_file() and not (out_b / "stage_train.json").exists()
    assert torch.load(ck_b / "last.pt", weights_only=False)["state"]["epoch"] == 1
    assert FIT.main(args_b) == 0                                     # resumes at epoch 1 and completes
    sa = torch.load(ck / "best.pt", weights_only=True)
    sb = torch.load(ck_b / "best.pt", weights_only=True)
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert np.array_equal(np.load(out / "A.npy"), np.load(out_b / "A.npy"))
    # a changed recipe never resumes an old checkpoint
    cfg_c = copy.deepcopy(cfg_b)
    cfg_c["classifier"]["lr"] = 2.0e-4
    cc, rc = _write_cfg(tmp_path, cfg_c)
    shutil.rmtree(out_b)
    with pytest.raises(RuntimeError):
        FIT.main(["--config", str(cc), "--run-config", str(rc), *_fit_args(study)[4:]])


def test_full_train_plan_rule(monkeypatch):
    recs = [{"train_done": {"best_epoch": b}, "receipt_sha256": "0" * 64} for b in (3, 7, 5, 9, 4)]
    monkeypatch.setattr(FIT, "fold_records", lambda *a, **k: recs)
    plan = FIT.full_train_plan({}, "rn50_grid", 4, 8, None, {}, torch.device("cpu"), None)
    assert plan["n_epochs"] == 6 and plan["fold_best_epochs"] == [3, 7, 5, 9, 4]


def test_fit_refuses_cpu_without_flag(study):
    with pytest.raises(RuntimeError):
        FIT.main([a for a in _fit_args(study) if a != "--allow-cpu"])


# ------------------------------------------------------------------------------------------------ download
def _zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for k, v in members.items():
            z.writestr(k, v)


def test_download_plan_gate_verify_extract(tmp_path, monkeypatch):
    cfg, run = yaml.safe_load(CFG_PATH.read_text()), yaml.safe_load(RUN_PATH.read_text())
    items = DL.plan(cfg, run)
    assert len(items) == 12 and all(i["url"] == run["download"]["base_url"] + i["name"] for i in items)
    with pytest.raises(DL.DownloadStop):
        DL.check_gate(None, run["download"]["gate_line"])
    g = tmp_path / "gate.txt"
    g.write_text("something else\n")
    with pytest.raises(DL.DownloadStop):
        DL.check_gate(g, run["download"]["gate_line"])
    g.write_text(run["download"]["gate_line"] + "\n")
    DL.check_gate(g, run["download"]["gate_line"])
    src = tmp_path / "src"
    src.mkdir()
    local = []
    test_items = [i for i in items if i["split"] == "test"]
    assert len(test_items) == 4
    for it in items[:4] + test_items:                                 # train and all four test files, file:// URLs
        f = src / it["name"]
        if f.suffix == ".zip":
            _zip(f, {f"{f.stem}/ISIC_0000000.txt": b"synthetic"})
        else:
            f.write_text("ISIC_0000000,0,0\n")
        local.append({**it, "url": f.as_uri(), "pinned": {"bytes": None, "sha256": None}})
    raw, rec = tmp_path / "raw", tmp_path / "receipts"
    rec.mkdir()
    # B-H1: record every member open, extraction and file copy; none may touch a test item
    touched = []
    real_open, real_copy = zipfile.ZipFile.open, shutil.copyfile

    def spy_open(self, name, *a, **k):
        touched.append(("open", Path(str(self.filename)).name))
        return real_open(self, name, *a, **k)

    def spy_copy(s, d, *a, **k):
        touched.append(("copy", Path(s).name))
        return real_copy(s, d, *a, **k)

    monkeypatch.setattr(zipfile.ZipFile, "open", spy_open)
    monkeypatch.setattr(DL.shutil, "copyfile", spy_copy)
    DL.download(local, raw, rec, log=lambda *_: None)
    got = json.loads((rec / DL.RECEIPT).read_text())["files"]
    for i in local:                                                   # B-M2: status and final URL provenance
        assert got[i["name"]]["http_status"] == DL.LOCAL_STATUS and got[i["name"]]["final_url"].startswith("file:")
    assert got[test_items[0]["name"]]["zip_members"] == 1               # test: central-directory listing only
    with pytest.raises(DL.DownloadStop, match="no pinned"):           # a null pin refuses verification
        DL.verify(local, raw, rec)
    local = [{**i, "pinned": {"bytes": got[i["name"]]["bytes"], "sha256": got[i["name"]]["sha256"]}} for i in local]
    wrong = [dict(i) for i in local]
    wrong[0]["pinned"] = {"bytes": wrong[0]["pinned"]["bytes"], "sha256": "0" * 64}
    with pytest.raises(DL.DownloadStop, match="pinned"):              # a differing pin is a stop
        DL.verify(wrong, raw, rec)
    r = DL.verify(local, raw, rec)
    assert r["files"][local[0]["name"]]["sha256"] == CM.file_sha256(src / local[0]["name"])
    DL.download(local, raw, rec, log=lambda *_: None)                # present files are verified, not refetched
    layout = run["layout"]
    DL.extract(local, raw, tmp_path / "ext", layout)
    assert (tmp_path / "ext" / "train" / "part3.csv").is_file()
    assert C.resolve_dir(tmp_path / "ext" / "train" / "data").name == "ISIC-2017_Training_Data"
    assert not (tmp_path / "ext" / "test").exists()                   # test files are never extracted here
    test_names = {i["name"] for i in test_items}
    assert touched and not [t for t in touched if t[1] in test_names], touched
    assert not [p for p in (tmp_path / "ext").rglob("*") if "Test" in p.name]
    with pytest.raises(DL.DownloadStop):
        DL.extract(local, raw, tmp_path / "ext", layout)              # never merges into existing folders
    (raw / local[3]["name"]).write_text("changed\n")
    with pytest.raises(DL.DownloadStop):
        DL.verify(local, raw, rec)


def test_download_failure_publishes_no_file_and_records_the_reason(tmp_path):
    it = {"split": "train", "kind": "part3", "name": "ISIC-2017_Training_Part3_GroundTruth.csv",
          "url": (tmp_path / "absent.csv").as_uri(), "published_size": "43KB", "pinned": {"bytes": None, "sha256": None}}
    raw, rec = tmp_path / "raw", tmp_path / "receipts"
    rec.mkdir()
    with pytest.raises(DL.FetchFailed):
        DL.download([it], raw, rec, log=lambda *_: None)
    r = json.loads((rec / DL.RECEIPT).read_text())
    assert r["files"] == {} and len(r["failures"]) == 1 and r["failures"][0]["name"] == it["name"]
    assert len(r["failures"][0]["reason"]) <= 200
    assert not list(raw.iterdir())                                    # neither the file nor a partial


def test_zip_listing_refuses_unsafe_members(tmp_path):
    _zip(tmp_path / "bad.zip", {"../evil.txt": b"x"})
    with pytest.raises(DL.DownloadStop):
        DL.zip_listing(tmp_path / "bad.zip")


# ------------------------------------------------------------------------------------------------ code archive
def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=__PIXTRA_CONTACT_ACF397C6DB84__", "-c", "user.name=t", *args],
                   check=True, capture_output=True)


def test_code_archive_pack_unpack_verify(tmp_path):
    repo = tmp_path / "repo"
    for p in ("isic/a.py", "src/cxr_audit/b.py", "configs/v4/m.yaml", "pyproject.toml", "uv.lock", ".python-version",
              "pilot/secret.py"):
        (repo / p).parent.mkdir(parents=True, exist_ok=True)
        (repo / p).write_text(p + "\n", encoding="utf-8", newline="\n")
    _git(repo.parent, "init", "-q", str(repo))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "t")
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    tar = CA.pack(repo, head, tmp_path / "out")
    man = Path(str(tar) + ".manifest.json")
    members = json.loads(man.read_text())["members"]
    assert "pilot/secret.py" not in members and "isic/a.py" in members
    dest = CA.unpack(tar, man, tmp_path / "code")
    assert CA.verify_tree(dest, man) == head
    (dest / ".venv").mkdir()
    (dest / ".venv" / "x").write_text("ok")
    assert CA.verify_tree(dest, man) == head
    (dest / "isic" / "a.py").write_text("changed\n")
    with pytest.raises(CA.ArchiveStop):
        CA.verify_tree(dest, man)
    (repo / "uv.lock").write_text("dirty\n")
    with pytest.raises(CA.ArchiveStop):
        CA.pack(repo, head, tmp_path / "out2")


# ------------------------------------------------------------------------------------------------ Slurm files
def _usable_bash() -> str:
    """A Bash that can run scripts here (review B-L1): ``ISIC_TEST_BASH`` if set; else, on Windows, the Git for
    Windows Bash next to the git on PATH (never the WSL launcher in system32); else ``bash`` on PATH. The choice is
    checked by running it; no usable Bash is a test FAILURE, never a silent skip."""
    import os
    import platform
    cands = [os.environ.get("ISIC_TEST_BASH")]
    if platform.system() == "Windows":
        git = shutil.which("git")
        if git:                                                       # <Git>/cmd, <Git>/bin or <Git>/mingw64/bin
            for root in Path(git).resolve().parents[:3]:
                cands += [str(root / "bin" / "bash.exe"), str(root / "usr" / "bin" / "bash.exe")]
    else:
        cands.append(shutil.which("bash"))
    for c in cands:
        if not c or not Path(c).is_file() or "system32" in c.lower():
            continue
        r = subprocess.run([c, "-c", "echo ok"], capture_output=True, text=True, check=False)
        if r.returncode == 0 and r.stdout.strip() == "ok":
            return c
    pytest.fail("no usable Bash found: set ISIC_TEST_BASH to a Bash that can run scripts (not the WSL launcher)")


def test_slurm_files():
    files = sorted((ISIC / "slurm").glob("*")) + sorted((ISIC / "scripts").glob("*.sh"))
    bash = _usable_bash()
    for f in files:
        text = f.read_bytes()
        assert b"\r" not in text and text.isascii(), f.name
        if f.suffix == ".sbatch":
            assert b"#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__" in text and b"%CELL%" not in text, f.name
        r = subprocess.run([bash, "-n", f.as_posix()], capture_output=True, text=True, check=False)
        assert r.returncode == 0, (f.name, r.stderr)
    run = yaml.safe_load(RUN_PATH.read_text())["run"]
    cfg = yaml.safe_load(CFG_PATH.read_text())
    for mb in run["microbatch"].values():
        assert cfg["classifier"]["effective_batch"] % mb == 0


_STUB_PY = """#!/bin/bash
# stub interpreter: the code check passes; the step records its start and exits with STUB_RC
case "$*" in *code_archive.py*) exit 0 ;; esac
echo started >> "$STUB_LOG"
exit "${STUB_RC:-0}"
"""
_STUB_SCONTROL = """#!/bin/bash
echo "$*" >> "$STUB_LOG"
exit "${STUB_SC_RC:-0}"
"""


@pytest.mark.parametrize(("count", "step_rc", "sc_rc", "want_rc", "started", "requeued"), [
    (0, 0, 0, 0, True, False),        # a first run that completes
    (3, 0, 0, 0, True, False),        # a count AT the bound is admitted
    (4, 0, 0, 97, False, False),      # a scheduler-driven restart above the bound: STOP before any Python starts
    (9, 99, 0, 97, False, False),
    (2, 99, 0, 99, True, True),       # cooperative requeue below the bound: requeue, then exit NON-zero
    (3, 99, 0, 97, True, False),      # cooperative requeue at the bound: STOP, no further requeue
    (1, 99, 1, 98, True, True),       # the requeue request failed: STOP
    (0, 5, 0, 5, True, False),        # any other failure is passed on
])
def test_run_step_restart_admission(tmp_path, count, step_rc, sc_rc, want_rc, started, requeued):
    bash = _usable_bash()
    (tmp_path / "root" / "code" / "abc").mkdir(parents=True)
    py, sc, log = tmp_path / "py.sh", tmp_path / "sc.sh", tmp_path / "stub.log"
    py.write_bytes(_STUB_PY.encode())
    sc.write_bytes(_STUB_SCONTROL.encode())
    script = ('export ISIC_ROOT="$1" ISIC_COMMIT=abc ISIC_PYTHON="$2" ISIC_SCONTROL="$3" STUB_LOG="$4" '
              'SLURM_RESTART_COUNT="$5" STUB_RC="$6" STUB_SC_RC="$7" SLURM_JOB_ID=4242; exec bash "$8" isic/steps/fit.py')
    r = subprocess.run([bash, "-c", script, "x", (tmp_path / "root").as_posix(), py.as_posix(), sc.as_posix(),
                        log.as_posix(), str(count), str(step_rc), str(sc_rc), (ISIC / "slurm" / "run_step.sh").as_posix()],
                       capture_output=True, text=True, check=False, timeout=60)
    lines = log.read_text().splitlines() if log.exists() else []
    assert r.returncode == want_rc, (r.stdout, r.stderr)
    assert ("started" in lines) == started
    assert ("requeue 4242" in lines) == requeued


_STUB_PY_REAL = """#!/bin/bash
# stub interpreter: the code check passes; the step itself runs under the real Python of this test run
case "$*" in *code_archive.py*) exit 0 ;; esac
exec "$REAL_PY" "$@"
"""
_STEP_PROBE = """import importlib.util, json, os, sys
json.dump({"path": sys.path, "fake": importlib.util.find_spec("isic_fake_site_mod") is not None,
           "env": {k: os.environ.get(k) for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE",
                                                  "PYTHONNOUSERSITE")}},
          open(os.environ["STEP_OUT"], "w"))
"""


def test_run_step_keeps_site_python_paths_out_of_the_step(tmp_path):
    """Integrator 174330Z: a PYTHONPATH (and PYTHONHOME, PYTHONSTARTUP, PYTHONUSERBASE) from the job's login shell
    never reaches a step; user site-packages are off. A broken PYTHONHOME would stop the interpreter, so the step
    running at all also shows it was unset."""
    bash = _usable_bash()
    code = tmp_path / "root" / "code" / "abc"
    code.mkdir(parents=True)
    (code / "probe_step.py").write_text(_STEP_PROBE)
    site = tmp_path / "site"
    site.mkdir()
    (site / "isic_fake_site_mod.py").write_text("X = 1\n")
    py, out = tmp_path / "py.sh", tmp_path / "step.json"
    py.write_bytes(_STUB_PY_REAL.encode())
    script = ('export ISIC_ROOT="$1" ISIC_COMMIT=abc ISIC_PYTHON="$2" REAL_PY="$3" STEP_OUT="$4" PYTHONPATH="$5" '
              'PYTHONHOME="$6" PYTHONSTARTUP="$7" PYTHONUSERBASE="$6" SLURM_RESTART_COUNT=0 SLURM_JOB_ID=4243; '
              'exec bash "$8" probe_step.py')
    r = subprocess.run([bash, "-c", script, "x", (tmp_path / "root").as_posix(), py.as_posix(),
                        Path(sys.executable).as_posix(), str(out), str(site), str(tmp_path / "no_such_home"),
                        str(site / "isic_fake_site_mod.py"), (ISIC / "slurm" / "run_step.sh").as_posix()],
                       capture_output=True, text=True, check=False, timeout=60)
    assert r.returncode == 0, (r.stdout, r.stderr)
    got = json.loads(out.read_text())
    assert not got["fake"]
    assert all(Path(p).resolve() != site.resolve() for p in got["path"] if p)
    assert got["env"] == {"PYTHONPATH": None, "PYTHONHOME": None, "PYTHONSTARTUP": None, "PYTHONUSERBASE": None,
                          "PYTHONNOUSERSITE": "1"}


_RQ_SBATCH = """#!/bin/bash
# stub sbatch: records its arguments, answers ids 7001, 7002, ...
n=$(( $(cat "$STUB_DIR/n" 2>/dev/null || echo 7000) + 1 )); echo "$n" > "$STUB_DIR/n"
echo "sbatch $*" >> "$STUB_DIR/calls"
if [ "$n" = "$(cat "$STUB_DIR/fail_id" 2>/dev/null)" ]; then echo "sbatch: error: refused" >&2; exit 1; fi
echo "$n"
"""
_RQ_SACCT = """#!/bin/bash
cat "$STUB_DIR/rows"
"""
_RQ_SCANCEL = """#!/bin/bash
echo "scancel $*" >> "$STUB_DIR/calls"
"""


def _rq(tmp_path, mode, rows=None, epochs=None, n=None):
    bash = _usable_bash()
    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    for name, body in (("sbatch", _RQ_SBATCH), ("sacct", _RQ_SACCT), ("scancel", _RQ_SCANCEL)):
        (stub / name).write_bytes(body.encode())
    if rows is not None:
        (stub / "rows").write_text("".join(r + "\n" for r in rows))
    script = ('export STUB_DIR="$1" ISIC_SBATCH="bash $1/sbatch" ISIC_SACCT="bash $1/sacct" '
              'ISIC_SCANCEL="bash $1/scancel"; [ -z "$5" ] || export ISIC_SMOKE_EPOCHS="$5"; '
              '[ -z "$6" ] || export ISIC_SMOKE_N="$6"; exec bash "$2" "$3" "$4" abc')
    r = subprocess.run([bash, "-c", script, "x", stub.as_posix(), (ISIC / "slurm" / "smoke_requeue.sh").as_posix(),
                        mode, (tmp_path / "root").as_posix(), "" if epochs is None else str(epochs),
                        "" if n is None else str(n)],
                       capture_output=True, text=True, check=False, timeout=60)
    calls = (stub / "calls").read_text().splitlines() if (stub / "calls").exists() else []
    return r, calls


def _fit_log_line(kind: str) -> str:
    """The test fit's real log line (integrator 185300Z F1): formatted from fit.py's own format strings with the
    arguments fit.py passes for the requeue test (cell cnxt_grid, fit = a.fold = "1"), so a format drift fails here."""
    import re
    src = (ISIC / "steps" / "fit.py").read_text(encoding="utf-8")
    if kind == "resumed":
        fmt = re.search(r'log\.info\("(resumed %s %s at epoch %d[^"]*)"', src).group(1)
        return fmt % ("cnxt_grid", "1", 1, 0.1, 0)
    fmt = re.search(r'log\.info\("(%s %s epoch %2d[^"]*)"', src).group(1)
    return fmt % ("cnxt_grid", "1", 0, 0.5, 0.1, 0.6, 30.0, 2.0, "")


def test_smoke_requeue_submit_records_epochs_and_never_orphans_the_fit(tmp_path):
    """Integrator 185300Z F2/F3: ISIC_SMOKE_EPOCHS sets --smoke-epochs and is recorded; FIT= is written right after
    the fit's sbatch; a failing dummy sbatch cancels the fit and STOPs, and a second submit is still refused."""
    r, calls = _rq(tmp_path, "submit", epochs=6)
    assert r.returncode == 0 and "epochs=6" in r.stdout and "--smoke-epochs 6" in calls[0]
    assert "EPOCHS=6" in (tmp_path / "root" / "records" / "smoke_requeue" / "state.txt").read_text()
    other = tmp_path / "other"
    other.mkdir()
    assert _rq(other, "submit", epochs=1)[0].returncode == 2                     # at least 2 epochs
    (other / "stub" / "fail_id").write_text("7002\n")                          # the dummy's sbatch fails
    r, calls = _rq(other, "submit")
    state = (other / "root" / "records" / "smoke_requeue" / "state.txt").read_text()
    assert r.returncode == 2 and "REQUEUE_TEST_STOP" in r.stdout and "fit 7001 cancelled" in r.stdout
    assert "FIT=7001" in state and "CANCELLED_FIT=" in state and "DEP=" not in state
    assert calls[-1] == "scancel 7001"
    r2, calls2 = _rq(other, "submit")
    assert r2.returncode == 2 and len(calls2) == len(calls)                     # no second submit


def test_smoke_requeue_submit_takes_n_fit_images(tmp_path):
    """Integrator 190730Z: ISIC_SMOKE_N (default 64) sets --smoke and is recorded; below 16 or not an integer: STOP
    before any sbatch."""
    r, calls = _rq(tmp_path, "submit", epochs=12, n=1277)
    assert r.returncode == 0 and "epochs=12 n=1277" in r.stdout, (r.stdout, r.stderr)
    assert "--smoke 1277 --smoke-epochs 12" in calls[0]
    assert "N=1277" in (tmp_path / "root" / "records" / "smoke_requeue" / "state.txt").read_text()
    for i, bad in enumerate(("15", "0", "x", "1e3", "-20")):
        d = tmp_path / f"bad{i}"
        d.mkdir()
        r, calls = _rq(d, "submit", n=bad)
        assert r.returncode == 2 and "ISIC_SMOKE_N must be an integer >= 16" in r.stdout and calls == [], bad
        assert not (d / "root" / "records" / "smoke_requeue" / "state.txt").exists()
    d = tmp_path / "ok16"
    d.mkdir()
    assert _rq(d, "submit", n=16)[0].returncode == 0


def test_fit_log_lines_match_the_requeue_check_patterns():
    text = (ISIC / "slurm" / "smoke_requeue.sh").read_text(encoding="ascii")
    assert "epoch  0" in _fit_log_line("epoch") and 'grep -q "epoch  0"' in text
    assert "resumed cnxt_grid 1 at epoch" in _fit_log_line("resumed")
    assert 'grep -c "resumed cnxt_grid 1 at epoch"' in text


def test_smoke_requeue_submit_puts_the_dependent_on_gpu_test_qos(tmp_path):
    """Integrator 183700Z (a): the afterok dummy job runs on gpu with test QoS and 2 min (no CPU allocation); the
    test fit keeps --requeue and the study's signal setting; the state file is written once."""
    r, calls = _rq(tmp_path, "submit")
    assert r.returncode == 0 and "SUBMITTED fit=7001 dependent=7002 epochs=3" in r.stdout, (r.stdout, r.stderr)
    fit, dep = calls
    assert "--requeue" in fit and "--signal=B:USR1@600" in fit and "isic/steps/fit_start.py" in fit
    assert "--open-mode=append" in fit and "--partition=gpu" in fit
    assert "--dependency=afterok:7001" in dep
    assert "--partition=gpu" in dep and "--qos=test" in dep and "--time=00:02:00" in dep
    assert "--partition=cpu" not in dep
    state = (tmp_path / "root" / "records" / "smoke_requeue" / "state.txt").read_text()
    assert "FIT=7001\nEPOCHS=3\nN=64\nDEP=7002\nSUBMITTED=" in state
    assert "--smoke-epochs 3" in fit and "--smoke 64 " in fit
    r2, calls2 = _rq(tmp_path, "submit")
    assert r2.returncode == 2 and "REQUEUE_TEST_STOP" in r2.stdout and len(calls2) == 2
    text = (ISIC / "slurm" / "smoke_requeue.sh").read_text(encoding="ascii")
    assert not any(ln.strip().startswith(("sleep", "while", "for ")) for ln in text.splitlines())   # no wait loop
    assert "--partition=cpu" not in text


def test_smoke_requeue_check_signals_once_then_judges(tmp_path):
    """Integrator 183700Z (b): `check` is one pass. It signals USR1 once the fit is RUNNING with its first epoch
    logged, then waits for the dummy job, then judges OK only on: a REQUEUED record, restart 0 and 1 logged by
    run_step.sh, a resume from last.pt, the fit COMPLETED and the dummy started at or after the fit's end."""
    root = tmp_path / "root"
    assert _rq(tmp_path, "check")[0].returncode == 2                   # no state file yet
    assert _rq(tmp_path, "submit")[0].returncode == 0
    d = root / "records" / "smoke_requeue"
    log = root / "artifacts" / "smoke" / "cnxt_grid" / "fold1" / "fit.log"
    r, calls = _rq(tmp_path, "check", ["7001|PENDING|0:0|Unknown|Unknown", "7002|PENDING|0:0|Unknown|Unknown"])
    assert r.returncode == 3 and "REQUEUE_TEST_PENDING" in r.stdout
    running = ["7001|RUNNING|0:0|2026-11-19T19:00:00|Unknown", "7002|PENDING|0:0|Unknown|Unknown"]
    r, calls = _rq(tmp_path, "check", running)                         # running, no epoch line yet: no signal
    assert r.returncode == 3 and not any(c.startswith("scancel") for c in calls)
    log.parent.mkdir(parents=True)
    log.write_text("x " + _fit_log_line("epoch") + "\n")
    r, calls = _rq(tmp_path, "check", running)
    assert r.returncode == 3 and "scancel --signal=USR1 --batch 7001" in calls
    assert "SIGNALLED=" in (d / "state.txt").read_text()
    r, calls = _rq(tmp_path, "check", running)                         # signalled already: never a second signal
    assert r.returncode == 3 and sum(c.startswith("scancel") for c in calls) == 1
    (d / "fit_7001.out").write_text("job 7001 array none restart 0 host h gpu 0 start t\n"
                                    "job 7001 array none restart 1 host h gpu 0 start t\n")
    with log.open("a") as fh:
        fh.write("x " + _fit_log_line("resumed") + "\n")
    good = ["7001|REQUEUED|0:0|2026-11-19T19:00:00|2026-11-19T19:05:00",
            "7001|COMPLETED|0:0|2026-11-19T19:06:00|2026-11-19T19:12:00",
            "7002|COMPLETED|0:0|2026-11-19T19:12:30|2026-11-19T19:12:31"]
    r, _ = _rq(tmp_path, "check", good)
    assert r.returncode == 0 and "REQUEUE_TEST_OK" in r.stdout, (r.stdout, r.stderr)
    for rows, why in ((good[1:], "no REQUEUED record"),
                      (good[:2] + ["7002|COMPLETED|0:0|2026-11-19T19:11:00|2026-11-19T19:11:01"], "dependent started"),
                      (good[:2] + ["7002|CANCELLED by 0|0:0|Unknown|2026-11-19T19:12:00"], "dependent job ended")):
        r, _ = _rq(tmp_path, "check", rows)
        assert r.returncode == 1 and "REQUEUE_TEST_FAIL" in r.stdout and why in r.stdout, (rows, r.stdout)
    (d / "fit_7001.out").write_text("job 7001 array none restart 0 host h gpu 0 start t\n")
    r, _ = _rq(tmp_path, "check", good)
    assert r.returncode == 1 and "restart 0 and 1" in r.stdout


def test_smoke_requeue_check_fails_when_the_fit_ends_before_the_signal(tmp_path):
    assert _rq(tmp_path, "submit")[0].returncode == 0
    r, calls = _rq(tmp_path, "check", ["7001|COMPLETED|0:0|2026-11-19T19:00:00|2026-11-19T19:03:00",
                                       "7002|COMPLETED|0:0|2026-11-19T19:03:10|2026-11-19T19:03:11"])
    assert r.returncode == 1 and "before the USR1 signal" in r.stdout and not any(c.startswith("scancel") for c in calls)


def test_cache_refuses_when_fold_support_is_short(study, tmp_path):
    cfg = copy.deepcopy(study["cfg"])
    cfg["folds"]["support_minimum_melanoma"] = {"heldout": 50}
    cp, _ = _write_cfg(tmp_path, cfg)
    with pytest.raises(AD.AdapterError):
        C.build_cache(CM.load_config(cp), "train", C.split_inputs(study["tmp"] / "extracted", "train"),
                      tmp_path / "cache", 1, tmp_path / "artifacts", {})
    assert not (tmp_path / "cache" / C.receipt_name("train")).exists()


def test_validation_audit_is_label_free_and_finds_rotated_copies(study, tmp_path):
    cache = tmp_path / "cache"
    shutil.copytree(study["tmp"] / "cache", cache)
    for f in (C.AUDIT_NAME, C.AUDIT_PAIRS):                           # the fixture's audit; this test makes its own
        (cache / f).unlink()
    vdir = tmp_path / "extracted" / "validation" / "data" / "ISIC-2017_Validation_Data"
    vdir.mkdir(parents=True)
    src = np.asarray(Image.open(study["tmp"] / "extracted" / "train" / "data" / "inner" / "ISIC_0000003.jpg"))
    Image.fromarray(np.ascontiguousarray(np.rot90(src))).save(vdir / "ISIC_0000900.jpg", quality=95)
    Image.fromarray(np.full((30, 40, 3), 90, np.uint8)).save(vdir / "ISIC_0000901.jpg", quality=95)
    (vdir / "ISIC_0000900_superpixels.png").write_bytes(b"never opened")   # only images are read
    # no part1, part2 or part3 exists for validation: the audit must not need them
    rec = C.audit_validation_links(CM.load_config(study["cfg_path"]), tmp_path / "extracted", cache, 1)
    assert rec["label_free"] and rec["n_validation_images"] == 2
    assert rec["n_linked_validation_images"] == 1 and rec["n_linked_train_images"] == 1
    assert rec["train_cache_receipt_sha256"] == C.verify_cache(cache, "train")["receipt_sha256"]
    assert len(rec["validation_images_sha256"]) == 64 and set(rec["code_sha256"]) == set(C.AUDIT_CODE_FILES)
    with pytest.raises(AD.AdapterError):                              # runs once
        C.audit_validation_links(CM.load_config(study["cfg_path"]), tmp_path / "extracted", cache, 1)


def test_fit_admission_needs_a_current_audit(study, tmp_path):
    """Review B-M3: smoke and study fits (and the memory probe) refuse a missing, stale or altered audit."""
    cache = tmp_path / "cache"
    shutil.copytree(study["tmp"] / "cache", cache)
    cfg = copy.deepcopy(study["cfg"])
    cfg["paths"]["cache"] = str(cache)
    cp, rp = _write_cfg(tmp_path, cfg)
    full = FIT.load_all(str(cp), str(rp))
    ident = FIT.load_inputs(full)[3]
    assert ident["validation_audit"]["audit_sha256"] == CM.file_sha256(cache / C.AUDIT_NAME)
    rec = json.loads((cache / C.AUDIT_NAME).read_text())
    for key, value in (("train_cache_receipt_sha256", "0" * 64), ("grouping_sha256", "1" * 64),
                       ("label_free", False)):
        (cache / C.AUDIT_NAME).write_text(json.dumps({**rec, key: value}))
        with pytest.raises(AD.AdapterError, match=key):
            FIT.load_inputs(full)
    (cache / C.AUDIT_NAME).write_text(json.dumps(rec))
    (cache / C.AUDIT_PAIRS).write_bytes((cache / C.AUDIT_PAIRS).read_bytes() + b"x")
    with pytest.raises(AD.AdapterError, match="differs"):
        FIT.load_inputs(full)
    cfg2 = copy.deepcopy(cfg)
    cfg2["grouping"]["max_hamming"] = 9                              # other grouping settings: a new audit is needed
    (tmp_path / "g").mkdir()
    cp2, rp2 = _write_cfg(tmp_path / "g", cfg2)
    with pytest.raises(AD.AdapterError, match="grouping_sha256"):
        FIT.load_inputs(FIT.load_all(str(cp2), str(rp2)))
    (cache / C.AUDIT_NAME).unlink()
    with pytest.raises(AD.AdapterError, match="missing"):
        FIT.main(["--config", str(cp), "--run-config", str(rp), *_fit_args(study)[4:]])


def _fake_complete(cfg: dict, cell: str, fit: str, inputs: dict, smoke: dict | None = None) -> None:
    """Writes a 'complete' stage receipt with EXACTLY the identity and member set the verifier expects (synthetic
    bytes): the verifier checks identity, members and hashes; it cannot and does not judge the content."""
    dev = torch.device("cpu")
    full = fit == "full"
    mb, accum, choice = FIT.microbatch(cfg, cell, Path(cfg["paths"]["ckpt"]), dev)
    out, ck = FIT.fit_dirs(cfg, cell, fit, False)
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    plan = FIT.full_train_plan(cfg, cell, mb, accum, choice, inputs, dev, None) if full else None
    req = FIT.required("complete", out, ck, cell, full)
    for f in req:
        if f.name == "train_done.json":
            CM.atomic_write_json(f, {"cell": cell, "fit": fit, "best_epoch": 2})
        else:
            f.write_bytes(f"{cell}/{fit}/{f.name}".encode())
    ident = FIT.make_identity(cfg, cell, fit, smoke, dev, mb, accum, choice, inputs, plan)
    CM.StageStore(out, ident).commit("complete", req)


def test_study_completion_verifier_refusals(study, tmp_path):
    """Reviews M7/B-M1: validation is admitted only by the full completion verifier of every study fit."""
    cfg = copy.deepcopy(study["cfg"])
    cfg["paths"].update(artifacts=str(tmp_path / "art"), ckpt=str(tmp_path / "ck"))
    cp, rp = _write_cfg(tmp_path, cfg)
    full = FIT.load_all(str(cp), str(rp))
    inputs = FIT.load_inputs(full)[3]
    cpu, cells = torch.device("cpu"), ("rn50_grid",)
    with pytest.raises(AD.AdapterError, match="no complete"):        # nothing written yet
        FIT.verify_study_complete(full, cpu, cells)
    for fit in FIT.FITS:
        _fake_complete(full, "rn50_grid", fit, inputs)
    summary = FIT.verify_study_complete(full, cpu, cells)
    assert summary["verified_by"] == C.ADMISSION_BY and len(summary["fits"]) == 6
    out, _ = FIT.fit_dirs(full, "rn50_grid", "2", False)
    receipt = (out / "stage_complete.json").read_bytes()
    # a placeholder receipt
    (out / "stage_complete.json").write_text(json.dumps({"schema": "isic2017.stage/1", "stage": "complete"}))
    with pytest.raises(AD.AdapterError):
        FIT.verify_study_complete(full, cpu, cells)
    (out / "stage_complete.json").write_bytes(receipt)
    # a changed output, then a missing output
    a = (out / "A.npy").read_bytes()
    (out / "A.npy").write_bytes(a + b"x")
    with pytest.raises(AD.AdapterError):
        FIT.verify_study_complete(full, cpu, cells)
    (out / "A.npy").unlink()
    with pytest.raises(AD.AdapterError):
        FIT.verify_study_complete(full, cpu, cells)
    (out / "A.npy").write_bytes(a)
    assert FIT.verify_study_complete(full, cpu, cells)["fits"] == summary["fits"]
    # a smoke receipt in the study tree
    _fake_complete(full, "rn50_grid", "2", inputs, smoke={"n": 6, "epochs": 2})
    with pytest.raises(AD.AdapterError, match="another run identity"):
        FIT.verify_study_complete(full, cpu, cells)
    _fake_complete(full, "rn50_grid", "2", inputs)
    # a changed recipe (the receipts were written under the old one)
    cfg_r = copy.deepcopy(cfg)
    cfg_r["classifier"]["lr"] = 2.0e-4
    (tmp_path / "r").mkdir()
    cr, rr = _write_cfg(tmp_path / "r", cfg_r)
    with pytest.raises(AD.AdapterError):
        FIT.verify_study_complete(FIT.load_all(str(cr), str(rr)), cpu, cells)
    # all four cells are required by default, and check_partition wraps the refusal
    with pytest.raises(AD.AdapterError):
        C.check_partition("validation", full["paths"]["artifacts"], lambda: FIT.verify_study_complete(full, cpu))


def test_cache_cli_refuses_validation_before_listing_any_file(study, tmp_path, monkeypatch):
    import cache as CACHE_STEP  # isic/steps/cache.py
    cfg = copy.deepcopy(study["cfg"])
    cfg["paths"].update(artifacts=str(tmp_path / "art"), ckpt=str(tmp_path / "ck"))
    cp, rp = _write_cfg(tmp_path, cfg)

    def no_listing(*a, **k):
        raise AssertionError("a validation file was listed before admission")
    monkeypatch.setattr(CACHE_STEP.C, "split_inputs", no_listing)
    for split in ("validation", "test"):
        with pytest.raises(AD.AdapterError):
            CACHE_STEP.main(["--config", str(cp), "--run-config", str(rp), "--split", split, "--fit-device", "cpu"])


def test_main_maps_a_requeue_to_exit_99(study, monkeypatch):
    class _Set(T.RequeueFlag):
        def install(self):
            self.set = True
            return self
    monkeypatch.setattr(FIT.T, "RequeueFlag", _Set)
    cfg_args = _fit_args(study)
    cfg_args[cfg_args.index("--fold") + 1] = "1"                       # a fold not trained by the other tests
    assert FIT.main(cfg_args) == T.REQUEUE_EXIT
