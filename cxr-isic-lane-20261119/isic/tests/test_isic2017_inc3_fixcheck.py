"""Synthetic controls for the increment 3 fix-check (reviews/20261119-111918Z): R-M3, the A5 centre point as the
membership of the image's centre point in the FULL-RESOLUTION masks, computed at cache construction under the
documented half-open convention (an off-centre pixel in the centre's 8 x 8 cell misses, a true centre pixel hits, odd
and even sides), bound in the cache receipt; R-M1a, the figure-record admission witness before any fit step (a record
admitted after the smoke fit, after a study fit started or after a memory probe is refused; an invalid record is
refused; the admission is once) and the reviewed start wrapper (no witness: nothing starts; it writes a start record
binding the witness and passes the fit step's exit code through, 99 included); the Slurm fit jobs launch through the
wrapper. The validation-pass side of N-H1, R-M1a and R-M1b is in test_isic2017_inc3_sealing.py and the producer /
validator walk controls in test_isic2017_figure_select.py. No ISIC data, no network. Exploratory, not pre-registered."""
from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC.parent / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts"), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import figure_admission as FADM  # isic/steps/figure_admission.py
import fit as FIT
import fit_start as FST
import inc3_study as ST
import numpy as np
import pytest
from isic2017 import adapter as AD
from isic2017 import cache as C
from isic2017 import common as CM
from isic2017 import fit_admission as FA
from isic2017 import train as T
from PIL import Image


# ------------------------------------------------------------------------------------------------ R-M3
def _pats(shape, centre_value: bool) -> dict[str, np.ndarray]:
    m = np.zeros(shape, dtype=bool)
    r, c = C.centre_pixel(*shape)
    m[r, c] = centre_value
    return {p: m.copy() if k == 0 else np.zeros(shape, dtype=bool) for k, p in enumerate(AD.PATTERNS)}


def test_centre_pixel_convention_for_odd_and_even_sides():
    """(W / 2, H / 2) in half-open native pixels: odd side -> the middle pixel; even side -> the lower-right of the
    four middle pixels (index side / 2)."""
    assert C.centre_pixel(5, 7) == (2, 3) and C.centre_pixel(31, 41) == (15, 20)        # odd: exact middle
    assert C.centre_pixel(4, 6) == (2, 3) and C.centre_pixel(512, 512) == (256, 256)    # even: lower-right
    assert C.centre_pixel(1, 1) == (0, 0) and C.centre_pixel(30, 41) == (15, 20)
    with pytest.raises(AD.AdapterError):
        C.centre_pixel(0, 3)
    assert C.CENTRE_POINT["columns"] == ["lesion", *AD.PATTERNS] and C.CENTRE_POINT["even_side"].startswith("lower")


def test_a_same_cell_off_centre_pixel_misses_where_the_old_cell_rule_hit():
    """The fix-check counterexample: centre (256, 256) of a 512 x 512 image, one lesion pixel at (263, 263) in the
    same 8 x 8 cell [256, 264): the coverage of that cell is 1/64 (the old rule called it a hit); the full-resolution
    membership is a miss. A lesion pixel exactly at the centre is a hit."""
    lesion = np.zeros((512, 512), dtype=bool)
    lesion[263, 263] = True
    _, geom = AD.to_canvas(np.zeros((512, 512, 3), dtype=np.uint8), 512)
    cov64 = C.coverage64(AD.mask_to_canvas(lesion, geom))
    assert cov64[32, 32] == pytest.approx(1 / 64) and cov64[32, 32] > 0              # old rule: "hit"
    assert C.centre_hits(lesion, _pats(lesion.shape, True)).tolist() == [0, 0, 0, 0, 0]  # R_p needs the lesion too
    lesion[256, 256] = True
    assert C.centre_hits(lesion, _pats(lesion.shape, True)).tolist() == [1, 1, 0, 0, 0]
    assert C.centre_hits(lesion, _pats(lesion.shape, False)).tolist() == [1, 0, 0, 0, 0]
    only = np.zeros((512, 512), dtype=bool)
    only[255, 255] = True                                                   # the upper-left middle pixel: a miss
    assert C.centre_hits(only, _pats(only.shape, False))[0] == 0


@pytest.mark.parametrize(("h", "w", "on", "hit"), [
    (31, 41, (15, 20), 1), (31, 41, (15, 21), 0), (31, 41, (14, 20), 0),   # odd sides: only the middle pixel
    (30, 40, (15, 20), 1), (30, 40, (14, 19), 0), (30, 41, (15, 20), 1),   # even: lower-right; mixed parity
])
def test_odd_and_even_geometry(h, w, on, hit):
    lesion = np.zeros((h, w), dtype=bool)
    lesion[on] = True
    assert C.centre_hits(lesion, _pats((h, w), False))[0] == hit


def _case(root: Path, h: int, w: int, lesion_px: list[tuple[int, int]], centre_pattern: bool) -> dict:
    """One synthetic case: two superpixels (the centre pixel alone, and the rest); pattern 0 on the centre one."""
    for d in ("data", "part1", "part2"):
        (root / d).mkdir(parents=True, exist_ok=True)
    iid = "ISIC_0000042"
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)).save(root / "data" / f"{iid}.jpg")
    sp = np.ones((h, w), dtype=np.int64)
    sp[C.centre_pixel(h, w)] = 0
    Image.fromarray(np.stack([sp, sp * 0, sp * 0], axis=-1).astype(np.uint8)).save(root / "data" /
                                                                                   f"{iid}_superpixels.png")
    m = np.zeros((h, w), dtype=np.uint8)
    for px in lesion_px:
        m[px] = 255
    Image.fromarray(m).save(root / "part1" / f"{iid}_segmentation.png")
    feats = {k: [0, 0] for k in AD.PATTERN_KEYS}
    feats["pigment_network"] = [1 if centre_pattern else 0, 0]
    (root / "part2" / f"{iid}.json").write_text(json.dumps(feats), encoding="utf-8")
    return {"image_id": iid, "image_path": root / "data" / f"{iid}.jpg",
            "superpixels_path": root / "data" / f"{iid}_superpixels.png",
            "mask_path": root / "part1" / f"{iid}_segmentation.png", "features_path": root / "part2" / f"{iid}.json"}


@pytest.mark.parametrize(("h", "w"), [(33, 47), (34, 46)])
def test_cache_record_adds_the_full_resolution_hits_and_equals_the_adapter(tmp_path, h, w):
    """The cache worker decodes each file once and returns exactly ``adapter.process_record`` plus the hits."""
    r, c = C.centre_pixel(h, w)
    for k, (px, pat, want) in enumerate((([(r, c)], True, [1, 1, 0, 0, 0]), ([(r, c + 1)], True, [0, 0, 0, 0, 0]),
                                         ([(r, c), (r + 1, c)], False, [1, 0, 0, 0, 0]))):
        row = _case(tmp_path / str(k), h, w, px, pat)
        got, ref = C.process_record(row, 64, 0.25), AD.process_record(row, 64, 0.25)
        assert got["centre_hits"].tolist() == want and got["centre_hits"].dtype == np.uint8
        assert set(got) == set(ref) | {"centre_hits"}
        for key, v in ref.items():
            if isinstance(v, np.ndarray):
                assert np.array_equal(got[key], v), key
            else:
                assert got[key] == v or (key == "targets" and json.dumps(got[key]) == json.dumps(v)), key


# --------------------------------------------------------------------------------------- R-M1a (and the cache)
@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """A study state BEFORE the first fit (train cache, label-free audit, the A.8 record), nothing admitted."""
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    s = ST.make_base(tmp_path_factory.mktemp("fixcheck"))
    s["full"] = CM.load_config(s["cfg_path"])
    yield s
    mp.undo()


def test_train_cache_binds_the_hits_and_their_convention(base, tmp_path):
    cache = base["tmp"] / "cache"
    rec = json.loads((cache / C.receipt_name("train")).read_text())
    assert rec["schema"] == C.RECEIPT_SCHEMA and rec["centre_point"] == C.CENTRE_POINT
    hits = np.load(cache / "train_centre_hits.npy")
    assert "train_centre_hits.npy" in rec["members"] and hits.shape == (len(base["train_ids"]), 5)
    assert hits.dtype == np.uint8 and hits[:, 0].all()            # the synthetic lesion covers every centre pixel
    assert not (hits[:, 1:] > hits[:, :1]).any()                  # R_p lies inside the lesion
    d = tmp_path / "c"
    shutil.copytree(cache, d)
    np.save(d / "train_centre_hits.npy", 1 - hits)
    with pytest.raises(AD.AdapterError, match="train_centre_hits.npy differs"):
        C.verify_cache(d, "train")
    shutil.copyfile(cache / "train_centre_hits.npy", d / "train_centre_hits.npy")
    (d / C.receipt_name("train")).write_text(json.dumps(dict(rec, centre_point={"pixel": "argmax"})))
    with pytest.raises(AD.AdapterError, match="centre-point convention"):
        C.verify_cache(d, "train")


def _no_witness(base) -> None:
    sd = base["tmp"] / "artifacts" / "sealing"
    assert not (sd / FA.WITNESS_NAME).exists() and not (sd / FA.RECORD_NAME).exists()


def _clear_fits(base) -> None:
    """Test-only cleanup of fit traces (the fit step's log handlers hold fit.log open on Windows: close them)."""
    for name, lg in list(logging.Logger.manager.loggerDict.items()):
        if name.startswith("isicfit_") and isinstance(lg, logging.Logger):
            for h in list(lg.handlers):
                h.close()
                lg.removeHandler(h)
    for root in ("artifacts", "ckpt"):
        for name in ("smoke", *C.CELLS):
            if (base["tmp"] / root / name).exists():
                shutil.rmtree(base["tmp"] / root / name)
    for f in (base["tmp"] / "ckpt").glob("microbatch_choice_*.json"):
        f.unlink()


def test_r_m1a_the_wrapper_refuses_every_fit_without_the_admission(base, capsys):
    for extra in ((), ("--smoke", "8", "--smoke-epochs", "1")):
        assert FST.main(ST.fit_args(base, "rn50_gap", "0", *extra)) == FST.REFUSED
        assert "FIGURE_ADMISSION.json is missing" in capsys.readouterr().out
    assert FST.main(["--config", str(base["cfg_path"]), "--run-config", str(base["run_path"]), "--cell", "rn50_gap",
                     "--memprobe", "4", "--probe-mb", "4"]) == FST.REFUSED
    assert not (base["tmp"] / "artifacts" / "rn50_gap").exists() and not (base["tmp"] / "artifacts" / "smoke").exists()
    assert not (base["tmp"] / "artifacts" / "sealing" / FA.STARTS).exists()


def test_r_m1a_an_invalid_record_is_not_admitted(base, tmp_path, capsys):
    rec = json.loads(base["figure_record"].read_bytes())
    rec["strata"]["melanoma"]["main"][0]["copyright_license"] = "CC-BY-NC"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(FA.AdmissionStop, match="not admitted"):
        FA.admit(base["full"], bad)
    assert FADM.main(["--config", str(base["cfg_path"]), "--record", str(bad)]) == 2
    assert "FIGURE_ADMISSION_STOP" in capsys.readouterr().out
    _no_witness(base)


def test_r_m1a_a_record_admitted_after_the_smoke_fit_or_after_a_fit_started_is_refused(base, capsys):
    """Never backdated: once ANY fit step has run or started (a smoke fit; a study fit; a memory probe's choice),
    the admission refuses, so a record made after the true start - or after the smoke fit but before the study fits
    - cannot be admitted, and no fit can then start through the wrapper."""
    assert FIT.main(ST.fit_args(base, "rn50_gap", "0", "--smoke", "8", "--smoke-epochs", "1")) == 0  # unwrapped
    with pytest.raises(FA.AdmissionStop, match="already run or started"):
        FA.admit(base["full"], base["figure_record"])
    assert FADM.main(["--config", str(base["cfg_path"]), "--record", str(base["figure_record"])]) == 2
    assert "never backdated" in capsys.readouterr().out
    _no_witness(base)
    _clear_fits(base)
    (base["tmp"] / "artifacts" / "rn50_grid" / "fold1").mkdir(parents=True)   # a study fit that has just started
    with pytest.raises(FA.AdmissionStop, match="rn50_grid"):
        FA.admit(base["full"], base["figure_record"])
    _clear_fits(base)
    (base["tmp"] / "ckpt" / "microbatch_choice_resnet50.json").write_text("{}")  # a memory probe ran
    with pytest.raises(FA.AdmissionStop, match="microbatch_choice_resnet50"):
        FA.admit(base["full"], base["figure_record"])
    _clear_fits(base)
    _no_witness(base)


def test_r_m1a_admission_once_then_the_wrapper_binds_every_start(base, monkeypatch, capsys):
    assert FADM.main(["--config", str(base["cfg_path"]), "--record", str(base["figure_record"])]) == 0
    out = capsys.readouterr().out
    sd = base["tmp"] / "artifacts" / "sealing"
    w = json.loads((sd / FA.WITNESS_NAME).read_bytes())
    assert f"FIGURE_ADMISSION_OK witness {CM.file_sha256(sd / FA.WITNESS_NAME)}" in out
    assert w["figure_record_sha256"] == CM.file_sha256(base["figure_record"]) == CM.file_sha256(sd / FA.RECORD_NAME)
    assert w["fit_traces_found"] == [] and len(w["fit_traces_checked"]) >= 10 and w["schema"] == FA.WITNESS_SCHEMA
    assert w["sources"]["part2"]["sha256"] == base["full"]["data"]["files"]["train"]["part2"]["sha256"]
    with pytest.raises(FA.AdmissionStop, match="admitted once"):
        FA.admit(base["full"], base["figure_record"])
    seen = []

    def fake_fit(argv):                                 # the fit step itself: exit 99 = "requeue me"
        seen.append(list(argv))
        return 99
    monkeypatch.setattr(FST.FIT, "main", fake_fit)
    args = ST.fit_args(base, "cnxt_gap", "full")
    assert FST.main(args) == 99 and seen == [args]                         # the code passes through unchanged
    assert FST.main(ST.fit_args(base, "rn50_gap", "0", "--smoke", "8")) == 99
    starts = sorted((sd / FA.STARTS).glob("*.json"))
    recs = [json.loads(f.read_bytes()) for f in starts]
    assert [(r["kind"], r["cell"], r["fit"]) for r in recs] == [("study", "cnxt_gap", "full"), ("smoke", "rn50_gap", "0")]
    assert all(r["witness_sha256"] == CM.file_sha256(sd / FA.WITNESS_NAME) and r["utc"] > w["utc"] for r in recs)
    assert all(r["figure_record_sha256"] == w["figure_record_sha256"] and r["argv"] for r in recs)
    copy_ = sd / FA.RECORD_NAME
    orig = copy_.read_bytes()
    try:
        copy_.write_bytes(orig + b" ")
        assert FST.main(args) == FST.REFUSED and len(seen) == 2             # an altered admitted copy: nothing starts
    finally:
        copy_.write_bytes(orig)
    assert FST.main(["--config", str(base["cfg_path"]), "--run-config", str(base["run_path"]), "--cell", "cnxt_gap",
                     "--fold", "9"]) == FST.REFUSED and len(seen) == 2


def test_the_slurm_fit_jobs_start_through_the_wrapper():
    """Every fit, smoke and memory-probe launch goes through steps/fit_start.py; run_step.sh is unchanged (restart
    bound 97 before Python; exit 99 requeue)."""
    slurm = ISIC / "slurm"
    for name in ("fit_fold.sbatch", "fit_full.sbatch", "smoke.sbatch", "smoke_requeue.sh"):
        text = (slurm / name).read_text(encoding="ascii")
        assert "isic/steps/fit_start.py" in text and "isic/steps/fit.py" not in text, name
    adm = (slurm / "figure_admission.sbatch").read_text(encoding="ascii")
    assert "isic/steps/figure_admission.py" in adm and "run_step.sh" in adm
    run = (slurm / "run_step.sh").read_text(encoding="ascii")
    assert run.index('exit 97') < run.index('"$PY" -B "$@" &') and 'if [ "$rc" -eq 99 ]' in run
