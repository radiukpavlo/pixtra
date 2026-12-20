"""Synthetic controls for the increment 3 review fixes that need no shared study state: the secondary, derived bound
of the first study-fit training start (M1; the schema /2 validator controls are in test_isic2017_figure_select.py,
the admission controls in test_isic2017_inc3_fixcheck.py), and an all-linked synthetic study (every test image
duplicates a train image, so the clean subset is empty; test has no seborrheic keratosis label) run end to end through
the train analyses, the validation pass and the single test opening: the zero-row sensitivity subset gives structured
NE results
with n_images 0 and the reason while the full-split results and COMPLETED publish (M4), a degenerate test head is NE,
never a stop (A9), and the test randomisation control is reported for both subsets (A11). The 24 study fits are run by
the real fit step on the CPU with a tiny stand-in network. No ISIC data; never study results.
Exploratory, not pre-registered."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC.parent / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts"), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit as FIT
import inc3_study as ST
import numpy as np
import pytest
import test_opening as TO
import torch
import validation_pass as VP
import yaml
from isic2017 import analysis as AN
from isic2017 import cache as C
from isic2017 import common as CM
from isic2017 import figures as FG
from isic2017 import infer as INF
from isic2017 import sealing as SE
from isic2017 import train as T

RULE = yaml.safe_load(ST.CFG_PATH.read_text(encoding="utf-8"))["analysis"]["figures"]
N_TRAIN, N_VAL, N_TEST = 40, 12, 12
CPU = torch.device("cpu")


# ------------------------------------------------------------------------------------------------ M1
def test_the_derived_first_fit_bound_is_only_a_secondary_check(tmp_path):
    """The lenient derived bound (finished_utc minus epoch seconds) is still computed and frozen as a consistency
    check; the ordering proof is the admission witness (R-M1a, test_isic2017_inc3_fixcheck.py)."""
    files = []
    for k, (fin, secs) in enumerate((("2026-11-19T10:00:00Z", [30.0, 30.0]), ("2026-11-19T09:00:30Z", [20.0, 10.5]))):
        f = tmp_path / f"td{k}.json"
        f.write_text(json.dumps({"finished_utc": fin, "cell": "c", "fit": str(k),
                                 "history": [{"seconds": s} for s in secs]}), encoding="utf-8")
        files.append(f)
    first = FG.earliest_fit_start(files)
    assert first["utc"].startswith("2026-11-19T08:59:59.5") and first["fit"] == "1"
    assert not hasattr(FG, "check_provenance")                              # no longer an admission rule
    with pytest.raises(FG.FigureRecordError, match="mandatory"):
        FG.check_record(None, RULE, {})


# ------------------------------------------------------------------------------------------------ M4 / A9 / A11
@pytest.fixture(scope="module")
def linked(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    s = ST.make_study(tmp_path_factory.mktemp("inc3l"), N_TRAIN, N_VAL, N_TEST, test_linked=True)
    ST.analyse(s)
    cfg = FIT.load_all(str(s["cfg_path"]), str(s["run_path"]))
    tmp = s["tmp"]
    adm = C.check_partition("validation", tmp / "artifacts", lambda: FIT.verify_study_complete(cfg, CPU))
    C.build_cache(CM.load_config(s["cfg_path"]), "validation", C.split_inputs(tmp / "extracted", "validation"),
                  tmp / "cache", 1, tmp / "artifacts", {"x": "y"}, admission=adm)
    args = ["--config", str(s["cfg_path"]), "--run-config", str(s["run_path"]), "--allow-cpu", "--fit-device", "cpu"]
    assert VP.main([*args, "--code-commit", "abc", "--figure-record", str(s["figure_record"])]) == 0
    assert TO.main(args) == 0                                               # the one opening, end to end
    s["cfg_full"] = cfg
    yield s
    mp.undo()


def test_all_linked_test_split_publishes_full_results_and_structured_ne_sensitivity(linked):
    cfg = linked["cfg_full"]
    _, completed = SE.records(cfg, SE.TEST_OPENING)
    assert completed.is_file()                                              # M4: COMPLETED still publishes
    out = json.loads((linked["tmp"] / "results" / "test_opening" / TO.RESULTS).read_text())
    audit = out["duplicate_audit"]
    assert audit["n_clean_subset"] == 0 and audit["test_train"]["n_linked_test_images"] == N_TEST
    full, clean = out["results"]["full_split"], out["results"]["clean_subset"]
    assert full["n_images"] == N_TEST and set(full["cells"]) == set(T.CELL_IDS)
    assert full["factorial"]["convnext_tiny"]["mae"]["kind"] == "mae"       # a real contrast on the full split
    assert clean["n_images"] == 0 and clean["ne"] and "no image" in clean["reason"]
    for bb in ("convnext_tiny", "resnet50"):
        for kind in ("mae", "rmse"):
            assert clean["factorial"][bb][kind]["ne"] and clean["factorial"][bb][kind]["n_images"] == 0
    for cell in T.CELL_IDS:
        c = clean["cells"][cell]
        assert c["n_images"] == 0 and c["ne"] and c["reason"]
        for key in ("rho_mae", "rho_rmse", "pinv_comparator", "presence_decoding"):
            assert c[key]["ne"] and c[key]["n_images"] == 0 and c[key]["reason"]
        assert all(c["classification"][v]["ne"] for v in INF.VARIANTS)
        loc = c["localisation"]
        assert loc["gradcam"]["ne"] and loc["randomisation_gradcam"]["ne"]
        assert ("grid" in loc) == ("randomisation_grid" in loc) == ("grid_minus_gradcam_4x4" in loc) \
            == cell.endswith("_grid")
        r = c["rules"]
        assert r["routes"]["ne"] and set(r["baselines"]) == set(TO.BASELINES)
        assert all(b["fidelity"]["ne"] and b["criterion_2_met"] is False and b["criterion_2_ne"]
                   for b in r["baselines"].values())
        c2 = r["criteria"][TO.CRITERION_2]
        assert c2["met"] is False and c2["ne"] and c2["lower_bound"] is None           # A10: NE is not met
        assert r["label"] == AN.QUALIFIED_LABEL
        f = full["cells"][cell]
        # A9: the seborrheic keratosis head has one class on test: NE, never a stop
        sk = f["classification"]["full"]["Y_seborrheic_keratosis"]
        assert sk["n_positive"] == 0 and sk["auroc"]["value"] is None and sk["ap"]["value"] is None
        assert f["classification"]["full"]["Y_melanoma"]["auroc"]["value"] is not None
        # A11: the randomisation block on the full split, NE on the empty subset
        rb = f["localisation"]["randomisation_gradcam"]
        assert rb["n_melanoma_positives"] == 4 and set(rb["change"]) == set(INF.RAND_VARIANTS)
        assert "n_ne" in rb["change"]["head"]["lesion"]["pointing"]


def test_calibration_stops_on_a_degenerate_validation_head_but_test_estimates_are_ne():
    """A9 at the function level: a validation head without both classes stops; the same set at test is NE."""
    n = 30
    Y = np.zeros((n, 2))
    Y[::3, 0] = 1
    L = np.random.default_rng(0).normal(size=(n, 2))
    with pytest.raises(AN.AnalysisStop, match="lacks a class"):
        AN.calibrate_variant(L, Y, T.fit_temperature, T.max_f1_threshold)
    cfg = copy.deepcopy(yaml.safe_load(ST.CFG_PATH.read_text(encoding="utf-8")))
    cfg["evaluation"]["n_boot"] = 50
    st = AN.settings(cfg)
    out = AN.classification(AN.calibrated(L, {"Y_melanoma": 1.0, "Y_seborrheic_keratosis": 1.0}), Y,
                            np.full(n, 0.5), AN.bootstrap(np.array([f"g{i}" for i in range(n)]), st), st)
    assert out["Y_seborrheic_keratosis"]["auroc"]["value"] is None and out["Y_melanoma"]["auroc"]["value"] is not None
