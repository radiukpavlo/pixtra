"""Release verifier: every valid synthetic release loads; every tampering case is refused."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from results_pipeline.build import combine
from results_pipeline.cli import main
from results_pipeline.common import PRIMARY_CELL, RefuseError
from results_pipeline.release import _flag_synthetic, load_release
from results_pipeline.tests import fixtures as FX


def _manifest(root: Path) -> dict:
    return json.loads((root / "RELEASE.json").read_text(encoding="ascii"))


def _rewrite_manifest(root: Path, man: dict) -> None:
    (root / "RELEASE.json").write_bytes(FX.dumps(man))


def test_valid_releases_load(tmp_path: Path) -> None:
    for root in FX.all_releases(tmp_path):
        r = load_release(root, allow_synthetic=True)
        assert r.synthetic is True and r.files


def test_synthetic_refused_without_flag(tmp_path: Path) -> None:
    root = FX.cxr_c3agg_release(tmp_path / "r")
    with pytest.raises(RefuseError, match="synthetic release is refused"):
        load_release(root)


def test_synthetic_file_in_real_release_refused(tmp_path: Path) -> None:
    root = FX.cxr_c3agg_release(tmp_path / "r", synthetic=False)
    with pytest.raises(RefuseError, match="synthetic file in a release marked synthetic false"):
        load_release(root)


def test_hash_mismatch_refused(tmp_path: Path) -> None:
    root = FX.cxr_c3agg_release(tmp_path / "r")
    p = root / "results" / "factorial.json"
    p.write_bytes(p.read_bytes().replace(b"0.8", b"0.9", 1))
    with pytest.raises(RefuseError, match="size or SHA-256 differs"):
        load_release(root, allow_synthetic=True)


@pytest.mark.parametrize("extra", ["results/cnxt_grid/A.npy", "notes.txt", "results/extra.json"])
def test_unlisted_file_refused(tmp_path: Path, extra: str) -> None:
    root = FX.write_release(tmp_path / "r", "cxr_prelim", "c3agg",
                            {"results/factorial.json": FX.cxr_factorial(),
                             "results/grid_vs_gradcam.json": FX.cxr_grid_vs_gradcam()},
                            extra_files={extra: b"x"})
    with pytest.raises(RefuseError, match="present but not listed"):
        load_release(root, allow_synthetic=True)


@pytest.mark.parametrize("path", ["results/cnxt_grid/A.npy", "cnxt_grid/localization_rows.parquet",
                                  "vsel/master_select.csv", "../x.json", "results/../factorial.json",
                                  "__PIXTRA_DRIVE_ROOT_82179DA17054__/x.json", "results\\factorial.json", "results/g3/routes.json",
                                  "vsel/select_patients.json"])
def test_never_list_and_unclean_paths_refused(tmp_path: Path, path: str) -> None:
    root = FX.cxr_c3agg_release(tmp_path / "r")
    man = _manifest(root)
    man["files"].append({"path": path, "bytes": 1, "sha256": "0" * 64})
    _rewrite_manifest(root, man)
    with pytest.raises(RefuseError, match="not a clean relative .json path|not on the cxr_prelim allowlist"):
        load_release(root, allow_synthetic=True)


def test_manifest_keys_exact(tmp_path: Path) -> None:
    root = FX.cxr_c3agg_release(tmp_path / "r")
    man = _manifest(root)
    man["note"] = "x"
    _rewrite_manifest(root, man)
    with pytest.raises(RefuseError, match="keys must be exactly"):
        load_release(root, allow_synthetic=True)


def test_point_requires_files(tmp_path: Path) -> None:
    root = FX.write_release(tmp_path / "r", "cxr_prelim", "c3agg", {"results/factorial.json": FX.cxr_factorial()})
    with pytest.raises(RefuseError, match="requires"):
        load_release(root, allow_synthetic=True)


def test_contract_failure_refused(tmp_path: Path) -> None:
    fac = FX.cxr_factorial()
    del fac["h2"]
    root = FX.write_release(tmp_path / "r", "cxr_prelim", "c3agg",
                            {"results/factorial.json": fac, "results/grid_vs_gradcam.json": FX.cxr_grid_vs_gradcam()})
    with pytest.raises(RefuseError, match="missing /h2"):
        load_release(root, allow_synthetic=True)


def test_schema_tag_checked(tmp_path: Path) -> None:
    files = FX.cxr_c5_files()
    alloc = FX.cxr_allocation()
    alloc["schema"] = "prelim01.allocation_receipt/2"
    files["vsel/allocation_receipt.json"] = alloc
    root = FX.write_release(tmp_path / "r", "cxr_prelim", "c5_primary", files)
    with pytest.raises(RefuseError, match="schema"):
        load_release(root, allow_synthetic=True)


def test_c5_certification_must_match_receipt(tmp_path: Path) -> None:
    files = FX.cxr_c5_files()
    rc = files["vsel/inference/INFERENCE_RECEIPT.json"]
    rc["cells"]["cnxt_grid"]["certification_sha256"] = "1" * 64
    root = FX.write_release(tmp_path / "r", "cxr_prelim", "c5_primary", files)
    with pytest.raises(RefuseError, match="not the bytes its INFERENCE_RECEIPT names"):
        load_release(root, allow_synthetic=True)


def test_c5_not_run_cell_with_file_refused(tmp_path: Path) -> None:
    files = FX.cxr_c5_files()
    rc = files["vsel/inference/INFERENCE_RECEIPT.json"]
    rc["cells"]["rn50_gap"] = {"status": "NOT_RUN"}
    rc["files"]["results"].remove("rules_valsel_rn50_gap.json")
    root = FX.write_release(tmp_path / "r", "cxr_prelim", "c5_primary", files)
    with pytest.raises(RefuseError, match="marks NOT_RUN"):
        load_release(root, allow_synthetic=True)


def test_c5_other_allocation_refused(tmp_path: Path) -> None:
    files = FX.cxr_c5_files()
    files["vsel/inference/INFERENCE_RECEIPT.json"]["allocation_receipt_sha256"] = "2" * 64
    root = FX.write_release(tmp_path / "r", "cxr_prelim", "c5_primary", files)
    with pytest.raises(RefuseError, match="another allocation receipt"):
        load_release(root, allow_synthetic=True)


def test_isic_started_without_completed_refused(tmp_path: Path) -> None:
    files = FX.isic_files()
    del files["artifacts/sealing/TEST_OPENING_COMPLETED.json"]
    root = FX.write_release(tmp_path / "r", "isic2017", "test_opening", files, seed=1)
    with pytest.raises(RefuseError, match="requires|STARTED record without COMPLETED"):
        load_release(root, allow_synthetic=True)


def test_isic_results_hash_binding(tmp_path: Path) -> None:
    files = FX.isic_files()
    files["artifacts/sealing/TEST_OPENING_COMPLETED.json"]["results_sha256"] = "3" * 64
    root = FX.write_release(tmp_path / "r", "isic2017", "test_opening", files, seed=1)
    with pytest.raises(RefuseError, match="results_sha256 does not bind"):
        load_release(root, allow_synthetic=True)


def test_isic_started_hash_binding(tmp_path: Path) -> None:
    files = FX.isic_files()
    files["artifacts/sealing/VALIDATION_PASS_COMPLETED.json"]["started_sha256"] = "4" * 64
    root = FX.write_release(tmp_path / "r", "isic2017", "test_opening", files, seed=1)
    with pytest.raises(RefuseError, match="started_sha256 does not bind"):
        load_release(root, allow_synthetic=True)


ATR = "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json"


def _edit(files: dict, rp: str, fn: Callable[[dict], object]) -> None:
    """Apply ``fn`` to the parsed file (a dict or JSON bytes) and store it back as bytes."""
    doc = json.loads(files[rp]) if isinstance(files[rp], bytes) else files[rp]
    fn(doc)
    files[rp] = FX.dumps(doc)


def _isic_refused(tmp_path: Path, files: dict, match: str) -> None:
    root = FX.write_release(tmp_path / "r", "isic2017", "test_opening", files, seed=1)
    with pytest.raises(RefuseError, match=match):
        load_release(root, allow_synthetic=True)


def test_isic_train_receipt_binding(tmp_path: Path) -> None:
    files = FX.isic_files()
    _edit(files, ATR, lambda d: d["outputs"].__setitem__("cnxt_gap.json", "5" * 64))
    _isic_refused(tmp_path, files, "differs from the hash in ANALYZE_TRAIN_RECEIPT")


def test_isic_train_receipt_must_cover_four_cells_and_factorial(tmp_path: Path) -> None:
    """Review H1.7: a partial or empty outputs map is refused."""
    files = FX.isic_files()
    del files["results/train_analysis/factorial.json"]
    _edit(files, ATR, lambda d: d["outputs"].pop("factorial.json"))
    _isic_refused(tmp_path, files, "ANALYZE_TRAIN_RECEIPT outputs are")
    files = FX.isic_files()
    _edit(files, ATR, lambda d: d.__setitem__("cells", ["cnxt_grid", "cnxt_gap", "rn50_grid"]))
    _isic_refused(tmp_path / "b", files, "are not the four cells")


@pytest.mark.parametrize(("target", "change", "holder"), [
    # review H1: each producer-written hash; the bound TARGET is swapped (a mixed or stale copy)
    (ATR, lambda d: d.__setitem__("note", "rerun"), "VALIDATION_PASS_STARTED.json analyze_train_receipt_sha256"),
    ("artifacts/frozen/FIGURE_SELECTION_RECORD.json", lambda d: d.__setitem__("rule", "other walk"),
     "VALIDATION_PASS_STARTED.json figure_selection_record_sha256"),
    ("cache/CACHE_RECEIPT_validation.json", lambda d: d["aggregates"].__setitem__("n_images", 151),
     "VALIDATION_PASS_STARTED.json validation_cache_receipt_sha256"),
    ("cache/CACHE_RECEIPT_test.json", lambda d: d["aggregates"].__setitem__("n_images", 601),
     "TEST_RESULTS.json test_cache_receipt_sha256"),
    ("cache/CACHE_RECEIPT_train.json", lambda d: d["aggregates"].__setitem__("n_images", 2001),
     "CROSS_SPLIT_AUDIT_validation.json train_cache_receipt_sha256"),
    ("artifacts/sealing/TEST_OPENING_COMPLETED.json", lambda d: d.__setitem__("test_cache_receipt_sha256", "7" * 64),
     "TEST_OPENING_COMPLETED.json test_cache_receipt_sha256 does not bind"),
])
def test_isic_cross_file_hash_bindings(tmp_path: Path, target: str, change: Callable[[dict], object],
                                       holder: str) -> None:
    files = FX.isic_files()
    _edit(files, target, change)
    _isic_refused(tmp_path, files, holder)


def test_isic_test_cache_hash_pair_without_cache_copy(tmp_path: Path) -> None:
    """Without a copied test cache receipt, TEST_RESULTS and TEST_OPENING_COMPLETED must still name the same one."""
    files = FX.isic_files()
    del files["cache/CACHE_RECEIPT_test.json"]
    files["artifacts/sealing/TEST_OPENING_COMPLETED.json"]["test_cache_receipt_sha256"] = "7" * 64
    _isic_refused(tmp_path, files, "TEST_RESULTS.json and .*TEST_OPENING_COMPLETED.json name different")


@pytest.mark.parametrize(("key", "match"), [
    ("freeze_receipt_sha256", "TEST_OPENING_STARTED.json and .* name different"),
    ("analysis_decisions_sha256", "analysis_decisions_sha256 differs|different analysis-decision payloads"),
])
def test_isic_started_record_bindings(tmp_path: Path, key: str, match: str) -> None:
    """Review H1.6: the freeze receipt and analysis decisions on the STARTED record (the COMPLETED record is
    re-bound to the changed STARTED bytes, so only the checked field differs)."""
    files = FX.isic_files()
    st, co = "artifacts/sealing/TEST_OPENING_STARTED.json", "artifacts/sealing/TEST_OPENING_COMPLETED.json"
    _edit(files, st, lambda d: d.__setitem__(key, "6" * 64))
    files[co]["started_sha256"] = FX.sha(files[st])
    _isic_refused(tmp_path, files, match)


def test_c5_receipt_mode_frozen_hashes_and_result_list(tmp_path: Path) -> None:
    """Review H2.2-H2.3."""
    rp = "vsel/inference/INFERENCE_RECEIPT.json"
    cases = [(lambda rc: rc.__setitem__("mode", "ensemble"), "mode 'ensemble' is not 'primary'"),
             (lambda rc: rc["frozen_rules_sha256"].__setitem__("cnxt_gap", "8" * 64),
              "frozen_rules_sha256 of cnxt_gap is not the copied rulebook"),
             (lambda rc: rc["frozen_rules_sha256"].pop("rn50_gap"), "does not name exactly its cells"),
             (lambda rc: rc["files"]["results"].pop(), "files.results")]
    for i, (change, match) in enumerate(cases):
        files = FX.cxr_c5_files()
        change(files[rp])
        root = FX.write_release(tmp_path / f"r{i}", "cxr_prelim", "c5_primary", files)
        with pytest.raises(RefuseError, match=match):
            load_release(root, allow_synthetic=True)


def test_c5_ensemble_contract_and_primary_binding(tmp_path: Path) -> None:
    """Review H2.1 and H2.4: the ensemble file names the copied primary certification; its contract needs the
    frozen-rules and allocation hashes. The cross-release check also runs in ``verify`` (review M4)."""
    prim = FX.cxr_c5_files()
    stale = dict(prim)
    stale["results/g3/rules_valsel_cnxt_grid.json"] = prim["results/g3/rules_valsel_cnxt_grid.json"] + b" "
    ens = FX.cxr_ensemble_release(tmp_path / "ens", stale)               # built against another primary file
    p = FX.write_release(tmp_path / "prim", "cxr_prelim", "c5_primary", prim)
    rels = [load_release(p, allow_synthetic=True), load_release(ens, allow_synthetic=True)]
    with pytest.raises(RefuseError, match="another primary certification"):
        combine(rels)
    assert main(["verify", "--allow-synthetic", "--release", str(p), "--release", str(ens)]) == 2
    e = FX.cxr_ensemble(PRIMARY_CELL, "1" * 64, "2" * 64, "3" * 64)
    del e["frozen_rules_sha256"]
    files = {f"results/g3/rules_valsel_{PRIMARY_CELL}.ensemble.json": e}
    root = FX.write_release(tmp_path / "r", "cxr_prelim", "c5_ensemble", files)
    with pytest.raises(RefuseError, match="missing /frozen_rules_sha256"):
        load_release(root, allow_synthetic=True)


def test_synthetic_flag_found_at_any_depth() -> None:
    """Review M4."""
    assert _flag_synthetic({"a": {"b": [{"synthetic": True}]}})
    assert _flag_synthetic({"scope": "a synthetic rehearsal"}) and _flag_synthetic({"x": {"source": "Synthetic"}})
    assert _flag_synthetic({"label": "SYNTHETIC"})
    assert not _flag_synthetic({"label": "exploratory", "x": [{"synthetic": False}], "note": "synthetic"})


def test_case_variant_paths_and_strict_json_refused(tmp_path: Path) -> None:
    """Review L2: case-folded duplicate paths, duplicate JSON keys, NaN in RELEASE.json."""
    root = FX.cxr_c3agg_release(tmp_path / "r")
    man = _manifest(root)
    ent = dict(man["files"][0])
    ent["path"] = ent["path"].upper().replace(".JSON", ".json")
    man["files"].append(ent)
    _rewrite_manifest(root, man)
    with pytest.raises(RefuseError, match="ignoring case"):
        load_release(root, allow_synthetic=True)
    root = FX.write_release(tmp_path / "d", "cxr_prelim", "c3agg",
                            {"results/factorial.json": b'{"label": "a", "label": "b"}\n',
                             "results/grid_vs_gradcam.json": FX.cxr_grid_vs_gradcam()})
    with pytest.raises(RefuseError, match="duplicate object key"):
        load_release(root, allow_synthetic=True)
    root = FX.cxr_c3agg_release(tmp_path / "n")
    text = (root / "RELEASE.json").read_text(encoding="ascii")
    (root / "RELEASE.json").write_text(text.replace('"seed": null', '"seed": NaN'), encoding="ascii")
    with pytest.raises(RefuseError, match="not valid JSON"):
        load_release(root, allow_synthetic=True)


@pytest.mark.parametrize("seed", [None, 2, 3])
def test_isic_release_is_the_seed1_opening(tmp_path: Path, seed: int | None) -> None:
    """PI FINAL 1642 B: seeds 2-3 travel inside the seed-1 opening; no separate seed 2-3 release exists."""
    root = FX.write_release(tmp_path / "r", "isic2017", "test_opening", FX.isic_files(), seed=seed)
    with pytest.raises(RefuseError, match="seed-1 test opening"):
        load_release(root, allow_synthetic=True)


VS, TS = "results/validation_pass/SENSITIVITY_SEEDS_RESULTS.json", "results/test_opening/TEST_SENSITIVITY_SEEDS.json"
VC, TC = "artifacts/sealing/VALIDATION_PASS_COMPLETED.json", "artifacts/sealing/TEST_OPENING_COMPLETED.json"
SR = "results/seed_sensitivity/SEED_SENSITIVITY_RECEIPT.json"


def _rebind(files: dict, rp: str, completed: str) -> None:
    files[completed]["sensitivity_results_sha256"] = FX.sha(files[rp])


@pytest.mark.parametrize(("change", "match"), [
    (lambda f: f[VC].__setitem__("sensitivity_results_sha256", "4" * 64),
     "VALIDATION_PASS_COMPLETED.json sensitivity_results_sha256 does not bind"),
    (lambda f: f[TC].pop("sensitivity_results_sha256"), "TEST_SENSITIVITY_SEEDS.json is copied, but"),
    (lambda f: f.pop(VS), "does not bind the copied results/validation_pass/SENSITIVITY_SEEDS_RESULTS.json"),
    (lambda f: (_edit(f, TS, lambda d: d.__setitem__("freeze_receipt_sha256", "3" * 64)), _rebind(f, TS, TC)),
     "TEST_SENSITIVITY_SEEDS.json names another freeze receipt"),
    (lambda f: (_edit(f, TS, lambda d: d.__setitem__("sensitivity_freeze_sha256", "2" * 64)), _rebind(f, TS, TC)),
     "TEST_SENSITIVITY_SEEDS.json names another sensitivity freeze"),
    (lambda f: f[VC].__setitem__("sensitivity_freeze_sha256", "1" * 64),
     "names another sensitivity freeze|different sensitivity freezes"),
    (lambda f: (_edit(f, VS, lambda d: d.__setitem__("primary_seed", 2)), _rebind(f, VS, VC)),
     "primary_seed is not 1"),
    (lambda f: (_edit(f, TS, lambda d: d.__setitem__("primary_seed", True)), _rebind(f, TS, TC)),
     "primary_seed is not 1"),                                        # fix-check N1: JSON true == 1 in Python
    (lambda f: _edit(f, "results/seed_sensitivity/seed2/cnxt_grid.json", lambda d: d.__setitem__("note", "x")),
     "differs from the hash in SEED_SENSITIVITY_RECEIPT"),
    (lambda f: f[SR]["primary"].__setitem__("analyze_train_receipt_sha256", "6" * 64),
     "does not bind the copied seed-1 ANALYZE_TRAIN_RECEIPT"),
    (lambda f: f[SR].__setitem__("config_sha256", "7" * 64), "another config than the seed-1 train analysis"),
    (lambda f: f.pop(SR), "seed-sensitivity files without SEED_SENSITIVITY_RECEIPT"),
    (lambda f: (_edit(f, "results/seed_sensitivity/seed3/cnxt_gap.json", lambda d: d.__setitem__("seed", 2)),
                f[SR]["outputs"].__setitem__("seed3/cnxt_gap.json",
                                             FX.sha(f["results/seed_sensitivity/seed3/cnxt_gap.json"]))),
     "names seed 2, not the seed of its path"),
])
def test_isic_sensitivity_bindings(tmp_path: Path, change: Callable[[dict], object], match: str) -> None:
    """Integrator 233940Z: the seed 2-3 files are bound to the release's seed-1 files (freeze receipt, sensitivity
    freeze, COMPLETED records, train-analysis receipt and config)."""
    files = FX.isic_files()
    change(files)
    _isic_refused(tmp_path, files, match)


def test_isic_release_without_sensitivity_files_loads(tmp_path: Path) -> None:
    """A seed-1 release whose COMPLETED records name no sensitivity file (no seed 2-3 run) still loads."""
    files = FX.isic_files()
    for rp in [rp for rp in files if rp.startswith("results/seed_sensitivity/")] + [VS, TS]:
        del files[rp]
    for co in (VC, TC):
        for k in ("sensitivity_results_sha256", "sensitivity_freeze_sha256", "sensitivity_freeze"):
            files[co].pop(k, None)
    root = FX.write_release(tmp_path / "r", "isic2017", "test_opening", files, seed=1)
    assert load_release(root, allow_synthetic=True).seed == 1


def test_cell_name_must_match_path(tmp_path: Path) -> None:
    files = FX.isic_files()
    files["results/train_analysis/rn50_gap.json"] = files["results/train_analysis/cnxt_grid.json"]
    _edit(files, ATR, lambda d: d["outputs"].__setitem__("rn50_gap.json", d["outputs"]["cnxt_grid.json"]))
    _isic_refused(tmp_path, files, "but the path names")


@pytest.mark.skipif(os.name == "nt", reason="symlink creation needs privileges on Windows")
def test_symlink_refused(tmp_path: Path) -> None:
    root = FX.cxr_c3agg_release(tmp_path / "r")
    (root / "link.json").symlink_to(root / "results" / "factorial.json")
    with pytest.raises(RefuseError, match="link or junction"):
        load_release(root, allow_synthetic=True)


# ------------------------------------------------------------------ the `ops` point (integrator 171742Z, 172311Z)
def _ops(root: Path, **files: object) -> Path:
    return FX.write_release(root, "cxr_prelim", "ops", files)


def test_ops_point_accepts_only_ops_summary(tmp_path: Path) -> None:
    rel = load_release(_ops(tmp_path / "ok", **{"OPS_SUMMARY.json": FX.cxr_ops()}), allow_synthetic=True)
    assert set(rel.files) == {"OPS_SUMMARY.json"} and rel.files["OPS_SUMMARY.json"].kind == "cxr.ops"


def test_ops_point_refuses_another_file(tmp_path: Path) -> None:
    root = _ops(tmp_path / "r", **{"OPS_SUMMARY.json": FX.cxr_ops(), "results/factorial.json": FX.cxr_factorial()})
    with pytest.raises(RefuseError, match="not on the cxr_prelim ops allowlist"):
        load_release(root, allow_synthetic=True)


def test_ops_point_refuses_a_missing_ops_summary(tmp_path: Path) -> None:
    with pytest.raises(RefuseError, match="files must be a non-empty list"):
        load_release(_ops(tmp_path / "r"), allow_synthetic=True)


def test_ops_point_refuses_a_wrong_schema(tmp_path: Path) -> None:
    ops = FX.cxr_ops()
    ops["schema"] = "results_pipeline.ops_summary/0"
    with pytest.raises(RefuseError, match="schema"):
        load_release(_ops(tmp_path / "r", **{"OPS_SUMMARY.json": ops}), allow_synthetic=True)


# ------------------------------------------------------------------ the `prelim_inputs` point (173526Z, 173654Z)
def test_prelim_inputs_point_accepted(tmp_path: Path) -> None:
    rel = load_release(FX.cxr_prelim_inputs_release(tmp_path / "r"), allow_synthetic=True)
    assert {rp: f.kind for rp, f in rel.files.items()} == {
        "cohort_summary.json": "cxr.cohort_summary", "C0_RECEIPT.json": "cxr.c0_receipt",
        "prelim01.yaml": "cxr.prelim_config"}
    assert rel.files["prelim01.yaml"].data["classifier"]["seed"] == 17          # safe-loaded YAML


def test_prelim_inputs_point_refuses_another_file(tmp_path: Path) -> None:
    files = FX.cxr_prelim_inputs_files()
    files["OPS_SUMMARY.json"] = FX.cxr_ops()
    root = FX.write_release(tmp_path / "r", "cxr_prelim", "prelim_inputs", files)
    with pytest.raises(RefuseError, match="not on the cxr_prelim prelim_inputs allowlist"):
        load_release(root, allow_synthetic=True)


@pytest.mark.parametrize(("c0_kw", "target"), [({"summary_sha": "d" * 64}, "cohort_summary.json"),
                                               ({"config_sha": "e" * 64}, "prelim01.yaml")])
def test_prelim_inputs_point_refuses_a_hash_mismatch(tmp_path: Path, c0_kw: dict, target: str) -> None:
    with pytest.raises(RefuseError, match=f"does not bind the copied {target}"):
        load_release(FX.cxr_prelim_inputs_release(tmp_path / "r", **c0_kw), allow_synthetic=True)


def test_prelim_inputs_point_refuses_passed_false(tmp_path: Path) -> None:
    with pytest.raises(RefuseError, match="/passed is not true"):
        load_release(FX.cxr_prelim_inputs_release(tmp_path / "r", passed=False), allow_synthetic=True)


def test_prelim_input_file_refused_in_another_point(tmp_path: Path) -> None:
    root = _ops(tmp_path / "r", **{"OPS_SUMMARY.json": FX.cxr_ops(), "cohort_summary.json": FX.cxr_cohort_summary()})
    with pytest.raises(RefuseError, match="not on the cxr_prelim ops allowlist|belongs only to the cxr_prelim "
                                          "prelim_inputs point"):
        load_release(root, allow_synthetic=True)
    root2 = FX.cxr_c3agg_release(tmp_path / "c3")
    man = _manifest(root2)
    data = FX.dumps(FX.cxr_cohort_summary())
    (root2 / "cohort_summary.json").write_bytes(data)
    man["files"].append({"path": "cohort_summary.json", "bytes": len(data), "sha256": FX.sha(data)})
    _rewrite_manifest(root2, man)
    with pytest.raises(RefuseError, match="belongs only to the cxr_prelim prelim_inputs point"):
        load_release(root2, allow_synthetic=True)
