"""Shift diagnostic (SPECIFICATION.md §12.3; PI decisions K49 5.1-5.2; A7-CFG-20261023-K49) on generated synthetic
latents only. Every matrix here is a seeded Gaussian draw standing in for ``Z``; nothing is a result.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from conftest import REPO, require_module

sa = require_module("cxr_audit.audits.shift")
config = require_module("cxr_audit.config")
yaml = pytest.importorskip("yaml")
WIDTH = 8


def _cohort(rng, prefix: str, n_patients: int, mean, studies: bool = False):
    """1-3 images per patient (each in its own study when ``studies``); ``Z`` drawn independently per image."""

    sizes = rng.integers(1, 4, size=n_patients)
    patients = np.repeat([f"p{i}" for i in range(n_patients)], sizes)            # raw IDs repeat across cohorts
    within = np.concatenate([np.arange(s) for s in sizes])
    images = np.array([f"{prefix}/{p}/s{j if studies else 0}/i{j}" for p, j in zip(patients, within)])
    return rng.normal(size=(patients.size, WIDTH)) + mean, patients, images


def _pair(seed: int = 0, *, n_internal: int = 150, n_external: int = 150, shift: float = 0.0, studies: bool = False):
    rng = np.random.default_rng(seed)
    mean = np.zeros(WIDTH)
    mean[:2] = shift
    return _cohort(rng, "vs", n_internal, 0.0, studies), _cohort(rng, "ext", n_external, mean, studies)


def _run(internal, external, cohort: str = "external_mimic", root=None):
    return sa.shift_audit(*internal, *external, external=cohort, root=root)


def _overlay_root(tmp_path, edit):
    cfg = yaml.safe_load((REPO / sa.OVERLAY).read_text(encoding="utf-8"))
    edit(cfg)
    path = tmp_path / sa.OVERLAY
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path


def test_identical_distributions_give_chance_auroc():
    internal, external = _pair(0)
    r = _run(internal, external)
    n0, n1 = r.counts["internal_images"], r.counts["external_images"]
    # Mann-Whitney null SD for independent untied scores; Z is drawn per image, so the images are independent here
    sd = math.sqrt((n0 + n1 + 1) / (12 * n0 * n1))
    assert r.status == "ok" and r.n_valid == r.settings["replicates"] == 2000
    assert (r.point_status, r.descriptive_auroc, r.to_dict()["descriptive_label"]) == ("ok", None, None)
    assert abs(r.auroc - 0.5) < 4 * sd
    assert r.lower <= 0.5 <= r.upper
    assert r.converged


def test_shifted_distribution_gives_high_auroc():
    shift = 1.5
    internal, external = _pair(0, shift=shift)
    r = _run(internal, external, "external_rsna")
    # Bayes AUROC of two unit-covariance Gaussians whose means differ by delta: Phi(|delta| / sqrt(2)), with
    # Phi(x) = (1 + erf(x / sqrt(2))) / 2 and |delta| = shift * sqrt(2) (two shifted coordinates), so Phi(1.5)
    delta = shift * math.sqrt(2)
    bayes = 0.5 * (1.0 + math.erf(delta / math.sqrt(2) / math.sqrt(2)))
    assert bayes == pytest.approx(0.9332, abs=1e-4)
    assert abs(r.auroc - bayes) < 0.05                       # about five sampling SDs at this AUROC and size
    assert 0.5 < r.lower <= r.auroc <= r.upper
    assert r.to_dict()["registry_object"] == "shift_audit_two_sample_classifier_external_rsna_per_cell_v4"


def test_patients_never_split_across_folds_and_cohorts_are_namespaced():
    (_, pi, ii), (_, pe, ie) = _pair(1, studies=True)
    assert set(pi) & set(pe)                                                  # the raw IDs collide on purpose
    keys = np.concatenate([sa.patient_keys("validation_select", pi), sa.patient_keys("external_mimic", pe)])
    folds = sa.patient_folds(keys, 5, 20260906)
    images = np.concatenate([ii, ie])
    studies = {key: {i.split("/")[2] for i in images[keys == key]} for key in np.unique(keys)}
    assert sum(len(s) > 1 for s in studies.values()) > 50                    # multi-study patients are exercised
    assert all(np.unique(folds[keys == key]).size == 1 for key in studies)   # all images of a patient, any study
    assert all(not set(keys[folds == k]) & set(keys[folds != k]) for k in range(5))   # no fit sees a held patient
    per_patient = np.bincount(sa.patient_folds(np.unique(keys), 5, 20260906), minlength=5)
    assert per_patient.max() - per_patient.min() <= 1
    assert (sa.patient_folds(keys[::-1], 5, 20260906) == folds[::-1]).all()   # row order plays no role
    assert (sa.patient_folds(keys, 5, 20260907) != folds).any()               # the seed decides the deal


def test_audit_records_counts_folds_settings_and_overlay():
    internal, external = _pair(2, n_internal=40, n_external=60, studies=True)
    r = _run(internal, external)
    c = r.counts
    assert (c["internal_patients"], c["external_patients"]) == (40, 60)        # raw p0..p39 occur in both cohorts
    assert sum(r.fold_patients) == 100 and sum(r.fold_images) == c["internal_images"] + c["external_images"]
    s = r.settings
    assert (s["C"], s["penalty"], s["class_weight"], s["n_folds"], s["fold_seed"], s["replicates"],
            s["bootstrap_seed"], s["selected_on"], s["pooling"]) == (1.0, "l2", None, 5, 20260906, 2000, 20260906,
                                                                      "none", "never")
    assert s["features"] == "Z_as_is" and s["unit"] == "image" and s["scikit_learn"]
    cfg = config.load_yaml(REPO / sa.OVERLAY)
    assert r.config["path"] == "configs/v4/shift_audit.yaml"
    assert r.config["sections"] == config.section_hashes(cfg) and len(r.config["sha256_bytes"]) == 64
    d = r.to_dict()
    assert d["carve_out"] == sa.CARVE_OUT and "model" not in d and "scores" not in d   # no fitted object leaves


def test_audit_is_deterministic():
    internal, external = _pair(3, n_internal=40, n_external=40, shift=0.3)
    assert _run(internal, external).to_dict() == _run(internal, external).to_dict()


def _assert_ne(r, reason):
    assert (r.status, r.reason, r.auroc, r.lower, r.upper, r.interval_status) == ("NE", reason, None, None, None, None)
    assert (r.point_status, r.descriptive_auroc) == ("NE", None)          # no point, so nothing descriptive either


def test_missing_cohort_or_support_is_ne_not_an_auroc():
    internal, external = _pair(4, n_internal=20, n_external=20)
    (zi, pi, ii), (_, pe, ie) = internal, external
    r = _run(internal, (np.zeros((0, WIDTH)), pe[:0], ie[:0]))
    _assert_ne(r, "empty_cohort:external_mimic")
    assert r.fold_iterations == () and r.converged is None
    assert "scikit_learn" in r.settings and r.settings["scikit_learn"] is None   # the same keys on every path
    flat = _run(internal, (np.array([]), [], []))                               # an empty cohort of any shape
    _assert_ne(flat, "empty_cohort:external_mimic")
    assert flat.counts["latent_width"] == WIDTH
    keep = np.isin(pi, ["p0", "p1", "p2", "p3"])
    _assert_ne(_run((zi[keep], pi[keep], ii[keep]), external), "fewer_patients_than_folds:validation_select")


def test_an_undefined_point_estimate_is_ne(monkeypatch):
    internal, external = _pair(4, n_internal=20, n_external=20)
    monkeypatch.setattr(sa, "_auroc", lambda y, scores, weights: float("nan"))
    r = _run(internal, external)
    _assert_ne(r, "point_estimate_undefined")
    assert r.n_valid is None and len(r.fold_converged) == 5


def test_a_fold_that_does_not_converge_is_reported_never_refitted(monkeypatch):
    linear_model = pytest.importorskip("sklearn.linear_model")
    exceptions = pytest.importorskip("sklearn.exceptions")
    internal, external = _pair(8, n_internal=30, n_external=30)
    real, calls = linear_model.LogisticRegression.fit, []

    def fit(self, X, y, *args, **kwargs):
        calls.append(len(y))
        out = real(self, X, y, *args, **kwargs)
        if len(calls) == 2:                                   # the second fold warns as lbfgs does
            warnings.warn("lbfgs failed to converge", exceptions.ConvergenceWarning)
        return out

    monkeypatch.setattr(linear_model.LogisticRegression, "fit", fit)
    r = _run(internal, external)
    assert len(calls) == 5                                    # five folds, five fits: nothing is refitted
    (_, pi, _), (_, pe, _) = internal, external
    keys = np.concatenate([sa.patient_keys("validation_select", pi), sa.patient_keys("external_mimic", pe)])
    folds = sa.patient_folds(keys, 5, 20260906)
    assert calls == [int((folds != k).sum()) for k in range(5)]   # each fit sees exactly its training rows
    assert r.fold_converged == (True, False, True, True, True) and r.converged is False
    assert r.status == "ok" and r.to_dict()["fold_converged"] == [True, False, True, True, True]
    assert r.settings["on_nonconvergence"] == "report_never_refit"


def test_fold_without_a_cohort_in_training_is_ne(monkeypatch):
    internal, external = _pair(5, n_internal=20, n_external=20)
    real = sa.patient_folds

    def internal_in_fold_0(keys, n_folds, seed):
        folds = real(keys, n_folds, seed)
        return np.where(np.char.startswith(np.asarray(keys, dtype=str), "validation_select:"), 0, folds)

    monkeypatch.setattr(sa, "patient_folds", internal_in_fold_0)
    _assert_ne(_run(internal, external), "fold_0_training_rows_lack_a_cohort")


def test_insufficient_bootstrap_support_makes_the_result_ne_and_keeps_only_a_descriptive_point(monkeypatch):
    """Disposition 1403 and Freeze-1 review R1: an NE interval makes the result NE with the interval's reason; the
    defined point survives only as a labelled descriptive value, never as the result's AUROC under status ok."""

    internal, external = _pair(6, n_internal=20, n_external=20)
    full = _run(internal, external)
    real = sa.make_draws

    def sparse_draws(patients, replicates, seed):
        # a tenth of the replicates draw no internal patient (AUROC undefined there), below the §13.1 95 % rule
        draws = real(patients, replicates, seed)
        counts = draws.counts.copy()
        internal_keys = np.char.startswith(draws.patients.astype(str), "validation_select:")
        counts[: replicates // 10, internal_keys] = 0
        return type(draws)(patients=draws.patients, counts=counts, seed=draws.seed)

    monkeypatch.setattr(sa, "make_draws", sparse_draws)
    r = _run(internal, external)
    reason = "fewer_than_95_percent_valid_replicates"
    assert (r.status, r.reason, r.auroc) == ("NE", reason, None)                # the result is NE, no ok scalar
    assert (r.point_status, r.descriptive_auroc) == ("ok", full.auroc)          # the point is only descriptive
    assert (r.lower, r.upper, r.interval_status, r.interval_reason) == (None, None, "NE", reason)
    assert r.n_valid <= 1800 < 0.95 * r.settings["replicates"]
    d = r.to_dict()
    assert (d["status"], d["reason"], d["auroc"], d["point_status"]) == ("NE", reason, None, "ok")
    assert (d["descriptive_auroc"], d["descriptive_label"]) == (full.auroc, sa.DESCRIPTIVE_LABEL)
    assert (d["n_valid"], d["replicates"]) == (r.n_valid, 2000)                 # the support counts are visible
    assert (full.status, full.point_status, full.descriptive_auroc) == ("ok", "ok", None)
    assert (full.interval_status, full.interval_reason) == ("ok", "")


def _malformed(case: str):
    internal, external = _pair(7, n_internal=20, n_external=20)
    (zi, pi, ii), (ze, pe, ie) = internal, external
    if case == "cohort":
        return internal, external, "external_chexpert"
    if case == "not_2d":
        return (zi[:, 0], pi, ii), external, "external_mimic"
    if case == "rows":
        return (zi, pi[:-1], ii), external, "external_mimic"
    if case == "width":
        return internal, (ze[:, :-1], pe, ie), "external_mimic"
    if case in ("nan", "inf"):
        zi = zi.copy()
        zi[3, 2] = np.nan if case == "nan" else np.inf
        return (zi, pi, ii), external, "external_mimic"
    if case == "duplicate_image":
        ii = ii.copy()
        ii[1] = ii[0]
        return (zi, pi, ii), external, "external_mimic"
    if case == "ids":
        return (zi, np.arange(len(pi)), ii), external, "external_mimic"
    raise AssertionError(case)


@pytest.mark.parametrize("case", ["cohort", "not_2d", "rows", "width", "nan", "inf", "duplicate_image", "ids"])
def test_malformed_input_is_refused(case):
    internal, external, cohort = _malformed(case)
    with pytest.raises(sa.ShiftAuditError):
        _run(internal, external, cohort)


@pytest.mark.parametrize("edit", [
    lambda c: c["classifier"].pop("C"),                                       # missing key
    lambda c: c["folds"].update(stratify=True),                               # unknown key
    lambda c: c.update(extra={}),                                             # unknown section
    lambda c: c["classifier"].update(C=1),                                    # int where a float is required
    lambda c: c["folds"].update(n_folds=True),                                # bool where an int is required
    lambda c: c["classifier"].update(penalty="l1"),                           # a value the module does not implement
    lambda c: c["classifier"].update(standardizer="z_score"),                 # no external standardizer
    lambda c: c["cohorts"].update(external=["external_rsna", "external_chexpert"]),
    lambda c: c["interval"].update(confidence=1.5),                           # out of range
    lambda c: c["interval"].update(min_valid_fraction=0.9),                   # not the §13.1 value
    lambda c: c["classifier"].update(C=2.0),                                  # pinned: the PI's C
    lambda c: c["folds"].update(n_folds=10),                                  # pinned: the PI's five folds
    lambda c: c["folds"].update(seed=1),                                      # pinned: the PI's fold seed
    lambda c: c["folds"].update(assignment="per_cohort_round_robin"),         # pinned: the recorded deal
    lambda c: c["interval"].update(replicates=1000),                          # pinned: §13.1 replicates
    lambda c: c["interval"].update(seed=1),                                   # pinned: §13.1 seed
    lambda c: c["interval"].update(confidence=0.9),                           # pinned: §13.1 confidence
    lambda c: c["interval"].update(resampling="stratified_two_sample"),       # pinned: the recorded resampling
    lambda c: c["implementation"].update(max_iter=1000),                      # pinned: no raise after data are seen
    lambda c: c["implementation"].update(tol=1e-6),                           # pinned: written-out default
    lambda c: c["implementation"].update(on_nonconvergence="refit"),          # pinned: report, never refit
], ids=["missing", "unknown_key", "unknown_section", "int_C", "bool_folds", "penalty", "standardizer", "cohort",
        "confidence", "min_valid", "C", "n_folds", "fold_seed", "assignment", "replicates", "bootstrap_seed",
        "confidence_pinned", "resampling", "max_iter", "tol", "nonconvergence"])
def test_malformed_overlay_is_refused(tmp_path, edit):
    with pytest.raises(sa.ShiftAuditError):
        sa.load_settings(_overlay_root(tmp_path, edit))


def test_the_recorded_overlay_hash_is_of_the_bytes_parsed(tmp_path, monkeypatch):
    """Freeze-1 group review R2, generated read/replace control: the overlay is replaced by malformed bytes right
    after it is parsed; the record still hashes the consumed bytes and their parsed sections, never the replacement."""

    import hashlib

    root = _overlay_root(tmp_path, lambda c: None)
    path = root / sa.OVERLAY
    consumed, replacement = path.read_bytes(), b"classifier: [not, the, consumed, overlay\n"
    real = yaml.safe_load

    def parse_then_replace(stream):
        data = real(stream)
        path.write_bytes(replacement)
        return data

    monkeypatch.setattr(yaml, "safe_load", parse_then_replace)
    settings, record = sa.load_settings(root)
    monkeypatch.setattr(yaml, "safe_load", real)
    assert path.read_bytes() == replacement                                   # the file did change after parsing
    assert record["sha256_bytes"] == hashlib.sha256(consumed).hexdigest() != hashlib.sha256(replacement).hexdigest()
    assert record["sections"] == config.section_hashes(real(consumed.decode("utf-8")))
    assert settings == sa.load_settings()[0]


def test_the_parsed_bytes_are_the_hashed_bytes(tmp_path, monkeypatch):
    """Freeze-1 group review R2, the other ordering: the overlay is replaced right after its bytes are read, so a reader
    that parsed a second read would take values from bytes it did not hash; one buffer is parsed and hashed."""

    import hashlib
    import pathlib

    root = _overlay_root(tmp_path, lambda c: None)
    path = root / sa.OVERLAY
    consumed = path.read_bytes()
    changed = yaml.safe_load(consumed.decode("utf-8"))
    changed["classifier"]["C"] = 2.0                                          # a value the pinned schema refuses
    replacement = yaml.safe_dump(changed).encode("utf-8")
    real_read = pathlib.Path.read_bytes

    def read_then_replace(self):
        data = real_read(self)
        if self == path:
            path.write_bytes(replacement)
        return data

    monkeypatch.setattr(pathlib.Path, "read_bytes", read_then_replace)
    settings, record = sa.load_settings(root)                                 # a second read would be refused
    monkeypatch.setattr(pathlib.Path, "read_bytes", real_read)
    assert path.read_bytes() == replacement
    assert record["sha256_bytes"] == hashlib.sha256(consumed).hexdigest() != hashlib.sha256(replacement).hexdigest()
    assert record["sections"] == config.section_hashes(yaml.safe_load(consumed.decode("utf-8")))
    assert settings == sa.load_settings()[0]


def test_an_overlay_that_is_not_utf8_is_refused(tmp_path):
    path = tmp_path / sa.OVERLAY
    path.parent.mkdir(parents=True)
    path.write_bytes(b"classifier: \xff\xfe\n")
    with pytest.raises(sa.ShiftAuditError, match="cannot be read as a mapping"):
        sa.load_settings(tmp_path)


def test_a_non_mapping_overlay_is_refused(tmp_path):
    path = tmp_path / sa.OVERLAY
    path.parent.mkdir(parents=True)
    path.write_bytes(b"- a list, not a mapping\n")
    with pytest.raises(sa.ShiftAuditError, match="expected a mapping at the top level"):
        sa.load_settings(tmp_path)


def test_the_redumped_overlay_loads(tmp_path):
    # positive control for the refusals above: the same YAML round trip without an edit is accepted
    settings, _ = sa.load_settings(_overlay_root(tmp_path, lambda c: None))
    assert settings == sa.load_settings()[0]
