"""Shift diagnostic: two-sample classifier AUROC between ``validation_select`` and one external cohort
(SPECIFICATION.md §12.3 "Shift audit"; ``configs/v4/shift_audit.yaml``; registry rows
``shift_audit_two_sample_classifier_external_{rsna,mimic}_per_cell_v4``; A7-CFG-20261023-K49, integrator Q3).

Design (PI decisions of 23 October 2026, K49 5.2; the same package for RSNA and MIMIC, K47 mirror): L2 logistic
regression with a fixed ``C`` and nothing tuned, on the reduced latent coordinates ``Z`` of the cell's seed-17 bundle
used as they are (no external standardizer, no refit), one row per image, target cohort membership (external = 1),
no class weighting. The AUROC is computed on the pooled out-of-fold scores of patient-grouped folds, so it does not
overstate the shift; its 95 % interval is the §13.1 patient-cluster percentile bootstrap of the fixed out-of-fold
scores (:mod:`cxr_audit.eval.bootstrap`). Every parameter is read strictly from ``configs/v4/shift_audit.yaml``
(:func:`load_settings`: a missing, unknown or malformed key is refused, and every value is pinned in :data:`SCHEMA`
to the PI's K49 5.2 values, the §13.1 constants of :mod:`cxr_audit.eval.bootstrap`, the written-out library
defaults or three recorded implementation readings (fold assignment, bootstrap resampling, non-convergence policy;
below), so no value can change after data are seen), and the result records the overlay path, byte hash and
section hashes. One external cohort per call: MIMIC and RSNA are separate diagnostics, never pooled.

**Diagnostic carve-out (§12.3; PI K49 5.1; A7-CFG-20261023-K49).** The classifier is fitted on external latents,
which §4.3 ("MIMIC is never used for fitting") and the §12.3 leakage firewall otherwise forbid. It is an
evaluation-only diagnostic: it feeds no prediction, rule, threshold, model selection or frozen object, and it never
exempts encoder, mapper, detector, rule or threshold fitting. The fitted fold models are discarded and never
returned; only the AUROC summary leaves this module. ``tests/test_leakage.py`` names the carve-out.

Implementation readings (to confirm in review):

* patient keys are namespaced ``"<cohort>:<patient_id>"``, so equal raw identifiers in the two cohorts are two
  patients; the sorted unique keys of both cohorts together are permuted by NumPy PCG64 ``default_rng(folds.seed)``
  and dealt round-robin into the folds, unstratified (``folds.assignment``), so every image of a patient (whatever
  its study) shares one fold and fold sizes differ by at most one patient;
* the bootstrap resamples the pooled patient list of both cohorts, unstratified (``interval.resampling``;
  ``make_draws``), and weights each image by its patient's multiplicity; a replicate without one of the cohorts has
  an undefined AUROC and is invalid;
* the L2 penalty is ``l1_ratio=0.0`` with finite ``C`` (scikit-learn 1.9.1, pinned in ``uv.lock``, deprecates
  ``penalty="l2"``); a fold is converged when its fit raised no scikit-learn ``ConvergenceWarning``
  (``fold_converged``), and a fold that did not converge is reported, never refitted
  (``implementation.on_nonconvergence``);
* the overlay is read as one byte buffer that is parsed and hashed, so the recorded byte hash and section hashes
  describe exactly the bytes whose values were used (Freeze-1 group review R2).

**Point and interval estimability (§3.5 and §13.1; integrator disposition
``reviews/20261023_Stream3_1403_K49_interval_NE_disposition.md``; Freeze-1 group review R1).** ``status`` is the
result's estimability: ``ok`` only when the out-of-fold AUROC is defined and its interval has the §13.1 support;
``auroc`` is that result's value and is set only then. ``point_status`` says whether the point AUROC is defined.
Fewer valid bootstrap replicates than §13.1 requires (``min_valid_fraction``) make the interval ``NE``
(``interval_status``, ``interval_reason``, ``n_valid`` with the replicate total) and therefore the result ``NE`` with
the interval's reason; a defined point is then kept only as ``descriptive_auroc`` under :data:`DESCRIPTIVE_LABEL`
(no interval, no p-value, no inference), never as ``auroc``. No replicate is redrawn and no threshold changes.

Missing class or support gives a typed ``NE`` result (status, reason, ``point_status`` ``NE``, no AUROC, no
descriptive point, no interval), never a fabricated AUROC: an empty cohort (of any array shape), a cohort with fewer
patients than folds, a fold whose training rows lack a cohort, or an undefined point estimate.
Malformed input raises :class:`ShiftAuditError`:
an unknown external cohort, a latent matrix that is not 2-D, finite and row-aligned with string patient and image
identifiers, different latent widths, and a repeated image within a cohort. Synthetic inputs only in this
increment; S17/S18 orchestration calls it through the stage mechanism (integrator Q3), which this increment does not
wire.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cxr_audit.config import repo_root, section_hashes
from cxr_audit.eval.bootstrap import (
    CONFIDENCE,
    MIN_VALID_FRACTION,
    REPLICATES,
    SEED,
    make_draws,
    percentile_interval,
)
from cxr_audit.provenance.hashing import sha256_bytes
from cxr_audit.transition.metrics import _auroc

SECTION = "§12.3 Shift audit (two-sample classifier AUROC)"
CARVE_OUT = "§12.3 evaluation-only shift diagnostic (A7-CFG-20261023-K49)"
OVERLAY = "configs/v4/shift_audit.yaml"
REGISTRY_OBJECTS = {"external_rsna": "shift_audit_two_sample_classifier_external_rsna_per_cell_v4",
                    "external_mimic": "shift_audit_two_sample_classifier_external_mimic_per_cell_v4"}
PI_C, PI_FOLDS, PI_FOLD_SEED = 1.0, 5, 20260906      # PI decision K49 5.2 (record 1243)
# Overlay schema: every value is pinned (the PI's values, the §13.1 bootstrap constants, the written-out
# scikit-learn 1.9.1 defaults and the recorded readings folds.assignment, interval.resampling and
# implementation.on_nonconvergence); only cohorts.external is a list, checked against the registry objects.
SCHEMA: dict[str, dict[str, Any]] = {
    "classifier": {"model": "logistic_regression", "penalty": "l2", "C": PI_C, "tuned": False, "class_weight": None,
                   "features": "Z_as_is", "standardizer": None, "unit": "image",
                   "target": "cohort_membership_external_is_1"},
    "implementation": {"library": "scikit-learn", "solver": "lbfgs", "max_iter": 100, "tol": 0.0001,
                       "fit_intercept": True, "on_nonconvergence": "report_never_refit"},
    "folds": {"n_folds": PI_FOLDS, "unit": "patient", "patient_key": "cohort_namespaced", "seed": PI_FOLD_SEED,
              "assignment": "pooled_permuted_round_robin"},
    "auroc": {"scores": "pooled_out_of_fold"},
    "interval": {"method": "patient_cluster_percentile_bootstrap", "confidence": CONFIDENCE, "replicates": REPLICATES,
                 "seed": SEED, "min_valid_fraction": MIN_VALID_FRACTION, "resampling": "pooled_patients_unstratified"},
    "cohorts": {"internal": "validation_select", "external": list, "pooling": "never"},
}
L1_RATIO = {"l2": 0.0}          # scikit-learn 1.9 spelling of the penalty
# The label of a defined point AUROC kept beside an NE interval (integrator disposition 1403; Freeze-1 review R1).
DESCRIPTIVE_LABEL = ("descriptive point only: its §13.1 interval is NE, so the result is NE; no interval, p-value or "
                     "inference")


class ShiftAuditError(ValueError):
    """Malformed shift-audit input or overlay."""


def _valid(value: Any, spec: Any) -> bool:
    if isinstance(spec, type):
        return type(value) is spec      # bool is not int, int is not float
    return type(value) is type(spec) and value == spec


def _check(cfg: Any) -> dict[str, Any]:
    if not isinstance(cfg, dict) or set(cfg) != set(SCHEMA):
        raise ShiftAuditError(f"{OVERLAY}: sections must be exactly {sorted(SCHEMA)}")
    for section, keys in SCHEMA.items():
        block = cfg[section]
        if not isinstance(block, dict) or set(block) != set(keys):
            raise ShiftAuditError(f"{OVERLAY}: {section} must hold exactly {sorted(keys)}")
        for key, spec in keys.items():
            if not _valid(block[key], spec):
                raise ShiftAuditError(f"{OVERLAY}: {section}.{key} = {block[key]!r} is malformed")
    c, i, f, b = cfg["classifier"], cfg["implementation"], cfg["folds"], cfg["interval"]
    external = cfg["cohorts"]["external"]
    if not (external and len(set(map(str, external))) == len(external)
            and all(isinstance(e, str) and e in REGISTRY_OBJECTS for e in external)):
        raise ShiftAuditError(f"{OVERLAY}: out of range: ['cohorts.external']")
    return {"penalty": c["penalty"], "C": c["C"], "class_weight": c["class_weight"], "features": c["features"],
            "unit": c["unit"], "solver": i["solver"], "max_iter": i["max_iter"], "tol": i["tol"],
            "fit_intercept": i["fit_intercept"], "on_nonconvergence": i["on_nonconvergence"],
            "n_folds": f["n_folds"], "fold_seed": f["seed"], "patient_key": f["patient_key"],
            "fold_assignment": f["assignment"], "scores": cfg["auroc"]["scores"], "confidence": b["confidence"],
            "replicates": b["replicates"], "bootstrap_seed": b["seed"], "min_valid_fraction": b["min_valid_fraction"],
            "resampling": b["resampling"], "internal": cfg["cohorts"]["internal"], "external": list(external),
            "pooling": cfg["cohorts"]["pooling"], "selected_on": "none",
            "scikit_learn": None}                  # the library version, filled once a fit runs


def load_settings(root: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The checked overlay values and its record (path, byte hash, section hashes). The file is read once into one
    immutable buffer; that buffer is parsed, and the byte hash is of that same buffer and the section hashes of the
    object parsed from it, so a replacement after the read can change neither (Freeze-1 group review R2)."""

    import yaml

    path = (root or repo_root()) / OVERLAY
    try:
        raw = path.read_bytes()
        cfg = yaml.safe_load(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ShiftAuditError(f"{OVERLAY}: cannot be read as a mapping: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ShiftAuditError(f"{OVERLAY}: cannot be read as a mapping: expected a mapping at the top level")
    settings = _check(cfg)
    return settings, {"path": OVERLAY, "sha256_bytes": sha256_bytes(raw), "sections": section_hashes(cfg)}


@dataclass(frozen=True)
class ShiftAuditResult:
    external: str
    status: str                     # the result: "ok" (point defined and interval supported) or "NE"
    reason: str
    auroc: float | None             # the result's AUROC, only when status is "ok"
    point_status: str               # "ok" when the out-of-fold point AUROC is defined, else "NE"
    descriptive_auroc: float | None   # a defined point beside an NE interval, under DESCRIPTIVE_LABEL; else None
    lower: float | None
    upper: float | None
    n_valid: int | None             # valid bootstrap replicates, when the bootstrap ran
    interval_status: str | None     # "ok", "NE" (§13.1 support: the result is NE) or None (no bootstrap)
    interval_reason: str
    counts: dict[str, int]
    fold_patients: tuple[int, ...]
    fold_images: tuple[int, ...]
    fold_iterations: tuple[int, ...]
    fold_converged: tuple[bool, ...]   # per fold: no scikit-learn ConvergenceWarning was raised by its fit
    settings: dict[str, Any]
    config: dict[str, Any]

    @property
    def converged(self) -> bool | None:
        if not self.fold_converged:
            return None
        return all(self.fold_converged)

    def to_dict(self) -> dict[str, Any]:
        return {"section": SECTION, "carve_out": CARVE_OUT, "registry_object": REGISTRY_OBJECTS[self.external],
                "internal": self.settings["internal"], "external": self.external, "status": self.status,
                "reason": self.reason, "auroc": self.auroc, "point_status": self.point_status,
                "descriptive_auroc": self.descriptive_auroc,
                "descriptive_label": DESCRIPTIVE_LABEL if self.descriptive_auroc is not None else None,
                "lower": self.lower, "upper": self.upper,
                "n_valid": self.n_valid, "replicates": self.settings["replicates"],
                "interval_status": self.interval_status, "interval_reason": self.interval_reason,
                "counts": dict(self.counts),
                "fold_patients": list(self.fold_patients), "fold_images": list(self.fold_images),
                "fold_iterations": list(self.fold_iterations), "fold_converged": list(self.fold_converged),
                "converged": self.converged,
                "settings": dict(self.settings), "config": dict(self.config)}


def patient_keys(cohort: str, patients: Sequence[str]) -> np.ndarray:
    """Cohort-namespaced patient keys ``"<cohort>:<patient_id>"``."""

    return np.array([f"{cohort}:{p}" for p in patients], dtype=str)


def patient_folds(keys: Sequence[str], n_folds: int, seed: int) -> np.ndarray:
    """Fold of each row: the sorted unique patient keys, permuted by ``default_rng(seed)``, dealt round-robin."""

    unique, inverse = np.unique(np.asarray(keys), return_inverse=True)
    if unique.size < n_folds:
        raise ShiftAuditError(f"{unique.size} patients cannot fill {n_folds} patient-grouped folds")
    fold_of_key = np.empty(unique.size, dtype=np.int64)
    fold_of_key[np.random.default_rng(seed).permutation(unique.size)] = np.arange(unique.size) % n_folds
    return fold_of_key[inverse.reshape(-1)]


def _cohort(name: str, Z: Any, patients: Sequence[str], images: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    Z = np.asarray(Z, dtype=np.float64)
    patients, images = np.asarray(patients), np.asarray(images)
    if Z.size == 0 and patients.size == 0 and images.size == 0:
        return np.empty((0, 0)), patient_keys(name, [])     # an empty cohort is NE, whatever its array shape
    if Z.ndim != 2 or Z.shape[1] == 0:
        raise ShiftAuditError(f"{name}: Z must be a 2-D matrix with at least one column, got shape {Z.shape}")
    if patients.shape != (Z.shape[0],) or images.shape != (Z.shape[0],):
        raise ShiftAuditError(f"{name}: {Z.shape[0]} latent rows but {patients.shape} patient and {images.shape} "
                              "image identifiers")
    if not all(isinstance(v, str) for v in (*patients.tolist(), *images.tolist())):
        raise ShiftAuditError(f"{name}: patient and image identifiers must be strings")
    if not np.isfinite(Z).all():
        raise ShiftAuditError(f"{name}: Z holds non-finite values")
    if np.unique(images.astype(str)).size != images.size:
        raise ShiftAuditError(f"{name}: an image appears twice; the unit is one row per image")
    return Z, patient_keys(name, patients.tolist())


def shift_audit(Z_internal: Any, patients_internal: Sequence[str], images_internal: Sequence[str],
                Z_external: Any, patients_external: Sequence[str], images_external: Sequence[str], *,
                external: str, root: Path | None = None) -> ShiftAuditResult:
    """Out-of-fold two-sample classifier AUROC of ``external`` against ``validation_select`` with its interval.

    ``Z_*`` are the image-level latent rows of one cell's seed-17 bundle; ``patients_*`` and ``images_*`` are the
    row-aligned raw patient and image identifiers. ``root`` locates the overlay (default: the repository). Returns
    counts, fold sizes, the checked settings and the overlay record; never a model or a score.
    """

    settings, record = load_settings(root)
    internal = settings["internal"]
    if external not in settings["external"]:
        raise ShiftAuditError(f"unknown external cohort {external!r}; expected one of {settings['external']}")
    Zi, ki = _cohort(internal, Z_internal, patients_internal, images_internal)
    Ze, ke = _cohort(external, Z_external, patients_external, images_external)
    if len(Zi) and len(Ze) and Zi.shape[1] != Ze.shape[1]:
        raise ShiftAuditError(f"latent widths differ: {internal} {Zi.shape[1]}, {external} {Ze.shape[1]}")
    n_folds = settings["n_folds"]
    counts = {"internal_images": len(Zi), "external_images": len(Ze), "internal_patients": int(np.unique(ki).size),
              "external_patients": int(np.unique(ke).size),
              "latent_width": int(Zi.shape[1] if len(Zi) else Ze.shape[1])}

    def result(status: str, reason: str = "", auroc: float | None = None, lower: float | None = None,
               upper: float | None = None, n_valid: int | None = None, interval_status: str | None = None,
               interval_reason: str = "", folds: np.ndarray | None = None, keys: np.ndarray | None = None,
               iterations: Sequence[int] = (), converged: Sequence[bool] = (), point_status: str = "NE",
               descriptive_auroc: float | None = None) -> ShiftAuditResult:
        fold_patients = fold_images = ()
        if folds is not None and keys is not None:
            per_key = patient_folds(np.unique(keys), n_folds, settings["fold_seed"])
            fold_patients = tuple(int(n) for n in np.bincount(per_key, minlength=n_folds))
            fold_images = tuple(int(n) for n in np.bincount(folds, minlength=n_folds))
        return ShiftAuditResult(external=external, status=status, reason=reason, auroc=auroc,
                                point_status=point_status, descriptive_auroc=descriptive_auroc, lower=lower,
                                upper=upper, n_valid=n_valid, interval_status=interval_status,
                                interval_reason=interval_reason, counts=counts, fold_patients=fold_patients,
                                fold_images=fold_images, fold_iterations=tuple(iterations),
                                fold_converged=tuple(converged), settings=settings, config=record)

    for name, rows, patients in ((internal, len(Zi), counts["internal_patients"]),
                                 (external, len(Ze), counts["external_patients"])):
        if rows == 0:
            return result("NE", f"empty_cohort:{name}")
        if patients < n_folds:
            return result("NE", f"fewer_patients_than_folds:{name}")
    Z = np.vstack([Zi, Ze])
    y = np.concatenate([np.zeros(len(Zi)), np.ones(len(Ze))])
    keys = np.concatenate([ki, ke])
    folds = patient_folds(keys, n_folds, settings["fold_seed"])
    for k in range(n_folds):
        if np.unique(y[folds != k]).size < 2:
            return result("NE", f"fold_{k}_training_rows_lack_a_cohort", folds=folds, keys=keys)

    from sklearn import __version__ as sklearn_version
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    settings = dict(settings, scikit_learn=str(sklearn_version))   # result() reads the updated mapping
    oof = np.full(len(y), np.nan)
    iterations, converged = [], []
    for k in range(n_folds):
        fit, held = folds != k, folds == k
        model = LogisticRegression(C=settings["C"], l1_ratio=L1_RATIO[settings["penalty"]],
                                   class_weight=settings["class_weight"], fit_intercept=settings["fit_intercept"],
                                   solver=settings["solver"], max_iter=settings["max_iter"], tol=settings["tol"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(Z[fit], y[fit])
        for w in caught:                        # only the convergence warning is consumed; any other is re-issued
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        oof[held] = model.predict_proba(Z[held])[:, 1]
        iterations.append(int(np.max(model.n_iter_)))
        converged.append(not any(issubclass(w.category, ConvergenceWarning) for w in caught))   # reported, not refit
    estimate = _auroc(y, oof, np.ones(len(y)))
    if not math.isfinite(estimate):
        return result("NE", "point_estimate_undefined", folds=folds, keys=keys, iterations=iterations,
                      converged=converged)
    draws = make_draws(keys, settings["replicates"], settings["bootstrap_seed"])
    codes = draws.codes(keys)
    replicates = np.array([_auroc(y, oof, draws.counts[b, codes].astype(np.float64))
                           for b in range(draws.replicates)])
    interval = percentile_interval(estimate, replicates, settings["confidence"], settings["min_valid_fraction"])
    common = {"n_valid": interval.n_valid, "interval_status": interval.status, "interval_reason": interval.reason,
              "folds": folds, "keys": keys, "iterations": iterations, "converged": converged, "point_status": "ok"}
    if interval.status != "ok":                 # §13.1 and §3.5 (disposition 1403): the result is NE, the point
        return result("NE", interval.reason, descriptive_auroc=interval.estimate, **common)   # only descriptive
    return result("ok", auroc=interval.estimate, lower=interval.lower, upper=interval.upper, **common)
