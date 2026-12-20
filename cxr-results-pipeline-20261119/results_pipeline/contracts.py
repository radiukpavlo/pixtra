"""Versioned contracts of every aggregate file kind the pipeline reads.

Each kind lists its path pattern inside a release folder (the producer's run-root layout), its schema tag where the
producer writes one, and the pointers the pipeline needs. Sources (read-only, cited so a reviewer can re-check):

* CXR preliminary 2x2, integrator clone ``__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-integrator-step0-20261114`` at 6a0dbec:
  s12 ``pilot/steps/s12_factorial.py:296-421`` (factorial.json), s13 ``pilot/steps/s13_grid_vs_gradcam.py:207-457``
  (grid_vs_gradcam.json), s15 reported copies ``pilot/steps/s15_prelim_cell_results.py:36-42``, s16
  ``pilot/steps/s16_prelim_rule_freeze.py:40,365-396`` (frozen rules), C4 ``pilot/cxr_pilot/release_select.py:39,
  325-338`` (allocation receipt), C5 ``pilot/cxr_pilot/prelim_certify.py:162,272-287`` (certification) and
  ``pilot/cxr_pilot/prelim_infer.py:57-60,380-435`` (ensemble file and receipts).
* ISIC 2017, lane branch ``isic/isic2017-2x2-20261119`` at 6539f1d: ``isic/steps/analyze_train.py:51,100-126``,
  ``isic/isic2017/analysis.py:205-1056``, ``isic/steps/validation_pass.py:316-345``,
  ``isic/steps/test_opening.py:68-71,100-340``, ``isic/isic2017/sealing.py:45-131``, ``isic/isic2017/cache.py:56,
  262-290,341,420-432``, ``isic/isic2017/figures.py:64-79``; the seeds 2-3 sensitivity files (PI FINAL 1642 B) at
  d32998dd: ``isic/steps/analyze_seeds.py:65-67,150-205``, ``isic/steps/validation_pass.py:428-470,598-600``,
  ``isic/steps/test_opening.py:299-383,450-453``.
* The ops summary is this pipeline's own schema (integrator ruling X6, 134220Z), filled by the integrator.
* The prelim inputs (integrator 173526Z, 173654Z), integrator clone at 6a0dbec: ``pilot/results/pilot01/
  cohort_summary.json`` (blob 5a3747e9), ``pilot/configs/prelim01.yaml`` (blob f57cf8da), and the C0 receipt written
  by ``pilot/steps/s00_prelim_verify.py:68-73,120`` with ``pilot/cxr_pilot/prelim_rebuild.py`` (identity checks).

The CXR folder paths follow the volume layout ``/artifacts/prelim01/...`` (G3 launcher design); the ISIC paths follow
``paths.results``, ``paths.artifacts`` and ``paths.cache`` of ``isic/configs/isic2017.yaml:40-44``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .common import CELLS, CXR, ISIC, resolve

_C = "(?P<cell>" + "|".join(CELLS) + ")"

OPS_SCHEMA = "results_pipeline.ops_summary/1"


@dataclass(frozen=True)
class Kind:
    name: str
    study: str
    pattern: str
    schema: str | None = None
    required: tuple[str, ...] = ()
    equal: dict[str, str] = field(default_factory=dict)   # pointer -> path-group name whose value it must equal

    def match(self, relpath: str) -> re.Match[str] | None:
        return re.fullmatch(self.pattern, relpath)


KINDS: tuple[Kind, ...] = (
    # ---------------------------------------------------------------- CXR preliminary 2x2
    Kind("cxr.factorial", CXR, r"results/factorial\.json", None,
         ("/label", "/cells", "/h2", "/permutation_control_diagnostics/rho",
          "/permutation_control_diagnostics/rule_fidelity")),
    Kind("cxr.grid_vs_gradcam", CXR, r"results/grid_vs_gradcam\.json", None, ("/label", "/cells")),
    Kind("cxr.reported_copy", CXR, r"results/" + _C + r"/(?P<step>[A-Za-z0-9_]+)\.json", None,
         ("/label", "/cell", "/source_step", "/source_sha256", "/data"), {"/cell": "cell"}),
    Kind("cxr.frozen_rules", CXR, _C + r"/g3/PRELIM_FROZEN_RULES_(?P=cell)\.json", "prelim01.frozen_rules/1",
         ("/cell", "/rulebook_sha256", "/cross_validated", "/full_train_bundle/n_epochs"), {"/cell": "cell"}),
    Kind("cxr.allocation_receipt", CXR, r"vsel/allocation_receipt\.json", "prelim01.allocation_receipt/1",
         ("/n_select_studies", "/n_select_patients", "/n_select_images", "/n_qc_excluded_select", "/read_utc")),
    Kind("cxr.rules_valsel", CXR, r"results/g3/rules_valsel_" + _C + r"\.json", "prelim01.rule_certification/1",
         ("/cell", "/N", "/n_rules", "/tier_counts_nondefault", "/routes/overall", "/routes/certified",
          "/routes/default", "/default_rule", "/frozen_rules_sha256", "/allocation_receipt_sha256"),
         {"/cell": "cell"}),
    Kind("cxr.rules_valsel_ensemble", CXR, r"results/g3/rules_valsel_" + _C + r"\.ensemble\.json",
         "prelim01.rule_certification_ensemble/1",
         ("/cell", "/ensemble_sensitivity", "/per_fold_diagnostic", "/primary_certification_sha256",
          "/frozen_rules_sha256", "/allocation_receipt_sha256"),                  # review H2.4 (prelim_infer.py:421)
         {"/cell": "cell"}),
    Kind("cxr.c5_receipt", CXR, r"vsel/inference/(?P<mode>INFERENCE|ENSEMBLE)_RECEIPT\.json", "prelim01.c5_receipt/1",
         ("/mode", "/cells", "/files/results", "/allocation_receipt_sha256", "/frozen_rules_sha256")),
    Kind("cxr.ops", CXR, r"OPS_SUMMARY\.json", OPS_SCHEMA,
         ("/study", "/fits/planned", "/fits/completed", "/fits/not_run", "/gpu_hours/total",
          "/gpu_hours/per_fit_min", "/gpu_hours/per_fit_max", "/run_dates/first_utc", "/run_dates/last_utc",
          "/resumes")),
    # integrator 173526Z and 173654Z: the `prelim_inputs` point (release.PRELIM_FILES; only in that point). The
    # tracked pilot 01 cohort summary (s01, prelim_rebuild.py `identity_checks`), the C0 receipt that binds it and the
    # config (s00_prelim_verify.py:72,120) and the prelim config itself (pilot/configs/prelim01.yaml, a YAML file)
    Kind("cxr.cohort_summary", CXR, r"cohort_summary\.json", None,
         ("/n_train_studies", "/n_train_patients", "/heads", "/aux_heads", "/ordered_id_sha256")),
    Kind("cxr.c0_receipt", CXR, r"C0_RECEIPT\.json", None,
         ("/passed", "/config_sha256", "/checks", "/recorded/tracked_summary_sha256")),
    Kind("cxr.prelim_config", CXR, r"prelim01\.yaml", None,
         ("/classifier/seed", "/classifier/lr", "/classifier/weight_decay", "/classifier/effective_batch",
          "/classifier/max_epochs", "/classifier/patience")),
    # ---------------------------------------------------------------- ISIC 2017
    Kind("isic.train_cell", ISIC, r"results/train_analysis/" + _C + r"\.json", None,
         ("/cell", "/folds", "/rho_mae/aggregate/rho", "/rho_mae/targets", "/presence_decoding", "/classification",
          "/rules/routes_heldout", "/localisation/gradcam", "/analysis_decisions_sha256", "/label"),
         {"/cell": "cell"}),
    Kind("isic.train_factorial", ISIC, r"results/train_analysis/factorial\.json", None,
         ("/contrasts", "/label")),
    Kind("isic.analyze_train_receipt", ISIC, r"results/train_analysis/ANALYZE_TRAIN_RECEIPT\.json",
         "isic2017.analyze_train/1", ("/outputs", "/analysis_decisions_sha256", "/cells", "/config_sha256")),
    Kind("isic.validation_pass", ISIC, r"results/validation_pass/VALIDATION_PASS_RESULTS\.json", None,
         ("/cells", "/n_images", "/analysis_decisions_sha256", "/label")),
    Kind("isic.test_results", ISIC, r"results/test_opening/TEST_RESULTS\.json", None,
         ("/primary", "/results/full_split", "/results/clean_subset", "/duplicate_audit",
          "/freeze_receipt_sha256", "/analysis_decisions_sha256", "/label")),
    Kind("isic.opening_record", ISIC,
         r"artifacts/sealing/(?P<name>VALIDATION_PASS|TEST_OPENING)_(?P<record>STARTED|COMPLETED)\.json",
         "isic2017.opening_record/1", ("/record", "/name", "/utc"), {"/record": "record", "/name": "name"}),
    Kind("isic.figure_selection", ISIC, r"artifacts/frozen/FIGURE_SELECTION_RECORD\.json",
         "isic2017.figure_selection/2", ("/strata", "/rule")),
    Kind("isic.cache_receipt", ISIC, r"cache/CACHE_RECEIPT_(?P<split>train|validation|test)\.json",
         "isic2017.cache_receipt/2", ("/split", "/aggregates/n_images"), {"/split": "split"}),
    Kind("isic.cross_split_audit", ISIC, r"cache/CROSS_SPLIT_AUDIT_validation\.json",
         "isic2017.cross_split_audit/2", ("/n_linked_validation_images",)),
    # ---------------------------------------------------------------- ISIC seeds 2-3, sensitivity class only
    # PI FINAL 20261119-1642 B; ISIC lane d32998dd (tier-B APPROVE 20261119-232600Z): analyze_seeds.py:150-205
    # (train side, per seed) and validation_pass.py:428-470 / test_opening.py:348-383 (inside the single openings)
    Kind("isic.seed_train_cell", ISIC, r"results/seed_sensitivity/seed(?P<seed>[23])/" + _C + r"\.json", None,
         ("/cell", "/seed", "/role", "/rho_mae/aggregate/rho", "/rho_mae/targets", "/classification",
          "/localisation/gradcam", "/analysis_decisions_sha256", "/label"), {"/cell": "cell"}),
    Kind("isic.seed_train_factorial", ISIC, r"results/seed_sensitivity/seed(?P<seed>[23])/factorial\.json", None,
         ("/seed", "/role", "/contrasts", "/label")),
    Kind("isic.seed_sensitivity_receipt", ISIC, r"results/seed_sensitivity/SEED_SENSITIVITY_RECEIPT\.json",
         "isic2017.seed_sensitivity/1",
         ("/config_sha256", "/primary/analyze_train_receipt_sha256", "/seeds", "/outputs",
          "/analysis_decisions_sha256", "/label")),
    Kind("isic.seed_range_table", ISIC, r"results/seed_sensitivity/RANGE_TABLE\.json", None, ("/rows", "/label")),
    Kind("isic.validation_sensitivity", ISIC, r"results/validation_pass/SENSITIVITY_SEEDS_RESULTS\.json", None,
         ("/class", "/primary_seed", "/seeds", "/n_images", "/analysis_decisions_sha256", "/label")),
    Kind("isic.test_sensitivity", ISIC, r"results/test_opening/TEST_SENSITIVITY_SEEDS\.json", None,
         ("/class", "/primary_seed", "/primary", "/results/full_split", "/results/clean_subset",
          "/freeze_receipt_sha256", "/sensitivity_freeze_sha256", "/analysis_decisions_sha256", "/label")),
    Kind("isic.ops", ISIC, r"OPS_SUMMARY\.json", OPS_SCHEMA,
         ("/study", "/fits/planned", "/fits/completed", "/fits/not_run", "/node_hours/total",
          "/run_dates/first_utc", "/run_dates/last_utc", "/resumes")),
)


# ---------------------------------------------------------------- ISIC new_fits (PI FINAL 1655 addition, FINAL 2011)
# The three file types of the ISIC NEWTRAIN producer (isic/steps/newtrain_analyze.py and isic/newtrain/analysis_g.py at
# 461e631; seed 1 at 3ba7cf3), checked inside additions.check_release (an addition point is bound by its receipts, not
# by KINDS). The required pointers are exactly those NEW LANE 1's release check (newtrain_release_check.py, sha256
# 5ad78aee..., GRID/CBM/contrasts tuples l.39-50) found as a leaf in every seed (Claude main 182936Z; PI FINAL 2029),
# plus the identity keys. A missing pointer refuses the release by name; a value is never read here.
NEW_FITS_SCHEMA = "isic2017.newtrain_analyze/1"
NEW_FITS_MAIN = {"cnxt": ("cnxt_grid", "cnxt_gap"), "rn50": ("rn50_grid", "rn50_gap")}   # models.py COMPARATORS
NEW_FITS_REQUIRED = {
    "grid": ("/cell", "/seed", "/label", "/classification/Y_melanoma/auroc",
             "/classification/Y_seborrheic_keratosis/auroc", "/rho_mae/aggregate/rho",
             "/localisation/grid/lesion/mass_share", "/localisation/gradcam/lesion/mass_share",
             "/rules/routes_heldout/fidelity", "/rules/routes_heldout/qualified_coverage",
             *(f"/deletion/orders/{o}/{c}/all" for o in ("exact_grid", "gradcam", "random")
               for c in ("deletion", "insertion")),
             # review 192508Z LOW-1: the D1 table's melanoma-positive and paired-difference leaves (deletion_summary
             # l.222-238), so a missing one refuses the release instead of printing MISSING
             *(f"/deletion/orders/{o}/{c}/melanoma_positive" for o in ("exact_grid", "gradcam", "random")
               for c in ("deletion", "insertion")),
             *(f"/deletion/paired_exact_grid_minus_gradcam/{c}/{s}" for c in ("deletion", "insertion")
               for s in ("all", "melanoma_positive"))),
    "cbm": ("/cell", "/seed", "/label", "/classification/Y_melanoma/auroc",
            "/classification/Y_seborrheic_keratosis/auroc", "/rho_mae/aggregate/rho",
            "/localisation/gradcam/lesion/mass_share", "/rules/routes_heldout/fidelity",
            *(f"/concepts/{p}_present/auroc" for p in ("pigment_network", "negative_network", "streaks",
                                                         "milia_like_cysts"))),
    "contrasts": ("/seed", "/label", "/comparator_checks",
                  *(f"/contrasts/{bb}_{k} - {m}/mae/delta" for bb in ("cnxt", "rn50")
                    for k in ("grid2", "grid8", "cbm") for m in NEW_FITS_MAIN[bb])),
    "receipt": ("/schema", "/seed", "/outputs", "/comparators", "/fold_complete_receipts_sha256", "/code_sha256"),
}


# ---------------------------------------------------------------- ISIC ham10000 (PI FINAL 2038; Claude main 200540Z)
# The HAM10000 producer at 1ff3e7a (isic/isic2017/ham10000.py l.58-63 schemas and point, l.398-409 the audit summary,
# l.463-498 the subset estimates and results document; isic/steps/ham_external.py l.181-187 the receipt). The required
# pointers are those the table and the 18 isic-ham-* slots read, plus the identity keys checked by
# additions._check_ham10000; the full key set is the ISIC lane's C4 check (isic/scripts/ham_results_check.py).
HAM_RECEIPT_SCHEMA = "isic2017.ham10000_receipt/1"
HAM_RESULTS_SCHEMA = "isic2017.ham10000_results/1"
HAM_AUDIT_SCHEMA = "isic2017.ham10000_dhash_audit/1"
HAM_SUBSETS = ("non_linked", "full")                    # ham10000.SUBSETS: the primary, then the sensitivity set
HAM_SPLITS = ("train", "validation", "test")            # ham10000.ISIC_SPLITS
HAM_HEAD = "Y_melanoma"                                 # adapter.HEADS[0] (l.56)


def _ham_cell(c: str) -> tuple[str, ...]:
    out: list[str] = []
    for s in HAM_SUBSETS:
        b = f"/cells/{c}/subsets/{s}"
        out += [f"{b}/n_images", f"{b}/n_mel", f"{b}/n_lesions", f"{b}/classification/full/{HAM_HEAD}/auroc",
                f"{b}/localisation/gradcam/lesion/mass_share",
                f"{b}/localisation/exact_grid/lesion/mass_share" if c.endswith("_grid")
                else f"{b}/localisation/exact_grid/status"]
    return tuple(out)


HAM_REQUIRED = {
    "receipt": ("/schema", "/point", "/outputs", "/amendment_row", "/plan"),
    "audit": ("/schema", "/point", "/links_count", "/n_images", "/links_total", "/n_nonlinked",
              *(f"/links_by_split/{s}" for s in HAM_SPLITS)),
    "results": ("/schema", "/point", "/seed", "/variant", "/primary_subset", "/sensitivity_subset",
                *(f"/subset_n_images/{s}" for s in HAM_SUBSETS), "/bootstrap/unit", "/bootstrap/n_boot",
                "/audit_summary_sha256",
                *(p for c in ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap") for p in _ham_cell(c))),
}


def missing_pointers(doc: Any, kind: str, required: dict[str, tuple[str, ...]] | None = None) -> list[str]:
    """The required pointers of ``kind`` (new_fits by default, or ``required``) absent from ``doc`` (names only)."""
    return [p for p in (required or NEW_FITS_REQUIRED)[kind] if not resolve(doc, p)[0]]


def kind_of(study: str, relpath: str) -> tuple[Kind, dict[str, str]] | None:
    """The kind whose pattern matches the path exactly, with its path groups; None when off the allowlist."""
    hits = [(k, m) for k in KINDS if k.study == study and (m := k.match(relpath))]
    if len(hits) != 1:
        return None
    k, m = hits[0]
    return k, {g: v for g, v in m.groupdict().items() if v is not None}


def check(kind: Kind, groups: dict[str, str], doc: Any, study: str) -> list[str]:
    """Contract problems of one parsed file (empty when it conforms)."""
    if not isinstance(doc, dict):
        return ["top level is not a JSON object"]
    out = []
    if kind.schema is not None and doc.get("schema") != kind.schema:
        out.append(f"schema {doc.get('schema')!r} != {kind.schema!r}")
    for ptr in kind.required:
        if not resolve(doc, ptr)[0]:
            out.append(f"missing {ptr}")
    for ptr, group in kind.equal.items():
        found, val = resolve(doc, ptr)
        if found and val != groups.get(group):
            out.append(f"{ptr} = {val!r} but the path names {groups.get(group)!r}")
    if kind.name.endswith(".ops") and doc.get("study") != study:
        out.append(f"/study {doc.get('study')!r} != {study!r}")
    return out
