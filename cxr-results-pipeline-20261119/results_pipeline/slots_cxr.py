"""CXR preliminary 2x2: manuscript slot -> source pointer.

Slot names are those of the r25 draft (``cxr-manuscript/.../draft_r25_20261119t092730z``) and, for the rule and
validation slots, the map of ``G3_DESIGN_R5.md`` section 10 (lines 678-701). Rulings of 134220Z applied: D3
(``perm-geom-<cell>`` = null mean with its 95 % range), D4 (``pointing-center`` and ``n-pointing`` from the primary
cell; ``rand-pointing-*`` = the end of the cascade, ``head_last_stage``), X3 (AP, Brier and ECE have no interval in any
producer: point values only), X6 (the ops slots read the integrator's OPS_SUMMARY.json, released at the ``ops``
point), X7 (no released source for the train cohort counts: SOURCE_NEEDED), replaced for train-studies,
train-patients, the heads and six config slots by the ``prelim_inputs`` point (integrator 173526Z, 173654Z);
qc-exclusions (the C0 receipt's decode-failure count) and bootstrap-replicates (the config's ``/evaluation/n_boot``)
read the same point (integrator 175743Z section 2). microbatch-by-backbone is retired (Claude main 173859Z).
"""

from __future__ import annotations

from .common import BACKBONES, CELLS, CXR_CORE_HEAD, GRID_CELLS, PRIMARY_CELL, RAND_LAST
from .ledger import Ref, Slot

FACT = "cxr:results/factorial.json"
GVG = "cxr:results/grid_vs_gradcam.json"
ALLOC = "cxr:vsel/allocation_receipt.json"
RECEIPT = "cxr:vsel/inference/INFERENCE_RECEIPT.json"
ENS_RECEIPT = "cxr:vsel/inference/ENSEMBLE_RECEIPT.json"
OPS = "cxr:OPS_SUMMARY.json"
COHORT = "cxr:cohort_summary.json"
C0 = "cxr:C0_RECEIPT.json"
PRELIM_CONFIG = "cxr:prelim01.yaml"


def cert(cell: str) -> str:
    return f"cxr:results/g3/rules_valsel_{cell}.json"


def ens(cell: str) -> str:
    return f"cxr:results/g3/rules_valsel_{cell}.ensemble.json"


def frozen(cell: str) -> str:
    return f"cxr:{cell}/g3/PRELIM_FROZEN_RULES_{cell}.json"


def _gate(cell: str) -> Ref:
    return Ref(RECEIPT, f"/cells/{cell}/status")


# The primary production rulebook of s12's permutation control (integrator 140900Z): s12_factorial.py l.62
# BOOKS_FIXED; s06_semtra.py l.266 builds it as the primary book; s10_review_controls.py l.56 default (6a0dbec).
PERM_FIDELITY_BOOK = "primary_shared_geometry"


def slots(perm_fidelity_book: str | None = PERM_FIDELITY_BOOK) -> list[Slot]:
    out: list[Slot] = []
    core = f"auroc_per_head/{CXR_CORE_HEAD}"
    for c in CELLS:
        cp = f"/cells/{c}"
        out += [
            Slot(f"AUROC-{c}-core", "est", (Ref(FACT, f"{cp}/{core}/auroc"),), Ref(FACT, f"{cp}/{core}/auroc_ci")),
            Slot(f"AP-{c}-core", "est", (Ref(FACT, f"{cp}/{core}/ap"),), interval=False),
            Slot(f"Brier-{c}-core", "est", (Ref(FACT, f"{cp}/core_calibration/brier"),), kind="calib",
                 interval=False),
            Slot(f"ECE-{c}-core", "est", (Ref(FACT, f"{cp}/core_calibration/ece_equal_mass"),), kind="calib",
                 interval=False),
            Slot(f"geom-{c}", "est", (Ref(FACT, f"{cp}/h1_rho/rho"),), Ref(FACT, f"{cp}/h1_rho/rho_ci"), kind="rho",
                 ne_at=(Ref(FACT, f"{cp}/h1_rho"),)),
            Slot(f"perm-geom-{c}", "null_range", (Ref(FACT, f"/permutation_control_diagnostics/rho/{c}/null_mean"),),
                 Ref(FACT, f"/permutation_control_diagnostics/rho/{c}/null_95_range"), kind="rho",
                 ne_at=(Ref(FACT, f"/permutation_control_diagnostics/rho/{c}"),)),
            Slot(f"pointing-gradcam-{c}", "est", (Ref(GVG, f"{cp}/metrics/gradcam_pixel_hit"),), kind="share",
                 ne_at=(Ref(GVG, cp),)),
            # rules on the selection half (C5 primary); gated by the receipt's NOT_RUN
            Slot(f"rb-nrules-{c}", "est", (Ref(cert(c), "/n_rules"),), kind="count", gate=_gate(c)),
            Slot(f"tier-certified-{c}", "est", (Ref(cert(c), "/tier_counts_nondefault/CERTIFIED"),), kind="count",
                 gate=_gate(c)),
            Slot(f"tier-provisional-{c}", "est", (Ref(cert(c), "/tier_counts_nondefault/PROVISIONAL"),),
                 kind="count", gate=_gate(c)),
            Slot(f"tier-uncertified-{c}", "est", (Ref(cert(c), "/tier_counts_nondefault/UNCERTIFIED"),),
                 kind="count", gate=_gate(c)),
            Slot(f"rb-coverage-valsel-{c}", "one_minus", (Ref(cert(c), "/routes/default/coverage"),),
                 Ref(cert(c), "/routes/default/coverage_ci95"), kind="share", gate=_gate(c)),
            Slot(f"rb-fidelity-valsel-{c}", "est", (Ref(cert(c), "/routes/overall/fidelity"),),
                 Ref(cert(c), "/routes/overall/fidelity_ci95"), kind="share", gate=_gate(c)),
            Slot(f"certcov-valsel-{c}", "est", (Ref(cert(c), "/routes/certified/coverage"),),
                 Ref(cert(c), "/routes/certified/coverage_ci95"), kind="share", gate=_gate(c)),
        ]
    for c in GRID_CELLS:
        out.append(Slot(f"pointing-exact-{c}", "est", (Ref(GVG, f"/cells/{c}/metrics/grid_cell_hit"),),
                        kind="share", ne_at=(Ref(GVG, f"/cells/{c}"),)))
    p = PRIMARY_CELL
    rl = f"/cells/{p}/randomisation_control/{RAND_LAST}/randomised"
    rne = (Ref(GVG, f"/cells/{p}"), Ref(GVG, f"/cells/{p}/randomisation_control/{RAND_LAST}"))
    out += [
        Slot("AUROC-range-core", "range", tuple(Ref(FACT, f"/cells/{c}/{core}/auroc") for c in CELLS)),
        Slot("pointing-center", "est", (Ref(GVG, f"/cells/{p}/baseline_centre/pixel_hit"),), kind="share",
             ne_at=rne[:1]),
        Slot("n-pointing", "est", (Ref(GVG, f"/cells/{p}/n_images"),), kind="count", ne_at=rne[:1]),
        Slot(f"rand-pointing-exact-{p}", "est", (Ref(GVG, f"{rl}/grid_cell_hit"),), kind="share", ne_at=rne),
        Slot(f"rand-pointing-gradcam-{p}", "est", (Ref(GVG, f"{rl}/gradcam_pixel_hit"),), kind="share", ne_at=rne),
        Slot("fold-sizes", "range", (Ref(FACT, f"/cells/{p}/folds/*/heldout_n"),), kind="count"),
        # review M3: s12 writes {"status": "NE"} without n_perm when rho is not estimable (s12_factorial.py:391)
        Slot("permutations", "est", (Ref(FACT, f"/permutation_control_diagnostics/rho/{p}/n_perm"),), kind="count",
             ne_at=(Ref(FACT, f"/permutation_control_diagnostics/rho/{p}"),)),
        Slot("valsel-studies", "est", (Ref(ALLOC, "/n_select_studies"),), kind="count"),
        Slot("valsel-patients", "est", (Ref(ALLOC, "/n_select_patients"),), kind="count"),
        Slot("valsel-images", "est", (Ref(ALLOC, "/n_select_images"),), kind="count"),
        Slot("valsel-qc-exclusions", "est", (Ref(ALLOC, "/n_qc_excluded_select"),), kind="count"),
        Slot("valsel-read-date", "date", (Ref(ALLOC, "/read_utc"),)),
        Slot(f"rb-fidelity-valsel-folds-range-{p}", "range",
             (Ref(ens(p), "/per_fold_diagnostic/fidelity_min"), Ref(ens(p), "/per_fold_diagnostic/fidelity_max")),
             kind="share", gate=Ref(ENS_RECEIPT, f"/cells/{p}/status")),
        Slot("fits-completed", "est", (Ref(OPS, "/fits/completed"),), kind="count"),
        Slot("gpu-hours-total", "est", (Ref(OPS, "/gpu_hours/total"),), kind="hours", interval=False),
        Slot("gpu-hours-per-fit", "range", (Ref(OPS, "/gpu_hours/per_fit_min"), Ref(OPS, "/gpu_hours/per_fit_max")),
             kind="hours"),
        Slot("power-cut-resumes", "len", (Ref(OPS, "/resumes"),)),
        Slot("prelim-run-dates", "date_range", (Ref(OPS, "/run_dates/first_utc"), Ref(OPS, "/run_dates/last_utc"))),
        # integrator 173526Z and 173654Z: the prelim_inputs point (the tracked cohort summary bound by the C0 receipt,
        # and the prelim config bound by the C0 receipt's config_sha256)
        Slot("train-studies", "est", (Ref(COHORT, "/n_train_studies"),), kind="count"),
        Slot("train-patients", "est", (Ref(COHORT, "/n_train_patients"),), kind="count"),
        Slot("heads-list", "join", (Ref(COHORT, "/heads"),)),
        Slot("n-aux-heads", "n_keys", (Ref(COHORT, "/aux_heads"),)),
        # Manuscript_2 175428Z section 4 answer (ii), integrator 175743Z section 2: train studies whose image failed
        # decoding or the pixel check in the C0 rebuild (prelim_rebuild.py:337-338 at 6a0dbec); a passed C0 has none
        # (canvas_decode_all_ok). discarded_records counts non-train records and is not used (pipeline 180306Z (c))
        Slot("qc-exclusions", "est", (Ref(C0, "/recorded/rebuild/decode_failures"),), kind="count"),
        *(Slot(key, "config_value", (Ref(PRELIM_CONFIG, f"/classifier/{name}"),))
          for key, name in (("run-seed", "seed"), ("lr", "lr"), ("wd", "weight_decay"),
                            ("effective-batch", "effective_batch"), ("max-epochs", "max_epochs"),
                            ("patience", "patience"))),
        # Manuscript_2 175428Z section 5 answer (i), integrator 175743Z section 2: ONE slot; the C3 AUROC, rho and
        # grid-minus-GAP intervals all draw evaluation.n_boot replicates (pipeline 180306Z (e))
        Slot("bootstrap-replicates", "config_value", (Ref(PRELIM_CONFIG, "/evaluation/n_boot"),)),
    ]
    if perm_fidelity_book:
        book = f"/permutation_control_diagnostics/rule_fidelity/{p}/{perm_fidelity_book}"
        fc = f"{book}/fid_cov"
        # review M3: the book row or its fid_cov is {"status": "NE", ...} without a null (s12_factorial.py:177-178, 242-247)
        out.append(Slot(f"perm-fidelity-{p}", "null_range", (Ref(FACT, f"{fc}/null_mean"),),
                        Ref(FACT, f"{fc}/null_95_range"), kind="share", ne_at=(Ref(FACT, book), Ref(FACT, fc))))
    else:
        out.append(Slot(f"perm-fidelity-{p}", "source_needed",
                        reason="the s12 rulebook name of this slot is not ruled (--perm-fidelity-book)"))
    for short, bb in BACKBONES.items():
        out += [
            Slot(f"diffgeom-{short}", "est", (Ref(FACT, f"/h2/{bb}/rho/delta"),), Ref(FACT, f"/h2/{bb}/rho/delta_ci"),
                 kind="delta", ne_at=(Ref(FACT, f"/h2/{bb}"), Ref(FACT, f"/h2/{bb}/rho"))),
            Slot(f"diffAUROC-{short}", "est", (Ref(FACT, f"/h2/{bb}/core_auroc/delta"),),
                 Ref(FACT, f"/h2/{bb}/core_auroc/delta_ci"), kind="delta"),
        ]
    return out
