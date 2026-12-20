"""ISIC 2017: manuscript slot -> source pointer, on the manuscript helper's v2 slot names.

Names: ``evidence/manuscript_helper_20261119/ISIC_SECTION_DRAFT_v3.tex`` (sha256 505ed48b...; ``-oof-`` = cross-fitted
on the official train split, ``-test-`` = the single test opening, full split). Rulings of 134220Z applied:
D5 (the test classification variant is the plan's declared primary, ``full``: plan l.507 and config l.115 at 2ed2d89,
integrator 140900Z; it is the build default; without a variant the test classification slots are SOURCE_NEEDED), D6 (rho and delta rho in the table slots are out of fold, the ``-test-`` slots
carry the test values; rule coverage = ``qualified_coverage``; since v3 the qualified coverage has its own slot
``isic-test-rb-qualcov-cnxt_grid`` and ``isic-test-rb-coverage-cnxt_grid`` reads ``coverage_by_rules``, the
coverage v3's sentence names), X4 (localisation = mass share, the plan's primary A.6
measure), X5 (primary slots read seed 1 only), X7 (no released count source: SOURCE_NEEDED). Flags A-F, ruled in
``20261119-134340Z``: A the paired difference at 4 x 4; B the uniform baseline from the primary cell cnxt_grid; C the
four pattern mass shares as their range; D "qualified" (never "certified") for the validation agreement; E the
criteria print form; F a separate slot ``isic-test-linked-val`` (proposed name) for the test-validation links.
"""

from __future__ import annotations

from .common import (
    BACKBONES,
    CELLS,
    GRID_CELLS,
    ISIC_PATTERNS,
    ISIC_RHO_TARGETS,
    PRIMARY_CELL,
    RAND_LAST,
)
from .ledger import Ref, Slot

PRIMARY_SEED = 1


def src(seed: int, rel: str) -> str:
    return f"isic{seed}:{rel}"


def train(seed: int, cell: str) -> str:
    return src(seed, f"results/train_analysis/{cell}.json")


def slots(seed: int = PRIMARY_SEED, test_variant: str | None = None) -> list[Slot]:
    tr = src(seed, "results/test_opening/TEST_RESULTS.json")
    tfac = src(seed, "results/train_analysis/factorial.json")
    ctrain = src(seed, "cache/CACHE_RECEIPT_train.json")
    full = "/results/full_split"
    p = PRIMARY_CELL
    out: list[Slot] = []

    def ne_test(cell: str) -> tuple[Ref, ...]:
        return (Ref(tr, full), Ref(tr, f"{full}/cells/{cell}"))

    for c in CELLS:
        tc = f"{full}/cells/{c}"
        out += [
            Slot(f"isic-rho-oof-{c}", "est", (Ref(train(seed, c), "/rho_mae/aggregate/rho"),), kind="rho"),
            Slot(f"isic-rho-test-{c}", "est", (Ref(tr, f"{tc}/rho_mae/aggregate/rho"),), kind="rho",
                 ne_at=(*ne_test(c), Ref(tr, f"{tc}/rho_mae"))),
            Slot(f"isic-mass-lesion-gradcam-oof-{c}", "est",
                 (Ref(train(seed, c), "/localisation/gradcam/lesion/mass_share"),), kind="share"),
            Slot(f"isic-mass-lesion-gradcam-test-{c}", "est", (Ref(tr, f"{tc}/localisation/gradcam/lesion/mass_share"),),
                 kind="share", ne_at=(*ne_test(c), Ref(tr, f"{tc}/localisation/gradcam"))),
            Slot(f"isic-fold-fidelity-{c}", "est", (Ref(train(seed, c), "/rules/routes_heldout/fidelity"),),
                 kind="share"),
            Slot(f"isic-fold-certcov-{c}", "est", (Ref(train(seed, c), "/rules/routes_heldout/qualified_coverage"),),
                 kind="share"),
        ]
        if test_variant is None:
            out.append(Slot(f"isic-test-auroc-mel-{c}", "source_needed",
                            reason="D5: the plan's primary classification variant is not yet cited (--isic-test-variant)"))
        else:
            out.append(Slot(f"isic-test-auroc-mel-{c}", "est",
                            (Ref(tr, f"{tc}/classification/{test_variant}/Y_melanoma/auroc"),),
                            ne_at=(*ne_test(c), Ref(tr, f"{tc}/classification/{test_variant}"))))
    for c in GRID_CELLS:
        tc = f"{full}/cells/{c}"
        out += [
            Slot(f"isic-mass-lesion-exact-oof-{c}", "est",
                 (Ref(train(seed, c), "/localisation/grid/lesion/mass_share"),), kind="share"),
            Slot(f"isic-mass-lesion-exact-test-{c}", "est", (Ref(tr, f"{tc}/localisation/grid/lesion/mass_share"),),
                 kind="share", ne_at=(*ne_test(c), Ref(tr, f"{tc}/localisation/grid"))),
        ]
    tc = f"{full}/cells/{p}"
    if test_variant is None:
        for k in (f"isic-test-auroc-sk-{p}", f"isic-test-ece-mel-{p}"):
            out.append(Slot(k, "source_needed",
                            reason="D5: the plan's primary classification variant is not yet cited (--isic-test-variant)"))
    else:
        cv = f"{tc}/classification/{test_variant}"
        out += [Slot(f"isic-test-auroc-sk-{p}", "est", (Ref(tr, f"{cv}/Y_seborrheic_keratosis/auroc"),),
                     ne_at=(*ne_test(p), Ref(tr, cv))),
                Slot(f"isic-test-ece-mel-{p}", "est", (Ref(tr, f"{cv}/Y_melanoma/ece_equal_mass"),), kind="calib",
                     ne_at=(*ne_test(p), Ref(tr, cv)))]
    for short, bb in BACKBONES.items():
        out += [
            Slot(f"isic-diffrho-oof-{short}", "est", (Ref(tfac, f"/contrasts/{bb}/mae/delta"),), kind="delta"),
            Slot(f"isic-diffrho-test-{short}", "est", (Ref(tr, f"{full}/factorial/{bb}/mae/delta"),), kind="delta",
                 ne_at=(Ref(tr, full), Ref(tr, f"{full}/factorial/{bb}/mae"))),
        ]
    tp = train(seed, p)
    out += [
        # A (ruling 134340Z): the plan's paired grid-minus-Grad-CAM difference at 4 x 4 (Grad-CAM block-averaged to
        # 4 x 4; analysis.py grid_minus_gradcam); never the 16 x 16 Grad-CAM paired with the grid
        Slot(f"isic-mass-lesion-diff-oof-{p}", "est", (Ref(tp, "/localisation/grid_minus_gradcam_4x4/lesion/mass_share"),),
             kind="delta"),
        Slot(f"isic-mass-lesion-diff-test-{p}", "est",
             (Ref(tr, f"{tc}/localisation/grid_minus_gradcam_4x4/lesion/mass_share"),), kind="delta",
             ne_at=(*ne_test(p), Ref(tr, f"{tc}/localisation/grid_minus_gradcam_4x4"))),
        # B (ruling 134340Z): the primary cell cnxt_grid; the uniform map on its exact-grid rows
        Slot(f"isic-mass-lesion-uniform-oof-{p}", "est",
             (Ref(tp, "/localisation/grid/lesion/uniform_baseline/mass_share"),), kind="share"),
        Slot(f"isic-mass-lesion-uniform-test-{p}", "est",
             (Ref(tr, f"{tc}/localisation/grid/lesion/uniform_baseline/mass_share"),), kind="share",
             ne_at=(*ne_test(p), Ref(tr, f"{tc}/localisation/grid"))),
        # C: the four pattern-region mass shares as their range (each value in the supplementary table)
        Slot(f"isic-mass-patterns-oof-{p}", "range",
             tuple(Ref(tp, f"/localisation/grid/{q}/mass_share") for q in ISIC_PATTERNS), kind="share"),
        Slot(f"isic-mass-patterns-test-{p}", "range",
             tuple(Ref(tr, f"{tc}/localisation/grid/{q}/mass_share") for q in ISIC_PATTERNS), kind="share",
             ne_at=(*ne_test(p), Ref(tr, f"{tc}/localisation/grid"))),
        Slot(f"isic-rand-mass-exact-oof-{p}", "est",
             (Ref(tp, f"/localisation/randomisation_grid/{RAND_LAST}/lesion/mass_share"),), kind="delta"),
        Slot(f"isic-rand-mass-exact-test-{p}", "est",
             (Ref(tr, f"{tc}/localisation/randomisation_grid/change/{RAND_LAST}/lesion/mass_share"),), kind="delta",
             ne_at=(*ne_test(p), Ref(tr, f"{tc}/localisation/randomisation_grid"))),
        # H4 (integrator 155000Z): only the 16 rho_ISIC pattern-geometry targets (the denominator of rho_ISIC); the
        # lesion and presence targets are reported separately and never counted here
        Slot("isic-ne-targets", "count_false", tuple(Ref(tp, f"/rho_mae/targets/{t}/estimable")
                                                     for t in ISIC_RHO_TARGETS)),
        Slot(f"isic-presence-auroc-range-{p}", "range",
             tuple(Ref(tp, f"/presence_decoding/{q}_present/auroc") for q in ISIC_PATTERNS)),
        # r29 name adopted by the lane (155206Z section 4): the primary cell alone, beside the range slot
        Slot(f"isic-oof-auroc-mel-{p}", "est", (Ref(tp, "/classification/Y_melanoma/auroc"),)),
        Slot("isic-oof-auroc-mel-range", "range",
             tuple(Ref(train(seed, c), "/classification/Y_melanoma/auroc") for c in CELLS)),
        Slot("isic-oof-auroc-sk-range", "range",
             tuple(Ref(train(seed, c), "/classification/Y_seborrheic_keratosis/auroc") for c in CELLS)),
        Slot(f"isic-fold-nrules-{p}", "len_range", (Ref(tp, "/folds/*/rulebook/rules"),), kind="count"),
        Slot(f"isic-fold-certified-{p}", "range", (Ref(tp, "/folds/*/gate_tier_counts/CERTIFIED"),), kind="count"),
        Slot(f"isic-fold-cart-fidelity-{p}", "est", (Ref(tp, "/rules/baselines_heldout/cart/fidelity"),),
             kind="share"),
        Slot(f"isic-test-rb-fidelity-{p}", "est", (Ref(tr, f"{tc}/rules/routes/fidelity"),), kind="share",
             ne_at=(*ne_test(p), Ref(tr, f"{tc}/rules/routes"))),
        # v3 (134508Z) separates "rule coverage" (a non-default rule fired) from "qualified coverage" (D6, criterion 3)
        Slot(f"isic-test-rb-coverage-{p}", "est", (Ref(tr, f"{tc}/rules/routes/coverage_by_rules"),), kind="share",
             ne_at=(*ne_test(p), Ref(tr, f"{tc}/rules/routes"))),
        Slot(f"isic-test-rb-qualcov-{p}", "est", (Ref(tr, f"{tc}/rules/routes/qualified_coverage"),), kind="share",
             ne_at=(*ne_test(p), Ref(tr, f"{tc}/rules/routes"))),
        Slot(f"isic-test-rb-criteria-{p}", "criteria", (Ref(tr, f"{tc}/rules/criteria"),), kind="share",
             ne_at=ne_test(p)),
        Slot("isic-fold-heldout-sizes", "range", (Ref(tp, "/folds/*/n_heldout"),), kind="count"),
        Slot("isic-fold-heldout-melanoma", "range", (Ref(ctrain, "/aggregates/fold_melanoma_support/*/heldout"),),
             kind="count"),
        Slot("isic-train-images", "est", (Ref(ctrain, "/aggregates/n_images"),), kind="count"),
        Slot("isic-val-images", "est", (Ref(src(seed, "cache/CACHE_RECEIPT_validation.json"), "/aggregates/n_images"),),
             kind="count"),
        Slot("isic-test-images", "est", (Ref(src(seed, "cache/CACHE_RECEIPT_test.json"), "/aggregates/n_images"),),
             kind="count"),
        Slot("isic-train-groups", "est", (Ref(ctrain, "/aggregates/n_groups"),), kind="count"),
        Slot("isic-group-max", "hist_max", (Ref(ctrain, "/aggregates/group_size_histogram"),)),
        Slot("isic-groups-multi", "hist_gt1", (Ref(ctrain, "/aggregates/group_size_histogram"),)),
        Slot("isic-groups-conflicting", "est", (Ref(ctrain, "/aggregates/groups_with_conflicting_diagnoses"),),
             kind="count"),
        Slot("isic-val-linked", "est",
             (Ref(src(seed, "cache/CROSS_SPLIT_AUDIT_validation.json"), "/n_linked_validation_images"),), kind="count"),
        # F (ruling 134340Z): the producer audits test against train AND validation (test_opening.py:100-118);
        # test-train links (the clean-subset definition) and test-validation links get separate slots
        Slot("isic-test-linked", "est", (Ref(tr, "/duplicate_audit/test_train/n_linked_test_images"),), kind="count"),
        Slot("isic-test-linked-val", "est", (Ref(tr, "/duplicate_audit/test_validation/n_linked_test_images"),),
             kind="count"),
        # Claude main 173131Z D3: a declared text slot citing the released binding, no count; it prints the SHA-256 of
        # the released validation-pass record (the 155209Z release entry for VALIDATION_PASS_COMPLETED.json)
        Slot("isic-fold-admission", "file_sha", (Ref(src(seed, "artifacts/sealing/VALIDATION_PASS_COMPLETED.json"), ""),),
             reason="Claude main 173131Z D3: the freeze receipt listing the per-fit admission records is bound by "
                    "SHA-256 in the released validation-pass record"),
        # Claude main 173131Z D2: "none, by design" (class (c), declared); no producer
        Slot("isic-qc-exclusions", "declared", text="none",
             reason="Claude main 173131Z D2: No image was excluded: the cache step stops on any failing record and "
                    "drops none, and the label-free duplicate audit removes nothing."),
    ]
    return out
