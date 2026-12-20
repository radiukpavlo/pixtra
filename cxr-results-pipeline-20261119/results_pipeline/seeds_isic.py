"""ISIC seeds 1-3: per-seed sensitivity estimates and their range (PI FINAL 20261119-1642 B; integrator 233940Z).

Class SENSITIVITY only. The primary slots (``slots_isic``) stay seed 1 alone; nothing here pools seeds, selects a
seed or tests across seeds. Every number is fetched by pointer from the single ISIC release (the seed-1 test opening),
which carries seeds 2-3 inside it (ISIC lane d32998dd):

* training side (cross-fitted on train): seed 1 ``results/train_analysis/<cell>.json`` / ``factorial.json``; seeds 2-3
  ``results/seed_sensitivity/seed<n>/<cell>.json`` / ``factorial.json``, a cell only when the seed receipt
  ``SEED_SENSITIVITY_RECEIPT.json`` says ``estimated`` (analyze_seeds.py:96-106,150-205);
* validation side (the single validation opening): seed 1 ``VALIDATION_PASS_RESULTS.json`` ``/cells/<cell>``; seeds 2-3
  ``SENSITIVITY_SEEDS_RESULTS.json`` ``/seeds/seed<n>/cells/<cell>`` (validation_pass.py:428-460);
* test side (the single test opening, full split): seed 1 ``TEST_RESULTS.json``; seeds 2-3
  ``TEST_SENSITIVITY_SEEDS.json`` ``/results/full_split/seeds/seed<n>/cells/<cell>`` (test_opening.py:299-383).

A seed 2-3 cell whose producer status is not ``evaluated`` / ``estimated`` (``not_run``, ``not_run_declared``,
``evaluation_failed``, ``partial``, ...) gets a marked status word, never a number. A range runs over the seeds with a
value and names every other seed in a note, e.g. ``0.800 to 0.812 (seed 3: not run)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import fmt as F
from .common import BACKBONES, CELLS, GRID_CELLS, PRIMARY_CELL
from .ledger import MISSING, NE, NOT_RUN, OK, SOURCE_NEEDED, Ledger, Ref, Resolved, Slot

SEEDS = (1, 2, 3)
REL = "isic1:"                                   # the single ISIC release is the seed-1 test opening
TRAIN1, FAC1 = REL + "results/train_analysis/{u}.json", REL + "results/train_analysis/factorial.json"
TRAIN_S = REL + "results/seed_sensitivity/seed{n}/{u}.json"
FAC_S = REL + "results/seed_sensitivity/seed{n}/factorial.json"
SEED_RECEIPT = REL + "results/seed_sensitivity/SEED_SENSITIVITY_RECEIPT.json"
VAL1, VAL_S = REL + "results/validation_pass/VALIDATION_PASS_RESULTS.json", \
    REL + "results/validation_pass/SENSITIVITY_SEEDS_RESULTS.json"
TEST1, TEST_S = REL + "results/test_opening/TEST_RESULTS.json", REL + "results/test_opening/TEST_SENSITIVITY_SEEDS.json"
SPLIT = "full_split"                             # the primary test subset (the clean subset is not summarised here)

STATUS_WORDS = {"not_run": "not run", "not_run_declared": "declared not run",
                "evaluation_failed": "evaluation failed", "partial": "partial",
                "completed_after_the_validation_opening": "completed after the validation opening"}
_OK_STATUS = {"train": "estimated", "val": "evaluated", "test": "evaluated"}


def status_word(status: object) -> str:
    s = str(status)
    return STATUS_WORDS.get(s, re.sub(r"[^A-Za-z0-9 .-]", " ", s.replace("_", " ")).strip() or "not evaluated")


@dataclass(frozen=True)
class Quantity:
    qid: str
    label: str
    side: str                      # train | train_factorial | val | test
    rel: str                       # pointer inside the per-unit block; "{v}" = the D5 test variant
    kind: str = "prob"
    how: str = "est"               # est | len | count_true
    ne_rel: tuple[str, ...] = ()   # enclosing objects inside the block that may be written as NE
    units: tuple[str, ...] = CELLS  # cells, or backbones for train_factorial


QUANTITIES: tuple[Quantity, ...] = (
    Quantity("rho_oof", "rho_ISIC, out of fold", "train", "/rho_mae/aggregate/rho", "rho"),
    Quantity("mass_gradcam_oof", "Lesion mass share, Grad-CAM, out of fold", "train",
             "/localisation/gradcam/lesion/mass_share", "share"),
    Quantity("diffrho_oof", "Grid minus GAP, rho_ISIC, out of fold", "train_factorial", "/mae/delta", "delta",
             units=tuple(BACKBONES.values())),
    Quantity("val_nrules", "Rules in the full-train rulebook", "val", "/rulebook/rules", "count", "len"),
    # Manuscript_2 163753Z: label only; the slot still counts every qualifying rule, the default rule included
    Quantity("val_qualified", "Qualified rules on validation, default rule included", "val",
             "/validation_agreement/full_split/*/meets_tier_thresholds_descriptively", "count", "count_true"),
    Quantity("test_auroc_mel", "AUROC, melanoma, test", "test", "/classification/{v}/Y_melanoma/auroc",
             ne_rel=("/classification/{v}",)),
    Quantity("test_auroc_sk", "AUROC, SK, test", "test", "/classification/{v}/Y_seborrheic_keratosis/auroc",
             ne_rel=("/classification/{v}",)),
    Quantity("test_brier_mel", "Brier, melanoma, test", "test", "/classification/{v}/Y_melanoma/brier", "calib",
             ne_rel=("/classification/{v}",)),
    Quantity("test_ece_mel", "ECE, melanoma, test", "test", "/classification/{v}/Y_melanoma/ece_equal_mass", "calib",
             ne_rel=("/classification/{v}",)),
    Quantity("test_mass_gradcam", "Lesion mass share, Grad-CAM, test", "test",
             "/localisation/gradcam/lesion/mass_share", "share", ne_rel=("/localisation/gradcam",)),
    Quantity("test_mass_exact", "Lesion mass share, exact grid, test", "test", "/localisation/grid/lesion/mass_share",
             "share", ne_rel=("/localisation/grid",), units=GRID_CELLS),
    Quantity("test_rb_fidelity", "Rule fidelity, full-train rulebook, test", "test", "/rules/routes/fidelity", "share",
             ne_rel=("/rules/routes",)),
    Quantity("test_rb_qualcov", "Qualified coverage, full-train rulebook, test", "test",
             "/rules/routes/qualified_coverage", "share", ne_rel=("/rules/routes",)),
)
BY_ID = {q.qid: q for q in QUANTITIES}
_SHORT = {bb: short for short, bb in BACKBONES.items()}

# The seed 1-3 range slots (sensitivity class; marked seeds), adopted unchanged by Manuscript_2
# (requests/20261120-000500Z, section 1; r29 NEW_SLOTS; integrator 000440Z): manuscript_slots.ADOPTED_SEED_SLOTS.
SLOTS: tuple[tuple[str, str, str], ...] = (
    *((f"isic-seeds-rho-oof-{c}", "rho_oof", c) for c in CELLS),
    *((f"isic-seeds-diffrho-oof-{_SHORT[bb]}", "diffrho_oof", bb) for bb in BACKBONES.values()),
    *((f"isic-seeds-test-auroc-mel-{c}", "test_auroc_mel", c) for c in CELLS),
    (f"isic-seeds-test-ece-mel-{PRIMARY_CELL}", "test_ece_mel", PRIMARY_CELL),
    (f"isic-seeds-mass-lesion-gradcam-test-{PRIMARY_CELL}", "test_mass_gradcam", PRIMARY_CELL),
    (f"isic-seeds-mass-lesion-exact-test-{PRIMARY_CELL}", "test_mass_exact", PRIMARY_CELL),
    (f"isic-seeds-test-rb-fidelity-{PRIMARY_CELL}", "test_rb_fidelity", PRIMARY_CELL),
    (f"isic-seeds-test-rb-qualcov-{PRIMARY_CELL}", "test_rb_qualcov", PRIMARY_CELL),
    (f"isic-seeds-val-qualified-rules-{PRIMARY_CELL}", "val_qualified", PRIMARY_CELL),
)
SLOT_KEYS = tuple(k for k, _, _ in SLOTS)


def _place(q: Quantity, seed: int, unit: str, variant: str | None) -> tuple[str, str, tuple[Ref, ...], Ref | None]:
    """(source id, block pointer, NE refs, status ref) of one seed and unit."""
    v = variant or ""
    if q.side == "train":
        if seed == 1:
            return TRAIN1.format(u=unit), "", (), None
        return TRAIN_S.format(n=seed, u=unit), "", (), Ref(SEED_RECEIPT, f"/seeds/seed{seed}/cells/{unit}/status")
    if q.side == "train_factorial":
        base = f"/contrasts/{unit}"
        if seed == 1:
            return FAC1, base, (), None
        return FAC_S.format(n=seed), base, (), Ref(SEED_RECEIPT, f"/seeds/seed{seed}/factorial_backbones")
    if q.side == "val":
        if seed == 1:
            return VAL1, f"/cells/{unit}", (), None
        b = f"/seeds/seed{seed}/cells/{unit}"
        return VAL_S, b, (), Ref(VAL_S, f"{b}/status")
    if seed == 1:
        b = f"/results/{SPLIT}/cells/{unit}"
        src = TEST1
        st = None
    else:
        b = f"/results/{SPLIT}/seeds/seed{seed}/cells/{unit}"
        src = TEST_S
        st = Ref(TEST_S, f"{b}/status")
    nes = (Ref(src, f"/results/{SPLIT}"), Ref(src, b), *(Ref(src, b + r.format(v=v)) for r in q.ne_rel))
    return src, b, nes, st


def per_seed(led: Ledger, q: Quantity, seed: int, unit: str, variant: str | None, asset: str,
             place: str) -> Resolved:
    """One seed's value of one quantity and unit: a number, NE, a marked producer status, or MISSING."""
    key = f"{asset}:{place}"
    if "{v}" in q.rel and variant is None:
        return led.resolve(Slot(key, "source_needed", reason="D5 variant not cited"), asset, place)
    src, base, nes, st = _place(q, seed, unit, variant)
    if st is not None:
        found, val, why = led.lookup(st)
        if not found:
            led.record_text(asset, place, st.src, st.ptr, None, "MISSING", how="seed_status", status=MISSING)
            return Resolved(key, MISSING, None, why)
        if q.side == "train_factorial" and not isinstance(val, list):
            raise ValueError("factorial_backbones must be a list")
        ok = (unit in val) if q.side == "train_factorial" else (val == _OK_STATUS[q.side])
        if not ok:
            word = "not estimated" if q.side == "train_factorial" else status_word(val)
            led.record_text(asset, place, st.src, st.ptr, val, word, how="seed_status", status=NOT_RUN)
            return Resolved(key, NOT_RUN, word, f"producer status {val!r}")
    ptr = base + q.rel.format(v=variant or "")
    return led.resolve(Slot(key, q.how, (Ref(src, ptr),), kind=q.kind, ne_at=nes), asset, place)


def seed_range(led: Ledger, per: list[tuple[int, Resolved]], kind: str, key: str, asset: str) -> Resolved:
    """The seed 1-3 range over the seeds with a value (no pooling, no selection); every other seed in a note."""
    f = led.fmt
    if any(r.status == SOURCE_NEEDED for _, r in per):
        return Resolved(key, SOURCE_NEEDED, f["source_needed"], "D5 variant not cited")
    if any(r.status == MISSING for _, r in per):
        miss = [s for s, r in per if r.status == MISSING]
        return Resolved(key, MISSING, None, f"seed(s) {miss} have no released source")
    vals = [r.point for _, r in per if r.status == OK and r.point is not None]
    notes = [f"seed {s}: {r.text if r.status == NOT_RUN else f['ne']}" for s, r in per if r.status != OK]
    text = F.value_range(min(vals), max(vals), kind, f) if vals else f["ne"]
    if notes:
        text = f["seed_marked"].format(text=text, notes="; ".join(notes))
    status = OK if vals else (NOT_RUN if all(r.status == NOT_RUN for _, r in per if r.status != OK) else NE)
    led.record_text(asset, f"{key}/range", None, None, vals, text, how="seed_range", status=status)
    return Resolved(key, status, text, "; ".join(notes), [], None, min(vals) if vals else None,
                    max(vals) if vals else None)


def resolve_quantity(led: Ledger, q: Quantity, unit: str, variant: str | None, asset: str,
                     key: str) -> tuple[list[tuple[int, Resolved]], Resolved]:
    per = [(s, per_seed(led, q, s, unit, variant, asset, f"{key}/seed{s}")) for s in SEEDS]
    return per, seed_range(led, per, q.kind, key, asset)


def seed_slots(led: Ledger, variant: str | None) -> dict[str, Resolved]:
    return {key: resolve_quantity(led, BY_ID[qid], unit, variant, "results_values.tex", key)[1]
            for key, qid, unit in SLOTS}
