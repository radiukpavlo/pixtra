"""Freeze inventories and frozen-artifact verification (Codex review of 8eb71c6, findings 1 and 2).

``FROZEN_RULES.json`` and ``FROZEN.json`` hash a *planned* inventory derived from the study scope, never whatever
files a glob happens to find, and every consumer verifies the frozen files it reads.

* **Scope** (:func:`planned_scope`). A real run: the cells of ``configs/v4/rules.yaml`` ``scope`` (core and reference
  core head); seed 17 for every cell plus the stability seeds (``substrate.stability_seeds``) for the factorial core
  cells (SPEC §11.7 stability rebuilds: core head only, never certified); the heads of the frozen D14 list
  ``configs/base_model/heads.frozen.yaml`` (refused while that file does not exist, or when the contract's
  ``head_order`` differs from it); per cell and seed the in-scope heads (``fitting.heads_in_scope``) and companions
  (``fitting.companions_in_scope``); ETM for every factorial core cell. A synthetic run: the cells and seeds of
  ``SYNTHETIC_RUN.json`` and the contract's ``head_order``.
* **FROZEN_RULES** (:func:`freeze_rules`). Per cell and seed: the full and five cross-fitted transitions, the five
  encoder-conditional mapper transitions ``t_f`` (§11.4), the S12 receipt ``transition_fit.json`` (with one §9.5
  calibrator per Boolean target and a complete decoder spec per target) and every reconstruction it lists, the S13
  receipt ``semantic_gate.json`` and
  ``thresholds.json`` (every fit and in-scope head), and the decision inputs (:func:`decision_input_items`). Per head
  and companion: ``cut_points.json``, ``rulebook.json``
  (parsed, so it ends with its default rule), ``candidate_pool.json``, ``discovery.json`` (whose recorded hashes of
  the rulebook files and of the thresholds, S12 and S13 receipts must match the files) and, for a primary rulebook,
  ``baselines.json``. Thresholds are bound here, before ``validation_gate`` opens (finding 2); the frozen marker
  schema (``provenance/gating.py``, under the S05b freeze) has no threshold field, so they sit in its ``cut_points``
  map with the attribute cut-points (implementation reading).
* **FROZEN** (:func:`freeze_bundle`). Every FROZEN_RULES entry re-verified; ``thresholds.json`` per cell and seed
  (unchanged since FROZEN_RULES); per seed-17 cell, head and companion the certified ``rulebook.json`` (as many
  rules as the frozen discovery rulebook, each with a tier) and its S16 receipt ``certification.json`` (whose recorded
  inputs must equal the FROZEN_RULES hashes, and whose §11.8 semantic-support diagnostic passes the named checks 1-4
  of :func:`_check_semantic_support` and the independent gated recomputation :func:`_recompute_semantic_support`,
  C23 P5) and, for a primary rulebook, the certified baselines; ``discovery.json``
  again (cross-validated certification); ``etm.json`` and ``operators.npz`` per ETM cell; per §9.4(d) comparator unit
  the comparator receipt and the frozen full-train mapper with its receipt (:func:`nonlinear_comparator_items`; PI
  decisions Q17 and Q18: the four seed-17 factorial units in a real run); the MIMIC crosswalk snapshot in the
  ``other`` map (kit K46, integrator Q-XW-14; :mod:`cxr_audit.stageio.mimic_crosswalk`): the mode's snapshot (real
  ``mimic/MIMIC_CROSSWALK.json``, synthetic ``mimic/SYNTHETIC_CROSSWALK.json``) whenever the run root holds one,
  checked in full; a real one is mandatory once the reviewed table activates the crosswalk or once the reviewed
  approval table holds an entry while MIMIC is in the bundle's expected scope, even when the current configuration is
  not the approved one (a bundle whose own scope record defers MIMIC binds that record instead), and before any
  approval entry its absence never refuses the bundle; a snapshot at the other mode's location refuses.
* Each marker also binds its inventory file (``freeze/rules_inventory.json``, ``freeze/bundle_inventory.json``: the
  scope and every bound path), and a freeze refuses the whole set when any required item is missing or wrong.
* **Omission** (Codex review of c37f994, finding 1). A scientifically inestimable result is typed *inside* its
  mandatory artifact (an ``NE`` status with its reason and evidence, such as an S15 selection without gamma), so the
  artifact and its evidence are always present. An artifact may be replaced by an NE receipt ``<artifact>.NE.json``
  only where its :class:`Item` opts in (no FROZEN_RULES or FROZEN item does) **and** the receipt names an applicable
  approved exception of the typed registry ``protocol/approved_exceptions.yaml`` (absent: none is approved): status
  ``APPROVED``, scope patterns matching the artifact, the receipt's status among its statuses, and one dated,
  non-pending, non-editorial row of ``protocol/amendments.md`` behind it. The receipt binds actual producer or access
  evidence (run-root files with their hashes). A reason that describes missing implementation never qualifies, and
  approval is never inferred from text.
* **Comparator closure exclusion** (PI FINAL 20261111-2027 item 1, Q9 = b). In a real run a PI comparator unit
  without a cross-fit may be bound ``NOT_OBTAINED`` instead of its three comparator files, through its record
  ``crossfit/<cell>/seed<seed>/nonlinear_comparator.NOT_OBTAINED.json`` (:func:`write_comparator_exclusion`). It
  applies only when all of the following hold:
  - the record names an ``APPROVED`` entry of kind ``comparator_closure_exclusion`` in
    ``protocol/approved_exceptions.yaml``, and that entry lists the unit explicitly by cell and seed (the reviewed
    binding; no comparator Item opts into the NE route);
  - the entry's amendment quote identifies exactly one dated, entered, non-pending row (:func:`_effective_row`),
    whose current text the record binds by SHA-256 and which names the cell and ``seed <n>``;
  - the record binds the unit's unchanged S12 full-train-only receipt, which types the cross-fit items
    ``NOT_OBTAINED``;
  - no joint S12 receipt, ``fold<k>`` or ``mapper_fold<k>`` transition or comparator file of the unit exists.
  The writer publishes exclusively (a unique temporary file hard-linked to the name), so it never replaces a record.
  The record is bound in the ``other`` map, so ``FROZEN.json`` names it beside the bound files. Any other missing,
  extra or wrong comparator file still refuses, as does a record in a synthetic run or outside the planned units.
* **Certification** (finding 2): a certified rulebook or baseline set equals its frozen discovery counterpart except
  for the per-rule (per-leaf) ``certification`` records, whose tiers are recomputed from their counts.
* **Stability** (finding 6; Codex review of 435d1c6, finding 2): every FROZEN_RULES, synthetic or real, binds the
  §11.7 seed-stability comparison of every cell with stability seeds and the 200-replicate downstream refit bootstrap
  of the primary core rulebook (:mod:`cxr_audit.stageio.stability`); a missing one refuses the freeze. The seed
  comparison must equal its recomputation from the bound rulebooks (types, ranges and hashes are checked first). The
  bootstrap must be of the frozen rulebook with 200 replicates, the frozen seed, unchanged input hashes and
  fingerprint, exactly one entry per replicate, statistics equal to their recomputation from the stored replicate
  rules, and one replicate (chosen by the fingerprint) that refits to its stored rules. The 100-replicate reduction
  is refused.
* :func:`frozen` is the consumer check: the file is bound by the marker and its hash is unchanged.
* **Decision inputs** (PI FINAL 1500, route (b) of the integrator's clause-4 ruling c48cd7aa). A frozen decision is a
  logit at a frozen calibration and threshold, so FROZEN_RULES binds the three files each decision reads, the ``A``
  table, its logits companion and the JSON sidecar (``extract.latents``): for each cell and seed, the five cross-fitted
  ``train`` tables (the out-of-fold decisions), the full-train ``train`` table (the fit rows of the S17 decision-span
  audit, PI FINAL 1639; G1-a: at every planned seed, as S12 reads it) and all six fits of every planned partition whose
  full table is present (the S16 and S17 decisions, the decision-span evaluation rows, the S17 mapper inputs and S12's
  ensemble reconstructions; G1-a: derived from configuration and presence behind fresh latents gates, never from the S12
  receipt). Absent partitions are not required, so no partition is required before its existing boundary, and hashing
  reads no outcome. At freeze time each table must load with its companion and sidecar consistent, name its cell and
  partition, hold unique sample ids, carry exactly the fit id its authenticated slot resolves to (the marker-bound
  selected S06 fit for a factorial cell's selection-seed full slot, otherwise its S07 or S08 id; never any other frozen
  fit) with the checkpoint ``FROZEN_ENCODERS.json`` records for that fit, and store its logits in exactly the verified
  frozen head order. :func:`frozen_latent_table` is the consumer: every file bound and unchanged before any is parsed,
  then the same identity checks. A logits companion rewritten together with its sidecar is therefore refused even when
  ``A`` and every reconstruction are unchanged, which no reproduction check can detect. Hashing and parsing are
  sequential reopens under an unchanged-file assumption, not an atomic snapshot.
* **Producer read history** (R2, PI FINAL 1416). Every S14 read of a latent table that feeds a frozen value is recorded
  where it is consumed (:func:`producer_read`, :func:`producer_record`): ``thresholds.json`` records its six
  ``validation_select`` reads, each ``discovery.json`` its head's five out-of-fold ``train`` reads and the refit
  bootstrap its eleven ``train`` reads of six distinct tables (each fold table twice, :data:`REFIT_READS`), each with
  the L1 reader receipt's ``A`` and logits digests and identity and the producer's own sidecar digest.
  ``thresholds.json`` also records the Y read beside each of its six latent reads (:func:`producer_label_read`): the
  existing C23 Y reader receipt, envelope-checked at the read, and the selected rows' identity. FROZEN_RULES also
  binds the six ``validation_select`` tables (:func:`threshold_input_items`), so the fold ``validation_select``
  triples are in the inventory, and after the inventory resolves it compares every recorded read with it
  (:func:`producer_history_problems`), refusing with the typed codes of :data:`PRODUCER_REFUSALS`
  (:class:`ProducerReceiptError`) before anything is written; each recorded Y read must carry the Y envelope, select
  exactly the rows of its fit's latent read, name one source across the six reads and match the current validated
  manifest: the whole validated manifest object's digest and its Y/B entries (:data:`PRODUCER_LABEL_REFUSALS`; a new
  metadata read of the whole manifest, once per freeze, whose expected refusal is the typed
  ``PRODUCER_LABEL_MANIFEST_REFUSED``). A file rewritten after its producer read it is therefore
  refused even when the file at freeze time is self-consistent. The history is the producer's record of its reads
  under the same separate-reads assumption, not an atomic snapshot or an authentication.
* **S12 read history** (G1-a, integrator allocation 1939). S12 records its own reads in ``transition_fit.json``
  (:data:`S12_PRODUCER`: the six ``train`` fits, then the six fits of each planned partition whose full table is
  present, :func:`s12_expected_reads`). The planned set comes from configuration only
  (:func:`planned_latent_partitions`); presence detects a table and never grants a read (:func:`latent_present`).
  Every probe or read of a planned partition takes a fresh existing latents gate (:func:`latents_gate`), with no
  permission memo, at each boundary: item-list construction (once per unit, passed to the decision inputs and the
  cohort list; a refusal propagates out of :func:`freeze_rules` before :func:`resolve`), the S12 item check and each
  decision-input item check (flattened into :func:`resolve`'s one refusal) and the history step
  (:func:`s12_history_problems`; propagates unchanged). The S12 receipt's ``reconstructed_partitions`` must equal the
  re-derived set, so a receipt cannot declare a read away, and a present unplanned full table is reported
  (``PRODUCER_PARTITION_UNPLANNED``), never bound. Every A item and each companion's separate inventory digest
  take a fresh item gate, including the ``validation_select`` threshold-only items of :func:`threshold_input_items`.
* **S16 decision identities** (D3/D4). S16 persists in each ``certification.json`` the decision and calibration
  identities it certified with (``s16_decisions``: the calibration source bound to its producer read and each pooled
  partition's decision identity; for a label book the named inapplicable decisions and its genuine Y receipt). At
  Freeze 3 a deep check beside the semantic-support recomputation, behind the same S16 hold and certification gates
  and with the same per-cell cache, re-derives them from the FROZEN_RULES parents and refuses any difference
  (:data:`S16_DECISION_REFUSALS`) before ``FROZEN.json`` is written. The record carries private row and file digests
  under ``rules/**/certified/`` and must stay private; the manuscript's current public-path predicate is not a privacy
  guard, so the G1 guard must be integrated before, or with, this record.
* **Mode** (stream-2 review of 435d1c6, finding 1; Codex finding 4). A synthetic freeze records itself in the marker:
  ``FROZEN_RULES.json`` binds the verified ``SYNTHETIC_RUN.json`` in its ``rulebooks`` map and ``FROZEN.json`` in its
  ``other`` map, beside the inventory's ``synthetic: true``. :func:`require_freeze_mode`, run by every stage context,
  refuses a marker whose recorded mode differs from the context's, or whose inventory disagrees with it, so a
  synthetic freeze never opens ``validation_gate`` or any later partition for a real run (the lock-bound
  ``provenance/gating.py`` cannot change during the S05b freeze, so the refusal lives here).
* **Outcome (ii): the non-rule pre-freeze record** (PI FINAL 20261111-1544 item 1(b); schema R13 ``ad5f68cd``,
  ``docs/protocols/NONRULE_PREFREEZE_RECORD_SCHEMA_DRAFT.md``; INC-1 = O1 and O5). ``NONRULE_PREFREEZE.json`` takes
  the place of ``FROZEN_RULES.json`` in the chain ``PROTOCOL_TAG -> FROZEN_ENCODERS -> NONRULE_PREFREEZE -> FROZEN``
  (:class:`NonrulePrefreezeMarker`, :func:`read_chain_marker`, :func:`require_outcome_partition_access`; ``gating.py``
  is untouched, integrator ruling 20261111-224400Z reading 1). :func:`freeze_nonrule` derives and writes the record
  and ``freeze/nonrule_inventory.json`` (sections 3-6); :func:`check_nonrule_record` is the reader of section 7 for the
  rules on the record side (R1-R12, R14, R16, R17, R19-R24; R8b, R13's comparison, R15's read admission and R18 are
  the S15 gate's, INC-2). :func:`recorded_mode`, :func:`require_freeze_mode` and :func:`bound_sha` cover the new
  marker; with no ``NONRULE_PREFREEZE.json`` in the run root every outcome-(i) path is as at main.
"""

from __future__ import annotations

import fnmatch
import math
import os
import re
import stat
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

from cxr_audit.provenance import gating
from cxr_audit.stageio.common import CORE_HEAD, PRIMARY_SEED
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import FOLDS, read_json, write_json

FITS = ("full", *(f"fold{k}" for k in FOLDS))
NE_SUFFIX = ".NE.json"
NE_STATUSES = ("NE", "BLOCKED_DATA_ACCESS")
HEADS_FROZEN = "configs/base_model/heads.frozen.yaml"
AMENDMENTS = "protocol/amendments.md"
APPROVED_EXCEPTIONS = "protocol/approved_exceptions.yaml"
MISSING_IMPLEMENTATION = re.compile(r"implement|not yet written|no producer|todo|stub|placeholder|pending", re.IGNORECASE)
REFIT_REPLICATES = 200                              # SPEC §11.7; the 100-replicate reduction needs a recorded decision
RULES_INVENTORY = "freeze/rules_inventory.json"
BUNDLE_INVENTORY = "freeze/bundle_inventory.json"
MAPPER_COHORTS = ("train_mapper_full", *(f"train_mapper_fold{k}" for k in FOLDS))   # §11.4 transition mappers
MAPPER_FITS = tuple(f"mapper_fold{k}" for k in FOLDS)        # the five encoder-conditional t_f (§11.4 at inference)
OBJECT_STABILITY = "object_stability.parquet"
RULES_GROUPS = ("transitions", "cut_points", "rulebooks")
BUNDLE_GROUPS = ("thresholds", "certification", "other")
# The comparator-closure exclusion (PI FINAL 20261111-2027 item 1; :func:`nonlinear_comparator_items`).
NOT_OBTAINED = "NOT_OBTAINED"
COMPARATOR_EXCLUSION = "nonlinear_comparator.NOT_OBTAINED.json"      # beside the unit's comparator files
COMPARATOR_EXCLUSION_SCHEMA = "cxr_audit.comparator_closure_exclusion/1"   # PROPOSED with this record
COMPARATOR_EXCLUSION_KEYS = ("schema", "cell", "seed", "status", "exception", "amendment", "amendment_row_sha256",
                             "evidence")
COMPARATOR_EXCLUSION_KIND = "comparator_closure_exclusion"             # its entry in APPROVED_EXCEPTIONS
COMPARATOR_EXCLUSION_ENTRY_KEYS = ("id", "kind", "status", "statuses", "amendment", "units")
# The S12 full-train-only receipt (Stream 3 commit 8552e60c: stageio.fitting.FULL_TRAIN_ONLY_RECEIPT, its s12_path
# and its not_obtained items); one constant each once both are merged.
S12_FULL_TRAIN_ONLY_RECEIPT = "transition_fit_full_train_only.json"
S12_FULL_TRAIN_ONLY_PATH = "full_train_only"
S12_CROSSFIT_NOT_OBTAINED = ("crossfit_transitions", "mapper_transitions")


class FreezeError(ContractError):
    """A freeze inventory is incomplete or wrong, or a frozen artifact is unbound or changed."""


@dataclass(frozen=True)
class Scope:
    source: str
    seeds: Mapping[str, tuple[int, ...]]            # cell -> seeds
    heads: tuple[str, ...]                          # the contract's head order
    etm_cells: tuple[str, ...]

    def units(self) -> Iterator[tuple[str, int, str, str | None]]:
        """(cell, seed, head, companion kind or None) of every planned rulebook."""

        from cxr_audit.stageio.fitting import companions_in_scope, heads_in_scope

        for cell, seeds in self.seeds.items():
            for seed in seeds:
                for head in heads_in_scope(cell, seed, self.heads):
                    yield cell, seed, head, None
                    for kind in companions_in_scope(cell, seed, head):
                        yield cell, seed, head, kind

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "seeds": {c: list(s) for c, s in self.seeds.items()},
                "heads": list(self.heads), "etm_cells": list(self.etm_cells),
                "rulebooks": [{"cell": c, "seed": s, "head": h, "rulebook": k or "primary"}
                              for c, s, h, k in self.units()]}


@dataclass(frozen=True)
class Item:
    rel: str                                        # run-root relative path
    group: str                                      # the marker map that binds it
    check: Callable[[Path], None] | None = None     # schema and identity check; raises on a problem
    ne_allowed: bool = False                        # True only where an approved exception may replace the artifact
    missing: str = ""                               # the refusal reason when the artifact is absent
    deep: Callable[[Path], None] | None = None      # a costly check run once every item has passed (a refit audit)


def planned_scope(ctx) -> Scope:
    from cxr_audit.stageio.fitting import head_definitions, manifest_heads
    from cxr_audit.stageio.synthetic import MARKER

    heads = tuple(manifest_heads(ctx))
    if ctx.synthetic:
        run = read_json(ctx.root / MARKER)
        cells = tuple(run["cells"])
        return Scope(MARKER, {c: tuple(int(s) for s in run["seeds"]) for c in cells}, heads, cells)
    from cxr_audit.config import load_v4, repo_root

    rules = load_v4("rules")
    scope = rules["scope"]
    core = tuple(scope["core_head"]["cells"])
    cells = core + tuple(c for c in scope["reference_core_head"]["cells"] if c not in core)
    if not (repo_root() / HEADS_FROZEN).is_file():
        raise FreezeError(f"{HEADS_FROZEN} does not exist: a real freeze needs the accepted frozen D14 head list")
    head_definitions(ctx)                          # head order, category provenance and exclusion mapping verified
    stability = tuple(int(s) for s in rules["substrate"]["stability_seeds"])
    seeds = {c: (PRIMARY_SEED, *stability) if c in core else (PRIMARY_SEED,) for c in cells}
    return Scope(f"configs/v4/rules.yaml + {HEADS_FROZEN}", seeds, heads, core)


# --- checks ---------------------------------------------------------------------------------------------------------

def _require(ok: bool, message: str) -> None:
    if not ok:
        raise FreezeError(message)


def _sha(path: Path) -> str:
    from cxr_audit.provenance.hashing import sha256_file

    return sha256_file(path)


def _identity(r: Mapping[str, Any], *, stage: str | None = None, **expected: Any) -> None:
    if stage is not None:
        _require(r.get("stage") == stage, f"producer stage is {r.get('stage')!r}, not {stage}")
    for key, value in expected.items():
        _require(r.get(key) == value, f"{key} is {r.get(key)!r}, not {value!r}")


def _check_transition(path: Path) -> None:
    from cxr_audit.stageio.common import load_transition

    load_transition(path)


def _check_s12(ctx, cell: str, seed: int) -> Callable[[Path], None]:
    def check(path: Path) -> None:
        r = read_json(path)
        _identity(r, stage="S12", cell=cell, seed=seed)
        files = {f: ctx.layout.transition(cell, seed, f).relative_to(ctx.root).as_posix() for f in FITS}
        _require(r.get("files") == files, "the receipt does not list the six transitions of this cell and seed")
        mappers = {f: ctx.layout.transition(cell, seed, f).relative_to(ctx.root).as_posix() for f in MAPPER_FITS}
        _require(r.get("mapper_files") == mappers, "the receipt does not list the five encoder-conditional mapper "
                                                   "transitions of this cell and seed (§11.4)")
        _check_decoders_s12(ctx, r)
        parts = s12_partitions(ctx, cell, seed, "freeze_s12_check")        # G1-a: re-derived, with fresh gates
        declared = r.get("reconstructed_partitions")
        _require(isinstance(declared, Mapping) and sorted(declared) == sorted(parts),
                 f"the receipt reconstructs {sorted(declared) if isinstance(declared, Mapping) else declared!r}, not "
                 f"the planned partitions whose full table is present, {list(parts)} (a receipt cannot declare a "
                 "read away)")
    return check


def _check_decoders_s12(ctx, r: Mapping[str, Any]) -> None:
    """The S12 receipt records a calibrator for every Boolean target and a complete §9.5 decoder spec for every
    target it lists, each Boolean spec matching its calibrator and every other spec the one its registry domain fixes
    (``check_bound``)."""

    from cxr_audit.transition.decoders import check_bound, check_spec

    targets, cals, decs = r.get("targets") or [], r.get("calibrators"), r.get("decoders")
    _require(isinstance(cals, Mapping) and isinstance(decs, Mapping) and set(decs) == set(targets),
             "the receipt does not record a §9.5 decoder for every target")
    booleans = {t for t in targets if ctx.registry[t].kind == "bool"}
    _require(set(cals) == booleans, "the receipt does not record one §9.5 calibrator per Boolean target")
    for t in targets:
        try:
            check_spec(decs[t])
            check_bound(ctx.registry[t], decs[t])
        except ValueError as exc:
            raise FreezeError(f"S12 decoder of {t}: {exc}") from None
        if t in booleans:
            c, d = cals[t], decs[t]
            _require(d.get("rule") == "logistic" and d.get("calibrator_status") == c.get("status")
                     and d.get("a") == c.get("a") and d.get("b") == c.get("b"),
                     f"the S12 decoder of {t} differs from its calibrator")


def _check_stage(stage: str, cell: str, seed: int) -> Callable[[Path], None]:
    return lambda path: _identity(read_json(path), stage=stage, cell=cell, seed=seed)


def _check_thresholds(cell: str, seed: int, heads: Sequence[str]) -> Callable[[Path], None]:
    def check(path: Path) -> None:
        r = read_json(path)
        _identity(r, cell=cell, seed=seed)
        fits = r.get("fits") or {}
        _require(set(fits) == set(FITS), f"thresholds cover fits {sorted(fits)}, not {list(FITS)}")
        for fit in FITS:
            for head in heads:
                rec = fits[fit].get(head) or {}
                _require(all(isinstance(rec.get(k), (int, float)) and math.isfinite(rec[k])
                             for k in ("threshold", "temperature")), f"no finite threshold for {fit}/{head}")
    return check


def _check_cut_points(ctx, cell: str, seed: int, head: str, kind: str | None) -> Callable[[Path], None]:
    """The cut-points of one rulebook: every usable record carries a complete §9.5 decoder, bound to its source
    (Stream 3 internal review of the decoder group): a reconstructed rulebook's decoder is exactly its target's in the
    S12 receipt of this cell and seed, and a measured-B oracle's (``COMPANION_SPEC`` substrate ``measured``) is the
    identity. The
    typed slope-zero reason of every record, usable or not, is bound too: in a reconstructed rulebook a record carries
    ``CALIBRATOR_SLOPE_ZERO`` exactly when its target's S12 calibrator status is that, and a measured-B record never
    carries it."""

    def check(path: Path) -> None:
        from cxr_audit.stageio.fitting import COMPANION_SPEC, check_decoders
        from cxr_audit.transition.decoders import IDENTITY, SLOPE_ZERO

        r = read_json(path)
        _identity(r, cell=cell, seed=seed, head=head, rulebook=kind or "primary")
        _require(isinstance(r.get("attributes"), dict), "no attribute cut-points")
        usable = {n: a for n, a in r["attributes"].items() if a.get("predicates")}
        try:
            check_decoders(usable)
        except ContractError as exc:
            raise FreezeError(str(exc)) from None
        if kind is not None and COMPANION_SPEC[kind][1] == "measured":
            expected = {n: dict(IDENTITY) for n in usable}
            source = "the identity (measured-B oracle)"
            zero = dict.fromkeys(r["attributes"], False)
        else:
            s12 = receipts_of(ctx, cell, seed)[1]
            receipt = read_json(s12) if s12.is_file() else {}
            decoders, cals = receipt.get("decoders"), receipt.get("calibrators")
            _require(isinstance(decoders, Mapping), "the S12 receipt of this cell and seed records no §9.5 decoders")
            _require(isinstance(cals, Mapping), "the S12 receipt of this cell and seed records no §9.5 calibrators")
            expected = {n: decoders.get(n) for n in usable}
            source = "its target's decoder in the S12 receipt"
            zero = {n: isinstance(cals.get(n), Mapping) and cals[n].get("status") == SLOPE_ZERO
                    for n in r["attributes"]}
        for n, a in usable.items():
            _require(a["decoder"] == expected[n], f"cut-point decoder of {n} is not {source}")
        for n, a in r["attributes"].items():
            carried = isinstance(a, Mapping) and SLOPE_ZERO in (a.get("reasons") or ())
            _require(carried == zero[n], f"cut-point record of {n} {'carries' if carried else 'lacks'} the reason "
                                         f"{SLOPE_ZERO} against its source ({source}; S12 calibrator status "
                                         f"{SLOPE_ZERO}: {zero[n]})")
    return check


def _check_rulebook(head: str) -> Callable[[Path], None]:
    def check(path: Path) -> None:
        from cxr_audit.semtra.routes import rulebook_from_dict

        _require(rulebook_from_dict(read_json(path)).head == head, f"rulebook head differs from {head}")
    return check


def _check_discovery(ctx, kind: str | None, written: Sequence[Path], inputs: Sequence[Path]) -> Callable[[Path], None]:
    def check(path: Path) -> None:
        r = read_json(path)
        _identity(r, rulebook=kind or "primary")
        cv = r.get("cross_validated_certification") or {}
        _require(cv.get("status") == "OK" or (cv.get("status") == "NE" and cv.get("reason")),
                 "cross-validated certification is neither OK nor a reasoned NE")
        for key, paths, what in (("artifacts", written, "rulebook-file"), ("inputs", inputs, "threshold, S12 or S13")):
            current = {p.relative_to(ctx.root).as_posix(): _sha(p) for p in paths if p.is_file()}
            _require(r.get(key) == current, f"recorded {what} hashes differ from the files")
    return check


def _check_baselines(cell: str, seed: int, head: str) -> Callable[[Path], None]:
    def check(path: Path) -> None:
        from cxr_audit.semtra.baselines import NAMES

        r = read_json(path)
        _identity(r, cell=cell, seed=seed, head=head)
        _require(set(r.get("baselines") or {}) == set(NAMES), f"baselines are not {list(NAMES)}")
    return check


def _check_comparison(seed: str, c: Any) -> None:
    """Types and ranges of one seed's comparison (the recomputation then decides its values)."""

    _require(isinstance(c, Mapping), f"seed {seed}: the comparison is not a record")
    j = (c.get("jaccard_exact"), c.get("jaccard_relaxed"))
    ok = all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1 for v in j)
    _require((c.get("status") == "OK" and ok and j[0] <= j[1])
             or (c.get("status") == "NE" and j == (None, None) and bool(c.get("reason"))),
             f"seed {seed}: needs exact <= relaxed Jaccard in [0, 1], or a reasoned NE")
    n, levels = c.get("n_rules"), c.get("ladder_levels")
    _require(isinstance(n, int) and not isinstance(n, bool) and n >= 0,
             f"seed {seed}: the rule count is not a non-negative integer")
    _require(isinstance(levels, Mapping) and bool(levels)
             and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in levels.values())
             and sum(levels.values()) == n, f"seed {seed}: the ladder composition does not add up to the rule count")
    _require(isinstance(c.get("rulebook_sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", c["rulebook_sha256"])
             is not None, f"seed {seed}: the compared rulebook is not bound by its hash")


def _check_seed_stability(ctx, cell: str, seeds: Sequence[int]) -> Callable[[Path], None]:
    """§11.7 seed stability: the core rulebook of each stability seed against seed 17's, recomputed from the bound
    rulebooks (Codex review of 435d1c6, finding 2)."""

    def check(path: Path) -> None:
        from cxr_audit.stageio.stability import compare_seeds, normalized

        r = read_json(path)
        _identity(r, stage="S14", cell=cell, head=CORE_HEAD, reference_seed=PRIMARY_SEED)
        _require(r.get("analysis") == "seed_stability", "not a seed-stability record")
        comps = r.get("comparisons")
        _require(isinstance(comps, Mapping) and all(isinstance(k, str) and k.isdigit() for k in comps)
                 and sorted(int(k) for k in comps) == sorted(seeds),
                 f"seed stability compares {sorted(comps) if isinstance(comps, Mapping) else comps}, not "
                 f"{sorted(seeds)}")
        for seed, c in comps.items():
            _check_comparison(seed, c)
        expected = normalized(compare_seeds(ctx, cell, seeds))
        _require((r.get("reference") or {}).get("rulebook_sha256") == expected["reference"]["rulebook_sha256"],
                 "the seed-17 rulebook changed after the seed-stability comparison")
        for seed in comps:
            _require(comps[seed]["rulebook_sha256"] == expected["comparisons"][seed]["rulebook_sha256"],
                     f"seed {seed}: its rulebook changed after the seed-stability comparison")
        _require(r == expected, "the seed-stability record differs from its recomputation from the bound rulebooks")
    return check


def _check_refit_bootstrap(ctx, cell: str, *, audit: bool = False) -> Callable[[Path], None]:
    """§11.7 refit bootstrap of the primary core rulebook: 200 replicates (100 only as a recorded decision), checked by
    :func:`cxr_audit.stageio.stability.verify_refit_bootstrap`; ``audit`` refits its audit replicate again."""

    def check(path: Path) -> None:
        from cxr_audit.stageio.stability import (
            audit_refit_bootstrap,
            verify_refit_bootstrap,
        )

        if audit:
            audit_refit_bootstrap(ctx, path, cell, REFIT_REPLICATES)
        else:
            verify_refit_bootstrap(ctx, path, cell, REFIT_REPLICATES, audit=False)
    return check


def stability_items(ctx, scope: Scope) -> list[Item]:
    """The §11.7 stability outputs FROZEN_RULES binds (produced by :mod:`cxr_audit.stageio.stability`)."""

    from cxr_audit.stageio.fitting import rulebook_dirs
    from cxr_audit.stageio.stability import (
        REFIT_BOOTSTRAP,
        SEED_STABILITY,
        primary_cell,
    )

    items = []
    for cell, seeds in scope.seeds.items():
        if len(seeds) > 1 and CORE_HEAD in scope.heads:
            rdir = rulebook_dirs(ctx, cell, PRIMARY_SEED, CORE_HEAD)[0]
            items.append(Item(_rel(ctx, rdir / SEED_STABILITY), "rulebooks",
                              _check_seed_stability(ctx, cell, [s for s in seeds if s != PRIMARY_SEED]),
                              missing=f"the SPEC §11.7 seed-stability comparison has not been run (rule-discovery "
                                      f"--cell {cell} --seed-stability)"))
    primary = primary_cell()
    if primary in scope.seeds and CORE_HEAD in scope.heads:
        rdir = rulebook_dirs(ctx, primary, PRIMARY_SEED, CORE_HEAD)[0]
        items.append(Item(_rel(ctx, rdir / REFIT_BOOTSTRAP), "rulebooks", _check_refit_bootstrap(ctx, primary),
                          deep=_check_refit_bootstrap(ctx, primary, audit=True), missing=f"the SPEC §11.7 {REFIT_REPLICATES}-replicate refit bootstrap has not been run "
                                  "(rule-discovery --refit-bootstrap)"))
    return items


def _same_as(entries: Mapping[str, str], rel: str) -> Callable[[Path], None]:
    return lambda path: _require(entries.get(rel) == _sha(path), "changed since FROZEN_RULES.json")


def _amendment_rows() -> list[str]:
    from cxr_audit.config import repo_root

    path = repo_root() / AMENDMENTS
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return [line for line in lines if line.startswith("| 20")]


def _approved_exceptions() -> list[Any]:
    """The typed exception registry (a frozen protocol file; absent while no exception has been approved)."""

    import yaml

    from cxr_audit.config import repo_root

    path = repo_root() / APPROVED_EXCEPTIONS
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return list((data.get("exceptions") if isinstance(data, dict) else data) or [])


def _effective_row(quote: str) -> str:
    """The one dated amendment row that contains ``quote``; a pending, proposed or editorial row never authorizes."""

    rows = [row for row in _amendment_rows() if quote and quote in row]
    _require(len(rows) == 1, f"the exception's amendment must identify exactly one dated row of {AMENDMENTS}")
    cells = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    _require(len(cells) >= 4 and re.fullmatch(r"20\d\d-\d\d-\d\d", cells[0]) is not None,
             "the exception's amendment row is not a dated table row")
    _require(not re.search(r"pending|proposed|draft", cells[1], re.IGNORECASE)
             and not re.search(r"editorial|pending|proposed|question to the PI", cells[3], re.IGNORECASE),
             "the exception's amendment row is pending, proposed or editorial, so it authorizes nothing")
    return rows[0]


def _check_ne(ctx, path: Path, rel: str) -> dict[str, Any]:
    """An NE receipt that replaces ``rel``: an applicable approved exception plus bound producer or access evidence."""

    r = read_json(path)
    reason = str(r.get("reason") or "").strip()
    _require(r.get("artifact") == rel and r.get("status") in NE_STATUSES and reason,
             f"an NE receipt needs artifact {rel!r}, status in {list(NE_STATUSES)} and a reason")
    _require(not MISSING_IMPLEMENTATION.search(reason), "missing implementation is never an NE result")
    matches = [e for e in _approved_exceptions() if isinstance(e, Mapping) and e.get("id") == r.get("exception")]
    _require(len(matches) == 1, f"the NE receipt names no approved exception of {APPROVED_EXCEPTIONS}")
    exc = matches[0]
    _require(exc.get("status") == "APPROVED", f"exception {exc.get('id')!r} is not APPROVED")
    _require(any(isinstance(p, str) and fnmatch.fnmatchcase(rel, p) for p in exc.get("artifacts") or ()),
             f"exception {exc.get('id')!r} does not cover {rel}")
    _require(r["status"] in (exc.get("statuses") or ()), f"exception {exc.get('id')!r} does not allow {r['status']}")
    _effective_row(str(exc.get("amendment") or ""))
    evidence = r.get("evidence")
    _require(isinstance(evidence, Mapping) and evidence, "the NE receipt binds no producer or access evidence")
    for erel, sha in evidence.items():
        epath = ctx.root / erel
        _require(erel != rel and not erel.endswith(NE_SUFFIX) and epath.is_file() and _sha(epath) == sha,
                 f"NE evidence {erel} is missing or changed")
    return r


def resolve(ctx, items: Sequence[Item], marker: str, groups: Sequence[str]) -> tuple[dict, dict]:
    """(group -> {path: sha256}, NE receipts) of a complete inventory; refuses on any missing or wrong item."""

    bound: dict[str, dict[str, str]] = {g: {} for g in groups}
    receipts: dict[str, Any] = {}
    problems: list[str] = []
    for it in items:
        path = ctx.root / it.rel
        receipt = path.with_name(path.name + NE_SUFFIX)
        try:
            if path.is_file():
                if it.check is not None:
                    it.check(path)
                bound[it.group][it.rel] = _sha(path)
            elif receipt.is_file() and it.ne_allowed:
                receipts[it.rel] = _check_ne(ctx, receipt, it.rel)
                bound[it.group][receipt.relative_to(ctx.root).as_posix()] = _sha(receipt)
            else:
                problems.append(f"{it.rel}: {it.missing or 'missing (a mandatory artifact; no approved exception)'}")
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            problems.append(f"{it.rel}: {exc}")
    for it in items if not problems else ():         # costly audits only for an otherwise complete inventory
        try:
            if it.deep is not None and it.rel in bound[it.group]:
                it.deep(ctx.root / it.rel)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            problems.append(f"{it.rel}: {exc}")
    if problems:
        shown = "; ".join(problems[:10]) + (f"; and {len(problems) - 10} more" if len(problems) > 10 else "")
        raise FreezeError(f"{marker} refused: {len(problems)} required item(s) missing or wrong: {shown}")
    return bound, receipts


# --- inventories ----------------------------------------------------------------------------------------------------

def _rel(ctx, path: Path) -> str:
    return path.relative_to(ctx.root).as_posix()


def receipts_of(ctx, cell: str, seed: int) -> list[Path]:
    """The S14 inputs recorded in ``discovery.json``: thresholds, the S12 and the S13 receipts."""

    L = ctx.layout
    return [L.thresholds(cell, seed), L.transition(cell, seed, "full").parent.parent / "transition_fit.json",
            L.crossfit(cell, seed) / "semantic_gate.json"]


def rulebook_files(kind: str | None) -> tuple[str, ...]:
    return ("rulebook.json", "rulebook.md", "candidate_pool.json", *(() if kind else ("baselines.json",)))


def discovery_artifacts(rdir: Path, gdir: Path, kind: str | None) -> list[Path]:
    """The files whose hashes ``discovery.json`` records: the rulebook files, the cut-points and the per-object
    stability diagnostics (§11.4)."""

    return [*(rdir / n for n in rulebook_files(kind)), gdir / "cut_points.json", gdir / OBJECT_STABILITY]


def latent_files(ctx, cell: str, seed: int, fit: str, partition: str) -> tuple[Path, Path, Path]:
    """The ``A`` table, logits companion and JSON sidecar of one latent table (``extract.latents``)."""

    from cxr_audit.extract.latents import logits_path

    a = ctx.layout.latent(cell, seed, fit, partition)
    return a, logits_path(a), a.with_suffix(".json")


def _frozen_encoder(ctx, fit_id: str, checkpoint_sha256: str) -> None:
    from cxr_audit.extract.latents import require_frozen_checkpoint

    try:
        require_frozen_checkpoint(ctx.root, fit_id, checkpoint_sha256)
    except PermissionError as exc:
        raise FreezeError(str(exc)) from None


def _expected_slot(ctx, cell: str, seed: int, fit: str) -> str:
    """The fit id the authenticated slot record assigns to ``cell``, ``seed`` and ``fit``, resolved as
    ``stageio.inputs.load_checkpoint`` resolves it (F1 of the desk review of 0474b80): through the marker-bound S06
    selection (``selection.read_bound_selection``) for a factorial cell, so its selection-seed full slot is the
    selected S06 fit, and the S07 or S08 formula id for every other slot (``selection.resolve_slot``)."""

    from cxr_audit.stageio import selection

    bound = selection.read_bound_selection(ctx.root) if cell in selection.factorial_cells() else None
    return str(selection.resolve_slot(cell, seed, fit, slots=bound)["fit_id"])


def _expected_heads(ctx) -> tuple[str, ...]:
    """The verified frozen head order (``fitting.frozen_head_order``), in which every S11 table stores its logits:
    ``stageio.inputs.load_checkpoint`` refuses a fit trained in any other order (F2 of the desk review of 0474b80)."""

    from cxr_audit.stageio.fitting import frozen_head_order

    return tuple(frozen_head_order(ctx))


def _decision_identity(ctx, cell: str, seed: int, fit: str,
                       cache: dict[Any, Any] | None = None) -> dict[str, Any]:
    """The expected identity of one decision table: the slot's fit id (:func:`_expected_slot`) and the frozen head
    order (:func:`_expected_heads`), each resolved once per ``cache``."""

    cache = {} if cache is None else cache
    if "heads" not in cache:
        cache["heads"] = _expected_heads(ctx)
    if (cell, seed, fit) not in cache:
        cache[(cell, seed, fit)] = _expected_slot(ctx, cell, seed, fit)
    return {"fit_id": cache[(cell, seed, fit)], "heads": cache["heads"]}


def _latent_table(ctx, cell: str, seed: int, fit: str, partition: str, expected: Mapping[str, Any]):
    """One latent table, loaded and identified: companion and sidecar consistent (``read_latent_table``), its cell and
    partition, unique sample ids, exactly the ``expected`` slot's fit id with the checkpoint ``FROZEN_ENCODERS.json``
    records for it, and logits stored in exactly the ``expected`` frozen head order."""

    from cxr_audit.extract.latents import ExtractionCheckError, read_latent_table

    a = latent_files(ctx, cell, seed, fit, partition)[0]
    try:
        table = read_latent_table(a)
    except (ExtractionCheckError, KeyError, ValueError) as exc:
        raise FreezeError(f"{_rel(ctx, a)}: {exc}") from None
    return _identify_latent_table(ctx, a, table, cell, partition, expected)


def _identify_latent_table(ctx, a: Path, table, cell: str, partition: str, expected: Mapping[str, Any]):
    """The identity checks of :func:`_latent_table` on a table already read from ``a``."""

    _require(table.cell_id == cell and table.partition == partition,
             f"{_rel(ctx, a)} holds {table.cell_id}/{table.partition}, not {cell}/{partition}")
    _require(len(set(table.sample_ids)) == len(table.sample_ids), f"{_rel(ctx, a)} repeats a sample_id")
    _require(table.fit_id == expected["fit_id"],
             f"{_rel(ctx, a)} comes from fit {table.fit_id}, not {expected['fit_id']}, the fit of its slot")
    _frozen_encoder(ctx, expected["fit_id"], table.checkpoint_sha256)
    _require(tuple(table.heads) == tuple(expected["heads"]),
             f"{_rel(ctx, a)} stores the logits of heads {list(table.heads)}, not the frozen head order "
             f"{list(expected['heads'])}")
    return table


def _check_latent_item_gate(ctx, partition: str) -> Callable[[Path], None]:
    """Take the current latents gate before this companion item's separate digest read."""

    def check(path: Path) -> None:
        latents_gate(ctx, partition, "freeze_item")
    return check


def _check_decision_input(ctx, cell: str, seed: int, fit: str, partition: str,
                          cache: dict[Any, Any], *, gate: bool = False) -> Callable[[Path], None]:
    def check(path: Path) -> None:
        if gate:                                       # G1-a: a fresh latents gate before this table is parsed
            latents_gate(ctx, partition, "freeze_item")
        _latent_table(ctx, cell, seed, fit, partition, _decision_identity(ctx, cell, seed, fit, cache))
    return check


def decision_input_items(ctx, cell: str, seed: int, parts: Sequence[str]) -> list[Item]:
    """The decision inputs of one cell and seed (module docstring, *Decision inputs*): the five cross-fitted
    ``train`` tables, the full-train ``train`` table (G1-a: at every planned seed, as S12 reads it) and all six fits of
    every partition in ``parts`` (G1-a: the planned partitions whose full table is present, built once per unit by
    :func:`s12_partitions` at item-list construction, never read from the S12 receipt), each as its ``A`` table
    (checked behind a fresh latents gate), logits companion and sidecar, in a fixed order. The expected identities are
    resolved when the items are checked, never here."""

    tables = [*((f"fold{k}", "train") for k in FOLDS), ("full", "train")]
    tables += [(fit, part) for part in parts for fit in FITS]
    cache: dict[Any, Any] = {}
    items = []
    for fit, part in tables:
        a, logits, sidecar = latent_files(ctx, cell, seed, fit, part)
        why = f"the {fit} {part} decision input of {cell} seed {seed} (A, logits companion and sidecar) is missing"
        check = _check_decision_input(ctx, cell, seed, fit, part, cache, gate=True)
        access = _check_latent_item_gate(ctx, part)
        items += [Item(_rel(ctx, a), "transitions", check, missing=why),
                  Item(_rel(ctx, logits), "transitions", access, missing=why),
                  Item(_rel(ctx, sidecar), "transitions", access, missing=why)]
    return items


def frozen_latent_table(ctx, cell: str, seed: int, fit: str, partition: str, marker: str):
    """The latent table behind a frozen decision: its ``A`` table, logits companion and sidecar bound by ``marker`` and
    unchanged (checked before any is parsed), then loaded and identified against the same expected slot and head
    order as at freeze time (:func:`_latent_table`). The hashes and the parse are sequential reopens of the same paths
    under an unchanged-file assumption, not an atomic snapshot."""

    for path in latent_files(ctx, cell, seed, fit, partition):
        bound_sha(ctx, path, marker)
    return _latent_table(ctx, cell, seed, fit, partition, _decision_identity(ctx, cell, seed, fit))


FROZEN_LATENT_DIGEST_SOURCE = "marker_entry_returned_by_bound_sha"
FROZEN_LATENT_ATOMICITY = "BOUND_HASH_THEN_PARSE_THEN_RAW_HASH_SEPARATE_READS"


@dataclass(frozen=True)
class FrozenLatentBinding:
    """What :func:`frozen_latent_table_with_binding` checked about one frozen decision table, from values it already
    holds: the marker's digests of the ``A`` table, logits companion and sidecar exactly as :func:`bound_sha` returned
    them after comparing each with its file (``digest_source``), and the identity :func:`_latent_table` accepted (the
    fit id of the authenticated slot, the checkpoint ``FROZEN_ENCODERS.json`` records for it, the frozen head order).
    The marker hashes, the reader's parse and the reader's raw hashes are sequential reopens of the same paths
    (``atomicity``), not an atomic snapshot. A binding records these checks; it is not a capability or an independent
    authentication: an in-process caller could construct a self-consistent one."""

    marker: str
    cell: str
    seed: int
    fit: str
    partition: str
    a_file: str                                   # run-root-relative posix paths, as bound by the marker
    a_sha256: str
    logits_file: str
    logits_sha256: str
    sidecar_file: str
    sidecar_sha256: str
    digest_source: str
    fit_id: str
    checkpoint_sha256: str
    heads: tuple[str, ...]
    atomicity: str

    def to_dict(self) -> dict[str, Any]:
        """Owned plain JSON values (the heads as a list)."""

        out = {f: getattr(self, f) for f in self.__dataclass_fields__}
        out["heads"] = list(self.heads)
        return out


def frozen_latent_table_with_binding(ctx, cell: str, seed: int, fit: str, partition: str, marker: str):
    """:func:`frozen_latent_table` with its witness: the same three :func:`bound_sha` checks in the same file order,
    then the same single :func:`_latent_table` load against the same expected identity, with the same refusals. It
    returns the table and a :class:`FrozenLatentBinding` of the digests those checks returned and the identity they
    accepted; no file is read or hashed beyond what :func:`frozen_latent_table` reads and hashes. The ordinary
    consumer is unchanged. Since D3/D4 two callers use this port: S16 (``evaluation.certify_stage`` through
    ``_bound_decisions_with_record`` and ``_decisions_with_identity``) and the Freeze 3 re-derivation
    (:func:`_recompute_s16_decisions`, through the same helpers)."""

    files = latent_files(ctx, cell, seed, fit, partition)
    digests = [bound_sha(ctx, path, marker) for path in files]
    expected = _decision_identity(ctx, cell, seed, fit)
    table = _latent_table(ctx, cell, seed, fit, partition, expected)
    (a, a_sha), (logits, logits_sha), (sidecar, sidecar_sha) = zip(files, digests, strict=True)
    return table, FrozenLatentBinding(
        marker=marker, cell=cell, seed=seed, fit=fit, partition=partition, a_file=_rel(ctx, a), a_sha256=a_sha,
        logits_file=_rel(ctx, logits), logits_sha256=logits_sha, sidecar_file=_rel(ctx, sidecar),
        sidecar_sha256=sidecar_sha, digest_source=FROZEN_LATENT_DIGEST_SOURCE, fit_id=str(expected["fit_id"]),
        checkpoint_sha256=table.checkpoint_sha256, heads=tuple(expected["heads"]), atomicity=FROZEN_LATENT_ATOMICITY)


# --- producer read history (R2) -------------------------------------------------------------------------------------

PRODUCER_RECEIPTS_SCHEMA = "cxr_audit.producer_latent_receipts/1"
PRODUCER_READ_SCHEMA = "cxr_audit.producer_latent_read/1"
PRODUCER_SIDECAR_DIGEST = "sha256_file_raw_bytes_by_the_producer_after_the_reader"
PRODUCER_ATOMICITY = "READER_PARSE_THEN_READER_HASH_THEN_PRODUCER_SIDECAR_HASH_SEPARATE_READS"
PRODUCER_REFUSALS = (
    "PRODUCER_RECEIPT_MISSING",      # a producer read whose table carries no L1 reader receipt (refused at the read)
    "PRODUCER_RECEIPT_MISMATCH",     # the reader receipt disagrees with the read it is recorded for
    "PRODUCER_RECEIPTS_MISSING",     # a bound record (thresholds, discovery, refit bootstrap) records no history
    "PRODUCER_RECEIPTS_SCHEMA",      # the history or one read is not of this schema, producer or atomicity
    "PRODUCER_READ_SET_DIFFERS",     # the recorded (fit, partition) reads or their files are not the expected ones
    "PRODUCER_FILE_UNBOUND",         # a file the producer read is not bound by the FROZEN_RULES inventory
    "PRODUCER_DIGEST_DIFFERS",       # a producer digest differs from the inventory's digest of the same file
    "PRODUCER_IDENTITY_DIFFERS",     # the fit id, head order or checkpoint is not the slot's frozen one
    "PRODUCER_PARTITION_UNPLANNED",  # G1-a: a full latent table is present for a partition outside the planned set
)
THRESHOLD_READS = tuple((f, "validation_select") for f in FITS)        # fitting._thresholds
DECISION_READS = tuple((f"fold{k}", "train") for k in FOLDS)           # fitting.oof_decisions
REFIT_READS = (*DECISION_READS, *((f, "train") for f in FITS))         # stability.refit_inputs, in its read order
PRODUCER_LABEL_RECEIPTS_SCHEMA = "cxr_audit.producer_label_receipts/1"
PRODUCER_LABEL_READ_SCHEMA = "cxr_audit.producer_label_read/1"
PRODUCER_LABEL_ATOMICITY = "Y_READER_HASH_THEN_PARSE_SEPARATE_READS_ONE_PER_THRESHOLD_FIT"
PRODUCER_LABEL_REFUSALS = (
    "PRODUCER_LABEL_RECEIPT_MISSING",     # a threshold Y read whose table carries no Y reader receipt (at the read)
    "PRODUCER_LABEL_RECEIPT_MISMATCH",    # the Y receipt is not the Y envelope of this read (at the read or freeze)
    "PRODUCER_LABEL_RECEIPTS_MISSING",    # thresholds.json records no Y read history
    "PRODUCER_LABEL_RECEIPTS_SCHEMA",     # the Y history or one Y read is not of this schema, producer or atomicity
    "PRODUCER_LABEL_READ_SET_DIFFERS",    # the recorded Y reads are not one per fit of THRESHOLD_READS, in order
    "PRODUCER_LABEL_SELECTION_DIFFERS",   # a Y read did not select exactly the rows of its fit's latent read
    "PRODUCER_LABEL_SOURCE_DIFFERS",      # the six Y reads name different sources, or their Y/B entries or digest of
                                          # the whole validated manifest object differ from the current manifest's
    "PRODUCER_LABEL_MANIFEST_REFUSED",    # the current validated manifest could not be read for that comparison
)


class ProducerReceiptError(FreezeError):
    """A typed refusal of the producer read history (R2): ``problems`` holds ``(code, detail)`` pairs, each code one of
    :data:`PRODUCER_REFUSALS` or :data:`PRODUCER_LABEL_REFUSALS`, and ``codes`` their sorted distinct codes."""

    def __init__(self, problems: Sequence[tuple[str, str]], what: str = "the producer read history") -> None:
        self.problems = tuple(problems)
        self.codes = tuple(sorted({code for code, _ in self.problems}))
        shown = "; ".join(f"{c}: {m}" for c, m in self.problems[:10])
        more = f"; and {len(self.problems) - 10} more" if len(self.problems) > 10 else ""
        super().__init__(f"{what} refused: {shown}{more}")


def producer_read(ctx, cell: str, seed: int, fit: str, partition: str, table) -> dict[str, Any]:
    """One producer read (R2) of the latent table of ``cell``, ``seed``, ``fit`` and ``partition``, as recorded by the
    stage that consumed it: the ``A`` and logits digests and the identity are the L1 reader receipt's
    (``extract.latents.LatentReceipt``), checked first against the path the producer opened and the table it holds;
    the sidecar, which the reader parses but never hashes, is hashed here, after the reader (``atomicity``). It
    refuses a table without a receipt or with one that disagrees. A record of what the producer read, not a
    capability: the freeze compares it with the files it binds (:func:`producer_history_problems`)."""

    from cxr_audit.extract.latents import LATENT_RECEIPT_SCHEMA, LatentReceipt
    from cxr_audit.provenance.hashing import hash_ids

    a, logits, sidecar = latent_files(ctx, cell, seed, fit, partition)
    r = table.receipt
    if not isinstance(r, LatentReceipt) or r.schema != LATENT_RECEIPT_SCHEMA:
        raise ProducerReceiptError([("PRODUCER_RECEIPT_MISSING", f"{_rel(ctx, a)} carries no L1 reader receipt")],
                                   "the producer read")
    held = (("a_file", a.name), ("logits_file", logits.name), ("sidecar_file", sidecar.name), ("cell_id", cell),
            ("partition", partition), ("fit_id", table.fit_id), ("checkpoint_sha256", table.checkpoint_sha256),
            ("heads", tuple(table.heads)), ("rows", len(table.sample_ids)),
            ("ordered_id_sha256", hash_ids(table.sample_ids)))
    wrong = [name for name, value in held if getattr(r, name) != value]
    if wrong:
        raise ProducerReceiptError([("PRODUCER_RECEIPT_MISMATCH", (f"{_rel(ctx, a)}: the reader receipt's {wrong} "
                                                                   "disagree with the producer read"))],
                                   "the producer read")
    return {"schema": PRODUCER_READ_SCHEMA, "fit": fit, "partition": partition,
            "a_file": _rel(ctx, a), "a_sha256": r.a_sha256, "logits_file": _rel(ctx, logits),
            "logits_sha256": r.logits_sha256, "sidecar_file": _rel(ctx, sidecar), "sidecar_sha256": _sha(sidecar),
            "sidecar_digest_source": PRODUCER_SIDECAR_DIGEST, "fit_id": r.fit_id,
            "checkpoint_sha256": r.checkpoint_sha256, "heads": list(r.heads), "rows": r.rows,
            "ordered_id_sha256": r.ordered_id_sha256, "reader_receipt": r.to_dict(), "atomicity": PRODUCER_ATOMICITY}


def producer_record(producer: str, reads: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The producer read history a stage writes into its record, every read in the order it was made."""

    return {"schema": PRODUCER_RECEIPTS_SCHEMA, "producer": producer, "reads": [dict(r) for r in reads]}


def producer_label_read(ctx, fit: str, Y, table) -> dict[str, Any]:
    """One Y read of ``fitting._thresholds`` (R2 labels, root ruling 1 of review 1611), as the producer used it: the
    ``validation_select`` Y table already selected to the rows of the latent ``table`` of ``fit``. The existing C23 Y
    reader receipt is envelope-checked first (:func:`~cxr_audit.stageio.contract.check_receipts`: the layout's Y path,
    its head order and exactly ``table``'s rows in order); the record holds the receipt and the selected rows' identity
    (``selection_identity``). It refuses a read without a receipt or with one that is not this read's envelope. A
    record of the read, not a capability: the freeze compares it (:func:`_label_problems`)."""

    from cxr_audit.stageio.common import DATASET
    from cxr_audit.stageio.contract import check_receipts, selection_identity

    where = f"the {fit} validation_select Y read"
    if not isinstance(getattr(Y, "receipts", None), tuple) or not Y.receipts:
        raise ProducerReceiptError([("PRODUCER_LABEL_RECEIPT_MISSING", f"{where} carries no Y reader receipt")],
                                   "the producer label read")
    try:
        check_receipts(Y, source="Y", layout=ctx.layout, dataset=DATASET, selected_ids=list(table.sample_ids),
                       partitions=["validation_select"])
    except ContractError as exc:
        raise ProducerReceiptError([("PRODUCER_LABEL_RECEIPT_MISMATCH", f"{where}: {exc}")],
                                   "the producer label read") from None
    return {"schema": PRODUCER_LABEL_READ_SCHEMA, "fit": fit, "partition": "validation_select", "source": "Y",
            **selection_identity(Y), "head_order": list(Y.heads), "atomicity": PRODUCER_LABEL_ATOMICITY}


def producer_label_record(reads: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The Y read history ``thresholds.json`` records beside its latent history, every read in the order made."""

    return {"schema": PRODUCER_LABEL_RECEIPTS_SCHEMA, "producer": "thresholds", "reads": [dict(r) for r in reads]}


def _producer_read_problems(ctx, where: str, r: Mapping[str, Any], cell: str, seed: int, fit: str, part: str,
                            transitions: Mapping[str, str], cache: dict[Any, Any]) -> list[tuple[str, str]]:
    from cxr_audit.extract.latents import (
        LATENT_FILE_DIGEST_ENCODING,
        LATENT_RECEIPT_ATOMICITY,
        LATENT_RECEIPT_SCHEMA,
        LATENT_ROW_HASH_ENCODING,
    )

    where = f"{where}: the {fit} {part} read"
    if (r.get("schema"), r.get("atomicity"), r.get("sidecar_digest_source")) != (
            PRODUCER_READ_SCHEMA, PRODUCER_ATOMICITY, PRODUCER_SIDECAR_DIGEST):
        return [("PRODUCER_RECEIPTS_SCHEMA", f"{where} is not a {PRODUCER_READ_SCHEMA} record")]
    files = [_rel(ctx, p) for p in latent_files(ctx, cell, seed, fit, part)]
    if [r.get(k) for k in ("a_file", "logits_file", "sidecar_file")] != files:
        return [("PRODUCER_READ_SET_DIFFERS", f"{where} names other files than {files}")]
    unbound = [f for f in files if f not in transitions]
    if unbound:
        return [("PRODUCER_FILE_UNBOUND", f"{where}: {unbound} are not bound by the inventory")]
    out = [("PRODUCER_DIGEST_DIFFERS", f"{where}: its {key} differs from the inventory's digest of {f}")
           for f, key in zip(files, ("a_sha256", "logits_sha256", "sidecar_sha256"), strict=True)
           if r.get(key) != transitions[f]]
    expected_receipt = {
        "schema": LATENT_RECEIPT_SCHEMA, "a_file": Path(files[0]).name, "logits_file": Path(files[1]).name,
        "sidecar_file": Path(files[2]).name, "a_sha256": r.get("a_sha256"), "logits_sha256": r.get("logits_sha256"),
        "file_digest_encoding": LATENT_FILE_DIGEST_ENCODING, "rows": r.get("rows"),
        "ordered_id_sha256": r.get("ordered_id_sha256"), "row_hash_encoding": LATENT_ROW_HASH_ENCODING,
        "cell_id": cell, "fit_id": r.get("fit_id"), "partition": part, "checkpoint_sha256": r.get("checkpoint_sha256"),
        "heads": r.get("heads"), "atomicity": LATENT_RECEIPT_ATOMICITY}
    receipt = r.get("reader_receipt")
    if not isinstance(receipt, Mapping) or dict(receipt) != expected_receipt:
        out.append(("PRODUCER_RECEIPT_MISMATCH", f"{where}: its L1 reader receipt disagrees with the read record"))
    expected = _decision_identity(ctx, cell, seed, fit, cache)
    if r.get("fit_id") != expected["fit_id"] or r.get("heads") != list(expected["heads"]):
        out.append(("PRODUCER_IDENTITY_DIFFERS", (f"{where} records fit {r.get('fit_id')!r} and heads "
                                                  f"{r.get('heads')!r}, not the slot's {expected['fit_id']!r} and the "
                                                  f"frozen head order")))
    else:
        try:
            _frozen_encoder(ctx, str(r["fit_id"]), r.get("checkpoint_sha256"))
        except FreezeError as exc:
            out.append(("PRODUCER_IDENTITY_DIFFERS", f"{where}: {exc}"))
    return out


def _producer_problems(ctx, path: Path, cell: str, seed: int, producer: str, expected: Sequence[tuple[str, str]],
                       transitions: Mapping[str, str], cache: dict[Any, Any],
                       doc: Mapping[str, Any] | None = None) -> list[tuple[str, str]]:
    rel = _rel(ctx, path)
    record = (read_json(path) if doc is None else doc).get("producer_receipts")
    if not isinstance(record, Mapping):
        return [("PRODUCER_RECEIPTS_MISSING", f"{rel} records no producer read history")]
    reads = record.get("reads")
    if (record.get("schema"), record.get("producer")) != (PRODUCER_RECEIPTS_SCHEMA, producer) or not (
            isinstance(reads, list) and all(isinstance(r, Mapping) for r in reads)):
        return [("PRODUCER_RECEIPTS_SCHEMA", f"{rel} does not record a {PRODUCER_RECEIPTS_SCHEMA} {producer} history")]
    got = [(r.get("fit"), r.get("partition")) for r in reads]
    if got != list(expected):
        return [("PRODUCER_READ_SET_DIFFERS", f"{rel} records the reads {got}, not {list(expected)}")]
    out: list[tuple[str, str]] = []
    for r, (fit, part) in zip(reads, expected, strict=True):
        out += _producer_read_problems(ctx, rel, r, cell, seed, fit, part, transitions, cache)
    return out


def _label_problems(ctx, rel: str, doc: Mapping[str, Any], cache: dict[Any, Any]) -> list[tuple[str, str]]:
    """The Y read history of one ``thresholds.json`` (``doc``, parsed once by the caller): one read per fit of
    :data:`THRESHOLD_READS` in order, each with this schema and atomicity, exactly one receipt that is the Y envelope
    of ``validation_select`` for this layout, the rows of its fit's recorded latent read (count and ordered-row
    digest), one source across the six reads, and that source compared with the current validated manifest: the
    digest of the whole validated manifest object (``sha256_json``; so any rebuild of the manifest refuses), its Y
    entry's raw-file digest, its B entry's ordered-row digest and its head order.

    Read authority: this is a new Freeze 2 metadata read of the whole validated manifest through
    ``contract.read_manifest`` (its status, registry and structure checks), at most once per freeze (``cache``); no Y
    or other outcome payload is read or hashed. An expected read refusal there (a ``ContractError`` such as the real
    input hold, the status gate or a registry mismatch; an ``OSError``; a JSON or UTF-8 decode ``ValueError``) is
    cached and returned as one typed ``PRODUCER_LABEL_MANIFEST_REFUSED`` per record, so the caller still collects the
    independent latent-history problems. Any other exception propagates raw and pre-empts the other diagnostics:
    a programmer error, and also a shape or depth failure of a malformed manifest that ``read_manifest`` does not type
    (``AttributeError``, ``KeyError``, ``TypeError``, ``RecursionError``). These stay fail-closed and are not
    normalised here; a strict-reader normalisation would be a separate seam. With the manifest refused, that
    record's remaining Y checks are not collected; the independent latent-history problems still are. Returns
    ``(code, detail)`` pairs of :data:`PRODUCER_LABEL_REFUSALS`."""

    from cxr_audit.provenance.hashing import sha256_json
    from cxr_audit.stageio.common import DATASET
    from cxr_audit.stageio.contract import (
        MANIFEST_DIGEST_ENCODING,
        RAW_FILE_DIGEST_ENCODING,
        RECEIPT_ATOMICITY,
        RECEIPT_SCHEMA,
        ROW_HASH_ENCODING,
        read_manifest,
    )

    vs = "validation_select"
    record = doc.get("label_receipts")
    if not isinstance(record, Mapping):
        return [("PRODUCER_LABEL_RECEIPTS_MISSING", f"{rel} records no Y read history")]
    reads = record.get("reads")
    if (record.get("schema"), record.get("producer")) != (PRODUCER_LABEL_RECEIPTS_SCHEMA, "thresholds") or not (
            isinstance(reads, list) and all(isinstance(r, Mapping) for r in reads)):
        return [("PRODUCER_LABEL_RECEIPTS_SCHEMA", f"{rel} does not record a {PRODUCER_LABEL_RECEIPTS_SCHEMA} history")]
    got = [(r.get("fit"), r.get("partition")) for r in reads]
    if got != list(THRESHOLD_READS):
        return [("PRODUCER_LABEL_READ_SET_DIFFERS", f"{rel} records the Y reads {got}, not {list(THRESHOLD_READS)}")]
    if "manifest" not in cache:
        try:
            cache["manifest"] = read_manifest(ctx.layout, DATASET, allow_synthetic=ctx.synthetic,
                                              registry=getattr(ctx, "registry", None))
        except (OSError, ValueError) as exc:          # ContractError is a ValueError; nothing else is caught
            cache["manifest"], cache["manifest_refusal"] = None, f"{type(exc).__name__}: {exc}"
    man = cache["manifest"]
    if man is None:
        return [("PRODUCER_LABEL_MANIFEST_REFUSED", (f"{rel}: the current validated manifest could not be read to "
                                                     f"compare the Y source ({cache['manifest_refusal']})"))]
    yfile, bfile = ctx.layout.outcome(DATASET, "Y", vs), ctx.layout.outcome(DATASET, "B", vs)
    mname = ctx.layout.contract(DATASET, "manifest").name
    envelope = {"schema": RECEIPT_SCHEMA, "source": "Y", "dataset": DATASET, "partition": vs,
                "file": _rel(ctx, yfile), "file_sha256_bound_by": f"{mname}:partition_files/{vs}/{yfile.name}/sha256",
                "file_digest_encoding": RAW_FILE_DIGEST_ENCODING,
                "ordered_row_checked_against": f"{mname}:partition_files/{vs}/{bfile.name}/ordered_row_sha256",
                "row_hash_encoding": ROW_HASH_ENCODING, "manifest_digest_encoding": MANIFEST_DIGEST_ENCODING,
                "allocation_manifest_sha256_json": None, "fold_manifest_sha256": None, "fold_hash_encoding": None,
                "atomicity": RECEIPT_ATOMICITY}
    entries = (man.get("partition_files") or {}).get(vs) or {}
    current = {"file_sha256": (entries.get(yfile.name) or {}).get("sha256"),
               "ordered_row_sha256": (entries.get(bfile.name) or {}).get("ordered_row_sha256"),
               "manifest_sha256_json": sha256_json(man), "head_order": list(man.get("head_order") or ())}
    latent = doc.get("producer_receipts")
    latent_reads = latent.get("reads") if isinstance(latent, Mapping) else None
    by_fit = {r["fit"]: r for r in latent_reads if isinstance(r, Mapping) and isinstance(r.get("fit"), str)} \
        if isinstance(latent_reads, list) else {}
    out: list[tuple[str, str]] = []
    sources = []
    for r, (fit, _) in zip(reads, THRESHOLD_READS, strict=True):
        where = f"{rel}: the {fit} Y read"
        if (r.get("schema"), r.get("source"), r.get("atomicity")) != (
                PRODUCER_LABEL_READ_SCHEMA, "Y", PRODUCER_LABEL_ATOMICITY):
            out.append(("PRODUCER_LABEL_RECEIPTS_SCHEMA", f"{where} is not a {PRODUCER_LABEL_READ_SCHEMA} record"))
            continue
        receipts = r.get("receipts")
        receipt = receipts[0] if isinstance(receipts, list) and len(receipts) == 1 else None
        if not isinstance(receipt, Mapping) or set(receipt) != {*envelope, *current, "rows"} or any(
                receipt.get(k) != v for k, v in envelope.items()) or receipt.get("head_order") != r.get("head_order"):
            out.append(("PRODUCER_LABEL_RECEIPT_MISMATCH", f"{where} is not one Y envelope of {vs} for this layout"))
            continue
        n = r.get("n")
        if not (type(receipt.get("rows")) is int and type(n) is int and 0 <= n <= receipt["rows"]):
            out.append(("PRODUCER_LABEL_RECEIPT_MISMATCH", f"{where}: its source or selected row counts are malformed"))
            continue
        lread = by_fit.get(fit)
        if lread is None or (n, r.get("selected_ordered_row_sha256")) != (lread.get("rows"),
                                                                         lread.get("ordered_id_sha256")):
            out.append(("PRODUCER_LABEL_SELECTION_DIFFERS", (f"{where} did not select exactly the rows of the {fit} "
                                                             "validation_select latent read")))
        sources.append(dict(receipt))
        wrong = sorted(k for k, v in current.items() if receipt.get(k) != v)
        if wrong:
            out.append(("PRODUCER_LABEL_SOURCE_DIFFERS", (f"{where}: its {wrong} differ from the current validated "
                                                          "manifest (the whole object's digest, its Y/B entries or "
                                                          "head order)")))
    if len(sources) == len(reads) and any(s != sources[0] for s in sources[1:]):
        out.append(("PRODUCER_LABEL_SOURCE_DIFFERS", f"{rel}: the six Y reads name more than one source"))
    return out


def producer_history_problems(ctx, scope: Scope, transitions: Mapping[str, str]) -> list[tuple[str, str]]:
    """R2: the producer read history of every bound record compared with the inventory ``transitions`` map, read
    by read: ``thresholds.json`` of each cell and seed (the six ``validation_select`` tables, :data:`THRESHOLD_READS`),
    ``discovery.json`` of each rulebook (its head's five out-of-fold ``train`` tables, :data:`DECISION_READS`) and the
    primary refit bootstrap (:data:`REFIT_READS`): the expected reads in order, each naming the files of its slot, all
    three bound, the producer's three digests equal to the inventory's, the L1 reader receipt equal to the read record,
    and the slot's fit id, frozen head order and frozen checkpoint; and each ``thresholds.json``'s Y read history
    (:func:`_label_problems`). Returns ``(code, detail)`` pairs."""

    from cxr_audit.stageio.fitting import rulebook_dirs
    from cxr_audit.stageio.stability import REFIT_BOOTSTRAP, primary_cell

    cache: dict[Any, Any] = {}
    label_cache: dict[Any, Any] = {}
    out: list[tuple[str, str]] = []
    for cell, seeds in scope.seeds.items():
        for seed in seeds:
            path = ctx.layout.thresholds(cell, seed)
            doc = read_json(path)
            out += _producer_problems(ctx, path, cell, seed, "thresholds", THRESHOLD_READS, transitions, cache,
                                      doc=doc)
            out += _label_problems(ctx, _rel(ctx, path), doc, label_cache)
    for cell, seed, head, kind in scope.units():
        rdir = rulebook_dirs(ctx, cell, seed, head, kind)[0]
        out += _producer_problems(ctx, rdir / "discovery.json", cell, seed, "out_of_fold_decisions", DECISION_READS,
                                  transitions, cache)
    primary = primary_cell()
    if primary in scope.seeds and CORE_HEAD in scope.heads:
        rdir = rulebook_dirs(ctx, primary, PRIMARY_SEED, CORE_HEAD)[0]
        out += _producer_problems(ctx, rdir / REFIT_BOOTSTRAP, primary, PRIMARY_SEED, "refit_bootstrap_inputs",
                                  REFIT_READS, transitions, cache)
    return out


def threshold_input_items(ctx, cell: str, seed: int, skip: Collection[str] = ()) -> list[Item]:
    """R2: the six ``validation_select`` tables ``thresholds.json`` was fitted on (:data:`THRESHOLD_READS`), each as
    its ``A`` table (checked as a decision input is), logits companion and sidecar, except an ``A`` table already in
    ``skip`` (G1-a: any fit of a present planned partition, bound as a decision input). The A check and each
    companion's separate digest take a fresh latents gate; a denied A check grants no later companion digest."""

    cache: dict[Any, Any] = {}
    items = []
    for fit, part in THRESHOLD_READS:
        a, logits, sidecar = latent_files(ctx, cell, seed, fit, part)
        if _rel(ctx, a) in skip:
            continue
        why = f"the {fit} {part} threshold input of {cell} seed {seed} (A, logits companion and sidecar) is missing"
        check = _check_decision_input(ctx, cell, seed, fit, part, cache, gate=True)
        access = _check_latent_item_gate(ctx, part)
        items += [Item(_rel(ctx, a), "transitions", check, missing=why),
                  Item(_rel(ctx, logits), "transitions", access, missing=why),
                  Item(_rel(ctx, sidecar), "transitions", access, missing=why)]
    return items


# --- G1-a: S12's own latent reads under the explicit latents authority -----------------------------------------------

S12_PRODUCER = "transition_fit"
LATENTS_GATE_BOUNDARIES = ("s12_preflight", "s12_read", "freeze_construction", "freeze_s12_check", "freeze_item",
                           "freeze_history")


def latents_gate(ctx, partition: str, boundary: str) -> tuple[str, ...]:
    """G1-a: the existing latents authority (``gating.require_partition_access(..., purpose="latents")``; ``train``
    needs no marker), taken fresh at one boundary of :data:`LATENTS_GATE_BOUNDARIES` immediately before a probe or
    read of ``partition``. Never memoised: the identity and data caches never stand in for a permission check. Its
    ``PartitionAccessError`` (a ``PermissionError``) propagates unchanged; only :func:`resolve` flattens one raised
    inside an item check."""

    from cxr_audit.provenance import gating

    if boundary not in LATENTS_GATE_BOUNDARIES:
        raise ValueError(f"unknown latents gate boundary {boundary!r}")
    return gating.require_partition_access(partition, ctx.root, purpose="latents")


def planned_latent_partitions(ctx, cell: str) -> tuple[str, ...]:
    """The latent partitions S12 may read for ``cell``, from existing configuration only, in ``LATENT_PARTITIONS``
    order: every one for a factorial cell; for a reference cell of ``configs/v4/study_v4.yaml`` ``reference_cells``,
    those of its ``partitions_evaluated`` (``pooled_validation`` is the pooled split, ``evaluation.POOLED``). No
    availability exclusion is applied: the earlier MIMIC exclusion cited D55, which the 20 October reversal superseded
    (D46 decides, recorded at S19 in ``results/MIMIC_ACCESS_STATUS.json``), so no S12-time authority exists for one
    (a returned seam). A file on disk or a receipt never adds a partition."""

    from cxr_audit.config import load_v4
    from cxr_audit.stageio.evaluation import POOLED
    from cxr_audit.stageio.fitting import LATENT_PARTITIONS

    refs = {r.get("id"): r for r in load_v4("study_v4").get("reference_cells") or [] if isinstance(r, Mapping)}
    if cell not in refs:
        return tuple(LATENT_PARTITIONS)
    named = set()
    for name in refs[cell].get("partitions_evaluated") or ():
        named.update(POOLED if name == "pooled_validation" else (name,))
    unknown = sorted(named - set(LATENT_PARTITIONS))
    _require(not unknown, f"study_v4.yaml reference cell {cell}: partitions_evaluated names {unknown}, which are not "
                          f"latent partitions {list(LATENT_PARTITIONS)}")
    return tuple(p for p in LATENT_PARTITIONS if p in named)


def latent_present(path: Path) -> bool:
    """Whether a full latent table is present: absent is ``False``, a regular file ``True``; a directory or other
    non-file at the path is refused. It detects a table; it never grants a read (:func:`latents_gate` does)."""

    if not path.exists():
        return False
    _require(path.is_file(), f"{path.name}: a latent table path exists but is not a regular file")
    return True


def unplanned_latent_partitions(ctx, cell: str, seed: int) -> tuple[str, ...]:
    """The partitions outside :func:`planned_latent_partitions` whose full table is present: a stat only, no gate and
    no read; S12 refuses them, Freeze 2 reports them (``PRODUCER_PARTITION_UNPLANNED``), and none is ever bound."""

    from cxr_audit.stageio.fitting import LATENT_PARTITIONS

    planned = planned_latent_partitions(ctx, cell)
    return tuple(p for p in LATENT_PARTITIONS
                 if p not in planned and latent_present(ctx.layout.latent(cell, seed, "full", p)))


def s12_partitions(ctx, cell: str, seed: int, boundary: str) -> tuple[str, ...]:
    """The planned partitions whose full table is present, in planned order, each behind a fresh latents gate taken at
    ``boundary`` before its probe. Called once per unit at item-list construction and again, independently, by the S12
    item check and the history step."""

    out = []
    for part in planned_latent_partitions(ctx, cell):
        latents_gate(ctx, part, boundary)
        if latent_present(ctx.layout.latent(cell, seed, "full", part)):
            out.append(part)
    return tuple(out)


def s12_expected_reads(parts: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """S12's reads in order: the six ``train`` fits, then the six fits of each partition in ``parts``."""

    return (*((f, "train") for f in FITS), *((f, p) for p in parts for f in FITS))


def s12_history_problems(ctx, scope: Scope, transitions: Mapping[str, str]) -> list[tuple[str, str]]:
    """G1-a: the S12 producer read history of every cell and seed (``transition_fit.json``), compared read by read with
    the inventory as :func:`producer_history_problems` compares the S14 histories (the same typed codes), after a
    fresh re-derivation of the partition set; and a present unplanned full table (``PRODUCER_PARTITION_UNPLANNED``).
    A gate refusal here propagates unchanged; it is not a producer problem."""

    cache: dict[Any, Any] = {}
    out: list[tuple[str, str]] = []
    for cell, seeds in scope.seeds.items():
        for seed in seeds:
            out += [("PRODUCER_PARTITION_UNPLANNED", (f"{cell} seed {seed}: a full {p} latent table is present, but "
                                                      f"{p} is not planned for {cell}"))
                    for p in unplanned_latent_partitions(ctx, cell, seed)]
            parts = s12_partitions(ctx, cell, seed, "freeze_history")
            out += _producer_problems(ctx, receipts_of(ctx, cell, seed)[1], cell, seed, S12_PRODUCER,
                                      s12_expected_reads(parts), transitions, cache)
    return out


def rules_items(ctx, scope: Scope) -> list[Item]:
    from cxr_audit.stageio.fitting import heads_in_scope, rulebook_dirs

    L, items = ctx.layout, []
    for cell, seeds in scope.seeds.items():
        for seed in seeds:
            thresholds, s12, s13 = receipts_of(ctx, cell, seed)
            parts = s12_partitions(ctx, cell, seed, "freeze_construction")    # G1-a: once per unit, fresh gates
            items += [Item(_rel(ctx, L.transition(cell, seed, f)), "transitions", _check_transition)
                      for f in (*FITS, *MAPPER_FITS)]
            items.append(Item(_rel(ctx, s12), "transitions", _check_s12(ctx, cell, seed)))
            if s12.is_file():
                cohorts = ["train_oof", "train_encoder_conditional", *MAPPER_COHORTS]
                for part in parts:
                    cohorts += [part, f"{part}_ens"]
                items += [Item(_rel(ctx, L.reconstructed(cell, seed, c)), "transitions") for c in cohorts]
            decisions = decision_input_items(ctx, cell, seed, parts)
            items += decisions + threshold_input_items(ctx, cell, seed, {it.rel for it in decisions})
            items.append(Item(_rel(ctx, s13), "transitions", _check_stage("S13", cell, seed)))
            items.append(Item(_rel(ctx, thresholds), "cut_points",
                              _check_thresholds(cell, seed, heads_in_scope(cell, seed, scope.heads))))
    for cell, seed, head, kind in scope.units():
        rdir, gdir = rulebook_dirs(ctx, cell, seed, head, kind)
        items += [Item(_rel(ctx, gdir / "cut_points.json"), "cut_points",
                       _check_cut_points(ctx, cell, seed, head, kind)),
                  Item(_rel(ctx, gdir / OBJECT_STABILITY), "cut_points"),
                  Item(_rel(ctx, rdir / "rulebook.json"), "rulebooks", _check_rulebook(head)),
                  Item(_rel(ctx, rdir / "candidate_pool.json"), "rulebooks"),
                  Item(_rel(ctx, rdir / "discovery.json"), "rulebooks",
                       _check_discovery(ctx, kind, discovery_artifacts(rdir, gdir, kind), receipts_of(ctx, cell, seed)))]
        if kind is None:
            items.append(Item(_rel(ctx, rdir / "baselines.json"), "rulebooks", _check_baselines(cell, seed, head)))
    return items + stability_items(ctx, scope)


def _frozen_counterpart(ctx, rules_entries: Mapping[str, str], rel: str) -> dict[str, Any]:
    _require(rules_entries.get(rel) == _sha(ctx.root / rel), f"{rel} changed since FROZEN_RULES.json")
    return read_json(ctx.root / rel)


def _uncertified(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{**e, "certification": None} for e in entries]


def _check_tiers(entries: Sequence[Mapping[str, Any]], policy, what: str) -> None:
    from cxr_audit.semtra.production_rules import TIERS, assign_tier

    for k, e in enumerate(entries):
        cert = e.get("certification")
        _require(isinstance(cert, Mapping) and cert.get("tier") in TIERS, f"{what} {k} has no certification tier")
        _require(isinstance(cert.get("matched"), int) and isinstance(cert.get("correct"), int)
                 and cert["tier"] == assign_tier(cert["matched"], cert["correct"], policy),
                 f"{what} {k}: its tier disagrees with its certification counts")


def _check_certified(ctx, rules_entries: Mapping[str, str], frozen_rel: str) -> Callable[[Path], None]:
    """The certified rulebook is the frozen discovery rulebook (identity, ordered rules and default, predicates and
    cut-points, consequents, policy, exclusions, discovery evidence and metadata) plus one certification record per
    rule; nothing else may change (§11.8)."""

    def check(path: Path) -> None:
        from cxr_audit.semtra.routes import rulebook_from_dict

        frozen_rb, cand = _frozen_counterpart(ctx, rules_entries, frozen_rel), read_json(path)
        rb = rulebook_from_dict(cand)
        _require(all(r.get("certification") is None for r in frozen_rb.get("rules") or ()),
                 "the frozen discovery rulebook already carries certification records")
        _require(isinstance(cand.get("rules"), list) and len(cand["rules"]) == len(frozen_rb["rules"])
                 and {**cand, "rules": _uncertified(cand["rules"])} == frozen_rb,
                 "the certified rulebook changes the frozen discovery rulebook beyond its certification records")
        _check_tiers(cand["rules"], rb.policy, "rule")
    return check


def _check_s16(cell: str, head: str, kind: str | None, inputs: Mapping[str, str]) -> Callable[[Path], None]:
    def check(path: Path) -> None:
        r = read_json(path)
        _identity(r, cell=cell, head=head, rulebook=kind or "primary", seed=PRIMARY_SEED)
        _require(r.get("inputs") == dict(inputs), "certification inputs differ from the FROZEN_RULES.json hashes")
    return check


def _check_certified_baselines(ctx, rules_entries: Mapping[str, str], frozen_rel: str, cell: str,
                               head: str) -> Callable[[Path], None]:
    """Each certified baseline is its frozen baseline (status, leaves, predicates, consequents, discovery records)
    plus one certification record per leaf (§11.11)."""

    def check(path: Path) -> None:
        from cxr_audit.config import load_v4
        from cxr_audit.semtra.production_rules import RulePolicy

        _check_baselines(cell, PRIMARY_SEED, head)(path)
        frozen_b, cand = _frozen_counterpart(ctx, rules_entries, frozen_rel), read_json(path)
        _require(cand.get("split") == "pooled_validation", "certified baselines are not on the pooled validation split")
        _require(set(cand["baselines"]) == set(frozen_b.get("baselines") or {}), "the certified baseline set differs")
        policy = RulePolicy.from_config(load_v4("rules"))
        for name, b in cand["baselines"].items():
            fb = frozen_b["baselines"][name]
            _require(all(leaf.get("certification") is None for leaf in fb.get("leaves") or ()),
                     f"the frozen {name} baseline already carries certification records")
            _require(isinstance(b.get("leaves"), list) and {**b, "leaves": _uncertified(b["leaves"])} == fb,
                     f"the certified {name} baseline changes its frozen leaves beyond their certification records")
            if b.get("status") == "OK":
                _check_tiers(b["leaves"], policy, f"{name} leaf")
    return check


# --- §11.8 semantic support at Freeze 3 (C23 P5; root 0729 D-4 and gate corrections) ---------------------------------

SEMANTIC_SUPPORT_REFUSALS = (
    "SEMANTIC_SUPPORT_MISSING",      # a certification record or semantic_support_inputs lacks the diagnostic
    "SEMANTIC_SUPPORT_KEYS",         # feature, antecedent or entry key sets are not the frozen rule's
    "SEMANTIC_SUPPORT_BINDING",      # predicate, frozen symbol or reference binding differ from the frozen records
    "SEMANTIC_SUPPORT_ARITHMETIC",   # counts, ratios, intervals, flags or statuses disagree with their recomputation
    "SEMANTIC_SUPPORT_COPY",         # the certified rulebook.json copy is not _plain of the certification.json copy
    "SEMANTIC_SUPPORT_INPUTS",       # semantic_support_inputs names another book, frozen input or registry
    "SEMANTIC_SUPPORT_RECOMPUTE",    # the independent gated recomputation disagrees with the recorded values
)


class SemanticSupportFreezeError(FreezeError):
    """A named Freeze 3 refusal of the §11.8 semantic-support diagnostic (``code`` in
    :data:`SEMANTIC_SUPPORT_REFUSALS`)."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


def _support_require(ok: bool, code: str, message: str) -> None:
    if not ok:
        raise SemanticSupportFreezeError(code, message)


def _as_written(obj: Any) -> Any:
    """``obj`` as :func:`cxr_audit.stageio.layout.write_json` writes it and :func:`read_json` reads it back."""

    import json

    from cxr_audit.stageio.layout import jsonable

    return json.loads(json.dumps(jsonable(obj), allow_nan=False))


@dataclass(frozen=True)
class _SupportBook:
    """One certified rulebook's frozen side: the paths, the FROZEN_RULES-verified discovery rulebook and usable cut
    records (as ``fitting.full_bundle`` selects them), and the rulebook's consequent and substrate."""

    cell: str
    head: str
    kind: str | None
    rdir: Path
    gdir: Path
    consequent: str                                 # "d_model" or "label" (fitting.COMPANION_SPEC)
    substrate: str                                  # "reconstructed" or "measured"


def _support_book(ctx, cell: str, head: str, kind: str | None) -> _SupportBook:
    from cxr_audit.stageio.fitting import COMPANION_SPEC, rulebook_dirs

    rdir, gdir = rulebook_dirs(ctx, cell, PRIMARY_SEED, head, kind)
    consequent, substrate = COMPANION_SPEC[kind] if kind else ("d_model", "reconstructed")
    return _SupportBook(cell, head, kind, rdir, gdir, consequent, substrate)


def _frozen_book(ctx, rules_entries: Mapping[str, str], book: _SupportBook):
    """(frozen discovery rulebook, its usable FROZEN_RULES-bound cut records), each hash-checked before it is parsed."""

    from cxr_audit.semtra.routes import rulebook_from_dict

    rb = rulebook_from_dict(_frozen_counterpart(ctx, rules_entries, _rel(ctx, book.rdir / "rulebook.json")))
    cuts = _frozen_counterpart(ctx, rules_entries, _rel(ctx, book.gdir / "cut_points.json")).get("attributes")
    _require(isinstance(cuts, Mapping), f"{_rel(ctx, book.gdir / 'cut_points.json')} holds no attribute cut-points")
    return rb, {n: r for n, r in cuts.items() if isinstance(r, Mapping) and r.get("predicates")}


def _support_keys(entry: Any, rule, oracle: bool, where: str) -> None:
    from cxr_audit.semtra.production_rules import (
        _ANTECEDENT_KEYS,
        _FEATURE_KEYS,
        _ORACLE_KEYS,
    )

    if rule.is_default:
        _support_require(isinstance(entry, Mapping) and dict(entry) == {}, "SEMANTIC_SUPPORT_KEYS",
                         f"{where}: the default rule carries {{}}")
        return
    features = set(rule.features)
    _support_require(isinstance(entry, Mapping) and set(entry) == features, "SEMANTIC_SUPPORT_KEYS",
                     f"{where}: features {sorted(entry) if isinstance(entry, Mapping) else entry!r} are not the frozen "
                     f"rule's {sorted(features)}")
    for feature in sorted(features):
        f = entry[feature]
        if oracle:
            ok = isinstance(f, Mapping) and set(f) == _ORACLE_KEYS
        else:
            names = {p.name for p in rule.predicates if p.feature == feature}
            ants = f.get("antecedents") if isinstance(f, Mapping) else None
            ok = (isinstance(f, Mapping) and set(f) == _FEATURE_KEYS and isinstance(ants, Mapping)
                  and set(ants) == names and all(isinstance(a, Mapping) and set(a) == _ANTECEDENT_KEYS
                                                 for a in ants.values()))
        _support_require(ok, "SEMANTIC_SUPPORT_KEYS", f"{where}/{feature}: the entry keys are not the frozen rule's")


def _support_binding(entry: Mapping[str, Any], rule, cuts: Mapping[str, Any], specs: Mapping[str, Any],
                     where: str) -> None:
    """The frozen binding of an ordinary rule's entry, from the frozen rule itself (never from the record): each
    antecedent's predicate is the frozen ``Predicate.to_dict()`` and its frozen symbol ``frozen_symbol`` of the
    FROZEN_RULES-bound cut record; each feature's reference kind, record kind, dtype and unit the frozen binding."""

    from cxr_audit.semtra.production_rules import (
        SemanticSupportError,
        frozen_symbol,
        reference_kind,
    )

    for feature in sorted(entry):
        fw = f"{where}/{feature}"
        _support_require(feature in cuts and feature in specs, "SEMANTIC_SUPPORT_BINDING",
                         f"{fw}: no FROZEN_RULES cut record or registry binding")
        try:
            kind = reference_kind(cuts[feature], specs[feature])
            symbols = {p.name: frozen_symbol(p, cuts[feature], kind) for p in rule.predicates if p.feature == feature}
        except SemanticSupportError as exc:
            raise SemanticSupportFreezeError("SEMANTIC_SUPPORT_BINDING", f"{fw}: {exc}") from None
        f = entry[feature]
        _support_require((f["reference_kind"], f["record_kind"], f["dtype"], f["unit"])
                         == (kind, cuts[feature]["kind"], specs[feature]["dtype"], specs[feature]["unit"]),
                         "SEMANTIC_SUPPORT_BINDING", f"{fw}: the reference binding differs from the frozen records")
        for p in rule.predicates:
            if p.feature == feature:
                a = f["antecedents"][p.name]
                _support_require(a["predicate"] == p.to_dict(), "SEMANTIC_SUPPORT_BINDING",
                                 f"{fw}/{p.name}: the predicate is not the frozen rule's")
                _support_require(a["frozen_symbol"] == _as_written(symbols[p.name]), "SEMANTIC_SUPPORT_BINDING",
                                 f"{fw}/{p.name}: the frozen symbol is not the FROZEN_RULES cut record's")


def _check_semantic_support(ctx, rules_entries: Mapping[str, str], book: _SupportBook, book_inputs: Mapping[str, Any],
                            decision_inputs: Mapping[str, Any] | None,
                            reconstruction: Mapping[str, Any]) -> Callable[[Path], None]:
    """Freeze 3 checks 1-4 of one ``certification.json`` (C23 plan §3), in this order, each with its named refusal:
    the diagnostic present on every record (MISSING) with the frozen rule's key sets (KEYS); for an ordinary rule the
    frozen binding (BINDING: :func:`_support_binding`, then the pure binding layer); the structure and arithmetic of
    the pure validator in its explicit context, raw serializer (ARITHMETIC); the certified ``rulebook.json`` copy equal
    to ``_plain`` of this copy (COPY); and ``semantic_support_inputs`` naming this book, its FROZEN_RULES inputs, the
    decisions' inputs, the pooled reconstructions and the loaded registry (INPUTS). None of these reads data; the
    population, the measured-B identities and the values are only accepted by :func:`_recompute_semantic_support`."""

    def check(path: Path) -> None:
        from cxr_audit.semtra.production_rules import (
            SEMANTIC_SUPPORT_SPEC,
            SemanticSupportError,
            _plain,
            check_semantic_support,
            check_semantic_support_binding,
        )
        from cxr_audit.stageio.evaluation import (
            SEMANTIC_SUPPORT_INPUTS,
            feature_bindings,
        )

        r = read_json(path)
        rb, cuts = _frozen_book(ctx, rules_entries, book)
        records, s = r.get("records"), r.get("semantic_support_inputs")
        _support_require(isinstance(records, list) and len(records) == len(rb.rules)
                         and all(isinstance(x, Mapping) for x in records), "SEMANTIC_SUPPORT_MISSING",
                         "certification.json does not hold one record per frozen rule")
        _support_require(isinstance(s, Mapping), "SEMANTIC_SUPPORT_MISSING", "no semantic_support_inputs")
        oracle = rb.consequent_kind == "oracle"
        specs = feature_bindings(ctx.registry)
        for i, (rule, rec) in enumerate(zip(rb.rules, records, strict=True)):
            where = f"rule {i}"
            _support_require("semantic_support_by_feature" in rec and "decided_ids_sha256" in rec,
                             "SEMANTIC_SUPPORT_MISSING", f"{where}: the record carries no semantic support")
            entry = rec["semantic_support_by_feature"]
            _support_keys(entry, rule, oracle, where)
            _support_require(isinstance(rec["decided_ids_sha256"], str)
                             and re.fullmatch(r"[0-9a-f]{64}", rec["decided_ids_sha256"]) is not None,
                             "SEMANTIC_SUPPORT_KEYS", f"{where}: decided_ids_sha256 is not a SHA-256 digest")
            predicates = [p.to_dict() for p in rule.predicates]
            context = "default" if rule.is_default else "oracle" if oracle else "rule"
            if context == "rule":
                _support_binding(entry, rule, cuts, specs, where)
            try:
                check_semantic_support(entry, predicates=predicates, matched=rec.get("matched"), context=context)
            except SemanticSupportError as exc:
                raise SemanticSupportFreezeError("SEMANTIC_SUPPORT_ARITHMETIC", f"{where}: {exc}") from None
            if context == "rule":
                try:
                    check_semantic_support_binding(entry, predicates=predicates, matched=rec.get("matched"),
                                                   cut_records=cuts, feature_specs=specs)
                except SemanticSupportError as exc:
                    raise SemanticSupportFreezeError("SEMANTIC_SUPPORT_BINDING", f"{where}: {exc}") from None
        certified = read_json(book.rdir / "certified" / "rulebook.json").get("rules")
        _support_require(isinstance(certified, list) and len(certified) == len(records)
                         and all(isinstance(x, Mapping) for x in certified)
                         and [x.get("certification") for x in certified] == [_as_written(_plain(dict(x)))
                                                                             for x in records],
                         "SEMANTIC_SUPPORT_COPY", "the certified rulebook.json records are not _plain of the "
                                                  "certification.json records")
        want = {"schema": SEMANTIC_SUPPORT_INPUTS, "spec": SEMANTIC_SUPPORT_SPEC, "cell": book.cell,
                "seed": PRIMARY_SEED, "head": book.head, "rulebook": book.kind or "primary",
                "consequent": book.head if book.consequent == "label" else "d_model",
                "consequent_kind": rb.consequent_kind, "substrate": book.substrate,
                "decision_frame": {"projection": "projected", "decoder": "frozen", "inputs": dict(book_inputs)},
                "decisions": None if decision_inputs is None else {"inputs": dict(decision_inputs)}}
        for key, value in want.items():
            _support_require(s.get(key) == value, "SEMANTIC_SUPPORT_INPUTS",
                             f"semantic_support_inputs {key} is {s.get(key)!r}, not {value!r}")
        sources, registry = s.get("sources"), s.get("registry")
        _support_require(isinstance(sources, Mapping) and sources.get("reconstruction") == dict(reconstruction)
                         and (sources.get("labels") == "NOT_USED") == (book.consequent != "label"),
                         "SEMANTIC_SUPPORT_INPUTS", "the recorded reconstruction or label sources are not this "
                                                    "book's FROZEN_RULES sources")
        _support_require(isinstance(registry, Mapping) and registry.get("sha256") == ctx.registry.sha256
                         and registry.get("version") == ctx.registry.version, "SEMANTIC_SUPPORT_INPUTS",
                         "the recorded registry is not the loaded registry")
    return check


def _recompute_semantic_support(ctx, rules_entries: Mapping[str, str], book: _SupportBook,
                                cache: dict[Any, Any]) -> Callable[[Path], None]:
    """Freeze 3 check 5 (RECOMPUTE; a deep check, run once every item has passed): the independent recomputation
    through the same legal path as S16, never acceptance of a recorded digest. It reapplies the S16 hold
    (:func:`cxr_audit.stageio.evaluation.require_s16_sensitivity_scope`) and ``require_partition_access(...,
    purpose="certification")`` of both pooled partitions at this read boundary itself, then (once per cell) re-reads
    the FROZEN_RULES-verified pooled reconstructions and the allocations (envelope-checked) and measured B through
    ``read_b_table`` (its own gate, payload hash and ordered-row digest; realigned by the exact ``sample_id`` join),
    rebuilds the population (the anchors, or a label consequent's own observed-label anchors through the label port)
    and the decision frame from the frozen cut records, and re-runs the diagnostic on the certified rulebook. The
    population, allocation, label and measured-B identities and every record's entries must equal the recorded ones as
    written. A gate, permission or read refusal is retained, not swallowed: :func:`resolve` catches it with the
    other deep-check errors (``PartitionAccessError`` is an ``OSError``, ``ContractError`` a ``ValueError``) and
    aggregates its text into the one ``FreezeError`` it raises (the first ten problems shown), so its original class
    does not reach the CLI. Every later item re-applies the hold and the gates before its own read, so a hold or gate
    refusal admits no read; after a read refusal the cell's cache stays empty and a later item of that cell repeats the
    same gated read, which is refused again. No NE is made and FROZEN.json is not written. The gates, the per-cell
    read set and each label book's Y read are the helpers D4 shares (:func:`_certification_gates`,
    :func:`_pooled_certification_rows`, :func:`_book_labels`; :func:`_recompute_s16_decisions`)."""

    def deep(path: Path) -> None:
        import numpy as np

        from cxr_audit.semtra.production_rules import (
            MeasuredReference,
            SemanticSupportError,
            semantic_support,
        )
        from cxr_audit.semtra.routes import rulebook_from_dict
        from cxr_audit.stageio import evaluation as ev
        from cxr_audit.stageio.fitting import measured_frame

        _certification_gates(ctx)
        bhat, ids, anchors, allocation, measured, measured_id = _pooled_certification_rows(ctx, book.cell, cache)
        r = read_json(path)
        s = r["semantic_support_inputs"]
        if book.consequent == "label":
            seen, labels = _book_labels(ctx, book, ids, cache)
            own = ev.certification_population(ids, anchors, seen=seen)
        else:
            own, labels = ev.certification_population(ids, anchors), None
        recorded = s.get("sources") or {}
        for name, got, want in (("population", own.identity(), s.get("population")),
                                ("measured-B", measured_id, recorded.get("measured_b")),
                                ("allocation", allocation, recorded.get("allocation")),
                                ("label", "NOT_USED" if labels is None else labels, recorded.get("labels"))):
            _support_require(_as_written(got) == want, "SEMANTIC_SUPPORT_RECOMPUTE",
                             f"the recomputed {name} identity differs from the recorded one")
        _, cuts = _frozen_book(ctx, rules_entries, book)
        values = measured_frame(measured, list(cuts)) if book.substrate == "measured" else bhat
        data = ev.decision_frame(own.rows(values), cuts).reset_index(drop=True)
        source_ids = measured.sample_ids if book.substrate == "measured" else bhat["sample_id"].to_numpy(dtype=object)
        certified = rulebook_from_dict(read_json(book.rdir / "certified" / "rulebook.json"))
        reference = MeasuredReference(measured.sample_ids, measured.names, measured.values, measured.states)
        try:
            support = semantic_support(certified, data, own.take(np.asarray(source_ids, dtype=object)).tolist(),
                                       reference, cuts, ev.feature_bindings(ctx.registry), certified_ids=own.ids)
        except SemanticSupportError as exc:
            raise SemanticSupportFreezeError("SEMANTIC_SUPPORT_RECOMPUTE", str(exc)) from None
        keys = ("semantic_support_by_feature", "decided_ids_sha256")
        got = [{k: x[k] for k in keys} for x in support["rules"]]
        want = [{k: rec.get(k) for k in keys} for rec in r.get("records") or ()]
        for i, (g, w) in enumerate(zip(_as_written(got), want, strict=True)):
            _support_require(g == w, "SEMANTIC_SUPPORT_RECOMPUTE",
                             f"rule {i}: the recomputed semantic support differs from the recorded entry")
    return deep


def _certification_gates(ctx) -> None:
    """The S16 hold, then ``require_partition_access(..., purpose="certification")`` of both pooled partitions: each
    Freeze 3 deep check applies them itself before its first read (check 5 and D4)."""

    from cxr_audit.provenance.gating import require_partition_access
    from cxr_audit.stageio import evaluation as ev

    ev.require_s16_sensitivity_scope(ctx)
    for part in ev.POOLED:
        require_partition_access(part, ctx.root, purpose="certification")


def _pooled_certification_rows(ctx, cell: str, cache: dict[Any, Any]) -> tuple:
    """The one per-cell Freeze 3 read set (``cache[cell]``, shared by check 5 and D4; call after
    :func:`_certification_gates`): the FROZEN_RULES-verified pooled reconstructions, the allocations
    (envelope-checked) and measured B (``read_b_table``), with their identities. Filled only after every read
    succeeded, so a refused read leaves it empty and a later item repeats the same gated read."""

    from cxr_audit.stageio import evaluation as ev
    from cxr_audit.stageio.common import DATASET
    from cxr_audit.stageio.contract import check_receipts, selection_identity

    if cell not in cache:
        bhat, alloc = ev._pooled(ctx, cell, ev.POOLED)
        ids = bhat["sample_id"].tolist()
        check_receipts(alloc, source="allocations", layout=ctx.layout, dataset=DATASET, selected_ids=ids)
        measured = ev._measured_b(ctx, ids)
        cache[cell] = (bhat, ids, alloc.anchor.astype(bool), selection_identity(alloc), measured,
                       ev._measured_b_identity(measured, ctx.layout))
    return cache[cell]


def _book_labels(ctx, book: _SupportBook, ids: Sequence[str], cache: dict[Any, Any]) -> tuple[Any, dict[str, Any]]:
    """(observed-label mask, Y receipt identity) of a label-consequent book through S16's label port
    (``fitting.label_target_with_receipt``; call after :func:`_certification_gates`), one Y read per book, kept in
    the per-cell cache so D4 compares the same genuine receipt that check 5 recomputed."""

    from cxr_audit.stageio import evaluation as ev
    from cxr_audit.stageio.fitting import label_target_with_receipt

    key = ("labels", book.cell, book.head, book.kind)
    if key not in cache:
        _, seen, labels = label_target_with_receipt(ctx, ev.POOLED, ids, book.head)
        cache[key] = (seen, labels)
    return cache[key]


# --- D3/D4: S16's decision and calibration identities re-derived at Freeze 3 ---------------------------------------

S16_DECISION_REFUSALS = (
    "S16_DECISIONS_MISSING",     # certification.json records no s16_decisions of this schema, book and consequent
    "S16_DECISIONS_SOURCE",      # the re-derived calibration is not the FROZEN_RULES parents' (thresholds file and
                                 # digest, seed 17, fit full, values, slot fit id, frozen heads and checkpoint)
    "S16_DECISIONS_RECOMPUTE",   # the recorded identities differ from their gated re-derivation
)


class S16DecisionFreezeError(FreezeError):
    """A named Freeze 3 refusal of the persisted S16 decision identities (``code`` in
    :data:`S16_DECISION_REFUSALS`)."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


def _s16_require(ok: bool, code: str, message: str) -> None:
    if not ok:
        raise S16DecisionFreezeError(code, message)


def _s16_calibration_source(ctx, rules_entries: Mapping[str, str], book: _SupportBook,
                            record: Mapping[str, Any]) -> None:
    """D4's independent source check of a re-derived ``s16_decisions`` record of a ``d_model`` book, from values the
    calibration helper never supplies: ``thresholds_file`` is the layout's seed-17 path; ``thresholds_sha256`` is its
    entry in the FROZEN_RULES marker (``rules_entries``); ``seed`` 17 and ``fit`` ``full``; the temperature and
    threshold are those of a separate hash-checked parse of that file (:func:`_frozen_counterpart`); the producer
    read's fit id and heads are the slot's (:func:`_decision_identity`), its checkpoint the one ``FROZEN_ENCODERS.json``
    records (:func:`_frozen_encoder`); and each partition's latent files and digests are FROZEN_RULES entries with that
    same identity. One metadata parse of ``thresholds.json``; no latent, label or outcome read. Under unchanged code
    each of these values is already enforced on the same path or equal by construction, so this is a drift guard
    against a change of the calibration helper. One injected branch (a patched helper) has a control; the other
    sub-checks are not exercised one by one."""

    where = f"{book.cell} {book.head} s16_decisions"
    rel = _rel(ctx, ctx.layout.thresholds(book.cell, PRIMARY_SEED))
    fits = _frozen_counterpart(ctx, rules_entries, rel).get("fits")
    th = fits.get("full", {}).get(book.head) if isinstance(fits, Mapping) else None
    _s16_require(isinstance(th, Mapping), "S16_DECISIONS_SOURCE", f"{where}: {rel} holds no full {book.head} fit")
    cal = record["calibration_source"]
    want = {"cell": book.cell, "head": book.head, "seed": PRIMARY_SEED, "fit": "full", "thresholds_file": rel,
            "thresholds_sha256": rules_entries.get(rel), "temperature": float(th["temperature"]),
            "threshold": float(th["threshold"])}
    wrong = [k for k, v in want.items() if cal.get(k) != v]
    expected = _decision_identity(ctx, book.cell, PRIMARY_SEED, "full")
    read = cal.get("producer_read") or {}
    wrong += [f"producer_read.{k}" for k, v in (("fit_id", expected["fit_id"]), ("heads", list(expected["heads"])))
              if read.get(k) != v]
    for part in record["partitions"]:
        latent = part.get("latent") or {}
        wrong += [f"{part.get('partition')}.latent.{k}" for k in ("a", "logits", "sidecar")
                  if rules_entries.get(latent.get(f"{k}_file")) != latent.get(f"{k}_sha256")]
        wrong += [f"{part.get('partition')}.latent.{k}" for k, v in (
            ("fit_id", expected["fit_id"]), ("heads", list(expected["heads"])),
            ("checkpoint_sha256", read.get("checkpoint_sha256"))) if latent.get(k) != v]
    _s16_require(not wrong, "S16_DECISIONS_SOURCE", f"{where}: {wrong} are not the FROZEN_RULES parents'")
    try:
        _frozen_encoder(ctx, str(expected["fit_id"]), read.get("checkpoint_sha256"))
    except FreezeError as exc:
        raise S16DecisionFreezeError("S16_DECISIONS_SOURCE", f"{where}: {exc}") from None


def _recompute_s16_decisions(ctx, rules_entries: Mapping[str, str], book: _SupportBook,
                             cache: dict[Any, Any]) -> Callable[[Path], None]:
    """Freeze 3 D4 (a deep check beside check 5, run once every item has passed and before FROZEN.json): the
    ``s16_decisions`` S16 persisted (D3) equal, as written, to their re-derivation through the same legal path as S16.

    It applies the S16 hold and the certification gates of both pooled partitions itself (:func:`_certification_gates`)
    before any read, then refuses a record of another schema, book or consequent (MISSING). For a ``d_model`` book, once
    per cell and head in the shared per-cell ``cache``: the pooled rows from :func:`_pooled_certification_rows` (the
    read set of check 5; no further B read), the frozen bundle (``fitting.full_bundle``: the four parents hash-checked
    against FROZEN_RULES, ``thresholds.json`` parsed) and ``evaluation._bound_decisions_with_record`` (the calibration
    from the producer's own read history, then one FROZEN_RULES-bound latent read of each pooled partition, the L1
    receipt and the calibration's fit identity checked); then :func:`_s16_calibration_source` re-derives
    ``thresholds_file``, ``thresholds_sha256``, seed, fit, values and the fit/checkpoint/heads independently of the
    calibration helper (SOURCE). For a label book the expected record is the named inapplicable decisions plus the
    genuine Y receipt of :func:`_book_labels` (check 5's read). The recorded record must equal the expected one
    (RECOMPUTE), compared as parsed JSON value and type (``17`` is not ``17.0``, ``true`` is not ``1``), not as file
    bytes; duplicate keys are last-wins in ``read_json``.

    Read budget: this shares check 5's gates and the per-freeze ``cache``, whose three keys each fill only on success:
    ``cell`` (the pooled rows, allocations and measured B of :func:`_pooled_certification_rows`, one B read per cell),
    ``("labels", cell, head, kind)`` (one Y read per label book, :func:`_book_labels`) and
    ``("s16_decisions", cell, head)`` (one bundle and two bound latent loads per cell and head). Check 5's inline gates
    and reads were lifted unchanged into three shared helpers (:func:`_certification_gates`,
    :func:`_pooled_certification_rows`, :func:`_book_labels`). Beyond them, D4's own reads are the two
    bound latent tables per cell and head, the bundle's metadata and one more ``thresholds.json`` parse. The three
    codes do not classify every upstream failure: a ``full_bundle`` or calibration ``ContractError``, or a
    :func:`_frozen_counterpart` refusal, surfaces as untyped :func:`resolve` text. Refusals aggregate in
    :func:`resolve` as check 5's do; no NE is made."""

    def deep(path: Path) -> None:
        import json

        from cxr_audit.stageio import evaluation as ev
        from cxr_audit.stageio.fitting import full_bundle

        _certification_gates(ctx)
        recorded = read_json(path).get("s16_decisions")
        _s16_require(isinstance(recorded, Mapping) and recorded.get("schema") == ev.S16_CERTIFICATION_DECISIONS
                     and (recorded.get("cell"), recorded.get("head"), recorded.get("consequent"))
                     == (book.cell, book.head, book.consequent), "S16_DECISIONS_MISSING",
                     f"{_rel(ctx, path)} records no {ev.S16_CERTIFICATION_DECISIONS} s16_decisions of this book")
        if book.consequent == "label":
            ids = _pooled_certification_rows(ctx, book.cell, cache)[1]
            want = ev._label_decision_record(book.cell, book.head, _book_labels(ctx, book, ids, cache)[1])
        else:
            key = ("s16_decisions", book.cell, book.head)
            if key not in cache:
                bhat = _pooled_certification_rows(ctx, book.cell, cache)[0]
                record = ev._bound_decisions_with_record(ctx, book.cell, book.head, bhat,
                                                         full_bundle(ctx, book.cell, book.head))[1]
                _s16_calibration_source(ctx, rules_entries, book, record)
                cache[key] = record
            want = cache[key]
        # Re-derivation errors remain source/programmer errors, not a recorded-value mismatch.
        expected_text = json.dumps(_as_written(want), sort_keys=True, allow_nan=False)
        try:
            recorded_text = json.dumps(recorded, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError, RecursionError):
            same = False
        else:
            # JSON integer/float/boolean types are part of the persisted identity: 17 != 17.0 here.
            same = expected_text == recorded_text
        _s16_require(same, "S16_DECISIONS_RECOMPUTE",
                     f"{_rel(ctx, path)}: the recorded s16_decisions differ from their gated re-derivation")
    return deep


def _all_of(*checks: Callable[[Path], None]) -> Callable[[Path], None]:
    def check(path: Path) -> None:
        for c in checks:
            c(path)
    return check


def bundle_items(ctx, scope: Scope, rules_entries: Mapping[str, str]) -> list[Item]:
    from cxr_audit.stageio.evaluation import POOLED
    from cxr_audit.stageio.fitting import rulebook_dirs
    from cxr_audit.stageio.mimic_crosswalk import bundle_items as crosswalk_items

    L = ctx.layout
    support_cache: dict[Any, Any] = {}                  # one pooled read set per cell for the Freeze 3 recomputation
    items = [Item(rel, "_rules", _same_as(rules_entries, rel), ne_allowed=False) for rel in sorted(rules_entries)]
    for cell, seeds in scope.seeds.items():
        for seed in seeds:
            rel = _rel(ctx, L.thresholds(cell, seed))
            items.append(Item(rel, "thresholds", _same_as(rules_entries, rel), ne_allowed=False))
    for cell, seed, head, kind in scope.units():
        if seed != PRIMARY_SEED:                 # stability rebuilds are never certified (§11.7)
            continue
        rdir, gdir = rulebook_dirs(ctx, cell, seed, head, kind)
        cdir = rdir / "certified"
        uses = [L.transition(cell, seed, "full"), L.thresholds(cell, seed), gdir / "cut_points.json",
                rdir / "rulebook.json", *(() if kind else (rdir / "baselines.json",))]
        inputs = {_rel(ctx, p): rules_entries.get(_rel(ctx, p)) for p in uses}
        book = _support_book(ctx, cell, head, kind)
        book_inputs = {_rel(ctx, p): rules_entries.get(_rel(ctx, p)) for p in uses[:4]}
        prdir, pgdir = rulebook_dirs(ctx, cell, seed, head, None)
        decisions = None if book.consequent == "label" else {
            _rel(ctx, p): rules_entries.get(_rel(ctx, p))
            for p in (*uses[:2], pgdir / "cut_points.json", prdir / "rulebook.json")}
        reconstruction = {_rel(ctx, L.reconstructed(cell, seed, p)): rules_entries.get(
            _rel(ctx, L.reconstructed(cell, seed, p))) for p in POOLED}
        items += [Item(_rel(ctx, cdir / "rulebook.json"), "certification",
                       _check_certified(ctx, rules_entries, _rel(ctx, rdir / "rulebook.json"))),
                  Item(_rel(ctx, cdir / "certification.json"), "certification",
                       _all_of(_check_s16(cell, head, kind, inputs),
                               _check_semantic_support(ctx, rules_entries, book, book_inputs, decisions,
                                                       reconstruction)),
                       deep=_all_of(_recompute_semantic_support(ctx, rules_entries, book, support_cache),
                                    _recompute_s16_decisions(ctx, rules_entries, book, support_cache))),
                  Item(_rel(ctx, rdir / "discovery.json"), "other", _same_as(rules_entries,
                                                                            _rel(ctx, rdir / "discovery.json")))]
        if kind is None:
            items.append(Item(_rel(ctx, cdir / "baselines.json"), "certification",
                              _check_certified_baselines(ctx, rules_entries, _rel(ctx, rdir / "baselines.json"), cell,
                                                         head)))
    for cell in scope.etm_cells:
        out = L.etm(cell, PRIMARY_SEED)
        items += [Item(_rel(ctx, out / "etm.json"), "other", _check_stage("S15", cell, PRIMARY_SEED)),
                  Item(_rel(ctx, out / "operators.npz"), "other")]
    return (items + nonlinear_comparator_items(ctx, scope)
            + crosswalk_items(ctx))              # the K46 MIMIC crosswalk closure (Q-XW-14), map other


def nonlinear_comparator_items(ctx, scope: Scope) -> list[Item]:
    """The §9.4(d) comparator receipt and frozen full-train mapper (artifact and receipt) of every planned comparator
    unit, bound before test opens (PI decisions Q17 and Q18; :func:`cxr_audit.stageio.nonlinear.closure_items`); any
    comparator file outside those units is an item that is always refused.

    The one exclusion (PI FINAL 20261111-2027 item 1): in a real run, a PI unit whose folder holds the record
    :data:`COMPARATOR_EXCLUSION` binds that record instead of its three comparator files, as ``NOT_OBTAINED``
    (:func:`_comparator_exclusion_check`); the record must pass every check, or the freeze refuses. A record in a
    synthetic run, or of a unit outside the planned units, is an item that is always refused. Without any record the
    items are exactly the closure's."""

    from cxr_audit.stageio.nonlinear import closure_items, closure_units

    try:
        planned = closure_items(ctx.root, ctx.synthetic, scope.seeds)
        units = closure_units(ctx.root, ctx.synthetic, scope.seeds)
    except ContractError as exc:
        raise FreezeError(str(exc)) from None
    items = [Item(rel, "other", check, missing=missing) for rel, check, missing in planned]
    records = sorted(p for p in (ctx.root / "crossfit").glob(f"*/seed*/{COMPARATOR_EXCLUSION}"))
    if not records:
        return items
    excluded = {} if ctx.synthetic else {
        _rel(ctx, ctx.layout.crossfit(cell, seed) / COMPARATOR_EXCLUSION): (cell, seed) for cell, seed in units
        if _lexists(ctx.layout.crossfit(cell, seed) / COMPARATOR_EXCLUSION)}
    dropped = {_rel(ctx, p) for cell, seed in excluded.values() for p in _comparator_files(ctx, cell, seed)}
    return ([it for it in items if it.rel not in dropped]
            + [Item(rel, "other", _comparator_exclusion_check(ctx, cell, seed),
                    missing=f"the exclusion record of {cell} seed {seed} is not a regular file")
               for rel, (cell, seed) in excluded.items()]
            + [Item(_rel(ctx, p), "other", _refuse_exclusion, missing="") for p in records
               if _rel(ctx, p) not in excluded])


def _lexists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _comparator_files(ctx, cell: str, seed: int) -> list[Path]:
    from cxr_audit.stageio.nonlinear import COMPARATOR_FILES

    return [ctx.layout.crossfit(cell, seed) / name for name in COMPARATOR_FILES]


def _refuse_exclusion(path: Path) -> None:
    raise FreezeError(f"{path.parent.parent.name} {path.parent.name}: a comparator exclusion record applies only to a "
                      "planned PI unit of a real run (PI FINAL 20261111-2027 item 1); it is never bound here")


def _s12_dir(ctx, cell: str, seed: int) -> Path:
    return ctx.layout.transition(cell, seed, "full").parent.parent


def _exclusion_entry(exception: Any, cell: str, seed: int) -> Mapping[str, Any]:
    """The approved registry entry that names the unit ``(cell, seed)`` explicitly: the reviewed binding."""

    matches = [e for e in _approved_exceptions() if isinstance(e, Mapping) and e.get("id") == exception]
    _require(isinstance(exception, str) and bool(exception) and len(matches) == 1,
             f"the exclusion names no single entry {exception!r} of {APPROVED_EXCEPTIONS}")
    e = matches[0]
    _require(set(e) == set(COMPARATOR_EXCLUSION_ENTRY_KEYS) and e.get("kind") == COMPARATOR_EXCLUSION_KIND,
             f"entry {exception!r} is not a {COMPARATOR_EXCLUSION_KIND} with exactly the fields "
             f"{list(COMPARATOR_EXCLUSION_ENTRY_KEYS)}")
    _require(e.get("status") == "APPROVED" and e.get("statuses") == [NOT_OBTAINED],
             f"entry {exception!r} is not APPROVED for {NOT_OBTAINED} alone")
    units = e.get("units")
    _require(isinstance(units, list) and bool(units)
             and all(isinstance(u, Mapping) and set(u) == {"cell", "seed"} and isinstance(u["cell"], str)
                     and type(u["seed"]) is int for u in units),
             f"entry {exception!r} must list its units as {{cell, seed}} pairs")
    pairs = [(u["cell"], u["seed"]) for u in units]
    _require(len(set(pairs)) == len(pairs), f"entry {exception!r} repeats a unit")
    _require((cell, seed) in pairs, f"entry {exception!r} does not name {cell} seed {seed}")
    return e


def _row_names_unit(row: str, cell: str, seed: int) -> bool:
    """The row's text names the cell and the seed (a refusal only: the approval is the entry's unit list)."""

    return (re.search(rf"(?<![A-Za-z0-9_]){re.escape(cell)}(?![A-Za-z0-9_])", row) is not None
            and re.search(rf"\bseed {seed}\b", row) is not None)


def _comparator_exclusion(ctx, cell: str, seed: int, r: Any) -> None:
    """Every condition of PI FINAL 20261111-2027 item 1 for one exclusion record ``r`` of the unit ``(cell, seed)``."""

    from cxr_audit.provenance.hashing import sha256_text

    where = f"the exclusion of {cell} seed {seed}"
    _require(isinstance(r, Mapping) and set(r) == set(COMPARATOR_EXCLUSION_KEYS),
             f"{where} must hold exactly the fields {list(COMPARATOR_EXCLUSION_KEYS)}")
    _require(r["schema"] == COMPARATOR_EXCLUSION_SCHEMA and r["cell"] == cell and type(r["seed"]) is int
             and r["seed"] == seed and r["status"] == NOT_OBTAINED,
             f"{where} must be {COMPARATOR_EXCLUSION_SCHEMA} of this unit with status {NOT_OBTAINED}")
    present = [p.name for p in _comparator_files(ctx, cell, seed) if _lexists(p)]
    _require(not present, f"{where}: the unit holds comparator file(s) {present}; an excluded unit holds none")
    entry = _exclusion_entry(r["exception"], cell, seed)
    _require(r["amendment"] == entry["amendment"], f"{where} must quote its entry's amendment exactly")
    row = _effective_row(str(entry["amendment"]))                # dated, entered, non-pending, unique
    _require(_row_names_unit(row, cell, seed), f"the amendment row of {where} does not name {cell} seed {seed}")
    _require(r["amendment_row_sha256"] == sha256_text(row),
             f"{where} does not bind the current text of its amendment row")
    s12 = _s12_dir(ctx, cell, seed)
    receipt = s12 / S12_FULL_TRAIN_ONLY_RECEIPT
    _require(receipt.is_file() and r["evidence"] == {_rel(ctx, receipt): _sha(receipt)},
             f"{where} must bind exactly the unit's unchanged S12 receipt {_rel(ctx, receipt)}")
    doc = read_json(receipt)
    not_obtained = doc.get("not_obtained") if isinstance(doc, Mapping) else None
    _require(isinstance(not_obtained, Mapping) and doc.get("stage") == "S12"
             and doc.get("s12_path") == S12_FULL_TRAIN_ONLY_PATH and doc.get("cell") == cell
             and doc.get("seed") == seed
             and all(not_obtained.get(k) == NOT_OBTAINED for k in S12_CROSSFIT_NOT_OBTAINED),
             f"{_rel(ctx, receipt)} is not this unit's full-train-only S12 receipt typing "
             f"{list(S12_CROSSFIT_NOT_OBTAINED)} {NOT_OBTAINED}")
    joint = [p for p in (s12 / "transition_fit.json",           # the joint receipt, fold<k> and mapper_fold<k>
                         *(ctx.layout.transition(cell, seed, f) for f in (*FITS[1:], *MAPPER_FITS)))
             if _lexists(p)]
    _require(not joint, f"{where}: cross-fit S12 products exist ({_rel(ctx, joint[0]) if joint else ''}); the unit "
                        "is not one without a cross-fit")


def _comparator_exclusion_check(ctx, cell: str, seed: int) -> Callable[[Path], None]:
    return lambda path: _comparator_exclusion(ctx, cell, seed, read_json(path))


def write_comparator_exclusion(ctx, cell: str, seed: int, exception: str) -> dict[str, Any]:
    """Write the exclusion record of the PI comparator unit ``(cell, seed)`` of a real run (PI FINAL 20261111-2027
    item 1): every check of :func:`_comparator_exclusion` passes before anything is written; an existing record is
    never replaced."""

    from cxr_audit.provenance.hashing import sha256_text
    from cxr_audit.stageio.nonlinear import closure_units

    _require(not ctx.synthetic, "a comparator exclusion applies only to a real run")
    try:
        units = closure_units(ctx.root, False, {})
    except ContractError as exc:
        raise FreezeError(str(exc)) from None
    _require((cell, seed) in units, f"{cell} seed {seed} is not a planned PI comparator unit")
    path = ctx.layout.crossfit(cell, seed) / COMPARATOR_EXCLUSION
    _require(not _lexists(path), f"{_rel(ctx, path)} exists; an exclusion record is never replaced")
    entry = _exclusion_entry(exception, cell, seed)
    receipt = _s12_dir(ctx, cell, seed) / S12_FULL_TRAIN_ONLY_RECEIPT
    _require(receipt.is_file(), f"{_rel(ctx, receipt)} is missing")
    record = {"schema": COMPARATOR_EXCLUSION_SCHEMA, "cell": cell, "seed": seed, "status": NOT_OBTAINED,
              "exception": exception, "amendment": entry["amendment"],
              "amendment_row_sha256": sha256_text(_effective_row(str(entry["amendment"]))),
              "evidence": {_rel(ctx, receipt): _sha(receipt)}}
    _comparator_exclusion(ctx, cell, seed, record)
    _publish_new_json(path, record, _rel(ctx, path))
    return record


def _publish_new_json(path: Path, obj: Any, rel: str) -> None:
    """Publish ``obj`` at ``path`` only if nothing is there, atomically: the canonical bytes of
    :func:`~cxr_audit.stageio.layout.write_json` go to a unique temporary file in the same folder (``mkstemp``,
    flushed and fsynced), which is then hard-linked to ``path``. ``link`` fails when the name exists (Linux ``EEXIST``;
    NTFS ``CreateHardLink`` ``ERROR_ALREADY_EXISTS``), so a record published after the absence check is never
    replaced, and the name appears complete or not at all. A filesystem without hard links fails the link, so nothing
    is published (fail closed). The temporary file is removed in every case."""

    import contextlib
    import json
    import os
    import tempfile

    from cxr_audit.stageio.layout import jsonable

    text = json.dumps(jsonable(obj), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise FreezeError(f"{rel} exists; an exclusion record is never replaced") from None
        except OSError as exc:
            raise FreezeError(f"{rel}: exclusive publication failed ({type(exc).__name__}: {exc}); nothing is "
                              "published") from None
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)


# --- markers --------------------------------------------------------------------------------------------------------

def entries(marker) -> dict[str, str]:
    from cxr_audit.provenance import gating

    groups = RULES_GROUPS if isinstance(marker, gating.FrozenRulesMarker) else BUNDLE_GROUPS
    return {rel: sha for g in groups for rel, sha in getattr(marker, g).items()}


def freeze_rules(ctx) -> dict[str, Any]:
    """Write ``FROZEN_RULES.json`` from the complete planned S12-S14 inventory (see the module docstring)."""

    from cxr_audit.config import load_v4
    from cxr_audit.provenance import gating
    from cxr_audit.provenance.hashing import sha256_json

    if (ctx.root / gating.FROZEN_RULES).exists():
        raise FreezeError(f"{gating.FROZEN_RULES} exists; freeze markers are immutable")
    gating.read_marker(ctx.root, gating.FROZEN_ENCODERS)
    scope = planned_scope(ctx)
    bound, receipts = resolve(ctx, rules_items(ctx, scope), gating.FROZEN_RULES, RULES_GROUPS)
    problems = producer_history_problems(ctx, scope, bound["transitions"])      # R2, before anything is written
    problems += s12_history_problems(ctx, scope, bound["transitions"])          # G1-a: S12's own reads
    if problems:
        raise ProducerReceiptError(problems, gating.FROZEN_RULES)
    inventory = write_json(ctx.root / RULES_INVENTORY, {"marker": gating.FROZEN_RULES, "scope": scope.to_dict(),
                                                         "bound": bound, "ne_receipts": receipts,
                                                         "synthetic": ctx.synthetic})
    bound["rulebooks"][RULES_INVENTORY] = _sha(inventory)
    if ctx.synthetic:                                     # the mode, recorded in the marker itself (finding 1)
        bound["rulebooks"][_synthetic_marker()] = _sha(ctx.root / _synthetic_marker())
    marker = gating.FrozenRulesMarker(transitions=bound["transitions"], cut_points=bound["cut_points"],
                                      rulebooks=bound["rulebooks"],
                                      tier_criteria_sha256=sha256_json(load_v4("rules")["certification"]))
    path = gating.write_marker(ctx.root, marker)
    return {"stage": "S14", "marker": path.name, "scope": scope.source, "ne_receipts": len(receipts),
            **{g: len(bound[g]) for g in RULES_GROUPS}}


def freeze_bundle(ctx) -> dict[str, Any]:
    """Write ``FROZEN.json`` from the complete planned S15-S16 inventory, re-verifying FROZEN_RULES first."""

    from cxr_audit.provenance import gating

    if (ctx.root / gating.FROZEN).exists():
        raise FreezeError(f"{gating.FROZEN} exists; freeze markers are immutable")
    rules_entries = entries(gating.read_marker(ctx.root, gating.FROZEN_RULES))
    scope = planned_scope(ctx)
    bound, receipts = resolve(ctx, bundle_items(ctx, scope, rules_entries), gating.FROZEN, (*BUNDLE_GROUPS, "_rules"))
    bound.pop("_rules")
    inventory = write_json(ctx.root / BUNDLE_INVENTORY, {"marker": gating.FROZEN, "scope": scope.to_dict(),
                                                          "bound": bound, "ne_receipts": receipts,
                                                          "synthetic": ctx.synthetic})
    bound["other"][BUNDLE_INVENTORY] = _sha(inventory)
    if ctx.synthetic:
        bound["other"][_synthetic_marker()] = _sha(ctx.root / _synthetic_marker())
    marker = gating.FrozenBundleMarker(thresholds=bound["thresholds"], certification=bound["certification"],
                                       other=bound["other"])
    path = gating.write_marker(ctx.root, marker)
    return {"stage": "S16", "marker": path.name, "scope": scope.source, "ne_receipts": len(receipts),
            **{g: len(bound[g]) for g in BUNDLE_GROUPS}}


def _synthetic_marker() -> str:
    from cxr_audit.stageio.synthetic import MARKER

    return MARKER


def recorded_mode(ctx, name: str) -> bool | None:
    """Whether the freeze marker ``name`` records a synthetic freeze (``None`` when it does not exist yet); refuses a
    marker whose bound inventory is missing, changed or disagrees with it. ``NONRULE_PREFREEZE.json`` is checked by
    :func:`_nonrule_recorded_mode`; an outcome-(ii) ``FROZEN.json`` is read through :func:`read_chain_marker`."""

    if not (ctx.root / name).exists():
        return None
    if name == NONRULE_PREFREEZE:
        return _nonrule_recorded_mode(ctx)
    bound = entries(read_chain_marker(ctx.root, name))
    inventory = RULES_INVENTORY if name == gating.FROZEN_RULES else BUNDLE_INVENTORY
    path = ctx.root / inventory
    if inventory not in bound or not path.is_file() or _sha(path) != bound[inventory]:
        raise FreezeError(f"{name} binds no unchanged {inventory}")
    recorded = _synthetic_marker() in bound
    if read_json(path).get("synthetic") is not recorded:
        raise FreezeError(f"{name} and {inventory} disagree on whether the freeze is synthetic")
    return recorded


def require_freeze_mode(ctx) -> None:
    """Refuse a run context whose mode differs from the mode a freeze marker in the run root recorded, and a run root
    that holds both ``FROZEN_RULES.json`` and ``NONRULE_PREFREEZE.json`` (R5)."""

    if (ctx.root / gating.FROZEN_RULES).exists() and (ctx.root / NONRULE_PREFREEZE).exists():
        raise FreezeError(f"R5: the run root holds both {gating.FROZEN_RULES} and {NONRULE_PREFREEZE}")
    for name in (gating.FROZEN_RULES, NONRULE_PREFREEZE, gating.FROZEN):
        recorded = recorded_mode(ctx, name)
        if recorded is not None and recorded != ctx.synthetic:
            raise FreezeError(f"{name} records a {'synthetic' if recorded else 'real'} freeze; a "
                              f"{'synthetic' if ctx.synthetic else 'real'} run context refuses it")


def bound_sha(ctx, path: Path, marker: str) -> str:
    """The frozen hash of ``path``; refuses a file the marker does not bind or one changed since. Under
    ``NONRULE_PREFREEZE.json`` the bound files are its ``locked.products`` and its ``file_sha256``-bound
    ``locked.etm_inputs`` (:func:`nonrule_entries`)."""

    rel = Path(path).relative_to(ctx.root).as_posix()
    if marker == NONRULE_PREFREEZE:
        expected = nonrule_entries(ctx).get(rel)
    else:
        expected = entries(read_chain_marker(ctx.root, marker)).get(rel)
    if expected is None:
        raise FreezeError(f"{rel} is not bound by {marker}")
    if not Path(path).is_file() or _sha(Path(path)) != expected:
        raise FreezeError(f"{rel} changed after {marker}")
    return expected


def frozen(ctx, path: Path, marker: str) -> Path:
    bound_sha(ctx, path, marker)
    return Path(path)


def refuse_after(ctx, marker: str, stage: str) -> None:
    """A producer stage never rewrites artifacts that ``marker`` has frozen."""

    if (ctx.root / marker).exists():
        raise FreezeError(f"{marker} exists, so the artifacts {stage} writes are frozen")


# --- outcome (ii): the non-rule pre-freeze record (schema R13 ad5f68cd; INC-1 = O1, O5) ------------------------------

NONRULE_PREFREEZE = "NONRULE_PREFREEZE.json"
NONRULE_SCHEMA_VERSION = "cxr_audit.nonrule_prefreeze/1"
NONRULE_INVENTORY = "freeze/nonrule_inventory.json"
NONRULE_JSON_SCHEMA = "docs/protocols/schemas/nonrule_prefreeze_record.schema.json"   # byte-identical schema copy
OUTCOME_II_CHAIN = (gating.PROTOCOL_TAG, gating.FROZEN_ENCODERS, NONRULE_PREFREEZE, gating.FROZEN)
ETM_GEOMETRY = "etm_geometry"         # O1: the validation_select purpose of the S15 reference-geometry read
OUTCOME_II_DEFINITION = "W1+W4 finish; the rulebook does not"
FITS_COMPLETED_ACCEPTED = "fits_completed_accepted"
JOINT, FULL_TRAIN_ONLY = "joint", "full_train_only"
NONRULE_NOT_OBTAINED = "NOT_OBTAINED"
CROSSFIT_ITEMS = ("decoders", "calibrators", "s12_receipt_items_on_bhat_cf", "oof_reconstruction",   # section 4.1
                  "encoder_conditional_reconstruction", "ensemble_reconstruction", "s13_reconstruction_gate",
                  "oof_decision_inputs", "crossfit_transitions", "mapper_transitions", "mapper_reconstructions")
ORDERING_BEFORE = ("S15 read of validation_select reference geometry", "FROZEN.json (outcome (ii) audit bundle)")
NONRULE_OUTCOME_FIELDS = ("determination", "w1_w4_acceptance", "crossfit_track", "scope_records")
CONTAINER_EVIDENCE_FIELDS = ("container_id", "image_id", "container_name", "inspect_utc", "inspect_argv")
EXECUTION_EVIDENCE = "execution_evidence"          # <run root>/execution_evidence/<container_id>.json (schema R14)
EVIDENCE_PATH_SHAPE = re.compile(r"execution_evidence/[0-9a-f]{64}[.]json")     # the only accepted form (schema R15)
# Schema R16 "Platform": the admission needs metadata-only O_PATH pins and non-following, directory-anchored opens;
# without them it refuses and never falls back to a path-following open or an open by name. Fixed at import, so a test
# spy on os.open does not change it.
LINK_SAFE_OPEN = (hasattr(os, "O_PATH") and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")
                  and os.open in os.supports_dir_fd)
PROC_FD = "/proc/self/fd"     # schema R16: the content open is the procfs reopen of the pinned descriptor, never a name
CONTAINER_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")         # Docker's name form, without the leading /
UTC_TEXT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
INSPECT_ARGV_HEAD = ("docker", "inspect", "--format")
INSPECT_FORMAT_KEYS = ("{{.Id}}", "{{.Image}}", "{{.Name}}")
ETM_CONSTANTS = ("CANVAS", "GAMMA_GRID", "PENALTY_GRID", "MAX_RMSE_DEGRADATION", "H7_DEFECT_REDUCTION", "ETA_DROP",
                 "EPS0", "TRANSLATION_STEPS_PX", "LSQR_CONVERGED", "ROTATION_STEPS_DEG")          # etm/core.py
S13_EVIDENCE_FIELDS = ("schema", "producer", "stage", "cell", "seed", "report", "run", "producer_reads")
S13_READS = ("s12_rows", "b", "allocations")
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
DETERMINATION_REF = re.compile(r"requests/[0-9]{8}-[0-9]{4}_PI_[^/]*FINAL\.md")

# R19: the named authorities and their pinned digests, in code (ruling 20261111-224400Z reading 2). The adopted
# DR-7, DR-8 and DR-9 amendment rows are pending (None): every record write and read refuses until they are pinned.
NONRULE_DECISIONS: tuple[tuple[str, str | None, str | None], ...] = (
    ("FINAL 0804", ("requests/20261110-0804_PI_rulebook_primary_cell_crossfit_if_time_zero_result_design_"
                    "qualification_report_FINAL.md"),
     "25cad45862927a03e40ac6ba67f0948e16edcc797bbf805ad009223910566620"),
    ("FINAL 1729", ("requests/20261110-1729_PI_fallback_nonrule_audit_freeze_bootstrap200_followup_ens_ledger_"
                    "sensitivities_if_ready_FINAL.md"),
     "a8616bfee322bd8d7e2edbefd62efb5e3bf8708c14868b052cb99380bdf8cb38"),
    ("FINAL 1544", ("requests/20261111-1544_PI_DR7_ETM_under_outcome_ii_freeze2_plus_reviewed_nonrule_prefreeze_"
                    "record_FINAL.md"),
     "91a91b302e71a789eea316dfcfafad341a29ac883adb7657dd5eb3cfb126290f"),
    ("FINAL 1842", ("requests/20261111-1842_PI_S03_failure_diagnose_both_at_4cpu_8gb_and_Stream3_schema_Q1_to_Q5_"
                    "FINAL.md"),
     "507f60c00d6abf7685d222080dbe8af9577c0345253c9102a693f6168fe6a092"),
    ("FINAL 1923", ("requests/20261111-1923_PI_Q6_B_full_train_only_S12_path_for_every_W1W4_cell_decoders_"
                    "calibrators_not_obtained_without_crossfit_FINAL.md"),
     "14409d001111f263205010b08b74ad1f1970545c09fff58e8c12d1a09a202aac"),
    ("FINAL 1951", ("requests/20261111-1951_PI_Q7_start_S12_code_now_data_support_only_S13_for_F8_and_S19_H4_F2_"
                    "not_obtained_without_crossfit_FINAL.md"),
     "f42948965faf47c91bd0cd9f2f0d0f24652837bbff211a8f39ddcf9a87057b9a"),
    ("FINAL 2027", ("requests/20261111-2027_PI_Q9_b_narrow_comparator_closure_exclusion_via_DR9_Q8_d_keep_S19_"
                    "refusal_under_reconstruction_gate_D_F12_to_PI_soon_FINAL.md"),
     "4bb48b68b8bf501fe60476c7b5640cab3dc1fbf04ace5fe7b277e724922f5978"),
    ("FINAL 2217", ("requests/20261111-2217_PI_Q13_A_O7_and_O12_first_O12_evidence_in_separate_file_schema_R7_"
                    "outcome_i_bytes_identical_FINAL.md"),
     "3629ef31bdf360b4fbb5860d82d59323bed8dda3e44de02efc99599400337853"),
    ("FINAL 2311", ("requests/20261111-2311_PI_overnight_batch_Q14_A_park_new_questions_account_moves_DR12_forward_"
                    "statement_rebase_floor_S10_merge_R9_rulings_watchdog_rehearsal_packet_FINAL.md"),
     "6edfa1f38c369a7f883ce75a7fdd1fc5e97c1ea41f5cbbfafeaa64cb09e15190"),
    ("DR-7", None, None),             # the adopted DR-7 amendment row: pending
    ("DR-8", None, None),             # the adopted FINAL 1923 item 4 amendment row: pending
    ("DR-9", None, None),             # the adopted FINAL 1951 item 4 amendment row: pending
)
RULE_OBJECT_REFS = ("FINAL 1729", "FINAL 1544")      # not_obtained cut_points, rulebooks and tier_criteria
CROSSFIT_REFS = ("FINAL 1923", "FINAL 1951", "DR-9")  # exactly these for every crossfit_items entry (R10)

NONRULE_REFUSALS = (
    "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R14", "R15", "R16", "R17", "R19",
    "NONRULE_OUTCOME_INPUT",          # the --nonrule-outcome file is missing, changed or malformed (writer)
    "CROSSFIT_PREREQUISITE_UNMET",    # R20
    "S12_PATH_INVALID",               # R21
    "S13_READ_HISTORY_ABSENT", "S13_READ_EVIDENCE_CONTENT", "S13_READ_EVIDENCE_BINDING", "S13_READ_SET",
    "S13_READ_ROWS", "S13_READ_EVIDENCE_PATH",                                              # R22
    "FULL_ONLY_FOLD_READ", "PRODUCER_FILE_MISSING",                                          # R23 (with PRODUCER_*)
    "S13_DATA_SUPPORT_READ_SET", "S13_DATA_SUPPORT_ROWS", "S13_DATA_SUPPORT_CONTENT",
    "S13_DATA_SUPPORT_BINDING",                                                              # R24
    "EXPOSURE_PRIOR", "EXPOSURE_UNKNOWN",                                                    # section 6 item 2
    "CONTAINER_EVIDENCE_INVALID", "STALE_EXECUTION",                                         # R13 (section 5.3)
)


class NonruleRecordError(ProducerReceiptError):
    """A typed refusal of the non-rule pre-freeze record: ``problems`` holds ``(code, detail)`` pairs, each code a
    rule (``R1``...) or one of the typed reasons of :data:`NONRULE_REFUSALS` and :data:`PRODUCER_REFUSALS`."""

    def __init__(self, problems: Sequence[tuple[str, str]], what: str = NONRULE_PREFREEZE) -> None:
        super().__init__(problems, what)


@dataclass(frozen=True)
class NonrulePrefreezeMarker(gating.Marker):
    """O1: the outcome-(ii) marker between ``FROZEN_ENCODERS.json`` and the outcome-(ii) ``FROZEN.json``. Its file is
    the whole record of section 3; ``created_utc`` and ``parent_sha256`` are the record's own. It lives here, not in the
    lock-bound ``provenance/gating.py``, whose ``read_marker(FROZEN)`` requires ``FROZEN_RULES.json`` as the parent."""

    FILE: ClassVar[str] = NONRULE_PREFREEZE
    record: dict[str, Any]

    def validate(self) -> None:
        from cxr_audit.provenance.hashing import is_sha256

        super().validate()
        r = self.record
        if not isinstance(r, dict) or r.get("marker") != self.FILE or r.get("schema_version") != NONRULE_SCHEMA_VERSION:
            raise gating.MarkerInvalid(f"{self.FILE}: wrong or missing marker kind or schema version")
        if (r.get("created_utc"), r.get("parent_sha256")) != (self.created_utc, self.parent_sha256) or not is_sha256(
                self.parent_sha256):
            raise gating.MarkerInvalid(f"{self.FILE}: created_utc or parent_sha256 is missing or not the record's")

    def to_dict(self) -> dict[str, Any]:
        return dict(self.record)


def read_nonrule_marker(root: str | Path) -> NonrulePrefreezeMarker:
    """``NONRULE_PREFREEZE.json`` read as a chain marker: present, readable, of this kind and schema version, and
    linked to ``FROZEN_ENCODERS.json`` by its ``parent_sha256``. It checks the chain only; the record's content is
    :func:`check_nonrule_record`'s."""

    import json

    root = Path(root)
    path = root / NONRULE_PREFREEZE
    if not path.is_file():
        raise gating.MarkerMissing(f"{NONRULE_PREFREEZE} not found in {root}")
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise gating.MarkerInvalid(f"{path}: unreadable marker ({exc})") from exc
    if not isinstance(data, dict):
        raise gating.MarkerInvalid(f"{path}: wrong or missing marker kind")
    marker = NonrulePrefreezeMarker(data, created_utc=data.get("created_utc"), parent_sha256=data.get("parent_sha256"))
    marker.validate()
    parent = root / gating.FROZEN_ENCODERS
    if not parent.is_file():
        raise gating.MarkerMissing(f"{NONRULE_PREFREEZE} requires {gating.FROZEN_ENCODERS} in {root}")
    if marker.parent_sha256 != _sha(parent):
        raise gating.MarkerInvalid(f"{path}: parent hash does not match {gating.FROZEN_ENCODERS}")
    return marker


def write_nonrule_marker(root: str | Path, record: Mapping[str, Any]) -> Path:
    """Write ``NONRULE_PREFREEZE.json`` once with the marker convention (``write_json_atomic``; section 5.1): refuses
    an existing file, a run root with ``FROZEN_RULES.json`` (R5), a missing ``FROZEN_ENCODERS.json`` and a
    ``parent_sha256`` that is not its digest."""

    from cxr_audit.provenance.status import write_json_atomic

    root = Path(root)
    target = root / NONRULE_PREFREEZE
    if target.exists():
        raise FileExistsError(f"{target} exists; freeze markers are immutable")
    if (root / gating.FROZEN_RULES).exists():
        raise gating.MarkerInvalid(f"R5: {gating.FROZEN_RULES} exists in {root}; outcome (ii) has no rule freeze")
    parent = root / gating.FROZEN_ENCODERS
    if not parent.is_file():
        raise gating.MarkerMissing(f"{NONRULE_PREFREEZE} requires {gating.FROZEN_ENCODERS} in {root}")
    marker = NonrulePrefreezeMarker(dict(record), created_utc=record.get("created_utc"),
                                    parent_sha256=record.get("parent_sha256"))
    marker.validate()
    if marker.parent_sha256 != _sha(parent):
        raise gating.MarkerInvalid(f"{NONRULE_PREFREEZE}: parent_sha256 is not the digest of {gating.FROZEN_ENCODERS}")
    return write_json_atomic(target, marker.to_dict())


def run_outcome(root: str | Path) -> str | None:
    """Which chain a run root holds: ``"i"`` (``FROZEN_RULES.json``), ``"ii"`` (``NONRULE_PREFREEZE.json``) or
    ``None`` (neither yet). Both refuse (R5)."""

    root = Path(root)
    rules, nonrule = (root / gating.FROZEN_RULES).exists(), (root / NONRULE_PREFREEZE).exists()
    if rules and nonrule:
        raise gating.MarkerInvalid(f"R5: {root} holds both {gating.FROZEN_RULES} and {NONRULE_PREFREEZE}")
    return "ii" if nonrule else "i" if rules else None


COMPARATOR_DEFERRED = "DEFERRED_O19"      # ruling 010100Z reading 1: the comparator closure waits for O19


@dataclass(frozen=True)
class NonruleBundleMarker(gating.Marker):
    """O8 (ruling 20261112-010100Z, option A): the outcome-(ii) ``FROZEN.json``, with ``marker: "FROZEN.json"`` on disk
    and the fields of ``gating.FrozenBundleMarker``, which ``gating.py`` (S05b-frozen) validates with non-empty
    ``thresholds`` and ``certification``. Its own :meth:`validate`: ``certification`` is exactly ``{}`` (FINAL 1729:
    no rule certification under outcome (ii)); ``thresholds`` is a SHA-256 map that may be empty; ``other`` is a
    non-empty SHA-256 map that binds ``freeze/bundle_inventory.json``. The inventory-dependent rules (an empty
    ``thresholds`` only when the inventory records every in-scope unit's ``thresholds.json`` as absent, and the other
    bundle facts) are :func:`nonrule_bundle_problems`'."""

    FILE: ClassVar[str] = gating.FROZEN
    thresholds: dict[str, str]
    certification: dict[str, str]
    other: dict[str, str]

    def validate(self) -> None:
        super().validate()
        for name, value, empty in (("thresholds", self.thresholds, True), ("other", self.other, False)):
            if not isinstance(value, Mapping) or (not value and not empty) or not all(
                    isinstance(k, str) and isinstance(v, str) and _SHA256.fullmatch(v) for k, v in value.items()):
                raise gating.MarkerInvalid(f"{self.FILE}: {name} must be a{'' if empty else ' non-empty'} map of "
                                           "lower-case SHA-256 digests")
        if self.certification != {}:
            raise gating.MarkerInvalid(f"{self.FILE}: an outcome-(ii) bundle carries no rule certification "
                                       "(certification must be {}; FINAL 1729)")
        if BUNDLE_INVENTORY not in self.other:
            raise gating.MarkerInvalid(f"{self.FILE}: other does not bind {BUNDLE_INVENTORY}")


def nonrule_bundle_problems(root: Path, marker: NonruleBundleMarker) -> list[str]:
    """O8's inventory-dependent rules for an outcome-(ii) ``FROZEN.json`` whose parent is checked: the bound
    ``freeze/bundle_inventory.json`` is unchanged and records ``outcome: "ii"``, the parent digest as
    ``record_sha256``, the record's scope and ``comparator_items: "DEFERRED_O19"``; every in-scope unit's
    ``thresholds.json`` is either bound in ``thresholds`` or listed in ``thresholds_absent``, never both, and nothing
    else is listed absent."""

    from cxr_audit.stageio.layout import Layout

    path = root / BUNDLE_INVENTORY
    if not path.is_file() or _sha(path) != marker.other.get(BUNDLE_INVENTORY):
        return [f"{BUNDLE_INVENTORY} is missing or differs from the digest {gating.FROZEN} binds"]
    try:
        inventory = read_json(path)
    except (OSError, ValueError) as exc:
        return [f"{BUNDLE_INVENTORY} is unreadable ({exc})"]
    if not isinstance(inventory, Mapping):
        return [f"{BUNDLE_INVENTORY} is not a JSON object"]
    scope =_obj(read_nonrule_marker(root).record.get("scope"))
    out = []
    if (inventory.get("outcome"), inventory.get("record_sha256"), inventory.get("comparator_items")) != (
            "ii", marker.parent_sha256, COMPARATOR_DEFERRED):
        out.append(f"{BUNDLE_INVENTORY} does not record outcome (ii), the parent digest and the deferred comparator "
                   "closure")
    if inventory.get("scope") != dict(scope):
        out.append(f"{BUNDLE_INVENTORY} records another scope than {NONRULE_PREFREEZE}")
    layout = Layout(root)
    units = {layout.thresholds(cell, int(seed)).relative_to(root).as_posix()
             for cell, seeds in _obj(scope.get("seeds")).items() for seed in seeds}
    absent = inventory.get("thresholds_absent")
    absent = set(absent) if isinstance(absent, list) and all(isinstance(a, str) for a in absent) else None
    if absent is None or not absent <= units or {u for u in units if u in marker.thresholds} != units - absent:
        out.append(f"every in-scope thresholds.json must be either bound in thresholds or listed in "
                   f"{BUNDLE_INVENTORY} thresholds_absent")
    return out


def _read_outcome_ii_bundle(root: Path) -> NonruleBundleMarker:
    """The outcome-(ii) ``FROZEN.json``: a valid :class:`NonruleBundleMarker` whose ``parent_sha256`` is the digest of
    ``NONRULE_PREFREEZE.json``, itself a valid chain marker, and whose bundle inventory passes
    :func:`nonrule_bundle_problems` (O8 writes it; this reads it)."""

    import json

    path = root / gating.FROZEN
    if not path.is_file():
        raise gating.MarkerMissing(f"{gating.FROZEN} not found in {root}")
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise gating.MarkerInvalid(f"{path}: unreadable marker ({exc})") from exc
    if not isinstance(data, dict) or data.pop("marker", None) != gating.FROZEN:
        raise gating.MarkerInvalid(f"{path}: wrong or missing marker kind")
    try:
        marker = NonruleBundleMarker(**data)
    except TypeError as exc:
        raise gating.MarkerInvalid(f"{path}: fields do not match the NonruleBundleMarker schema ({exc})") from exc
    marker.validate()
    read_nonrule_marker(root)
    if marker.parent_sha256 != _sha(root / NONRULE_PREFREEZE):
        raise gating.MarkerInvalid(f"{path}: parent hash does not match {NONRULE_PREFREEZE}")
    problems = nonrule_bundle_problems(root, marker)
    if problems:
        raise gating.MarkerInvalid(f"{path}: {'; '.join(problems)}")
    return marker


def read_chain_marker(root: str | Path, name: str) -> gating.Marker:
    """O1: the outcome-aware chain reader. Under outcome (ii) (:func:`run_outcome`) ``NONRULE_PREFREEZE.json`` follows
    ``FROZEN_ENCODERS.json`` and ``FROZEN.json`` follows it; every other read, and every read under outcome (i) or
    before either marker exists, is ``gating.read_marker`` unchanged."""

    root = Path(root)
    if name == NONRULE_PREFREEZE:
        run_outcome(root)                                  # R5 before the record is read
        return read_nonrule_marker(root)
    if name == gating.FROZEN and run_outcome(root) == "ii":
        return _read_outcome_ii_bundle(root)
    return gating.read_marker(root, name)


def require_outcome_partition_access(partition: str, root: str | Path, purpose: str = "outcomes") -> tuple[str, ...]:
    """O1: ``gating.require_partition_access`` with the outcome-aware ``validation_select`` purpose
    :data:`ETM_GEOMETRY` for the S15 reference-geometry read. Under outcome (ii) it needs ``PROTOCOL_TAG.json``,
    ``FROZEN_ENCODERS.json`` and ``NONRULE_PREFREEZE.json``; otherwise it is the ``certification`` purpose S15 uses at
    main (``FROZEN_RULES.json``). Every other purpose is ``gating``'s unchanged under outcome (i) and before either
    chain marker exists. Under outcome (ii) (INC-2; schema O1's outcome-aware chain, ``FROZEN_RULES`` |
    ``NONRULE_PREFREEZE``): a role whose gating chain ends at ``FROZEN.json`` (the sealed partitions' ``outcomes``)
    needs the four markers of :data:`OUTCOME_II_CHAIN`, read through :func:`read_chain_marker`; a role whose chain
    reaches ``FROZEN_RULES.json`` and stops there (``validation_gate``, ``certification``) refuses, since outcome (ii)
    never writes it; a role that needs only ``PROTOCOL_TAG.json`` or ``FROZEN_ENCODERS.json`` is gating's unchanged.
    Returns the markers checked."""

    if purpose != ETM_GEOMETRY:
        if run_outcome(root) != "ii":
            return gating.require_partition_access(partition, root, purpose)
        needed = gating.required_markers(partition, purpose)
        if needed and needed[-1] == gating.FROZEN:
            for name in OUTCOME_II_CHAIN:
                read_chain_marker(root, name)
            return OUTCOME_II_CHAIN
        if gating.FROZEN_RULES in needed:
            raise gating.PartitionAccessError(f"{partition} has no {purpose!r} role under outcome (ii): it needs "
                                              f"{gating.FROZEN_RULES}, which outcome (ii) never writes")
        return gating.require_partition_access(partition, root, purpose)
    if partition != "validation_select":
        raise gating.PartitionAccessError(f"{partition} has no {ETM_GEOMETRY!r} role")
    if run_outcome(root) == "ii":
        for name in OUTCOME_II_CHAIN[:3]:
            read_chain_marker(root, name)
        return OUTCOME_II_CHAIN[:3]
    return gating.require_partition_access(partition, root, purpose="certification")


def nonrule_entries(ctx) -> dict[str, str]:
    """The files ``frozen(..., NONRULE_PREFREEZE)`` admits (O5's consumer check): ``locked.products`` and every
    ``file_sha256``-bound ``locked.etm_inputs`` entry of the chain-checked record, with their digests. A run root that
    also holds ``FROZEN_RULES.json`` refuses (R5). The record's content checks are :func:`check_nonrule_record`'s, which
    an outcome-(ii) consumer runs first."""

    if (ctx.root / gating.FROZEN_RULES).exists():
        raise FreezeError(f"R5: {gating.FROZEN_RULES} exists beside {NONRULE_PREFREEZE}")
    locked = _obj(read_nonrule_marker(ctx.root).record.get("locked"))
    out = {rel: _obj(e).get("sha256") for rel, e in _obj(locked.get("products")).items()}
    out |= {rel: _obj(e).get("sha256") for rel, e in _obj(locked.get("etm_inputs")).items()
            if _obj(e).get("binding") == "file_sha256"}
    return out


def _nonrule_recorded_mode(ctx) -> bool:
    """:func:`recorded_mode` of ``NONRULE_PREFREEZE.json``: the chain-checked record binds an unchanged
    ``freeze/nonrule_inventory.json`` whose ``synthetic`` field agrees with the record's ``mode``, and a synthetic record
    binds the current ``SYNTHETIC_RUN.json`` (R12's mode part, run by every stage context)."""

    from cxr_audit.stageio.synthetic import MARKER

    record = read_chain_marker(ctx.root, NONRULE_PREFREEZE).record
    inventory = ctx.root / NONRULE_INVENTORY
    if not inventory.is_file() or _sha(inventory) != _obj(record.get("inventory")).get("sha256"):
        raise FreezeError(f"{NONRULE_PREFREEZE} binds no unchanged {NONRULE_INVENTORY}")
    if record.get("mode") not in ("real", "synthetic"):
        raise FreezeError(f"{NONRULE_PREFREEZE} records no mode")
    recorded = record["mode"] == "synthetic"
    if _obj(read_json(inventory)).get("synthetic") is not recorded:
        raise FreezeError(f"{NONRULE_PREFREEZE} and {NONRULE_INVENTORY} disagree on whether the record is synthetic")
    marker = ctx.root / MARKER
    held = _sha(marker) if recorded and marker.is_file() else None
    if record.get("synthetic_run_sha256") != held:
        raise FreezeError(f"{NONRULE_PREFREEZE}: synthetic_run_sha256 does not match {MARKER}")
    return recorded


# --- the record's derivations (sections 4.1-4.8, 5.3, 6) --------------------------------------------------------------

CROSSFIT_TRACKS = (FITS_COMPLETED_ACCEPTED, "fits_incomplete", "not_run")


def _obj(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _json_or_empty(path: Path) -> Mapping[str, Any]:
    """A JSON object file's content, or ``{}`` when it is missing, unreadable or not an object (the caller refuses)."""

    try:
        return _obj(read_json(path)) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def _utc(value: Any):
    """A ``YYYY-MM-DDTHH:MM:SSZ`` string as a real UTC instant, or ``None`` (R17)."""

    import datetime

    if not isinstance(value, str):
        return None
    try:
        return datetime.datetime.strptime(value, UTC_FORMAT).replace(tzinfo=datetime.UTC)
    except ValueError:
        return None


def _unit(cell: str, seed: int) -> str:
    return f"{cell}/s{seed}"


def _split_unit(unit: str) -> tuple[str, int]:
    cell, seed = unit.rsplit("/s", 1)
    return cell, int(seed)


def decision_pins() -> dict[str, dict[str, str]]:
    """R19's named authorities, name -> ``{ref, sha256}`` in :data:`NONRULE_DECISIONS` order; refuses while any is
    pending (the adopted DR-7, DR-8 and DR-9 rows), so no record is written or admitted before they are pinned."""

    pending = [name for name, ref, sha in NONRULE_DECISIONS if ref is None or sha is None]
    if pending:
        raise NonruleRecordError([("R19", (f"the authorities {pending} are not pinned yet (pending adoption); no "
                                           "record is written or admitted until they are"))])
    return {name: {"ref": str(ref), "sha256": str(sha)} for name, ref, sha in NONRULE_DECISIONS}


def _pairs(refs: Any) -> set[tuple[Any, Any]]:
    return {(_obj(d).get("ref"), _obj(d).get("sha256")) for d in refs} if isinstance(refs, list) else set()


def _git(*args: str) -> str | None:
    import subprocess

    from cxr_audit.config import repo_root

    try:
        done = subprocess.run(["git", *args], cwd=repo_root(), capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _hostname() -> str:
    import socket

    return socket.gethostname()


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``json.loads`` object hook: a duplicated key is refused, never silently resolved to its last value."""

    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicated keys {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


def _evidence_contract_problems(doc: Any) -> list[str]:
    """Section 5.3 "Evidence contract" (schema R14): exactly the five keys, each of its JSON type and valid form;
    ``null``, a wrong type, an empty string or an empty array never passes."""

    if not isinstance(doc, dict) or set(doc) != set(CONTAINER_EVIDENCE_FIELDS):
        return [f"the fields are not exactly {list(CONTAINER_EVIDENCE_FIELDS)}"]
    cid, image, name, utc, argv = (doc[k] for k in CONTAINER_EVIDENCE_FIELDS)
    out = []
    if not (isinstance(cid, str) and re.fullmatch(r"[0-9a-f]{64}", cid)):
        out.append("container_id is not 64 lower-case hex characters")
    if not (isinstance(image, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", image)):
        out.append("image_id is not sha256: and 64 lower-case hex characters")
    if not (isinstance(name, str) and CONTAINER_NAME.fullmatch(name)):
        out.append("container_name is not a Docker container name without the leading /")
    if not (isinstance(utc, str) and UTC_TEXT.fullmatch(utc) and _utc(utc) is not None):
        out.append("inspect_utc is not a YYYY-MM-DDTHH:MM:SSZ real UTC instant")
    if not (isinstance(argv, list) and len(argv) == len(INSPECT_ARGV_HEAD) + 2
            and all(isinstance(a, str) and a for a in argv) and tuple(argv[:3]) == INSPECT_ARGV_HEAD
            and all(key in argv[3] for key in INSPECT_FORMAT_KEYS)):
        out.append(f"inspect_argv is not [{', '.join(INSPECT_ARGV_HEAD)}, <format with "
                   f"{' '.join(INSPECT_FORMAT_KEYS)}>, <target>]")
    elif argv[4] not in (cid, name):
        out.append("the inspect target is neither container_id nor container_name")
    return out


def _evidence_invalid(message: str) -> NonruleRecordError:
    return NonruleRecordError([("CONTAINER_EVIDENCE_INVALID", message)])


def _same_object(a: os.stat_result, b: os.stat_result) -> bool:
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def read_evidence_file(root: str | Path, rel: Any) -> bytes:
    """Section 5.3 "Evidence path admission" (schema R16, integrator ruling 20261111-234900Z), one function for the
    writer and S15 (O5, O6). No content-capable descriptor is ever acquired for an inode the admission has not admitted:
    the exact run-root-relative shape (``re.fullmatch``) before any filesystem call; the run root opened as the anchor
    and ``execution_evidence`` opened ``O_DIRECTORY | O_NOFOLLOW`` relative to it; the leaf PINNED with a metadata-only
    ``O_PATH | O_NOFOLLOW`` descriptor, which cannot read content, and ``fstat``-ed as a regular file with link count
    1; only then the pinned inode reopened for content through ``/proc/self/fd/<pin>`` (it names the descriptor, not the
    leaf, so no later rename or link can redirect it) and re-checked for the pin's device, inode and link count 1; its
    bytes read once. A symlink at the leaf or at ``execution_evidence``, a hard-link alias (also one swapped in during
    the admission), a FIFO or a traversal therefore refuses with at most a metadata-only pin of anything behind it.
    Every failure is ``CONTAINER_EVIDENCE_INVALID``; without ``O_PATH``, ``dir_fd`` or ``/proc/self/fd`` it refuses
    (never a fallback to an open by name)."""

    if not (isinstance(rel, str) and EVIDENCE_PATH_SHAPE.fullmatch(rel)):
        raise _evidence_invalid(f"the container evidence path is not exactly {EXECUTION_EVIDENCE}/<64 lower-case "
                                "hex>.json relative to the run root (refused before any filesystem call)")
    if not LINK_SAFE_OPEN:
        raise _evidence_invalid("this platform has no metadata-only, non-following, directory-anchored open (O_PATH, "
                                "O_NOFOLLOW, O_DIRECTORY, dir_fd): the evidence is refused, never opened by name")
    if not Path(PROC_FD).is_dir():
        raise _evidence_invalid(f"{PROC_FD} is not available (no /proc in this container): the pinned evidence cannot "
                                "be reopened, and it is never opened by name")
    folder, leaf = rel.split("/")
    fds: list[int] = []
    try:
        fds.append(os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW))
        fds.append(os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fds[0]))
        if not stat.S_ISDIR(os.fstat(fds[1]).st_mode):
            raise _evidence_invalid(f"{folder} is not a real directory (a link or another file type)")
        fds.append(os.open(leaf, os.O_PATH | os.O_NOFOLLOW, dir_fd=fds[1]))       # metadata only: cannot read content
        pinned = os.fstat(fds[2])
        if not (stat.S_ISREG(pinned.st_mode) and pinned.st_nlink == 1):
            raise _evidence_invalid(f"{rel} is not a regular file with link count 1 (a link, an alias or another file "
                                    "type); refused at its metadata-only pin, never opened for content")
        fds.append(os.open(f"{PROC_FD}/{fds[2]}", os.O_RDONLY))                  # the pinned inode, not the name
        opened = os.fstat(fds[3])
        if not (_same_object(opened, pinned) and stat.S_ISREG(opened.st_mode) and opened.st_nlink == 1):
            raise _evidence_invalid(f"{rel} changed during its admission (the pinned inode was unlinked, replaced or "
                                    "linked again); refused before any byte is read")
        chunks = []
        while chunk := os.read(fds[3], 1 << 16):
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as exc:
        raise _evidence_invalid(f"the container evidence could not be admitted ({exc.strerror})") from None
    finally:
        for fd in reversed(fds):
            os.close(fd)


def container_image_id(root: str | Path, path: Any, sha256: str | None) -> tuple[str, str]:
    """Section 5.3 "Container image id" (schema R13 option A, narrowed in R14, admission in R15 and R16; ruling
    20261111-224400Z item 1): the host launcher's ``docker inspect`` evidence file, given as the run-root-relative path
    ``execution_evidence/<container_id>.json`` with its SHA-256, is admitted by :func:`read_evidence_file`; then its
    bytes hash to the given digest, it follows the evidence contract, its file name is its ``container_id``, and the
    measured hostname is the first 12 characters of that id (Docker's default hostname). This proves the file was made
    for this container; ``image_id`` is the host launcher's statement, trusted as written (the accepted residual pending
    the PI's Q15). Returns ``(image_id, evidence SHA-256)``; every failure is ``CONTAINER_EVIDENCE_INVALID``. The host
    producer of the file is run-plan item RP-3 and is not built here."""

    import hashlib
    import json

    if not path or not sha256:
        raise _evidence_invalid("the container evidence and its SHA-256 are required inputs (--image-evidence, "
                                "--image-evidence-sha256)")
    data = read_evidence_file(root, path)
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise _evidence_invalid("the container evidence's bytes do not hash to the given SHA-256")
    try:
        doc = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
    except ValueError as exc:
        raise _evidence_invalid(f"the container evidence is not JSON with unique keys ({exc})") from None
    problems = _evidence_contract_problems(doc)
    if problems:
        raise _evidence_invalid(f"the container evidence breaks the evidence contract: {'; '.join(problems)}")
    cid = doc["container_id"]
    if path != f"{EXECUTION_EVIDENCE}/{cid}.json":
        raise _evidence_invalid(f"the evidence file name is not its container_id ({EXECUTION_EVIDENCE}/<container_id>"
                                ".json)")
    if _hostname() != cid[:12]:
        raise _evidence_invalid("the measured hostname is not the first 12 characters of container_id: the evidence "
                                "was made for another container")
    return doc["image_id"], digest


def etm_effective_config(ctx) -> dict[str, Any]:
    """The effective ETM configuration S15 would use (section 5.3): input normalization, the ETM constants of
    ``etm/core.py`` and the frozen head order. The writer and the S15 gate hash it with the same function."""

    from cxr_audit.config import load_v4
    from cxr_audit.etm import core

    return {"input": load_v4("models")["input"], "etm": {n: getattr(core, n) for n in ETM_CONSTANTS},
            "heads": list(_expected_heads(ctx))}


def measure_code(ctx, image_evidence: str | None, image_evidence_sha256: str | None) -> dict[str, Any]:
    """The running execution identity, measured, never taken from the caller (section 5.3 "Who measures"):
    ``git rev-parse HEAD`` and an empty ``git status --porcelain`` of ``repo_root()``, the cross-checked container
    evidence's image id and digest, the SHA-256 of ``repo_root()/uv.lock`` and :func:`etm_effective_config`'s hash. A
    tree that cannot be measured or is dirty refuses (``STALE_EXECUTION``)."""

    from cxr_audit.config import repo_root
    from cxr_audit.provenance.hashing import sha256_json

    image_id, evidence_sha256 = container_image_id(ctx.root, image_evidence, image_evidence_sha256)
    head, status = _git("rev-parse", "HEAD"), _git("status", "--porcelain")
    commit = head.strip() if head is not None else ""
    if status is None or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise NonruleRecordError([("STALE_EXECUTION", ("the code commit or the tree state could not be measured (git "
                                                       "rev-parse HEAD, git status --porcelain)"))])
    if status.strip():
        raise NonruleRecordError([("STALE_EXECUTION", ("the source tree is dirty (git status --porcelain is not empty); "
                                                       "the record needs dirty = false"))])
    lock = repo_root() / "uv.lock"
    if not lock.is_file():
        raise NonruleRecordError([("STALE_EXECUTION", "repo_root()/uv.lock is missing")])
    return {"code_commit": commit, "dirty": False, "image_id": image_id, "image_evidence_sha256": evidence_sha256,
            "uv_lock_sha256": _sha(lock), "etm_effective_config_sha256": sha256_json(etm_effective_config(ctx))}


def nonrule_outcome_input(options: Mapping[str, Any]) -> dict[str, Any]:
    """The writer's one person-supplied input (ruling 20261111-224400Z reading 3): ``--nonrule-outcome`` with
    ``--nonrule-outcome-sha256``, a JSON object of exactly ``determination``, ``w1_w4_acceptance``, ``crossfit_track``
    and ``scope_records``. The derived sets of section 4 are never taken from it."""

    import hashlib
    import json

    def bad(message: str) -> NonruleRecordError:
        return NonruleRecordError([("NONRULE_OUTCOME_INPUT", message)])

    path, digest = options.get("nonrule_outcome"), options.get("nonrule_outcome_sha256")
    if not path or not digest:
        raise bad("--nonrule-outcome and --nonrule-outcome-sha256 are required")
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise bad(f"the outcome input is unreadable ({exc})") from None
    if hashlib.sha256(data).hexdigest() != digest:
        raise bad("the outcome input's bytes do not hash to --nonrule-outcome-sha256")
    try:
        doc = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
    except ValueError as exc:
        raise bad(f"the outcome input is not JSON ({exc})") from None
    if not isinstance(doc, dict) or set(doc) != set(NONRULE_OUTCOME_FIELDS):
        raise bad(f"the outcome input's fields are not exactly {list(NONRULE_OUTCOME_FIELDS)}")
    if not isinstance(doc["scope_records"], list) or not isinstance(doc["w1_w4_acceptance"], list) \
            or doc["crossfit_track"] not in CROSSFIT_TRACKS or not isinstance(doc["determination"], dict):
        raise bad("scope_records or w1_w4_acceptance is not a list, crossfit_track is unknown, or determination is "
                  "not an object")
    return doc


def nonrule_scope(ctx, scope_records: Sequence[Mapping[str, Any]]) -> Scope:
    """Section 4.3 (Q2 = A): :func:`planned_scope` minus the union of every scope record's ``removes`` (cells, seeds
    per cell, heads)."""

    planned = planned_scope(ctx)
    cells: set[str] = set()
    seeds: dict[str, set[int]] = {}
    heads: set[str] = set()
    for record in scope_records:
        removes = _obj(record).get("removes")
        _require(isinstance(removes, Mapping), "a scope record names no removals")
        cells.update(removes.get("cells") or ())
        for cell, removed in _obj(removes.get("seeds")).items():
            seeds.setdefault(cell, set()).update(int(s) for s in removed)
        heads.update(removes.get("heads") or ())
    kept = {c: tuple(s for s in ss if s not in seeds.get(c, set())) for c, ss in planned.seeds.items() if c not in cells}
    return Scope(planned.source, {c: ss for c, ss in kept.items() if ss},
                 tuple(h for h in planned.heads if h not in heads), tuple(c for c in planned.etm_cells if c not in cells))


def _scope_dict(scope: Scope, scope_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"source": scope.source, "seeds": {c: list(s) for c, s in scope.seeds.items()}, "heads": list(scope.heads),
            "etm_cells": list(scope.etm_cells), "scope_records": [dict(r) for r in scope_records]}


def _names_path(doc: Any, path: str, cell: str, seed: int) -> bool:
    """Whether an S12 receipt names ``path`` for this unit: the full-train-only receipt by ``s12_path``, the joint
    ``transition_fit.json`` by having none (its producer history is checked by its own route)."""

    if not isinstance(doc, Mapping) or (doc.get("stage"), doc.get("cell"), doc.get("seed")) != ("S12", cell, seed):
        return False
    return doc.get("s12_path") == FULL_TRAIN_ONLY if path == FULL_TRAIN_ONLY else "s12_path" not in doc


def s12_paths_of(ctx, scope: Scope, crossfit_track: str) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str]]]:
    """Section 4.1 "Which path" (FINAL 1923; R20, R21): per retained cell and seed the S12 path its receipt names, as
    ``{path, path_evidence: {path, sha256}}``, decided from the evidence, never from which files are missing; and the
    problems: no path's products (``CROSSFIT_PREREQUISITE_UNMET``), both receipts, a receipt that does not name its
    path, the joint path outside the primary cell and seed 17 or without an accepted cross-fit track, the full-train-only
    path beside joint S12 products or for the primary unit whose cross-fit finished and was accepted
    (``S12_PATH_INVALID``)."""

    from cxr_audit.stageio.fitting import FULL_TRAIN_ONLY_RECEIPT, S12_JOINT_RECEIPT
    from cxr_audit.stageio.stability import primary_cell

    primary = (primary_cell(), PRIMARY_SEED)
    paths: dict[str, dict[str, Any]] = {}
    out: list[tuple[str, str]] = []
    for cell, seeds in scope.seeds.items():
        for seed in seeds:
            unit = _unit(cell, seed)
            sdir = ctx.layout.transition(cell, seed, "full").parent.parent
            joint, only = sdir / S12_JOINT_RECEIPT, sdir / FULL_TRAIN_ONLY_RECEIPT
            if joint.exists() and only.exists():
                out.append(("S12_PATH_INVALID", f"{unit}: both S12 receipts exist; one unit never holds both paths"))
                continue
            if not joint.exists() and not only.exists():
                out.append(("CROSSFIT_PREREQUISITE_UNMET", (f"{unit}: neither S12 path's products exist (FINAL 1923 "
                                                            "item 3); its ETM results are the typed NE of this "
                                                            "refusal")))
                continue
            path, evidence = (JOINT, joint) if joint.exists() else (FULL_TRAIN_ONLY, only)
            try:
                doc = read_json(evidence)
            except (OSError, ValueError) as exc:
                out.append(("S12_PATH_INVALID", f"{unit}: {_rel(ctx, evidence)} is unreadable ({exc})"))
                continue
            if not _names_path(doc, path, cell, seed):
                out.append(("S12_PATH_INVALID", (f"{unit}: {_rel(ctx, evidence)} does not name the {path} path of "
                                                 "this cell and seed")))
                continue
            if path == JOINT and ((cell, seed) != primary or crossfit_track != FITS_COMPLETED_ACCEPTED):
                out.append(("S12_PATH_INVALID", (f"{unit}: the joint path applies only to the primary cell "
                                                 f"{primary[0]} seed {PRIMARY_SEED} with crossfit_track "
                                                 f"{FITS_COMPLETED_ACCEPTED} (FINALs 0804, 1923)")))
                continue
            if path == FULL_TRAIN_ONLY:
                mixed = [_rel(ctx, p) for p in (*(ctx.layout.transition(cell, seed, f) for f in FITS[1:]),
                                                *(ctx.layout.transition(cell, seed, f) for f in MAPPER_FITS))
                         if p.exists()]
                if mixed or ((cell, seed) == primary and crossfit_track == FITS_COMPLETED_ACCEPTED):
                    out.append(("S12_PATH_INVALID", (f"{unit}: full_train_only while the joint path applies (joint "
                                                     f"products {mixed}, or the primary unit's cross-fit finished and "
                                                     "was accepted; FINAL 1923 item 1)")))
                    continue
            paths[unit] = {"path": path, "path_evidence": {"path": _rel(ctx, evidence), "sha256": _sha(evidence)}}
    return paths, out


@dataclass(frozen=True)
class NonruleProduct:
    """One derived ``locked.products`` item (section 4.1): its :class:`Item` (path and writer-time check), class,
    producer, cross-fit dependence, unit, and for a latent table the partition whose gate guards its hashing."""

    item: Item
    product_class: str
    producer: str
    crossfit_dependent: bool
    unit: str
    partition: str | None = None

    def entry(self, sha256: str) -> dict[str, Any]:
        return {"sha256": sha256, "product_class": self.product_class, "producer": self.producer,
                "crossfit_dependent": self.crossfit_dependent}


def _unit_products(ctx, cell: str, seed: int, path: str, parts: Sequence[str]) -> list[NonruleProduct]:
    """The section 4.1 table for one unit and S12 path: the joint path locks every class (with the decision and
    threshold inputs of ``rules_items``, the S13 report and its read evidence); the full-train-only path locks the full
    transition, its full reconstructions and the data-support-only S13 report (its full decision inputs are verified by
    the section 4.7 route, never locked)."""

    from cxr_audit.stageio.fitting import S13_READ_EVIDENCE

    L, unit = ctx.layout, _unit(cell, seed)
    _, s12, s13 = receipts_of(ctx, cell, seed)
    out: list[NonruleProduct] = []

    def add(target: Path, klass: str, producer: str, dependent: bool, check=None) -> None:
        out.append(NonruleProduct(Item(_rel(ctx, target), "products", check), klass, producer, dependent, unit))

    add(L.transition(cell, seed, "full"), "full_transition", "S12", False, _check_transition)
    add(L.reconstructed(cell, seed, "train_mapper_full"), "full_reconstruction", "S12", False)
    for part in parts:
        add(L.reconstructed(cell, seed, part), "full_reconstruction", "S12", False)
    if path == FULL_TRAIN_ONLY:
        add(s13, "s13_data_support_report", "S13", False, _check_stage("S13", cell, seed))
        return out
    for fit in FITS[1:]:
        add(L.transition(cell, seed, fit), "crossfit_transition", "S12", True, _check_transition)
    for fit in MAPPER_FITS:
        add(L.transition(cell, seed, fit), "mapper_transition", "S12", False, _check_transition)
    add(s12, "s12_receipt", "S12", True, _check_s12(ctx, cell, seed))
    add(L.reconstructed(cell, seed, "train_oof"), "oof_reconstruction", "S12", True)
    add(L.reconstructed(cell, seed, "train_encoder_conditional"), "encoder_conditional_reconstruction", "S12", False)
    for cohort in MAPPER_COHORTS[1:]:
        add(L.reconstructed(cell, seed, cohort), "mapper_reconstruction", "S12", False)
    for part in parts:
        add(L.reconstructed(cell, seed, f"{part}_ens"), "ensemble_reconstruction", "S12", True)
    tables = [*((f"fold{k}", "train") for k in FOLDS), ("full", "train"), *((f, p) for p in parts for f in FITS)]
    # The decision and threshold items are built for FROZEN_RULES.json's "transitions" map; here they are bound in the
    # record's one "products" map, so their group is rebound (INC-2 FIX7: resolve() keys bound[] by the item's group).
    decisions = decision_input_items(ctx, cell, seed, parts)
    for (fit, part), k in zip(tables, range(0, len(decisions), 3), strict=True):
        klass = "full_decision_input" if fit == "full" else "oof_decision_input"
        out += [NonruleProduct(replace(it, group="products"), klass, "S11", fit != "full", unit, part)
                for it in decisions[k:k + 3]]
    skip = {it.rel for it in decisions}
    remaining = [(f, p) for f, p in THRESHOLD_READS if _rel(ctx, latent_files(ctx, cell, seed, f, p)[0]) not in skip]
    thresholds = threshold_input_items(ctx, cell, seed, skip)
    for (fit, part), k in zip(remaining, range(0, len(thresholds), 3), strict=True):
        out += [NonruleProduct(replace(it, group="products"), "threshold_input", "S11", fit != "full", unit, part)
                for it in thresholds[k:k + 3]]
    add(s13, "s13_receipt", "S13", True, _check_stage("S13", cell, seed))
    add(L.crossfit(cell, seed) / S13_READ_EVIDENCE, "s13_read_evidence", "S13", True)
    return out


def nonrule_products(ctx, scope: Scope, paths: Mapping[str, Mapping[str, Any]]) -> dict[str, NonruleProduct]:
    """``locked.products`` derived for every unit whose S12 path was decided, keyed by run-root path, with the planned
    partitions re-derived behind fresh latents gates (:func:`s12_partitions`, once per unit)."""

    out: dict[str, NonruleProduct] = {}
    for cell, seeds in scope.seeds.items():
        for seed in seeds:
            info = paths.get(_unit(cell, seed))
            if info is None:
                continue
            parts = s12_partitions(ctx, cell, seed, "freeze_construction")
            for product in _unit_products(ctx, cell, seed, info["path"], parts):
                out[product.item.rel] = product
    return out


def _joint_only_rels(ctx, cell: str, seed: int) -> set[str]:
    """The run-root paths only the joint path produces for one unit (the cross-fit items of a full-train-only unit)."""

    parts = s12_partitions(ctx, cell, seed, "freeze_construction")
    joint = {p.item.rel for p in _unit_products(ctx, cell, seed, JOINT, parts)}
    return joint - {p.item.rel for p in _unit_products(ctx, cell, seed, FULL_TRAIN_ONLY, parts)}


def decoder_entries(ctx, paths: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    """``locked.decoders``: per joint-path receipt its file digest and the canonical-JSON digests of its decoder specs
    and calibrators; none for a full-train-only unit."""

    from cxr_audit.provenance.hashing import sha256_json

    out = {}
    for info in paths.values():
        rel = info["path_evidence"]["path"]
        if info["path"] != JOINT or not (ctx.root / rel).is_file():
            continue
        doc = _obj(read_json(ctx.root / rel))
        out[rel] = {"file_sha256": _sha(ctx.root / rel), "decoder_spec_sha256": sha256_json(doc.get("decoders")),
                    "calibrators_sha256": sha256_json(doc.get("calibrators"))}
    return out


def _etm_input_specs(ctx, scope: Scope) -> list[tuple[Path, str, str]]:
    """The single-file run-root S15 reads of section 4.2 that ``locked.products`` does not bind, as
    ``(path, role, partition)``; the sealed ``validation_select`` geometry is :func:`etm_input_entries`'s."""

    from cxr_audit.stageio import selection
    from cxr_audit.stageio.common import DATASET
    from cxr_audit.stageio.inputs import FIT_FILES

    L = ctx.layout
    specs = [(L.contract(DATASET, "manifest"), "master_manifest", "na"),
             (L.contract(DATASET, "allocations_manifest"), "allocations_manifest", "na"),
             (L.contract(DATASET, "allocations"), "allocations", "train"),
             (L.outcome(DATASET, "reference_geometry", "train"), "reference_geometry", "train")]
    if any(c in selection.factorial_cells() for c in scope.etm_cells):
        specs.append((ctx.root / selection.SELECTION_PATH, "s06_selection", "na"))
    roles = ("checkpoint_weights", "checkpoint_sidecar", "fit_record")
    for cell in scope.etm_cells:
        fit_dir = L.fit_dir(_expected_slot(ctx, cell, PRIMARY_SEED, "full"))
        specs += [(fit_dir / name, role, "na") for name, role in zip(FIT_FILES, roles, strict=True)]
    return specs


def etm_input_entries(ctx, scope: Scope) -> dict[str, dict[str, Any]]:
    """``locked.etm_inputs`` as found now (section 4.2): every present single-file read of :func:`_etm_input_specs`
    and every file under the ``train`` and ``validation_select`` ETM canvas caches, each by its file digest; and the
    sealed ``validation_select`` reference geometry by the digest the master manifest records for it, never opened,
    stat-ed or hashed here (Q1 = A, Phase A)."""

    from cxr_audit.stageio.common import DATASET

    L, out = ctx.layout, {}

    def file_entry(path: Path, role: str, partition: str) -> None:
        if path.is_file():
            out[_rel(ctx, path)] = {"sha256": _sha(path), "role": role, "partition": partition,
                                    "binding": "file_sha256"}

    for path, role, partition in _etm_input_specs(ctx, scope):
        file_entry(path, role, partition)
    for part in ("train", "validation_select"):
        cache = L.etm_canvas_dir(DATASET, part)
        for path in sorted(cache.rglob("*")) if cache.is_dir() else ():
            file_entry(path, "etm_canvas", part)
    manifest = L.contract(DATASET, "manifest")
    man = _obj(read_json(manifest)) if manifest.is_file() else {}
    sealed = L.outcome(DATASET, "reference_geometry", "validation_select")
    recorded = _obj(_obj(_obj(man.get("partition_files")).get("validation_select")).get(sealed.name)).get("sha256")
    if recorded is not None:
        out[_rel(ctx, sealed)] = {"sha256": recorded, "role": "reference_geometry", "partition": "validation_select",
                                  "binding": "manifest_recorded_sha256"}
    return out


def repo_input_entries() -> dict[str, dict[str, str]]:
    """``locked.repo_inputs`` (ruling 20261111-224400Z reading 4): every repository file under the ``configs/**`` and
    ``registry/**`` reads :data:`~cxr_audit.stageio.evaluation.ETM_READS` declares, bound under the protocol tag."""

    from cxr_audit.config import repo_root
    from cxr_audit.stageio.evaluation import ETM_READS, ETM_REPO

    repo, out = repo_root(), {}
    for row in ETM_READS:
        if not (row.path.startswith(ETM_REPO) and row.path.endswith("/**")):
            continue
        top = repo / row.path.removeprefix(ETM_REPO).removesuffix("/**")
        for path in sorted(top.rglob("*")) if top.is_dir() else ():
            if path.is_file():
                out[path.relative_to(repo).as_posix()] = {"sha256": _sha(path), "bound_by": "protocol_tag"}
    return out


def encoder_keys(ctx, scope: Scope, paths: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """Section 4.4: the native fit ids of the authenticated slots: each ETM cell's seed-17 full slot, every slot of a
    joint-path unit and the full slot of a full-train-only unit."""

    keys = {_expected_slot(ctx, cell, PRIMARY_SEED, "full") for cell in scope.etm_cells}
    for unit, info in paths.items():
        cell, seed = _split_unit(unit)
        keys |= {_expected_slot(ctx, cell, seed, f) for f in (FITS if info["path"] == JOINT else ("full",))}
    return keys


def _s07_alias(key: str) -> bool:
    """An S07 id of a factorial cell's selection-seed slot, which no S07 alias may stand in for (section 4.4, R11)."""

    from cxr_audit.stageio import selection

    m = re.fullmatch(r"S07-([a-z0-9_]+)-s([0-9]+)", key)
    return m is not None and m[1] in selection.factorial_cells() and int(m[2]) == selection.selection_seed()


def rule_product_files(ctx, kept: Scope) -> dict[str, dict[str, Any]]:
    """Section 4.5 (Q5 = B): every rule-product file present now, from the finite set of the planned scope (the
    discovery artifacts and ``discovery.json`` of every unit, and the stability items) plus every file under the S14
    output roots ``rules/`` and ``granules/``; each ``NOT_OBTAINED``, ``use: never``, ``in_scope`` false when a scope
    record removed its unit. Nothing is parsed or deleted."""

    from cxr_audit.stageio.fitting import rulebook_dirs

    def finite(scope: Scope) -> tuple[set[str], list[str]]:
        rels: set[str] = set()
        dirs: list[str] = []
        for cell, seed, head, kind in scope.units():
            rdir, gdir = rulebook_dirs(ctx, cell, seed, head, kind)
            rels |= {_rel(ctx, p) for p in (*discovery_artifacts(rdir, gdir, kind), rdir / "discovery.json")}
            dirs += [_rel(ctx, rdir), _rel(ctx, gdir)]
        return rels | {it.rel for it in stability_items(ctx, scope)}, dirs

    planned, _ = finite(planned_scope(ctx))
    kept_rels, kept_dirs = finite(kept)
    present = {rel for rel in planned if (ctx.root / rel).is_file()}
    for top in (ctx.root / "rules", ctx.root / "granules"):
        if top.is_dir():
            present |= {_rel(ctx, p) for p in top.rglob("*") if p.is_file()}
    return {rel: {"sha256": _sha(ctx.root / rel), "status": NONRULE_NOT_OBTAINED,
                  "in_scope": rel in kept_rels or any(rel.startswith(d + "/") for d in kept_dirs), "use": "never"}
            for rel in sorted(present)}


def absent_at_write(ctx, etm_cells: Sequence[str]) -> list[str]:
    """Section 6: the run-root paths the writer checks absent, recorded as ``ordering.absent_at_write``."""

    out = [gating.FROZEN_RULES, gating.FROZEN]
    for cell in etm_cells:
        base = _rel(ctx, ctx.layout.etm(cell, PRIMARY_SEED))
        out += [f"{base}/etm.json", f"{base}/operators.npz", f"{base}/attempts/"]
    return out


EXPOSURE_COUNTS = ("attempt_entries", "s15_stage_records", "stage_records_citing_validation_select_geometry",
                   "incomplete_stage_folders")


def s15_exposure_folders(ctx, etm_cells: Sequence[str]) -> tuple[list[Path], int]:
    """The S15 folders the exposure audit scans, never narrowed by the scope (Codex INC-1 finding 2): the seed-17
    folder of every planned ETM cell (:func:`planned_scope`) and of every cell in ``etm_cells``, and every existing
    ``etm/<cell>/seed<n>`` folder of the run root. Also the number of entries under ``etm/`` that are not such a
    folder (a file, a dangling link, or a name other than ``seed<n>``), which the audit counts as incomplete evidence.
    The ``etm`` namespace itself is tested with ``lstat`` first (Codex FIX1 fix-check finding 1): a link that does not
    resolve to a directory, or any other non-directory there, is incomplete evidence, never a clean absence. A link
    that resolves to a directory is scanned as one, at every level. An ``OSError`` anywhere in the walk, the namespace's
    own metadata probes included (Codex INC-2 finding 5), is incomplete evidence too."""

    L = ctx.layout
    cells = dict.fromkeys([*planned_scope(ctx).etm_cells, *etm_cells])
    folders = {L.etm(c, PRIMARY_SEED) for c in cells}
    unknown = 0
    base = ctx.root / "etm"
    try:
        if (base.is_symlink() or base.exists()) and not base.is_dir():
            unknown += 1
        elif base.is_dir():
            for cell_dir in base.iterdir():
                if not cell_dir.is_dir():
                    unknown += 1
                    continue
                for seed_dir in cell_dir.iterdir():
                    if seed_dir.is_dir() and re.fullmatch(r"seed[0-9]+", seed_dir.name):
                        folders.add(seed_dir)
                    else:
                        unknown += 1
    except OSError:                          # an unreadable namespace is incomplete evidence (reviewer 2 FIX2 N2)
        unknown += 1
    return sorted(folders), unknown


def exposure_evidence(ctx, etm_cells: Sequence[str]) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Section 6 item 2 at write time: attempt entries, S15 outputs and S15 stage records of every S15 folder of the
    run root (:func:`s15_exposure_folders`: every planned ETM cell, every cell of ``etm_cells`` and every existing
    ``etm/<cell>/seed<n>`` folder, whatever the narrowed scope), and every stage record in the run root whose text
    names the ``validation_select`` geometry path, refuse as ``EXPOSURE_PRIOR``; an S15 folder with content but no
    stage record, an empty ``attempts/`` folder, an unknown entry under ``etm/`` or an unreadable stage record as
    ``EXPOSURE_UNKNOWN``. Bounded observations, not an atomic snapshot."""

    from cxr_audit.stageio.common import DATASET

    L = ctx.layout
    geometry = _rel(ctx, L.outcome(DATASET, "reference_geometry", "validation_select"))
    counts = dict.fromkeys(EXPOSURE_COUNTS, 0)
    outputs: list[str] = []
    folders, counts["incomplete_stage_folders"] = s15_exposure_folders(ctx, etm_cells)
    for folder in folders:
        try:
            outputs += [_rel(ctx, folder / n) for n in ("etm.json", "operators.npz") if (folder / n).exists()]
            attempts = folder / "attempts"
            if attempts.exists():
                found = [p for p in attempts.rglob("*") if p.is_file()] if attempts.is_dir() else [attempts]
                counts["attempt_entries"] += len(found)
                counts["incomplete_stage_folders"] += not found
            if (folder / "stage_record.json").exists():
                counts["s15_stage_records"] += 1
            elif folder.is_dir() and any(folder.iterdir()):
                counts["incomplete_stage_folders"] += 1
        except OSError:                      # an unreadable S15 folder is incomplete evidence (reviewer 2 FIX2 N2)
            counts["incomplete_stage_folders"] += 1
    try:
        records = sorted(ctx.root.rglob("stage_record.json"))
    except OSError:
        records = []
        counts["incomplete_stage_folders"] += 1
    for record in records:
        try:
            text = record.read_text(encoding="utf-8")
        except (OSError, ValueError):
            counts["incomplete_stage_folders"] += 1
            continue
        counts["stage_records_citing_validation_select_geometry"] += geometry in text
    problems = []
    if outputs or any(counts[k] for k in EXPOSURE_COUNTS[:3]):
        problems.append(("EXPOSURE_PRIOR", f"S15 outputs {outputs} or prior-exposure evidence {counts} exist"))
    elif counts["incomplete_stage_folders"]:
        problems.append(("EXPOSURE_UNKNOWN", (f"the exposure evidence is incomplete ({counts}); the case goes to the "
                                              "PI")))
    return {**counts, "result": "NO_PRIOR_EXPOSURE" if not problems else problems[0][0]}, problems


# --- history checks of the locked products' producers (section 4.1 "History checks"; R22-R24) ------------------------

def _bindings(ctx) -> dict[str, Any]:
    """The D-bound master and allocations manifests (``locked.etm_inputs``), parsed, for the S13 receipt checks."""

    from cxr_audit.stageio.common import DATASET

    L = ctx.layout
    manifest, allocations = L.contract(DATASET, "manifest"), L.contract(DATASET, "allocations_manifest")
    return {"manifest": read_json(manifest) if manifest.is_file() else None,
            "alloc_manifest": read_json(allocations) if allocations.is_file() else None,
            "allocations": _rel(ctx, L.contract(DATASET, "allocations")),
            "b_name": L.outcome(DATASET, "B", "train").name}


def _receipt_binding_problems(reads: Mapping[str, Any], bind: Mapping[str, Any]) -> list[str]:
    """The recorded train B and allocations receipts of an S13 report against the D-bound bindings: the master
    manifest's digest and its train B entry, and the allocations receipt's file, file digest and manifest digests."""

    from cxr_audit.provenance.hashing import sha256_json
    from cxr_audit.stageio.common import DATASET
    from cxr_audit.stageio.contract import MANIFEST_DIGEST_ENCODING

    man, am = bind["manifest"], bind["alloc_manifest"]
    if not isinstance(man, Mapping) or not isinstance(am, Mapping):
        return ["the D-bound master or allocations manifest is missing or not an object"]
    out = []
    entry = _obj(_obj(_obj(man.get("partition_files")).get("train")).get(bind["b_name"]))
    expected_b = {"dataset": DATASET, "manifest": {"digest": sha256_json(man), "encoding": MANIFEST_DIGEST_ENCODING},
                  "payload": {"file": bind["b_name"], "sha256": entry.get("sha256"),
                              "ordered_row_sha256": entry.get("ordered_row_sha256")}}
    b = _obj(reads.get("b"))
    if not entry or {k: b.get(k) for k in expected_b} != expected_b:
        out.append("its train B receipt differs from the D-bound master manifest's binding")
    receipts = _obj(reads.get("allocations")).get("receipts")
    r = _obj(receipts[0]) if isinstance(receipts, list) and len(receipts) == 1 else {}
    expected_a = {"source": "allocations", "file": bind["allocations"], "file_sha256": am.get("file_sha256"),
                  "manifest_sha256_json": sha256_json(man), "allocation_manifest_sha256_json": sha256_json(am)}
    if {k: r.get(k) for k in expected_a} != expected_a:
        out.append("its allocations receipt differs from the D-bound master and allocations manifest bindings")
    return out


def _rows_agree(rows: Mapping[str, Any], b: Mapping[str, Any], alloc: Mapping[str, Any], n: Any) -> bool:
    selected = [rows.get("ordered_row_sha256"), b.get("selected_ordered_row_sha256"),
                alloc.get("selected_ordered_row_sha256")]
    return selected[0] is not None and all(s == selected[0] for s in selected) and rows.get("rows") == n


def s13_read_evidence_problems(ctx, cell: str, seed: int, digests: Mapping[str, str], bind: Mapping[str, Any], *,
                               run_id: str, parent_sha256: str) -> list[tuple[str, str]]:
    """R22 (section 4.6) for a joint-path unit: ``semantic_gate.reads.json`` present, its fields, constants, unit and
    derived paths, a report without ``producer`` or ``producer_reads``, its binding to the current and locked report
    bytes, to the record's parent and to the record's run id, exactly the three reads, its ``train_oof`` digest against
    the locked ``oof_reconstruction``, its row counts and selected-row digests, and its B and allocations receipts
    against the D-bound bindings. ``digests`` are the locked products' digests."""

    from cxr_audit.stageio.common import DATASET
    from cxr_audit.stageio.fitting import (
        S13_READ_EVIDENCE,
        S13_READ_EVIDENCE_PRODUCER,
        S13_READ_EVIDENCE_SCHEMA,
    )

    L = ctx.layout
    gate, path = L.crossfit(cell, seed) / "semantic_gate.json", L.crossfit(cell, seed) / S13_READ_EVIDENCE
    gate_rel, oof_rel = _rel(ctx, gate), _rel(ctx, L.reconstructed(cell, seed, "train_oof"))
    where = f"{_unit(cell, seed)}: {_rel(ctx, path)}"
    if not path.is_file():
        return [("S13_READ_HISTORY_ABSENT", (f"{where} is missing: the joint S13 report has no producer-time read "
                                             "evidence (a legacy report is refused)"))]
    try:
        ev, report = read_json(path), read_json(gate)
    except (OSError, ValueError) as exc:
        return [("S13_READ_EVIDENCE_CONTENT", f"{where}: the evidence or its report is unreadable ({exc})")]
    if not isinstance(ev, Mapping) or not isinstance(report, Mapping):
        return [("S13_READ_EVIDENCE_CONTENT", f"{where}: the evidence or its report is not a JSON object")]
    reads = _obj(ev.get("producer_reads"))
    rows, b, alloc = _obj(reads.get("s12_rows")), _obj(reads.get("b")), _obj(reads.get("allocations"))
    rep, run = _obj(ev.get("report")), _obj(ev.get("run"))
    train_files = _obj(_obj(_obj(bind["manifest"]).get("partition_files")).get("train"))
    content = [m for bad, m in (
        (set(ev) != set(S13_EVIDENCE_FIELDS), f"its fields are not exactly {list(S13_EVIDENCE_FIELDS)}"),
        ((ev.get("schema"), ev.get("producer"), ev.get("stage")) != (S13_READ_EVIDENCE_SCHEMA,
                                                                     S13_READ_EVIDENCE_PRODUCER, "S13"),
         "its schema, producer or stage is wrong"),
        ((ev.get("cell"), ev.get("seed")) != (cell, seed) or (report.get("cell"), report.get("seed")) != (cell, seed),
         "its cell or seed is not this unit's report's"),
        (rep.get("file") != gate_rel, f"report.file is not {gate_rel}"),
        ("producer" in report or "producer_reads" in report, ("the joint report itself carries producer or "
                                                              "producer_reads")),
        ((rows.get("cohort"), rows.get("file")) != ("train_oof", oof_rel), (f"s12_rows is not the train_oof read of "
                                                                            f"{oof_rel}")),
        (b.get("dataset") != DATASET or _obj(b.get("payload")).get("file") != bind["b_name"]
         or bind["b_name"] not in train_files, "b is not the train B read of the D-bound master manifest"),
    ) if bad]
    out = [("S13_READ_EVIDENCE_CONTENT", f"{where}: {m}") for m in content]
    if set(reads) != set(S13_READS):
        out.append(("S13_READ_SET", f"{where} records the reads {sorted(reads)}, not exactly {list(S13_READS)}"))
    current = _sha(gate) if gate.is_file() else None
    binding = [m for bad, m in (
        (rep.get("sha256") is None or rep.get("sha256") != current or rep.get("sha256") != digests.get(gate_rel),
         "report.sha256 is not the digest of the current semantic_gate.json bytes and of its locked s13_receipt"),
        (run.get("frozen_encoders_sha256") is None or run.get("frozen_encoders_sha256") != parent_sha256,
         "run.frozen_encoders_sha256 is null or not the record's parent_sha256 (evidence of another run root)"),
        (run.get("run_id") is None or run.get("run_id") != run_id,
         f"run.run_id {run.get('run_id')!r} is null or not the record's run_id {run_id!r}"),
    ) if bad]
    binding += _receipt_binding_problems(reads, bind)
    out += [("S13_READ_EVIDENCE_BINDING", f"{where}: {m}") for m in binding]
    if rows.get("sha256") is None or rows.get("sha256") != digests.get(oof_rel):
        out.append(("S13_READ_ROWS", f"{where}: its train_oof digest is not the locked oof_reconstruction digest"))
    if not _rows_agree(rows, b, alloc, report.get("n_train_rows")):
        out.append(("S13_READ_ROWS", (f"{where}: its row count and the report's n_train_rows, or its three selected-row "
                                      "digests, disagree")))
    return out


def data_support_report_problems(ctx, cell: str, seed: int, digests: Mapping[str, str],
                                 bind: Mapping[str, Any]) -> list[tuple[str, str]]:
    """R24 (section 4.8) for a full-train-only unit's data-support-only S13 report, and R22's last clause: no
    ``semantic_gate.reads.json`` beside it (``S13_READ_EVIDENCE_PATH``)."""

    from cxr_audit.stageio.common import DATASET
    from cxr_audit.stageio.fitting import (
        DATA_SUPPORT_ONLY_PRODUCER,
        NOT_OBTAINED,
        S13_READ_EVIDENCE,
        S13_RECONSTRUCTION_ITEMS,
    )

    L = ctx.layout
    gate = L.crossfit(cell, seed) / "semantic_gate.json"
    mapper_rel = _rel(ctx, L.reconstructed(cell, seed, "train_mapper_full"))
    where = f"{_unit(cell, seed)}: {_rel(ctx, gate)}"
    out = []
    if (L.crossfit(cell, seed) / S13_READ_EVIDENCE).exists():
        out.append(("S13_READ_EVIDENCE_PATH", (f"{_unit(cell, seed)}: a joint S13 read-evidence file is present for a "
                                               "full-train-only cell")))
    try:
        report = read_json(gate)
    except (OSError, ValueError) as exc:
        return [*out, ("S13_DATA_SUPPORT_CONTENT", f"{where}: unreadable ({exc})")]
    report = _obj(report)
    if (report.get("stage"), report.get("cell"), report.get("seed")) != ("S13", cell, seed) \
            or report.get("producer") != DATA_SUPPORT_ONLY_PRODUCER or report.get("s12_path") != FULL_TRAIN_ONLY \
            or any(report.get(k) != NOT_OBTAINED for k in S13_RECONSTRUCTION_ITEMS):
        out.append(("S13_DATA_SUPPORT_CONTENT", (f"{where}: not a data-support-only report of this unit (producer "
                                                 f"{DATA_SUPPORT_ONLY_PRODUCER}, s12_path {FULL_TRAIN_ONLY}, every "
                                                 "reconstruction-gate item NOT_OBTAINED)")))
    reads = report.get("producer_reads")
    if not isinstance(reads, Mapping):
        return [*out, ("S13_READ_HISTORY_ABSENT", f"{where} records no producer_reads")]
    rows, b, alloc = _obj(reads.get("s12_rows")), _obj(reads.get("b")), _obj(reads.get("allocations"))
    if set(reads) != set(S13_READS) or (rows.get("cohort"), rows.get("file")) != ("train_mapper_full", mapper_rel) \
            or b.get("dataset") != DATASET or _obj(b.get("payload")).get("file") != bind["b_name"]:
        out.append(("S13_DATA_SUPPORT_READ_SET", (f"{where}: its reads are not exactly the train_mapper_full row "
                                                  f"source {mapper_rel}, the train B table and the allocations")))
    if rows.get("sha256") is None or rows.get("sha256") != digests.get(mapper_rel) \
            or not _rows_agree(rows, b, alloc, report.get("n_train_rows")):
        out.append(("S13_DATA_SUPPORT_ROWS", (f"{where}: its train_mapper_full digest is not the locked "
                                              "full_reconstruction digest, or its row counts or selected-row digests "
                                              "disagree")))
    out += [("S13_DATA_SUPPORT_BINDING", f"{where}: {m}") for m in _receipt_binding_problems(reads, bind)]
    return out


def s12_fulltrain_expected_reads(parts: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Section 4.7 item 2: ``("full", "train")``, then ``("full", p)`` for each planned present partition."""

    return (("full", "train"), *(("full", p) for p in parts))


def _fulltrain_read_problems(ctx, rel: str, r: Mapping[str, Any], cell: str, seed: int, fit: str, part: str,
                             cache: dict[Any, Any]) -> list[tuple[str, str]]:
    """Section 4.7 item 3 for one recorded read: its files, a fresh latents gate, the current bytes against the
    recorded digests, then the cross-checks of the joint route (:func:`_producer_read_problems`, Codex INC-1 finding
    1): the expected L1 receipt is built from the outer read record (digests, ``rows``, ``ordered_id_sha256``, fit,
    checkpoint and heads), the expected cell and partition and the declared file names, and both the embedded
    ``reader_receipt`` and a fresh L1 receipt must equal it. The outer identity must be the slot's fit id, the frozen
    head order and the checkpoint ``FROZEN_ENCODERS.json`` records; the table side (its cell, partition, unique ids, fit
    id, checkpoint and head order, :func:`_identify_latent_table`) must be the same slot, and its rows and ordered-id
    digest the outer record's."""

    import json

    from cxr_audit.extract.latents import (
        LATENT_FILE_DIGEST_ENCODING,
        LATENT_RECEIPT_ATOMICITY,
        LATENT_RECEIPT_SCHEMA,
        LATENT_ROW_HASH_ENCODING,
        ExtractionCheckError,
        read_latent_table,
    )
    from cxr_audit.provenance.hashing import canonical_json, hash_ids

    where = f"{rel}: the {fit} {part} read"
    if (r.get("schema"), r.get("atomicity"), r.get("sidecar_digest_source")) != (
            PRODUCER_READ_SCHEMA, PRODUCER_ATOMICITY, PRODUCER_SIDECAR_DIGEST):
        return [("PRODUCER_RECEIPTS_SCHEMA", f"{where} is not a {PRODUCER_READ_SCHEMA} record")]
    files = latent_files(ctx, cell, seed, fit, part)
    if [r.get(k) for k in ("a_file", "logits_file", "sidecar_file")] != [_rel(ctx, p) for p in files]:
        return [("PRODUCER_READ_SET_DIFFERS", f"{where} names other files than the slot's latent table")]
    latents_gate(ctx, part, "freeze_history")
    out = []
    for path, key in zip(files, ("a_sha256", "logits_sha256", "sidecar_sha256"), strict=True):
        if not path.is_file():
            out.append(("PRODUCER_FILE_MISSING", f"{where}: {_rel(ctx, path)} is missing"))
        elif _sha(path) != r.get(key):
            out.append(("PRODUCER_DIGEST_DIFFERS", (f"{where}: the current bytes of {_rel(ctx, path)} differ from its "
                                                    f"recorded {key}")))
    if out:
        return out
    expected_receipt = {
        "schema": LATENT_RECEIPT_SCHEMA, "a_file": files[0].name, "logits_file": files[1].name,
        "sidecar_file": files[2].name, "a_sha256": r.get("a_sha256"), "logits_sha256": r.get("logits_sha256"),
        "file_digest_encoding": LATENT_FILE_DIGEST_ENCODING, "rows": r.get("rows"),
        "ordered_id_sha256": r.get("ordered_id_sha256"), "row_hash_encoding": LATENT_ROW_HASH_ENCODING,
        "cell_id": cell, "fit_id": r.get("fit_id"), "partition": part, "checkpoint_sha256": r.get("checkpoint_sha256"),
        "heads": r.get("heads"), "atomicity": LATENT_RECEIPT_ATOMICITY}
    stored = r.get("reader_receipt")
    if not isinstance(stored, Mapping) or dict(stored) != expected_receipt:
        out.append(("PRODUCER_RECEIPT_MISMATCH", (f"{where}: its recorded L1 reader receipt disagrees with the read "
                                                  "record")))
    expected = None
    try:
        expected = _decision_identity(ctx, cell, seed, fit, cache)
        if r.get("fit_id") != expected["fit_id"] or r.get("heads") != list(expected["heads"]):
            raise FreezeError(f"it records fit {r.get('fit_id')!r} and heads {r.get('heads')!r}, not the slot's "
                              f"{expected['fit_id']!r} and the frozen head order")
        _frozen_encoder(ctx, str(r["fit_id"]), r.get("checkpoint_sha256"))
    except (ValueError, KeyError, OSError) as exc:
        out.append(("PRODUCER_IDENTITY_DIFFERS", f"{where}: {exc}"))
    try:
        table = read_latent_table(files[0])
    except (ExtractionCheckError, KeyError, ValueError, OSError) as exc:
        return [*out, ("PRODUCER_RECEIPT_MISMATCH", f"{where}: the L1 reader refused the table ({exc})")]
    receipt = getattr(table, "receipt", None)
    if receipt is None or json.loads(canonical_json(receipt.to_dict())) != expected_receipt:
        out.append(("PRODUCER_RECEIPT_MISMATCH", (f"{where}: the fresh L1 reader receipt disagrees with the read "
                                                  "record")))
    if expected is not None:
        try:
            _identify_latent_table(ctx, files[0], table, cell, part, expected)
            if (len(table.sample_ids), hash_ids(table.sample_ids)) != (r.get("rows"), r.get("ordered_id_sha256")):
                raise FreezeError(f"{_rel(ctx, files[0])} holds other rows than the read record's rows and "
                                  "ordered-id digest")
        except (ValueError, KeyError, OSError) as exc:
            out.append(("PRODUCER_IDENTITY_DIFFERS", f"{where}: the table {exc}"))
    return out


def s12_fulltrain_history_problems(ctx, cell: str, seed: int, cache: dict[Any, Any]) -> list[tuple[str, str]]:
    """R23 (section 4.7), the full-train-only replacement of the inventory comparison: a present unplanned full table,
    the receipt's producer history (schema and producer :data:`~cxr_audit.stageio.fitting.FULL_TRAIN_ONLY_PRODUCER`),
    no read of another fit (``FULL_ONLY_FOLD_READ``), exactly the freshly derived expected reads, and each read's
    files, digests, fresh reader receipt and identity (:func:`_fulltrain_read_problems`)."""

    from cxr_audit.stageio.fitting import (
        FULL_TRAIN_ONLY_PRODUCER,
        FULL_TRAIN_ONLY_RECEIPT,
    )

    unit = _unit(cell, seed)
    out = [("PRODUCER_PARTITION_UNPLANNED", (f"{unit}: a full {p} latent table is present, but {p} is not planned for "
                                             f"{cell}")) for p in unplanned_latent_partitions(ctx, cell, seed)]
    parts = s12_partitions(ctx, cell, seed, "freeze_history")
    path = ctx.layout.transition(cell, seed, "full").parent.parent / FULL_TRAIN_ONLY_RECEIPT
    rel = _rel(ctx, path)
    try:
        record = _obj(read_json(path)).get("producer_receipts")
    except (OSError, ValueError) as exc:
        return [*out, ("PRODUCER_RECEIPTS_MISSING", f"{rel} is unreadable ({exc})")]
    if not isinstance(record, Mapping):
        return [*out, ("PRODUCER_RECEIPTS_MISSING", f"{rel} records no producer read history")]
    reads = record.get("reads")
    if (record.get("schema"), record.get("producer")) != (PRODUCER_RECEIPTS_SCHEMA, FULL_TRAIN_ONLY_PRODUCER) or not (
            isinstance(reads, list) and all(isinstance(r, Mapping) for r in reads)):
        return [*out, ("PRODUCER_RECEIPTS_SCHEMA", (f"{rel} does not record a {PRODUCER_RECEIPTS_SCHEMA} "
                                                    f"{FULL_TRAIN_ONLY_PRODUCER} history"))]
    got = [(r.get("fit"), r.get("partition")) for r in reads]
    folds = [g for g in got if g[0] != "full"]
    if folds:
        out.append(("FULL_ONLY_FOLD_READ", f"{rel} records reads of fits other than full: {folds}"))
    expected = list(s12_fulltrain_expected_reads(parts))
    if got != expected:
        return [*out, ("PRODUCER_READ_SET_DIFFERS", f"{rel} records the reads {got}, not {expected}")]
    for r, (fit, part) in zip(reads, expected, strict=True):
        out += _fulltrain_read_problems(ctx, rel, r, cell, seed, fit, part, cache)
    return out


def nonrule_history_problems(ctx, scope: Scope, paths: Mapping[str, Mapping[str, Any]], digests: Mapping[str, str],
                             *, run_id: str, parent_sha256: str) -> list[tuple[str, str]]:
    """Section 4.1 "History checks" (O5): exactly the producers of the locked products. Joint-path units:
    :func:`s12_history_problems` unchanged and R22. Full-train-only units: the section 4.7 route (R23) and R24. The S11
    decision and threshold inputs that are locked are checked by their items' latent gates (writer) and R8 (reader).
    It never calls :func:`producer_history_problems` and opens no ``thresholds.json``, ``discovery.json``,
    refit-bootstrap record or other rule product. ``digests`` are the locked products' digests."""

    joint = {c: tuple(s for s in ss if _obj(paths.get(_unit(c, s))).get("path") == JOINT)
             for c, ss in scope.seeds.items()}
    joint = {c: ss for c, ss in joint.items() if ss}
    out = s12_history_problems(ctx, Scope(scope.source, joint, scope.heads, scope.etm_cells), digests) if joint else []
    bind, cache = _bindings(ctx), {}
    for unit in sorted(paths):
        cell, seed = _split_unit(unit)
        if paths[unit]["path"] == JOINT:
            out += s13_read_evidence_problems(ctx, cell, seed, digests, bind, run_id=run_id,
                                              parent_sha256=parent_sha256)
        else:
            out += s12_fulltrain_history_problems(ctx, cell, seed, cache)
            out += data_support_report_problems(ctx, cell, seed, digests, bind)
    return out


# --- the record: shape, writer and reader -----------------------------------------------------------------------------

def _body_sha(record: Mapping[str, Any]) -> str:
    from cxr_audit.provenance.hashing import sha256_json

    return sha256_json({k: v for k, v in record.items() if k != "record_body_sha256"})


def _inventory_doc(record: Mapping[str, Any]) -> dict[str, Any]:
    """``freeze/nonrule_inventory.json``: ``marker``, ``scope``, ``bound`` (every locked digest) and ``synthetic``, as
    the other freeze inventories (section 2)."""

    locked = record["locked"]
    return {"marker": NONRULE_PREFREEZE, "scope": record["scope"],
            "bound": {k: {rel: e["sha256"] for rel, e in locked[k].items()}
                      for k in ("products", "etm_inputs", "repo_inputs")},
            "synthetic": record["mode"] == "synthetic"}


def _unsafe_path(rel: Any) -> bool:
    return (not isinstance(rel, str) or not rel or rel.startswith("/") or re.match(r"[A-Za-z]:", rel) is not None
            or "\\" in rel or ".." in rel.split("/"))


def _path_problems(record: Mapping[str, Any]) -> list[tuple[str, str]]:
    """R15's path part: every recorded run-root or repository path is relative, without a drive letter, backslash or
    ``..`` segment, and every ``repo_inputs`` path lies under ``configs/`` or ``registry/``."""

    locked, ordering = _obj(record.get("locked")), _obj(record.get("ordering"))
    rels = [rel for key in ("products", "decoders", "etm_inputs", "repo_inputs") for rel in _obj(locked.get(key))]
    rels += list(_obj(record.get("rule_files_present")))
    rels += [_obj(_obj(e).get("path_evidence")).get("path") for e in _obj(record.get("s12_paths")).values()]
    absent = ordering.get("absent_at_write")
    rels += list(absent) if isinstance(absent, list) else []
    rels.append(_obj(record.get("inventory")).get("path"))
    out = [("R15", f"{rel!r} is not a safe relative path") for rel in rels if _unsafe_path(rel)]
    out += [("R15", f"repo_inputs path {rel!r} is outside configs/ and registry/")
            for rel in _obj(locked.get("repo_inputs")) if not str(rel).startswith(("configs/", "registry/"))]
    return out


def _schema_problems(record: Mapping[str, Any]) -> list[tuple[str, str]]:
    """R2: the JSON Schema (draft 2020-12) of the byte-identical schema copy :data:`NONRULE_JSON_SCHEMA`."""

    import json

    import jsonschema

    from cxr_audit.config import repo_root

    schema = json.loads((repo_root() / NONRULE_JSON_SCHEMA).read_text(encoding="utf-8"))
    errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(record),
                    key=lambda e: [str(p) for p in e.absolute_path])
    return [("R2", f"{'/'.join(str(p) for p in e.absolute_path) or '<record>'}: {e.message}") for e in errors]


def _early_problems(record: Mapping[str, Any]) -> list[tuple[str, str]]:
    """R3, R4, R15's path part and R2: a record failing any of them is refused before any other check."""

    out = []
    if record.get("schema_version") != NONRULE_SCHEMA_VERSION:
        out.append(("R3", f"schema_version is {record.get('schema_version')!r}, not {NONRULE_SCHEMA_VERSION}"))
    if _obj(record.get("outcome")).get("id") != "ii":
        out.append(("R4", f"outcome.id is {_obj(record.get('outcome')).get('id')!r}, not ii"))
    return out + _path_problems(record) + _schema_problems(record)


def freeze_nonrule(ctx, options: Mapping[str, Any]) -> dict[str, Any]:
    """Write ``NONRULE_PREFREEZE.json`` and ``freeze/nonrule_inventory.json`` (O5; schema sections 3-6), outcome (ii)
    only. It refuses, writing nothing, without ``--run-id`` (the record's ``run_id``, section 4.6), when the record,
    ``FROZEN_RULES.json`` (R5) or ``FROZEN.json`` exists, while any R19 authority is pending, without a valid
    ``--nonrule-outcome`` input, without a measured clean code identity and cross-checked container evidence
    (section 5.3), on any S12 path problem (R20, R21), any missing or wrong derived item (:func:`resolve`), any
    producer-history problem (:func:`nonrule_history_problems`), prior or unknown exposure (section 6 item 2), a missing
    ETM input, an underived encoder, a determination later than the write or a write not later than Freeze 2, and a
    record that fails R2, R3, R4 or R15. The inventory is then written, then the record. A failure between the two
    leaves an inventory with no marker: the outcome stays (i), nothing reads that inventory without the marker, and a
    rerun overwrites it (reviewer 2 INC-1 note N4)."""

    from cxr_audit.provenance.status import utc_now
    from cxr_audit.stageio import selection
    from cxr_audit.stageio.synthetic import MARKER

    root = ctx.root
    run_id = options.get("run_id")
    if not run_id:
        raise NonruleRecordError([("R12", ("the record writer needs --run-id, the one run-root label of schema section "
                                           "4.6; nothing written"))])
    if (root / NONRULE_PREFREEZE).exists():
        raise FreezeError(f"{NONRULE_PREFREEZE} exists; freeze markers are immutable")
    early = [(code, m) for code, bad, m in (
        ("R5", (root / gating.FROZEN_RULES).exists(), f"{gating.FROZEN_RULES} exists: outcome (ii) has no rule freeze"),
        ("R14", (root / gating.FROZEN).exists(), f"{gating.FROZEN} exists: the record precedes the audit bundle"),
    ) if bad]
    if early:
        raise NonruleRecordError(early)
    pins = decision_pins()
    given = nonrule_outcome_input(options)
    gating.read_marker(root, gating.PROTOCOL_TAG)
    fe = gating.read_marker(root, gating.FROZEN_ENCODERS)
    code = measure_code(ctx, options.get("image_evidence"), options.get("image_evidence_sha256"))
    scope = nonrule_scope(ctx, given["scope_records"])
    paths, problems = s12_paths_of(ctx, scope, given["crossfit_track"])
    if problems:
        raise NonruleRecordError(problems)
    products = nonrule_products(ctx, scope, paths)
    bound, _ = resolve(ctx, [p.item for p in products.values()], NONRULE_PREFREEZE, ("products",))
    digests = bound["products"]
    parent = _sha(root / gating.FROZEN_ENCODERS)
    problems = nonrule_history_problems(ctx, scope, paths, digests, run_id=run_id, parent_sha256=parent)
    exposure, exposure_problems = exposure_evidence(ctx, scope.etm_cells)
    problems += exposure_problems
    etm = etm_input_entries(ctx, scope)
    problems += [("R8", f"{_rel(ctx, p)}: a required ETM input is missing") for p, _, _ in _etm_input_specs(ctx, scope)
                 if _rel(ctx, p) not in etm]
    problems += [("R8", f"the {part} ETM canvas cache holds no file") for part in ("train", "validation_select")
                 if not any(e["role"] == "etm_canvas" and e["partition"] == part for e in etm.values())]
    if not any(e["binding"] == "manifest_recorded_sha256" for e in etm.values()):
        problems.append(("R8", "the master manifest records no validation_select reference geometry digest"))
    keys = encoder_keys(ctx, scope, paths)
    missing = sorted(k for k in keys if k not in fe.checkpoints)
    if missing:
        problems.append(("R11", f"the slots' fit ids {missing} are not FROZEN_ENCODERS.json checkpoints"))
    created = utc_now()
    determined = _utc(_obj(given["determination"]).get("utc"))
    if determined is None or determined > _utc(created):
        problems.append(("R17", "the determination's utc is not a UTC instant at or before the write"))
    if _utc(fe.created_utc) is None or _utc(created) <= _utc(fe.created_utc):
        problems.append(("R14", f"the write is not later than {gating.FROZEN_ENCODERS}'s created_utc"))
    if problems:
        raise NonruleRecordError(problems)
    rule_refs = [pins[n] for n in RULE_OBJECT_REFS]
    record: dict[str, Any] = {
        "marker": NONRULE_PREFREEZE, "schema_version": NONRULE_SCHEMA_VERSION, "run_id": run_id,
        "mode": "synthetic" if ctx.synthetic else "real",
        "synthetic_run_sha256": _sha(root / MARKER) if ctx.synthetic else None,
        "created_utc": created, "parent_sha256": parent,
        "outcome": {"id": "ii", "definition": OUTCOME_II_DEFINITION, "decisions": list(pins.values()),
                    "determination": given["determination"], "w1_w4_acceptance": given["w1_w4_acceptance"],
                    "crossfit_track": given["crossfit_track"]},
        "freeze_chain": {"protocol_tag": {"path": gating.PROTOCOL_TAG, "sha256": _sha(root / gating.PROTOCOL_TAG)},
                         "frozen_encoders": {"path": gating.FROZEN_ENCODERS, "sha256": parent},
                         "encoder_inventory": {"path": selection.INVENTORY,
                                               "sha256": fe.checkpoints.get(selection.INVENTORY)}},
        "encoders": {k: fe.checkpoints[k] for k in sorted(keys)},
        "scope": _scope_dict(scope, given["scope_records"]),
        "s12_paths": paths,
        "inventory": {"path": NONRULE_INVENTORY, "sha256": "0" * 64},
        "locked": {"products": {rel: products[rel].entry(sha) for rel, sha in sorted(digests.items())},
                   "decoders": decoder_entries(ctx, paths), "etm_inputs": etm, "repo_inputs": repo_input_entries()},
        "not_obtained": {**{k: {"status": NONRULE_NOT_OBTAINED, "decision_refs": rule_refs}
                            for k in ("cut_points", "rulebooks", "tier_criteria")},
                         "crossfit_items": {u: {"status": NONRULE_NOT_OBTAINED, "items": list(CROSSFIT_ITEMS),
                                                "decision_refs": [pins[n] for n in CROSSFIT_REFS]}
                                            for u, info in paths.items() if info["path"] == FULL_TRAIN_ONLY}},
        "rule_files_present": rule_product_files(ctx, scope),
        "code": code,
        "admission": {"expected_digest_source": "admission_record"},
        "ordering": {"after": [gating.PROTOCOL_TAG, gating.FROZEN_ENCODERS], "before": list(ORDERING_BEFORE),
                     "absent_at_write": absent_at_write(ctx, scope.etm_cells), "exposure_evidence": exposure},
    }
    record["record_body_sha256"] = _body_sha(record)
    early = _early_problems(record)
    if early:
        raise NonruleRecordError(early)
    inventory = write_json(root / NONRULE_INVENTORY, _inventory_doc(record))
    record["inventory"]["sha256"] = _sha(inventory)
    record["record_body_sha256"] = _body_sha(record)
    write_nonrule_marker(root, record)
    return {"stage": "FN", "marker": NONRULE_PREFREEZE, "run_id": run_id, "units": len(paths),
            "products": len(digests), "etm_inputs": len(etm), "rule_files_present": len(record["rule_files_present"])}


def check_nonrule_record(ctx, run_id: str | None, *, record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The section 7 reader on the record side (O5; INC-1): R1-R12, R14 (``FROZEN_RULES.json`` absent, the recorded
    write-time facts, a present ``FROZEN.json`` parented by the record), R16, R17, R19-R24 and R15's path part, each
    typed; every problem is collected and raised together (:class:`NonruleRecordError`). ``run_id`` is the reading
    context's own ``options["run_id"]`` (R12). ``record`` replaces the file's content (tests); the file's digest is
    still the one a ``FROZEN.json`` must name. Deferred to the S15 gate (INC-2, O6): R8b, R13's comparison with S15's
    measured identity, R15's read admission, R18 and R14's S15-artifact ordering."""

    import json

    from cxr_audit.provenance.hashing import canonical_json
    from cxr_audit.stageio import selection
    from cxr_audit.stageio.evaluation import etm_class_m
    from cxr_audit.stageio.synthetic import MARKER

    root, path = ctx.root, ctx.root / NONRULE_PREFREEZE
    if record is None:
        try:
            record = json.loads(path.read_bytes().decode("utf-8"), object_pairs_hook=_unique_keys)
        except (OSError, ValueError) as exc:
            raise NonruleRecordError([("R1", f"{NONRULE_PREFREEZE} is missing or unreadable ({exc})")]) from None
    if not isinstance(record, Mapping) or record.get("marker") != NONRULE_PREFREEZE:
        raise NonruleRecordError([("R1", f"the file is not a {NONRULE_PREFREEZE} record")])
    rec = dict(record)
    early = _early_problems(rec)
    if early:
        raise NonruleRecordError(early)
    problems: list[tuple[str, str]] = []

    def refuse(code: str, bad: bool, message: str) -> None:
        if bad:
            problems.append((code, message))

    refuse("R5", (root / gating.FROZEN_RULES).exists(), f"{gating.FROZEN_RULES} exists in the run root")
    fe = None
    try:
        gating.read_marker(root, gating.PROTOCOL_TAG)
        fe = gating.read_marker(root, gating.FROZEN_ENCODERS)
    except gating.PartitionAccessError as exc:
        problems.append(("R6", str(exc)))
    chain = rec["freeze_chain"]
    fe_sha = _sha(root / gating.FROZEN_ENCODERS) if (root / gating.FROZEN_ENCODERS).is_file() else None
    pt_sha = _sha(root / gating.PROTOCOL_TAG) if (root / gating.PROTOCOL_TAG).is_file() else None
    refuse("R6", fe_sha is None or rec["parent_sha256"] != fe_sha or chain["frozen_encoders"]["sha256"] != fe_sha
           or chain["protocol_tag"]["sha256"] != pt_sha, "parent_sha256 or freeze_chain does not match the markers")
    held, inv = chain["encoder_inventory"]["sha256"], root / selection.INVENTORY
    refuse("R6", fe is None or fe.checkpoints.get(selection.INVENTORY) != held or not inv.is_file()
           or _sha(inv) != held, "freeze_chain.encoder_inventory differs from FROZEN_ENCODERS.json or the inventory")
    created = _utc(rec["created_utc"])
    refuse("R14", fe is None or created is None or _utc(fe.created_utc) is None or created <= _utc(fe.created_utc),
           f"created_utc is not a later instant than {gating.FROZEN_ENCODERS}'s (section 6 item 1)")
    refuse("R7", _body_sha(rec) != rec["record_body_sha256"], "record_body_sha256 differs from its recomputation")
    refuse("R12", not run_id or run_id != rec["run_id"],
           f"the reading context's run id {run_id!r} is absent or not the record's {rec['run_id']!r}")
    refuse("R12", rec["mode"] != ("synthetic" if ctx.synthetic else "real"), "mode differs from the reading context's")
    marker = root / MARKER
    refuse("R12", ctx.synthetic and (not marker.is_file() or rec["synthetic_run_sha256"] != _sha(marker)),
           f"synthetic_run_sha256 does not match {MARKER}")
    inventory = root / NONRULE_INVENTORY
    inventory_doc = _json_or_empty(inventory)
    refuse("R12", inventory_doc.get("synthetic") is not (rec["mode"] == "synthetic"),
           f"the record's mode and {NONRULE_INVENTORY}'s synthetic field disagree")
    determined = _utc(rec["outcome"]["determination"]["utc"])
    refuse("R17", not DETERMINATION_REF.fullmatch(rec["outcome"]["determination"]["ref"]) or created is None
           or determined is None or determined > created,
           "the determination is not a PI FINAL, a timestamp is not a UTC instant, or the determination is later "
           "than created_utc")
    try:
        pins = decision_pins()
    except NonruleRecordError as exc:
        problems += exc.problems
        pins = None
    decisions = rec["outcome"]["decisions"]
    refuse("R19", pins is not None and (_pairs(decisions) != _pairs(list(pins.values())) or len(decisions) != len(pins)),
           "outcome.decisions does not hold exactly the named authorities with their pinned digests")
    records = rec["scope"]["scope_records"]
    try:
        scope = nonrule_scope(ctx, records)
        refuse("R9", _scope_dict(scope, records) != rec["scope"],
               "the scope differs from planned_scope minus the scope records' removals")
    except FreezeError as exc:
        problems.append(("R9", f"the scope cannot be re-derived ({exc})"))
        scope = Scope(rec["scope"]["source"], {c: tuple(s) for c, s in rec["scope"]["seeds"].items()},
                      tuple(rec["scope"]["heads"]), tuple(rec["scope"]["etm_cells"]))
    paths, path_problems = s12_paths_of(ctx, scope, rec["outcome"]["crossfit_track"])
    problems += path_problems
    for unit in sorted(set(paths) | set(rec["s12_paths"])):
        refuse("S12_PATH_INVALID", rec["s12_paths"].get(unit) != paths.get(unit),
               f"{unit}: its s12_paths entry is missing, or its path or path_evidence differs from the receipt")
    locked = rec["locked"]
    products = nonrule_products(ctx, scope, paths)
    for rel in sorted(set(products) | set(locked["products"])):
        p, e = products.get(rel), locked["products"].get(rel)
        refuse("R9", p is None or e is None or (e["product_class"], e["producer"], e["crossfit_dependent"]) != (
            p.product_class, p.producer, p.crossfit_dependent),
               f"{rel}: bound but not derived, derived but not bound, or of another class, producer or dependence")
    for rel, e in sorted(locked["products"].items()):
        if rel not in products:
            continue
        if products[rel].partition is not None:
            latents_gate(ctx, products[rel].partition, "freeze_item")
        refuse("R8", not (root / rel).is_file() or _sha(root / rel) != e["sha256"], f"{rel} is missing or changed")
    expected_decoders = decoder_entries(ctx, paths)
    refuse("R9", set(expected_decoders) != set(locked["decoders"]), "locked.decoders names other S12 receipts")
    for rel in sorted(set(expected_decoders) & set(locked["decoders"])):
        refuse("R8", expected_decoders[rel] != locked["decoders"][rel], f"{rel}: its decoder digests changed")
    derived = etm_input_entries(ctx, scope)
    for rel in sorted(set(derived) | set(locked["etm_inputs"])):
        d, e = derived.get(rel), locked["etm_inputs"].get(rel)
        if d is not None and e is None and d["role"] == "etm_canvas":
            problems.append(("R8", f"{rel}: the ETM canvas cache holds a file the record does not bind"))
        elif d is None or e is None or (d["role"], d["partition"], d["binding"]) != (
                e["role"], e["partition"], e["binding"]):
            problems.append(("R9", (f"{rel}: an ETM input bound but not derived, derived but not bound, or of another "
                                    "role, partition or binding")))
        else:
            refuse("R8", d["sha256"] != e["sha256"], f"{rel}: missing or changed (for the sealed validation_select "
                                                     "geometry: its recorded digest differs from the master "
                                                     "manifest's)")
    repo = repo_input_entries()
    refuse("R9", set(repo) != set(locked["repo_inputs"]), "locked.repo_inputs is not every configs/ and registry/ file")
    for rel in sorted(set(repo) & set(locked["repo_inputs"])):
        refuse("R8", repo[rel]["sha256"] != locked["repo_inputs"][rel]["sha256"], f"{rel} changed")
    refuse("R9", not inventory.is_file() or _sha(inventory) != rec["inventory"]["sha256"]
           or inventory_doc != _inventory_doc(rec), f"{NONRULE_INVENTORY} differs from the record's binding")
    if ctx.synthetic:
        try:
            etm_class_m(root)
        except (ContractError, OSError) as exc:
            problems.append(("R9", str(exc)))
    names = _pairs(decisions)
    for key in ("cut_points", "rulebooks", "tier_criteria"):
        e = rec["not_obtained"][key]
        refuse("R10", e["status"] != NONRULE_NOT_OBTAINED or not e["decision_refs"]
               or not _pairs(e["decision_refs"]) <= names, f"not_obtained.{key} is not typed with decision references")
    fto = {u for u, info in paths.items() if info["path"] == FULL_TRAIN_ONLY}
    crossfit = rec["not_obtained"]["crossfit_items"]
    refuse("R10", set(crossfit) != fto, "crossfit_items does not hold exactly the full-train-only units")
    crossfit_refs = _pairs([pins[n] for n in CROSSFIT_REFS]) if pins is not None else None
    bound_rels = set(locked["products"]) | set(locked["decoders"])
    for unit in sorted(fto & set(crossfit)):
        e = crossfit[unit]
        refuse("R10", sorted(e["items"]) != sorted(CROSSFIT_ITEMS), f"{unit}: crossfit_items is not the exact list")
        refuse("R10", crossfit_refs is None or _pairs(e["decision_refs"]) != crossfit_refs
               or len(e["decision_refs"]) != len(CROSSFIT_REFS),
               f"{unit}: its decision_refs are not exactly FINAL 1923, FINAL 1951 and the adopted DR-9 row")
        present = sorted(_joint_only_rels(ctx, *_split_unit(unit)) & bound_rels)
        refuse("R10", bool(present), f"{unit}: NOT_OBTAINED items are bound in locked: {present}")
    refuse("R10", "thresholds.json" in canonical_json(rec), "thresholds.json appears in the record (Q4 = C)")
    checkpoints = fe.checkpoints if fe is not None else {}
    for key, value in sorted(rec["encoders"].items()):
        refuse("R11", checkpoints.get(key) != value, f"encoder {key} is not a FROZEN_ENCODERS.json checkpoint with "
                                                     "this digest")
        refuse("R11", _s07_alias(key), f"encoder {key} is an S07 alias of a factorial selection-seed slot")
    try:
        refuse("R11", set(rec["encoders"]) != encoder_keys(ctx, scope, paths),
               "the encoder keys differ from the authenticated slots' fit ids")
    except (ValueError, KeyError, OSError) as exc:
        problems.append(("R11", f"the authenticated slots cannot be resolved ({exc})"))
    refuse("R14", sorted(rec["ordering"]["absent_at_write"]) != sorted(absent_at_write(ctx, scope.etm_cells)),
           "ordering.absent_at_write is not the derived write-time set")
    bundle = root / gating.FROZEN
    if bundle.is_file():
        parent = _json_or_empty(bundle).get("parent_sha256")
        refuse("R14", not path.is_file() or parent != _sha(path), f"{gating.FROZEN} does not name the record as its "
                                                                  "parent")
    refuse("R16", rec["rule_files_present"] != rule_product_files(ctx, scope),
           "the rule-product files differ from rule_files_present (added, missing or changed)")
    digests = {rel: e["sha256"] for rel, e in locked["products"].items()}
    problems += nonrule_history_problems(ctx, scope, paths, digests, run_id=rec["run_id"],
                                         parent_sha256=rec["parent_sha256"])
    if problems:
        raise NonruleRecordError(problems)
    return rec


def nonrule_record(ctx, options: Mapping[str, Any]) -> dict[str, Any]:
    """:func:`check_nonrule_record` with the reading context's run id taken from its own ``options["run_id"]`` (O5)."""

    return check_nonrule_record(ctx, options.get("run_id"))


# --- INC-2, O6: the S15 gate under outcome (ii) (schema R16 sections 5.2, 5.3 and 6; R8b, R13, R14, R18) -------------

S15_ATTEMPT_SCHEMA = "cxr_audit.s15_attempt/1"
S15_STAGE_RECORD_SCHEMA = "cxr_audit.s15_stage_record/1"
S15_RECORD_ROLE = "nonrule_prefreeze_record"
S15_EVIDENCE_ROLE = "container_evidence"
CODE_COMPARED = ("code_commit", "dirty", "image_id", "uv_lock_sha256", "etm_effective_config_sha256")   # R13
S15_GATE_REFUSALS = ("R13", "R14", "R18", "STALE_EXECUTION", "CONTAINER_EVIDENCE_INVALID", "GEOMETRY_PAYLOAD_CHANGED")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _now():
    """The gate's clock (one seam, so a synthetic test can place the S15 run after the record's ``created_utc``)."""

    import datetime

    return datetime.datetime.now(datetime.UTC)


@dataclass(frozen=True)
class S15Gate:
    """What Phase A established for one outcome-(ii) S15 run: the admitted record and its digest (R18), the
    admission reference, S15's own measured identity and evidence (R13), the attempt entry and the start time."""

    record: Mapping[str, Any]
    record_sha256: str
    admission: Mapping[str, str]
    measured: Mapping[str, Any]
    evidence: Mapping[str, str]
    attempt: str
    started_utc: str


def _write_once(path: Path, doc: Mapping[str, Any]) -> Path:
    """Write ``doc`` as canonical JSON to a new file with an exclusive create (never an overwrite and no temporary
    file), then ``fsync`` it and its folder: the section 6 attempt entry and the outcome-(ii) S15 stage record. A crash
    inside the write leaves a partial file, which the next gate refuses (R14) for review; it never passes."""

    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    if hasattr(os, "O_DIRECTORY"):
        folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    return path


def _cites_record(inputs: Any, record_sha256: str) -> bool:
    return isinstance(inputs, list) and any(
        isinstance(i, Mapping) and i.get("role") == S15_RECORD_ROLE and i.get("sha256") == record_sha256
        for i in inputs)


def s15_ordering_problems(ctx, cell: str, record_sha256: str, created_utc: str) -> list[tuple[str, str]]:
    """Section 6 "Read-time checks" for the S15 artifacts of ``cell`` (R14): every attempt entry and the stage record
    parse, cite ``record_sha256`` and are later than ``created_utc``; an S15 output needs a stage record that does. A
    completed stage record also refuses a second S15 run of the cell: the ETM selection is made once after the
    geometry is seen (implementation reading). Only this cell's folder is read (its O rows of the closure)."""

    import json

    created = _utc(created_utc)
    out = ctx.layout.etm(cell, PRIMARY_SEED)
    problems: list[tuple[str, str]] = []
    attempts = out / "attempts"
    for entry in sorted(attempts.glob("*.json")) if attempts.is_dir() else ():
        try:
            doc = json.loads(entry.read_bytes().decode("utf-8"))
        except (OSError, ValueError):
            doc = None
        at = _utc(_obj(doc).get("utc"))
        if (_obj(doc).get("schema") != S15_ATTEMPT_SCHEMA or _obj(doc).get("record_sha256") != record_sha256
                or at is None or created is None or at <= created):
            problems.append(("R14", (f"{_rel(ctx, entry)}: an attempt entry that is unreadable, partial, cites "
                                     "another record or is not later than the record's created_utc")))
    stage = out / "stage_record.json"
    if stage.exists():
        problems.append(("R14", (f"{_rel(ctx, stage)}: an S15 stage record already exists for {cell}; the ETM "
                                 "selection is made once (a second outcome-(ii) S15 run of the cell refuses)")))
    else:
        for name in ("etm.json", "operators.npz"):
            if (out / name).exists():
                problems.append(("R14", (f"{_rel(ctx, out / name)}: an S15 output without a stage record citing "
                                         "the admitted record")))
    return problems


def s15_phase_a(ctx, options: Mapping[str, Any], cell: str) -> S15Gate:
    """O6 Phase A, before any ``validation_select`` geometry is opened:

    1. R18: ``--nonrule-record-sha256`` (with the admission record's ``--nonrule-admission`` ref and
       ``--nonrule-admission-sha256``) is given and equals the record file's SHA-256 (section 5.2);
    2. the outcome-aware chain (``require_outcome_partition_access``, purpose :data:`ETM_GEOMETRY`);
    3. the record side of section 7 (:func:`check_nonrule_record`: R1-R12, R14, R16, R17, R19-R24 and R8, which
       checks the sealed geometry only by its master-manifest digest and never opens the payload);
    4. R14 for this cell's S15 artifacts (:func:`s15_ordering_problems`);
    5. R13: S15's own identity, measured (:func:`measure_code`, which admits S15's own container evidence, the one
       class-E read, through :func:`read_evidence_file`), equal to ``code`` on the five compared fields; S15's evidence
       digest is recorded and never compared with ``code.image_evidence_sha256``.

    Then it writes the durable attempt entry ``etm/<cell>/seed17/attempts/<utc>.json`` (section 6 item 2) and returns
    the gate. Every refusal is typed (:class:`NonruleRecordError`; the chain's own errors are ``PartitionAccessError``)."""

    started = _now()
    path = ctx.root / NONRULE_PREFREEZE
    given = options.get("nonrule_record_sha256")
    admission = {"ref": options.get("nonrule_admission"), "sha256": options.get("nonrule_admission_sha256")}
    if not (isinstance(given, str) and _SHA256.fullmatch(given) and isinstance(admission["ref"], str)
            and admission["ref"].strip() and isinstance(admission["sha256"], str)
            and _SHA256.fullmatch(admission["sha256"])):
        raise NonruleRecordError([("R18", ("the admitted digest input is absent: --nonrule-record-sha256, "
                                           "--nonrule-admission and --nonrule-admission-sha256 are required"))])
    if not path.is_file() or _sha(path) != given:
        raise NonruleRecordError([("R18", f"the admitted digest differs from the {NONRULE_PREFREEZE} file bytes")])
    require_outcome_partition_access("validation_select", ctx.root, ETM_GEOMETRY)
    record = check_nonrule_record(ctx, options.get("run_id"))
    if cell not in [str(c) for c in _obj(record.get("scope")).get("etm_cells") or ()]:
        # reviewer 2 INC-2 note N4: refused before the attempt entry, not later at the first unbound read
        raise NonruleRecordError([("R15", (f"{cell} is not an ETM cell of the record's scope: its S15 would read "
                                           "paths the record does not bind"))])
    problems = s15_ordering_problems(ctx, cell, given, record["created_utc"])
    measured = measure_code(ctx, options.get("image_evidence"), options.get("image_evidence_sha256"))
    for key in CODE_COMPARED:
        if measured[key] != record["code"][key]:
            problems.append(("STALE_EXECUTION", f"the measured {key} differs from the record's code.{key}"))
    if problems:
        raise NonruleRecordError(problems)
    utc = started.strftime(UTC_FORMAT)
    evidence = {"path": options["image_evidence"], "sha256": measured["image_evidence_sha256"]}
    identity = {k: measured[k] for k in CODE_COMPARED}
    entry = ctx.layout.etm(cell, PRIMARY_SEED) / "attempts" / f"{started.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    _write_once(entry, {"schema": S15_ATTEMPT_SCHEMA, "stage": "S15", "cell": cell, "seed": PRIMARY_SEED,
                        "run_id": record["run_id"], "record_sha256": given, "admission": admission,
                        "measured_identity": identity, "image_evidence": evidence, "utc": utc})
    return S15Gate(record=record, record_sha256=given, admission=admission, measured=identity, evidence=evidence,
                   attempt=_rel(ctx, entry), started_utc=utc)


def s15_phase_b(ctx, gate: S15Gate) -> None:
    """O6 Phase B (R8b), after the attempt entry and before the sealed geometry is parsed: the ``validation_select``
    reference-geometry payload exists and its bytes hash to the digest the record binds (the master manifest's,
    ``manifest_recorded_sha256``); otherwise ``GEOMETRY_PAYLOAD_CHANGED``. Hashing and the later parse are sequential
    reads under an unchanged-file assumption, not an atomic snapshot."""

    from cxr_audit.stageio.common import DATASET

    sealed = ctx.layout.outcome(DATASET, "reference_geometry", "validation_select")
    rel = _rel(ctx, sealed)
    expected = _obj(_obj(_obj(gate.record.get("locked")).get("etm_inputs")).get(rel)).get("sha256")
    if not isinstance(expected, str) or not sealed.is_file() or _sha(sealed) != expected:
        raise NonruleRecordError([("GEOMETRY_PAYLOAD_CHANGED", (f"{rel} is missing or its bytes differ from the "
                                                                "digest the record binds"))])


def write_s15_stage_record(ctx, cell: str, gate: S15Gate) -> Path:
    """O6: the outcome-(ii) S15 stage record ``etm/<cell>/seed17/stage_record.json`` (written once), citing the record
    with the admitted digest and the admission reference (section 5.2), S15's own evidence, its measured identity
    (section 5.3), the attempt entry and the digests of its two outputs."""

    out = ctx.layout.etm(cell, PRIMARY_SEED)
    doc = {"schema": S15_STAGE_RECORD_SCHEMA, "stage": "S15", "stage_name": "etm", "status": "completed",
           "cell": cell, "seed": PRIMARY_SEED, "run_id": gate.record["run_id"], "started_utc": gate.started_utc,
           "ended_utc": _now().strftime(UTC_FORMAT), "attempt": gate.attempt,
           "inputs": [{"path": NONRULE_PREFREEZE, "role": S15_RECORD_ROLE, "sha256": gate.record_sha256,
                       "admission": dict(gate.admission)},
                      {"path": gate.evidence["path"], "role": S15_EVIDENCE_ROLE, "sha256": gate.evidence["sha256"]}],
           "measured_identity": dict(gate.measured),
           "outputs": {_rel(ctx, out / name): _sha(out / name) for name in ("etm.json", "operators.npz")}}
    return _write_once(out / "stage_record.json", doc)


# --- INC-2, O8: the outcome-(ii) FROZEN.json (Freeze 3; ruling 20261112-010100Z, option A, readings 1 and 2) -------

def _check_s15_stage_record(ctx, folder: Path, admitted: str, code: Mapping[str, Any]) -> Callable[[Path], None]:
    """O8 (reading 2): a completed outcome-(ii) S15 stage record of ``folder``, which must be ``etm/<cell>/seed17``,
    that cites ``NONRULE_PREFREEZE.json`` with the admitted digest, records a measured identity equal to the record's
    ``code`` on the five R13 fields (section 5.3: the bundle writer and S17 check the stage records' measured
    identities), and holds the current digests of both S15 outputs."""

    def check(path: Path) -> None:
        doc = read_json(path)
        cell = folder.parent.name
        _require(isinstance(doc, Mapping) and doc.get("schema") == S15_STAGE_RECORD_SCHEMA
                 and doc.get("stage") == "S15" and doc.get("status") == "completed" and doc.get("cell") == cell
                 and doc.get("seed") == PRIMARY_SEED and folder == ctx.layout.etm(cell, PRIMARY_SEED),
                 f"not a completed {S15_STAGE_RECORD_SCHEMA} record of {cell} seed {PRIMARY_SEED}")
        inputs = doc.get("inputs")
        cited = [i for i in (inputs if isinstance(inputs, list) else ())
                 if isinstance(i, Mapping) and i.get("role") == S15_RECORD_ROLE]
        _require(len(cited) == 1 and cited[0].get("path") == NONRULE_PREFREEZE and cited[0].get("sha256") == admitted,
                 f"it does not cite {NONRULE_PREFREEZE} with the admitted digest")
        _require(doc.get("measured_identity") == {k: _obj(code).get(k) for k in CODE_COMPARED},
                 "its measured identity differs from the record's code on the R13 fields")
        current = {_rel(ctx, folder / n): _sha(folder / n) for n in ("etm.json", "operators.npz")
                   if (folder / n).is_file()}
        _require(len(current) == 2 and doc.get("outputs") == current,
                 "its output digests are not the current S15 outputs")
    return check


S15_ATTEMPT_KEYS = frozenset({"schema", "stage", "cell", "seed", "run_id", "record_sha256", "admission",
                              "measured_identity", "image_evidence", "utc"})
_S15_STAGE_RECORD_REL = re.compile(r"etm/[^/]+/seed[0-9]+/stage_record[.]json")


def _attempt_payload_ok(doc: Mapping[str, Any], identity: Mapping[str, Any]) -> bool:
    """The nested values an attempt entry holds, as :func:`s15_phase_a` writes them (Codex INC-2 FIX1 finding 1):
    ``measured_identity`` exactly the five R13 fields, equal to the checked record's ``code`` on them; ``admission`` a
    ``{"ref": <non-empty string>, "sha256": <digest>}``; ``image_evidence`` a ``{"path": <the section 5.3 evidence
    path shape>, "sha256": <digest>}``. The evidence path and digest are not compared with the record's or with
    another attempt's: each S15 invocation measures its own container (class E)."""

    admission, evidence = doc.get("admission"), doc.get("image_evidence")
    return (doc.get("measured_identity") == identity and isinstance(admission, Mapping)
            and set(admission) == {"ref", "sha256"} and isinstance(admission["ref"], str)
            and bool(admission["ref"].strip()) and isinstance(admission["sha256"], str)
            and _SHA256.fullmatch(admission["sha256"]) is not None and isinstance(evidence, Mapping)
            and set(evidence) == {"path", "sha256"} and isinstance(evidence["path"], str)
            and EVIDENCE_PATH_SHAPE.fullmatch(evidence["path"]) is not None and isinstance(evidence["sha256"], str)
            and _SHA256.fullmatch(evidence["sha256"]) is not None)


def s15_history_problems(ctx, folder: Path, admitted: str, rec: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Section 6 "Read-time checks" (R14) for a completed S15 folder, at the O8 writer and at consumer admission
    (Codex INC-2 finding 3). Every retained attempt entry is complete (exactly the keys :func:`s15_phase_a` writes,
    with the nested values it writes: :func:`_attempt_payload_ok`), of this cell and seed, cites the record's
    ``run_id`` and the admitted digest, and is later than ``created_utc``; the stage record's ``started_utc`` and
    ``ended_utc`` parse, are later than ``created_utc`` and in order, its ``run_id`` is the record's, and its
    ``attempt`` names one of those valid entries, the one that started it (same ``utc``, and the same admission and
    evidence the stage record cites). Partial, foreign or misordered evidence is R14. The pre-S15 rule
    (:func:`s15_ordering_problems`, no second run) is separate and unchanged."""

    created, run_id, cell = _utc(rec.get("created_utc")), rec.get("run_id"), folder.parent.name
    identity = {k: _obj(rec.get("code")).get(k) for k in CODE_COMPARED}
    problems: list[tuple[str, str]] = []
    valid: dict[str, Mapping[str, Any]] = {}
    attempts = folder / "attempts"
    entries: list[Path] = []
    if attempts.is_symlink() or (attempts.exists() and not attempts.is_dir()):
        problems.append(("R14", f"{_rel(ctx, attempts)}: not an attempts folder"))
    elif attempts.is_dir():
        entries = sorted(attempts.iterdir())
    for entry in entries:
        doc: Any = None
        if entry.suffix == ".json" and entry.is_file() and not entry.is_symlink():
            try:
                doc = read_json(entry)
            except (OSError, ValueError):
                doc = None
        at = _utc(_obj(doc).get("utc"))
        if (not isinstance(doc, Mapping) or set(doc) != S15_ATTEMPT_KEYS or doc.get("schema") != S15_ATTEMPT_SCHEMA
                or doc.get("stage") != "S15" or doc.get("cell") != cell or doc.get("seed") != PRIMARY_SEED
                or doc.get("run_id") != run_id or doc.get("record_sha256") != admitted or at is None
                or created is None or at <= created or not _attempt_payload_ok(doc, identity)):
            problems.append(("R14", (f"{_rel(ctx, entry)}: an attempt entry that is partial, foreign, malformed or "
                                     "not later than the record's created_utc")))
        else:
            valid[_rel(ctx, entry)] = doc
    stage = _obj(read_json(folder / "stage_record.json"))
    started, ended = _utc(stage.get("started_utc")), _utc(stage.get("ended_utc"))
    if (started is None or ended is None or created is None or started <= created or ended < started
            or stage.get("run_id") != run_id):
        problems.append(("R14", (f"{_rel(ctx, folder / 'stage_record.json')}: its started_utc and ended_utc are "
                                 "missing, unparseable, not later than created_utc or out of order, or its run_id "
                                 "is not the record's")))
    attempt = stage.get("attempt")
    started_by = valid.get(attempt) if isinstance(attempt, str) else None
    inputs = [i for i in (stage.get("inputs") if isinstance(stage.get("inputs"), list) else ()) if isinstance(i, Mapping)]
    cited = {i.get("role"): i for i in inputs}
    if (started_by is None or started_by.get("utc") != stage.get("started_utc")
            or started_by.get("admission") != _obj(cited.get(S15_RECORD_ROLE)).get("admission")
            or started_by.get("image_evidence") != {k: _obj(cited.get(S15_EVIDENCE_ROLE)).get(k)
                                                    for k in ("path", "sha256")}):
        problems.append(("R14", (f"{_rel(ctx, folder / 'stage_record.json')}: its attempt is not a valid attempt "
                                 "entry of this folder that started it")))
    return problems


def s15_after_record_problems(ctx, rec: Mapping[str, Any], admitted: str,
                              frozen_other: Mapping[str, str] | None = None) -> list[tuple[str, str]]:
    """The S15 evidence after the record, as the O8 writer (``frozen_other`` ``None``) and an outcome-(ii) consumer
    (``frozen_other``: the outcome-(ii) ``FROZEN.json`` ``other`` map) check it, all typed R14 (section 7: a phase
    check of section 6), because after the record there is no write-time exposure decision (``EXPOSURE_UNKNOWN`` is the
    record writer's, section 6 item 2):

    * the scan is complete: a non-zero unknown count of :func:`s15_exposure_folders` refuses (Codex INC-2 finding 1);
    * every S15 folder it finds, in or out of the scope, holds a completed stage record (a regular file, not a link)
      that passes :func:`_check_s15_stage_record` and :func:`s15_history_problems` (integrator ruling 20261112-013700Z
      item 10; Codex INC-2 finding 3);
    * the scoped folders' records are mandatory even when the folder is missing, and at a consumer so is every S15
      stage record ``FROZEN.json`` binds; each must still hold its frozen digest, checked before it is parsed (Codex
      INC-2 finding 2)."""

    etm_cells = [str(c) for c in _obj(rec.get("scope")).get("etm_cells") or ()]
    folders, unknown = s15_exposure_folders(ctx, etm_cells)
    problems: list[tuple[str, str]] = []
    if unknown:
        problems.append(("R14", (f"the S15 evidence under etm/ is incomplete ({unknown} unreadable or unknown "
                                 "entries), so not every S15 stage record can be checked")))
    mandatory = {_rel(ctx, ctx.layout.etm(c, PRIMARY_SEED) / "stage_record.json") for c in etm_cells}
    if frozen_other is not None:
        mandatory |= {rel for rel in frozen_other if _S15_STAGE_RECORD_REL.fullmatch(rel)}
    code = _obj(rec.get("code"))
    for folder in sorted({*folders, *(ctx.root / Path(rel).parent for rel in mandatory)}):
        record = folder / "stage_record.json"
        rel = _rel(ctx, record)
        try:
            if rel not in mandatory and not (folder.exists() or folder.is_symlink()):
                continue                     # a planned folder that was never made
            if record.is_symlink() or not record.is_file():
                problems.append(("R14", f"{rel}: an S15 folder without a completed stage record"))
                continue
            if frozen_other is not None and rel in mandatory and frozen_other.get(rel) != _sha(record):
                problems.append(("R14", f"{rel}: not bound by {gating.FROZEN}, or changed since it was frozen"))
                continue
            _check_s15_stage_record(ctx, folder, admitted, code)(record)
            problems += s15_history_problems(ctx, folder, admitted, rec)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            problems.append(("R14", f"{rel}: {exc}"))
    return problems


def nonrule_bundle_items(ctx, scope: Mapping[str, Any], admitted: str,
                         code: Mapping[str, Any]) -> tuple[list[Item], list[str]]:
    """O8's items and the in-scope ``thresholds.json`` files that are absent (Q4 = C: recorded, never required).
    ``thresholds``: each present ``thresholds.json`` of the record's scope (:func:`_check_thresholds`) and its six
    ``validation_select`` input tables (:func:`threshold_input_items`), each also equal to the record's digest where
    the record locks it. ``other``: ``etm.json`` and ``operators.npz`` of every ETM cell of the scope; the stage record
    of every S15 folder :func:`s15_exposure_folders` finds (a scoped cell's is mandatory), each citing the admitted
    digest (:func:`_check_s15_stage_record`); and the MIMIC crosswalk closure as at main. ``certification`` is empty
    (FINAL 1729), and the comparator closure is deferred to O19 (:data:`COMPARATOR_DEFERRED`)."""

    import dataclasses

    from cxr_audit.stageio.fitting import heads_in_scope
    from cxr_audit.stageio.mimic_crosswalk import bundle_items as crosswalk_items

    L = ctx.layout
    locked = nonrule_entries(ctx)
    items: list[Item] = []
    absent: list[str] = []
    heads = list(_obj(scope).get("heads") or ())
    for cell, seeds in sorted(_obj(scope.get("seeds")).items()):
        for seed in (int(s) for s in seeds):
            path = L.thresholds(cell, seed)
            if not path.is_file():
                absent.append(_rel(ctx, path))
                continue
            items.append(Item(_rel(ctx, path), "thresholds", _check_thresholds(cell, seed,
                                                                                heads_in_scope(cell, seed, heads))))
            for it in threshold_input_items(ctx, cell, seed):
                same = (lambda p, r=it.rel: _require(locked[r] == _sha(p), f"changed since {NONRULE_PREFREEZE}")
                        ) if it.rel in locked else None
                check = it.check if same is None else _all_of(*(c for c in (it.check, same) if c is not None))
                items.append(dataclasses.replace(it, group="thresholds", check=check))
    etm_cells = [str(c) for c in scope.get("etm_cells") or ()]
    scoped = {L.etm(c, PRIMARY_SEED) for c in etm_cells}
    for folder in sorted(scoped):
        items += [Item(_rel(ctx, folder / "etm.json"), "other", _check_stage("S15", folder.parent.name, PRIMARY_SEED)),
                  Item(_rel(ctx, folder / "operators.npz"), "other")]
    folders, unknown = s15_exposure_folders(ctx, etm_cells)
    if unknown:                              # Codex INC-2 finding 1 (s15_after_record_problems refused it first)
        raise NonruleRecordError([("R14", f"the S15 evidence under etm/ is incomplete ({unknown} entries)")])
    for folder in folders:
        record = folder / "stage_record.json"
        if folder in scoped or folder.exists() or folder.is_symlink():      # every S15 folder found (ruling 013700Z)
            items.append(Item(_rel(ctx, record), "other", _check_s15_stage_record(ctx, folder, admitted, code),
                              missing="no outcome-(ii) S15 stage record citing the admitted digest"))
    return items + crosswalk_items(ctx), absent


def freeze_bundle_outcome_ii(ctx, options: Mapping[str, Any]) -> dict[str, Any]:
    """O8: write the outcome-(ii) ``FROZEN.json`` (:class:`NonruleBundleMarker`). It refuses, writing no marker, when
    ``FROZEN.json`` or ``FROZEN_RULES.json`` exists (R5), without ``--nonrule-record-sha256`` or when it is not the
    digest of the record's bytes (R18, checked again just before the write), when :func:`check_nonrule_record` refuses
    the record, and on any missing or wrong item of :func:`nonrule_bundle_items`. Then it writes
    ``freeze/bundle_inventory.json`` (``outcome: "ii"``, ``record_sha256``, the record's scope, ``thresholds_absent``,
    ``comparator_items: "DEFERRED_O19"``) and the marker, whose parent is the admitted digest and whose
    ``certification`` is ``{}``, and reads it back through :func:`read_chain_marker`."""

    from cxr_audit.provenance.status import write_json_atomic

    root = ctx.root
    target, record_path = root / gating.FROZEN, root / NONRULE_PREFREEZE
    if target.exists():
        raise FreezeError(f"{gating.FROZEN} exists; freeze markers are immutable")
    if (root / gating.FROZEN_RULES).exists():
        raise NonruleRecordError([("R5", f"{gating.FROZEN_RULES} exists; an outcome-(ii) bundle has no rule freeze")])
    admitted = options.get("nonrule_record_sha256")
    if not (isinstance(admitted, str) and _SHA256.fullmatch(admitted)):
        raise NonruleRecordError([("R18", ("the outcome-(ii) bundle freeze needs --nonrule-record-sha256, the "
                                           "admitted digest of the record"))])
    if not record_path.is_file() or _sha(record_path) != admitted:
        raise NonruleRecordError([("R18", f"the admitted digest differs from the {NONRULE_PREFREEZE} file bytes")])
    rec = check_nonrule_record(ctx, options.get("run_id"))
    problems = s15_after_record_problems(ctx, rec, admitted)     # before any inventory or marker is written
    if problems:
        raise NonruleRecordError(problems)
    scope = _obj(rec.get("scope"))
    items, absent = nonrule_bundle_items(ctx, scope, admitted, _obj(rec.get("code")))
    bound, receipts = resolve(ctx, items, gating.FROZEN, BUNDLE_GROUPS)
    if bound["certification"] or _sha(record_path) != admitted:
        raise NonruleRecordError([("R18", (f"{NONRULE_PREFREEZE} changed during the bundle freeze, or a "
                                           "certification item was bound"))])
    inventory = write_json(root / BUNDLE_INVENTORY, {
        "marker": gating.FROZEN, "outcome": "ii", "record_sha256": admitted, "scope": dict(scope), "bound": bound,
        "ne_receipts": receipts, "thresholds_absent": absent, "comparator_items": COMPARATOR_DEFERRED,
        "certification": NONRULE_NOT_OBTAINED, "synthetic": ctx.synthetic})
    bound["other"][BUNDLE_INVENTORY] = _sha(inventory)
    if ctx.synthetic:
        bound["other"][_synthetic_marker()] = _sha(root / _synthetic_marker())
    marker = NonruleBundleMarker(thresholds=bound["thresholds"], certification={}, other=bound["other"],
                                 parent_sha256=admitted)
    marker.validate()
    problems = nonrule_bundle_problems(root, marker)
    if problems:
        raise FreezeError(f"{gating.FROZEN} refused: {'; '.join(problems)}")
    if target.exists():
        raise FreezeError(f"{gating.FROZEN} exists; freeze markers are immutable")
    write_json_atomic(target, marker.to_dict())
    read_chain_marker(root, gating.FROZEN)
    return {"stage": "S16", "marker": gating.FROZEN, "outcome": "ii", "parent_sha256": admitted,
            "thresholds_absent": len(absent), "comparator_items": COMPARATOR_DEFERRED, "ne_receipts": len(receipts),
            **{g: len(bound[g]) for g in BUNDLE_GROUPS}}


# --- INC-2, O14-O17: the outcome-(ii) consumers' admission (schema sections 5.2, 5.3 and 7) ---------------------------

def nonrule_consumer_admission(ctx, options: Mapping[str, Any]) -> dict[str, Any]:
    """The admission an outcome-(ii) consumer after Freeze 3 runs before its first read through the record (S17, O14;
    and, under section 5.3's proposed policy, the O15-O17 consumers): R5 (no ``FROZEN_RULES.json``); the admitted
    digest ``--nonrule-record-sha256`` equal to the record's bytes (R18); the record side (:func:`check_nonrule_record`
    with the context's own run id); the outcome-(ii) ``FROZEN.json`` (:func:`read_chain_marker`, whose parent is
    then the admitted digest); and the S15 evidence after the record (:func:`s15_after_record_problems` with that
    marker's ``other``: a complete scan; every S15 folder found holding a completed stage record that cites the
    admitted digest with a measured identity equal to the record's ``code``, current outputs and a valid R14 history;
    every scoped or frozen stage record present with its frozen digest; section 5.2: "S17 check[s] that every S15
    stage record cites it"). It does not require equality with the running commit (section 5.3). Returns the checked
    record."""

    root = ctx.root
    if (root / gating.FROZEN_RULES).exists():
        raise NonruleRecordError([("R5", f"{gating.FROZEN_RULES} exists beside {NONRULE_PREFREEZE}")])
    admitted = options.get("nonrule_record_sha256")
    path = root / NONRULE_PREFREEZE
    if not (isinstance(admitted, str) and _SHA256.fullmatch(admitted)):
        raise NonruleRecordError([("R18", ("an outcome-(ii) consumer needs --nonrule-record-sha256, the admitted "
                                           "digest of the record"))])
    if not path.is_file() or _sha(path) != admitted:
        raise NonruleRecordError([("R18", f"the admitted digest differs from the {NONRULE_PREFREEZE} file bytes")])
    rec = check_nonrule_record(ctx, options.get("run_id"))
    marker = read_chain_marker(root, gating.FROZEN)
    problems = s15_after_record_problems(ctx, rec, admitted, frozen_other=dict(_obj(getattr(marker, "other", None))))
    if problems:
        raise NonruleRecordError(problems)
    return rec


# O17 flip_diagnostic: the laterality-category agreement is NOT_OBTAINED under outcome (ii), with the decision
# references of the PI's answer (schema section 8, Q11 = (A)): FINAL 2037, reaffirmed by FINAL 2108 item 1.
LATERALITY_NOT_OBTAINED_REFS = (
    {"ref": ("requests/20261111-2037_PI_Q11_A_flip_laterality_category_part_not_obtained_under_outcome_ii_dated_row_"
             "with_DR8R4_DR9R2_FINAL.md"),
     "sha256": "8822de41039a652180638e47b2d6b567b1d15f4fdb41023c203c6f243a4235df"},
    {"ref": ("requests/20261111-2108_PI_reask_Q11_A_DF12_C_supersedes_2045_S19_moot_entry_keep_FINAL2007_Q12_still_"
             "open_FINAL.md"),
     "sha256": "4700aee7da09ef3566ebe7094ec5fa8e77343307c8bedf22161ec62c88b60a70"},
)


def nonrule_latent_table(ctx, cell: str, seed: int, partition: str):
    """O17 ``decision_span`` under outcome (ii): the full-train latent table of ``partition``, read through
    ``locked.products`` (``full_decision_input``, :func:`frozen_latent_table`) for a joint-path cell, and through the
    section 4.7 route for a full-train-only cell: its recorded producer history must pass
    :func:`s12_fulltrain_history_problems` (R23) and hold the ``("full", partition)`` read, and the table is then read
    and identified as that route checks it (:func:`_latent_table`). A table that neither binds refuses."""

    rec = read_nonrule_marker(ctx.root).record
    if cell not in full_train_only_cells(rec, seed):
        return frozen_latent_table(ctx, cell, seed, "full", partition, NONRULE_PREFREEZE)
    cache: dict[Any, Any] = {}
    problems = s12_fulltrain_history_problems(ctx, cell, seed, cache)
    if partition != "train" and partition not in s12_partitions(ctx, cell, seed, "freeze_history"):
        problems.append(("R23", f"the full-train-only history of {cell} seed {seed} holds no full {partition} read"))
    if problems:
        raise NonruleRecordError(problems)
    return _latent_table(ctx, cell, seed, "full", partition, _decision_identity(ctx, cell, seed, "full", cache))


def full_train_only_cells(rec: Mapping[str, Any], seed: int = PRIMARY_SEED) -> set[str]:
    """The cells whose ``s12_paths`` entry at ``seed`` is ``full_train_only`` in a checked record (section 4.1)."""

    out = set()
    for unit, entry in _obj(rec.get("s12_paths")).items():
        cell, _, s = str(unit).rpartition("/s")
        if s == str(seed) and _obj(entry).get("path") == FULL_TRAIN_ONLY:
            out.add(cell)
    return out
