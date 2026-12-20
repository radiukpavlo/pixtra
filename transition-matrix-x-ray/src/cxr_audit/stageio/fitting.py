"""Stage I/O of S11-S14: latents, transitions, the semantic gate, thresholds and rule discovery, and the rules freeze.

Every function reads the run root through :mod:`cxr_audit.stageio.contract` (gates first) and writes the SPEC §14
layout of :class:`cxr_audit.stageio.layout.Layout`; the maths is the stage modules' (``extract.latents``,
``transition.ridge``, ``transition.metrics``, ``semtra.wedd``, ``semtra.roughsets``, ``semtra.production_rules``).

Implementation readings (to confirm; listed in the coordination request):

* S11 extracts all six fits (full, fold0-fold4) for every partition, so the B-space ensemble sensitivity (E26) has
  its inputs outside train; extraction streams 32 canvases per call of ``extract_latents``.
* S12 also writes the full-train and ensemble reconstructions of every planned partition whose latents exist (G1-a:
  ``freeze.planned_latent_partitions``, each read behind a fresh latents gate and recorded); this reads latents
  only, never outcomes. It saves the five encoder-conditional outer-fold transitions ``t_f`` as
  ``transitions/<cell>/seed<s>/mapper_fold<f>/transition.npz`` (receipt ``mapper_files``; bound by FROZEN_RULES), so
  S17 can flag ``UNSTABLE_ESTIMATE`` objects at inference (Codex review of 435d1c6, finding 1).
* S12 also fits the §9.5 calibrator of every Boolean target on the out-of-fold scores of the train anchors with an
  observed reference and records it, with every target's decoder spec and the decoding log of each reconstructed
  cohort (blocked, projected and out-of-range counts), in its receipt ``transition_fit.json`` (bound by
  FROZEN_RULES; never inside T). S14 decodes with those specs (:mod:`cxr_audit.transition.decoders`), so each Boolean
  attribute's states (§11.3 item 3) are fitted on calibrated probabilities and printed as probabilities, and bounded
  geometry and counts are projected or blocked before WEDD. A calibrator with slope zero is not a hold (PI decision
  A7-SCI-20261022-K38, DQ2): its attribute stays in the S14 inventory with no reconstructed-Boolean states and the
  typed reason ``CALIBRATOR_SLOPE_ZERO``. K38 also makes it ``NE`` in its families; ``decoders.family_ne`` supplies
  those member fields, but no producer applies it yet (the held family producers and the S19 expected scope must).
  A real S14 refuses while an eligible Boolean's calibrator is held (separation, ``NE`` or an unknown status;
  :func:`require_calibrated`). A real S12 and every real S14 mode are held unconditionally
  (``PENDING_BOOL_CALIBRATOR_FIT_ON``; Codex review of ec6e489, C1; :func:`require_calibrator_config`) until a
  reviewed code change follows the dated amendment of ``configs/transition.yaml`` ``bool_calibrator.fit_on``. The
  per-object stability of §11.4 decodes
  the full-train transition and its five encoder-conditional outer-fold transitions ``t_f`` (S12 writes both,
  applied to the full-train ``A`` of every train row, as ``train_mapper_*``) with each attribute's final quantizer;
  the per-row ``UNSTABLE_ESTIMATE`` flags go to the restricted ``object_stability.parquet`` of each rulebook. The
  stability bootstrap uses the frozen bootstrap seed of ``eval.bootstrap``. The chain itself is
  :mod:`cxr_audit.semtra.discovery`.
* Antecedent exclusions (D38; Codex review of c37f994, finding 3): every in-scope head comes from the frozen D14 head
  definitions (:func:`head_definitions`: ``configs/base_model/heads.frozen.yaml``, or ``SYNTHETIC_RUN.json`` in a
  synthetic run), core first, each auxiliary head with its exact source category and its D38 mapping (the registry
  assertion or assertions bound to that category and the location tokens of that finding). The core head excludes the
  ``rules.yaml`` list; an auxiliary head excludes its assertions, its location tokens and, for a device or tube
  category (an assertion that ``support_devices_any`` depends on), ``support_devices_any``; any feature whose registry
  ``tautology_for`` names the head is excluded too. An auxiliary head without a mapping is refused, and so is one
  whose mapping differs from the registry mapping of its category's exact PadChest-GR label (:func:`category_mapping`:
  the assertions whose ``pcgr_tokens`` hold the label, the location features that depend on them, the device flag;
  Codex review of 435d1c6, finding 3). The exclusion audit is stored in each ``discovery.json``.
* Cross-validated certification (§11.7) runs for every rulebook S14 writes (primary and companions) and lands in its
  ``discovery.json``. The §11.7 seed-stability comparison (``rule-discovery --cell <cell> --seed-stability``, after
  every stability seed's S14) and the 200-replicate refit bootstrap of the primary core rulebook (``rule-discovery
  --refit-bootstrap [--workers N]``) are :mod:`cxr_audit.stageio.stability`; FROZEN_RULES binds both and recomputes
  them (:mod:`cxr_audit.stageio.freeze`). The CART, 1R and majority
  baselines (§11.11) are fitted for every primary rulebook on its discovery frame (``baselines.json``).
* Companions (``rules.yaml`` ``scope.companions``; cnxt_grid, seed 17, Y_pcgr_core) live in
  ``rules/<cell>/seed17/<head>/<kind>/`` with cut-points in ``granules/.../<head>/<kind>/``. ``companion_label``: the
  chain refitted with ``Y_pcgr_core`` as the consequent on the out-of-fold B-hat of the train anchors whose label is
  observed (WEDD supervised by the label). ``measured_b_oracle_d_model`` and ``measured_b_oracle_label``: the chain on
  measured B of the same anchors (the same eligible antecedent attributes as the primary rulebook, so the oracle
  isolates the transition-induced loss), with ``d^cf`` and the label as consequents.
* ``FROZEN_RULES.json`` is written by ``rule-discovery --freeze`` (an explicit invocation of every check; the stage
  graph's automatic freeze has no trigger in the CLI yet) from the planned inventory of
  :mod:`cxr_audit.stageio.freeze`, refusing any partial set. It binds the thresholds (in its ``cut_points`` map),
  the S12 and S13 receipts, the reconstructions, every rulebook's ``discovery.json`` (cross-validated certification,
  SPEC §11.7) and the baselines in its existing maps, since the marker schema has no field for them. ``discovery.json``
  is written last and records the hashes of its rulebook files and of the thresholds, S12 and S13 receipts it used.
  ``thresholds.json`` records the producer read history of its six ``validation_select`` tables and each
  ``discovery.json`` that of its head's five out-of-fold ``train`` tables (R2; ``freeze.producer_read``), and
  ``transition_fit.json`` that of S12's own reads (G1-a), which the freeze compares with its inventory.
  S14 refuses to run once ``FROZEN_RULES.json`` exists, and ``full_bundle`` verifies every file against it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from cxr_audit.eval.bootstrap import SEED as BOOTSTRAP_SEED
from cxr_audit.stageio.common import (
    CORE_HEAD,
    DATASET,
    PRIMARY_SEED,
    calibrated,
    context,
    fit_temperature,
    load_transition,
    max_f1_threshold,
    read_frame,
    require,
    save_transition,
    transition_targets,
    write_frame,
)
from cxr_audit.stageio.contract import (
    NOT_APPLICABLE,
    ContractError,
    read_allocations,
    read_b_table,
    read_manifest,
    read_y_table,
)
from cxr_audit.stageio.layout import FOLDS, read_json, write_json

FITS = ("full", *(f"fold{k}" for k in FOLDS))
EXTERNAL_DATASETS = {"external_rsna": "rsna", "external_mimic": "mimic"}
CHUNK = 32
LATENT_PARTITIONS = ("validation_select", "validation_gate", "test", "external_rsna", "external_mimic")
ANTECEDENT_BLOCKS = ("A", "B", "C")
R27_SOURCE = "configs/v4/rules.yaml"
R27_KEYS = {                                 # A7-CFG-20261022-K11: the frozen config is the only source, no fallback
    "max_per_class": ("candidate_ladder", "max_candidates_per_class"),                    # SPEC §11.5
    "min_class_support": ("eligibility", "min_consequent_class_support_train_anchors"),   # SPEC §11.2
    "max_disagreement": ("eligibility", "max_post_discretization_object_disagreement"),   # SPEC §11.2
}
CALIBRATOR_CONFIG = "configs/transition.yaml"
CALIBRATOR_FIT_ON = ("bool_calibrator", "fit_on")
CALIBRATOR_CONFIG_HOLD = "PENDING_BOOL_CALIBRATOR_FIT_ON"    # Codex review of ec6e489, C1


def _dataset(partition: str) -> str:
    return EXTERNAL_DATASETS.get(partition, DATASET)


# --- S11 ------------------------------------------------------------------------------------------------------------

def _extract(model, canv, *, partition: str, root, fid: str, sha: str, heads: Sequence[str], norm) -> Any:
    from cxr_audit.extract.latents import LatentTable, extract_latents
    from cxr_audit.stageio.inputs import model_input

    parts = []
    for start in range(0, len(canv), CHUNK):
        ids = canv.sample_ids[start:start + CHUNK]
        x = model_input(canv.batch(start, start + CHUNK), norm)
        parts.append(extract_latents(model, list(zip(ids, x, strict=True)), partition=partition, run_root=root,
                                     fit_id=fid, checkpoint_sha256=sha, heads=heads))
    checks = {"dim_a": int(model.a_dim), "rows_extracted": sum(p.checks["rows_extracted"] for p in parts),
              "rows_failed": sum(p.checks["rows_failed"] for p in parts), "deterministic_algorithms": True,
              "eval_mode": True, "chunks": len(parts)}
    if any("e25_max_relative_error" in p.checks for p in parts):
        checks["e25_max_relative_error"] = max(p.checks["e25_max_relative_error"] for p in parts)
        checks["e25_scale"] = parts[0].checks["e25_scale"]
    return LatentTable(cell_id=model.cell_id, fit_id=fid, partition=partition, checkpoint_sha256=sha,
                       sample_ids=tuple(s for p in parts for s in p.sample_ids),
                       A=np.concatenate([p.A for p in parts]), logits=np.concatenate([p.logits for p in parts]),
                       failed_sample_ids=tuple(s for p in parts for s in p.failed_sample_ids), checks=checks,
                       heads=tuple(heads))


def extract_stage(**options: Any) -> dict[str, Any]:
    """S11: A and head logits of the six encoders of one cell and seed for one partition."""

    from cxr_audit.config import load_v4
    from cxr_audit.stageio.inputs import load_canvases, load_checkpoint

    require(options, "cell", "seed", "partition")
    ctx = context(options)
    cell, seed, partition = options["cell"], int(options["seed"]), options["partition"]
    norm = load_v4("models")["input"]
    canv = load_canvases(ctx.layout, _dataset(partition), partition, synthetic_allowed=ctx.synthetic)
    order = frozen_head_order(ctx)
    out = {}
    for fit in FITS:
        enc = load_checkpoint(ctx.layout, cell, seed, fit, heads=order, synthetic_allowed=ctx.synthetic)
        table = _extract(enc.model, canv, partition=partition, root=ctx.root, fid=enc.fit_id, sha=enc.sha256,
                         heads=enc.heads, norm=norm)
        path = table.to_parquet(ctx.layout.latent(cell, seed, fit, partition))
        out[fit] = {"path": path.relative_to(ctx.root).as_posix(), "rows": len(table.sample_ids),
                    "failed": len(table.failed_sample_ids), "fit_id": enc.fit_id, "weights_sha256": enc.sha256,
                    "fit_record_sha256": enc.record_sha256, "fit_run_id": enc.run_id}
    return {"stage": "S11", "cell": cell, "seed": seed, "partition": partition, "fits": out,
            "canvas_cache": dict(canv.provenance or {})}


# --- S12 ------------------------------------------------------------------------------------------------------------

def _latents(ctx, cell: str, seed: int, partition: str, fits: Sequence[str] = FITS,
             receipts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The latent tables of ``fits``; with ``receipts``, each read's producer record (R2,
    ``freeze.producer_read``) is appended to it in read order, refusing a table without a matching reader receipt."""

    from cxr_audit.extract.latents import read_latent_table

    tables = {fit: read_latent_table(ctx.layout.latent(cell, seed, fit, partition)) for fit in fits}
    if receipts is not None:
        from cxr_audit.stageio.freeze import producer_read

        receipts += [producer_read(ctx, cell, seed, fit, partition, t) for fit, t in tables.items()]
    return tables


def _aligned(table, ids: Sequence[str], what: str = "A") -> np.ndarray:
    pos = {s: i for i, s in enumerate(table.sample_ids)}
    missing = [s for s in ids if s not in pos]
    if missing:
        raise ContractError(f"{len(missing)} row(s) lack {what} in {table.fit_id}")
    idx = np.array([pos[s] for s in ids], dtype=np.int64)
    return (table.A if what == "A" else table.logits)[idx]


def _common_ids(tables: Mapping[str, Any]) -> list[str]:
    sets = [set(t.sample_ids) for t in tables.values()]
    return sorted(set.intersection(*sets))


def transition_stage(**options: Any) -> dict[str, Any]:
    """S12: full-train T and cross-fitted T_k with the out-of-fold B-hat of train (§9.3), plus reconstructions.

    G1-a: S12 reads only the planned partitions of ``freeze.planned_latent_partitions`` (configuration, never a file
    or receipt) and refuses a present unplanned full table before any read. A preflight takes every planned
    partition's existing latents gate before the first output, and each later probe/read takes it again
    (``freeze.latents_gate``). Every read is recorded in ``transition_fit.json`` (``producer_receipts``, producer
    ``transition_fit``) for the rules freeze to compare. A refusal at a later read propagates: products already written
    (transitions, train reconstructions, earlier partitions' reconstructions) stay on disk, ``transition_fit.json`` is
    not written (no success receipt) and nothing is retried."""

    from cxr_audit.stageio import freeze
    from cxr_audit.transition.decoders import decoder_spec
    from cxr_audit.transition.ridge import ensemble_scores, fit_transitions

    require(options, "cell", "seed")
    ctx = context(options)
    _refuse_full_train_only_receipt(ctx, options["cell"], int(options["seed"]))   # FINAL 1923 item 3; nothing read
    require_calibrator_config(ctx)
    cell, seed = options["cell"], int(options["seed"])
    targets = transition_targets(ctx.registry)
    names = [f.name for f in targets]
    unplanned = freeze.unplanned_latent_partitions(ctx, cell, seed)
    if unplanned:
        raise ContractError(f"{cell} seed {seed}: a full latent table is present for {list(unplanned)}, which "
                            "are not planned for this cell; nothing read")
    planned = freeze.planned_latent_partitions(ctx, cell)
    for part in planned:                                  # preflight: every planned gate before the first output
        freeze.latents_gate(ctx, part, "s12_preflight")
    reads: list[dict[str, Any]] = []
    freeze.latents_gate(ctx, "train", "s12_read")
    tables = _latents(ctx, cell, seed, "train", receipts=reads)
    ids = _common_ids(tables)
    dropped = sorted(set().union(*[set(t.sample_ids) for t in tables.values()]) - set(ids))
    alloc = read_allocations(ctx.layout, allow_synthetic=ctx.synthetic).rows(ids)
    if (alloc.split != "train").any():
        raise ContractError("S12 fits on train rows only")
    B = read_b_table(ctx.layout, DATASET, ["train"], allow_synthetic=ctx.synthetic,
                     registry=ctx.registry).select(names).rows(ids)
    A_full = _aligned(tables["full"], ids)
    A_cf = {k: _aligned(tables[f"fold{k}"], ids) for k in FOLDS}
    ts = fit_transitions(A_full, A_cf, B.values, B.M, alloc.patient_ids, alloc.outer_fold, B.kinds,
                         transforms=[f.target_transform for f in targets])
    calibrators = fit_calibrators(targets, ts.bhat_cf, B.values, B.M, np.asarray(alloc.anchor, dtype=bool))
    decoders = {f.name: decoder_spec(f, calibrators.get(f.name)) for f in targets}
    decoding = {"train_oof": decoding_log(decoders, names, ts.bhat_cf)}
    files = {"full": save_transition(ctx.layout.transition(cell, seed, "full"), ts.full)}
    for k, t in ts.crossfit.items():
        files[f"fold{k}"] = save_transition(ctx.layout.transition(cell, seed, f"fold{k}"), t)
    mapper_files = {f"mapper_fold{k}": save_transition(ctx.layout.transition(cell, seed, f"mapper_fold{k}"), t)
                    for k, t in ts.encoder_conditional.items()}     # §11.4 t_f, applied again at inference
    meta = {"cell": cell, "seed": seed, "targets": names}
    write_frame(ctx.layout.reconstructed(cell, seed, "train_oof"), ids,
                {"outer_fold": alloc.outer_fold, **{n: ts.bhat_cf[:, j] for j, n in enumerate(names)}}, meta)
    write_frame(ctx.layout.reconstructed(cell, seed, "train_encoder_conditional"), ids,
                {n: ts.encoder_conditional_oof[:, j] for j, n in enumerate(names)}, meta)
    mapped = {"train_mapper_full": ts.full.predict_scores(A_full),       # §11.4 mappers on every train row
              **{f"train_mapper_fold{k}": t.predict_scores(A_full) for k, t in ts.encoder_conditional.items()}}
    for cohort, values in mapped.items():
        write_frame(ctx.layout.reconstructed(cell, seed, cohort), ids, {n: values[:, j] for j, n in enumerate(names)},
                    meta)
    recon = {}
    for part in planned:
        freeze.latents_gate(ctx, part, "s12_read")       # fresh before this probe and any following table read
        if not freeze.latent_present(ctx.layout.latent(cell, seed, "full", part)):
            continue
        tabs = _latents(ctx, cell, seed, part, receipts=reads)
        pids = _common_ids(tabs)
        full = ts.full.predict_scores(_aligned(tabs["full"], pids))
        ens = ensemble_scores(ts.crossfit, {k: _aligned(tabs[f"fold{k}"], pids) for k in FOLDS})
        write_frame(ctx.layout.reconstructed(cell, seed, part), pids, {n: full[:, j] for j, n in enumerate(names)},
                    meta)
        write_frame(ctx.layout.reconstructed(cell, seed, f"{part}_ens"), pids,
                    {n: ens[:, j] for j, n in enumerate(names)}, meta)
        recon[part] = len(pids)
        decoding[part] = decoding_log(decoders, names, full)
    fitted_all = ts.full.fitted & np.all([t.fitted for t in ts.crossfit.values()], axis=0)
    report = {"stage": "S12", "cell": cell, "seed": seed, "n_train_rows": len(ids), "rows_dropped": len(dropped),
              "targets": names, "fitted_in_every_fit": [n for n, f in zip(names, fitted_all, strict=True) if f],
              "excluded_full": {names[j]: r for j, r in ts.full.excluded_targets.items()},
              "lambda_full": {n: (None if not np.isfinite(v) else float(v)) for n, v in zip(names, ts.full.lam,
                                                                                            strict=True)},
              "coordinates_full": ts.full.coords.to_dict(), "reconstructed_partitions": recon,
              "files": {k: p.relative_to(ctx.root).as_posix() for k, p in files.items()},
              "mapper_files": {k: p.relative_to(ctx.root).as_posix() for k, p in mapper_files.items()},
              "calibrators": calibrators, "decoders": decoders, "decoding": decoding,
              "producer_receipts": freeze.producer_record(freeze.S12_PRODUCER, reads)}
    write_json(ctx.layout.transition(cell, seed, "full").parent.parent / "transition_fit.json", report)
    return report


# --- S12, full-train-only path (PI FINAL 20261111-1923 items 1-2) ---------------------------------------------------

S12_JOINT_RECEIPT = "transition_fit.json"
FULL_TRAIN_ONLY_PATH = "full_train_only"
FULL_TRAIN_ONLY_PRODUCER = "transition_fit_full_train_only"      # the joint path's producer is freeze.S12_PRODUCER
TRAIN_IDS_HASH_FORMAT = "provenance.hashing.hash_ids"   # as latents' ordered_id_hash_format; fitted (sorted) order
FULL_TRAIN_ONLY_RECEIPT = "transition_fit_full_train_only.json"  # never transition_fit.json: no consumer mistakes it
NOT_OBTAINED = "NOT_OBTAINED"
FULL_TRAIN_ONLY_NOT_OBTAINED = (              # FINAL 1923 item 2, then what the item 1 path does not produce
    "decoders", "calibrators", "s12_receipt_items_on_bhat_cf", "oof_reconstruction",
    "encoder_conditional_reconstruction", "ensemble_reconstruction", "s13_semantic_gate", "oof_decision_inputs",
    "crossfit_transitions", "mapper_transitions", "mapper_reconstructions")


def _s12_dir(ctx, cell: str, seed: int):
    return ctx.layout.transition(cell, seed, "full").parent.parent


def refuse_full_train_only_products(options: Mapping[str, Any]) -> None:
    """The joint S12 path, and the joint S13, refuse a cell and seed whose full-train-only receipt exists, before
    anything is read, so one unit never holds the products of both paths (FINAL 1923 item 3)."""

    require(options, "cell", "seed")
    ctx = context(options)
    _refuse_full_train_only_receipt(ctx, options["cell"], int(options["seed"]))


def _refuse_full_train_only_receipt(ctx, cell: str, seed: int) -> None:
    """:func:`refuse_full_train_only_products` on a context the caller already holds (the joint S12 stage)."""

    receipt = _s12_dir(ctx, cell, seed) / FULL_TRAIN_ONLY_RECEIPT
    if receipt.exists():
        raise ContractError(f"{receipt.relative_to(ctx.root).as_posix()} exists: this unit's S12 products come from "
                            "the full-train-only path, and the joint path would mix them; nothing read")


def transition_full_train_only_stage(**options: Any) -> dict[str, Any]:
    """S12, full-train-only path (PI FINAL 20261111-1923 items 1-2): the full-train transition T of §9.3 (SPEC l.1064,
    l.1077), fitted from the full-train encoder's ``train`` latents only, with the same computation as the joint path
    (:func:`cxr_audit.transition.ridge.fit_full_transition`); ``train_mapper_full`` and every planned ``<part>``
    reconstruction from T.

    Identity scope (PI FINAL 20261111-2035, Q10 = (A)): T and the full reconstructions equal the joint path's when all
    six train tables (full and the five folds), and each evaluated partition's six tables, hold the same rows. With a
    fold-specific extraction failure they differ by design, a documented exception: this path fits and reconstructs
    the full table's rows (SPEC §9.3), while the joint path, unchanged from main, uses the six-table intersection. The
    receipt records the fitted row count (``n_train_rows``) and ``train_ids_sha256`` (``provenance.hashing.hash_ids``
    of the fitted train sample ids in fitted order, which is sorted), so any difference is visible. It reads no ``fold<k>`` table, and nothing in its fit or penalty choice comes from the
    cross-fit track. It never writes a decoder, a calibrator, a ``fold<k>`` or ``mapper_fold<k>`` transition or an
    out-of-fold, ensemble or encoder-conditional reconstruction; its receipt types them ``NOT_OBTAINED``
    (:data:`FULL_TRAIN_ONLY_NOT_OBTAINED`) and names the path and its producer.

    G1-a as on the joint path: a present unplanned full table is refused before any read; every planned partition's
    gate is taken at the preflight before the first output; a fresh gate is taken before each later probe and read;
    every read is recorded (``freeze.producer_read``) in the receipt's ``producer_receipts`` (producer
    :data:`FULL_TRAIN_ONLY_PRODUCER`). A later refusal propagates, products already written stay, and the receipt is not
    written. The unit refuses while any joint S12 product exists (the joint path applies where the cross-fit finished,
    FINAL 1923 item 1). The calibrator-configuration hold of a real S12 (:func:`require_calibrator_config`) is kept, so
    this path does not lift a real-run hold by itself."""

    from cxr_audit.provenance.hashing import hash_ids
    from cxr_audit.stageio import freeze
    from cxr_audit.transition.ridge import fit_full_transition

    require(options, "cell", "seed")
    ctx = context(options)
    require_calibrator_config(ctx)
    cell, seed = options["cell"], int(options["seed"])
    joint = [p for p in (_s12_dir(ctx, cell, seed) / S12_JOINT_RECEIPT,
                         *(ctx.layout.transition(cell, seed, f) for f in (*FITS[1:], *(f"mapper_{f}" for f in FITS[1:]))))
             if p.exists()]
    if joint:
        raise ContractError(f"{cell} seed {seed}: joint S12 products exist ({joint[0].relative_to(ctx.root).as_posix()}"
                            "); the joint path applies to this unit; nothing read")
    targets = transition_targets(ctx.registry)
    names = [f.name for f in targets]
    unplanned = freeze.unplanned_latent_partitions(ctx, cell, seed)
    if unplanned:
        raise ContractError(f"{cell} seed {seed}: a full latent table is present for {list(unplanned)}, which "
                            "are not planned for this cell; nothing read")
    planned = freeze.planned_latent_partitions(ctx, cell)
    for part in planned:                                  # preflight: every planned gate before the first output
        freeze.latents_gate(ctx, part, "s12_preflight")
    reads: list[dict[str, Any]] = []
    freeze.latents_gate(ctx, "train", "s12_read")
    tables = _latents(ctx, cell, seed, "train", fits=("full",), receipts=reads)
    ids = _common_ids(tables)
    alloc = read_allocations(ctx.layout, allow_synthetic=ctx.synthetic).rows(ids)
    if (alloc.split != "train").any():
        raise ContractError("S12 fits on train rows only")
    B = read_b_table(ctx.layout, DATASET, ["train"], allow_synthetic=ctx.synthetic,
                     registry=ctx.registry).select(names).rows(ids)
    A_full = _aligned(tables["full"], ids)
    full_t = fit_full_transition(A_full, B.values, B.M, alloc.patient_ids, B.kinds,
                                 transforms=[f.target_transform for f in targets])
    files = {"full": save_transition(ctx.layout.transition(cell, seed, "full"), full_t)}
    meta = {"cell": cell, "seed": seed, "targets": names}
    mapped = full_t.predict_scores(A_full)
    write_frame(ctx.layout.reconstructed(cell, seed, "train_mapper_full"), ids,
                {n: mapped[:, j] for j, n in enumerate(names)}, meta)
    recon = {}
    for part in planned:
        freeze.latents_gate(ctx, part, "s12_read")       # fresh before this probe and any following table read
        if not freeze.latent_present(ctx.layout.latent(cell, seed, "full", part)):
            continue
        tabs = _latents(ctx, cell, seed, part, fits=("full",), receipts=reads)
        pids = _common_ids(tabs)
        values = full_t.predict_scores(_aligned(tabs["full"], pids))
        write_frame(ctx.layout.reconstructed(cell, seed, part), pids, {n: values[:, j] for j, n in enumerate(names)},
                    meta)
        recon[part] = len(pids)
    report = {"stage": "S12", "s12_path": FULL_TRAIN_ONLY_PATH, "cell": cell, "seed": seed, "n_train_rows": len(ids),
              "train_ids_sha256": hash_ids(ids), "train_ids_hash_format": TRAIN_IDS_HASH_FORMAT,
              "targets": names, "fitted_full": [n for n, f in zip(names, full_t.fitted, strict=True) if f],
              "excluded_full": {names[j]: r for j, r in full_t.excluded_targets.items()},
              "lambda_full": {n: (None if not np.isfinite(v) else float(v)) for n, v in zip(names, full_t.lam,
                                                                                            strict=True)},
              "coordinates_full": full_t.coords.to_dict(), "reconstructed_partitions": recon,
              "files": {k: p.relative_to(ctx.root).as_posix() for k, p in files.items()},
              "not_obtained": {item: NOT_OBTAINED for item in FULL_TRAIN_ONLY_NOT_OBTAINED},
              "authority": "PI FINAL 20261111-1923 items 1-2",
              "producer_receipts": freeze.producer_record(FULL_TRAIN_ONLY_PRODUCER, reads)}
    write_json(_s12_dir(ctx, cell, seed) / FULL_TRAIN_ONLY_RECEIPT, report)
    return report


def fit_calibrators(targets, bhat_cf: np.ndarray, B: np.ndarray, M: np.ndarray,
                    anchors: np.ndarray) -> dict[str, dict[str, Any]]:
    """The §9.5 calibrator of every Boolean target on the out-of-fold scores of the train anchors with an observed
    reference (one study per patient)."""

    from cxr_audit.transition.decoders import fit_calibrator

    out = {}
    for j, f in enumerate(targets):
        if f.kind == "bool":
            rows = anchors & M[:, j] & np.isfinite(bhat_cf[:, j])
            out[f.name] = fit_calibrator(bhat_cf[rows, j], B[rows, j])
    return out


def decoding_log(decoders: Mapping[str, Mapping[str, Any]], names: Sequence[str],
                 values: np.ndarray) -> dict[str, Any]:
    """Per target, the counts of finite, blocked, projected and out-of-range raw reconstructions (§9.5 "Every
    projection is logged"; §13.2 range violations; a count's upper domain is logged, never applied, DQ1); a Boolean
    without an ``OK`` calibrator records its status. Every spec must pass ``check_spec``."""

    from cxr_audit.transition.decoders import CALIBRATOR_OK, check_spec, decode

    out = {}
    for j, n in enumerate(names):
        spec = decoders[n]
        check_spec(spec)
        if spec["rule"] == "logistic" and spec.get("calibrator_status") != CALIBRATOR_OK:
            out[n] = {"status": spec.get("calibrator_status")}
        else:
            out[n] = decode(spec, values[:, j]).summary()
    return out


def receipt_decoders(ctx, cell: str, seed: int) -> dict[str, dict[str, Any]]:
    """The decoder specs that S12 recorded for this cell and seed (§9.5), each complete (``check_spec``) and the one
    the registry fixes for its target (``check_bound``: a domain decoder is never read as a tunable value)."""

    from cxr_audit.transition.decoders import check_bound, check_spec

    receipt = read_json(ctx.layout.transition(cell, seed, "full").parent.parent / "transition_fit.json")
    decoders = receipt.get("decoders")
    if not isinstance(decoders, Mapping):
        raise ContractError("the S12 receipt records no §9.5 decoders; rerun S12")
    for name, spec in decoders.items():
        if name not in ctx.registry.names:
            raise ContractError(f"S12 decoder of {name}: not a registry target")
        try:
            check_spec(spec)
            check_bound(ctx.registry[name], spec)
        except ValueError as exc:
            raise ContractError(f"S12 decoder of {name}: {exc}") from None
    return dict(decoders)


# --- S13 ------------------------------------------------------------------------------------------------------------

def applicability(B) -> np.ndarray:
    """The n x p applicability mask of a B table for the block-C availability gate (PI decision A7-SCI-20261022-K17):
    False exactly where the state is ``NOT_APPLICABLE``, so ``QC_BLOCKED``, ``UNCERTAIN``, ``NOT_LOCALIZABLE`` and
    every other unobserved state stay in the denominator."""

    return np.asarray(B.states != NOT_APPLICABLE, dtype=bool)


def _gate_path(ctx, cell: str, seed: int):
    return ctx.layout.crossfit(cell, seed) / "semantic_gate.json"


S13_READ_EVIDENCE = "semantic_gate.reads.json"      # beside semantic_gate.json, never inside it (PI FINAL 2217 item 1)
S13_READ_EVIDENCE_SCHEMA = "cxr_audit.s13_read_evidence/1"
S13_READ_EVIDENCE_PRODUCER = "semantic_gate"        # the joint S13 only; the data-support-only S13 never writes it


def _read_evidence_path(ctx, cell: str, seed: int):
    return ctx.layout.crossfit(cell, seed) / S13_READ_EVIDENCE


def _producer_reads(ctx, *, cohort: str, path, rows_sha256: str | None, ids: Sequence[str], b_all,
                    alloc) -> dict[str, Any]:
    """The three producer-time read identities of an S13 report, in the shapes of the non-rule pre-freeze schema
    (section 4.8; section 4.6 for the joint S13): ``s12_rows`` (the cohort's file bytes hashed before parsing, its row
    count and the ``hash_ids`` digest of its ``sample_id`` order), ``b`` (the train B table read: manifest digest and
    the bound payload) and ``allocations`` (the reader's ``selection_identity``)."""

    from cxr_audit.provenance.hashing import hash_ids, sha256_json
    from cxr_audit.stageio.contract import MANIFEST_DIGEST_ENCODING, selection_identity

    b_name = ctx.layout.outcome(DATASET, "B", "train").name
    entry = (b_all.manifest.get("partition_files") or {}).get("train", {}).get(b_name)
    if not isinstance(entry, Mapping):
        raise ContractError(f"train/{b_name}: the B payload is not bound by the manifest")
    return {"s12_rows": {"cohort": cohort, "file": path.relative_to(ctx.root).as_posix(),
                         "sha256": rows_sha256, "rows": len(ids), "ordered_row_sha256": hash_ids(ids)},
            "b": {"dataset": DATASET, "manifest": {"digest": sha256_json(dict(b_all.manifest)),
                                                   "encoding": MANIFEST_DIGEST_ENCODING},
                  "payload": {"file": b_name, "sha256": entry["sha256"],
                              "ordered_row_sha256": entry["ordered_row_sha256"]},
                  "selected_ordered_row_sha256": hash_ids(ids)},
            "allocations": selection_identity(alloc)}


def _write_read_evidence(ctx, options: Mapping[str, Any], cell: str, seed: int, **reads: Any) -> None:
    """The joint S13's producer-time read evidence (schema section 4.6; open item O12), written after the report:
    the report's exact bytes are hashed from disk after its atomic replace, then ``semantic_gate.reads.json`` is
    written. It binds the evidence to those bytes (``report.sha256``) and to the run: the SHA-256 of the run root's
    ``FROZEN_ENCODERS.json`` at producer time (``null`` when absent) and ``options["run_id"]``, the caller's
    ``--run-id`` (``null`` with ``--run-root`` alone; R10, Q14 = A). A failure before this write leaves the report
    without evidence (fresh) or the prior evidence in place (re-run); the freeze-side check (R22) is the O5 reader's."""

    from cxr_audit.provenance import gating
    from cxr_audit.provenance.hashing import sha256_file

    report = _gate_path(ctx, cell, seed)
    encoders = ctx.root / gating.FROZEN_ENCODERS
    evidence = {"schema": S13_READ_EVIDENCE_SCHEMA, "producer": S13_READ_EVIDENCE_PRODUCER, "stage": "S13",
                "cell": cell, "seed": seed,
                "report": {"file": report.relative_to(ctx.root).as_posix(), "sha256": sha256_file(report)},
                "run": {"frozen_encoders_sha256": sha256_file(encoders) if encoders.is_file() else None,
                        "run_id": options.get("run_id")},
                "producer_reads": _producer_reads(ctx, **reads)}
    write_json(_read_evidence_path(ctx, cell, seed), evidence)


def gate_stage(**options: Any) -> dict[str, Any]:
    """S13: data-support and reconstruction gates on the out-of-fold train rows (§11.2, D37). Block-C reference
    availability counts the anchor rows whose B state is not ``NOT_APPLICABLE`` (PI decision A7-SCI-20261022-K17;
    the integrator's review of 547cee4/fb554fc, item 5); each support record carries its typed ``details``.

    The report ``semantic_gate.json`` is computed and written exactly as at main. Only after it, the producer-time read
    evidence ``semantic_gate.reads.json`` is written beside it (:func:`_write_read_evidence`; schema section 4.6, O12).
    """

    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.transition.metrics import (
        anchor_rows,
        data_support_gates,
        rank_eligible,
        reconstruction_gate,
    )

    require(options, "cell", "seed")
    ctx = context(options)
    cell, seed = options["cell"], int(options["seed"])
    oof_path = ctx.layout.reconstructed(cell, seed, "train_oof")
    oof_sha256 = sha256_file(oof_path) if oof_path.is_file() else None   # before it is parsed (a separate open)
    oof = read_frame(oof_path)                                           # a missing file refuses here, as at main
    ids = oof["sample_id"].tolist()
    names = [c for c in oof.columns if c not in ("sample_id", "outer_fold")]
    b_all = read_b_table(ctx.layout, DATASET, ["train"], allow_synthetic=ctx.synthetic, registry=ctx.registry)
    B = b_all.select(names).rows(ids)
    alloc = read_allocations(ctx.layout, allow_synthetic=ctx.synthetic).rows(ids)
    if not np.array_equal(alloc.anchor, anchor_rows(alloc.patient_ids, ids)):
        raise ContractError("contract anchors differ from transition.metrics.anchor_rows on the S12 rows")
    bhat = oof[names].to_numpy(dtype=np.float64)
    block_c = [f.name for f in B.features if f.block == "C"]
    support = data_support_gates(B.values, B.M, targets=names, kinds=B.kinds, patients=alloc.patient_ids,
                                 anchors=alloc.anchor, block_c=block_c, applicable=applicability(B))
    obs_anchor = B.M & alloc.anchor[:, None]
    fitted = [j for j in range(len(names)) if obs_anchor[:, j].any() and np.isfinite(bhat[obs_anchor[:, j], j]).all()]
    gate = reconstruction_gate(B.values[:, fitted], bhat[:, fitted], B.M[:, fitted],
                               targets=[names[j] for j in fitted], kinds=[B.kinds[j] for j in fitted],
                               patients=alloc.patient_ids, sample_ids=ids, folds=alloc.outer_fold)
    passed_support = {s.target: s.passed for s in support}
    eligible = rank_eligible(gate, ctx.registry.names, eligible=lambda t: passed_support.get(t, False))
    report = {"stage": "S13", "cell": cell, "seed": seed, "n_train_rows": len(ids),
              "support": [{"target": s.target, "passed": s.passed, "reasons": s.reasons, "counts": s.counts,
                           "details": s.details} for s in support],
              "reconstruction": [g.to_dict() for g in gate],
              "not_fitted": [names[j] for j in range(len(names)) if j not in fitted],
              "eligible_ranked": eligible}
    write_json(_gate_path(ctx, cell, seed), report)
    _write_read_evidence(ctx, options, cell, seed, cohort="train_oof", path=oof_path, rows_sha256=oof_sha256, ids=ids,
                         b_all=b_all, alloc=alloc)
    return {k: report[k] for k in ("stage", "cell", "seed", "n_train_rows", "eligible_ranked", "not_fitted")}


DATA_SUPPORT_ONLY_PRODUCER = "semantic_gate_data_support_only"   # PI FINAL 20261111-1951 item 2
S13_RECONSTRUCTION_ITEMS = ("reconstruction", "not_fitted", "eligible_ranked")   # need train_oof: NOT_OBTAINED there


def is_data_support_only(report: Mapping[str, Any]) -> bool:
    """The data-support-only S13 report (PI FINAL 20261111-1951 item 2): it names its producer, and its
    reconstruction-gate items are NOT_OBTAINED, never filled."""

    return report.get("producer") == DATA_SUPPORT_ONLY_PRODUCER and all(
        report.get(k) == NOT_OBTAINED for k in S13_RECONSTRUCTION_ITEMS)


def support_passed(report: Mapping[str, Any]) -> set[str]:
    """The targets that passed the data-support gates (§11.2), from either S13 report: the joint report of
    :func:`gate_stage` or the data-support-only report of :func:`data_support_only_stage`. Only ``support`` is read.
    A report that names another producer, or a data-support-only report with a filled reconstruction-gate item, is
    refused."""

    if "producer" in report and not is_data_support_only(report):
        raise ContractError("the S13 report names another producer, or fills a NOT_OBTAINED reconstruction-gate item")
    support = report.get("support")
    if not isinstance(support, list):
        raise ContractError("the S13 report has no support list")
    return {s["target"] for s in support if s["passed"]}


def data_support_only_stage(**options: Any) -> dict[str, Any]:
    """S13, data-support-only (PI FINAL 20261111-1951 item 2), for a cell and seed on the full-train-only S12 path:
    only the data-support gates of §11.2, from B, the allocations and their anchors. No ``train_oof``, no ``fold<k>``
    or other latent table and no S12 receipt item is read, and no reconstruction gate runs: ``reconstruction``,
    ``not_fitted`` and ``eligible_ranked`` are NOT_OBTAINED and never filled.

    The rows (and the target order) are those of the full-train-only S12's ``train_mapper_full`` reconstruction, the
    train rows its T was fitted on; only its ``sample_id`` and column names are used. On the joint path that cohort has
    exactly the ``train_oof`` rows (both written with the same ids in :func:`transition_stage`), so the support entries
    equal the joint S13's when all six train tables hold the same rows (PI FINAL 20261111-2035, Q10 = (A)); with a
    fold-specific extraction failure the full-train-only rows are the full table's, a documented exception. The allocations' train rows are not used: S11 excludes a row whose
    activations are not finite (:mod:`cxr_audit.extract.latents`), so they can exceed the S12 rows.

    The report is written where the joint report is (``semantic_gate.json``), names its producer and records its reads
    at producer time (``producer_reads``). It refuses, before any read, a unit without the full-train-only receipt or
    with the joint receipt; the joint S13 refuses a unit with the full-train-only receipt."""

    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.transition.metrics import anchor_rows, data_support_gates

    require(options, "cell", "seed")
    ctx = context(options)
    cell, seed = options["cell"], int(options["seed"])
    s12 = _s12_dir(ctx, cell, seed)
    if (s12 / S12_JOINT_RECEIPT).exists() or not (s12 / FULL_TRAIN_ONLY_RECEIPT).is_file():
        raise ContractError(f"{cell} seed {seed}: the data-support-only S13 runs only on a unit of the full-train-only "
                            f"S12 path ({FULL_TRAIN_ONLY_RECEIPT} present, no {S12_JOINT_RECEIPT}); nothing read")
    path = ctx.layout.reconstructed(cell, seed, "train_mapper_full")
    rows_sha256 = sha256_file(path)                       # hashed before it is parsed (separate opens)
    frame = read_frame(path)
    ids = frame["sample_id"].tolist()
    names = [c for c in frame.columns if c != "sample_id"]
    b_all = read_b_table(ctx.layout, DATASET, ["train"], allow_synthetic=ctx.synthetic, registry=ctx.registry)
    B = b_all.select(names).rows(ids)
    alloc = read_allocations(ctx.layout, allow_synthetic=ctx.synthetic).rows(ids)
    if not np.array_equal(alloc.anchor, anchor_rows(alloc.patient_ids, ids)):
        raise ContractError("contract anchors differ from transition.metrics.anchor_rows on the S12 rows")
    block_c = [f.name for f in B.features if f.block == "C"]
    support = data_support_gates(B.values, B.M, targets=names, kinds=B.kinds, patients=alloc.patient_ids,
                                 anchors=alloc.anchor, block_c=block_c, applicable=applicability(B))
    reads = _producer_reads(ctx, cohort="train_mapper_full", path=path, rows_sha256=rows_sha256, ids=ids,
                            b_all=b_all, alloc=alloc)
    report = {"stage": "S13", "producer": DATA_SUPPORT_ONLY_PRODUCER, "s12_path": FULL_TRAIN_ONLY_PATH,
              "cell": cell, "seed": seed, "n_train_rows": len(ids),
              "support": [{"target": s.target, "passed": s.passed, "reasons": s.reasons, "counts": s.counts,
                           "details": s.details} for s in support],
              **{k: NOT_OBTAINED for k in S13_RECONSTRUCTION_ITEMS},
              "authority": "PI FINAL 20261111-1951 item 2", "producer_reads": reads}
    write_json(_gate_path(ctx, cell, seed), report)
    return {k: report[k] for k in ("stage", "producer", "cell", "seed", "n_train_rows")}


# --- S14 ------------------------------------------------------------------------------------------------------------

def manifest_heads(ctx) -> list[str]:
    return list(read_manifest(ctx.layout, DATASET, allow_synthetic=ctx.synthetic)["head_order"])


def heads_in_scope(cell: str, seed: int, heads: Sequence[str]) -> list[str]:
    """``configs/v4/rules.yaml`` scope (D38): the core head everywhere; auxiliary heads for cnxt_grid at seed 17."""

    from cxr_audit.config import load_v4

    scope = load_v4("rules")["scope"]
    out = [CORE_HEAD] if CORE_HEAD in heads else []
    aux = scope["auxiliary_heads"]
    if cell in aux["cells"] and seed == int(aux["seed"]):
        out += [h for h in heads if h != CORE_HEAD]
    return out


def _thresholds(ctx, cell: str, seed: int, heads: Sequence[str], receipts: list[dict[str, Any]] | None = None,
                label_receipts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Per-head temperature and max-F1 threshold of every encoder on ``validation_select`` (§8.4); ``receipts``
    collects the producer read records (:func:`_latents`) and ``label_receipts`` the record of each fit's Y read
    (``freeze.producer_label_read``, refusing a Y read without its receipt envelope). Values are unchanged."""

    tables = _latents(ctx, cell, seed, "validation_select", receipts=receipts)
    out: dict[str, Any] = {}
    for fit, table in tables.items():
        Y = read_y_table(ctx.layout, DATASET, ["validation_select"], allow_synthetic=ctx.synthetic)
        Y = Y.rows(table.sample_ids)
        if label_receipts is not None:
            from cxr_audit.stageio.freeze import producer_label_read

            label_receipts.append(producer_label_read(ctx, fit, Y, table))
        out[fit] = {}
        for head in heads:
            k = table.heads.index(head)
            obs = Y.states[:, Y.heads.index(head)] == "OBSERVED"
            z, y = table.logits[obs, k].astype(np.float64), Y.head(head)[obs]
            temp = fit_temperature(z, y)
            t, f1 = max_f1_threshold(calibrated(z, temp), y)
            out[fit][head] = {"temperature": temp, "threshold": t, "f1": f1, "n": int(obs.sum()),
                              "n_positive": int(y.sum())}
    return out


def oof_decisions(ctx, cell: str, seed: int, ids: Sequence[str], folds: np.ndarray, head: str,
                  thresholds: Mapping[str, Any], receipts: list[dict[str, Any]] | None = None) -> np.ndarray:
    """The cross-fitted decision of each train row: ``E_k``'s calibrated head at ``E_k``'s own threshold (D37);
    ``receipts`` collects the producer read records (:func:`_latents`)."""

    d = np.full(len(ids), -1, dtype=int)
    tables = _latents(ctx, cell, seed, "train", fits=[f"fold{k}" for k in FOLDS], receipts=receipts)
    for k in FOLDS:
        rows = np.flatnonzero(folds == k)
        table = tables[f"fold{k}"]
        z = _aligned(table, [ids[i] for i in rows], "logits")[:, table.heads.index(head)]
        th = thresholds[f"fold{k}"][head]
        d[rows] = (calibrated(z, th["temperature"]) >= th["threshold"]).astype(int)
    if (d < 0).any():
        raise ContractError("a train row has no out-of-fold decision")
    return d


HEADS_STATUS_FROZEN = "FROZEN"
HEADS_FIELDS = ("schema", "heads_status", "source_s01_manifest_sha256", "head_selection_policy",
                "head_selection_policy_sha256", "registry_sha256", "registry_hash_encoding", "head_order",
                "head_definitions")
CORE_FIELDS = ("id", "kind", "source_category", "positive_train_studies", "reference_feature")
AUXILIARY_FIELDS = ("id", "kind", "source_category", "positive_train_studies", "antecedent_exclusions")
EXCLUSION_FIELDS = ("assertions", "location_features")
CORE_REFERENCE = "opacity_core"
S01_BINDINGS = ("head_selection_policy", "head_selection_policy_sha256", "registry_sha256", "registry_hash_encoding")
CORE_FINDINGS = "core_finding_assertions"
SOURCE_SYMBOLS = ("location_labels", "source_binding")         # source requirements of block B, never assertions


def _heads_document(source: str, data: Any, reg) -> list[Mapping[str, Any]]:
    """The checks of a ``cxr_audit.heads_frozen/1`` document that need no run input (stream 1's
    ``docs/protocols/S03_TRANSPORT_CONTRACT.md``, "Frozen-head producer and reader schema"; Codex review of e766f86,
    finding 1): exactly the published fields, ``FROZEN``, the consumed policy and its canonical hash, this registry,
    unique ids in ``head_order`` order, integer non-Boolean counts (auxiliary counts meeting the policy), the exact core
    fields without inline exclusions, and auxiliary exclusions of exactly ``assertions`` and ``location_features``."""

    from cxr_audit.provenance.hashing import sha256_json
    from cxr_audit.stageio.contract import (
        HEADS_SCHEMA,
        REGISTRY_HASH_ENCODING,
        head_selection_policy,
    )

    if not isinstance(data, Mapping):
        raise ContractError(f"{source} is not a mapping")
    if data.get("schema") != HEADS_SCHEMA:
        raise ContractError(f"{source}: schema {data.get('schema')!r} is not {HEADS_SCHEMA}")
    if data.get("heads_status") != HEADS_STATUS_FROZEN:
        raise ContractError(f"{source} is not frozen (heads_status {data.get('heads_status')!r}): a candidate head "
                            "list is refused")
    if sorted(data) != sorted(HEADS_FIELDS):
        raise ContractError(f"{source}: the fields {sorted(data)} are not exactly the {HEADS_SCHEMA} fields "
                            f"{sorted(HEADS_FIELDS)}")
    policy, bound = head_selection_policy(), data["head_selection_policy"]
    if not (isinstance(bound, Mapping) and sorted(bound) == sorted(policy)
            and all(type(bound[k]) is type(v) and bound[k] == v for k, v in policy.items())):
        raise ContractError(f"{source}: head_selection_policy {bound!r} is not the consumed S01 policy {policy}")
    if data["head_selection_policy_sha256"] != sha256_json(policy):
        raise ContractError(f"{source}: head_selection_policy_sha256 is not the canonical hash of its policy")
    if data["registry_hash_encoding"] != REGISTRY_HASH_ENCODING or data["registry_sha256"] != reg.sha256:
        raise ContractError(f"{source}: registry_sha256 and registry_hash_encoding do not name this run's registry "
                            f"({REGISTRY_HASH_ENCODING})")
    records, listed = data["head_definitions"], data["head_order"]
    if not isinstance(records, list) or not all(isinstance(r, Mapping) for r in records):
        raise ContractError(f"{source} has no head_definitions list")
    if not isinstance(listed, list) or not listed or not all(isinstance(h, str) and h for h in listed):
        raise ContractError(f"{source} has no head_order list")
    if [r.get("id") for r in records] != listed or len(set(listed)) != len(listed):
        raise ContractError(f"{source}: the head_definitions ids {[r.get('id') for r in records]} and order differ "
                            f"from its head_order {listed}, or repeat a head")
    threshold = policy["min_positive_train_studies"]
    for k, r in enumerate(records):
        hid, core = r.get("id"), r.get("kind") == "core"
        if core != (k == 0) or r.get("kind") not in ("core", "auxiliary") or core != (hid == CORE_HEAD):
            raise ContractError(f"{source}: the core head {CORE_HEAD} comes first and every other head is auxiliary")
        n = r.get("positive_train_studies")
        if type(n) is not int or n < 0:
            raise ContractError(f"{source}: head {hid}: positive_train_studies {n!r} is not a non-negative integer")
        if core:
            if "antecedent_exclusions" in r:
                raise ContractError(f"{source}: the core head carries inline antecedent_exclusions; "
                                    "configs/v4/rules.yaml tautology_exclusions is the sole core-exclusion authority")
            if sorted(r) != sorted(CORE_FIELDS) or r["source_category"] is not None \
                    or r["reference_feature"] != CORE_REFERENCE:
                raise ContractError(f"{source}: the core head needs exactly the fields {list(CORE_FIELDS)}, "
                                    f"source_category null and reference_feature {CORE_REFERENCE}")
            continue
        if not (isinstance(r.get("source_category"), str) and r["source_category"].strip()):
            raise ContractError(f"{source}: auxiliary head {hid} has no source category")
        if n < threshold:
            raise ContractError(f"{source}: auxiliary head {hid}: positive_train_studies {n} is below the frozen "
                                f"policy's {threshold}")
        ex = r.get("antecedent_exclusions")
        if sorted(r) != sorted(AUXILIARY_FIELDS) or not isinstance(ex, Mapping) or sorted(ex) != sorted(EXCLUSION_FIELDS) \
                or not all(isinstance(ex[f], list) and all(isinstance(x, str) and x for x in ex[f])
                           for f in EXCLUSION_FIELDS):
            raise ContractError(f"{source}: auxiliary head {hid} needs exactly the fields {list(AUXILIARY_FIELDS)}, "
                                f"with antecedent_exclusions of exactly {list(EXCLUSION_FIELDS)} (registry names)")
    return records


def head_definitions(ctx) -> dict[str, dict[str, Any]]:
    """The frozen D14 heads in the contract's head order with their category provenance and D38 exclusion mapping.

    A real run reads ``configs/base_model/heads.frozen.yaml`` and a synthetic run the ``heads_frozen`` document of
    ``SYNTHETIC_RUN.json``; both are complete ``cxr_audit.heads_frozen/1`` documents, checked by
    :func:`_heads_document` (Codex review of e766f86, finding 1) before any run input is touched. Stream 2 reads
    ``head_order`` of the same file (``train/fit_spec.frozen_heads``), so both readers refuse the same files (stream-2
    review of 435d1c6, finding 4). Then the S01 manifest is read, so a real run stops at the real-input hold before the
    manifest is hashed: ``source_s01_manifest_sha256`` must be the SHA-256 of its bytes, ``head_order`` the contract's,
    the policy, its hash and the registry identity the manifest's, and the manifest's candidate ``head_definitions``
    (where present) preserved in ids, kinds, source categories and counts.
    """

    from cxr_audit.provenance.hashing import is_sha256, sha256_file
    from cxr_audit.stageio.freeze import HEADS_FROZEN
    from cxr_audit.stageio.synthetic import HEADS_KEY, MARKER

    if ctx.synthetic:
        marker = read_json(ctx.root / MARKER)
        source, data = f"{MARKER} ({HEADS_KEY})", marker.get(HEADS_KEY) if isinstance(marker, Mapping) else None
    else:
        import yaml

        from cxr_audit.config import repo_root

        path = repo_root() / HEADS_FROZEN
        if not path.is_file():
            raise ContractError(f"{HEADS_FROZEN} does not exist: the frozen D14 heads and their D38 mapping are needed")
        source, data = HEADS_FROZEN, yaml.safe_load(path.read_text(encoding="utf-8"))
    records = _heads_document(source, data, ctx.registry)
    man = read_manifest(ctx.layout, DATASET, allow_synthetic=ctx.synthetic)          # the real-input hold first
    s01 = ctx.layout.contract(DATASET, "manifest")
    bound = data["source_s01_manifest_sha256"]
    if not is_sha256(bound) or not s01.is_file() or bound != sha256_file(s01):
        raise ContractError(f"{source} does not bind this run's S01 manifest (source_s01_manifest_sha256)")
    order = manifest_heads(ctx)
    if data["head_order"] != order:
        raise ContractError(f"{source} head_definitions {data['head_order']} differ from the contract head_order {order}")
    for key in S01_BINDINGS:
        if man.get(key) != data[key]:
            raise ContractError(f"{source}: {key} differs from the S01 manifest it binds")
    candidate = man.get("head_definitions")
    if candidate is not None and (not isinstance(candidate, list) or len(candidate) != len(records) or any(
            not isinstance(c, Mapping) or any(c[k] != r.get(k) for k in CORE_FIELDS if k in c)
            for c, r in zip(candidate, records, strict=False))):
        raise ContractError(f"{source} does not preserve the S01 head ids, kinds, source categories and counts")
    return {r["id"]: {**r, "source": source} for r in records}


def frozen_head_order(ctx) -> list[str]:
    """The verified frozen head order (:func:`head_definitions`): the order stream 2's fits must have trained."""

    return list(head_definitions(ctx))


def core_finding_assertions(reg) -> list[str]:
    """The canonical expansion of the registry symbol ``core_finding_assertions`` (request 1521 item 2): the block-A
    assertions the registry marks tautological for the core head (``tautology_for``). They must be exactly the
    ``configs/v4/rules.yaml`` tautology exclusions of ``Y_pcgr_core``, which stay the sole core-exclusion authority."""

    from cxr_audit.config import load_v4

    names = sorted(f.name for f in reg.features if f.block == "A" and CORE_HEAD in f.tautology_for)
    rules = sorted(load_v4("rules")["tautology_exclusions"].get(CORE_HEAD) or ())
    if not names or names != rules:
        raise ContractError(f"{CORE_FINDINGS}: the registry's core finding assertions {names} differ from the "
                            f"configs/v4/rules.yaml tautology exclusions of {CORE_HEAD} {rules}")
    return names


def location_dependencies(reg, name: str, core: Sequence[str]) -> set[str]:
    """The finding assertions a block-B location feature depends on, with every dependency expanded (request 1521
    item 2): ``core_finding_assertions`` to ``core``, the source requirements :data:`SOURCE_SYMBOLS` to nothing, a
    block-A assertion to itself and a block-B feature to its own dependencies. Any other symbol is refused, so a
    symbolic dependency never silently yields an empty exclusion list."""

    out: set[str] = set()
    todo, seen = list(reg[name].dependencies), {name}
    while todo:
        dep = todo.pop()
        if dep in seen:
            continue
        seen.add(dep)
        if dep == CORE_FINDINGS:
            out |= set(core)
        elif dep in SOURCE_SYMBOLS:
            continue
        elif dep in reg.names and reg[dep].block == "A":
            out.add(dep)
        elif dep in reg.names and reg[dep].block == "B":
            todo += list(reg[dep].dependencies)
        else:
            raise ContractError(f"registry location feature {name}: dependency {dep!r} has no canonical expansion")
    return out


def source_category_labels(ctx, head: str, category: str) -> tuple[str, list[str]]:
    """(source, labels): the exact source finding labels of one D14 stratification category (request 1521 item 1).

    The S01 categories (the PadChest-GR ``label_group``) are not registry finding tokens, so this relationship is never
    derived from category names, case folding or co-occurring findings. Stream 1 has not published its hash-bound S01
    relationship, so a real run refuses (``PENDING_SOURCE_CATEGORY_MAPPING``); a synthetic run reads the one its
    verified fixture marker declares."""

    from cxr_audit.stageio.synthetic import CATEGORY_LABELS_KEY, MARKER

    if not ctx.synthetic:
        raise ContractError(f"auxiliary head {head}: PENDING_SOURCE_CATEGORY_MAPPING: stream 1 has not published the "
                            f"hash-bound relationship between S01 category {category!r} and its source finding labels; "
                            "none is derived from registry tokens or category names")
    marker = read_json(ctx.root / MARKER)
    table = marker.get(CATEGORY_LABELS_KEY) if isinstance(marker, Mapping) else None
    labels = table.get(category) if isinstance(table, Mapping) else None
    if not (isinstance(labels, list) and labels and all(isinstance(x, str) and x for x in labels)
            and len(set(labels)) == len(labels)):
        raise ContractError(f"auxiliary head {head}: {MARKER} lists no source finding labels for category {category!r}")
    return f"{MARKER} ({CATEGORY_LABELS_KEY})", list(labels)


def category_mapping(reg, labels: Sequence[str]) -> dict[str, Any]:
    """The D38 mapping of one D14 category from its exact source finding labels (:func:`source_category_labels`) and
    the registry (Codex review of 435d1c6, finding 3; request 1521): the block-A assertions whose ``pcgr_tokens`` hold
    one of the labels (exact strings), the labels no block-A assertion carries (an incomplete mapping, refused by
    :func:`head_exclusions`), the block-B location features whose expanded dependencies (:func:`location_dependencies`)
    meet those assertions, and whether it is a device or tube category (an assertion ``support_devices_any`` depends
    on)."""

    core = core_finding_assertions(reg)
    wanted = set(labels)
    assertions = sorted(f.name for f in reg.features if f.block == "A" and wanted & set(f.pcgr_tokens))
    carried = {t for f in reg.features if f.block == "A" for t in f.pcgr_tokens}
    locations = sorted(f.name for f in reg.features
                       if f.block == "B" and location_dependencies(reg, f.name, core) & set(assertions))
    devices = set(reg["support_devices_any"].dependencies) if "support_devices_any" in reg.names else set()
    return {"assertions": assertions, "location_features": locations, "device_category": bool(set(assertions) & devices),
            "unmapped_labels": sorted(wanted - carried), "core_finding_assertions": core}


def head_exclusions(ctx, head: str) -> tuple[list[str], dict[str, Any]]:
    """(excluded antecedent names, exclusion audit) of one head (D38, §11.1); refuses an unmapped auxiliary head."""

    from cxr_audit.config import load_v4

    defs = head_definitions(ctx)
    if head not in defs:
        raise ContractError(f"{head} is not a frozen D14 head")
    d, reg = defs[head], ctx.registry
    audit: dict[str, Any] = {"head": head, "kind": d["kind"], "source": d["source"],
                             "source_category": d.get("source_category")}
    if d["kind"] == "core":
        listed = list(load_v4("rules")["tautology_exclusions"].get(head) or ())
        if not listed:
            raise ContractError(f"configs/v4/rules.yaml lists no tautology exclusions for {head}")
        excluded = set(listed)
        audit.update({"reference_feature": d.get("reference_feature"), "rules_yaml": listed})
    else:
        ex = d.get("antecedent_exclusions")
        if not isinstance(ex, Mapping) or not ex.get("assertions") or not isinstance(ex.get("location_features"), list):
            raise ContractError(f"auxiliary head {head} (category {d.get('source_category')!r}) has no D38 exclusion "
                                f"mapping in {d['source']}: its assertions and location tokens must be listed")
        assertions, locations = [str(n) for n in ex["assertions"]], [str(n) for n in ex["location_features"]]
        unknown = sorted(n for n in {*assertions, *locations} if n not in reg.names)
        if unknown or any(reg[n].block != "A" for n in assertions):
            raise ContractError(f"auxiliary head {head}: {unknown or assertions} are not registry finding assertions")
        mapping_source, labels = source_category_labels(ctx, head, d["source_category"])
        derived = category_mapping(reg, labels)
        if derived["unmapped_labels"] or not derived["assertions"]:
            raise ContractError(f"auxiliary head {head}: UNSUPPORTED_CATEGORY_MAPPING: the source finding labels "
                                f"{derived['unmapped_labels'] or labels} of category {d['source_category']!r} carry no "
                                "registry finding assertion (exact pcgr_tokens), so its exclusions would be incomplete")
        if sorted(set(assertions)) != derived["assertions"] or sorted(set(locations)) != derived["location_features"]:
            raise ContractError(f"auxiliary head {head}: the exclusion mapping in {d['source']} (assertions "
                                f"{sorted(set(assertions))}, location features {sorted(set(locations))}) differs from "
                                f"the registry mapping of category {d['source_category']!r} (assertions "
                                f"{derived['assertions']}, location features {derived['location_features']})")
        device = derived["device_category"]
        excluded = {*assertions, *locations, *(("support_devices_any",) if device else ())}
        audit.update({"assertions": derived["assertions"], "location_features": derived["location_features"],
                      "device_category": device, "source_category_labels": labels,
                      "category_labels_source": mapping_source,
                      "core_finding_assertions": derived["core_finding_assertions"],
                      "category_mapping": "source category labels to registry pcgr_tokens; location features by the "
                                          "canonical dependency expansion"})
    tautology = sorted(f.name for f in reg.features if head in f.tautology_for)
    excluded |= set(tautology)
    audit.update({"registry_tautology_for": tautology, "excluded": sorted(excluded)})
    return sorted(excluded), audit


def antecedent_features(ctx, eligible: Sequence[str], head: str) -> list[Any]:
    """Eligible targets that may act as antecedents (blocks A-C, ``candidate*`` rule roles, no D38 exclusion)."""

    banned = set(head_exclusions(ctx, head)[0])
    out = []
    for name in eligible:
        f = ctx.registry[name]
        if f.block in ANTECEDENT_BLOCKS and f.rule_role.startswith("candidate") and name not in banned:
            out.append(f)
    return out


def discovery_constants(rules_cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The R27 discovery constants, read from ``configs/v4/rules.yaml`` (A7-CFG-20261022-K11): the candidate limit
    per class (SPECIFICATION.md §11.5), the consequent-class support in training anchors and the per-object
    disagreement limit (§11.2). A missing or malformed key is refused (``ContractError``), never replaced by a module
    value; the key and the source are recorded with each value. The counts must be positive integers and the limit a
    finite proportion in [0, 1]."""

    out = {}
    for name, (block, key) in R27_KEYS.items():
        section = rules_cfg.get(block) if isinstance(rules_cfg, Mapping) else None
        if not isinstance(section, Mapping) or key not in section:
            raise ContractError(f"{R27_SOURCE}: the R27 key {block}.{key} is missing")
        value = section[key]
        number = isinstance(value, int | float) and not isinstance(value, bool)
        if name == "max_disagreement":
            valid = number and bool(np.isfinite(value)) and 0 <= value <= 1
        else:
            valid = number and isinstance(value, int) and value >= 1
        if not valid:
            kind = "a finite proportion in [0, 1]" if name == "max_disagreement" else "a positive integer"
            raise ContractError(f"{R27_SOURCE}: the R27 key {block}.{key} must be {kind}, not {value!r}")
        out[name] = {"value": value, "key": f"{block}.{key}", "source": R27_SOURCE}
    return out


def chain_settings(rules_cfg: Mapping[str, Any], head: str, exclusions: Sequence[str],
                   constants: Mapping[str, Any]):
    """The S14 chain settings of one head (policy, D38 exclusions, R27 constants, the frozen bootstrap seed)."""

    from cxr_audit.semtra.discovery import ChainSettings
    from cxr_audit.semtra.production_rules import RulePolicy

    return ChainSettings(policy=RulePolicy.from_config(rules_cfg), head=head, exclusions=tuple(exclusions),
                         max_per_class=int(constants["max_per_class"]["value"]),
                         min_class_support=int(constants["min_class_support"]["value"]),
                         max_disagreement=float(constants["max_disagreement"]["value"]), seed=BOOTSTRAP_SEED)


def discovery_metadata(ctx, cell: str, seed: int) -> dict[str, Any]:
    """The metadata a primary rulebook carries (its substrate and consequent)."""

    return {"cell": cell, "seed": seed, "substrate": "crossfitted_out_of_fold_train_anchors", "consequent": "d_model",
            "synthetic": ctx.synthetic}


COMPANION_KINDS = {"label": ("companion_label",),
                   "measured_b_oracle": ("measured_b_oracle_d_model", "measured_b_oracle_label")}
COMPANION_SPEC = {                           # rulebook directory -> (consequent, antecedent substrate)
    "companion_label": ("label", "reconstructed"),
    "measured_b_oracle_d_model": ("d_model", "measured"),
    "measured_b_oracle_label": ("label", "measured"),
}


def companions_in_scope(cell: str, seed: int, head: str) -> list[str]:
    """``configs/v4/rules.yaml`` ``scope.companions`` (D13, D38): the label-companion rulebook and the two measured-B
    oracle lists (consequents ``d_model`` and the label) of the primary cell's core head at seed 17."""

    from cxr_audit.config import load_v4

    comp = load_v4("rules")["scope"]["companions"]
    if cell != comp["cell"] or head != comp["head"] or seed != PRIMARY_SEED:
        return []
    return [kind for name in comp["rulebooks"] for kind in COMPANION_KINDS[name]]


def rulebook_dirs(ctx, cell: str, seed: int, head: str, kind: str | None = None):
    """(rules, granules) directories of the primary rulebook of a head, or of one of its companions (``kind``)."""

    rdir, gdir = ctx.layout.rules(cell, seed, head), ctx.layout.granules(cell, seed, head)
    return (rdir, gdir) if kind is None else (rdir / kind, gdir / kind)


def measured_frame(B, names: Sequence[str]):
    """Measured B of ``names`` with ``NaN`` where the reference is not observed (the oracle's antecedent values)."""

    import pandas as pd

    if not names:
        return pd.DataFrame(index=range(len(B.sample_ids)))
    sel = B.select(list(names))
    values = np.where(sel.M, sel.values, np.nan)
    return pd.DataFrame({n: values[:, j] for j, n in enumerate(names)})


def label_target(ctx, partitions: Sequence[str], ids: Sequence[str], head: str) -> tuple[np.ndarray, np.ndarray]:
    """``Y[head]`` on ``ids`` (``-1`` where masked) and its observed mask."""

    Y = read_y_table(ctx.layout, DATASET, list(partitions), allow_synthetic=ctx.synthetic).rows(list(ids))
    seen = Y.states[:, Y.heads.index(head)] == "OBSERVED"
    return np.where(seen, Y.head(head), -1).astype(int), seen


def label_target_with_receipt(ctx, partitions: Sequence[str], ids: Sequence[str],
                              head: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """S16's label port: :func:`label_target`'s ``(target, seen)`` from one Y read, plus the identity of the labels
    used; refused unless that read carries the reader's typed Y receipt envelope for exactly ``partitions``, the
    layout's Y paths, its head order and the rows ``ids`` (:func:`~cxr_audit.stageio.contract.check_receipts`).
    ``n_observed``/``observed_ids_sha256`` cover every selected row whose label is OBSERVED, with no anchor mask: the
    certification population (anchors and observed labels) is the caller's. :func:`label_target` itself is unchanged
    and requires no receipt."""

    from cxr_audit.provenance.hashing import hash_ids
    from cxr_audit.stageio.contract import check_receipts, selection_identity

    Y = read_y_table(ctx.layout, DATASET, list(partitions), allow_synthetic=ctx.synthetic).rows(list(ids))
    check_receipts(Y, source="Y", layout=ctx.layout, dataset=DATASET, selected_ids=list(ids), partitions=partitions)
    seen = Y.states[:, Y.heads.index(head)] == "OBSERVED"
    observed = [s for s, o in zip(Y.sample_ids, seen, strict=True) if o]
    return np.where(seen, Y.head(head), -1).astype(int), seen, {
        **selection_identity(Y), "head": head, "head_order": list(Y.heads), "n_observed": len(observed),
        "observed_ids_sha256": hash_ids(observed)}


def mapper_frames(ctx, cell: str, seed: int, ids: Sequence[str]):
    """(full-train mapper, five fold mappers) of S12 on ``ids``, the §11.4 per-object stability inputs."""

    from cxr_audit.stageio.freeze import MAPPER_COHORTS

    frames = []
    for cohort in MAPPER_COHORTS:
        path = ctx.layout.reconstructed(cell, seed, cohort)
        if not path.exists():
            raise ContractError(f"{cohort}: S12 has not written the §11.4 transition-mapper reconstructions")
        frame = read_frame(path)
        if frame["sample_id"].tolist() != list(ids):
            raise ContractError(f"{cohort}: rows differ from the out-of-fold ledger")
        frames.append(frame)
    return frames[0], frames[1:]


def _attributes(feats, oof, B, measured: bool = False, mappers=None, decoders=None) -> list[Any]:
    from cxr_audit.semtra.discovery import Attribute

    out = []
    for j, f in enumerate(feats):
        ref, obs = B.values[:, j], B.M[:, j]
        x = np.where(obs, ref, np.nan) if measured else oof[f.name].to_numpy(dtype=np.float64)
        full, folds = mappers if mappers is not None and not measured else (None, None)
        out.append(Attribute(f.name, f.kind, f.display_name, f.display_unit, x, ref, obs,
                             None if full is None else full[f.name].to_numpy(dtype=np.float64),
                             None if folds is None else np.column_stack([m[f.name].to_numpy(dtype=np.float64)
                                                                         for m in folds]),
                             None if measured or decoders is None else decoders[f.name]))
    return out


def require_calibrated(ctx, feats, decoders: Mapping[str, Mapping[str, Any]]) -> None:
    """A real S14 refuses while an eligible Boolean attribute's §9.5 calibrator is held
    (:func:`cxr_audit.transition.decoders.calibrator_held`), each named with its own reason: separation
    (``PENDING_CALIBRATOR_SEPARATION``, not decided), a degenerate fit (``NE``) or an unknown status. A calibrator with
    slope zero is not a hold (PI decision A7-SCI-20261022-K38, DQ2): the attribute stays in the S14 inventory
    (``attributes_considered`` and its cut-point record) with no reconstructed-Boolean states and the typed reason
    ``CALIBRATOR_SLOPE_ZERO``. K38 also makes it ``NE`` in its families: :func:`cxr_audit.transition.decoders.family_ne`
    supplies those member fields, but no producer applies it yet (the held family producers and the S19 expected scope
    must). A synthetic run records every held attribute as not usable instead. Passing this guard is not real
    readiness: the real-input hold and :func:`require_calibrator_config` still stop a real S14."""

    from cxr_audit.transition.decoders import CALIBRATOR_STATUSES, calibrator_held

    if ctx.synthetic:
        return
    held = {}
    for f in feats:
        spec = decoders[f.name]
        status = spec.get("calibrator_status")
        if spec["rule"] == "logistic" and calibrator_held(status):
            held[f.name] = status if status in CALIBRATOR_STATUSES else f"unknown calibrator status {status!r}"
    if held:
        raise ContractError(f"Boolean calibrators held, S14 refused: {held} (a slope-zero calibrator is not a hold, "
                            "K38)")


def require_calibrator_config(ctx) -> None:
    """Codex review of ec6e489, C1: S12 fits each Boolean calibrator on the out-of-fold scores of the train anchors
    (§9.5, D37), and the legacy ``bool_calibrator.fit_on`` of ``configs/transition.yaml`` awaits a dated reviewed
    amendment and config increment (no code fallback reinterprets or overrides the key). A real S12 and every real S14
    mode are held unconditionally (``PENDING_BOOL_CALIBRATOR_FIT_ON``), naming the key and its current value, until a
    reviewed code change binds this check to the amended key; no value of the key lifts the hold by itself. A
    synthetic run is unaffected."""

    from cxr_audit.config import load_yaml, repo_root

    if ctx.synthetic:
        return
    cfg = load_yaml(repo_root() / CALIBRATOR_CONFIG)
    section = cfg.get(CALIBRATOR_FIT_ON[0]) if isinstance(cfg, Mapping) else None
    value = section.get(CALIBRATOR_FIT_ON[1]) if isinstance(section, Mapping) else None
    raise ContractError(f"{CALIBRATOR_CONFIG_HOLD}: {CALIBRATOR_CONFIG} {'.'.join(CALIBRATOR_FIT_ON)} (currently "
                        f"{value!r}) awaits a dated reviewed amendment and a reviewed code change; S12 fits the "
                        "Boolean calibrators on the out-of-fold scores of the train anchors (D37); real runs held")


def _discover_and_write(ctx, cell: str, seed: int, head: str, kind: str | None, attrs, *, anchors: np.ndarray,
                        folds: np.ndarray, d: np.ndarray, settings, meta: Mapping[str, Any],
                        constants: Mapping[str, Any], baselines_cfg: Mapping[str, Any] | None,
                        inputs: Mapping[str, str], ids: Sequence[str],
                        exclusion_audit: Mapping[str, Any], producer: Mapping[str, Any]) -> dict[str, Any]:
    """One rulebook: the chain on the discovery anchors, its cross-validated certification (§11.7) and, for a primary
    rulebook, the CART, 1R and majority baselines on the same predicates (§11.11). ``discovery.json`` is written last
    and records the hashes of the rulebook files and of its ``inputs`` (thresholds, S12 and S13 receipts) and the
    ``producer`` read history of its head's out-of-fold decisions (R2, ``freeze.producer_record``)."""

    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.semtra.baselines import fit_baselines
    from cxr_audit.semtra.discovery import cross_validate, discover
    from cxr_audit.semtra.production_rules import render_json, render_markdown
    from cxr_audit.stageio.freeze import OBJECT_STABILITY, discovery_artifacts

    disc = discover(attrs, rows=np.ones(anchors.size, dtype=bool), anchors=anchors, folds=folds, d=d,
                    settings=settings, metadata=meta)
    cv = cross_validate(attrs, anchors=anchors, folds=folds, d=d, settings=settings, final=disc.rulebook,
                        metadata=meta)
    rdir, gdir = rulebook_dirs(ctx, cell, seed, head, kind)
    rdir.mkdir(parents=True, exist_ok=True)
    rb, d_anchor = disc.rulebook, np.asarray(d)[anchors].astype(int)
    (rdir / "rulebook.json").write_text(render_json(rb), encoding="utf-8", newline="\n")
    (rdir / "rulebook.md").write_text(render_markdown(rb), encoding="utf-8", newline="\n")
    write_json(rdir / "candidate_pool.json", disc.pool.to_dict())
    write_json(gdir / "cut_points.json", {"cell": cell, "seed": seed, "head": head, "rulebook": kind or "primary",
                                          "attributes": disc.cut_points, "usable": sorted(disc.usable)})
    write_frame(gdir / OBJECT_STABILITY, list(ids),
                {n: np.asarray(v, dtype=bool).tolist() for n, v in sorted(disc.unstable.items())},
                {"class": "restricted", "cell": cell, "seed": seed, "head": head, "rulebook": kind or "primary",
                 "flag": "UNSTABLE_ESTIMATE", "rows": "train"})
    summary = {"rules": len(rb.rules), "candidates": len(disc.pool.rules), "attributes": sorted(disc.usable),
               "cross_validated": cv["status"]}
    if baselines_cfg is not None:
        fitted = fit_baselines(disc.data, d_anchor, disc.attributes, config=baselines_cfg, policy=settings.policy)
        write_json(rdir / "baselines.json", {"cell": cell, "seed": seed, "head": head, "substrate": meta["substrate"],
                                             "consequent": meta["consequent"],
                                             "baselines": {n: b.to_dict() for n, b in fitted.items()}})
        summary["baselines"] = {n: b.status for n, b in fitted.items()}
    written = discovery_artifacts(rdir, gdir, kind)
    write_json(rdir / "discovery.json", {
        "rulebook": kind or "primary", "consequent": meta["consequent"], "substrate": meta["substrate"],
        "n_discovery_anchors": int(anchors.sum()), "positive_decisions": int(d_anchor.sum()),
        "attributes_considered": [a.name for a in attrs], "attributes_usable": sorted(disc.usable),
        "n_candidates": len(disc.pool.rules), "class_ineligible": list(disc.pool.class_ineligible),
        "n_rules": len(rb.rules), "constants": constants, "cross_validated_certification": cv,
        "exclusion_audit": {**exclusion_audit, "eligible_targets_removed": sorted(
            set(exclusion_audit["excluded"]) & set(exclusion_audit.get("eligible_targets") or ()))},
        "object_stability": {n: r["object_stability"] for n, r in disc.cut_points.items() if "object_stability" in r},
        "artifacts": {p.relative_to(ctx.root).as_posix(): sha256_file(p) for p in written}, "inputs": dict(inputs),
        "producer_receipts": dict(producer)})
    return summary


def rule_discovery_stage(**options: Any) -> dict[str, Any]:
    """S14: thresholds, WEDD on the out-of-fold anchors, the candidate ladder and the ordered rulebook per head, with
    its cross-validated certification and baselines, and the companion rulebooks of the primary cell's core head."""

    modes = [m for m in ("freeze", "seed_stability", "refit_bootstrap", "freeze_nonrule") if options.get(m)]
    if len(modes) > 1 and "freeze_nonrule" not in modes:   # main's diagnostic for the old modes (Codex INC-1 finding 3)
        raise ContractError(f"rule-discovery runs one of --freeze, --seed-stability, --refit-bootstrap, not {modes}")
    if len(modes) > 1:
        raise ContractError(f"rule-discovery runs one of --freeze, --seed-stability, --refit-bootstrap, "
                            f"--freeze-nonrule, not {modes}")
    if not modes:
        require(options, "cell", "seed")
    elif options.get("seed_stability"):
        require(options, "cell")
    ctx = context(options)              # the run root, its mode and the mode of every freeze marker
    require_calibrator_config(ctx)      # C1: every real mode is held before it reads or writes
    if options.get("freeze_nonrule"):   # outcome (ii): the non-rule pre-freeze record (schema R13, O5)
        from cxr_audit.stageio.freeze import freeze_nonrule

        return freeze_nonrule(ctx, options)
    if options.get("freeze"):           # each mode then applies its own refuse_after
        from cxr_audit.stageio.freeze import freeze_rules as freeze

        return freeze(ctx)
    if options.get("seed_stability"):
        from cxr_audit.stageio.stability import seed_stability

        return seed_stability(ctx, options["cell"])
    if options.get("refit_bootstrap"):
        from cxr_audit.stageio.stability import refit_bootstrap

        return refit_bootstrap(ctx, workers=int(options.get("workers") or 1))
    import dataclasses

    from cxr_audit.config import load_v4
    from cxr_audit.provenance.gating import FROZEN_RULES
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio.freeze import (
        producer_label_record,
        producer_record,
        receipts_of,
        refuse_after,
    )

    refuse_after(ctx, FROZEN_RULES, "S14")
    cell, seed = options["cell"], int(options["seed"])
    rules_cfg = load_v4("rules")
    constants = discovery_constants(rules_cfg)
    heads = heads_in_scope(cell, seed, manifest_heads(ctx))
    threshold_reads: list[dict[str, Any]] = []
    label_reads: list[dict[str, Any]] = []
    thresholds = _thresholds(ctx, cell, seed, heads, receipts=threshold_reads, label_receipts=label_reads)
    write_json(ctx.layout.thresholds(cell, seed), {"cell": cell, "seed": seed, "split": "validation_select",
                                                    "rule": "temperature_log_loss_then_max_f1_ties_larger",
                                                    "fits": thresholds,
                                                    "producer_receipts": producer_record("thresholds",
                                                                                         threshold_reads),
                                                    "label_receipts": producer_label_record(label_reads)})
    inputs = {p.relative_to(ctx.root).as_posix(): sha256_file(p) for p in receipts_of(ctx, cell, seed)}
    gate = read_json(_gate_path(ctx, cell, seed))
    oof = read_frame(ctx.layout.reconstructed(cell, seed, "train_oof"))
    ids = oof["sample_id"].tolist()
    alloc = read_allocations(ctx.layout, allow_synthetic=ctx.synthetic).rows(ids)
    anchors = alloc.anchor.astype(bool)
    mappers = mapper_frames(ctx, cell, seed, ids)
    decoders = receipt_decoders(ctx, cell, seed)
    out = {}
    for head in heads:
        decision_reads: list[dict[str, Any]] = []
        d = oof_decisions(ctx, cell, seed, ids, alloc.outer_fold, head, thresholds, receipts=decision_reads)
        producer = producer_record("out_of_fold_decisions", decision_reads)
        excl, audit = head_exclusions(ctx, head)
        audit = {**audit, "eligible_targets": list(gate["eligible_ranked"])}
        feats = antecedent_features(ctx, gate["eligible_ranked"], head)
        require_calibrated(ctx, feats, decoders)
        B = read_b_table(ctx.layout, DATASET, ["train"], allow_synthetic=ctx.synthetic, registry=ctx.registry)
        B = B.select([f.name for f in feats]).rows(ids) if feats else None
        settings = chain_settings(rules_cfg, head, excl, constants)
        meta = discovery_metadata(ctx, cell, seed)
        out[head] = _discover_and_write(ctx, cell, seed, head, None,
                                        _attributes(feats, oof, B, mappers=mappers, decoders=decoders),
                                        anchors=anchors, folds=alloc.outer_fold, d=d, settings=settings, meta=meta,
                                        constants=constants, baselines_cfg=rules_cfg["baselines"], inputs=inputs,
                                        ids=ids, exclusion_audit=audit, producer=producer)
        for kind in companions_in_scope(cell, seed, head):
            consequent, substrate = COMPANION_SPEC[kind]
            if consequent == "d_model":
                target, keep = d, anchors
            else:                                # rows with a masked label are excluded (§11.1)
                target, seen = label_target(ctx, ["train"], ids, head)
                keep = anchors & seen
            measured = substrate == "measured"
            out[f"{head}/{kind}"] = _discover_and_write(
                ctx, cell, seed, head, kind,
                _attributes(feats, oof, B, measured=measured, mappers=mappers, decoders=decoders),
                anchors=keep,
                folds=alloc.outer_fold, d=target,
                settings=dataclasses.replace(settings, measured=measured,
                                             consequent_kind="oracle" if measured else "label"),
                meta={**meta, "rulebook": kind, "consequent": head if consequent == "label" else "d_model",
                      "substrate": "measured_B_train_anchors" if measured else meta["substrate"]},
                constants=constants, baselines_cfg=None, inputs=inputs, ids=ids, exclusion_audit=audit,
                producer=producer)
    return {"stage": "S14", "cell": cell, "seed": seed, "heads": out}


def full_bundle(ctx, cell: str, head: str, seed: int = PRIMARY_SEED, kind: str | None = None) -> dict[str, Any]:
    """The frozen seed-17 bundle of one cell and head: transition, thresholds, cut-points and discovery rulebook (of
    the primary rulebook, or of the companion ``kind``), each verified against ``FROZEN_RULES.json``; ``inputs``
    holds their frozen hashes. ``threshold_history`` is the latent producer read history recorded in the same parse of
    that verified ``thresholds.json`` (``None`` when it records none), for S16's calibration binding
    (``evaluation._bound_calibration``)."""

    from cxr_audit.provenance.gating import FROZEN_RULES
    from cxr_audit.semtra.routes import rulebook_from_dict
    from cxr_audit.stageio.freeze import bound_sha

    rdir, gdir = rulebook_dirs(ctx, cell, seed, head, kind)
    paths = {"transition": ctx.layout.transition(cell, seed, "full"), "thresholds": ctx.layout.thresholds(cell, seed),
             "cut_points": gdir / "cut_points.json", "rulebook": rdir / "rulebook.json"}
    inputs = {p.relative_to(ctx.root).as_posix(): bound_sha(ctx, p, FROZEN_RULES) for p in paths.values()}
    cut_points = {n: r for n, r in read_json(paths["cut_points"])["attributes"].items() if r["predicates"]}
    check_decoders(cut_points)
    transition = load_transition(paths["transition"])            # parse order unchanged: transition, then thresholds
    th = read_json(paths["thresholds"])
    return {"transition": transition, "thresholds": th["fits"]["full"][head],
            "cut_points": cut_points, "rulebook": rulebook_from_dict(read_json(paths["rulebook"])), "inputs": inputs,
            "threshold_history": th.get("producer_receipts")}


def check_decoders(cut_points: Mapping[str, Mapping[str, Any]]) -> None:
    """Every usable attribute record carries a complete §9.5 decoder spec (decision frames decode with it)."""

    from cxr_audit.transition.decoders import check_spec

    for name, rec in cut_points.items():
        if not isinstance(rec.get("decoder"), Mapping):
            raise ContractError(f"{name}: the cut-point record has no §9.5 decoder; rerun S14")
        try:
            check_spec(rec["decoder"])
        except ValueError as exc:
            raise ContractError(f"{name}: {exc}") from None
