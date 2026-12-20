"""S06 ``lr-select`` (ADR-0004 decision 6; SPECIFICATION.md §8.1.4): per cell, learning rate from {3e-5, 1e-4, 3e-4}
by the early-stopped ``validation_select`` core-head AP of seed 17 trained on the full train split (ties toward the
smaller rate); then fixed for every other seed and fold of that cell. The four runs at the selected rates are the
seed-17 full-train encoders. Reading ``validation_select`` outcomes requires ``PROTOCOL_TAG.json``
(``cxr_audit.provenance.gating``), which :func:`cxr_audit.train.finetune.run_fit_spec` checks inside every fit.

:func:`build_lr_select_wave` plans wave W1 (12 specs on the Modal L40S); :func:`select_learning_rates` applies the
selection rule to the completed fit records and returns the record that S07 and S08 plan from. Before selecting, it
checks the scientific provenance of every record (review 2325 finding 2): exactly the planned grid, seed 17 on the
full train split, one run, one code state, identical inputs, recipe, heads and configuration, the planned spec and
fit ids, a trained selected epoch with its weights hashes, and a finite AP in [0, 1]. Agreement across the grid is
not enough (review 1103 finding 2): every record's *executed* input hashes must equal the ones its spec planned, its
executed sources must be the clean planning commit's sources (``git.code_sha256`` equals ``spec.code.source_sha256``)
on the pinned GPU in FP32, and its row and partition metrics must describe a full-train fit that saw every train row
each epoch. The selection document keeps the SHA-256 of every consumed record, each backbone's initialisation and
its own SHA-256, which every factorial S07/S08 spec binds (``lr_selection_sha256``) after
:func:`cxr_audit.train.fit_spec.bind_selection` matches it to the consuming plan.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from cxr_audit.config import repo_root
from cxr_audit.provenance.hashing import is_sha256, sha256_json
from cxr_audit.provenance.status import utc_now, write_json_atomic
from cxr_audit.train.fit_spec import (
    DATA_INPUTS,
    SELECTION_SCHEMA,
    PlanContext,
    SpecError,
    configs,
    default_wave_path,
    filter_specs,
    lr_fit_id,
    require_count,
    safe_id,
    selection_digest,
    validate_spec_item,
    write_wave,
)

SELECTION_RULE = {
    "criterion": "validation_select_core_head_average_precision",
    "statistic": "best epoch of the early-stopped fit (patience 8, min_delta 1e-4)",
    "scope": "per_cell",
    "seed": 17,
    "train_rows": "full_padchest_gr_train",
    "ties": "smaller_learning_rate",
    "then": "fixed_for_every_other_seed_and_fold_of_the_cell",
    "selected_runs_are": "the seed-17 full-train encoders",
    "reference_cell": "rn50_gap_v3ref keeps the fixed 1e-4 (no selection; decision 22)",
}
# What every fit of the grid must share: one run of one code state on identical inputs, recipe and heads.
SHARED_SPEC_KEYS = ("run_id", "platform", "expected_gpu", "seed", "fold", "pretrain_seed", "heads",
                    "heads_frozen_sha256", "fold_manifest_sha256", "inputs", "partitions", "recipe", "config_hashes",
                    "code", "lr_selection_sha256")
SHARED_INPUTS = ("canvas_manifest", "canvas_shards", "train_rows", "validation_select_rows",
                 "validation_select_labels", "protocol_tag", "fold_manifest", "heads_frozen")
SHARED_METRICS = ("n_train_rows", "n_train_table_rows", "excluded_fold", "n_excluded_fold_rows",
                  "n_validation_select_rows", "train_rows_sha256", "validation_select_rows_sha256", "partitions_read")


def build_lr_select_wave(*, run_id: str, inputs: Any, cells: Iterable[str] | None = None,
                         rates: Iterable[float] | None = None, wave_id: str | None = None,
                         **context: Any) -> dict[str, Any]:
    """W1: the four factorial cells x the learning-rate grid, seed 17, full train split: 12 specs."""

    from cxr_audit.models.factory import CELL_IDS

    ctx = PlanContext(inputs, **context)
    grid = [float(v) for v in ctx.finetune["lr_selection"]["grid"]]
    seed = int(ctx.finetune["lr_selection"]["seed"])
    specs = [ctx.spec(run_id=run_id, stage="S06", role="lr_select", platform="modal", cell=c, seed=seed, fold=None,
                      learning_rate=lr, pretrain_seed=17, fit_id=lr_fit_id("S06", c, seed, lr))
             for c in CELL_IDS for lr in grid]
    counts = ctx.study["counts"]
    require_count("S06 W1", len(specs), int(counts["lr_selection_runs_extra"]) + int(counts["cells"]))
    specs = filter_specs(specs, cells=cells, rates=rates)
    return ctx.wave(stage="S06", label="W1", run_id=run_id, platform="modal", specs=specs, wave_id=wave_id,
                    extra={"selection_rule": SELECTION_RULE})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SpecError(message)


def _finite_ap(value: Any) -> bool:
    return isinstance(value, float) and math.isfinite(value) and 0.0 <= value <= 1.0


def _positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _check_executed(fit: Any, record: Mapping[str, Any], spec: Mapping[str, Any], inputs: Mapping[str, Any],
                    metrics: Mapping[str, Any], history: list[Any]) -> None:
    """The record ran what its spec planned (review 1103 finding 2), not merely what the other records ran."""

    planned = {**{k: spec["inputs"][k]["sha256"] for k in DATA_INPUTS}, "fold_manifest": spec["fold_manifest_sha256"],
               "heads_frozen": spec["heads_frozen_sha256"]}
    drift = sorted(k for k, v in planned.items() if inputs.get(k) != v)
    _require(not drift, f"{fit}: the executed {', '.join(drift)} hash differs from the one its spec planned")
    _require(is_sha256(inputs.get("canvas_shards")), f"{fit}: the executed canvas-shard hash is missing")
    git, code = record.get("git"), spec["code"]
    _require(isinstance(git, Mapping) and isinstance(git.get("commit"), str)
             and bool(re.fullmatch(r"[0-9a-f]{40}", git["commit"])) and git.get("commit") == code.get("commit")
             and git.get("dirty") is False and code.get("dirty") is False and git.get("branch") == code.get("branch"),
             f"{fit}: the record does not name the clean, known commit its spec was planned at")
    _require(is_sha256(git.get("code_sha256")) and git["code_sha256"] == code.get("source_sha256"),
             f"{fit}: the executed cxr_audit sources differ from the ones the wave was planned with")
    env = record.get("numeric_environment")
    _require(isinstance(env, Mapping) and env.get("gpu_name") == spec["expected_gpu"] and env.get("precision") == "fp32"
             and env.get("autocast") is False, f"{fit}: the record did not run in FP32 on {spec['expected_gpu']}")
    n_train = metrics.get("n_train_rows")
    _require(metrics.get("partitions_read") == ["train", "validation_select"]
             and _positive_int(n_train) and metrics.get("n_train_table_rows") == n_train
             and _positive_int(metrics.get("n_validation_select_rows"))
             and is_sha256(metrics.get("train_rows_sha256")) and is_sha256(metrics.get("validation_select_rows_sha256")),
             f"{fit}: the row and partition metrics do not describe a full-train fit on train and validation_select")
    _require(all(isinstance(h, Mapping) and h.get("train_images") == n_train
                 and _positive_int(h.get("validation_select_core_n")) for h in history),
             f"{fit}: an epoch did not train on every train row or scored no validation_select core label")


def _check_record(record: Mapping[str, Any], *, expected: Mapping[str, tuple[str, float]], seed: int,
                  finetune: Mapping[str, Any], models: Mapping[str, Any],
                  study: Mapping[str, Any]) -> tuple[str, float, float, dict[str, Any]]:
    """(cell, learning rate, selected AP, shared identity) of one completed S06 record, or :class:`SpecError`."""

    fit = record.get("fit_id")
    _require(record.get("stage") == "S06" and record.get("role") == "lr_select",
             f"{fit!r} is not an S06 learning-rate fit")
    _require(fit in expected, f"{fit!r}: cell or learning rate outside the planned S06 grid")
    _require(record.get("status") == "completed", f"{fit!r} has not completed; the selection needs the whole grid")
    spec = record.get("spec")
    _require(isinstance(spec, Mapping), f"{fit}: the fit record carries no spec")
    validate_spec_item(spec, finetune=finetune, models=models, study=study)
    cell, lr = expected[fit]
    _require(spec["fit_id"] == fit and spec["cell"] == cell and spec["learning_rate"] == lr and spec["seed"] == seed
             and spec["fold"] is None and spec["pretrain_seed"] == 17,
             f"{fit}: the spec is not the planned seed-{seed} full-train fit of {cell} at {lr:g}")
    _require(record.get("cell_id") == cell and record.get("learning_rate") == lr and record.get("seed") == seed
             and record.get("fold") is None and record.get("run_id") == spec["run_id"],
             f"{fit}: the record's identity differs from its spec")
    _require(spec["platform"] == "modal" and record.get("backend") == "modal",
             f"{fit}: S06 selects from the Modal L40S fits only")
    inputs = record.get("inputs")
    _require(isinstance(inputs, Mapping) and inputs.get("spec") == sha256_json(spec)
             and inputs.get("init_weights") == spec["init"]["sha256"]
             and all(is_sha256(inputs.get(k)) for k in SHARED_INPUTS),
             f"{fit}: the record's input hashes do not match its spec")
    _require(record.get("config_hashes") == spec["config_hashes"], f"{fit}: configuration hashes differ from its spec")
    metrics = record.get("metrics")
    _require(isinstance(metrics, Mapping) and isinstance(metrics.get("best"), Mapping)
             and isinstance(metrics.get("history"), list), f"{fit}: the record holds no early-stopping metrics")
    best, history = metrics["best"], metrics["history"]
    ap = best.get("validation_select_core_ap")
    _require(_finite_ap(ap), f"{fit}: the selected validation_select AP must be a finite number in [0, 1]")
    epoch, runs = record.get("selected_epoch"), record.get("epochs_run")
    _require(type(epoch) is int and type(runs) is int and 1 <= epoch <= runs == len(history)
             and best.get("epoch") == epoch and history[epoch - 1].get("epoch") == epoch
             and history[epoch - 1].get("validation_select_core_ap") == ap,
             f"{fit}: the selected epoch is not a trained epoch whose AP is the recorded best")
    outputs = record.get("outputs")
    _require(isinstance(outputs, Mapping) and is_sha256(outputs.get("selected_weights"))
             and outputs["selected_weights"] == best.get("sha256") and is_sha256(outputs.get("selected_state"))
             and outputs["selected_state"] == best.get("state_sha256"),
             f"{fit}: the selected weights hashes are missing or differ from the early-stopping record")
    _require(metrics.get("excluded_fold") is None and metrics.get("n_excluded_fold_rows") == 0,
             f"{fit}: S06 trains on the full train split")
    _check_executed(fit, record, spec, inputs, metrics, history)
    shared ={"spec": {k: spec.get(k) for k in SHARED_SPEC_KEYS}, "inputs": {k: inputs[k] for k in SHARED_INPUTS},
              "metrics": {k: metrics.get(k) for k in SHARED_METRICS}, "git": record.get("git"),
              "backend": record.get("backend")}
    return cell, lr, ap, shared


def select_learning_rates(records: Iterable[Mapping[str, Any]], *, finetune: Mapping[str, Any] | None = None,
                          models: Mapping[str, Any] | None = None,
                          study: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Apply the S06 rule to the completed ``lr_select`` fit records; refuses anything but exactly the planned grid of
    one run with consistent provenance."""

    from cxr_audit.models.factory import CELL_IDS, CELLS

    finetune, models, study = configs(finetune, models, study)
    grid = sorted(float(v) for v in finetune["lr_selection"]["grid"])
    seed = int(finetune["lr_selection"]["seed"])
    expected = {lr_fit_id("S06", c, seed, lr): (c, lr) for c in CELL_IDS for lr in grid}
    counts = study["counts"]
    require_count("S06 grid", len(expected), int(counts["lr_selection_runs_extra"]) + int(counts["cells"]))
    by_cell: dict[str, dict[float, tuple[Mapping[str, Any], float]]] = defaultdict(dict)
    hashes: dict[str, str] = {}
    shared_ref: dict[str, Any] | None = None
    inits: dict[str, Any] = {}
    for record in records:
        cell, lr, ap, shared = _check_record(record, expected=expected, seed=seed, finetune=finetune, models=models,
                                             study=study)
        _require(lr not in by_cell[cell], f"{cell}: two fits at learning rate {lr}")
        shared_ref = shared if shared_ref is None else shared_ref
        _require(shared == shared_ref, f"{record['fit_id']}: run, code, inputs, recipe, heads or rows differ from the "
                                       "other S06 fits")
        backbone = CELLS[cell].backbone
        _require(inits.setdefault(backbone, record["spec"]["init"]) == record["spec"]["init"],
                 f"{record['fit_id']}: another initialisation than the other {backbone} fits")
        by_cell[cell][lr] = (record, ap)
        hashes[str(record["fit_id"])] = sha256_json(record)
    missing = sorted(set(expected) - set(hashes))
    _require(not missing, f"the S06 grid is incomplete: {missing} missing")
    _require(shared_ref is not None, "no S06 record was given")
    cells: dict[str, Any] = {}
    for cell in CELL_IDS:
        ap = {lr: value for lr, (_, value) in by_cell[cell].items()}
        top = max(ap.values())
        chosen = min(lr for lr, value in ap.items() if value == top)          # ties toward the smaller rate
        record = by_cell[cell][chosen][0]
        cells[cell] = {"selected_learning_rate": chosen, "fit_id": record["fit_id"],
                       "record_sha256": hashes[record["fit_id"]], "selected_epoch": record["selected_epoch"],
                       "selected_weights_sha256": record["outputs"]["selected_weights"],
                       "validation_select_core_ap_by_lr": {f"{lr:.0e}": ap[lr] for lr in grid},
                       "fit_ids_by_lr": {f"{lr:.0e}": by_cell[cell][lr][0]["fit_id"] for lr in grid}}
    selection: dict[str, Any] = {"schema": SELECTION_SCHEMA, "stage": "S06", "rule": SELECTION_RULE,
                                 "run_id": shared_ref["spec"]["run_id"], "identity": shared_ref,
                                 "records_sha256": dict(sorted(hashes.items())), "cells": cells,
                                 "inits": {b: dict(v) for b, v in sorted(inits.items())}, "selected_utc": utc_now()}
    selection["selection_sha256"] = selection_digest(selection)
    return selection


def lr_select(*, run_id: str | None = None, cell: str | None = None, lr: float | None = None, plan: bool = False,
              inputs: str | None = None, results: str | None = None, out: str | None = None,
              **_: Any) -> dict[str, Any]:
    """S06 CLI: ``--plan --inputs <file>`` writes the W1 wave spec; ``--results <wave results JSON>`` applies the
    selection rule to the completed fits. Fits run only in the Modal app (``--mode wave``)."""

    if results:
        payload = json.loads(Path(results).read_text(encoding="utf-8"))
        records = payload["results"] if isinstance(payload, dict) else payload
        selection = select_learning_rates(records)
        target = Path(out) if out else repo_root() / "artifacts" / safe_id(run_id, "run_id") / "S06" / "lr_selection.json"
        if target.exists():
            raise PermissionError(f"{target} exists; the S06 selection is written once")
        write_json_atomic(target, selection)
        return {"stage": "S06", "path": str(target), "selection_sha256": selection["selection_sha256"],
                "selected": {c: v["selected_learning_rate"] for c, v in selection["cells"].items()}}
    if not plan:
        raise PermissionError("S06 fits run only on Modal (modal_app.py --mode wave): use --plan --inputs <file> to "
                              "write the wave spec, or --results <file> to apply the selection rule")
    if not run_id or not inputs:
        raise PermissionError("--run-id and --inputs are required to plan a wave")
    payload = build_lr_select_wave(run_id=run_id, inputs=inputs, cells=[cell] if cell else None,
                                   rates=[lr] if lr else None)
    path = write_wave(payload, out or default_wave_path(run_id, payload["wave_id"]))
    return {"stage": "S06", "wave": payload["wave"], "wave_id": payload["wave_id"], "n_specs": payload["n_specs"],
            "path": str(path)}
