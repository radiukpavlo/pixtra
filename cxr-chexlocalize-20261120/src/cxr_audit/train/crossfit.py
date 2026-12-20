"""S08 ``finetune-crossfit`` (ADR-0004 decisions 7 and 19; SPECIFICATION.md §8.1.5, §9.3): 5 cross-fitted encoders
per cell and seed on the v3 patient-grouped outer folds. Encoder E_k never sees fold k; its out-of-fold rows feed the
semantic gate, WEDD, the candidate ladder and the list learner (D37). Its core-head decision is thresholded at E_k's
own max-F1 point on ``validation_select``.

PI decision of 18 October 2026: S08 runs on the Modal L40S (no longer the Colab L4). :func:`build_crossfit_waves`
plans 4 cells x 5 seeds x 5 folds = 100 fits plus the 5 folds of ``rn50_gap_v3ref`` (seed 17, 1e-4), as sub-waves of
whole cell x seed groups (5 folds each) so that each passes the Modal cost guard separately. The fold exclusion itself
happens inside the fit (:func:`cxr_audit.train.finetune_data.load_fit_data`: the rows whose ``outer_fold`` is k are
never loaded into E_k's training set).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from cxr_audit.provenance.fit_record import fit_id as make_fit_id
from cxr_audit.train.fit_spec import (
    PlanContext,
    bind_selection,
    default_wave_path,
    filter_specs,
    require_count,
    selected_learning_rates,
    write_wave,
)


def build_crossfit_waves(*, run_id: str, inputs: Any, selection: Mapping[str, Any] | None = None,
                         cells: Iterable[str] | None = None, seeds: Iterable[int] | None = None,
                         folds: Iterable[int] | None = None, **context: Any) -> list[dict[str, Any]]:
    """W3 sub-waves (one per cell and seed, 5 folds each): 20 x 5 = 100 factorial fits + 1 x 5 v3 reference folds."""

    from cxr_audit.models.factory import CELL_IDS
    from cxr_audit.train.finetune import counts_check, reference_cell

    ctx = PlanContext(inputs, **context)
    counts = counts_check(ctx)
    lrs = selected_learning_rates(ctx.finetune, selection)
    bound = bind_selection(selection, ctx, run_id=run_id)
    n_folds = int(ctx.finetune["crossfit"]["folds"])
    groups: list[tuple[str, int, int | None]] = [(c, int(s), 17) for c in CELL_IDS for s in ctx.finetune["seeds"]]
    ref = reference_cell(ctx)
    groups += [(ref["id"], int(s), None) for s in ref["seeds"]]
    planned: list[tuple[str, int, list[dict[str, Any]]]] = []
    for cell, seed, pseed in groups:
        specs = [ctx.spec(run_id=run_id, stage="S08", role="crossfit", platform="modal", cell=cell, seed=seed, fold=k,
                          learning_rate=lrs[cell], pretrain_seed=pseed, fit_id=make_fit_id("S08", cell, seed, fold=k),
                          lr_selection_sha256=bound if cell in CELL_IDS else None)
                 for k in range(n_folds)]
        planned.append((cell, seed, specs))
    total = sum(len(specs) for _, _, specs in planned)
    require_count("S08 W3", total, int(counts["cells"]) * int(counts["seeds"]) * n_folds + len(ref["seeds"]) * n_folds)
    waves = []
    for cell, seed, specs in planned:
        specs = filter_specs(specs, cells=cells, seeds=seeds, folds=folds)
        if specs:
            waves.append(ctx.wave(stage="S08", label=f"W3-{cell}-s{seed}", run_id=run_id, platform="modal",
                                  specs=specs, extra={"cell": cell, "seed": seed, "learning_rate": lrs[cell],
                                                      "folds": n_folds, "lr_selection_sha256": bound}))
    return waves


def finetune_crossfit(*, run_id: str | None = None, cell: str | None = None, seed: int | None = None,
                      fold: int | None = None, plan: bool = False, inputs: str | None = None,
                      selection: str | None = None, out: str | None = None, **_: Any) -> dict[str, Any]:
    """S08 CLI: ``--plan --inputs <file> [--selection <S06 file>]`` writes one wave spec per cell and seed (into
    ``--out`` as a directory, else ``artifacts/<run_id>/cloud/``). Fits run only in the Modal app."""

    from cxr_audit.train.finetune import read_json

    if not plan:
        raise PermissionError("S08 fits run from planned sub-waves in the Modal app (--mode wave): use "
                              "--plan --inputs <file> [--selection <file>] to write the wave specs")
    if not run_id or not inputs:
        raise PermissionError("--run-id and --inputs are required to plan a wave")
    waves = build_crossfit_waves(run_id=run_id, inputs=inputs, selection=read_json(selection),
                                 cells=[cell] if cell else None, seeds=[seed] if seed else None,
                                 folds=[fold] if fold is not None else None)
    paths = []
    for payload in waves:
        target = (Path(out) / f"wave_{payload['wave_id']}_specs.json" if out
                  else default_wave_path(run_id, payload["wave_id"]))
        paths.append(str(write_wave(payload, target)))
    return {"stage": "S08", "n_waves": len(waves), "n_specs": sum(w["n_specs"] for w in waves), "paths": paths}
