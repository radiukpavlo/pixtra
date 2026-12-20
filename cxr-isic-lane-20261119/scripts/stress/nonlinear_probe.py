#!/usr/bin/env python3
"""Synthetic runtime, cap-hit and power-cut resume probe of the SPEC §9.4(d) nonlinear comparator (kit K43; PI decision
record 20261023-1243, section 2.3). It changes no value.

It times a representative sample of mapper fits at the decided settings (``configs/v4/nonlinear_comparator.yaml``,
read through :func:`cxr_audit.transition.nonlinear.load_config`), extrapolates the runtime of one (cell, seed) unit,
reports the
cap-hit rate (best epoch equal to ``max_epochs``) and checks a deterministic rerun. Synthetic data only: it reads no
data, no aggregate file and no artifact, only the repository's configs and registry (the transition targets' count and
kinds). NumPy Float64 on the CPU with every BLAS/OpenMP pool pinned to one thread; torch is never imported.

Run from the repository root:

    PYTHONPATH=src python scripts/stress/nonlinear_probe.py --out <result.json>     # the full probe
    PYTHONPATH=src python scripts/stress/nonlinear_probe.py --quick                 # a smoke test of the code path

Stated synthetic dimensions (not measured from any data): an outer refit trains on 2,548 rows and an inner fit on
1,911 (three quarters of them, validated on the other 637), the PCA rank is 128 (the cap), and every target cell is
observed with probability ``--observed`` (default 0.5). The targets are a fixed random nonlinear function of the
coordinates plus noise (continuous targets standardised, Boolean targets thresholded).

Fits sampled: for every grid point of ``configs/transition.yaml``, ``--fits-per-point`` seeds of the decided seed list
on one inner split, with early stopping exactly as the comparator does it (``train_network`` with the inner-loss
monitor), and one outer refit per grid point for the mean best epoch of its sampled fits. Extrapolation for one unit:
``n_outer x n_inner x n_seeds`` inner fits per grid point at that point's mean fit time, plus ``n_outer x n_seeds``
refits at the selected point (unknown before a run, so reported as the range over the grid points and their mean).
The ridge refits, the bootstrap intervals and I/O are not timed. Every figure, ``unit_hours`` included, is a
single-thread figure: real runs use ``configs/runtime.env`` (``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS``,
``MKL_NUM_THREADS`` and ``NUMEXPR_NUM_THREADS`` = 8, read and reported as ``extrapolation_basis``), and no speed-up from
those threads is assumed or measured.

Resume: the stage records every completed network fit of a unit durably and reuses a verified record on a rerun
(``cxr_audit.stageio.nonlinear.FitStore``, implemented for review; its controls are in
``tests/test_nonlinear_comparator.py``). This probe runs the maths without that store: it retrains one sampled fit and
compares its parameter hash (an interrupted fit restarts from its seed), then runs the whole comparison of a small
synthetic unit three times -- uninterrupted, interrupted by a simulated power cut at the first outer refit of fold 2,
and rerun from scratch -- and compares the receipt bytes of the first and the last with the wall-clock
``runtime_seconds`` removed. That small unit uses one grid point and a reduced ``max_epochs`` (both stated in the
output): it checks determinism, not any value.

Progress goes to stderr, one line per fit.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")
for _var in THREAD_VARS:
    os.environ[_var] = "1"                                  # pinned before NumPy loads

FULL = {"rows_outer": 2548, "rows_inner": 1911, "rank": 128, "fits_per_point": 2, "resume_rows": 120,
        "resume_rank": 8, "resume_max_epochs": 100}
QUICK = {"rows_outer": 200, "rows_inner": 150, "rank": 16, "fits_per_point": 1, "resume_rows": 60, "resume_rank": 4,
         "resume_max_epochs": 10}


def progress(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


class PowerCut(Exception):
    """The simulated interruption of a unit."""


def synthetic_targets(rng, Z, kinds, observed):
    """Model-space targets (standardised continuous values, 0/1 Booleans) and their observation mask."""

    import numpy as np

    n, r = Z.shape
    l = len(kinds)
    W1, W2 = rng.normal(size=(r, 32)) / np.sqrt(r), rng.normal(size=(32, l))
    signal = np.tanh(Z @ W1) @ W2
    noise = rng.normal(size=(n, l))
    is_bool = np.array([k == "bool" for k in kinds])
    cont = signal + 0.5 * noise
    cont = (cont - cont.mean(axis=0)) / cont.std(axis=0)
    Y = np.where(is_bool, (signal + noise > 0).astype(np.float64), cont)
    return Y, rng.random((n, l)) < observed, is_bool


def inner_monitor(nl, settings, Z_va, Y_va, O_va, is_bool):
    """The comparator's early-stopping monitor (the inner loss on the inner-validation rows)."""

    def monitor(params):
        S = nl.model_space(nl.forward(params, Z_va, form=settings.gelu)[0], is_bool)
        return nl._inner_score([S], None, Y_va, O_va, None, None, is_bool, settings.monitor, settings)

    return monitor


def time_fits(nl, cfg, settings, dims, kinds, observed, seed):
    """The sampled inner fits and outer refits, one record each."""

    import numpy as np

    rng = np.random.default_rng(seed)
    n, n_in, r = dims["rows_outer"], dims["rows_inner"], dims["rank"]
    Z = rng.normal(size=(n, r))
    Y, O, is_bool = synthetic_targets(rng, Z, kinds, observed)
    tr, va = np.arange(n_in), np.arange(n_in, n)
    monitor = inner_monitor(nl, settings, Z[va], Y[va], O[va], is_bool)
    fits, refits = [], []
    for gi, (lr, wd) in enumerate(cfg.grid):
        best = []
        for sd in settings.seeds[:dims["fits_per_point"]]:
            t0 = time.perf_counter()
            net = nl.train_network(Z[tr], Y[tr], O[tr], is_bool, lr=lr, wd=wd, seed=sd, settings=settings, cfg=cfg,
                                   epochs=settings.max_epochs, monitor=monitor)
            seconds = time.perf_counter() - t0
            fits.append({"grid": gi, "learning_rate": lr, "weight_decay": wd, "seed": sd, "rows": int(tr.size),
                         "epochs_run": net.epochs_run, "best_epoch": net.best_epoch, "failed": net.failed,
                         "cap_hit": net.best_epoch == settings.max_epochs, "seconds": seconds,
                         "seconds_per_epoch": seconds / max(net.epochs_run, 1),
                         "params_sha256": nl.params_sha256(net.params)})
            progress(f"inner fit grid {gi} seed {sd}: {net.epochs_run} epochs (best {net.best_epoch}), {seconds:.1f} s")
            if not net.failed:
                best.append(net.best_epoch)
        epochs = nl._refit_epochs(np.asarray(best), settings.refit_epochs) if best else None
        if epochs is None:
            refits.append({"grid": gi, "epochs": None, "seconds": None})
            continue
        t0 = time.perf_counter()
        nl.train_network(Z, Y, O, is_bool, lr=lr, wd=wd, seed=settings.seeds[0], settings=settings, cfg=cfg,
                         epochs=epochs)
        refits.append({"grid": gi, "epochs": epochs, "rows": int(n), "seconds": time.perf_counter() - t0})
        progress(f"outer refit grid {gi}: {epochs} epochs, {refits[-1]['seconds']:.1f} s")
    first = fits[0]                                         # an interrupted fit restarts from its seed: same bits
    net = nl.train_network(Z[tr], Y[tr], O[tr], is_bool, lr=first["learning_rate"], wd=first["weight_decay"],
                           seed=first["seed"], settings=settings, cfg=cfg, epochs=settings.max_epochs, monitor=monitor)
    repeat = {"params_sha256_equal": nl.params_sha256(net.params) == first["params_sha256"],
              "best_epoch_equal": net.best_epoch == first["best_epoch"]}
    return fits, refits, repeat


def extrapolate(cfg, settings, fits, refits):
    """One (cell, seed) unit's mapper runtime from the sampled fits (module docstring)."""

    import numpy as np

    per_point = cfg.n_outer * cfg.n_inner * len(settings.seeds)
    inner = {gi: float(np.mean([f["seconds"] for f in fits if f["grid"] == gi])) for gi in range(len(cfg.grid))}
    refit_s = [x["seconds"] for x in refits if x["seconds"] is not None]
    n_refits = cfg.n_outer * len(settings.seeds)
    inner_total = sum(per_point * s for s in inner.values())
    out = {"inner_fits_per_unit": per_point * len(cfg.grid), "refits_per_unit": n_refits,
           "mean_inner_fit_seconds_per_grid_point": inner, "inner_seconds_per_unit": inner_total}
    if refit_s:
        out.update(refit_seconds_per_unit={"min": n_refits * min(refit_s), "mean": n_refits * float(np.mean(refit_s)),
                                           "max": n_refits * max(refit_s)})
        out["unit_seconds"] = {k: inner_total + v for k, v in out["refit_seconds_per_unit"].items()}
        out["unit_hours"] = {k: v / 3600.0 for k, v in out["unit_seconds"].items()}
    return out


def resume_check(nl, cfg, settings, dims, kinds, observed, seed):
    """A small synthetic unit run uninterrupted, interrupted and rerun; the receipts compared without runtimes."""

    import dataclasses

    import numpy as np

    from cxr_audit.stageio.nonlinear import build_report

    cfg = dataclasses.replace(cfg, learning_rates=cfg.learning_rates[:1], weight_decays=cfg.weight_decays[:1])
    settings = dataclasses.replace(settings, max_epochs=dims["resume_max_epochs"])
    rng = np.random.default_rng(seed + 1)
    n_pat = dims["resume_rows"]
    groups = np.repeat(np.arange(n_pat), rng.integers(1, 3, size=n_pat))
    n = groups.size
    folds = (np.arange(n_pat) % cfg.n_outer)[groups]
    A = rng.normal(size=(n, dims["resume_rank"] * 2))
    Y, M, is_bool = synthetic_targets(rng, A, kinds, observed)
    B = np.where(is_bool, Y, 1.0 / (1.0 + np.exp(-Y)))      # fractions in (0, 1), Booleans 0/1
    synthetic_kinds = ["bool" if b else "fraction" for b in is_bool]
    A_cf = {k: A + 0.01 * rng.normal(size=A.shape) for k in range(cfg.n_outer)}
    run = {"settings": settings, "cfg": cfg}

    def receipt():
        comp = nl.compare_nonlinear(A_cf, B, M, groups, folds, synthetic_kinds, **run)
        report = build_report(comp, cfg, cell="probe", seed=0, synthetic=True, inputs={})
        for f in report["folds"]:
            f.pop("runtime_seconds")
        return json.dumps(report, sort_keys=True, default=_jsonable).encode()

    t0 = time.perf_counter()
    reference = receipt()
    unit_seconds = time.perf_counter() - t0
    progress(f"small unit uninterrupted: {unit_seconds:.1f} s; now interrupted, then rerun")
    real, calls = nl.train_network, []
    cut_at = 2 * len(settings.seeds) + 1                    # fold 2's first outer refit (refits run fold by fold)

    def cutting(*args, monitor=None, **kw):
        if monitor is None:
            calls.append(1)
            if len(calls) == cut_at:
                raise PowerCut("simulated power cut")
        return real(*args, monitor=monitor, **kw)

    nl.train_network = cutting
    try:
        receipt()
        interrupted = False
    except PowerCut:
        interrupted = True
    finally:
        nl.train_network = real
    rerun = receipt()
    return {"granularity": "stage: one network fit (FitStore)",
            "probe": ("the maths of one small unit rerun from scratch, without the stage's durable per-fit records "
                      "(stageio.nonlinear.FitStore)"),
            "small_unit": {"rows": int(n), "rank": dims["resume_rank"] * 2, "grid_points": len(cfg.grid),
                           "max_epochs": settings.max_epochs, "seconds": unit_seconds},
            "interrupted": interrupted, "rerun_equals_uninterrupted_without_runtime_seconds": rerun == reference,
            "receipt_bytes": len(reference)}


def runtime_env_threads() -> dict:
    """The thread counts of ``configs/runtime.env`` (read only), the environment of real runs."""

    from cxr_audit.config import repo_root

    values = {}
    for line in (repo_root() / "configs" / "runtime.env").read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key in THREAD_VARS:
            values[key] = value
    return values


def _jsonable(obj):
    from cxr_audit.stageio.layout import jsonable

    return jsonable(obj)


def probe(quick: bool, observed: float, seed: int) -> dict:
    import numpy as np

    from cxr_audit.stageio.common import transition_targets
    from cxr_audit.stageio.contract import load_registry
    from cxr_audit.stageio.nonlinear import overlay_settings
    from cxr_audit.transition import nonlinear as nl

    cfg = nl.load_config()
    settings = overlay_settings(cfg)
    if settings.monitor != "inner_loss":
        raise SystemExit(f"the probe implements the inner_loss monitor only, not {settings.monitor!r}")
    kinds = [f.kind for f in transition_targets(load_registry())]
    dims = QUICK if quick else FULL
    t0 = time.perf_counter()
    fits, refits, repeat = time_fits(nl, cfg, settings, dims, kinds, observed, seed)
    hits = sum(f["cap_hit"] for f in fits)
    out = {"probe": "nonlinear_comparator_runtime_cap_hits_resume", "synthetic": True, "quick": quick,
           "settings": settings.to_dict(), "settings_overlay": dict(cfg.overlay),
           "dimensions": {"rows_outer_refit": dims["rows_outer"], "rows_inner_fit": dims["rows_inner"],
                          "rows_inner_validation": dims["rows_outer"] - dims["rows_inner"], "rank": dims["rank"],
                          "targets": len(kinds), "bool_targets": sum(k == "bool" for k in kinds),
                          "observed_rate": observed, "grid": cfg.grid, "hidden": list(cfg.hidden)},
           "fits": fits, "refits": refits, "fit_repeat": repeat,
           "cap_hits": {"n_fits": len(fits), "n_hits": hits, "rate": hits / len(fits) if fits else None},
           "extrapolation": extrapolate(cfg, settings, fits, refits),
           "extrapolation_basis": {"threads": 1, "runtime_env": runtime_env_threads(),
                                   "note": "single thread (every BLAS/OpenMP pool pinned to 1); real runs use "
                                           "configs/runtime.env, whose thread counts are listed here; no speed-up "
                                           "from them is assumed or measured, so unit_hours are single-thread "
                                           "figures"},
           "resume": resume_check(nl, cfg, settings, dims, kinds, observed, seed),
           "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
                           "threads": {v: os.environ.get(v) for v in THREAD_VARS},
                           "torch_imported": "torch" in sys.modules},
           "seconds": time.perf_counter() - t0}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--quick", action="store_true", help="small dimensions: a smoke test of the code path only")
    parser.add_argument("--observed", type=float, default=0.5, help="synthetic observation rate of every target cell")
    parser.add_argument("--seed", type=int, default=20261023, help="seed of the synthetic data")
    parser.add_argument("--out", type=Path, help="write the JSON result here (default: stdout only)")
    args = parser.parse_args(argv)
    if not 0.0 < args.observed <= 1.0:
        parser.error("--observed must be in (0, 1]")
    result = probe(args.quick, args.observed, args.seed)
    text = json.dumps(result, indent=2, sort_keys=True, default=_jsonable)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    ext = result["extrapolation"]
    print(text if args.out is None else json.dumps({"out": str(args.out), "unit_hours": ext.get("unit_hours"),
                                                     "extrapolation_basis": result["extrapolation_basis"],
                                                     "cap_hits": result["cap_hits"],
                                                     "resume": result["resume"]}, indent=2, default=_jsonable))
    return 0


if __name__ == "__main__":
    sys.exit(main())
