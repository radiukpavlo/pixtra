#!/usr/bin/env python3
"""S3 tests P03-P05: scikit-learn, statsmodels and joblib (docs/STRESS_TEST_AGENTS_PROMPT.md, Section 4 S3).

    python scripts/stress/cpu_ml.py --out artifacts/stress/<run_id> [--smoke] [--tests P03,P04,P05] [--tag T]

P03  Nested 5 outer x 4 inner patient-grouped CV ridge on synthetic 3,190 x 2048 data: 7 lambdas (the grid of
     configs/transition.yaml, mean-loss convention), 75 targets, PCA rank 128, per-target lambda choice with ties to
     the larger lambda; randomized against full PCA; logistic regression for the shift audit. Record wall times.
P04  Wilson intervals and exact McNemar tests against textbook values, including 0/n and n/n. Exact agreement, and
     no warning that would become an error under warnings.simplefilter("error").
P05  2,000 bootstrap replicates of resample -> ridge refit -> out-of-bag AUROC with n_jobs 1, 4, 8 and 16 and one
     BLAS thread per worker (threadpoolctl inside the worker). Faults: (a) a worker raises ValueError; (b) a worker
     SIGKILLs itself, the parent gets TerminatedWorkerError and the next Parallel call works; (c) oversubscription,
     16 workers x 8 BLAS threads. Pass: speed-up at 8 workers >= 5x; faults surface cleanly.
     --tag T: only the n_jobs = 8 timing, written as P05_<T>.json (S0 uses --tests P05 --tag e06 for E06).
"""
from __future__ import annotations

import math
import os
import signal
import statistics
import time
import warnings
from fractions import Fraction

import numpy as np
import scipy.linalg
import yaml
from common import REPO, Result, parse_args, time_cpu, wanted
from joblib import Parallel, delayed
from joblib.externals.loky.process_executor import TerminatedWorkerError
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint
from stresskit import blas_pools, perf_check, short
from threadpoolctl import threadpool_limits

LAMBDA_FALLBACK = [0.0, 1.0e-6, 1.0e-4, 1.0e-2, 1.0e-1, 1.0, 10.0]   # configs/transition.yaml at commit 4d6f682
BOOT_SEED = 20260906           # configs/bootstrap.yaml seed
PARALLEL_TIMEOUT_S = 600       # joblib raises TimeoutError instead of hanging (rule 10)
SPEEDUP_8_MIN = 5.0

# Newcombe RG. Two-sided confidence intervals for the single proportion: comparison of seven methods.
# Stat Med 1998;17:857-872, worked examples, method 3 (Wilson score interval without continuity correction), to
# four decimals. The n/n rows follow by the symmetry of the score interval.
NEWCOMBE_WILSON = {
    (81, 263): (0.2553, 0.3662), (15, 148): (0.0624, 0.1605), (0, 20): (0.0000, 0.1611), (1, 29): (0.0061, 0.1718),
    (20, 20): (0.8389, 1.0000), (28, 29): (0.8282, 0.9939),
}
MCNEMAR_CASES = [(0, 0), (0, 1), (0, 10), (10, 0), (1, 9), (5, 5), (3, 12), (12, 3), (25, 40)]   # discordant (b, c)


def add_flags(parser) -> None:
    parser.add_argument("--tag", default="", help="P05 only: time n_jobs = 8 and write P05_<tag>.json")


# ---------------------------------------------------------------------------------------------------------------
# P03 scikit-learn at the transition scale
# ---------------------------------------------------------------------------------------------------------------
def find_key(tree: object, key: str) -> object:
    """Depth-first search for `key` in a parsed YAML tree."""
    if isinstance(tree, dict):
        if key in tree:
            return tree[key]
        for value in tree.values():
            found = find_key(value, key)
            if found is not None:
                return found
    return None


def lambda_grid() -> tuple[list[float], str]:
    try:
        with open(REPO / "configs" / "transition.yaml", encoding="utf-8") as fh:
            grid = find_key(yaml.safe_load(fh), "lambda_grid")
        if isinstance(grid, list) and grid:
            return [float(v) for v in grid], "configs/transition.yaml"
    except (OSError, yaml.YAMLError):
        pass
    return LAMBDA_FALLBACK, "fallback constant (configs/transition.yaml unreadable)"


def reduce_fit(x_fit: np.ndarray, x_eval: np.ndarray, rank: int, solver: str) -> tuple[np.ndarray, np.ndarray]:
    """Training-only standardisation and PCA, applied to both partitions."""
    scaler = StandardScaler().fit(x_fit)
    pca = PCA(n_components=rank, svd_solver=solver, random_state=0)
    z_fit = pca.fit_transform(scaler.transform(x_fit))
    return z_fit, pca.transform(scaler.transform(x_eval))


def nested_ridge(x, y, groups, lambdas: list[float], rank: int, solver: str) -> dict:
    """5 x 4 grouped nested CV; per-target lambda by inner-fold MAE; sklearn alpha = n_fit x lambda (mean loss)."""
    lam = np.asarray(lambdas)
    r2, choices = [], []
    for tr, te in GroupKFold(n_splits=5).split(x, y, groups):
        mae = np.zeros((lam.size, y.shape[1]))
        for itr, iva in GroupKFold(n_splits=4).split(x[tr], y[tr], groups[tr]):
            z_fit, z_val = reduce_fit(x[tr][itr], x[tr][iva], rank, solver)
            for i, value in enumerate(lam):
                pred = Ridge(alpha=value * len(itr)).fit(z_fit, y[tr][itr]).predict(z_val)
                mae[i] += np.abs(pred - y[tr][iva]).mean(axis=0)
        best = lam.size - 1 - np.argmin(mae[::-1], axis=0)   # ties go to the larger lambda
        z_fit, z_test = reduce_fit(x[tr], x[te], rank, solver)
        model = Ridge(alpha=lam[best] * len(tr)).fit(z_fit, y[tr])
        r2.append(float(r2_score(y[te], model.predict(z_test))))
        choices.append(np.bincount(best, minlength=lam.size).tolist())
    return {"outer_r2": r2, "lambda_choice_counts_per_outer_fold": choices}


def p03(args) -> None:
    n, d, t, rank, patients = (400, 128, 10, 16, 200) if args.smoke else (3190, 2048, 75, 128, 1600)
    lambdas, source = lambda_grid()
    params = {"rows": n, "features": d, "targets": t, "pca_rank": rank, "patients": patients, "folds": "5 outer x 4 inner",
              "lambdas": lambdas, "lambda_source": source, "alpha_convention": "sklearn alpha = n_fit * lambda"}
    with Result(args, "P03", "S3", params) as r:
        r.metric("blas", blas_pools())
        rng = np.random.default_rng(2028)
        latent = rng.standard_normal((n, 64 if not args.smoke else 8))
        x = latent @ rng.standard_normal((latent.shape[1], d)) + 0.5 * rng.standard_normal((n, d))
        y = 0.2 * latent @ rng.standard_normal((latent.shape[1], t)) + 0.3 * rng.standard_normal((n, t))
        groups = rng.integers(0, patients, n)

        fits = {}
        for solver in ("randomized", "full"):
            box: dict = {}
            timing = time_cpu(lambda s=solver, b=box: b.update(res=nested_ridge(x, y, groups, lambdas, rank, s)),
                              warmup=1, repeats=3)
            fits[solver] = {"nested_fit_s": timing["s"], "outer_r2_mean": statistics.fmean(box["res"]["outer_r2"]),
                            **box["res"]}
        r.metric("nested_ridge", fits)

        # randomized against full PCA on the whole matrix: variance captured and the angle between subspaces
        xs = StandardScaler().fit_transform(x)
        pcas = {s: PCA(n_components=rank, svd_solver=s, random_state=0).fit(xs) for s in ("randomized", "full")}
        half = max(1, rank // 2)
        angles = scipy.linalg.subspace_angles(pcas["full"].components_[:half].T, pcas["randomized"].components_[:half].T)
        r.metric("pca_randomized_vs_full", {
            "explained_variance_ratio_sum": {s: float(p.explained_variance_ratio_.sum()) for s, p in pcas.items()},
            f"max_subspace_angle_deg_top_{half}": float(np.degrees(angles.max()))})

        # logistic regression for the shift audit: two synthetic domains in the PCA space, 5-fold AUROC
        z = pcas["full"].transform(xs)
        labels = (np.arange(n) >= n // 2).astype(int)
        z = z + np.outer(labels, np.r_[np.full(min(10, rank), 0.15), np.zeros(rank - min(10, rank))])
        clf = LogisticRegression(max_iter=1000)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        box = {}
        timing = time_cpu(lambda: box.update(auc=cross_val_score(clf, z, labels, cv=cv, scoring="roc_auc")),
                          warmup=1, repeats=3)
        fitted = LogisticRegression(max_iter=1000).fit(z, labels)
        r.metric("logistic_shift_audit", {"cv5_s": timing["s"], "auroc_mean": float(box["auc"].mean()),
                                          "n_iter": int(fitted.n_iter_[0]), "converged": int(fitted.n_iter_[0]) < 1000})
        finite = all(np.isfinite(f["outer_r2"]).all() for f in fits.values()) and np.isfinite(box["auc"]).all()
        r.check("all_results_finite", bool(finite), "==", True)


# ---------------------------------------------------------------------------------------------------------------
# P04 statsmodels against textbook values
# ---------------------------------------------------------------------------------------------------------------
Z975 = statistics.NormalDist().inv_cdf(0.975)


def wilson_closed_form(k: int, n: int) -> tuple[float, float]:
    """Wilson score interval from its textbook formula (no continuity correction)."""
    p, z2 = k / n, Z975 * Z975
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z975 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return centre - half, centre + half


def mcnemar_exact_reference(b: int, c: int) -> float:
    """Exact McNemar p-value: two-sided binomial(b + c, 1/2) test, in exact rational arithmetic."""
    n = b + c
    tail = sum(Fraction(math.comb(n, k), 2**n) for k in range(min(b, c) + 1))
    return float(min(Fraction(1), 2 * tail))


def p04_values() -> dict:
    wilson, mcn = {}, {}
    cases = sorted(set(NEWCOMBE_WILSON) | {(0, 1), (1, 1), (0, 1000), (1000, 1000)})
    for k, n in cases:
        low, high = proportion_confint(k, n, alpha=0.05, method="wilson")
        ref = wilson_closed_form(k, n)
        entry = {"statsmodels": [float(low), float(high)], "closed_form": list(ref),
                 "closed_form_abs_diff": max(abs(low - ref[0]), abs(high - ref[1]))}
        if (k, n) in NEWCOMBE_WILSON:
            table = NEWCOMBE_WILSON[k, n]
            entry["newcombe_1998"] = list(table)
            entry["newcombe_abs_diff"] = max(abs(low - table[0]), abs(high - table[1]))
        wilson[f"{k}/{n}"] = entry
    for b, c in MCNEMAR_CASES:
        result = mcnemar(np.array([[20, b], [c, 30]]), exact=True)
        ref = mcnemar_exact_reference(b, c)
        mcn[f"b={b},c={c}"] = {"statsmodels_p": float(result.pvalue), "exact_p": ref,
                               "rel_diff": abs(float(result.pvalue) - ref) / ref}
    return {"wilson": wilson, "mcnemar_exact": mcn}


def p04(args) -> None:
    with Result(args, "P04", "S3", {"alpha": 0.05, "z": Z975, "wilson_cases": [f"{k}/{n}" for k, n in NEWCOMBE_WILSON],
                                    "mcnemar_cases": MCNEMAR_CASES}) as r:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            values = p04_values()
        r.metric("values", values)
        r.metric("warnings", [f"{w.category.__name__}: {short(w.message, 160)}" for w in caught])
        escalated = None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                p04_values()
            except Exception as exc:  # noqa: BLE001 - any warning-turned-error is the finding
                escalated = f"{type(exc).__name__}: {short(exc)}"
        r.metric("error_under_simplefilter_error", escalated)
        wilson = values["wilson"].values()
        r.check("wilson_matches_closed_form", max(v["closed_form_abs_diff"] for v in wilson), "<=", 1e-12)
        r.check("wilson_matches_newcombe_4dp", max(v.get("newcombe_abs_diff", 0.0) for v in wilson), "<=", 5e-5 + 1e-12)
        edge = values["wilson"]
        r.check("wilson_0_of_n_lower_is_0", max(abs(edge[f"0/{n}"]["statsmodels"][0]) for n in (1, 20, 1000)), "<=", 1e-15)
        r.check("wilson_n_of_n_upper_is_1", max(abs(1 - edge[f"{n}/{n}"]["statsmodels"][1]) for n in (1, 20, 1000)),
                "<=", 1e-15)
        r.check("mcnemar_exact_matches", max(v["rel_diff"] for v in values["mcnemar_exact"].values()), "<=", 1e-12)
        r.check("no_warning_escalated_to_error", escalated is None, "==", True)


# ---------------------------------------------------------------------------------------------------------------
# P05 joblib bootstrap and worker faults
# ---------------------------------------------------------------------------------------------------------------
def boot_chunk(x: np.ndarray, y: np.ndarray, start: int, stop: int, seed: int, blas_threads: int) -> np.ndarray:
    """Replicates start..stop-1: resample rows with replacement, refit ridge, AUROC on the out-of-bag rows.

    Each replicate has its own seed, so results do not depend on how replicates are spread over workers.
    """
    with threadpool_limits(limits=blas_threads, user_api="blas"):
        out = np.empty(stop - start)
        n = len(y)
        for i in range(start, stop):
            rng = np.random.default_rng([seed, i])
            idx = rng.integers(0, n, n)
            oob = np.ones(n, dtype=bool)
            oob[idx] = False
            model = Ridge(alpha=1.0).fit(x[idx], y[idx])
            out[i - start] = roc_auc_score(y[oob], model.predict(x[oob]))
    return out


def bootstrap(x, y, reps: int, n_jobs: int, blas_threads: int = 1, chunk: int = 25) -> np.ndarray:
    tasks = [(s, min(s + chunk, reps)) for s in range(0, reps, chunk)]
    parts = Parallel(n_jobs=n_jobs, timeout=None if n_jobs == 1 else PARALLEL_TIMEOUT_S)(
        delayed(boot_chunk)(x, y, a, b, BOOT_SEED, blas_threads) for a, b in tasks)
    return np.concatenate(parts)


def timed_bootstrap(x, y, reps: int, n_jobs: int, blas_threads: int, chunk: int) -> tuple[dict, np.ndarray]:
    """Start (or resize) the loky workers with a short job, then time 3 full runs (rule 8)."""
    bootstrap(x, y, 4 * chunk, n_jobs, blas_threads, chunk)
    box: dict = {}
    timing = time_cpu(lambda: box.update(res=bootstrap(x, y, reps, n_jobs, blas_threads, chunk)), warmup=0, repeats=3)
    return timing, box["res"]


def raise_at(i: int, bad: int) -> int:
    if i == bad:
        raise ValueError(f"injected fault in task {i}")
    return i


def kill_at(i: int, bad: int, parent_pid: int) -> int:
    if i == bad:
        if os.getpid() == parent_pid:   # with n_jobs = 1 the task would run in the parent: never kill the harness
            raise RuntimeError("refusing to SIGKILL the parent process")
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(0.05)
    return i


def p05_sizes(smoke: bool) -> dict:
    if smoke:
        return {"rows": 600, "features": 32, "reps": 40, "chunk": 5, "n_jobs": [1, 2], "fault_workers": 2,
                "oversub": [2, 2]}
    return {"rows": 3190, "features": 128, "reps": 2000, "chunk": 25, "n_jobs": [1, 4, 8, 16], "fault_workers": 4,
            "oversub": [16, 8]}


def boot_problem(sizes: dict) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2029)
    x = rng.standard_normal((sizes["rows"], sizes["features"]))
    y = (x @ rng.standard_normal(sizes["features"]) + 2.0 * rng.standard_normal(sizes["rows"]) > 0).astype(np.int8)
    return x, y


def p05_tagged(args) -> None:
    """E06 contention probe: the n_jobs = 8 timing only (2 workers in smoke)."""
    sizes = p05_sizes(args.smoke)
    workers = 2 if args.smoke else 8
    with Result(args, f"P05_{args.tag}", "S3", sizes | {"tag": args.tag, "timed_n_jobs": workers}) as r:
        x, y = boot_problem(sizes)
        timing, res = timed_bootstrap(x, y, sizes["reps"], workers, 1, sizes["chunk"])
        r.metric("seconds", timing["s"])
        r.metric("seconds_per_replicate", timing["s"]["median"] / sizes["reps"])
        r.metric("auroc_mean", float(res.mean()))


def p05(args) -> None:
    if args.tag:
        p05_tagged(args)
        return
    sizes = p05_sizes(args.smoke)
    with Result(args, "P05", "S3", sizes | {"seed": BOOT_SEED, "blas_threads_per_worker": 1, "backend": "loky"}) as r:
        x, y = boot_problem(sizes)
        runs, digests = {}, {}
        for n_jobs in sizes["n_jobs"]:
            timing, res = timed_bootstrap(x, y, sizes["reps"], n_jobs, 1, sizes["chunk"])
            runs[str(n_jobs)] = {"s": timing["s"], "seconds_per_replicate": timing["s"]["median"] / sizes["reps"]}
            digests[str(n_jobs)] = res.tobytes().hex()
        summary = {"auroc_mean": float(res.mean()), "auroc_p2_5": float(np.percentile(res, 2.5)),
                   "auroc_p97_5": float(np.percentile(res, 97.5))}
        base = runs["1"]["s"]["median"]
        for run in runs.values():
            run["speedup_vs_1"] = round(base / run["s"]["median"], 2)
        r.metric("timing_by_n_jobs", runs)
        r.metric("bootstrap_summary", summary)
        r.check("replicates_identical_across_n_jobs", len(set(digests.values())) == 1, "==", True)
        top = str(sizes["n_jobs"][-2] if not args.smoke else sizes["n_jobs"][-1])
        perf_check(r, args, "speedup_at_8_workers", runs[top]["speedup_vs_1"], ">=", SPEEDUP_8_MIN)

        # (a) a worker raises ValueError: the parent receives the same exception type
        k = sizes["fault_workers"]
        try:
            Parallel(n_jobs=k, timeout=PARALLEL_TIMEOUT_S)(delayed(raise_at)(i, 3) for i in range(8))
            fault_a = {"raised": None}
        except ValueError as exc:
            fault_a = {"raised": "ValueError", "message": short(exc)}
        r.metric("fault_a_worker_valueerror", fault_a)
        r.check("fault_a_valueerror_reaches_parent", fault_a["raised"] == "ValueError", "==", True)

        # (b) a worker is SIGKILLed: TerminatedWorkerError, then the next Parallel call works and is correct
        try:
            Parallel(n_jobs=k, timeout=PARALLEL_TIMEOUT_S)(delayed(kill_at)(i, 3, os.getpid()) for i in range(8))
            fault_b = {"raised": None}
        except TerminatedWorkerError as exc:
            fault_b = {"raised": "TerminatedWorkerError", "message": short(exc)}
        after = bootstrap(x, y, 4 * sizes["chunk"], k, 1, sizes["chunk"])
        expected = boot_chunk(x, y, 0, 4 * sizes["chunk"], BOOT_SEED, 1)
        fault_b["next_call_correct"] = bool(np.array_equal(after, expected))
        r.metric("fault_b_worker_sigkill", fault_b)
        r.check("fault_b_terminatedworkererror", fault_b["raised"] == "TerminatedWorkerError", "==", True)
        r.check("fault_b_next_parallel_call_works", fault_b["next_call_correct"], "==", True)

        # (c) oversubscription: many workers each allowed several BLAS threads
        workers, threads = sizes["oversub"]
        timing, res_over = timed_bootstrap(x, y, sizes["reps"], workers, threads, sizes["chunk"])
        ref = runs[str(workers)]["s"]["median"]
        r.metric("fault_c_oversubscription", {"workers": workers, "blas_threads_per_worker": threads, "s": timing["s"],
                                              "slowdown_vs_1_thread_per_worker": round(timing["s"]["median"] / ref, 2),
                                              "same_auroc_as_1_thread": bool(np.allclose(res_over, res, atol=1e-9))})


def main() -> int:
    args = parse_args("S3 scikit-learn, statsmodels and joblib tests P03-P05", add_flags)
    if wanted(args, "P03") and not args.tag:
        p03(args)
    if wanted(args, "P04") and not args.tag:
        p04(args)
    if wanted(args, "P05"):
        p05(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
