#!/usr/bin/env python3
"""S3 tests P01-P02: BLAS thread scaling and LAPACK/SciPy (docs/STRESS_TEST_AGENTS_PROMPT.md, Section 4 S3).

    python scripts/stress/cpu_blas.py --out artifacts/stress/<run_id> [--smoke] [--tests P01,P02] [--run-id RID]

P01  numpy GEMM, FP64 and FP32, n = 4096, under threadpoolctl BLAS limits of 1, 2, 4, 8 and 16 threads; records
     threadpool_info(). Pass: FP64 at 8 threads >= 110 GFLOPS (Appendix A: 123.1).
P02  scipy.linalg.svd of 20,000 x 2048 and 40,000 x 2048 (FP64, the matrix-A scale), eigh 2048, lstsq and
     cho_solve for 3,190 x 128 with 75 right-hand sides, and scipy.sparse.linalg.lsqr on a random sparse system
     with 4 x 129 = 516 unknowns and 10^5 equations (the ETM size, env §4.6).
     Pass: 20,000 x 2048 SVD <= 15 s (Appendix A: 13.48 s); residuals at machine precision.

P02 runs with the container's default BLAS threads (OMP_NUM_THREADS=8), as Appendix A did. Smoke mode shrinks the
GEMM, SVD and eigh sizes and skips the performance thresholds; the correctness checks stay.
"""
from __future__ import annotations

import os

import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
from common import Result, parse_args, time_cpu, wanted
from stresskit import blas_pools, perf_check
from threadpoolctl import threadpool_info, threadpool_limits

LIMITS = (1, 2, 4, 8, 16)
FP64_GFLOPS_8T_MIN = 110.0   # 90 % of Appendix A's 123.1 GFLOPS, rounded down (prompt Section 4 S3)
SVD_20K_MAX_S = 15.0         # Appendix A: 13.48 s
TOL_DENSE = 1e-11            # relative residual accepted as "machine precision" for FP64 LAPACK at these sizes
TOL_ITER = 1e-10             # relative residual for LSQR run with atol = btol = 1e-12
ETM_UNKNOWNS = 4 * 129       # env §4.6: the ETM operator has <= 4 x 129 unknowns
ETM_ROWS = 100_000


def norm(x: np.ndarray) -> float:
    return float(np.linalg.norm(x))


def gemm_gflops(a: np.ndarray, b: np.ndarray) -> dict:
    """Median GFLOPS of a @ b over 3 timed calls after one warm-up (rule 8)."""
    timing = time_cpu(lambda: a @ b, warmup=1, repeats=3)
    flops = 2.0 * a.shape[0] * a.shape[1] * b.shape[1]
    return {"gflops": round(flops / timing["s"]["median"] / 1e9, 2), "s": timing["s"]}


def p01(args) -> None:
    n = 512 if args.smoke else 4096
    params = {"n": n, "limits": list(LIMITS), "dtypes": ["float64", "float32"], "logical_cpus": os.cpu_count(),
              "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    with Result(args, "P01", "S3", params) as r:
        before = threadpool_info()
        r.metric("threadpool_info_before", before)
        rng = np.random.default_rng(2026)
        curves: dict[str, dict] = {}
        for dtype in (np.float64, np.float32):
            a = rng.standard_normal((n, n)).astype(dtype)
            b = rng.standard_normal((n, n)).astype(dtype)
            curve = {}
            for limit in LIMITS:
                with threadpool_limits(limits=limit, user_api="blas"):
                    # the thread count the BLAS library reports while the limit is active
                    in_effect = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
                    curve[str(limit)] = gemm_gflops(a, b) | {"blas_threads_in_effect": in_effect}
            curves[np.dtype(dtype).name] = curve
        r.metric("gemm_by_threads", curves)
        for name, curve in curves.items():
            one = curve["1"]["gflops"]
            r.metric(f"{name}_speedup_vs_1_thread", {k: round(v["gflops"] / one, 2) for k, v in curve.items()})
        after = threadpool_info()
        r.metric("threadpool_info_after", after)
        restored = [p["num_threads"] for p in after] == [p["num_threads"] for p in before]
        r.check("threadpool_restored_after_limits", restored, "==", True)
        perf_check(r, args, "fp64_gflops_at_8_threads", curves["float64"]["8"]["gflops"], ">=", FP64_GFLOPS_8T_MIN)


def svd_case(rng: np.random.Generator, m: int, n: int) -> dict:
    """Thin SVD (scipy default gesdd) timing, reconstruction error and orthogonality of U."""
    a = rng.standard_normal((m, n))
    box: dict = {}

    def call() -> None:
        box["usv"] = scipy.linalg.svd(a, full_matrices=False)

    timing = time_cpu(call, warmup=1, repeats=3)
    u, s, vt = box.pop("usv")
    return {"shape": [m, n], "s": timing["s"],
            "reconstruction_rel": norm(a - (u * s) @ vt) / norm(a),
            "orthogonality_max_abs": float(np.abs(u.T @ u - np.eye(n)).max())}


def p02(args) -> None:
    svd_shapes = [(2000, 256), (4000, 256)] if args.smoke else [(20_000, 2048), (40_000, 2048)]
    k_eigh = 256 if args.smoke else 2048
    params = {"svd_shapes": svd_shapes, "eigh_n": k_eigh, "lstsq": [3190, 128, 75],
              "lsqr": {"rows": ETM_ROWS, "unknowns": ETM_UNKNOWNS, "density": 0.02, "atol": 1e-12, "btol": 1e-12},
              "tolerances": {"dense_rel": TOL_DENSE, "lsqr_rel": TOL_ITER}}
    with Result(args, "P02", "S3", params) as r:
        r.metric("blas", blas_pools())
        rng = np.random.default_rng(2027)

        # SVD at the matrix-A scale
        svds = [svd_case(rng, m, n) for m, n in svd_shapes]
        r.metric("svd", svds)
        for case in svds:
            tag = "x".join(map(str, case["shape"]))
            r.check(f"svd_{tag}_reconstruction", case["reconstruction_rel"], "<=", TOL_DENSE)
            r.check(f"svd_{tag}_orthogonality", case["orthogonality_max_abs"], "<=", TOL_DENSE)
        perf_check(r, args, "svd_20000x2048_seconds", svds[0]["s"]["median"], "<=", SVD_20K_MAX_S)

        # symmetric eigendecomposition
        b = rng.standard_normal((k_eigh, k_eigh))
        sym = (b + b.T) / 2
        box: dict = {}
        timing = time_cpu(lambda: box.update(wv=scipy.linalg.eigh(sym)), warmup=1, repeats=3)
        w, v = box["wv"]
        eigh_res = norm(sym @ v - v * w) / norm(sym)
        r.metric("eigh", {"n": k_eigh, "s": timing["s"], "residual_rel": eigh_res})
        r.check("eigh_residual", eigh_res, "<=", TOL_DENSE)

        # least squares and Cholesky solve at the transition scale (3,190 x 128, 75 targets)
        x = rng.standard_normal((3190, 128))
        y = x @ rng.standard_normal((128, 75)) + 0.1 * rng.standard_normal((3190, 75))
        timing_lstsq = time_cpu(lambda: box.update(ls=scipy.linalg.lstsq(x, y)), warmup=1, repeats=5)
        coef = box["ls"][0]
        resid = y - x @ coef
        optimality = norm(x.T @ resid) / (norm(x) * norm(resid))   # normal equations hold at the LS solution
        rhs = x.T @ y
        gram = x.T @ x + np.eye(128)                                 # ridge-type system, lambda = 1
        timing_cho = time_cpu(lambda: box.update(ch=scipy.linalg.cho_solve(scipy.linalg.cho_factor(gram), rhs)),
                              warmup=1, repeats=5)
        cho_res = norm(gram @ box["ch"] - rhs) / (norm(gram) * norm(box["ch"]))
        coef0 = scipy.linalg.cho_solve(scipy.linalg.cho_factor(x.T @ x), rhs)   # lambda = 0 must equal lstsq
        agree = norm(coef0 - coef) / norm(coef)
        r.metric("lstsq", {"s": timing_lstsq["s"], "normal_equation_residual_rel": optimality})
        r.metric("cho_solve", {"s": timing_cho["s"], "residual_rel": cho_res, "lambda0_vs_lstsq_rel": agree})
        r.check("lstsq_optimality", optimality, "<=", TOL_DENSE)
        r.check("cho_solve_residual", cho_res, "<=", TOL_DENSE)
        r.check("cho_lambda0_equals_lstsq", agree, "<=", 1e-9)

        # LSQR on the ETM-sized sparse system (consistent, so the exact solution is known)
        a_sp = scipy.sparse.random_array((ETM_ROWS, ETM_UNKNOWNS), density=0.02, format="csr", dtype=np.float64,
                                         rng=rng, data_sampler=rng.standard_normal)
        x_true = rng.standard_normal(ETM_UNKNOWNS)
        rhs_sp = a_sp @ x_true
        timing_lsqr = time_cpu(lambda: box.update(lq=scipy.sparse.linalg.lsqr(
            a_sp, rhs_sp, atol=1e-12, btol=1e-12, iter_lim=10 * ETM_UNKNOWNS)), warmup=1, repeats=3)
        sol, istop, itn = box["lq"][:3]
        lsqr_res = norm(a_sp @ sol - rhs_sp) / norm(rhs_sp)
        lsqr_err = norm(sol - x_true) / norm(x_true)
        r.metric("lsqr", {"nnz": int(a_sp.nnz), "s": timing_lsqr["s"], "istop": int(istop), "iterations": int(itn),
                          "residual_rel": lsqr_res, "solution_error_rel": lsqr_err})
        r.check("lsqr_converged_istop_1_or_2", int(istop) in (1, 2), "==", True)
        r.check("lsqr_residual", lsqr_res, "<=", TOL_ITER)


def main() -> int:
    args = parse_args("S3 BLAS and LAPACK tests P01-P02")
    if wanted(args, "P01"):
        p01(args)
    if wanted(args, "P02"):
        p02(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
