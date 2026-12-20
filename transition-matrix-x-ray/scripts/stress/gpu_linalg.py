#!/usr/bin/env python3
"""GPU linear algebra against SciPy on the CPU (stress suite G08).

docs/STRESS_TEST_AGENTS_PROMPT.md 1.0.0, Section 4 S2, row G08: torch.linalg svd, qr, eigh, cholesky, solve and
lstsq on CUDA in FP32 and FP64 for n in {1024, 2048, 4096}, plus the 40,000 x 2048 FP32 SVD (matrix-A scale), with
residuals and timings against scipy.linalg on the CPU. Pass: every GPU residual <= 1e-4 (FP32) or <= 1e-10 (FP64).

    docker compose run --rm cxr python scripts/stress/gpu_linalg.py --out artifacts/stress/<run_id> --run-id <run_id>

Kernel-duration guard: every call is profiled, and the next size runs only if the longest kernel of the previous one,
projected as n^3 (the tall SVD as m^2, conservatively), stays within 0.5 s; each sweep starts at n = 512. Residuals
are backward errors computed in FP64 on the CPU from the returned factors. Operations slower than SciPy, or with no
GPU kernels (a CPU fallback), are recorded, not failed (P02 holds the reference CPU timings).
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import numpy as np
import scipy.linalg
import torch
from common import Result, kernel_ok, median_iqr, parse_args, protocol_mode, wanted
from gpu_gemm import cool_down, first_line, kernel_profile

OPS = ("svd", "qr", "eigh", "cholesky", "solve", "lstsq")
SIZES = (1024, 2048, 4096)
BASE_N = 512                 # profiled first, only to seed the kernel-duration projection
TALL_M = (10000, 20000, 40000)
TALL_N = 2048
MAX_RESIDUAL = {"float32": 1e-4, "float64": 1e-10}  # G08 pass (relative)
NRHS = 75                    # right-hand sides for solve and lstsq, as the transition's 75 targets
SLOW_CALL_S = 10.0           # a profiled first call longer than this is reported alone instead of three more calls
CPU_REPEAT_BELOW_S = 5.0     # SciPy calls shorter than this are repeated three times
SMOKE = {"sizes": (64, 128), "base_n": 32, "tall_m": (500, 1000, 2000), "tall_n": 64}


def inputs(op: str, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """FP64 test matrices: Gaussian (svd, qr, solve), symmetric (eigh), SPD (cholesky), tall 2n x n (lstsq)."""
    if op in ("svd", "qr"):
        return [rng.standard_normal((n, n))]
    if op == "eigh":
        x = rng.standard_normal((n, n))
        return [(x + x.T) / 2]
    if op == "cholesky":
        x = rng.standard_normal((n, n))
        return [x @ x.T / n + np.eye(n)]
    if op == "solve":
        return [rng.standard_normal((n, n)), rng.standard_normal((n, NRHS))]
    return [rng.standard_normal((2 * n, n)), rng.standard_normal((2 * n, NRHS))]


def gpu_call(op: str, t: list[torch.Tensor]) -> Callable[[], tuple]:
    linalg = torch.linalg
    calls = {"svd": lambda: tuple(linalg.svd(t[0], full_matrices=False)),
             "qr": lambda: tuple(linalg.qr(t[0])),
             "eigh": lambda: tuple(linalg.eigh(t[0])),
             "cholesky": lambda: (linalg.cholesky(t[0]),),
             "solve": lambda: (linalg.solve(t[0], t[1]),),
             "lstsq": lambda: (linalg.lstsq(t[0], t[1]).solution,)}
    return calls[op]


def scipy_call(op: str, arrays: list[np.ndarray]) -> tuple:
    a = arrays[0]
    if op == "svd":
        return tuple(scipy.linalg.svd(a, full_matrices=False))
    if op == "qr":
        return tuple(scipy.linalg.qr(a, mode="economic"))
    if op == "eigh":
        return tuple(scipy.linalg.eigh(a))
    if op == "cholesky":
        return (scipy.linalg.cholesky(a, lower=True),)
    if op == "solve":
        return (scipy.linalg.solve(a, arrays[1]),)
    return (scipy.linalg.lstsq(a, arrays[1], lapack_driver="gelsy")[0],)  # QR-based, like torch's CUDA driver


def orthogonality(q: np.ndarray) -> float:
    return float(np.linalg.norm(q.T @ q - np.eye(q.shape[1])) / np.sqrt(q.shape[1]))


def residuals(op: str, arrays: list[np.ndarray], out: tuple) -> dict:
    """Relative backward errors in FP64 of the factors of the matrix actually factorised (dtype-rounded input)."""
    fro = np.linalg.norm
    a = arrays[0].astype(np.float64)
    f = [np.asarray(x, dtype=np.float64) for x in out]
    if op == "svd":
        return {"reconstruction": float(fro(a - (f[0] * f[1]) @ f[2]) / fro(a)),
                "orthogonality": max(orthogonality(f[0]), orthogonality(f[2].T))}
    if op == "qr":
        return {"reconstruction": float(fro(a - f[0] @ f[1]) / fro(a)), "orthogonality": orthogonality(f[0])}
    if op == "eigh":  # out = (eigenvalues, eigenvectors) from both libraries
        return {"reconstruction": float(fro(a @ f[1] - f[1] * f[0]) / fro(a)), "orthogonality": orthogonality(f[1])}
    if op == "cholesky":
        return {"reconstruction": float(fro(f[0] @ f[0].T - a) / fro(a))}
    b, x = arrays[1].astype(np.float64), f[0]
    if op == "solve":
        return {"backward_error": float(fro(a @ x - b) / (fro(a) * fro(x) + fro(b)))}
    return {"normal_equations": float(fro(a.T @ (a @ x - b)) / (fro(a) * (fro(a) * fro(x) + fro(b))))}


def diff_vs_scipy(op: str, gpu: tuple, cpu: tuple) -> float:
    """Relative difference of the uniquely defined outputs (QR up to row signs of R)."""
    g = [np.asarray(x, dtype=np.float64) for x in gpu]
    c = [np.asarray(x, dtype=np.float64) for x in cpu]
    if op == "svd":
        return float(np.max(np.abs(g[1] - c[1])) / c[1].max())
    if op == "eigh":
        return float(np.max(np.abs(g[0] - c[0])) / np.max(np.abs(c[0])))
    if op == "qr":
        return float(np.linalg.norm(np.abs(g[1]) - np.abs(c[1])) / np.linalg.norm(c[1]))
    return float(np.linalg.norm(g[0] - c[0]) / np.linalg.norm(c[0]))


def time_gpu(fn: Callable[[], tuple], first_s: float) -> dict:
    """Three synchronised calls after the profiled warm-up; a warm-up longer than SLOW_CALL_S is reported alone."""
    if first_s > SLOW_CALL_S:
        return {"s": median_iqr([first_s]), "timing_note": f"single profiled call (> {SLOW_CALL_S:g} s)"}
    samples = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return {"s": median_iqr(samples)}


def time_scipy(op: str, arrays: list[np.ndarray]) -> tuple[dict, tuple]:
    start = time.perf_counter()
    out = scipy_call(op, arrays)
    samples = [time.perf_counter() - start]
    if samples[0] < CPU_REPEAT_BELOW_S:
        for _ in range(2):
            start = time.perf_counter()
            scipy_call(op, arrays)
            samples.append(time.perf_counter() - start)
    return {"s": median_iqr(samples)}, out


def run_op(op: str, arrays: list[np.ndarray], report: bool) -> tuple[dict, float]:
    """Profile one GPU call (warm-up and longest kernel); if `report`, also time it and compare with SciPy.

    Returns (row, longest kernel in s). With no kernel records (a CPU fallback, or no CUPTI), the whole call bounds
    the longest kernel.
    """
    tensors = [torch.from_numpy(x).cuda() for x in arrays]
    fn = gpu_call(op, tensors)
    start = time.perf_counter()
    stats, value = kernel_profile(fn, top=3)
    first_s = time.perf_counter() - start
    longest = stats["max_kernel_s"] if stats["max_kernel_s"] is not None else first_s
    if not report:
        return {"guard_longest_kernel_ms": round(longest * 1e3, 3)}, longest
    gpu_out = tuple(t.cpu().numpy() for t in value)
    gpu_time = time_gpu(fn, first_s)
    del value, tensors
    torch.cuda.empty_cache()
    cpu_time, cpu_out = time_scipy(op, arrays)
    row = {"gpu": gpu_time | {"kernels": [k["name"] for k in stats["kernels"]], "gpu_activities": stats["activities"],
                              "longest_kernel_ms": round(longest * 1e3, 3)},
           "scipy": cpu_time, "residual_gpu": residuals(op, arrays, gpu_out),
           "residual_scipy": residuals(op, arrays, cpu_out), "diff_vs_scipy": diff_vs_scipy(op, gpu_out, cpu_out),
           "slower_than_scipy": gpu_time["s"]["median"] > cpu_time["s"]["median"],
           "no_gpu_kernels": stats["activities"] == 0}
    return row, longest


def sweep(op: str, dtype: str, sizes: tuple[int, ...], base_n: int, rng: np.random.Generator) -> list[dict]:
    """One operation in one precision over the sizes, each guarded by the previous size's longest kernel."""
    rows: list[dict] = []
    prev: tuple[float, int] | None = None
    for n in (base_n, *sizes):
        if prev is not None and not kernel_ok(prev[0], prev[1], n):
            rows.append({"n": n, "skipped": f"kernel-duration guard: {prev[0] * (n / prev[1]) ** 3:.3f} s projected"})
            break
        arrays = [x.astype(dtype) for x in inputs(op, n, rng)]
        try:
            row, longest = run_op(op, arrays, report=n != base_n)
        except RuntimeError as exc:  # a cuSOLVER/MAGMA failure or a determinism error, recorded per size
            rows.append({"n": n, "error": first_line(exc)})
            break
        finally:
            torch.cuda.empty_cache()
        prev = (longest, n)
        rows.append({"n": n, "base": n == base_n} | row)
    return rows


def tall_svd(ms: tuple[int, ...], n: int, rng: np.random.Generator) -> list[dict]:
    """The m x n FP32 SVD at increasing m; the longest kernel is projected as m^2 (conservative for m >> n)."""
    rows: list[dict] = []
    prev: tuple[float, int] | None = None
    for m in ms:
        if prev is not None and not kernel_ok(prev[0], prev[1], m, power=2.0):
            rows.append({"m": m, "n": n, "skipped": "kernel-duration guard"})
            break
        try:
            row, longest = run_op("svd", [rng.standard_normal((m, n)).astype("float32")], report=m == ms[-1])
        except RuntimeError as exc:
            rows.append({"m": m, "n": n, "error": first_line(exc)})
            break
        finally:
            torch.cuda.empty_cache()
        prev = (longest, m)
        rows.append({"m": m, "n": n} | row)
    return rows


def g08(args: argparse.Namespace) -> None:
    smoke = args.smoke
    sizes = SMOKE["sizes"] if smoke else SIZES
    base_n = SMOKE["base_n"] if smoke else BASE_N
    tall_m = SMOKE["tall_m"] if smoke else TALL_M
    tall_n = SMOKE["tall_n"] if smoke else TALL_N
    params = {"ops": OPS, "sizes": sizes, "base_n": base_n, "tall": {"m": tall_m, "n": tall_n, "dtype": "float32"},
              "nrhs": NRHS, "max_residual": MAX_RESIDUAL, "scipy_lstsq_driver": "gelsy",
              "mode": "protocol (deterministic, IEEE FP32)"}
    with Result(args, "G08", "S2", params) as r:
        cool_down(args, r)
        r.metric("fp32_policy", protocol_mode(True))
        r.metric("preferred_linalg_library", str(torch.backends.cuda.preferred_linalg_library()))
        rng = np.random.default_rng(2026)
        results: dict[str, dict] = {}
        for dtype in ("float32", "float64"):
            results[dtype] = {op: sweep(op, dtype, sizes, base_n, rng) for op in OPS}
        results["tall_svd_float32"] = {"svd": tall_svd(tall_m, tall_n, rng)}
        r.metric("results", results)
        slower = []
        for group, ops in results.items():
            dtype = "float64" if group == "float64" else "float32"
            for op, rows in ops.items():
                for row in rows:
                    label = f"{op}_{group}_" + (f"n{row['n']}" if "m" not in row else f"{row['m']}x{row['n']}")
                    if "error" in row:
                        r.error(f"{label}: {row['error']}")
                    if "residual_gpu" in row:
                        r.check(label, max(row["residual_gpu"].values()), "<=", MAX_RESIDUAL[dtype])
                        if row["slower_than_scipy"] or row["no_gpu_kernels"]:
                            slower.append(label)
        r.metric("slower_than_scipy_or_no_gpu_kernels", slower)


def main() -> int:
    args = parse_args("GPU linear algebra against SciPy (G08)")
    if wanted(args, "G08"):
        g08(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
