#!/usr/bin/env python3
"""Qualify the CXR-TRANS-AUDIT execution container (docs/EXECUTION_ENVIRONMENT_SPEC.md 3.0.0, checks C10-C14, C17, C19).

Default command of the Compose service `cxr`:
    docker compose run --rm cxr
which runs:
    python scripts/verify_environment.py --out artifacts/environment/verify.json --workers 6

Writes only an environment report and never reads cohort data. Exits with status 1 if a required check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

# cuBLAS requires this before CUDA initialises whenever deterministic algorithms are enabled.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import psutil
import torch
import torchvision
from threadpoolctl import threadpool_info

# Update these if DEC-2 selects a Blackwell GPU (cu130 lock).
EXPECTED = {"python": (3, 12), "torch": "2.14.0", "torchvision": "0.29.0", "cuda": "12.6"}
REQUIRED_MOUNTS = ("/workspace", "/workspace/data", "/workspace/artifacts", "/cache")


class TinyDataset(torch.utils.data.Dataset):
    """Top-level dataset whose items are large enough to pass through /dev/shm between workers."""

    def __len__(self) -> int:
        return 64

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.full((3, 256, 256), float(index))


def cpu_name() -> str | None:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            return next((ln.split(":", 1)[1].strip() for ln in fh if ln.startswith("model name")), None)
    except OSError:
        return None


def shm_gib() -> float | None:
    try:
        stat = os.statvfs("/dev/shm")
        return round(stat.f_frsize * stat.f_blocks / 2**30, 2)
    except OSError:
        return None


def git_state(repo: str = "/workspace") -> dict:
    if shutil.which("git") is None:
        return {"available": False}
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    # --no-optional-locks: never refresh .git/index from inside the container (env §13, concurrent Git writers).
    status = subprocess.run(["git", "--no-optional-locks", "-C", repo, "status", "--porcelain"],
                            capture_output=True, text=True, check=False)
    return {
        "commit": head.stdout.strip() or None,
        "dirty": bool(status.stdout.strip()),
        "error": (head.stderr or status.stderr).strip() or None,
    }


def nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    query = "--query-gpu=name,driver_version,memory.total,memory.used,compute_cap"
    out = subprocess.run([exe, query, "--format=csv,noheader"], capture_output=True, text=True, check=False)
    return (out.stdout or out.stderr).strip()


def force_ieee_fp32() -> str:
    """Make FP32 mean IEEE FP32 on Ampere and newer GPUs; a no-op on Pascal, which has no TF32.

    Uses either the fp32_precision API (PyTorch >= 2.9) or the legacy allow_tf32 flags, never both.
    """
    if hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        return "fp32_precision=ieee"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return "allow_tf32=False"


def kernels_for(major: int, minor: int, arch_list: list[str]) -> bool:
    """True if the wheel ships GPU code this device can run.

    CUDA binaries for sm_XY run on devices of the same major version X with minor >= Y, so the cu126
    wheels' sm_60 code serves compute capability 6.1 (GTX 1080). Architecture-specific targets such as
    sm_90a run only on their exact capability.
    """
    for arch in arch_list:
        if not arch.startswith("sm_"):
            continue
        code = arch[3:]
        digits = code.rstrip("af")
        if len(digits) < 2 or not digits.isdigit():
            continue
        arch_major, arch_minor = int(digits[:-1]), int(digits[-1])
        if arch_major == major and (arch_minor == minor if digits != code else arch_minor <= minor):
            return True
    return False


def train_digest(seed: int, steps: int = 2) -> str:
    """SHA-256 of ResNet-50 parameters after seeded FP32 training steps at 512 px."""
    torch.manual_seed(seed)
    model = torchvision.models.resnet50(weights=None, num_classes=4).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    x = torch.rand(2, 3, 512, 512, device="cuda")
    y = (torch.rand(2, 4, device="cuda") > 0.5).float()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.binary_cross_entropy_with_logits(model(x), y).backward()
        opt.step()
    digest = hashlib.sha256()
    for p in model.parameters():
        digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def dataloader_workers(workers: int) -> str:
    """Start workers as the pipeline will; a failure here usually means /dev/shm is too small."""
    try:
        loader = torch.utils.data.DataLoader(TinyDataset(), batch_size=8, num_workers=workers)
        items = sum(int(batch.shape[0]) for batch in loader)
        return f"ok: {items} items through {workers} workers"
    except (OSError, RuntimeError) as exc:
        return f"failed: {exc}"


def synthetic_throughput(batch: int, iters: int = 10) -> float | str:
    """Synthetic training images/s at 512 px: a planning signal, not the M5 probe."""
    try:
        model = torchvision.models.resnet50(weights=None, num_classes=4).cuda().train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.rand(batch, 3, 512, 512, device="cuda")
        y = torch.zeros(batch, 4, device="cuda")
        for i in range(iters + 2):
            if i == 2:
                torch.cuda.synchronize()
                start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.binary_cross_entropy_with_logits(model(x), y).backward()
            opt.step()
        torch.cuda.synchronize()
        return round(batch * iters / (time.perf_counter() - start), 1)
    except torch.cuda.OutOfMemoryError:
        return "out_of_memory"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="write the JSON report to this path")
    parser.add_argument("--workers", type=int, default=6, help="DataLoader workers to test (0 = skip)")
    parser.add_argument("--bench", type=int, default=0, metavar="BATCH", help="add a synthetic throughput figure")
    args = parser.parse_args()

    report: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "kernel": platform.release(),
        "in_container": os.path.exists("/.dockerenv"),
        "host": {
            "cpu": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
            "swap_gib": round(psutil.swap_memory().total / 2**30, 1),
            "shm_gib": shm_gib(),
        },
        "mounts": {path: os.path.ismount(path) for path in REQUIRED_MOUNTS},
        "git": git_state(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "nvidia_smi": nvidia_smi(),
        "blas": threadpool_info(),
        "env": {k: os.environ.get(k) for k in (
            "PYTHONHASHSEED", "PYTHONUTF8", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")},
    }
    checks: dict[str, bool] = {
        "python_3_12": sys.version_info[:2] == EXPECTED["python"],
        "linux": platform.system() == "Linux",
        "in_container": report["in_container"],
        "volumes_mounted": all(report["mounts"].values()),
        "shm_at_least_4_gib": (report["host"]["shm_gib"] or 0) >= 4,
        "torch_version": torch.__version__.split("+")[0] == EXPECTED["torch"],
        "torchvision_version": torchvision.__version__.split("+")[0] == EXPECTED["torchvision"],
        "cuda_runtime": (torch.version.cuda or "").startswith(EXPECTED["cuda"]),
        "cuda_available": torch.cuda.is_available(),
    }
    if args.workers > 0:
        report["dataloader"] = dataloader_workers(args.workers)
        checks["dataloader_workers"] = report["dataloader"].startswith("ok")
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        report.update({
            "device": props.name,
            "capability": f"{major}.{minor}",
            "total_memory_gib": round(props.total_memory / 2**30, 2),
            "arch_list": torch.cuda.get_arch_list(),
            "fp32_policy": force_ieee_fp32(),
        })
        checks["kernels_for_this_gpu"] = kernels_for(major, minor, torch.cuda.get_arch_list())
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            first, second = train_digest(17), train_digest(17)
            checks["deterministic_training_step"] = first == second
            report["determinism_digest"] = first
        except RuntimeError as exc:  # an operation without a deterministic CUDA implementation
            checks["deterministic_training_step"] = False
            report["determinism_error"] = str(exc)
        report["peak_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if args.bench:
            report["synthetic_images_per_s"] = synthetic_throughput(args.bench)
    report["checks"] = checks
    report["passed"] = all(checks.values())
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
