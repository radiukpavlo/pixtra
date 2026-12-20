"""Colab (Google AI Pro) helpers: the S08 L4 runtimes and the synthetic-code sandbox (ADR-0004 decision 35).

Since decision 35 the cross-fitted fine-tunes (S08) and the hardware-bridge fits run on a Colab **L4, pinned, no
fallback**, reading CPE-CXR-1 data from the private Drive folder ``MyDrive/cxr-audit/`` (``cxr_audit.cloud.allowlist``);
:func:`require_study_gpu` refuses any other runtime, and :func:`cxr_audit.cloud.budget.check_colab_wave` checks the
compute units before each wave. ``notebooks/colab_sandbox.ipynb`` still runs the S04 checks on synthetic tensors on
any cu126-capable GPU. CheXpert images and canvases, ``validation_gate``, ``test``, RSNA and MIMIC never go to Colab or
Drive. ``cloud/colab_ledger.csv`` records every upload, download, deletion, wave, fit and sandbox session.
Standard library at import time; torch is imported lazily.
"""

from __future__ import annotations

import os
import platform
import subprocess
from collections.abc import Mapping
from typing import Any

from cxr_audit.cloud.budget import (
    COLAB_ACTIONS,
    COLAB_LEDGER_COLUMNS,
    COLAB_ROUTES,
    append_ledger,
    ensure_ledger,
)

STUDY_GPU = "NVIDIA L4"              # nvidia-smi name; every Colab study fit runs on it (decision 35)
SANDBOX_GPU = ""                     # the sandbox accepts any GPU name (T4, L4 or A100; G4 has no cu126 kernels)
EXPECTED_GPU = SANDBOX_GPU
EXPECTED_PYTHON = "3.12"
SESSION_ACTIONS = ("run_started", "run_completed")


class WrongRuntime(RuntimeError):
    """The Colab runtime is not the pinned study GPU; no study fit may start."""


def gpu_names(nvidia_smi_csv: str) -> list[str]:
    """GPU names from ``nvidia-smi --query-gpu=name,... --format=csv,noheader`` output (first field per line)."""

    return [line.split(",")[0].strip() for line in nvidia_smi_csv.splitlines() if line.strip()]


def runtime_check(expected_gpu: str = EXPECTED_GPU, expected_python: str = EXPECTED_PYTHON) -> dict[str, Any]:
    """GPU names (``nvidia-smi``), Python version and CUDA visibility; ``ok`` is False on any mismatch.

    A non-empty ``expected_gpu`` must equal every GPU name exactly (``"NVIDIA L4"`` never matches ``"NVIDIA L40S"``)."""

    report: dict[str, Any] = {"python": platform.python_version()}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        out = ""
    report["gpu"] = out or None
    names = gpu_names(out)
    report["gpu_names"] = names
    try:
        import torch

        report["torch"] = torch.__version__
        report["cuda_visible"] = bool(torch.cuda.is_available())
    except ImportError:
        report["torch"] = None
        report["cuda_visible"] = None
    gpu_ok = bool(names) and (not expected_gpu or all(n == expected_gpu for n in names))
    report["ok"] = bool(gpu_ok and report["python"].startswith(expected_python) and report["cuda_visible"] is not False)
    return report


def require_study_gpu(report: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Refuse every study fit under the late-18-Oct PI decision (HG-11 lapsed)."""
    raise WrongRuntime("Colab study use is prohibited; S08 runs on Modal L40S")


def append_session_row(ledger_path: str | os.PathLike[str], *, action: str, run_id: str, gpu: str,
                       compute_units: str = "", route: str = "", note: str = "synthetic sandbox") -> dict[str, str]:
    """Append a ``run_started`` or ``run_completed`` session row to ``cloud/colab_ledger.csv``."""

    if action not in SESSION_ACTIONS:
        raise ValueError(f"a session row is one of {SESSION_ACTIONS}, not {action!r}")
    if route and route not in COLAB_ROUTES:
        raise ValueError(f"route is one of {COLAB_ROUTES}, not {route!r} (decision 36)")
    row = {"action": action, "run_id": run_id, "gpu": gpu, "route": route, "compute_units": compute_units, "note": note}
    ensure_ledger(ledger_path, COLAB_LEDGER_COLUMNS)
    append_ledger(ledger_path, [row], COLAB_LEDGER_COLUMNS, COLAB_ACTIONS)
    return row
