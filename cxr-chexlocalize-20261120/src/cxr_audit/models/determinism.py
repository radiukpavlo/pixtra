"""Seeds, deterministic algorithms and strict IEEE FP32 (ADR-0004 decision 6; SPECIFICATION.md §14.2-14.3).

:func:`configure_determinism` must run before the first CUDA call of the process (``CUBLAS_WORKSPACE_CONFIG`` is
read when cuBLAS initialises). TF32 is disabled through the legacy flags and the float32 matmul precision is
``highest``; torch 2.14 also exposes the newer ``fp32_precision`` attributes, which :func:`numeric_environment`
records so a fit record shows both views. No bf16 is used anywhere (ADR-0004 decision 31).

:func:`numeric_environment` reports torch, CUDA, cuDNN, the GPU name and UUID, and the precision flags. It touches
CUDA only when asked about a CUDA device, so CPU tests never create a GPU context.
"""

from __future__ import annotations

import os
import random
from typing import Any

import torch

CUBLAS_WORKSPACE = ":4096:8"


def configure_determinism(seed: int, *, warn_only: bool = False) -> dict[str, Any]:
    """Seed Python, NumPy and torch; deterministic algorithms; cuDNN benchmark off; TF32 off; returns the flags."""

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:  # pragma: no cover - numpy is a project dependency
        pass
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return precision_flags()


def precision_flags() -> dict[str, Any]:
    flags: dict[str, Any] = {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    for name, getter in (("fp32_precision", lambda: torch.backends.fp32_precision),
                         ("cuda_matmul_fp32_precision", lambda: torch.backends.cuda.matmul.fp32_precision),
                         ("cudnn_fp32_precision", lambda: torch.backends.cudnn.fp32_precision)):
        try:
            flags[name] = getter()
        except (AttributeError, RuntimeError):
            flags[name] = None
    return flags


def ieee_fp32(flags: dict[str, Any] | None = None) -> bool:
    """True when TF32 is off for matmul and cuDNN and the matmul precision is ``highest``."""

    f = flags or precision_flags()
    return (f["cuda_matmul_allow_tf32"] is False and f["cudnn_allow_tf32"] is False
            and f["float32_matmul_precision"] == "highest")


def numeric_environment(device: str | torch.device = "cpu") -> dict[str, Any]:
    """Versions, precision flags and (for CUDA devices) the GPU name, UUID, capability and driver."""

    dev = torch.device(device)
    env: dict[str, Any] = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": str(dev),
        "num_threads": torch.get_num_threads(),
        "flags": precision_flags(),
    }
    try:
        import torchvision

        env["torchvision"] = torchvision.__version__
    except ImportError:  # pragma: no cover
        env["torchvision"] = None
    if dev.type == "cuda":
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        env.update({
            "cudnn": torch.backends.cudnn.version(),
            "gpu_name": props.name,
            "gpu_uuid": str(getattr(props, "uuid", "")) or None,
            "gpu_capability": f"{props.major}.{props.minor}",
            "gpu_total_memory_bytes": int(props.total_memory),
        })
        try:
            import pynvml

            pynvml.nvmlInit()
            env["nvidia_driver"] = pynvml.nvmlSystemGetDriverVersion()
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001 - telemetry only; absence is recorded, not fatal
            env["nvidia_driver"] = None
    return env


def env_verify(**options: Any) -> Any:
    """S00 ``env-verify``: environment qualification on the workstation, Modal and Colab.

    SPECIFICATION.md §14.2 "Provenance requirements" (and docs/EXECUTION_ENVIRONMENT_SPEC.md). The current
    workstation implementation is ``scripts/verify_environment.py``; it is ported here with the v4 device matrix.
    """

    from cxr_audit._stub import stub

    stub("S00", "§14.2 Provenance requirements")
