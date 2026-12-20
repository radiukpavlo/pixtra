"""Two-fit rehearsal App specification: the REV3 section 3.1 function constants as plain data, and a strict, pure
comparator for a proposed mapping (increment 2a).

Rulings: ``requests/20261025-0119_Codex_integrator_to_Stream2_0109_Q1_Q2_AND_INCREMENT2a_RULINGS.md`` (increment 2a),
REV3 section 3.1 as amended by REV4, and D1 of
``reviews/20261024-1653_Codex_integrator_to_Stream2_rehearsal_e0e22c1_SOURCE_AND_D1_D9_RULINGS.md``.

* **Plain data only.** Importing this module imports no Modal SDK, torch, torchvision or study module, creates no App
  or Function, reads no token or environment variable and looks nothing up. The Modal SDK is not a locked project
  dependency (``uv.lock``), so nothing here introspects or executes an SDK decorator.
* **A specification check, not provider semantics.** :func:`check_function_spec` accepts a proposed mapping only when
  it equals :data:`FUNCTION_SPEC` key for key with exact types: ``True`` is never the integer 1, ``4`` is never
  ``4.0`` and a list is never a tuple. It says nothing about what the provider does with these settings; that needs
  the written provider terms (Q-M1 to Q-M14), which remain unavailable.
* **One single-use representation.** The reviewed intent is ``single_use_containers=True``. The older ``max_inputs=1``
  spelling is an extra key and refuses, as does any other key: a Volume, secret, schedule, exit handler or any setting
  not listed. An unsupported representation is never translated into acceptance.
* **The timing constants are the accepted ones** of :mod:`cxr_audit.cloud.rehearsal_terms` (S, T and D), never copies.
* **No production source allowlist exists.** :data:`SOURCE_ALLOWLIST` stays empty; a candidate import trace
  (:mod:`cxr_audit.cloud.rehearsal_plan`) is never an allowlist.
"""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from cxr_audit.cloud.rehearsal_terms import (
    D_CLIENT,
    S_STARTUP,
    T_EXECUTION,
    refuse_unless,
)

FUNCTION_NAME = "rehearse_fit"
GPU = "L40S"
CPU_CORES = (4.0, 4.0)                  # requested and limited cores
MEMORY_MIB = (16384, 16384)             # requested and limited memory, MiB

FUNCTION_SPEC: Mapping[str, Any] = MappingProxyType({
    "name": FUNCTION_NAME,
    "gpu": GPU,
    "cpu": CPU_CORES,
    "memory": MEMORY_MIB,
    "retries": 0,                       # a setting, not a proof: replacements are bounded only by the provider's N
    "max_containers": 1,
    "min_containers": 0,
    "buffer_containers": 0,
    "scaledown_window": 2,
    "single_use_containers": True,
    "startup_timeout": S_STARTUP,
    "timeout": T_EXECUTION,
})
CLIENT_DEADLINE_S = D_CLIENT            # t0 + D: a client control, never part of a proof (REV3 section 3.5)
SOURCE_ALLOWLIST: tuple[str, ...] = ()  # no production allowlist exists


def _same(value: Any, expected: Any) -> bool:
    if type(value) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(value) == len(expected) and all(_same(v, e) for v, e in zip(value, expected))
    return value == expected


def check_function_spec(spec: Any) -> None:
    """Refuse unless ``spec`` is exactly :data:`FUNCTION_SPEC`: the same keys, and each value of the same type and
    value. A pure check of a proposed mapping; it reads nothing else and proves nothing about the provider."""
    refuse_unless(isinstance(spec, Mapping), "app_spec_invalid", "the specification is not a mapping")
    refuse_unless(set(spec) == set(FUNCTION_SPEC), "app_spec_mismatch",
                  "the specification has missing or extra settings")
    for key, expected in FUNCTION_SPEC.items():
        refuse_unless(_same(spec[key], expected), "app_spec_mismatch", f"{key} is not the reviewed value")


def spec_record() -> dict:
    """The specification as plain JSON values (tuples as lists), for a plan report."""
    return {key: list(value) if type(value) is tuple else value for key, value in FUNCTION_SPEC.items()}


__all__ = [
    "CLIENT_DEADLINE_S",
    "CPU_CORES",
    "FUNCTION_NAME",
    "FUNCTION_SPEC",
    "GPU",
    "MEMORY_MIB",
    "SOURCE_ALLOWLIST",
    "check_function_spec",
    "spec_record",
]
