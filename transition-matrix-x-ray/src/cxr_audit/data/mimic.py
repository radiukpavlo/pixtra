"""MIMIC family (external cohort B; SPECIFICATION.md §4.6 "Deferred external cohort B (MIMIC family)").

Workstation only, never in any cloud (PhysioNet DUA). Frozen bundles only (all 20 full-train encoders). Inclusion
requires credentialing and the signed agreements for MIMIC-CXR-JPG 2.1.0, MIMIC-CXR 2.1.0, Chest ImaGenome 1.0.0 and
MS-CXR 1.1.0 by 2026-11-06, and S18 finished before the S19 results freeze (ADR-0004 decision 28); otherwise MIMIC is
reported as ``BLOCKED_DATA_ACCESS``/``NE`` and moves to a follow-up paper. The pipeline is built and
tested on synthetic fixtures before access.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cxr_audit._stub import stub

ACCESS_CUTOFF = "2026-11-06"


def select_patients(ids: Sequence[str], n: int, salt: str) -> list[str]:
    """Label-blind, deterministic patient sample (salted SHA-256 rank); the signature takes no labels."""

    stub("S18", "§4.6 Deferred external cohort B (MIMIC family)")


def mimic_stage(**options: Any) -> Any:
    """S18 ``mimic``: frozen bundles on the MIMIC sample (workstation only)."""

    stub("S18", "§4.6 Deferred external cohort B (MIMIC family)")
