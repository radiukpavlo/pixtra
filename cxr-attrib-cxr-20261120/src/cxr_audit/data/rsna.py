"""RSNA Pneumonia Detection Challenge adapter (external cohort A; SPECIFICATION.md §7.3; evaluated at S17 only).

RSNA rows never leave the workstation (CPE-CXR-1); their outcomes are read only after ``FROZEN.json``
(``cxr_audit.provenance.gating``) and their latents only after ``FROZEN_ENCODERS.json``.
"""

from __future__ import annotations

import os
from typing import Any

from cxr_audit._stub import stub


def load_release(binding: str | os.PathLike[str]) -> Any:
    stub("S01", "§7.3 Source adapters and verify-on-mount bindings")


def build_b(**options: Any) -> Any:
    """RSNA reference table B (geometry from the challenge boxes) behind the evaluation-only loader."""

    stub("S17", "§7 Exact schemas, adapters and construction contract")
