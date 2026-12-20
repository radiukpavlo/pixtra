"""Shared existing assertion/union/endpoint rules, with no configuration or I/O."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

CORE = ("alveolar_pattern", "consolidation", "infiltrates")
NEGATIVE_TIERS = ("E2_REPORT_REVIEWED", "E2L_REPORT_LLM", "E2N_NORMAL_STUDY")


def resolve_assertion(assertions: Sequence[Mapping[str, Any]]) -> tuple[Any, str, str | None, Any]:
    if any(a.get("assertion") not in {"present", "absent", "uncertain"} for a in assertions):
        raise ValueError("Unknown finding assertion")
    if any(a["assertion"] == "absent" and a.get("evidence_tier") not in NEGATIVE_TIERS for a in assertions):
        raise ValueError("Negative assertion lacks an admitted explicit negative tier")
    ids = sorted({str(a["finding_id"]) for a in assertions})
    present = [a for a in assertions if a["assertion"] == "present"]
    absent = [a for a in assertions if a["assertion"] == "absent"]
    if present and absent:
        return None, "CONFLICT", None, ids
    selected = present or absent
    if selected:
        tiers = {a["evidence_tier"] for a in selected}
        # All contributing tiers remain in cell provenance; choose the most direct tier.
        order = ("E1_EXISTING_READER", "E2_REPORT_REVIEWED", "E2L_REPORT_LLM", "E2N_NORMAL_STUDY")
        if not tiers.issubset(order):
            raise ValueError("Unsupported PadChest assertion evidence tier")
        return bool(present), "OBSERVED", next(t for t in order if t in tiers), ids
    return None, "UNCERTAIN" if assertions else "NOT_MENTIONED", None, ids


def resolve_union(components: Sequence[tuple[Any, str, str | None, Any]]) -> tuple[Any, str, str | None, Any]:
    """The existing B union precedence and negative-tier choice, without put/QC."""
    states = [cell[1] for cell in components]
    vals = [cell[0] for cell in components]
    ids = [finding for cell in components for finding in cell[3]]
    if "CONFLICT" in states:
        return None, "CONFLICT", None, ids
    if any(s == "OBSERVED" and v is True for s, v in zip(states, vals, strict=True)):
        return True, "OBSERVED", "E2_REPORT_REVIEWED", ids
    if all(s == "OBSERVED" and v is False for s, v in zip(states, vals, strict=True)):
        tiers = {cell[2] for cell in components}
        tier = next(t for t in reversed(NEGATIVE_TIERS) if t in tiers)
        return False, "OBSERVED", tier, ids
    return None, "UNCERTAIN" if "UNCERTAIN" in states else "NOT_MENTIONED", None, ids


def core_endpoint(core_state: str, has_present: bool, inventory_complete: bool) -> tuple[int | None, str]:
    """The existing endpoint rule before the producer's final technical-QC override."""
    value = (None if core_state in {"CONFLICT", "UNCERTAIN"} else
             1 if has_present else 0 if inventory_complete else None)
    state = ("OBSERVED" if value is not None else
             core_state if core_state in {"CONFLICT", "UNCERTAIN"} else "UNCERTAIN")
    return value, state
