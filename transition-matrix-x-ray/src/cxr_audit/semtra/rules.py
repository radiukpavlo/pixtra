"""S14 ``rule-discovery`` and S16 ``rule-certify`` (ADR-0004 decisions 18-21; ``configs/v4/rules.yaml``).

S14: WEDD on the cross-fitted out-of-fold train rows, the candidate ladder L1-L3, the ordered production rulebooks
(:mod:`cxr_audit.semtra.production_rules`), cross-validated certification; then ``FROZEN_RULES.json``.
S16: certification tiers on the pooled validation split (``validation_select`` and ``validation_gate``) with the
seed-17 bundle; requires ``FROZEN_RULES.json`` (``cxr_audit.provenance.gating``).

The no-tautology audit is implemented in :mod:`cxr_audit.semtra.production_rules` and re-exported here.
"""

from __future__ import annotations

from typing import Any

from cxr_audit.semtra.production_rules import (
    TAUTOLOGY_EXCLUSIONS,
    TautologyError,
    check_no_tautology,
)

__all__ = ["TAUTOLOGY_EXCLUSIONS", "TautologyError", "check_no_tautology", "rule_certify", "rule_discovery"]


def rule_discovery(**options: Any) -> Any:
    """S14: production rulebooks for the in-scope heads (core head in all four cells, auxiliary heads in
    ``cnxt_grid``, seed 17); ``--freeze`` writes ``FROZEN_RULES.json``. The label and oracle companions are not built
    yet (:mod:`cxr_audit.stageio.fitting`)."""

    from cxr_audit.stageio.fitting import rule_discovery_stage

    return rule_discovery_stage(**options)


def rule_certify(**options: Any) -> Any:
    """S16: certification tiers on the pooled validation split; ``--freeze`` writes ``FROZEN.json``."""

    from cxr_audit.stageio.evaluation import certify_stage

    return certify_stage(**options)
