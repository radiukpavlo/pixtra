"""Read-only stage-start code gate (SOP-05 section 2); no checkout repair or bypass."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cxr_audit.provenance.manifest import git_state
from cxr_audit.provenance.status import utc_now


def require_clean_checkout() -> dict[str, Any]:
    """Require an actual clean checkout at a known commit before source access.

    Reuse the frozen Git inspector; do not guess clean status when Git fails.
    A detached clean commit is valid. All S01 modes, including schemas, are gated.
    """
    # A config-root override must not let another clean clone bless this code.
    state = git_state(Path(__file__).resolve().parents[3])
    if (not isinstance(state, dict) or state.get("dirty") is not False
            or not isinstance(state.get("commit"), str)
            or re.fullmatch(r"[0-9a-f]{40}", state["commit"]) is None):
        raise PermissionError("SOP-05 requires a clean checkout at a verified Git commit before source access")
    return dict(state)

@dataclass(frozen=True)
class CodeExecution:
    """Entry code identity only; not a complete SOP-05 stage record."""

    stage: str
    run_id: str
    code_commit: str
    started_utc: str = field(default_factory=utc_now)

    def require_unchanged(self) -> None:
        state = require_clean_checkout()
        if state["commit"] != self.code_commit:
            raise PermissionError("SOP-05 executing commit changed during stage construction")

    def record(self) -> dict[str, Any]:
        self.require_unchanged()
        return {"schema": "cxr_audit.code_execution/1", "scope": "code_identity_only",
                "stage": self.stage, "run_id": self.run_id, "code_commit": self.code_commit,
                "dirty": False, "started_utc": self.started_utc, "recorded_utc": utc_now()}
