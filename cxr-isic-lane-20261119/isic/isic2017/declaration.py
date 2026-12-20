"""THE single not-run declaration of seed 2-3 fits (register row l.144; PI FINAL 20261119-1526; integrator
20261119-144500Z rulings 1(4) and 5 and addendum 20261119-144800Z). Row l.144 allows ONE declaration that the
unfinished seed 2-3 fits are not run. It is one file per study, ``<root>/logs/declarations/NOT_RUN_DECLARATION.json``,
written exclusively: a second declaration is refused. It covers every seed 2-3 fit unfinished at its UTC (seeds 2
and 3 together), and every pending or running seed 2-3 job is cancelled with it. After it, no seed 2-3 job is
submitted or started (``submit_packed.py``, ``fit_pack.sbatch``). Two authors, never both:

* the cap monitor (``isic/scripts/cap_monitor.py``) when the study reaches the 96 node-hour cap: basis ``CAP_BASIS``
  (measured node-hours from sacct plus the projection and the remaining ceilings only); its ``evidence`` carries
  those numbers and the projection's sha256;
* the integrator (``cap_monitor.py declare``): basis ``INTEGRATOR_BASIS`` (elapsed time and projected finish only).

Neither reads a training metric, loss, score or any log content. The validation pass copies the file's sha256, UTC,
author and basis into its ``sensitivity_seeds`` block and labels the covered fits ``not_run_declared``. Standard
library only.

File (JSON)::

    {"schema": "isic2017.not_run_declaration/2", "utc": "2026-11-23T10:00:00Z",
     "declared_by": "cap monitor (ISIC code lane)", "basis": CAP_BASIS, "seeds": [2, 3],
     "evidence": {"used_before": ..., "used_packed": ..., "remaining": ..., "non_fit": ..., "committed": ...,
                  "cap": 96.0, "projection_sha256": "...", "cancelled_jobs": [...]},
     "note": "..."}

``evidence`` is required with ``CAP_BASIS`` and optional otherwise; ``note`` is optional free text; any other key is
refused. Exploratory, not pre-registered.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

SCHEMA = "isic2017.not_run_declaration/2"
FILE_NAME = "NOT_RUN_DECLARATION.json"
CAP_BASIS = "measured node-hours (sacct) plus the projection and the remaining ceilings only"
INTEGRATOR_BASIS = "elapsed time and projected finish only"
BASES = (CAP_BASIS, INTEGRATOR_BASIS)
SEEDS = [2, 3]
KEYS = {"schema", "utc", "declared_by", "basis", "seeds", "evidence", "note"}
REQUIRED = {"schema", "utc", "declared_by", "basis", "seeds"}
CAP_EVIDENCE = ("used_before", "used_packed", "remaining", "non_fit", "committed", "cap")
UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class DeclarationError(ValueError):
    """The declaration is missing, unreadable, malformed, or a second one."""


def path(root: str | Path) -> Path:
    """The one declaration file of the study."""
    return Path(root) / "logs" / "declarations" / FILE_NAME


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise DeclarationError(f"duplicate keys {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


def check(body: dict) -> dict:
    """Validates a declaration body (module docstring); returns it; raises DeclarationError."""
    if not isinstance(body, dict) or body.get("schema") != SCHEMA:
        raise DeclarationError(f"not a {SCHEMA} declaration")
    extra = set(body) - KEYS
    if extra or not REQUIRED <= set(body):
        raise DeclarationError(f"the keys must be {sorted(REQUIRED)} (evidence, note optional); extra {sorted(extra)}")
    if not isinstance(body["utc"], str) or not UTC_RE.match(body["utc"]):
        raise DeclarationError(f"utc must be YYYY-MM-DDTHH:MM:SSZ, not {body['utc']!r}")
    if not isinstance(body["declared_by"], str) or not body["declared_by"].strip():
        raise DeclarationError("declared_by must name the declaring party")
    if body["basis"] not in BASES:
        raise DeclarationError(f"the basis must be exactly one of {list(BASES)}")
    if body["seeds"] != SEEDS:
        raise DeclarationError(f"seeds must be {SEEDS}: the one declaration covers every seed 2-3 fit")
    ev = body.get("evidence")
    if body["basis"] == CAP_BASIS:
        if not isinstance(ev, dict) or not isinstance(ev.get("projection_sha256"), str) or any(
                isinstance(ev.get(k), bool) or not isinstance(ev.get(k), (int, float))
                or not math.isfinite(ev[k]) for k in CAP_EVIDENCE):
            raise DeclarationError(f"a cap declaration carries evidence {list(CAP_EVIDENCE)} and projection_sha256")
    elif ev is not None and not isinstance(ev, dict):
        raise DeclarationError("evidence must be an object")
    if "note" in body and not isinstance(body["note"], str):
        raise DeclarationError("note must be text")
    return body


def load(p: str | Path) -> dict:
    """Reads and validates the declaration file; returns {"file", "sha256", "utc", "declared_by", "basis", "seeds",
    "evidence"}."""
    p = Path(p)
    try:
        raw = p.read_bytes()
        body = json.loads(raw, object_pairs_hook=_no_duplicates)
    except (OSError, ValueError) as exc:
        raise DeclarationError(f"{p.name}: cannot be read as JSON: {exc}") from None
    check(body)
    return {"file": p.name, "sha256": hashlib.sha256(raw).hexdigest(), "utc": body["utc"],
            "declared_by": body["declared_by"], "basis": body["basis"], "seeds": body["seeds"],
            "evidence": body.get("evidence")}


def exists(root: str | Path) -> bool:
    return path(root).exists()


def write(root: str | Path, utc: str, declared_by: str, basis: str, evidence: dict | None = None,
          note: str = "") -> dict:
    """Writes THE declaration exclusively; a second one is refused (DeclarationError). Returns ``load`` of it."""
    body = check({"schema": SCHEMA, "utc": utc, "declared_by": declared_by, "basis": basis, "seeds": list(SEEDS),
                  **({"evidence": evidence} if evidence is not None else {}), **({"note": note} if note else {})})
    p = path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(p, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(body, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    except FileExistsError:
        raise DeclarationError(f"a not-run declaration exists already ({p.name}): row l.144 allows one only") from None
    return load(p)
