"""Result schema of the preliminary run (Codex review G2 M1, M2; PI FINAL 20261118-1110 Q-M1).

* M1: preliminary results report estimates with 95 % intervals only: no criterion or success booleans and no
  p-values. Separately requested permutation controls stay, under the key ``permutation_control_diagnostics``,
  which is the only place where a p-value key is allowed.
* M2: no key anywhere contains "gate" (any case).

``adapt`` turns a result JSON of a reused pilot 01 step (s04-s10) into the preliminary form: it drops p-value and
criterion keys and renames keys that contain "gate". ``validate_result`` is the recursive check applied to every
preliminary result JSON before it is written (``write_result``). Nothing here imports torch.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

LABEL = "preliminary, single seed, development-stage"
DIAGNOSTICS = "permutation_control_diagnostics"

GATE = re.compile("gate", re.IGNORECASE)
PVALUE = re.compile(r"(^|_)p(_|$)|p_?value", re.IGNORECASE)
CRITERION = re.compile(r"success|superiority|lower_bound_gt|declared_better|ci_excludes|significan|^bh_",
                       re.IGNORECASE)

# Renames at the preliminary boundary. The pilot's rule "gate" is the one-time rule check on the in-train `gate`
# role (its inner "validation_*" fields refer to that train role, not to any validation split).
RULE_ADMISSION = "rule_admission_train_role"
RENAMES = {"gate": RULE_ADMISSION}
PREFIX_RENAMES = (("gate_replay", "select_role_replay"), ("gate_", "admission_"))
INNER_PREFIX_RENAMES = {RULE_ADMISSION: (("validation_", "train_role_"),)}
# ordinary words that contain the substring (pilot 01 s10 writes "family_aggregate")
WORD_RENAMES = ((re.compile("aggregate", re.IGNORECASE), "combined"),)


class SchemaError(ValueError):
    pass


def rename_key(key: str, parent: str = "") -> str:
    k = RENAMES.get(key, key)
    for old, new in PREFIX_RENAMES:
        if k.lower().startswith(old):
            k = new + k[len(old):]
            break
    for old, new in INNER_PREFIX_RENAMES.get(parent, ()):
        if k.startswith(old):
            k = new + k[len(old):]
    for pat, new in WORD_RENAMES:
        k = pat.sub(new, k)
    return GATE.sub("admission", k)


def is_dropped(key: str) -> bool:
    return bool(PVALUE.search(key) or CRITERION.search(key))


def _norm(path: str) -> str:
    return re.sub(r"\[\d+\]", "[]", path)


def adapt(obj: Any, report: dict | None = None, *, _path: str = "", _parent: str = "", _diag: bool = False) -> Any:
    """Preliminary copy of ``obj``. ``report`` (if given) collects {"dropped": set, "renamed": set of (old, new)}."""
    if report is not None:
        report.setdefault("dropped", set())
        report.setdefault("renamed", set())
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            k = str(k)
            if not _diag and is_dropped(k):
                if report is not None:
                    report["dropped"].add(_norm(f"{_path}/{k}"))
                continue
            nk = rename_key(k, _parent)
            if nk != k and report is not None:
                report["renamed"].add((k, nk))
            if nk in out:
                raise SchemaError("key collision after renaming")
            out[nk] = adapt(v, report, _path=f"{_path}/{nk}", _parent=nk, _diag=_diag or nk == DIAGNOSTICS)
        return out
    if isinstance(obj, (list, tuple)):
        return [adapt(v, report, _path=f"{_path}[{i}]", _parent=_parent, _diag=_diag) for i, v in enumerate(obj)]
    return obj


def validate_keys(obj: Any, _path: str = "") -> None:
    """M2: reject any key containing "gate" (case-insensitive), at any depth."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if GATE.search(str(k)):
                raise SchemaError(f"key containing 'gate' at {_norm(_path)}/<key>")
            validate_keys(v, f"{_path}/{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            validate_keys(v, f"{_path}[{i}]")


def validate_result(obj: Any, _path: str = "", _diag: bool = False) -> None:
    """M1 + M2: no "gate" key anywhere; no p-value or criterion key outside ``permutation_control_diagnostics``."""
    validate_keys(obj)
    _validate_m1(obj, _path, _diag)


def _validate_m1(obj: Any, path: str, diag: bool) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            k = str(k)
            if not diag and is_dropped(k):
                raise SchemaError(f"p-value or criterion key outside {DIAGNOSTICS} at {_norm(path)}/{k}")
            _validate_m1(v, f"{path}/{k}", diag or k == DIAGNOSTICS)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _validate_m1(v, f"{path}[{i}]", diag)


def write_result(path: str | os.PathLike, obj: Any) -> None:
    """Validate, then write atomically (cxr_pilot.common.write_json: temporary file and rename)."""
    from .common import write_json
    validate_result(obj)
    write_json(path, obj)


def validate_tree(root: str | os.PathLike) -> list[str]:
    """Validate every *.json under ``root``; returns the relative paths checked. Raises SchemaError on the first
    offending file (its relative path is named; result trees hold no identifiers in file names)."""
    import json
    root = Path(root)
    done = []
    for f in sorted(root.rglob("*.json")):
        rel = f.relative_to(root).as_posix()
        try:
            validate_result(json.loads(f.read_text(encoding="utf-8")))
        except SchemaError as exc:
            raise SchemaError(f"{rel}: {exc}") from None
        done.append(rel)
    return done
