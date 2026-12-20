"""Read and validate the frozen semantic registry (SPEC 6; no inferred fields)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from cxr_audit.config import repo_root


def load_registry(*, path: str | Path | None = None) -> dict[str, Any]:
    source = Path(path) if path is not None else repo_root() / "registry/semantic_registry.yaml"
    registry = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(registry, dict) or registry.get("registry_version") != "4.0.0":
        raise ValueError("Expected the version 4.0.0 semantic registry")
    features = registry.get("features", [])
    names = [f["name"] for f in features]
    if len(names) != 75 or len(set(names)) != 75 or len(registry.get("metadata_columns", {})) != 23:
        raise ValueError("Registry must have 75 unique features and 23 metadata columns")
    return registry


def display_fields(registry: dict[str, Any], feature: str) -> tuple[Any, Any, Any]:
    matches = [f for f in registry["features"] if f["name"] == feature]
    if len(matches) != 1:
        raise KeyError("Feature is not uniquely registered")
    item = matches[0]
    required = ("display_name", "display_unit", "display_levels")
    if not all(key in item for key in required):
        raise ValueError("Feature has no frozen rule-display contract")
    return tuple(item[key] for key in required)


def allowed_evidence(feature: dict[str, Any], cohort: str) -> frozenset[str]:
    """Cohort-specific admitted sources; UNSUPPORTED is not an evidence tier."""
    sources = feature["evidence_sources"].get(cohort, "UNSUPPORTED")
    if sources == "UNSUPPORTED":
        return frozenset()
    if not isinstance(sources, list) or not all(isinstance(t, str) for t in sources):
        raise ValueError("Malformed cohort evidence sources")
    return frozenset(sources)
