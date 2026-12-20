"""Configuration loading and per-section hashing (``configs/`` v3 base plus the ``configs/v4/`` overlay).

The v3 files under ``configs/`` stay the base and are never edited; ``configs/v4/*.yaml`` hold the ADR-0004 values.
Every frozen value changes only through a dated row in ``protocol/amendments.md``.

Hashes use canonical JSON (sorted keys, no whitespace, UTF-8, NaN forbidden), so a value that is not plain JSON
(an unquoted YAML date, for example) fails loudly instead of hashing differently on another machine.
Standard library plus PyYAML only: the Modal local entrypoint imports this module under ``uvx``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cxr_audit.provenance.hashing import sha256_file, sha256_json

REPO_ENV = "CXR_AUDIT_REPO"
V4_CONFIG_NAMES = ("study_v4", "rules", "models", "pretraining", "finetune", "cloud", "audits", "gates")


def repo_root() -> Path:
    """Repository root: ``$CXR_AUDIT_REPO`` (Modal image, Colab) or the checkout that contains ``src/cxr_audit``."""

    override = os.environ.get(REPO_ENV)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2]


def v4_config_path(name: str, root: Path | None = None) -> Path:
    if name not in V4_CONFIG_NAMES:
        raise KeyError(f"unknown v4 configuration {name!r}; expected one of {V4_CONFIG_NAMES}")
    return (root or repo_root()) / "configs" / "v4" / f"{name}.yaml"


def load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    import yaml  # PyYAML; a project dependency and `--with pyyaml` under uvx

    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a mapping at the top level")
    return data


def load_v4(name: str, root: Path | None = None) -> dict[str, Any]:
    return load_yaml(v4_config_path(name, root))


def section_hashes(cfg: Mapping[str, Any]) -> dict[str, str]:
    """SHA-256 of the canonical JSON of every top-level section."""

    return {str(key): sha256_json(value) for key, value in sorted(cfg.items())}


def config_record(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Byte hash and per-section content hashes of one configuration file (for fit records and manifests)."""

    cfg = load_yaml(path)
    return {"path": Path(path).as_posix(), "sha256_bytes": sha256_file(path), "sha256_content": sha256_json(cfg),
            "sections": section_hashes(cfg)}
