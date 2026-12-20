"""D54 S05 recipe lock, independent of the partition freeze chain; standard library plus PyYAML."""

from __future__ import annotations

import copy
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

from cxr_audit.config import load_v4, repo_root
from cxr_audit.provenance.hashing import is_sha256, sha256_file, sha256_json
from cxr_audit.provenance.manifest import git_state
from cxr_audit.provenance.status import utc_now, write_json_atomic

MARKER = "protocol/S05_RECIPE_LOCK.json"
SCHEMA = "cxr_audit.s05_recipe_lock/1"
S05_CODE = (
    "src/cxr_audit/train/pretrain.py", "src/cxr_audit/train/pretrain_core.py",
    "src/cxr_audit/train/pretrain_data.py", "src/cxr_audit/train/checkpoint.py",
    "src/cxr_audit/train/pretrain_loop.py",
    "src/cxr_audit/train/recipe_lock.py", "src/cxr_audit/train/pretrain_probe.py",
    "src/cxr_audit/models/backbones.py", "src/cxr_audit/models/heads.py",
    "src/cxr_audit/models/factory.py", "src/cxr_audit/models/determinism.py",
    "src/cxr_audit/data/canvas.py", "src/cxr_audit/data/chexpert.py",
    "src/cxr_audit/data/chexpert_cache.py", "src/cxr_audit/config.py",
    "src/cxr_audit/data/chexpert_qc.py",
    "src/cxr_audit/provenance/hashing.py", "src/cxr_audit/provenance/status.py",
    "src/cxr_audit/provenance/manifest.py",
)
PROBE_CODE = tuple(p for p in S05_CODE if "/models/" in p or p.endswith(("pretrain_core.py", "pretrain_probe.py", "/config.py")))
BATCH_RULE = "largest_divisor_of_64_that_fits_8_gib_measured_at_s04"
CACHE_ROOT = "/cache/canvases/chexpert384"


def model_inputs_sha256(root: Path) -> str:
    models = load_v4("models", root)
    return sha256_json({k: models[k] for k in ("backbones", "input", "new_layer_init")})


def cache_lock_record(cfg: dict[str, Any], root: str) -> dict[str, Any]:
    from cxr_audit.train.pretrain_data import CanvasCache
    cache = CanvasCache(root, cfg)
    return {"path": str(cache.root.resolve()), "manifest_sha256": cache.manifest_sha256,
            "exclusions_sha256": cache.manifest["eligibility"]["sha256"],
            "raw_counts": cache.manifest["rows"], "eligible_counts": cache.manifest["eligibility"]["eligible"]}


def probe_recipe_sha256(cfg: dict[str, Any]) -> str:
    recipe = copy.deepcopy(cfg)
    recipe["batch_size"]["microbatch"] = BATCH_RULE
    recipe["batch_size"].pop("accumulation", None)
    recipe["batch_size"].pop("s04_report", None)
    # S04 replaces this planning estimate. Normalize its output, just like the
    # measured batch fields above; it is never an input to the training step.
    recipe["workstation"]["estimated_gpu_hours_total"] = "20-25"
    return sha256_json(recipe)


def current_hashes(root: Path) -> dict[str, Any]:
    cfg = load_v4("pretraining", root)
    source = cfg["source"]
    return {
        "recipe_sha256": sha256_file(root / "configs/v4/pretraining.yaml"),
        "code_sha256": {p: sha256_file(root / p) for p in S05_CODE},
        "release_list_sha256": sha256_json({"files": source["archive_files"], "sha256": source["archive_sha256"]}),
        "model_inputs_sha256": model_inputs_sha256(root),
        "uv_lock_sha256": sha256_file(root / "uv.lock"),
        "dockerfile_sha256": sha256_file(root / "Dockerfile"),
    }


def require_recipe_lock(root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    try:
        lock = json.loads((root / MARKER).read_text(encoding="utf-8"))
        if not isinstance(lock, dict) or lock.get("schema") != SCHEMA:
            raise ValueError("wrong schema")
        if not re.fullmatch(r"[0-9a-f]{40}", lock.get("recipe_commit", "")):
            raise ValueError("recipe commit is missing")
        if not lock.get("pi_approval", {}).get("text", "").strip() or not lock.get("created_utc"):
            raise ValueError("approval or timestamp is missing")
        dt.date.fromisoformat(lock["pi_approval"]["date"])
        expected = current_hashes(root)
        if any(lock.get(k) != v for k, v in expected.items()):
            raise ValueError("a locked recipe, code, release, model input or environment hash differs")
        report = lock["s04_report"]
        report_path = (root / report["path"]).resolve()
        if not report_path.is_relative_to(root.resolve()) or sha256_file(report_path) != report["sha256"]:
            raise ValueError("the locked S04 report hash differs or its path leaves the repository")
        cache = lock["canvas_cache"]
        for name, key in (("manifest.json", "manifest_sha256"), ("exclusions.csv", "exclusions_sha256")):
            if sha256_file(Path(cache["path"]) / name) != cache[key]:
                raise ValueError("the locked S02 manifest or exclusion ledger hash differs")
        digest = sha256_file(root / MARKER)
        rows = (root / "protocol/amendments.md").read_text(encoding="utf-8").splitlines()
        if not any(MARKER in row and digest in row for row in rows):
            raise ValueError("the dated amendment row does not record this lock's hash")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise PermissionError(f"S05 recipe lock refused: {exc}") from exc
    return {**lock, "marker_sha256": digest}


def create_recipe_lock(*, report: str, approval_text: str, approval_date: str,
                       root: Path | None = None, canvases: str = CACHE_ROOT) -> dict[str, Any]:
    root = root or repo_root()
    if (root / MARKER).exists():
        raise FileExistsError("a lock exists; a recipe change requires an explicit amendment and replacement")
    dt.date.fromisoformat(approval_date)
    if not approval_text.strip():
        raise ValueError("verbatim PI approval text is required")
    state = git_state(root)
    if state["dirty"] is not False or not re.fullmatch(r"[0-9a-f]{40}", state["commit"]):
        raise PermissionError("commit the reviewed code and measured config before creating the recipe lock")
    cfg = load_v4("pretraining", root)
    probe_path = root / report
    if not probe_path.resolve().is_relative_to(root.resolve()):
        raise PermissionError("the S04 report must be within the repository")
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    code = {p: sha256_file(root / p) for p in PROBE_CODE}
    if (probe.get("purpose") != "S05_pretraining_probe" or probe.get("passed") is not True
            or probe.get("recipe_sha256") != probe_recipe_sha256(cfg) or probe.get("code_sha256") != code
            or probe.get("model_inputs_sha256") != model_inputs_sha256(root)
            or probe.get("git", {}).get("dirty") is not False):
        raise PermissionError("S04 must pass on the current S05 recipe and shared training code")
    for name in ("resnet50", "convnext_tiny"):
        chosen = probe["backbones"][name]["selected"]
        if (cfg["batch_size"]["microbatch"][name] != chosen["microbatch"]
                or cfg["batch_size"]["accumulation"][name] != chosen["accumulation"]):
            raise PermissionError("S04 measurements have not been entered in pretraining.yaml")
    lock = {"schema": SCHEMA, "recipe_commit": state["commit"], "created_utc": utc_now(),
            "pi_approval": {"text": approval_text, "date": approval_date}, **current_hashes(root),
            "canvas_cache": cache_lock_record(cfg, canvases),
            "s04_report": {"path": report, "sha256": sha256_file(probe_path)}}
    assert is_sha256(lock["recipe_sha256"])
    write_json_atomic(root / MARKER, lock)
    return {"marker": MARKER, "sha256": sha256_file(root / MARKER), "recipe_commit": state["commit"],
            "next": "record this hash in the dated amendment row, commit, then verify the lock"}
