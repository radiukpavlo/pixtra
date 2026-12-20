"""Fit specifications and wave payloads of the fine-tunes (S06-S08; SOP-01 §3.7).

PI decision of 18 October 2026 (to be recorded by the integrator as an amendment): S08 moves from the Colab L4 to the
Modal L40S and the four hardware-bridge fits are dropped, so every fine-tune runs on one GPU type.

A *fit spec* is one JSON object per fine-tune; a *wave* is a list of them submitted together, as consumed by
``cxr_audit/cloud/modal_app.py`` (``--mode wave``). A spec carries the fit identity (stage, role,
cell, seed, fold, pretraining seed, learning rate), the microbatch and accumulation, the frozen head list, the hashed
inputs (paths relative to the canvases root of the backend: the Modal Volume ``cxr-canvases``), the explicit recipe values and the configuration section hashes it was planned
under, the code commit and, for the factorial S07/S08 fits, the SHA-256 of the S06 selection document their learning
rate comes from (``lr_selection_sha256``; review 2325 finding 2). It never carries row keys (SOP-01 §3.7). Every path
is a normalised relative POSIX path that must still lie inside the canvases root after symbolic links are followed
(:func:`resolve`; review 2325 finding 4). :func:`validate_spec_item` runs when a wave is
planned and again inside the container before anything is read.

Inputs document (``--inputs``; schema :data:`INPUTS_SCHEMA`), written on the workstation from the S03 staging
receipt (paths as S03 stages them on ``cxr-canvases``; reader contract v1 and fine-tuning contract v2)::

    {"schema": "cxr_audit.finetune_inputs/1",
     "files": {"canvas_manifest": {"path": "padchest_gr/manifests/<sha256>.json", "sha256": ...},
               "train_rows": {"path": "padchest_gr/train/<sha256>.parquet", ...},
               "validation_select_rows": {...}, "validation_select_labels": {...}, "protocol_tag": {...}},
     "trunks": {"resnet50_seed17": {"path": "pretrained_trunks/resnet50_seed17/trunk.pt", "sha256": ...}, ...},
     "imagenet": {"resnet50": {"path": "imagenet/resnet50/resnet50-11ad3fa6.pth", "sha256": ...}},
     "heads": ["Y_pcgr_core", "Y_aux_..."],
     "fold_manifest_sha256": "<the accepted S01 fold manifest>",
     "microbatch": {"resnet50": 8, "convnext_tiny": 8}}

The head list must equal the frozen head order of ``configs/base_model/heads.frozen.yaml`` (written by the accepted
S01 at Freeze 1; :func:`frozen_heads`), whose SHA-256 every spec binds (``heads_frozen_sha256``) and the Modal
container checks against its own copy; a caller-supplied list alone cannot plan a production fit. Every spec also
binds ``fold_manifest_sha256``, which the S03 canvas descriptor must repeat; fold acceptance itself comes only from
the hash-bound S03 acceptance receipt, never from a status word (``finetune_data.verify_fold_acceptance``). The Freeze 1
marker travels as ``markers/PROTOCOL_TAG.json`` (:data:`PROTOCOL_TAG_PATH`; review 1103), its validated hash bound in
every spec. ``code`` is the commit of the *executing* checkout (inspected at its own root, never through
``CXR_AUDIT_REPO``; :func:`executing_code_state`) plus ``source_sha256``, the hash of the ``cxr_audit`` sources the
wave was planned with (:func:`package_source_sha256`); both are inspected again just before the wave is published
(:func:`require_publishable`), the container refuses to train on other sources, and S06 checks that every executed
record ran exactly them. Synthetic overrides (code, heads, configs) mark a plan that can never be published.

Standard library plus PyYAML (through :mod:`cxr_audit.config`); the factory module is imported lazily for the cells.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from cxr_audit.config import load_v4, repo_root
from cxr_audit.provenance.fit_record import fit_id as make_fit_id
from cxr_audit.provenance.hashing import is_sha256, sha256_json
from cxr_audit.provenance.status import utc_now, write_json_atomic

SPEC_SCHEMA = "cxr_audit.fit_spec/1"
WAVE_SCHEMA = "cxr_audit.wave_specs/1"
INPUTS_SCHEMA = "cxr_audit.finetune_inputs/1"
# The only table version ``files.train_rows`` may declare (accepted design P2, request 20261021-0928; equals
# ``cxr_audit.cloud.typed_transport.TABLE_SCHEMA``). Absent: reader contract v1.
TRAIN_ROWS_V2 = "cxr_audit.transport_table/2"
SELECTION_SCHEMA = "cxr_audit.lr_selection/1"
CORE_HEAD = "Y_pcgr_core"
HEADS_FROZEN = "configs/base_model/heads.frozen.yaml"
HEADS_STATUS_FROZEN = "FROZEN"
HEADS_SCHEMA = "cxr_audit.heads_frozen/1"
CLASSIFIER_CONFIG = "configs/base_model/classifier.yaml"
HEADS_KEYS = frozenset({"schema", "heads_status", "source_s01_manifest_sha256", "head_selection_policy",
                        "head_selection_policy_sha256", "registry_sha256", "registry_hash_encoding",
                        "head_order", "head_definitions"})
PROTOCOL_TAG_PATH = "markers/PROTOCOL_TAG.json"    # the Freeze 1 marker's route on the canvases volume (review 1103)

# Pinned GPU per platform (ADR-0004 decision 11; PI decision of 18 October 2026: every fine-tune on the L40S);
# ``workstation`` is the synthetic CPU test platform only.
PLATFORM_GPU: dict[str, str | None] = {"modal": "NVIDIA L40S", "workstation": None}
ROLE_PLATFORMS = {"lr_select": ("modal", "workstation"), "full": ("modal", "workstation"),
                  "crossfit": ("modal", "workstation")}
STAGE_ROLES = {"S06": ("lr_select",), "S07": ("full",), "S08": ("crossfit",)}
DATA_INPUTS = ("canvas_manifest", "train_rows", "validation_select_rows", "validation_select_labels", "protocol_tag")
# The configuration sections a fit actually uses; their canonical-JSON hashes are planned into every spec and checked
# again in the container. ``selected_lr``, ``seeds`` and the cross-fit plan are excluded on purpose: they choose
# *which* fits exist (and ``selected_lr`` is filled in after S06), not how one fit trains.
FINETUNE_SECTIONS = ("init", "init_reference_cells", "input", "augmentation", "loss", "heads", "optimizer",
                     "weight_decay", "schedule", "effective_batch", "max_epochs", "early_stopping", "numerics",
                     "checkpoint_every_epoch_with_rng_state", "dataloader")
MODELS_SECTIONS = ("backbones", "bottlenecks", "head", "new_layer_init", "cells", "reference_cells", "input")

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$")


class SpecError(PermissionError):
    """A fit spec, wave or inputs document is malformed or disagrees with the frozen configuration."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SpecError(message)


def safe_id(value: Any, what: str) -> str:
    _require(isinstance(value, str) and bool(_SAFE_ID.fullmatch(value)), f"{what} must be a simple identifier")
    return value


def configs(finetune: Mapping[str, Any] | None = None, models: Mapping[str, Any] | None = None,
            study: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return (dict(finetune) if finetune is not None else load_v4("finetune"),
            dict(models) if models is not None else load_v4("models"),
            dict(study) if study is not None else load_v4("study_v4"))


def recipe_from_config(finetune: Mapping[str, Any], models: Mapping[str, Any]) -> dict[str, Any]:
    """The explicit recipe values of ``configs/v4/finetune.yaml`` (SPECIFICATION.md §8.1.4); refuses any value the
    fine-tuning code does not implement, so a config change can never be silently ignored."""

    aug, loss, es, num = finetune["augmentation"], finetune["loss"], finetune["early_stopping"], finetune["numerics"]
    _require(aug.get("geometric") == "none" and aug.get("flips") == "forbidden",
             "the fine-tuning code implements intensity-only augmentation without flips or geometric transforms")
    _require(loss.get("type") == "bce_with_logits_masked_per_head" and loss.get("weighting") == "unweighted",
             "the fine-tuning code implements the unweighted masked BCE-with-logits loss only")
    _require(finetune.get("optimizer") == "adamw" and finetune.get("schedule") == "constant",
             "the fine-tuning code implements AdamW with a constant learning rate only")
    _require(es.get("metric") == "validation_select_core_head_average_precision",
             "early stopping must use the validation_select core-head average precision")
    _require(num.get("precision") == "fp32_strict_ieee" and num.get("tf32") == "disabled"
             and num.get("float32_matmul_precision") == "highest" and num.get("deterministic_algorithms") is True
             and num.get("cudnn_benchmark") is False and bool(num.get("cublas_workspace_config")),
             "the fine-tuning numerics must be strict IEEE FP32 with deterministic algorithms")
    _require(finetune["heads"].get("audited") == CORE_HEAD, f"the audited head must be {CORE_HEAD}")
    canvas = int(finetune["input"]["canvas"])
    _require(canvas == int(models["input"]["canvas_finetune"]), "finetune and models canvases differ")
    low, high = (float(v) for v in aug["intensity_scale_uniform"])
    _require(0 < low <= high, "invalid intensity-scale interval")
    return {
        "canvas": canvas,
        "mean": [float(v) for v in models["input"]["mean"]],
        "std": [float(v) for v in models["input"]["std"]],
        "intensity_scale_uniform": [low, high],
        "augmentation": {"geometric": "none", "flips": "forbidden"},
        "loss": {"type": loss["type"], "weighting": loss["weighting"]},
        "optimizer": "adamw",
        "weight_decay": float(finetune["weight_decay"]),
        "schedule": "constant",
        "effective_batch": int(finetune["effective_batch"]),
        "max_epochs": int(finetune["max_epochs"]),
        "early_stopping": {"metric": es["metric"], "patience": int(es["patience"]), "min_delta": float(es["min_delta"])},
        "numerics": {k: num[k] for k in sorted(num)},
        "dataloader": {k: finetune["dataloader"][k] for k in sorted(finetune["dataloader"])},
    }


def config_hashes(finetune: Mapping[str, Any], models: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    return {"finetune": {s: sha256_json(finetune[s]) for s in FINETUNE_SECTIONS},
            "models": {s: sha256_json(models[s]) for s in MODELS_SECTIONS}}


def relative_path(path: Any, what: str) -> str:
    """``path`` if it is a normalised relative POSIX path: not absolute, no drive, backslash, empty, ``.`` or ``..``
    component, no leading or trailing separator."""

    _require(isinstance(path, str) and bool(path.strip()) and path == path.strip(), f"{what}.path is missing")
    pure = PurePosixPath(path)
    _require(not pure.is_absolute() and "\\" not in path and ":" not in path and pure.as_posix() == path
             and all(part not in (".", "..") for part in pure.parts),
             f"{what}.path must be a normalised relative POSIX path that cannot climb out of its root")
    return path


def _file_ref(value: Any, what: str) -> dict[str, str]:
    _require(isinstance(value, Mapping), f"{what} must be an object with path and sha256")
    path, digest = relative_path(value.get("path"), what), value.get("sha256")
    _require(is_sha256(digest), f"{what}.sha256 is not a lower-case SHA-256")
    return {"path": path, "sha256": digest}


def _input_ref(name: str, value: Any, what: str) -> dict[str, str]:
    """A data input reference; only ``train_rows`` may also declare its table version, exactly :data:`TRAIN_ROWS_V2`
    (the readers check it again, and the S03 descriptor must declare the same version)."""

    ref = _file_ref(value, what)
    if "table_schema" in value:
        _require(name == "train_rows" and value["table_schema"] == TRAIN_ROWS_V2,
                 f"{what}.table_schema: only train_rows may declare a table version, exactly {TRAIN_ROWS_V2!r}")
        ref["table_schema"] = TRAIN_ROWS_V2
    return ref


def resolve(root: str | os.PathLike[str], ref: Mapping[str, str]) -> Path:
    """The real path of an input under ``root`` (the canvases root of the backend): the reference must be a normalised
    relative POSIX path, and the result, after every symbolic link is followed, must still lie inside ``root``."""

    rel = relative_path(ref.get("path") if isinstance(ref, Mapping) else None, "input")
    base = Path(root).resolve()
    target = base.joinpath(*PurePosixPath(rel).parts).resolve()
    _require(target != base and target.is_relative_to(base), f"input {rel} resolves outside the canvases root")
    return target


def check_heads(heads: Any) -> list[str]:
    _require(isinstance(heads, list) and len(heads) >= 1 and heads[0] == CORE_HEAD,
             f"heads must be a list that starts with the audited head {CORE_HEAD}")
    _require(all(isinstance(h, str) and h.startswith("Y_") for h in heads) and len(set(heads)) == len(heads),
             "head names must be unique Y_* names")
    return list(heads)


def _count(value: Any) -> bool:
    return type(value) is int and value >= 0


def check_head_definitions(definitions: Any, heads: list[str], *, min_positive: int) -> None:
    """``head_definitions`` agree with ``head_order`` and with the shared schema :data:`HEADS_SCHEMA` (stream 1
    ``docs/protocols/S03_TRANSPORT_CONTRACT.md`` "Frozen-head producer and reader schema"; request 1336 item 1): the
    same ids in the same order with no omission, duplicate or extra; every definition has ``id``, ``kind``,
    ``source_category`` and a nonnegative integer ``positive_train_studies``. The core head is first, of kind ``core``,
    with ``source_category`` null and ``reference_feature`` ``opacity_core``; every auxiliary head is of kind
    ``auxiliary`` with its exact source category, at least ``min_positive`` positive training studies and
    ``antecedent_exclusions`` holding exactly ``assertions`` and ``location_features`` (lists of registry feature
    names). Whether the exclusions are the complete canonical mapping is for the producer and the acceptance receipt
    to establish; every contradiction visible here is refused."""

    _require(isinstance(definitions, list) and all(isinstance(d, Mapping) for d in definitions),
             f"{HEADS_FROZEN} has no head_definitions list")
    _require([d.get("id") for d in definitions] == heads,
             f"{HEADS_FROZEN}: the head_definitions ids and order differ from head_order")
    for index, definition in enumerate(definitions):
        name, kind = definition.get("id"), definition.get("kind")
        _require(kind == ("core" if index == 0 else "auxiliary"),
                 f"{HEADS_FROZEN}: {name} is of kind {kind!r}; the first head is the core head, every other one "
                 "auxiliary")
        _require(_count(definition.get("positive_train_studies")),
                 f"{HEADS_FROZEN}: {name} needs a nonnegative integer positive_train_studies")
        if index == 0:
            _require(set(definition) == {"id", "kind", "source_category", "positive_train_studies",
                                         "reference_feature"}
                     and definition["source_category"] is None and definition["reference_feature"] == "opacity_core",
                     f"{HEADS_FROZEN}: the core head has exactly id, kind, source_category null, "
                     "positive_train_studies and reference_feature opacity_core")
            continue
        category, exclusions = definition.get("source_category"), definition.get("antecedent_exclusions")
        _require(set(definition) == {"id", "kind", "source_category", "positive_train_studies",
                                     "antecedent_exclusions"},
                 f"{HEADS_FROZEN}: {name} has exactly id, kind, source_category, positive_train_studies and "
                 "antecedent_exclusions")
        _require(isinstance(category, str) and bool(category) and category == category.strip(),
                 f"{HEADS_FROZEN}: {name} names no exact source_category")
        _require(definition["positive_train_studies"] >= min_positive,
                 f"{HEADS_FROZEN}: {name} has fewer than the frozen {min_positive} positive training studies")
        _require(isinstance(exclusions, Mapping) and set(exclusions) == {"assertions", "location_features"}
                 and all(isinstance(exclusions[k], list) and all(isinstance(v, str) and bool(v) for v in exclusions[k])
                         and len(set(exclusions[k])) == len(exclusions[k]) for k in exclusions),
                 f"{HEADS_FROZEN}: {name} antecedent_exclusions must hold exactly assertions and location_features, "
                 "lists of registry feature names")


def frozen_heads(repo: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """``{"heads": [...], "sha256": ...}`` of ``configs/base_model/heads.frozen.yaml``, schema :data:`HEADS_SCHEMA`
    (stream 1 ``docs/protocols/S03_TRANSPORT_CONTRACT.md``; request 1336 item 1), written only by the accepted
    frozen-head producer after receipt-backed S01 acceptance. Refuses unless ``schema`` is
    ``cxr_audit.heads_frozen/1``; ``heads_status`` is exactly ``FROZEN``; ``source_s01_manifest_sha256``,
    ``head_selection_policy_sha256`` and ``registry_sha256`` are SHA-256 values and ``registry_hash_encoding`` is
    named; ``head_selection_policy`` hashes (canonical JSON) to its recorded hash and repeats this checkout's
    ``configs/base_model/classifier.yaml`` ``min_positive_train_studies``; ``head_order`` starts with the core head;
    and :func:`check_head_definitions` holds. A typed ``FROZEN`` is not acceptance: that the file and its source
    manifest were accepted is for the S03 acceptance receipt to prove, and no real input is read before that receipt
    verifies (``finetune_data.verify_fold_acceptance``)."""

    import yaml

    from cxr_audit.provenance.hashing import sha256_bytes

    base = Path(repo) if repo is not None else repo_root()
    path = base / HEADS_FROZEN
    _require(path.is_file(), f"{HEADS_FROZEN} does not exist: the head order is frozen by the accepted S01 at Freeze 1; "
                             "a caller-supplied head list cannot plan or run a production fit")
    data = path.read_bytes()
    try:
        doc = yaml.safe_load(data.decode("utf-8"))
    except (UnicodeError, yaml.YAMLError) as exc:
        raise SpecError(f"{HEADS_FROZEN} cannot be read ({exc})") from exc
    _require(isinstance(doc, dict) and isinstance(doc.get("head_order"), list), f"{HEADS_FROZEN} has no head_order list")
    status = doc.get("heads_status")
    _require(status == HEADS_STATUS_FROZEN, f"{HEADS_FROZEN} is not frozen (heads_status {status!r}): a candidate "
                                            "head list cannot plan or run a production fit")
    _require(doc.get("schema") == HEADS_SCHEMA, f"{HEADS_FROZEN} needs schema {HEADS_SCHEMA}")
    _require(set(doc) == HEADS_KEYS, f"{HEADS_FROZEN} must hold exactly the fields {sorted(HEADS_KEYS)}")
    heads = check_heads(doc["head_order"])
    for key in ("source_s01_manifest_sha256", "head_selection_policy_sha256", "registry_sha256"):
        _require(is_sha256(doc.get(key)), f"{HEADS_FROZEN}: {key} must be a SHA-256 (the accepted S01 source)")
    _require(isinstance(doc.get("registry_hash_encoding"), str) and bool(doc["registry_hash_encoding"]),
             f"{HEADS_FROZEN}: registry_hash_encoding is missing")
    policy = doc.get("head_selection_policy")
    _require(isinstance(policy, dict) and sha256_json(policy) == doc["head_selection_policy_sha256"],
             f"{HEADS_FROZEN}: head_selection_policy differs from its recorded canonical-JSON hash")
    try:
        classifier = yaml.safe_load((base / CLASSIFIER_CONFIG).read_text(encoding="utf-8"))
        threshold = classifier["heads"]["min_positive_train_studies"]
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        raise SpecError(f"{CLASSIFIER_CONFIG} gives no heads.min_positive_train_studies ({exc!r})") from exc
    _require(type(policy.get("min_positive_train_studies")) is int and policy["min_positive_train_studies"] == threshold,
             f"{HEADS_FROZEN}: the policy's min_positive_train_studies differs from classifier.yaml ({threshold})")
    check_head_definitions(doc.get("head_definitions"), heads, min_positive=threshold)
    return {"heads": heads, "sha256": sha256_bytes(data)}


def check_frozen_heads(item: Mapping[str, Any], repo: str | os.PathLike[str] | None = None) -> None:
    """In the Modal container: the spec's heads and their file hash equal the image's frozen head file."""

    frozen = frozen_heads(repo)
    _require(frozen["sha256"] == item.get("heads_frozen_sha256") and frozen["heads"] == list(item.get("heads") or []),
             f"the spec's heads differ from this image's {HEADS_FROZEN}")


def check_microbatch(microbatch: Any, finetune: Mapping[str, Any]) -> tuple[int, int]:
    effective = int(finetune["effective_batch"])
    candidates = [int(c) for c in finetune["microbatch_candidates"]]
    _require(type(microbatch) is int and microbatch in candidates and effective % microbatch == 0,
             f"microbatch must be one of the S04 candidates {candidates} and divide the effective batch {effective}")
    return microbatch, effective // microbatch


def trunk_key(backbone: str, pretrain_seed: int) -> str:
    return f"{backbone}_seed{int(pretrain_seed)}"


def _cells() -> tuple[dict[str, Any], tuple[str, ...]]:
    from cxr_audit.models.factory import ALL_CELLS, CELL_IDS

    return ALL_CELLS, CELL_IDS


def validate_spec_item(item: Mapping[str, Any], *, finetune: Mapping[str, Any] | None = None,
                       models: Mapping[str, Any] | None = None, study: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Check one spec against the frozen configuration; returns it unchanged. Raises :class:`SpecError`."""

    finetune, models, study = configs(finetune, models, study)
    all_cells, _ = _cells()
    _require(isinstance(item, Mapping) and item.get("schema") == SPEC_SCHEMA, f"a fit spec needs schema {SPEC_SCHEMA}")
    safe_id(item.get("fit_id"), "fit_id")
    safe_id(item.get("run_id"), "run_id")
    stage, role, platform = item.get("stage"), item.get("role"), item.get("platform")
    _require(stage in STAGE_ROLES and role in STAGE_ROLES[stage], f"role {role!r} does not belong to stage {stage!r}")
    _require(platform in ROLE_PLATFORMS[role], f"{role} fits do not run on {platform!r} (PI decision 18 Oct 2026)")
    _require(item.get("expected_gpu") == PLATFORM_GPU[platform], f"{platform} fits are pinned to {PLATFORM_GPU[platform]}")
    cell = item.get("cell")
    _require(cell in all_cells, f"unknown cell {cell!r}")
    spec = all_cells[cell]
    _require(item.get("backbone") == spec.backbone, f"{cell} uses the {spec.backbone} backbone")
    seed = item.get("seed")
    _require(type(seed) is int and seed in finetune["seeds"], f"seed {seed!r} is not a fine-tuning seed")
    fold = item.get("fold")
    n_folds = int(finetune["crossfit"]["folds"])
    if role == "crossfit":
        _require(type(fold) is int and 0 <= fold < n_folds, f"a cross-fit spec needs a fold in 0..{n_folds - 1}")
    else:
        _require(fold is None, "only cross-fit specs have a fold")
    lr = item.get("learning_rate")
    grid = [float(v) for v in finetune["lr_selection"]["grid"]]
    _require(isinstance(lr, float) and math.isfinite(lr) and lr > 0, "learning_rate must be a positive float")
    init = item.get("init")
    _require(isinstance(init, Mapping), "init is missing")
    _file_ref(init, "init")
    if spec.init == "imagenet_only":
        _require(init.get("kind") == "imagenet" and init.get("key") == spec.backbone,
                 f"{cell} starts from the ImageNet weights only (ADR-0004 decision 22)")
        _require(init["sha256"] == str(models["backbones"][spec.backbone]["sha256"]),
                 f"{cell}: ImageNet weight hash differs from configs/v4/models.yaml")
        public = f"imagenet/{spec.backbone}/{models['backbones'][spec.backbone]['file']}"
        _require(init["path"] == public, f"{cell}: the public ImageNet initializer is staged as {public}")
        _require(item.get("pretrain_seed") is None, f"{cell} has no CheXpert pretraining seed")
        _require(lr == float(finetune["selected_lr"][cell]), f"{cell} keeps the fixed learning rate (decision 22)")
        _require(seed == int(finetune["lr_selection"]["seed"]), f"{cell} has seed 17 only")
    else:
        pseed = item.get("pretrain_seed")
        allowed = [int(s) for s in study["seeds"]["pretraining"][spec.backbone]]
        _require(type(pseed) is int and pseed in allowed, f"{cell}: pretraining seed {pseed!r} not in {allowed}")
        key = trunk_key(spec.backbone, pseed)
        _require(init.get("kind") == "chexpert_trunk" and init.get("key") == key,
                 f"{cell} starts from the CheXpert-pretrained trunk {key}")
        _require(init["path"] == f"pretrained_trunks/{key}/trunk.pt",
                 f"{cell}: S03 stages the trunk {key} as pretrained_trunks/{key}/trunk.pt")
        pinned = (models.get("chexpert_pretrained_init") or {}).get(key) or {}
        _require(pinned.get("sha256") in (None, init["sha256"]),
                 f"trunk {key}: hash differs from configs/v4/models.yaml chexpert_pretrained_init")
        if pseed != 17:
            _require(role == "full" and seed == 17 and spec.backbone == "convnext_tiny",
                     "only the pretraining-sensitivity fine-tunes (fine-tuning seed 17) start from seeds 23 and 42")
        if role == "lr_select":
            _require(lr in grid and seed == int(finetune["lr_selection"]["seed"]),
                     "S06 runs the learning-rate grid with seed 17 only")
        else:
            _require(lr in grid, f"learning rate {lr} is not in the grid {grid}")
    _require("lr_selection_sha256" in item, "lr_selection_sha256 is missing")
    if stage == "S06" or spec.init == "imagenet_only":
        _require(item["lr_selection_sha256"] is None, f"{cell}: only factorial S07/S08 fits bind an S06 selection")
    else:
        _require(is_sha256(item["lr_selection_sha256"]),
                 f"{cell}: an S07/S08 fit binds the SHA-256 of the S06 selection its learning rate comes from")
    _, accumulation = check_microbatch(item.get("microbatch"), finetune)
    _require(item.get("accumulation") == accumulation, "accumulation must equal effective batch / microbatch")
    check_heads(item.get("heads"))
    _require(is_sha256(item.get("heads_frozen_sha256")), "heads_frozen_sha256 must bind the frozen head file")
    _require(is_sha256(item.get("fold_manifest_sha256")), "fold_manifest_sha256 must bind the accepted S01 folds")
    inputs = item.get("inputs")
    _require(isinstance(inputs, Mapping) and set(inputs) == set(DATA_INPUTS),
             f"inputs must hold exactly {DATA_INPUTS}")
    for name in DATA_INPUTS:
        _input_ref(name, inputs[name], f"inputs.{name}")
    _require(inputs["protocol_tag"]["path"] == PROTOCOL_TAG_PATH,
             f"inputs.protocol_tag travels as {PROTOCOL_TAG_PATH} (review 1103)")
    _require(item.get("partitions") == {"train": "train", "selection": "validation_select"},
             "fine-tunes read the train split and validation_select only")
    _require(item.get("recipe") == recipe_from_config(finetune, models),
             "the spec's recipe differs from configs/v4/finetune.yaml and models.yaml")
    _require(item.get("config_hashes") == config_hashes(finetune, models),
             "the spec was planned under other configs/v4 sections than this checkout")
    code = item.get("code")
    _require(isinstance(code, Mapping) and is_sha256(code.get("source_sha256")),
             "code provenance (the planning commit and its source_sha256) is missing")
    # Request 1300: the consumer boundary (planning, S06 consumption and the container's run_fit_spec) also requires
    # the clean, known commit that write_wave requires of the producer, so a legacy or malformed document never runs.
    _require(isinstance(code.get("commit"), str) and bool(re.fullmatch(r"[0-9a-f]{40}", code["commit"]))
             and code.get("dirty") is False,
             "code provenance must name a clean, known 40-hex planning commit (unknown, missing, non-hex or dirty "
             "code is refused)")
    return dict(item)


def package_source_sha256() -> str:
    """SHA-256 of the running ``cxr_audit`` sources (relative path and bytes of every ``.py`` file). The Modal image
    carries no Git metadata, so this hash ties an executed fit to the sources its wave was planned with."""

    import cxr_audit

    root = Path(cxr_audit.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def executing_root() -> Path:
    """The checkout this ``cxr_audit`` package executes from (``src/cxr_audit/train/fit_spec.py`` -> repository),
    independent of ``CXR_AUDIT_REPO`` (review 1235; as stream 1's ``stage_start.require_clean_checkout``)."""

    return Path(__file__).resolve().parents[3]


def executing_code_state() -> dict[str, Any]:
    """The code identity of a production plan: the *executing* checkout inspected with the frozen Git inspector,
    clean at a known commit, plus the hash of the sources this process runs (:func:`package_source_sha256`). A
    clean configuration checkout elsewhere can never bless dirty or unverified executing source, and a production
    plan reads its configs and frozen heads from that same checkout (the configuration root must be it)."""

    from cxr_audit.provenance.manifest import git_state

    root = executing_root()
    _require((root / ".git").exists(), f"the executing code at {root} is not a Git checkout: plan from a clean clone")
    state = git_state(root)
    commit = state.get("commit") if isinstance(state, dict) else None
    _require(isinstance(state, dict) and state.get("dirty") is False and isinstance(commit, str)
             and bool(re.fullmatch(r"[0-9a-f]{40}", commit)),
             f"the executing checkout {root} must be clean at a known commit before a wave is planned or published "
             f"(git: {state})")
    config_root = Path(repo_root()).resolve()
    _require(config_root == root, f"the configuration root {config_root} (CXR_AUDIT_REPO) is not the executing "
                                  f"checkout {root}: a production plan uses the configs of the code it binds")
    return {"commit": commit, "dirty": False, "branch": state.get("branch"), "source_sha256": package_source_sha256()}


def git_code_state(code: Mapping[str, Any] | None, *, allow_dirty: bool = False) -> dict[str, Any]:
    """The code a wave is planned with. ``None`` (production): :func:`executing_code_state`. A given ``code`` is a
    synthetic-test override: the plan is marked (``planning.synthetic_overrides``) and can never be published
    (:func:`require_publishable`)."""

    if code is None:
        return executing_code_state()
    state = {"commit": str(code.get("commit")), "dirty": code.get("dirty"), "branch": code.get("branch"),
             "source_sha256": package_source_sha256()}
    if not allow_dirty:
        _require(state["dirty"] is False and bool(re.fullmatch(r"[0-9a-f]{40}", state["commit"])),
                 "commit reviewed changes first: a wave is planned only from a clean, known commit")
    return state


def load_inputs(source: str | os.PathLike[str] | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, Mapping):
        doc = dict(source)
    else:
        try:
            doc = json.loads(Path(source).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SpecError(f"cannot read the fine-tuning inputs document: {exc}") from exc
    _require(isinstance(doc, dict) and doc.get("schema") == INPUTS_SCHEMA, f"inputs document needs schema {INPUTS_SCHEMA}")
    files = doc.get("files") or {}
    _require(set(files) == set(DATA_INPUTS), f"inputs.files must hold exactly {DATA_INPUTS}")
    _require(is_sha256(doc.get("fold_manifest_sha256")),
             "inputs.fold_manifest_sha256 must name the accepted S01 fold manifest")
    _require(isinstance(files.get("protocol_tag"), Mapping) and files["protocol_tag"].get("path") == PROTOCOL_TAG_PATH,
             f"files.protocol_tag travels as {PROTOCOL_TAG_PATH} (review 1103)")
    out = {"files": {name: _input_ref(name, files[name], f"files.{name}") for name in DATA_INPUTS},
           "trunks": {k: _file_ref(v, f"trunks.{k}") for k, v in (doc.get("trunks") or {}).items()},
           "imagenet": {k: _file_ref(v, f"imagenet.{k}") for k, v in (doc.get("imagenet") or {}).items()},
           "heads": check_heads(doc.get("heads")),
           "fold_manifest_sha256": doc["fold_manifest_sha256"],
           "microbatch": dict(doc.get("microbatch") or {})}
    return out


class PlanContext:
    """Configs, inputs, frozen heads and code state shared by the specs of one planning call. ``heads_frozen``
    (``{"heads", "sha256"}``), ``code``, ``allow_dirty`` and the config mappings replace the executing checkout's own
    values in synthetic tests only; each one used is listed in the wave's ``planning.synthetic_overrides``, and such a
    wave is never published (:func:`require_publishable`, review 1235)."""

    def __init__(self, inputs: Mapping[str, Any], *, finetune: Mapping[str, Any] | None = None,
                 models: Mapping[str, Any] | None = None, study: Mapping[str, Any] | None = None,
                 code: Mapping[str, Any] | None = None, allow_dirty: bool = False,
                 heads_frozen: Mapping[str, Any] | None = None) -> None:
        given = {"finetune": finetune, "models": models, "study": study, "code": code, "heads_frozen": heads_frozen}
        self.synthetic_overrides = sorted([k for k, v in given.items() if v is not None]
                                          + (["allow_dirty"] if allow_dirty else []))
        self.finetune, self.models, self.study = configs(finetune, models, study)
        self.inputs = load_inputs(inputs)
        frozen = dict(heads_frozen) if heads_frozen is not None else frozen_heads()
        _require(is_sha256(frozen.get("sha256")) and self.inputs["heads"] == list(frozen.get("heads") or []),
                 f"the inputs document's heads differ from the frozen head order of {HEADS_FROZEN}")
        self.heads_frozen_sha256 = str(frozen["sha256"])
        self.code = git_code_state(code, allow_dirty=allow_dirty)
        self.recipe = recipe_from_config(self.finetune, self.models)
        self.hashes = config_hashes(self.finetune, self.models)

    def init_for(self, cell: str, pretrain_seed: int | None) -> dict[str, str]:
        all_cells, _ = _cells()
        spec = all_cells[cell]
        if spec.init == "imagenet_only":
            ref = self.inputs["imagenet"].get(spec.backbone)
            _require(ref is not None, f"{cell}: the inputs document lists no ImageNet weights for {spec.backbone}")
            return {"kind": "imagenet", "key": spec.backbone, **ref}
        key = trunk_key(spec.backbone, int(pretrain_seed or 0))
        ref = self.inputs["trunks"].get(key)
        _require(ref is not None, f"{cell}: the CheXpert-pretrained trunk {key} is not staged (S05/S03)")
        return {"kind": "chexpert_trunk", "key": key, **ref}

    def spec(self, *, run_id: str, stage: str, role: str, platform: str, cell: str, seed: int, fold: int | None,
             learning_rate: float, pretrain_seed: int | None, fit_id: str,
             lr_selection_sha256: str | None = None) -> dict[str, Any]:
        all_cells, _ = _cells()
        backbone = all_cells[cell].backbone
        microbatch = self.inputs["microbatch"].get(backbone)
        mb, accumulation = check_microbatch(microbatch, self.finetune)
        item = {"schema": SPEC_SCHEMA, "fit_id": fit_id, "run_id": run_id, "stage": stage, "role": role,
                "platform": platform, "expected_gpu": PLATFORM_GPU[platform], "cell": cell, "backbone": backbone,
                "seed": int(seed), "fold": fold, "learning_rate": float(learning_rate),
                "pretrain_seed": pretrain_seed, "init": self.init_for(cell, pretrain_seed),
                "heads": list(self.inputs["heads"]), "heads_frozen_sha256": self.heads_frozen_sha256,
                "fold_manifest_sha256": self.inputs["fold_manifest_sha256"], "microbatch": mb,
                "accumulation": accumulation,
                "inputs": {k: dict(v) for k, v in self.inputs["files"].items()},
                "partitions": {"train": "train", "selection": "validation_select"},
                "recipe": self.recipe, "config_hashes": self.hashes, "code": dict(self.code),
                "lr_selection_sha256": lr_selection_sha256}
        return validate_spec_item(item, finetune=self.finetune, models=self.models, study=self.study)

    def wave(self, *, stage: str, label: str, run_id: str, platform: str, specs: list[dict[str, Any]],
             wave_id: str | None = None, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        safe_id(run_id, "run_id")
        wave_id = safe_id(wave_id or f"{stage}-{label}-{run_id}", "wave_id")
        ids = [s["fit_id"] for s in specs]
        _require(bool(specs) and len(set(ids)) == len(ids), "a wave needs at least one spec and unique fit ids")
        _require(all(s["stage"] == stage and s["platform"] == platform and s["run_id"] == run_id for s in specs),
                 "every spec of a wave shares its stage, platform and run id")
        return {"schema": WAVE_SCHEMA, "stage": stage, "wave": label, "wave_id": wave_id, "run_id": run_id,
                "platform": platform, "n_specs": len(specs), "specs": specs, "planned_utc": utc_now(),
                "code": dict(self.code), "config_hashes": self.hashes,
                "planning": {"synthetic_overrides": list(self.synthetic_overrides)}, **dict(extra or {})}


def lr_fit_id(stage: str, cell: str, seed: int, learning_rate: float) -> str:
    return make_fit_id(stage, cell, seed, learning_rate=learning_rate)


def selection_digest(selection: Mapping[str, Any]) -> str:
    """SHA-256 of an S06 selection document without its own ``selection_sha256`` field."""

    return sha256_json({k: v for k, v in selection.items() if k != "selection_sha256"})


def check_selection(selection: Mapping[str, Any] | None, finetune: Mapping[str, Any]) -> str:
    """The S06 selection document is complete and unmodified; returns its SHA-256, which every factorial S07/S08 spec
    binds. It must name the record hashes of exactly the planned grid fits and, per cell, the selected fit. Planning
    binds it to its own context with :func:`bind_selection`."""

    _, cell_ids = _cells()
    _require(selection is not None, "S06 has not selected a learning rate: plan S07/S08 with the S06 selection "
                                    "document (--selection)")
    _require(isinstance(selection, Mapping) and selection.get("schema") == SELECTION_SCHEMA,
             f"selection document needs schema {SELECTION_SCHEMA}")
    _require(is_sha256(selection.get("selection_sha256"))
             and selection["selection_sha256"] == selection_digest(selection),
             "the S06 selection document differs from the one S06 wrote (selection_sha256)")
    grid = [float(v) for v in finetune["lr_selection"]["grid"]]
    seed = int(finetune["lr_selection"]["seed"])
    expected = {lr_fit_id("S06", c, seed, lr) for c in cell_ids for lr in grid}
    records = selection.get("records_sha256")
    _require(isinstance(records, Mapping) and set(records) == expected and all(is_sha256(v) for v in records.values()),
             "the S06 selection must bind the record hashes of exactly the planned grid fits")
    cells = selection.get("cells")
    _require(isinstance(cells, Mapping) and set(cells) == set(cell_ids), "the S06 selection must cover every cell")
    for cell in cell_ids:
        entry = cells[cell]
        lr = entry.get("selected_learning_rate") if isinstance(entry, Mapping) else None
        _require(isinstance(lr, float) and lr in grid, f"{cell}: selected learning rate {lr} is not in the grid {grid}")
        _require(entry.get("fit_id") == lr_fit_id("S06", cell, seed, lr)
                 and is_sha256(entry.get("selected_weights_sha256"))
                 and entry.get("record_sha256") == records[entry["fit_id"]]
                 and type(entry.get("selected_epoch")) is int and entry["selected_epoch"] >= 1,
                 f"{cell}: the selected fit, its record hash, weights hash or epoch is missing")
    return str(selection["selection_sha256"])


def bind_selection(selection: Mapping[str, Any] | None, ctx: PlanContext, *, run_id: str) -> str:
    """:func:`check_selection`, then the S06 execution identity must belong to the experiment this plan consumes it
    in (review 1103 finding 3): the same run, cohort and partition files, accepted folds, frozen heads, recipe,
    configuration and planned sources, the S06 fits must have executed on exactly those inputs and sources, and each
    backbone's S06 initialisation must be the seed-17 trunk this plan starts from. A self-consistent selection hash
    only proves the document was not edited. The one planned difference, W2b's pretraining seeds 23 and 42, is
    checked by its builder with its own evidence. Returns the selection SHA-256 the specs bind."""

    all_cells, cell_ids = _cells()
    bound = check_selection(selection, ctx.finetune)
    identity = selection.get("identity")
    _require(isinstance(identity, Mapping) and all(isinstance(identity.get(k), Mapping) for k in ("spec", "inputs", "git")),
             "the S06 selection carries no execution identity")
    spec = identity["spec"]
    _require(selection.get("run_id") == spec.get("run_id") == run_id,
             f"the S06 selection belongs to run {selection.get('run_id')!r}, not to run {run_id!r}")
    files = {k: dict(v) for k, v in ctx.inputs["files"].items()}
    planned = {"platform": "modal", "expected_gpu": PLATFORM_GPU["modal"],
               "partitions": {"train": "train", "selection": "validation_select"}, "inputs": files,
               "fold_manifest_sha256": ctx.inputs["fold_manifest_sha256"], "heads": list(ctx.inputs["heads"]),
               "heads_frozen_sha256": ctx.heads_frozen_sha256, "recipe": ctx.recipe, "config_hashes": ctx.hashes,
               "code": dict(ctx.code)}
    drift = sorted(k for k, v in planned.items() if spec.get(k) != v)
    _require(not drift, f"the S06 selection was planned with another {', '.join(drift)} than this plan: S07 and S08 "
                        "use the S06 run's cohort and partition files, accepted folds, frozen heads, recipe, "
                        "configuration and sources")
    executed = {**{k: files[k]["sha256"] for k in DATA_INPUTS}, "fold_manifest": ctx.inputs["fold_manifest_sha256"],
                "heads_frozen": ctx.heads_frozen_sha256}
    drift = sorted(k for k, v in executed.items() if identity["inputs"].get(k) != v)
    _require(not drift, f"the S06 fits executed on another {', '.join(drift)} than this plan's inputs")
    git = identity["git"]
    _require(git.get("commit") == ctx.code["commit"] and git.get("code_sha256") == ctx.code["source_sha256"],
             "the S06 fits executed other sources than the ones this plan is made from")
    inits = selection.get("inits")
    _require(isinstance(inits, Mapping), "the S06 selection does not record the initialisation of each backbone")
    for cell in cell_ids:
        backbone = all_cells[cell].backbone
        _require(inits.get(backbone) == ctx.init_for(cell, 17),
                 f"{cell}: S06 started from another {backbone} initialisation than this plan's seed-17 trunk")
    return bound


def require_pinned_trunk(ctx: PlanContext, cell: str, pretrain_seed: int) -> None:
    """W2b's own evidence for its initialiser change: the pretraining-seed trunk must be pinned in
    ``configs/v4/models.yaml chexpert_pretrained_init`` (recorded by the integrator after that S05b fit's verified
    completion and backup) with exactly the hash the inputs document stages."""

    init = ctx.init_for(cell, pretrain_seed)
    pinned = (ctx.models.get("chexpert_pretrained_init") or {}).get(init["key"]) or {}
    _require(is_sha256(pinned.get("sha256")) and pinned["sha256"] == init["sha256"],
             f"W2b: the trunk {init['key']} must be pinned in configs/v4/models.yaml chexpert_pretrained_init with "
             "the staged hash (verified S05b completion and backup) before W2b is planned")


def selected_learning_rates(finetune: Mapping[str, Any], selection: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Per-cell learning rates fixed by S06 (the verified ``--selection`` document, which ``finetune.yaml
    selected_lr`` must agree with once filled), plus the v3 reference cell's fixed 1e-4."""

    _, cell_ids = _cells()
    cfg = finetune.get("selected_lr") or {}
    check_selection(selection, finetune)
    chosen: dict[str, float] = {}
    for cell in cell_ids:
        value = float(selection["cells"][cell]["selected_learning_rate"])
        if cfg.get(cell) is not None:
            _require(value == float(cfg[cell]), f"{cell}: selection document and finetune.yaml disagree")
        chosen[cell] = value
    for cell, value in cfg.items():
        if cell not in cell_ids:
            chosen[cell] = float(value)
    return chosen


def require_publishable(payload: Mapping[str, Any]) -> None:
    """Immediately before a wave is published: it was planned without any synthetic override, and the executing
    checkout is still clean at the same commit with the same sources as when it was planned (review 1235)."""

    planning = payload.get("planning")
    overrides = planning.get("synthetic_overrides") if isinstance(planning, Mapping) else None
    _require(overrides == [], f"this wave was planned with synthetic overrides {overrides!r}: only a plan made from "
                              "the executing checkout's own code, configs and frozen heads can be published")
    current = executing_code_state()                         # inspected again now
    _require(payload.get("code") == current and all(s.get("code") == current for s in payload.get("specs", [])),
             f"the executing checkout changed while the wave was planned (planned {payload.get('code')}, now "
             f"{current}): plan again")


def write_wave(payload: Mapping[str, Any], path: str | os.PathLike[str]) -> Path:
    target = Path(path)
    _require(not target.exists(), f"{target} exists; a planned wave is never overwritten")
    require_publishable(payload)
    return write_json_atomic(target, dict(payload))


def default_wave_path(run_id: str, wave_id: str) -> Path:
    return repo_root() / "artifacts" / safe_id(run_id, "run_id") / "cloud" / f"wave_{wave_id}_specs.json"


def filter_specs(specs: Iterable[dict[str, Any]], *, cells: Iterable[str] | None = None,
                 seeds: Iterable[int] | None = None, folds: Iterable[int] | None = None,
                 rates: Iterable[float] | None = None) -> list[dict[str, Any]]:
    cells_, seeds_ = (set(cells) if cells else None), (set(seeds) if seeds else None)
    folds_, rates_ = (set(folds) if folds else None), ({float(r) for r in rates} if rates else None)
    return [s for s in specs if (cells_ is None or s["cell"] in cells_) and (seeds_ is None or s["seed"] in seeds_)
            and (folds_ is None or s["fold"] in folds_) and (rates_ is None or s["learning_rate"] in rates_)]


def require_count(what: str, actual: int, expected: int) -> None:
    _require(actual == expected, f"{what}: {actual} fits planned, the protocol counts {expected}")
