"""S09 detector inputs on a cloud backend: the verified PadChest-GR ``train`` canvases and their official core-finding
boxes (SPECIFICATION.md §8.4; ``configs/base_model/detector.yaml``).

The files and checks are those of the fine-tuning reader (``cxr_audit.train.finetune_data``, S03 reader contract v1).
Two holds run on every call before any descriptor, shard or table is read: the S09 per-row localization status
(:func:`verify_localization_status`) and the canvas descriptor's fold acceptance; both refuse every real input until
their hash-bound receipts exist. Then the descriptor (checked whole, so global shard indices are kept) and only its
``train`` shards, then ``train_rows`` with exactly the canonical transfer columns, types and order. A combined
descriptor's ``validation_select`` shards are never resolved, hashed or opened here, no ``validation_select`` table is
opened, and its labels never are. The detector requires the optional ``boxes`` column:
``list<fixed_size_list<float64>[4]>``, canvas ``xyxy`` pixel coordinates of the official core-finding boxes already
mapped into the letterboxed frame by the producer.

**Rows and exclusions (§8.4).** The core head is the first head of the frozen order. A row whose core label is masked
is excluded and counted. §8.4 excludes a positive with ANY unlocalized core finding; the transport carries no
localization state, so neither an empty nor a nonempty box list is taken as proof of it. Every row with an observed
core label needs an explicit status from the receipt-bound localization source: ``all_core_findings_localized``
(positive, kept, must carry boxes), ``any_core_finding_unlocalized`` (positive, excluded and counted, also when some of
its findings are boxed: a mixed positive) or ``complete_negative`` (negative, kept with an empty target, must carry no
box). A status that disagrees with the label or the boxes stops the fit. Every box must be finite, inside the canvas
and of positive width and height both in the float64 transport and in the float32 model-facing target; a malformed or
unrepresentable box stops the fit (no box is clipped, dropped or repaired here, and the transport bytes are never
changed). Rows are ordered by ``upload_key``; the sample order is derived from (seed, epoch, row) as for the
classifiers. No row key or per-row value leaves this module except as an aggregate hash or count.

**Typed transport v2 (accepted design; request ``20261021-0928_v4-stream2-training_v2_table_version_field_PROPOSAL``;
synthetic only; train-only producer copy_io in main 50de6d1).** When the fit spec and the S03 descriptor both declare
``cxr_audit.transport_table/2`` (:func:`cxr_audit.train.finetune_data.train_rows_table_schema`), no external status is
read: each row's status is derived from its typed core geometry (agreed interface
``reviews/20261021_stream1_typed_geometry_copy_interface_PROPOSED.md``). A masked core row must be ``UNCERTAIN`` or
``QC_BLOCKED`` with null boxes (excluded, counted); a core-positive row is ``OBSERVED`` with boxes (all localized, kept)
or ``NOT_LOCALIZABLE`` with null boxes (excluded, counted); a core-negative row is ``OBSERVED`` with an empty box list
(complete negative, kept). Anything else stops the fit. The v2 table drops the boxes of every unlocalized positive, so
mixed positives cannot be told apart and their count is reported as ``"NE"``, never 0.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cxr_audit.provenance.hashing import hash_ids, sha256_json
from cxr_audit.train.finetune_data import (
    CANVAS_COLUMNS,
    LABEL_COLUMNS,
    EpochSampler,
    FitDataError,
    _content_addressed,
    _labels,
    _placement,
    _read_table,
    _read_typed_table,
    _require,
    _verified,
    load_canvas_manifest,
    train_rows_table_schema,
)

DETECTOR_COLUMNS = (*CANVAS_COLUMNS, "outer_fold", *LABEL_COLUMNS, "boxes")
DETECTOR_PARTITIONS = ("train",)
LOCALIZED = "all_core_findings_localized"
UNLOCALIZED = "any_core_finding_unlocalized"
NEGATIVE = "complete_negative"
LOCALIZATION_STATES = (LOCALIZED, UNLOCALIZED, NEGATIVE)
LOCALIZATION_PENDING = "S09 localization-status receipt required; producer contract pending"
MIXED_NOT_ESTIMABLE = "NE"           # v2: unlocalized positives carry no boxes, so a mixed positive is not observable


def _typed_status(data: Mapping[str, list[Any]], order: list[int], labels: np.ndarray, mask: np.ndarray,
                  ) -> dict[str, str]:
    """``{upload_key: state}`` over the rows with an observed core label, derived from each v2 row's typed core
    geometry; any other combination of label, mask, state and boxes stops the fit (refusal in both directions)."""

    status = {}
    for out, i in enumerate(order):
        state, boxes = data["box_state"][i], data["boxes"][i]
        if not mask[out, 0]:
            _require(state in ("UNCERTAIN", "QC_BLOCKED") and boxes is None,
                     "typed geometry: a masked core row must be UNCERTAIN or QC_BLOCKED with null boxes")
            continue
        key = data["upload_key"][i]
        if labels[out, 0] == 1:
            if state == "OBSERVED":
                _require(isinstance(boxes, list) and len(boxes) > 0,
                         "typed geometry: an OBSERVED core-positive row carries no box")
                status[key] = LOCALIZED
            else:
                _require(state == "NOT_LOCALIZABLE" and boxes is None,
                         "typed geometry: a core-positive row must be OBSERVED with boxes or NOT_LOCALIZABLE with "
                         "null boxes")
                status[key] = UNLOCALIZED
        else:
            _require(state == "OBSERVED" and boxes == [],
                     "typed geometry: a core-negative row must be OBSERVED with an empty box list")
            status[key] = NEGATIVE
    return status


def verify_localization_status(root: Path, item: Mapping[str, Any]) -> dict[str, str]:
    """The single place where the per-row core localization status of the ``train`` rows will be read: written only by
    the accepted S01/S02 producer from every core finding's localization state (``reference_geometry`` box state),
    the complete-negative inventory and the S02 frame transform, versioned and bound by hash to ``train_rows``, the
    canvas descriptor and the S03 acceptance receipt (review 2300 contract item 1). It returns ``{upload_key: state}``
    over exactly the rows with an observed core label, each state one of :data:`LOCALIZATION_STATES`. Its schema,
    path and producer are not published, so nothing is invented here and every input is refused."""

    raise FitDataError(f"{LOCALIZATION_PENDING}: the canonical transport carries no per-finding localization state, "
                       "and no box list (empty or not) is accepted as proof of it; nothing is trained")


@dataclass
class DetectorData:
    shards: list[str | None]           # None: a shard outside the train scope, never opened
    canvas: int
    keys: list[str]                   # the detector rows, ordered by upload_key
    shard: np.ndarray
    offset: np.ndarray
    boxes: list[np.ndarray]           # per detector row, float32 (k, 4) canvas xyxy; k = 0 for a negative
    counts: dict[str, int | str]      # v2: n_excluded_positive_mixed is "NE"
    input_hashes: dict[str, str] = field(default_factory=dict)
    inspection: dict[str, Any] = field(default_factory=dict)     # descriptor partitions opened, and not opened

    def __len__(self) -> int:
        return len(self.keys)

    @property
    def rows_sha256(self) -> str:
        return hash_ids(self.keys)


def _boxes(value: Any, canvas: int) -> np.ndarray:
    """The model-facing float32 ``(k, 4)`` target of one row's float64 transport boxes, checked before and after the
    conversion (review 2300 item 2): a box that is valid in float64 but degenerate in float32 is refused, not
    repaired."""

    array = np.asarray(value if value is not None else [], dtype=np.float64)
    if array.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    _require(array.ndim == 2 and array.shape[1] == 4, "train_rows: every box must be [x1, y1, x2, y2]")
    target = array.astype(np.float32)
    for name, values in (("transport float64", array), ("model-facing float32", target)):
        _require(bool(np.isfinite(values).all()), f"train_rows: boxes must be finite ({name})")
        _require(bool((values >= 0).all() and (values <= canvas).all()),
                 f"train_rows: boxes must lie inside the {canvas}-pixel letterboxed canvas ({name})")
        _require(bool((values[:, 2] > values[:, 0]).all() and (values[:, 3] > values[:, 1]).all()),
                 f"train_rows: every box needs a positive width and height ({name}; a box that is not representable "
                 "as a positive float32 target is refused, never repaired or dropped)")
    return target


def load_detector_data(item: Mapping[str, Any], canvases_dir: str | Path, *, canvas: int, n_folds: int) -> DetectorData:
    """Verify and load the ``train`` canvases and boxes of the detector fit; counts every exclusion."""

    root = Path(canvases_dir)
    refs = item["inputs"]
    heads = list(item["heads"])
    fold_hash = item["fold_manifest_sha256"]
    table_schema = train_rows_table_schema(refs["train_rows"])        # declared before any payload (proposal P2)
    # v1: the external status, before any descriptor, shard or table is read; v2 derives it from the typed rows.
    status = verify_localization_status(root, item) if table_schema is None else None
    shards, partitions, sizes, shards_digest = load_canvas_manifest(root, refs["canvas_manifest"], canvas=canvas,
                                                                    heads=heads, fold_manifest_sha256=fold_hash,
                                                                    scope=DETECTOR_PARTITIONS, table_schema=table_schema)
    _content_addressed(refs["train_rows"], "padchest_gr/train", ".parquet", "train_rows")
    path = _verified(root, refs["train_rows"], "train_rows")
    if table_schema is None:
        data = _read_table(path, DETECTOR_COLUMNS, (), "train_rows", "train", canvas)
    else:
        data = _read_typed_table(path, heads, "train_rows", canvas)
    order = sorted(range(len(data["upload_key"])), key=lambda i: data["upload_key"][i])
    shard, offset = _placement(data, order, "train", partitions, sizes, "train_rows")
    folds = np.array([data["outer_fold"][i] for i in order], dtype=np.int64)
    _require(bool(((folds >= 0) & (folds < n_folds)).all()), f"train_rows: outer_fold must be in 0..{n_folds - 1}")
    labels, mask = _labels(data, order, len(heads), "train_rows")
    if table_schema is not None:
        status = _typed_status(data, order, labels, mask)
    observed = {data["upload_key"][i] for out, i in enumerate(order) if mask[out, 0]}
    _require(isinstance(status, Mapping) and set(status) == observed,
             "localization status: it must cover exactly the train rows with an observed core label")
    _require(all(v in LOCALIZATION_STATES for v in status.values()),
             f"localization status: every state must be one of {LOCALIZATION_STATES}")
    keep, boxes = [], []
    counts = {"n_train_table_rows": len(order), "n_excluded_core_label_masked": 0,
              "n_excluded_positive_unlocalized": 0, "n_excluded_positive_mixed": 0, "n_positive": 0, "n_negative": 0,
              "n_boxes": 0}
    for out, i in enumerate(order):
        box = _boxes(data["boxes"][i], canvas)
        if not mask[out, 0]:
            counts["n_excluded_core_label_masked"] += 1
            continue
        state = status[data["upload_key"][i]]
        if labels[out, 0] == 1:
            _require(state != NEGATIVE, "localization status: a core-positive row is marked complete_negative")
            if state == UNLOCALIZED:
                counts["n_excluded_positive_unlocalized"] += 1
                counts["n_excluded_positive_mixed"] += int(len(box) > 0)       # some findings boxed, another not
                continue
            _require(len(box) > 0, "localization status: an all-localized core-positive row carries no box")
            counts["n_positive"] += 1
        else:
            _require(state == NEGATIVE, "localization status: a core-negative row is not marked complete_negative")
            _require(len(box) == 0, "train_rows: a core-negative row carries a box; the label and the boxes disagree")
            counts["n_negative"] += 1
        counts["n_boxes"] += len(box)
        keep.append(out)
        boxes.append(box)
    _require(counts["n_positive"] > 0, "the detector has no localized core-positive training row; stop and debug")
    counts["n_detector_rows"] = len(keep)
    if table_schema is not None:
        counts["n_excluded_positive_mixed"] = MIXED_NOT_ESTIMABLE
    idx = np.asarray(keep, dtype=np.int64)
    keys = [data["upload_key"][order[k]] for k in keep]
    hashes = {"canvas_manifest": refs["canvas_manifest"]["sha256"], "canvas_shards": shards_digest,
              "train_rows": refs["train_rows"]["sha256"], "fold_manifest": fold_hash,
              "heads_frozen": item["heads_frozen_sha256"],
              "localization_status": sha256_json(sorted(status.items()))}
    opened = sorted({p for p, path in zip(partitions, shards, strict=True) if path is not None})
    inspection = {"canvas_partitions_verified": opened,
                  "canvas_partitions_listed_not_opened": sorted(set(partitions) - set(opened)),
                  "n_shards_verified": sum(path is not None for path in shards), "n_shards_listed": len(shards),
                  "tables_read": ["train_rows"]}
    if table_schema is not None:
        inspection["train_rows_table_schema"] = table_schema
    return DetectorData(shards, canvas, keys, shard[idx], offset[idx], boxes, counts, hashes, inspection)


class DetectorRows(Dataset):
    """``(image, target)`` of one detector row: the canvas replicated to RGB in [0, 1] (the detector transform
    normalises exactly once; §8.4) and ``{"boxes": float32 (k, 4), "labels": int64 (k,) of ones}``. No augmentation
    (§8.4 specifies none). Keys are ``(epoch_index, row)`` from :class:`EpochSampler` or plain row indices."""

    def __init__(self, data: DetectorData) -> None:
        self.shards = list(data.shards)
        self.shard, self.offset, self.boxes = data.shard, data.offset, data.boxes
        self._maps: dict[int, np.ndarray] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_maps"] = {}
        return state

    def __len__(self) -> int:
        return len(self.shard)

    def __getitem__(self, key: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        row = int(key[1]) if isinstance(key, tuple) else int(key)
        shard = int(self.shard[row])
        if shard not in self._maps:
            self._maps[shard] = np.load(self.shards[shard], mmap_mode="r", allow_pickle=False)
        gray = np.array(self._maps[shard][int(self.offset[row])], dtype=np.float32, copy=True)
        image = torch.from_numpy(gray).unsqueeze(0).expand(3, -1, -1).contiguous()
        box = torch.from_numpy(np.ascontiguousarray(self.boxes[row], dtype=np.float32)).reshape(-1, 4)
        return image, {"boxes": box, "labels": torch.ones(len(box), dtype=torch.int64)}


def collate_detection(batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]]) -> tuple[list, list]:
    return [b[0] for b in batch], [b[1] for b in batch]


def make_detector_loader(data: DetectorData, *, seed: int, microbatch: int, dataloader: Mapping[str, Any],
                         num_workers: int) -> tuple[DataLoader, EpochSampler]:
    """The training loader and its stateless (seed, epoch) sampler; the loader's own seeded generator keeps the global
    torch RNG (used by the RPN and RoI samplers and restored by the checkpoints) untouched."""

    sampler = EpochSampler(np.arange(len(data), dtype=np.int64), seed)
    workers = max(0, int(num_workers))
    extra: dict[str, Any] = {}
    if workers:
        extra = {"multiprocessing_context": "spawn", "prefetch_factor": 2,
                 "persistent_workers": bool(dataloader.get("persistent_workers", False))}
    loader = DataLoader(DetectorRows(data), batch_size=microbatch, sampler=sampler, drop_last=False,
                        num_workers=workers, pin_memory=bool(dataloader.get("pin_memory", False)),
                        collate_fn=collate_detection, generator=torch.Generator().manual_seed(seed), **extra)
    return loader, sampler


__all__ = ["DETECTOR_COLUMNS", "DETECTOR_PARTITIONS", "LOCALIZATION_PENDING", "LOCALIZATION_STATES", "LOCALIZED",
           "NEGATIVE", "UNLOCALIZED", "DetectorData", "DetectorRows", "FitDataError", "collate_detection",
           "load_detector_data", "make_detector_loader", "verify_localization_status"]
