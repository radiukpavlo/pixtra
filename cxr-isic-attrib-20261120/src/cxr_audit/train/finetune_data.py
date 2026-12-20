"""Fine-tuning inputs on a cloud backend: verified PadChest-GR canvas shards, the train rows with their outer folds and
labels, and the gated ``validation_select`` labels (SPECIFICATION.md §8.1.4-8.1.5, §8.2, §12.2 and §12.6).

**Interface: the S03 transport / reader contract v1** (stream 1 producer ``cxr_audit.cloud.staging``; coordination
requests ``20261019-0021_s03-reader-contract-v1`` and ``20261019-0040_s01-s03-finetune-contract-v2``). Every file is
named in the fit spec with its SHA-256, relative to the canvases root, content-addressed, and verified before it is
parsed:

* ``canvas_manifest``: the S03-generated descriptor ``padchest_gr/manifests/<sha256>.json`` (schema
  :data:`CANVAS_SCHEMA`), exactly the keys ``schema``, ``dataset`` (``padchest_gr``), ``canvas`` (512), ``dtype``
  (``float32``), ``heads`` (the frozen head order), ``shards`` (``[{"path", "partition", "n", "bytes", "sha256"}]``,
  one global zero-based index in list order), ``fold_manifest_sha256`` and ``fold_status``. Its bytes must be the
  canonical encoding (UTF-8 ``json.dumps(sort_keys=True, indent=2)`` plus a final LF), and its fold-manifest hash must
  be the one the spec was planned with. ``fold_status`` is never evidence: no word (``ACCEPTED_SAVED_V3_MATCH``,
  ``pending``, ``VERIFIED``, ...) is accepted by itself. Fold acceptance needs the hash-bound S03 acceptance receipt,
  verified in :func:`verify_fold_acceptance`; its schema is not published yet, so every descriptor is refused there
  (stream-1 review 1318, request 1200 item 1). Each shard is ``padchest_gr/<partition>/<sha256>.npy``, a canonical NPY 1.0 float32
  ``(n, canvas, canvas)`` array with no extra bytes, finite and within [0, 1]; ``partition`` is ``train`` or
  ``validation_select`` (CPE-CXR-1: nothing else may be on a cloud volume).
* ``train_rows`` (``padchest_gr/train/<sha256>.parquet``): ``upload_key`` (unique lower-case 64-hex HMAC key),
  ``partition`` (``train``), integer ``shard`` and ``offset``, ``shape`` (``[canvas, canvas]``), ``dtype``
  (``float32``), integer ``outer_fold`` (0-4, the frozen patient-grouped fold manifest), ``labels`` (``list<int8>``
  0/1) and ``label_mask`` (``list<int8>`` 0/1) in head order; optionally ``boxes`` (not read here).
* ``validation_select_rows`` (``padchest_gr/validation_select/<sha256>.parquet``): ``upload_key``, ``partition``,
  ``shard``, ``offset``, ``shape``, ``dtype``.
* ``validation_select_labels`` (same folder): ``upload_key``, ``partition``, ``labels``, ``label_mask``; read only
  after the Freeze 1 marker verifies (``cxr_audit.provenance.gating``; ``validation_select`` outcomes need
  ``PROTOCOL_TAG.json``).

Every table is Parquet without a pandas index or any schema, field or file metadata beyond Arrow's own schema, with
no column outside the list above, in the canonical transfer order and with exactly the canonical transfer types of
stream 1's ``canonical_transfer_parquet`` (:data:`WIRE_TYPES`: strings, int64 indices and folds,
``fixed_size_list<int32>[2]`` shapes, ``list<int8>`` labels and masks, ``list<fixed_size_list<float64>[4]>`` boxes),
every column non-nullable. A masked label is the integer 0, never null, NaN or a boolean. The keys of a
partition's table cover each of its shards' offsets exactly once (a bijection), and the label keys equal the canvas
keys.

Rows are ordered by ``upload_key``; a row's index in that order is its stable identity for the sample order and the
intensity augmentation (both derived from seed, epoch and row index, as in S05; decision 36). No row key or per-row
value leaves this module except as an aggregate hash.

**Typed transport v2 (accepted design; request ``20261021-0928_v4-stream2-training_v2_table_version_field_PROPOSAL``,
synthetic only; train-only producer copy_io in main 50de6d1).** The version of ``train_rows`` is never inferred from
its columns. The fit spec declares it in ``inputs.train_rows.table_schema`` (P2), read before any payload: absent means
reader contract v1
above, unchanged; otherwise it must be exactly :data:`TRANSPORT_V2`. The producer-bound S03 descriptor must then be
:data:`CANVAS_SCHEMA_V2`, the v1 keys plus ``train_rows_table_schema`` equal to the declared version (P1), checked
before the table is opened. A v2 table is read through ``cxr_audit.cloud.typed_transport.decode`` (exact schema,
canonical bytes and the typed core geometry of every row: ``box_state`` and nullable ``boxes``), then through the same
key, partition, canvas, placement, fold and label checks as v1. The fine-tuning fits use its labels and masks only.

**Per-process canvas cache.** Modal reuses a warm container for several items of one ``.map``; the shards are hashed
and checked once per process and the verified result is kept under the canvas manifest's SHA-256 (plus the resolved
path and canvas size), so later fits in the same container only re-hash the small manifest and re-check shard sizes.
The cache lives in memory only; nothing is written to the runs volume. Shards are read through memory maps, which the
data-loader workers share through the page cache.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from cxr_audit.provenance.gating import require_partition_access
from cxr_audit.provenance.hashing import (
    hash_ids,
    is_sha256,
    sha256_bytes,
    sha256_file,
    sha256_json,
)
from cxr_audit.train.fit_spec import resolve
from cxr_audit.train.pretrain_data import epoch_order, intensity_scale

CANVAS_SCHEMA = "cxr_audit.padchest_canvases/1"
CANVAS_SCHEMA_V2 = "cxr_audit.padchest_canvases/2"          # accepted design P1; copy_io emits it (train-only)
TRANSPORT_V2 = "cxr_audit.transport_table/2"                 # cxr_audit.cloud.typed_transport.TABLE_SCHEMA
CLOUD_PARTITIONS = ("train", "validation_select")
DESCRIPTOR_KEYS = frozenset({"schema", "dataset", "canvas", "dtype", "heads", "shards", "fold_manifest_sha256",
                             "fold_status"})
DESCRIPTOR_KEYS_V2 = DESCRIPTOR_KEYS | {"train_rows_table_schema"}
SHARD_KEYS = frozenset({"path", "partition", "n", "bytes", "sha256"})
CANVAS_COLUMNS = ("upload_key", "partition", "shard", "offset", "shape", "dtype")
LABEL_COLUMNS = ("labels", "label_mask")
TRAIN_COLUMNS = (*CANVAS_COLUMNS, "outer_fold", *LABEL_COLUMNS)
TRAIN_OPTIONAL = ("boxes",)
VAL_LABEL_COLUMNS = ("upload_key", "partition", *LABEL_COLUMNS)
_KEY = re.compile(r"^[0-9a-f]{64}$")


class FitDataError(PermissionError):
    """An input failed its hash, schema, partition or leakage check; nothing is trained on it."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FitDataError(message)


def _verified(root: Path, ref: Mapping[str, str], what: str) -> Path:
    path = resolve(root, ref)
    _require(path.is_file(), f"{what}: {ref['path']} not found under the canvases root")
    _require(sha256_file(path) == ref["sha256"], f"{what}: SHA-256 differs from the fit spec")
    return path


def train_rows_table_schema(ref: Any) -> str | None:
    """The ``train_rows`` table version the fit spec declares (proposal P2), read before any payload: ``None`` for the
    published reader contract v1, else exactly :data:`TRANSPORT_V2`. Never inferred from the table's columns."""

    _require(isinstance(ref, Mapping), "train_rows: the input reference must be an object")
    if "table_schema" not in ref:
        return None
    _require(ref["table_schema"] == TRANSPORT_V2,
             f"train_rows: a declared table_schema must be exactly {TRANSPORT_V2!r}, not {ref['table_schema']!r}")
    return TRANSPORT_V2


def _content_addressed(ref: Mapping[str, str], folder: str, suffix: str, what: str) -> None:
    _require(ref.get("path") == f"{folder}/{ref.get('sha256')}{suffix}",
             f"{what}: S03 stages it content-addressed as {folder}/<sha256>{suffix}, not {ref.get('path')!r}")


@dataclass
class RowTable:
    keys: list[str]
    shard: np.ndarray
    offset: np.ndarray
    labels: np.ndarray            # (n, H) float32; masked entries are 0
    mask: np.ndarray              # (n, H) bool
    fold: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.keys)


@dataclass
class FitData:
    shards: list[str]
    canvas: int
    heads: list[str]
    train: RowTable
    val: RowTable
    rows: np.ndarray                              # indices of the train table this fit trains on
    fold: int | None
    n_excluded: int
    input_hashes: dict[str, str] = field(default_factory=dict)

    @property
    def train_rows_sha256(self) -> str:
        return hash_ids(self.train.keys[int(i)] for i in self.rows)

    @property
    def val_rows_sha256(self) -> str:
        return hash_ids(self.val.keys)


_CANVAS_CACHE: dict[tuple[str, str, int], dict[str, Any]] = {}
CANVAS_CACHE_STATS = {"loads": 0, "hits": 0}


def clear_canvas_cache() -> None:
    _CANVAS_CACHE.clear()
    CANVAS_CACHE_STATS.update(loads=0, hits=0)


FOLD_RECEIPT_PENDING = "S03 acceptance receipt required; schema pending"


def verify_fold_acceptance(root: Path, *, descriptor_sha256: str, fold_manifest_sha256: str) -> None:
    """The single place where the S03 acceptance receipt will be verified: written only by the actual fold comparison
    and S03 acceptance code, versioned, and bound by hash to the fold manifest, the tables, this descriptor and the
    code commit (request 1200 item 1; stream-1 contract "Fold binding is pending"). Its schema, path and producer are
    not published, so nothing is invented here and every descriptor is refused, whatever its ``fold_status`` word."""

    raise FitDataError(f"{FOLD_RECEIPT_PENDING}: canvas descriptor {descriptor_sha256} with fold manifest "
                       f"{fold_manifest_sha256} has no verifiable acceptance receipt, and no fold status word is "
                       "accepted by itself; nothing is trained")


def load_canvas_manifest(root: Path, ref: Mapping[str, str], *, canvas: int, heads: list[str],
                         fold_manifest_sha256: str, scope: tuple[str, ...] = CLOUD_PARTITIONS,
                         table_schema: str | None = None,
                         ) -> tuple[list[str | None], list[str], list[int], str]:
    """(shard paths, shard partitions, shard sizes, combined shard hash) after every shard of the ``scope`` partitions
    verified (once per process for one manifest and scope; later calls re-hash the manifest itself and re-check those
    shards' sizes). The fold acceptance (:func:`verify_fold_acceptance`) is verified first, on every call, before the
    descriptor or any shard is read or hashed and before the cache is consulted.

    The whole descriptor is always checked (keys, partitions, counts, hashes, content-addressed paths), so the global
    shard indices are those of the complete descriptor; only shards of a partition outside ``scope`` are neither
    resolved, hashed nor opened, and their path is ``None`` (S09 reads ``train`` only, so a combined descriptor's
    ``validation_select`` canvases stay unopened; review 2300 item 3). ``table_schema`` is the fit spec's declared
    ``train_rows`` version (:func:`train_rows_table_schema`): ``None`` needs a v1 descriptor, :data:`TRANSPORT_V2` a
    :data:`CANVAS_SCHEMA_V2` descriptor that declares the same version."""

    _require(table_schema in (None, TRANSPORT_V2), f"train_rows table version must be None or {TRANSPORT_V2!r}")
    _require(len(scope) > 0 and set(scope) <= set(CLOUD_PARTITIONS) and len(set(scope)) == len(scope),
             f"the verified partitions must be a subset of {CLOUD_PARTITIONS}")
    _content_addressed(ref, "padchest_gr/manifests", ".json", "canvas_manifest")
    # Before any descriptor or shard read, hash or cache reuse (request 1336 item 3).
    verify_fold_acceptance(root, descriptor_sha256=ref["sha256"], fold_manifest_sha256=fold_manifest_sha256)
    path = _verified(root, ref, "canvas_manifest")
    key = (ref["sha256"], str(path), int(canvas), tuple(sorted(scope)))
    cached = _CANVAS_CACHE.get(key)
    if cached is not None:
        _require(cached["table_schema"] == table_schema,
                 "the canvas descriptor's train_rows table version differs from the fit spec")
        _require(cached["heads"] == heads, "the canvas manifest's head order differs from the fit spec")
        _require(cached["fold"] == fold_manifest_sha256, "the canvas manifest's fold manifest differs from the fit spec")
        _require(all(p is None or Path(p).stat().st_size == n for p, n in zip(cached["paths"], cached["bytes"],
                                                                             strict=True)),
                 "a verified shard changed size since it was hashed in this process")
        CANVAS_CACHE_STATS["hits"] += 1
        paths, partitions, sizes, digest = cached["paths"], cached["partitions"], cached["sizes"], cached["digest"]
    else:
        paths, partitions, sizes, nbytes, digest = _verify_manifest(root, path, canvas=canvas, heads=heads,
                                                                    fold_manifest_sha256=fold_manifest_sha256,
                                                                    scope=scope, table_schema=table_schema)
        _CANVAS_CACHE[key] = {"paths": paths, "partitions": partitions, "sizes": sizes, "bytes": nbytes,
                              "digest": digest, "heads": list(heads), "fold": fold_manifest_sha256,
                              "table_schema": table_schema}
        CANVAS_CACHE_STATS["loads"] += 1
    return list(paths), list(partitions), list(sizes), digest


def _check_npy(path: Path, *, n: int, canvas: int, what: str) -> None:
    """Canonical NPY 1.0 header (no comment or padding trick), float32 ``(n, canvas, canvas)``, no extra bytes,
    finite values within [0, 1]."""

    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise FitDataError(f"{what}: not a numeric NPY array ({type(exc).__name__})") from exc
    _require(isinstance(array, np.memmap) and array.dtype == np.dtype("float32") and array.shape == (n, canvas, canvas)
             and array.offset + array.nbytes == path.stat().st_size,
             f"{what}: must be exactly one float32 ({n}, {canvas}, {canvas}) NPY array without extra bytes")
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, np.lib.format.header_data_from_array_1_0(array))
    with path.open("rb") as handle:
        _require(handle.read(array.offset) == header.getvalue(), f"{what}: the NPY header is not the canonical 1.0 header")
    for start in range(0, n, 16):
        chunk = np.asarray(array[start:start + 16])
        _require(bool(np.isfinite(chunk).all()) and float(chunk.min()) >= 0.0 and float(chunk.max()) <= 1.0,
                 f"{what}: canvas values must be finite and within [0, 1]")
    del array


def _verify_manifest(root: Path, path: Path, *, canvas: int, heads: list[str], fold_manifest_sha256: str,
                     scope: tuple[str, ...] = CLOUD_PARTITIONS, table_schema: str | None = None,
                     ) -> tuple[list[str | None], list[str], list[int], list[int], str]:
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise FitDataError(f"canvas_manifest is not UTF-8 JSON ({exc})") from exc
    keys, schema = (DESCRIPTOR_KEYS, CANVAS_SCHEMA) if table_schema is None else (DESCRIPTOR_KEYS_V2, CANVAS_SCHEMA_V2)
    _require(isinstance(manifest, dict) and set(manifest) == keys,
             f"canvas_manifest must hold exactly the descriptor keys {sorted(keys)}")
    _require(raw == (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8"),
             "canvas_manifest is not the canonical S03 encoding (sorted keys, indent 2, final LF)")
    _require(manifest["schema"] == schema and manifest["dataset"] == "padchest_gr",
             f"canvas_manifest needs schema {schema} for padchest_gr")
    if table_schema is not None:
        # The producer-bound version (proposal P1) must equal the fit spec's declaration before any table is opened.
        _require(manifest["train_rows_table_schema"] == table_schema,
                 "the canvas descriptor's train_rows table version differs from the fit spec")
    _require(manifest["canvas"] == canvas and manifest["dtype"] == "float32",
             f"canvas_manifest must hold float32 canvases of {canvas} pixels")
    _require(manifest["heads"] == heads, "the canvas manifest's head order differs from the fit spec")
    _require(is_sha256(manifest["fold_manifest_sha256"]) and manifest["fold_manifest_sha256"] == fold_manifest_sha256,
             "the canvas manifest's fold manifest differs from the one the fit was planned with")
    shards = manifest["shards"]
    _require(isinstance(shards, list) and len(shards) > 0, "canvas_manifest lists no shards")
    paths, partitions, sizes, nbytes, digests = [], [], [], [], []
    for i, shard in enumerate(shards):
        _require(isinstance(shard, dict) and set(shard) == SHARD_KEYS, f"shard {i}: exactly the keys {sorted(SHARD_KEYS)}")
        _require(shard["partition"] in CLOUD_PARTITIONS,
                 f"shard {i}: only train and validation_select canvases may be on a cloud volume (CPE-CXR-1)")
        _require(type(shard["n"]) is int and shard["n"] >= 1 and type(shard["bytes"]) is int
                 and is_sha256(shard["sha256"]) and shard["sha256"] not in digests,
                 f"shard {i}: n, bytes or SHA-256 is invalid or repeated")
        ref = {"path": shard["path"], "sha256": shard["sha256"]}
        _content_addressed(ref, f"padchest_gr/{shard['partition']}", ".npy", f"shard {i}")
        if shard["partition"] in scope:
            shard_path = _verified(root, ref, f"shard {i}")
            _require(shard_path.stat().st_size == shard["bytes"], f"shard {i}: byte count differs")
            _check_npy(shard_path, n=shard["n"], canvas=canvas, what=f"shard {i}")
            paths.append(str(shard_path))
        else:
            paths.append(None)                          # outside the scope: never resolved, hashed or opened here
        partitions.append(shard["partition"])
        sizes.append(int(shard["n"]))
        nbytes.append(int(shard["bytes"]))
        digests.append(shard["sha256"])
    return paths, partitions, sizes, nbytes, sha256_json(digests)


# The canonical transfer types and column order of stream 1's ``cloud.staging.canonical_transfer_parquet``
# (docs/protocols/S03_TRANSPORT_CONTRACT.md "Transfer tables"; request 1336 item 2). Accepted exactly, never a variant.
WIRE_ORDER = ("upload_key", "partition", "shard", "offset", "shape", "dtype", "outer_fold", "labels", "label_mask",
              "boxes")
WIRE_TYPES = {"upload_key": "string", "partition": "string", "shard": "an int64 integer column",
              "offset": "an int64 integer column", "shape": "fixed_size_list<int32>[2]", "dtype": "string",
              "outer_fold": "an int64 integer column", "labels": "list<int8>", "label_mask": "list<int8>",
              "boxes": "list<fixed_size_list<float64>[4]>"}


def _wire_type_ok(name: str, kind: Any) -> bool:
    import pyarrow as pa

    if name in ("upload_key", "partition", "dtype"):
        return bool(pa.types.is_string(kind))
    if name in ("shard", "offset", "outer_fold"):
        return bool(pa.types.is_int64(kind))
    if name == "shape":
        return bool(pa.types.is_fixed_size_list(kind) and kind.list_size == 2 and pa.types.is_int32(kind.value_type))
    if name in LABEL_COLUMNS:
        return bool(pa.types.is_list(kind) and pa.types.is_int8(kind.value_type))
    if name == "boxes":
        inner = kind.value_type if pa.types.is_list(kind) else None
        return bool(inner is not None and pa.types.is_fixed_size_list(inner) and inner.list_size == 4
                    and pa.types.is_float64(inner.value_type))
    return False


def _read_table(path: Path, required: tuple[str, ...], optional: tuple[str, ...], what: str,
                partition: str, canvas: int) -> dict[str, list[Any]]:
    """The typed, metadata-free Parquet table of one partition, as Python lists (keys checked)."""

    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow

    def has_metadata(arrow_field: Any) -> bool:
        kind = arrow_field.type
        return bool(arrow_field.metadata) or any(has_metadata(kind.field(i)) for i in range(kind.num_fields))
    _require(not schema.metadata and not any(has_metadata(f) for f in schema)
             and not set(parquet.metadata.metadata or {}) - {b"ARROW:schema"},
             f"{what}: Parquet must carry no pandas index and no schema, field or file metadata")
    names = schema.names
    _require(len(set(names)) == len(names) and set(required) <= set(names) <= set(required) | set(optional),
             f"{what}: columns must be exactly {required} (optionally {optional})")
    _require(names == [c for c in WIRE_ORDER if c in names],
             f"{what}: columns must follow the canonical transfer order {WIRE_ORDER}")
    _require(not any(f.nullable for f in schema), f"{what}: every column must be non-nullable, as the canonical "
                                                  "transfer encoder writes it")
    for arrow_field in schema:
        _require(_wire_type_ok(arrow_field.name, arrow_field.type),
                 f"{what}: {arrow_field.name} must be {WIRE_TYPES[arrow_field.name]} "
                 f"(the canonical transfer type), not {arrow_field.type}")
    data = parquet.read().to_pydict()
    _row_checks(data, parquet.metadata.num_rows, what, partition, canvas)
    return data


def _row_checks(data: Mapping[str, list[Any]], n: int, what: str, partition: str, canvas: int) -> None:
    _require(n > 0, f"{what} is empty")
    keys = data["upload_key"]
    _require(all(isinstance(k, str) and _KEY.fullmatch(k) for k in keys), f"{what}: invalid pseudonymous keys")
    _require(len(set(keys)) == n, f"{what}: duplicate pseudonymous keys")
    _require(all(p == partition for p in data["partition"]),
             f"{what}: every row must belong to {partition} (no validation_gate, test, RSNA or MIMIC row is allowed)")
    if "shape" in data:
        _require(all(s == [canvas, canvas] for s in data["shape"]) and all(d == "float32" for d in data["dtype"]),
                 f"{what}: every row must describe a float32 {canvas} x {canvas} canvas")


def _read_typed_table(path: Path, heads: list[str], what: str, canvas: int) -> dict[str, list[Any]]:
    """A typed transport v2 ``train`` table (:data:`TRANSPORT_V2`), as Python lists: the exact schema, canonical bytes
    and every row's typed core geometry through the producer's own ``typed_transport.decode``, then the v1 key,
    partition and canvas checks. Only a fit spec and a descriptor that both declare v2 reach this reader."""

    import pyarrow as pa

    from cxr_audit.cloud import typed_transport
    from cxr_audit.cloud.allowlist import CloudPolicyError

    try:
        rows = typed_transport.decode(path.read_bytes(), heads)
    except (CloudPolicyError, pa.ArrowException, OSError, ValueError, TypeError) as exc:
        raise FitDataError(f"{what}: the typed transport v2 table is refused ({exc})") from None
    data = {name: [row[name] for row in rows] for name in typed_transport.schema().names}
    _row_checks(data, len(rows), what, "train", canvas)
    return data


def _labels(data: Mapping[str, list[Any]], order: list[int], n_heads: int, what: str) -> tuple[np.ndarray, np.ndarray]:
    labels = np.zeros((len(order), n_heads), dtype=np.float32)
    mask = np.zeros((len(order), n_heads), dtype=np.bool_)
    for out, i in enumerate(order):
        values, observed = data["labels"][i], data["label_mask"][i]
        _require(isinstance(values, list) and isinstance(observed, list) and len(values) == n_heads
                 and len(observed) == n_heads, f"{what}: every label vector must have {n_heads} entries")
        for h in range(n_heads):
            _require(observed[h] in (0, 1) and values[h] in (0, 1) and not isinstance(values[h], bool),
                     f"{what}: labels and masks must be binary integers (no null, NaN or boolean label)")
            if observed[h]:
                labels[out, h] = float(values[h])
                mask[out, h] = True
            else:
                _require(values[h] == 0, f"{what}: a masked label must be the canonical 0")
    return labels, mask


def _placement(data: Mapping[str, list[Any]], order: list[int], partition: str, partitions: list[str],
               sizes: list[int], what: str) -> tuple[np.ndarray, np.ndarray]:
    """Shard and offset of every row; the rows must cover each of the partition's shard offsets exactly once."""

    shard = np.array([data["shard"][i] for i in order], dtype=np.int64)
    offset = np.array([data["offset"][i] for i in order], dtype=np.int64)
    _require(bool(((shard >= 0) & (shard < len(partitions))).all()), f"{what}: shard index out of range")
    _require(all(partitions[s] == partition for s in shard), f"{what}: a row points into another partition's shard")
    own = [i for i, p in enumerate(partitions) if p == partition]
    _require(len(np.unique(shard * (max(sizes) + 1) + offset)) == len(order),
             f"{what}: two keys point to the same canvas row")
    for index in own:
        found = np.sort(offset[shard == index])
        _require(np.array_equal(found, np.arange(sizes[index])),
                 f"{what}: the keys do not cover every row of shard {index} exactly once")
    return shard, offset


def load_fit_data(item: Mapping[str, Any], canvases_dir: str | Path, *, canvas: int, n_folds: int,
                  marker_root: str | Path) -> FitData:
    """Verify and load every input of one fit; the ``validation_select`` labels only after the Freeze 1 marker."""

    root = Path(canvases_dir)
    refs = item["inputs"]
    heads = list(item["heads"])
    n_heads = len(heads)
    fold_hash = item["fold_manifest_sha256"]
    table_schema = train_rows_table_schema(refs["train_rows"])          # declared before any payload (proposal P2)
    shards, partitions, sizes, shards_digest = load_canvas_manifest(root, refs["canvas_manifest"], canvas=canvas,
                                                                    heads=heads, fold_manifest_sha256=fold_hash,
                                                                    table_schema=table_schema)

    _content_addressed(refs["train_rows"], "padchest_gr/train", ".parquet", "train_rows")
    train_path = _verified(root, refs["train_rows"], "train_rows")
    if table_schema is None:
        train_data = _read_table(train_path, TRAIN_COLUMNS, TRAIN_OPTIONAL, "train_rows", "train", canvas)
    else:
        train_data = _read_typed_table(train_path, heads, "train_rows", canvas)
    order = sorted(range(len(train_data["upload_key"])), key=lambda i: train_data["upload_key"][i])
    t_shard, t_offset = _placement(train_data, order, "train", partitions, sizes, "train_rows")
    folds = np.array([train_data["outer_fold"][i] for i in order], dtype=np.int64)
    _require(bool(((folds >= 0) & (folds < n_folds)).all()), f"train_rows: outer_fold must be in 0..{n_folds - 1}")
    t_labels, t_mask = _labels(train_data, order, n_heads, "train_rows")
    train = RowTable([train_data["upload_key"][i] for i in order], t_shard, t_offset, t_labels, t_mask, folds)

    for name in ("validation_select_rows", "validation_select_labels"):
        _content_addressed(refs[name], "padchest_gr/validation_select", ".parquet", name)
    val_data = _read_table(_verified(root, refs["validation_select_rows"], "validation_select_rows"), CANVAS_COLUMNS,
                           (), "validation_select_rows", "validation_select", canvas)
    v_order = sorted(range(len(val_data["upload_key"])), key=lambda i: val_data["upload_key"][i])
    v_shard, v_offset = _placement(val_data, v_order, "validation_select", partitions, sizes, "validation_select_rows")
    v_keys = [val_data["upload_key"][i] for i in v_order]
    _require(not set(v_keys) & set(train.keys), "a pseudonymous key appears in train and validation_select")

    # Sealing (SPECIFICATION.md §12.6): checked again immediately before the outcome-bearing file is opened.
    require_partition_access("validation_select", marker_root, purpose="outcomes")
    label_path = _verified(root, refs["validation_select_labels"], "validation_select_labels")
    label_data = _read_table(label_path, VAL_LABEL_COLUMNS, (), "validation_select_labels", "validation_select", canvas)
    position = {k: i for i, k in enumerate(label_data["upload_key"])}
    _require(set(position) == set(v_keys), "validation_select labels and canvases cover different rows")
    v_labels, v_mask = _labels(label_data, [position[k] for k in v_keys], n_heads, "validation_select_labels")
    val = RowTable(v_keys, v_shard, v_offset, v_labels, v_mask)
    core = val.labels[val.mask[:, 0], 0]
    _require(core.size > 0 and 0 < core.sum() < core.size,
             "validation_select core-head labels lack a class: the early-stopping AP is undefined (stop and debug)")

    fold = item.get("fold")
    if fold is None:
        rows = np.arange(len(train), dtype=np.int64)
    else:
        held_out = train.fold == int(fold)
        _require(bool(held_out.any()) and not bool(held_out.all()), f"outer fold {fold} is empty or covers every row")
        rows = np.flatnonzero(~held_out).astype(np.int64)
    n_excluded = len(train) - len(rows)
    hashes = {"canvas_manifest": refs["canvas_manifest"]["sha256"], "canvas_shards": shards_digest,
              "train_rows": refs["train_rows"]["sha256"],
              "validation_select_rows": refs["validation_select_rows"]["sha256"],
              "validation_select_labels": refs["validation_select_labels"]["sha256"],
              "fold_manifest": fold_hash, "heads_frozen": item["heads_frozen_sha256"]}
    return FitData(shards, canvas, heads, train, val, rows, fold, n_excluded, hashes)


class CanvasRows(Dataset):
    """Canvas, targets and mask of one row. Training keys are ``(epoch_index, row)`` and get the intensity scale of
    (seed, epoch, row) (SPECIFICATION.md §8.2 step 6: multiply, clip to [0, 1], then the channel normalisation);
    evaluation keys are plain row indices and get no augmentation."""

    def __init__(self, shards: list[str], table: RowTable, *, seed: int, interval: list[float],
                 mean: list[float], std: list[float]) -> None:
        self.shards = list(shards)
        self.shard, self.offset = table.shard, table.offset
        self.labels, self.mask = table.labels, table.mask
        self.seed, self.interval = int(seed), [float(v) for v in interval]
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        self._maps: dict[int, np.ndarray] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_maps"] = {}
        return state

    def __len__(self) -> int:
        return len(self.shard)

    def _canvas(self, row: int) -> np.ndarray:
        shard = int(self.shard[row])
        if shard not in self._maps:
            self._maps[shard] = np.load(self.shards[shard], mmap_mode="r", allow_pickle=False)
        return np.array(self._maps[shard][int(self.offset[row])], dtype=np.float32, copy=True)

    def __getitem__(self, key: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(key, tuple):
            epoch_index, row = int(key[0]), int(key[1])
            gray = self._canvas(row)
            gray *= intensity_scale(self.seed, epoch_index, row, self.interval)
            np.clip(gray, 0, 1, out=gray)
        else:
            row = int(key)
            gray = self._canvas(row)
        x = (torch.from_numpy(gray).unsqueeze(0).expand(3, -1, -1) - self.mean) / self.std
        return x, torch.from_numpy(self.labels[row]), torch.from_numpy(self.mask[row])


class EpochSampler(Sampler):
    """Yields ``(epoch_index, row)`` in the order :func:`epoch_order` derives from (seed, epoch); stateless across
    resumes, so a resumed fit sees the same rows in the same order (decision 36)."""

    def __init__(self, rows: np.ndarray, seed: int) -> None:
        self.rows = np.asarray(rows, dtype=np.int64)
        self.seed = int(seed)
        self.epoch_index = 0

    def set_epoch(self, epoch_index: int) -> None:
        self.epoch_index = int(epoch_index)

    def order(self, epoch_index: int) -> np.ndarray:
        return epoch_order(self.rows, self.seed, epoch_index)

    def __iter__(self) -> Iterator[tuple[int, int]]:
        epoch = self.epoch_index
        return iter([(epoch, int(r)) for r in self.order(epoch)])

    def __len__(self) -> int:
        return len(self.rows)


def order_sha256(order: np.ndarray) -> str:
    """Aggregate hash of one epoch's minibatch order (row indices, never keys)."""

    return sha256_bytes(np.ascontiguousarray(order, dtype=np.int64).tobytes())


def make_loaders(data: FitData, *, seed: int, microbatch: int, recipe: Mapping[str, Any],
                 num_workers: int) -> tuple[DataLoader, EpochSampler, DataLoader]:
    """Training loader (persistent workers when configured), its sampler and the ordered evaluation loader.

    Each loader has its own seeded generator, so creating an iterator never draws from the global torch RNG (which
    the stochastic depth of ConvNeXt-T uses and the checkpoints restore)."""

    interval, mean, std = recipe["intensity_scale_uniform"], recipe["mean"], recipe["std"]
    train_set = CanvasRows(data.shards, data.train, seed=seed, interval=interval, mean=mean, std=std)
    val_set = CanvasRows(data.shards, data.val, seed=seed, interval=interval, mean=mean, std=std)
    sampler = EpochSampler(data.rows, seed)
    workers = max(0, int(num_workers))
    extra: dict[str, Any] = {}
    if workers:
        extra = {"multiprocessing_context": "spawn", "prefetch_factor": 2,
                 "persistent_workers": bool(recipe["dataloader"].get("persistent_workers", False))}
    train_loader = DataLoader(train_set, batch_size=microbatch, sampler=sampler, drop_last=False, num_workers=workers,
                              pin_memory=bool(recipe["dataloader"].get("pin_memory", False)),
                              generator=torch.Generator().manual_seed(seed), **extra)
    val_loader = DataLoader(val_set, batch_size=microbatch, shuffle=False, drop_last=False, num_workers=0,
                            generator=torch.Generator().manual_seed(seed))
    return train_loader, sampler, val_loader
