"""Adapters for the local S02 canvas caches and the S06 (selected), S07 and S08 checkpoints read by S11, S15 and S17.

* **Canvases** (Codex review of 8eb71c6, finding 4; of c37f994, finding 9): the local cache of stream 1's S02
  producer (``cxr_audit.padchest_local_cache/1``, ``data/padchest_canvas.py`` at ca74676, with the explicit unit
  receipt schema ``cxr_audit.padchest_cache_unit/1`` of 00b3183):
  ``identity.json`` (the global identity), ``manifest.json`` (status, ``identity_sha256``, the source-row, included,
  excluded and shard totals, and the unit list with each ``receipt.json`` hash and its included and excluded counts)
  and ``shard-NNNNNN/`` units holding ``canvases.npy`` (float32 N x 512 x 512 in [0, 1], the locked
  ``data.canvas.to_canvas`` output), ``rows.csv`` (``sample_id``, ``source_row``, ``shard``, ``offset``) and
  ``geometry.parquet`` (the producer's exact schema: per row ``image_w``, ``image_h``, ``canvas_w``, ``canvas_h``,
  ``scale_x``, ``scale_y``, ``pad_x``, ``pad_y``, ...). Each unit's receipt has its **own** identity
  (``cache_identity_sha256`` = ``sha256_json`` of the global identity, ``index``, ``start``, ``source_rows`` and the
  producer's ``source_records_sha256``), the included count and the list of excluded source rows. The consumer
  verifies the identity hash against the global identity and the manifest, the unit sequence (index, start, full
  shards except the last), that included plus excluded rows cover exactly the unit's source range in canonical
  order, the receipt and file hashes, the row-key, geometry and offset cross-links, the QC flags and the manifest
  totals, and binds the accepted source provenance (:attr:`Canvases.provenance`) without reopening any annotation:
  the source-record hashes stay the producer's upstream obligation. A native pixel edge ``(x, y)`` maps to ``(scale_x
  x + pad_x, scale_y y + pad_y)`` on its own row's canvas, and the content box is ``(pad_x, pad_y, pad_x + canvas_w,
  pad_y + canvas_h)``. The partition's latent gate is checked before any cache file is read or hashed.
* **ETM canvases** (§10.1): the same format rendered by :func:`cxr_audit.extract.etm_passes.etm_canvas` (long side
  480 centred on a zero-padded 512 canvas; ``pad_x``/``pad_y`` include the 16-pixel frame) under
  ``canvases/<dataset>/etm/<partition>/`` with ``identity.renderer`` = :data:`ETM_RENDERER`. No real producer exists
  yet, so a real S15 run refuses (``PENDING_ETM_RENDERER``); the synthetic fixture renders it with that function.

Implementation readings (to confirm with stream 1): the folder ``canvases/<dataset>/<partition>/`` for every
partition (stream 1 builds train only so far, so the other partitions refuse until their caches exist); the accepted
status ``ANALYSIS_ELIGIBLE`` (``BUILT_NOT_YET_ANALYSIS_ELIGIBLE`` and ``PARTIAL`` are refused); and a cache marked
``SYNTHETIC_FIXTURE`` that is read only in a synthetic run root, where it is the only status read (stream-2 review of
435d1c6, finding 1: a real cache is never read in a synthetic run root).

* **Checkpoints** (stream-2 review of 435d1c6, finding 3): stream 2's native completed fit folder, unchanged from
  ``train/finetune.py`` at 06c65c2, copied to ``checkpoints/<fit_id>/`` with ``fit_id`` from
  :func:`cxr_audit.stageio.selection.resolve_slot` (``S07-<cell>-s<seed>``, ``S08-<cell>-s<seed>-f<k>`` with ``k`` the
  excluded outer fold, and for the selection-seed full slot of a factorial cell the selected S06 fit
  ``S06-<cell>-s17-lr<x>`` named by the marker-bound Freeze 2 inventory; integrator disposition
  ``requests/20261022_S3_seed17_selected_S06_identity_disposition.md``): exactly ``best_weights.pt`` (``torch.save``
  of the whole ``AuditCell.state_dict()`` of the selected epoch), its ``best_weights.pt.sha256`` sidecar and
  ``fit_record.json`` (``cxr_audit.fit_record/1``). See
  :func:`load_checkpoint` for the checks. A synthetic fixture's fit record also carries :data:`SYNTHETIC_FIT` (its tiny
  architecture); it loads only in a synthetic run root, and a real fit never loads there.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import Layout, read_json, write_json

CACHE_SCHEMA = "cxr_audit.padchest_local_cache/1"
CACHE_FILES = ("canvases.npy", "rows.csv", "geometry.parquet")
ROW_COLUMNS = ["sample_id", "source_row", "shard", "offset"]
GEOMETRY_COLUMNS = ("sample_id", "source_row", "shard", "offset", "image_w", "image_h", "canvas_w", "canvas_h",
                    "scale_x", "scale_y", "pad_x", "pad_y", "p_lo", "p_hi", "pad_fraction", "qc_finite",
                    "qc_nonconstant")
GEOMETRY_SCHEMA = (("sample_id", "string"), ("source_row", "int64"), ("shard", "int32"), ("offset", "int32"),
                   ("image_w", "int32"), ("image_h", "int32"), ("canvas_w", "int32"), ("canvas_h", "int32"),
                   ("scale_x", "double"), ("scale_y", "double"), ("pad_x", "int32"), ("pad_y", "int32"),
                   ("p_lo", "double"), ("p_hi", "double"), ("pad_fraction", "double"), ("qc_finite", "bool"),
                   ("qc_nonconstant", "bool"))                           # stream 1's GEOMETRY schema, exactly
UNIT_IDENTITY = ("cache_identity_sha256", "index", "start", "source_rows", "source_records_sha256")
UNIT_SCHEMA = "cxr_audit.padchest_cache_unit/1"           # every receipt.json since stream 1 00b3183
EXCLUSION_REASONS = ("DECODE_FAILURE", "nonfinite_intensity", "zero_percentile_span")
ETM_LONG_SIDE = 480
ACCEPTED_STATUS = "ANALYSIS_ELIGIBLE"
SYNTHETIC_STATUS = "SYNTHETIC_FIXTURE"
ETM_RENDERER = "etm_long_side_480_zero_padded_512"
CANVAS = 512
BEST_WEIGHTS = "best_weights.pt"                 # stream 2, train/finetune_loop.py and train/finetune.py at 06c65c2
FIT_RECORD = "fit_record.json"
FIT_RECORD_SCHEMA = "cxr_audit.fit_record/1"
FIT_FILES = (BEST_WEIGHTS, BEST_WEIGHTS + ".sha256", FIT_RECORD)
SYNTHETIC_FIT = "synthetic_fixture"              # never written by stream 2: {"arch": SYNTHETIC_ARCH} of a fixture


class CacheAbsent(ContractError):
    """The partition's canvas cache has not been delivered (the only pending condition; integrity failures differ)."""


@dataclass(frozen=True)
class Canvases:
    sample_ids: tuple[str, ...]
    shards: tuple[np.ndarray, ...]                 # memory-mapped float32 n_k x 512 x 512
    where: np.ndarray                              # n x 2 (shard, offset)
    geometry: Mapping[str, np.ndarray]             # per-row GEOMETRY_COLUMNS
    provenance: Mapping[str, Any] | None = None    # the accepted cache identity and source-record hashes

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _rows(self, idx: Sequence[int]) -> np.ndarray:
        if not len(idx):
            return np.zeros((0, CANVAS, CANVAS), dtype=np.float32)
        return np.stack([np.asarray(self.shards[s][o], dtype=np.float32) for s, o in self.where[list(idx)]])

    def batch(self, start: int, stop: int) -> np.ndarray:
        return self._rows(range(start, min(stop, len(self))))

    def index(self, sample_ids: Sequence[str]) -> list[int]:
        pos = {s: i for i, s in enumerate(self.sample_ids)}
        missing = [s for s in sample_ids if s not in pos]
        if missing:
            raise ContractError(f"{len(missing)} sample id(s) have no canvas")
        return [pos[s] for s in sample_ids]

    def subset(self, sample_ids: Sequence[str]) -> np.ndarray:
        return self._rows(self.index(sample_ids))

    def to_canvas(self, sample_id: str, boxes) -> list[tuple[float, float, float, float]]:
        """Native ``xyxy`` pixel-edge rectangles on this row's canvas (its own x and y scales and padding)."""

        i = self.index([sample_id])[0]
        sx, sy, px, py = (float(self.geometry[k][i]) for k in ("scale_x", "scale_y", "pad_x", "pad_y"))
        return [(sx * x0 + px, sy * y0 + py, sx * x1 + px, sy * y1 + py) for x0, y0, x1, y1 in boxes]

    def content_box(self, sample_id: str) -> tuple[float, float, float, float]:
        i = self.index([sample_id])[0]
        px, py = float(self.geometry["pad_x"][i]), float(self.geometry["pad_y"][i])
        return px, py, px + float(self.geometry["canvas_w"][i]), py + float(self.geometry["canvas_h"][i])


def _int(x: Any) -> bool:
    return type(x) is int


def _verify_unit(folder: Path, unit: Mapping[str, Any], *, identity_sha256: str, index: int, start: int,
                 shard_size: int, etm: bool):
    """One ``shard-NNNNNN`` unit of the S02 cache against the manifest entry, its position and the global identity
    hash; returns (canvases, sample ids, geometry, receipt)."""

    import pyarrow.parquet as pq

    from cxr_audit.provenance.hashing import hash_ids, is_sha256, sha256_file

    path = folder / str(unit.get("directory"))
    if unit.get("directory") != f"shard-{index:06d}" or path.parent != folder or not (path / "receipt.json").is_file():
        raise ContractError(f"{folder.name}: unit {unit.get('directory')!r} is missing or out of sequence")
    if sha256_file(path / "receipt.json") != unit.get("receipt_sha256"):
        raise ContractError(f"{path.name}: receipt changed after the build")
    receipt = read_json(path / "receipt.json")
    if not isinstance(receipt, Mapping) or receipt.get("schema") != UNIT_SCHEMA:
        raise ContractError(f"{path.name}: the unit receipt is not {UNIT_SCHEMA}")
    ident = receipt.get("identity")
    if not isinstance(ident, Mapping) or tuple(sorted(ident)) != tuple(sorted(UNIT_IDENTITY)) \
            or ident["cache_identity_sha256"] != identity_sha256:
        raise ContractError(f"{path.name}: the unit identity is not bound to this cache's identity")
    rows_n = ident["source_rows"]
    if ident["index"] != index or ident["start"] != start or not _int(rows_n) or not 1 <= rows_n <= shard_size \
            or not is_sha256(ident["source_records_sha256"]):
        raise ContractError(f"{path.name}: unit index, start, source-row count or source-record hash is wrong")
    included, excluded = receipt.get("included"), receipt.get("excluded")
    if not _int(included) or included < 0 or not isinstance(excluded, list) or included + len(excluded) != rows_n \
            or unit.get("included") != included or unit.get("excluded") != len(excluded):
        raise ContractError(f"{path.name}: included and excluded rows do not account for the unit's source rows")
    if set(receipt.get("files") or {}) != set(CACHE_FILES):
        raise ContractError(f"{path.name}: unit file inventory differs")
    for name, digest in receipt["files"].items():
        if not is_sha256(digest) or sha256_file(path / name) != digest:
            raise ContractError(f"{path.name}/{name} changed after the build")
    arr = np.load(path / "canvases.npy", mmap_mode="r", allow_pickle=False)
    if arr.dtype != np.float32 or arr.shape != (included, CANVAS, CANVAS):
        raise ContractError(f"{path.name}: canvases must be float32 n x {CANVAS} x {CANVAS}")
    with (path / "rows.csv").open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        if reader.fieldnames != ROW_COLUMNS:
            raise ContractError(f"{path.name}: row-key columns differ")
    geo = pq.read_table(path / "geometry.parquet")
    if tuple((f.name, str(f.type)) for f in geo.schema) != GEOMETRY_SCHEMA or len(geo) != included \
            or len(rows) != included:
        raise ContractError(f"{path.name}: geometry schema or row counts differ from the S02 contract")
    data = geo.to_pydict()
    ids = data["sample_id"]
    stop, previous = start + rows_n, start - 1
    for o, (key, sid, src, shard, off) in enumerate(zip(rows, ids, data["source_row"], data["shard"], data["offset"],
                                                         strict=True)):
        if (key["sample_id"] != sid or key["source_row"] != str(src) or key["shard"] != str(index)
                or shard != index or key["offset"] != str(o) or off != o or not previous < src < stop):
            raise ContractError(f"{path.name}: row keys, geometry, offsets and source rows do not cross-link")
        previous = src
    previous, dropped = start - 1, set()
    for item in excluded:
        if not isinstance(item, Mapping) or set(item) != {"sample_id", "source_row", "reason"} \
                or item["reason"] not in EXCLUSION_REASONS or not _int(item["source_row"]) \
                or not previous < item["source_row"] < stop:
            raise ContractError(f"{path.name}: an excluded source row has a wrong schema, reason or position")
        previous = item["source_row"]
        dropped.add(item["source_row"])
    if dropped & set(data["source_row"]) or len(dropped) + included != rows_n:
        raise ContractError(f"{path.name}: included and excluded rows do not cover the unit's source range")
    if hash_ids(ids) != receipt.get("ordered_row_sha256") or len(set(ids)) != len(ids):
        raise ContractError(f"{path.name}: the ordered row hash differs or a sample id repeats")
    lo, hi = np.asarray(data["p_lo"], dtype=np.float64), np.asarray(data["p_hi"], dtype=np.float64)
    if not all(data["qc_finite"]) or not all(data["qc_nonconstant"]) or not (np.isfinite(lo).all()
                                                                           and np.isfinite(hi).all() and (hi > lo).all()):
        raise ContractError(f"{path.name}: a row fails the S02 intensity QC")
    _check_geometry(path.name, data, etm=etm)
    return arr, ids, data, receipt


def _check_geometry(name: str, g: Mapping[str, Sequence[Any]], *, etm: bool) -> None:
    """The per-row invariants of the S02 geometry contract (stream 1, 19 October 2026, 00:50): positive native and
    content sizes with the long side equal to the render size, ``scale = canvas / image`` on each axis separately and
    the centring pad, plus the 16-pixel ETM frame for the §10.1 renderer."""

    side = ETM_LONG_SIDE if etm else CANVAS
    frame = (CANVAS - ETM_LONG_SIDE) // 2 if etm else 0
    w, h, cw, ch, px, py = (np.asarray(g[k], dtype=np.int64)
                            for k in ("image_w", "image_h", "canvas_w", "canvas_h", "pad_x", "pad_y"))
    sx, sy = np.asarray(g["scale_x"], dtype=np.float64), np.asarray(g["scale_y"], dtype=np.float64)
    ok = ((w > 0) & (h > 0) & (cw > 0) & (ch > 0) & (np.maximum(cw, ch) == side)
          & np.isclose(sx, cw / np.maximum(w, 1), rtol=1e-12, atol=0) & np.isclose(sy, ch / np.maximum(h, 1), rtol=1e-12,
                                                                                 atol=0)
          & (px == (side - cw) // 2 + frame) & (py == (side - ch) // 2 + frame))
    if not ok.all():
        raise ContractError(f"{name}: {int((~ok).sum())} row(s) break the per-row S02 geometry contract")


def load_canvases(layout: Layout, dataset: str, partition: str, *, synthetic_allowed: bool,
                  etm: bool = False) -> Canvases:
    """The verified canvas cache of one partition; ``etm=True`` reads the §10.1 ETM-renderer cache."""

    from cxr_audit.provenance.gating import require_partition_access
    from cxr_audit.provenance.hashing import sha256_json
    from cxr_audit.stageio import contract

    require_partition_access(partition, layout.root, purpose="latents")       # before any cache file is read
    folder = layout.etm_canvas_dir(dataset, partition) if etm else layout.canvas_dir(dataset, partition)
    where = folder.relative_to(layout.root).as_posix()
    if not synthetic_allowed:                  # a cold or warm real cache alike, before any of its files is touched
        contract.require_real_input_acceptance(where)
    if not (folder / "identity.json").is_file() or not (folder / "manifest.json").is_file():
        raise CacheAbsent(f"PENDING_ETM_RENDERER: {where} has no §10.1 ETM canvas cache" if etm else
                          f"{where}: S02 has not delivered the {partition} canvas cache")
    identity = read_json(folder / "identity.json")
    if (identity.get("schema") != CACHE_SCHEMA or identity.get("partition") != partition
            or identity.get("canvas") != CANVAS or identity.get("dtype") != "float32"
            or identity.get("renderer") != (ETM_RENDERER if etm else None)
            or not _int(identity.get("shard_size")) or identity["shard_size"] < 1):
        raise ContractError(f"{where}: cache identity differs from the {'ETM' if etm else 'S02'} canvas contract")
    identity_sha256 = sha256_json(identity)
    manifest = read_json(folder / "manifest.json")
    status = manifest.get("status")
    if status == SYNTHETIC_STATUS and not synthetic_allowed:
        raise ContractError(f"{where}: a synthetic canvas cache is read only in a synthetic run root")
    if synthetic_allowed and status != SYNTHETIC_STATUS:
        raise ContractError(f"{where}: a synthetic run root reads only {SYNTHETIC_STATUS} caches, not status {status!r}")
    if status not in (ACCEPTED_STATUS, SYNTHETIC_STATUS):
        raise ContractError(f"{where}: canvas cache status {status!r} is not accepted")
    if manifest.get("identity_sha256") != identity_sha256:
        raise ContractError(f"{where}: the manifest is not bound to this cache identity")
    shard_size, units = identity["shard_size"], manifest.get("units") or []
    shards, rows, ids, geo, start, receipts = [], [], [], {k: [] for k in GEOMETRY_COLUMNS}, 0, []
    for k, unit in enumerate(units):
        arr, unit_ids, unit_geo, receipt = _verify_unit(folder, unit, identity_sha256=identity_sha256, index=k,
                                                        start=start, shard_size=shard_size, etm=etm)
        if k < len(units) - 1 and receipt["identity"]["source_rows"] != shard_size:
            raise ContractError(f"{where}: unit {k} is not a full shard of {shard_size} source rows")
        start += receipt["identity"]["source_rows"]
        shards.append(arr)
        rows += [(k, o) for o in range(len(unit_ids))]
        ids += unit_ids
        receipts.append(receipt)
        for c in GEOMETRY_COLUMNS:
            geo[c] += unit_geo[c]
    n_excluded = sum(len(r["excluded"]) for r in receipts)
    if (manifest.get("source_rows") != start or manifest.get("included") != len(ids)
            or manifest.get("excluded") != n_excluded or manifest.get("shards") != len(units)
            or len(units) != math.ceil(start / shard_size)):
        raise ContractError(f"{where}: manifest totals differ from its units")
    if not ids or len(set(ids)) != len(ids):
        raise ContractError(f"{where}: the cache is empty or repeats a sample id")
    provenance = {"folder": where, "cache_identity_sha256": identity_sha256,
                  "source_manifest_sha256": identity.get("source_manifest_sha256"),
                  "source_ordered_row_sha256": identity.get("source_ordered_row_sha256"),
                  "status": status, "source_rows": start, "included": len(ids), "excluded": n_excluded,
                  "units": [{"directory": u["directory"], "receipt_sha256": u["receipt_sha256"],
                             "source_records_sha256": r["identity"]["source_records_sha256"]}
                            for u, r in zip(units, receipts, strict=True)]}
    return Canvases(tuple(ids), tuple(shards), np.array(rows, dtype=np.int64).reshape(-1, 2),
                    {c: np.asarray(v) for c, v in geo.items()}, provenance)


def etm_cache_geometry(geom: Mapping[str, Any]) -> dict[str, Any]:
    """``extract.etm_passes.etm_canvas`` geometry in the cache columns: the padding includes the 16-pixel frame and
    the pad fraction is of the 512 canvas."""

    return {**geom, "pad_x": geom["etm_offset_x"], "pad_y": geom["etm_offset_y"],
            "pad_fraction": 1.0 - geom["canvas_w"] * geom["canvas_h"] / float(CANVAS ** 2)}


def write_cache(folder: Path, *, partition: str, sample_ids: Sequence[str], canvases: Sequence[Any],
                geometry: Sequence[Any], shard_size: int = 64, etm: bool = False,
                excluded: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Write a ``SYNTHETIC_FIXTURE`` cache in stream 1's S02 local format (real caches come from stream 1's S02).

    ``sample_ids`` is the synthetic source ledger in canonical order; ``excluded`` maps a sample id to its exclusion
    reason (its canvas and geometry entries are ignored). The global identity, the per-unit identity (with a
    synthetic source-record hash of the unit's ledger slice), the receipts and the manifest follow
    ``data/padchest_canvas.py`` at ca74676.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    from cxr_audit.provenance.hashing import hash_ids, sha256_file, sha256_json

    excluded = dict(excluded or {})
    folder.mkdir(parents=True, exist_ok=True)
    identity = {"schema": CACHE_SCHEMA, "partition": partition, "canvas": CANVAS, "dtype": "float32",
                "shard_size": shard_size, "source_manifest_sha256": sha256_json({"synthetic_ledger": list(sample_ids)}),
                "source_ordered_row_sha256": hash_ids(sample_ids), **({"renderer": ETM_RENDERER} if etm else {})}
    write_json(folder / "identity.json", identity)
    identity_sha256 = sha256_json(identity)
    schema = pa.schema([(c, getattr(pa, {"string": "string", "int64": "int64", "int32": "int32", "double": "float64",
                                         "bool": "bool_"}[t])()) for c, t in GEOMETRY_SCHEMA])
    units = []
    for k, start in enumerate(range(0, len(sample_ids), shard_size)):
        unit = folder / f"shard-{k:06d}"
        unit.mkdir(exist_ok=True)
        ledger = list(sample_ids[start:start + shard_size])
        kept = [(start + o, s, c, g) for o, (s, c, g) in enumerate(zip(ledger, canvases[start:start + shard_size],
                                                                        geometry[start:start + shard_size],
                                                                        strict=True)) if s not in excluded]
        stack = [np.asarray(c, dtype=np.float32) for _, _, c, _ in kept]
        np.save(unit / "canvases.npy", np.stack(stack) if stack else np.zeros((0, CANVAS, CANVAS), np.float32))
        with (unit / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(ROW_COLUMNS)
            w.writerows([s, src, k, o] for o, (src, s, _, _) in enumerate(kept))
        rows = [{"sample_id": s, "source_row": src, "shard": k, "offset": o,
                 **{c: g[c] for c in GEOMETRY_COLUMNS[4:]}} for o, (src, s, _, g) in enumerate(kept)]
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), unit / "geometry.parquet")
        dropped = [{"sample_id": s, "source_row": start + o, "reason": excluded[s]}
                   for o, s in enumerate(ledger) if s in excluded]
        write_json(unit / "receipt.json", {
            "schema": UNIT_SCHEMA, "identity": {"cache_identity_sha256": identity_sha256, "index": k, "start": start,
                         "source_rows": len(ledger),
                         "source_records_sha256": sha256_json([{"meta": {"sample_id": s}} for s in ledger])},
            "included": len(kept), "excluded": dropped, "code_execution": None,
            "ordered_row_sha256": hash_ids([s for _, s, _, _ in kept]),
            "files": {n: sha256_file(unit / n) for n in CACHE_FILES}})
        units.append({"directory": unit.name, "receipt_sha256": sha256_file(unit / "receipt.json"),
                      "included": len(kept), "excluded": len(dropped)})
    manifest = {"stage": "S02", "status": SYNTHETIC_STATUS, "partition": partition, "identity_sha256": identity_sha256,
                "source_rows": len(sample_ids), "included": sum(u["included"] for u in units),
                "excluded": sum(u["excluded"] for u in units), "shards": len(units), "units": units,
                "synthetic": True}
    write_json(folder / "manifest.json", manifest)
    return manifest


def model_input(images: np.ndarray, norm: Mapping[str, Any]):
    """float32 canvases in [0, 1] (N x H x W, the S02 contract) to the encoder input (N x 3 x H x W): grey
    replicated and the frozen channel normalisation (no rescaling here)."""

    import torch

    from cxr_audit.extract.etm_passes import to_model_input

    x = np.asarray(images)
    if x.dtype != np.float32:
        raise ContractError(f"canvases must be float32 in [0, 1] (the S02 contract), not {x.dtype}")
    return to_model_input(torch.from_numpy(np.ascontiguousarray(x))[:, None], norm["mean"], norm["std"])


@dataclass(frozen=True)
class LoadedFit:
    model: Any                                     # eval mode
    sha256: str                                    # best_weights.pt: bytes = sidecar = fit record
    heads: tuple[str, ...]                         # the head outputs in order (the frozen head_order)
    fit_id: str
    record_sha256: str                             # fit_record.json
    run_id: str                                    # stream 2's wave run id, bound in the fit record


def state_sha256(state: Mapping[str, Any]) -> str:
    """Stream 2's format-independent state hash (``train/finetune_loop.state_sha256`` at 06c65c2): name, dtype, shape
    and values of every tensor, sorted by name."""

    import hashlib

    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().to("cpu").contiguous()
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def load_checkpoint(layout: Layout, cell: str, seed: int, fit: str, *, heads: Sequence[str],
                    synthetic_allowed: bool) -> LoadedFit:
    """One frozen encoder from stream 2's native completed fit (stream-2 review of 435d1c6, finding 3).

    The identity is the fit record's, never a file or folder name's: the folder holds exactly :data:`FIT_FILES`; the
    record has the ``cxr_audit.fit_record/1`` schema, ``status == "completed"`` with ``finished_utc``, and the requested
    ``fit_id``, stage and role (S07 ``full`` with ``fold`` null, S08 ``crossfit`` with ``fold`` in 0-4), ``cell_id``,
    ``backbone`` and ``seed``; its ``spec`` agrees (cell, seed, fold, fit id) and is bound by ``inputs.spec``, and
    ``spec.heads`` is the frozen head order ``heads``; ``numeric_environment`` says fp32 without autocast. One weights
    digest holds across the bytes, the sidecar (``train.checkpoint.verify_checkpoint``), ``outputs.selected_weights``
    and ``metrics.best.sha256``, and the loaded state's :func:`state_sha256` equals ``outputs.selected_state`` and
    ``metrics.best.state_sha256``. A real fit is rebuilt by ``models.factory.build_cell(cell, len(heads), None,
    execution_form=models.yaml backbones[<backbone>].execution_form)`` and loaded with ``strict=True``.

    The selection-seed full slot of a factorial cell resolves through the marker-bound Freeze 2 inventory
    (:func:`cxr_audit.stageio.selection.read_bound_selection`) to the selected S06 fit, and its record must then be
    stage ``S06``, role ``lr_select`` with ``fold`` null at the selected learning rate (record and spec alike); its
    weights digest must be the one ``FROZEN_ENCODERS.json`` records (``extract.latents.require_frozen_checkpoint``),
    and the record must be the one the S06 selection consumed and the inventory binds
    (:meth:`~cxr_audit.stageio.selection.BoundSelection.check_fit`). Every other fit of a factorial cell (S07, S08) is
    read only beside that bound selection and must have been planned from it: its record's and spec's ``run_id`` are
    the selection's run, its spec's ``lr_selection_sha256`` is the bound digest and its record's and spec's
    ``learning_rate`` are the rate selected for its cell
    (:meth:`~cxr_audit.stageio.selection.BoundSelection.check_planned_fit`); and it must start from the primary trunk,
    ``spec.pretrain_seed`` equal to ``configs/v4/pretraining.yaml``'s primary seed for its backbone
    (:func:`~cxr_audit.stageio.selection.check_primary_trunk`). No ``S07-<cell>-s17`` fit (the seed-17 trunk at the
    selection seed) is read for a factorial cell, nor a W2b pretraining-sensitivity fit (``S07-<cell>-pt<p>-s17``,
    which no slot names); a reference-cell fit must name no pretraining seed
    (:func:`~cxr_audit.stageio.selection.check_reference_trunk`); and no stage or role is accepted for any other slot
    than the one it resolves to."""

    import io

    import torch

    from cxr_audit.provenance.hashing import (
        is_sha256,
        sha256_bytes,
        sha256_file,
        sha256_json,
    )
    from cxr_audit.stageio import selection
    from cxr_audit.stageio.synthetic import SYNTHETIC_ARCH, tiny_cell
    from cxr_audit.train.checkpoint import verify_checkpoint

    bound = selection.read_bound_selection(layout.root) if cell in selection.factorial_cells() else None
    slot = selection.resolve_slot(cell, seed, fit, slots=bound)
    fid, stage, role, fold = slot["fit_id"], slot["stage"], slot["role"], slot["fold"]
    selected = stage == selection.SLOT_STAGE                      # the selected S06 fit of a selection-seed slot
    folder = layout.fit_dir(fid)
    where = folder.relative_to(layout.root).as_posix()
    if not folder.is_dir():
        raise ContractError(f"{where} is missing: S10 has not delivered {fid}")
    present = sorted(p.name for p in folder.iterdir())
    if present != sorted(FIT_FILES) or any((folder / n).is_symlink() or not (folder / n).is_file() for n in present):
        raise ContractError(f"{where}: a completed fit holds exactly the files {sorted(FIT_FILES)}, not {present}")
    rec = read_json(folder / FIT_RECORD)
    if not isinstance(rec, Mapping):
        raise ContractError(f"{where}/{FIT_RECORD} is not a JSON object")
    from cxr_audit.models.factory import ALL_CELLS

    expected = {"schema": FIT_RECORD_SCHEMA, "fit_id": fid, "stage": stage, "role": role, "cell_id": cell,
                "backbone": ALL_CELLS[cell].backbone, "seed": seed, "fold": fold, "status": "completed"}
    if selected:                                              # the selected S06 fit: its rate is part of its identity
        expected["learning_rate"] = slot["learning_rate"]
    wrong = {k: rec.get(k) for k, v in expected.items()
             if rec.get(k) != v or isinstance(rec.get(k), bool) != isinstance(v, bool)}
    if wrong:
        raise ContractError(f"{where}/{FIT_RECORD}: {wrong} differ from the requested fit")
    if not rec.get("finished_utc") or not (isinstance(rec.get("run_id"), str) and rec["run_id"]):
        raise ContractError(f"{where}/{FIT_RECORD}: a completed fit needs finished_utc and its run_id")
    spec = rec.get("spec")
    inputs = rec.get("inputs")
    if not isinstance(spec, Mapping) or not isinstance(inputs, Mapping) or inputs.get("spec") != sha256_json(spec):
        raise ContractError(f"{where}/{FIT_RECORD}: the planned spec is missing or not the one inputs.spec binds")
    if (spec.get("fit_id"), spec.get("cell"), spec.get("seed"), spec.get("fold")) != (fid, cell, seed, fold) \
            or (selected and (spec.get("stage"), spec.get("role"), spec.get("learning_rate"))
                != (stage, role, slot["learning_rate"])):
        raise ContractError(f"{where}/{FIT_RECORD}: the spec is planned for another fit")
    if bound is not None and not selected:      # a factorial S07/S08 fit: planned from the selection Freeze 2 binds
        bound.check_planned_fit(fid, rec)
        selection.check_primary_trunk(fid, rec)
    if bound is None:                           # the ImageNet-only reference cell: no CheXpert pretraining seed
        selection.check_reference_trunk(fid, rec)
    if list(spec.get("heads") or []) != list(heads):
        raise ContractError(f"{where}/{FIT_RECORD}: spec.heads {spec.get('heads')} differ from the frozen head order "
                            f"{list(heads)}")
    env = rec.get("numeric_environment")
    if not isinstance(env, Mapping) or env.get("precision") != "fp32" or env.get("autocast") is not False:
        raise ContractError(f"{where}/{FIT_RECORD}: the fit did not run in strict fp32 without autocast")
    outputs = rec.get("outputs")
    metrics = rec.get("metrics")
    best = metrics.get("best") if isinstance(metrics, Mapping) else None
    digest = verify_checkpoint(folder / BEST_WEIGHTS)
    if digest is None:
        raise ContractError(f"{where}/{BEST_WEIGHTS}: its bytes do not match the SHA-256 sidecar")
    if not isinstance(outputs, Mapping) or not isinstance(best, Mapping) \
            or not (outputs.get("selected_weights") == best.get("sha256") == digest) \
            or metrics.get("selected_weights_file") != BEST_WEIGHTS:
        raise ContractError(f"{where}: the weights digest differs between the file, outputs.selected_weights and "
                            "metrics.best")
    if not (is_sha256(outputs.get("selected_state")) and outputs["selected_state"] == best.get("state_sha256")):
        raise ContractError(f"{where}/{FIT_RECORD}: outputs.selected_state and metrics.best.state_sha256 disagree")
    if selected:                              # the selected S06 fit: frozen at Freeze 2 and consumed by the selection
        from cxr_audit.extract.latents import require_frozen_checkpoint

        require_frozen_checkpoint(layout.root, fid, digest)
        bound.check_fit(cell, seed, rec, digest, sha256_file(folder / FIT_RECORD))
    synthetic_fit = SYNTHETIC_FIT in rec
    if synthetic_fit and not synthetic_allowed:
        raise ContractError(f"{where}: a synthetic encoder is loaded only in a synthetic run root")
    if synthetic_allowed and not synthetic_fit:
        raise ContractError(f"{where}: a synthetic run root never loads a real fit")
    data = (folder / BEST_WEIGHTS).read_bytes()
    if sha256_bytes(data) != digest:
        raise ContractError(f"{where}/{BEST_WEIGHTS} changed while it was read")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ContractError(f"{where}/{BEST_WEIGHTS} is not a model state_dict")
    if state_sha256(state) != outputs["selected_state"]:
        raise ContractError(f"{where}/{BEST_WEIGHTS}: the loaded state differs from outputs.selected_state")
    if synthetic_fit:
        if rec[SYNTHETIC_FIT] != {"arch": SYNTHETIC_ARCH}:
            raise ContractError(f"{where}/{FIT_RECORD}: unknown synthetic architecture {rec[SYNTHETIC_FIT]!r}")
        model = tiny_cell(cell, len(heads))
    else:
        from cxr_audit.config import load_v4
        from cxr_audit.models import factory

        form = (load_v4("models")["backbones"][ALL_CELLS[cell].backbone] or {}).get("execution_form")
        model = factory.build_cell(cell, len(heads), None, execution_form=form)
    # Codex reviews of e766f86 (finding 2) and 4ce663c (finding 1): the strict load casts silently, so before it every
    # stored tensor must already have the dtype the model expects for that key (strict FP32 for every parameter and
    # floating buffer, the model's own integer type for counters such as BatchNorm's) and hold finite values; a
    # parameter stored as float16, float64, an integer or a Boolean is refused. Missing or extra keys stay with the
    # strict load below.
    expected = model.state_dict()
    unexpected_model = sorted(k for k, v in expected.items() if v.is_floating_point() and v.dtype != torch.float32)
    if unexpected_model:
        raise ContractError(f"{where}: the rebuilt {cell} is not strict FP32 ({unexpected_model[0]!r})")
    wrong = sorted(k for k, v in state.items() if k in expected and v.dtype != expected[k].dtype)
    if wrong:
        raise ContractError(f"{where}/{BEST_WEIGHTS}: {len(wrong)} tensors are not stored in the dtype the model "
                            f"expects (first {wrong[0]!r}: {state[wrong[0]].dtype}, expected {expected[wrong[0]].dtype}); "
                            "the fit record declares strict FP32")
    nonfinite = sorted(k for k, v in state.items() if (v.is_floating_point() or v.is_complex())
                       and not bool(torch.isfinite(v).all()))
    if nonfinite:
        raise ContractError(f"{where}/{BEST_WEIGHTS}: {len(nonfinite)} tensors hold non-finite values (first "
                            f"{nonfinite[0]!r})")
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ContractError(f"{where}/{BEST_WEIGHTS} does not fit {cell} with {len(heads)} heads ({exc})") from exc
    model.eval()
    return LoadedFit(model, digest, tuple(heads), fid, sha256_file(folder / FIT_RECORD), rec["run_id"])
