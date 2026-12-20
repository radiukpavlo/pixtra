"""S11 ``extract-latents``: matrix A for every encoder and every row (SPECIFICATION.md §8.3 "Definition and
extraction of matrix A"; ADR-0004 decision 12; D32).

Eval mode, no dropout, no test-time augmentation, no gradient, deterministic algorithms, float32, rows sorted by
sample id, on the workstation GPU from the downloaded, hashed checkpoints, so fit rows and evaluation rows share one
device. Every extraction (train rows included) needs ``FROZEN_ENCODERS.json`` with the checkpoint's hash under its
resolved fit id (the selected S06 fit for the seed-17 full-train slot of a factorial cell; ``stageio.selection``); each
partition's latent gate is checked as well (``provenance.gating``). Outcomes are never read here: they stay sealed
until ``FROZEN.json``. The per-head logits are stored beside A, never as part of it: ``A_<cohort>.parquet`` and the
companion ``logits_<cohort>.parquet`` (``sample_id`` then one float32 ``logit__<head>`` column per head, in the S01
head order), bound to each other by the ordered-identifier hash and the A file's SHA-256 (:func:`read_latent_table`
verifies both). Calibrated probabilities and the decisions ``d_model``/``d_h`` need the frozen calibrator and
thresholds, so they are not written here and never filled in.

Verification (§8.3): exactly ``dim A`` finite activations per included row (a non-finite row is an extraction failure
and is excluded and listed, never imputed); for the grid cells ``sum_{r,q} C_h[r,q] = l_h - b_h`` (E25) to a relative
tolerance of 1e-5 in a Float64 recomputation.

Implementation reading (to confirm): the E25 tolerance is checked per object and head, relative to
``max(sum_{r,q} |C_h[r,q]|, |l_h - b_h|)``, with 0/0 counted as exact. The floating-point error of a sum is bounded
relative to the sum of its absolute terms, so a logit near zero by cancellation is judged against the size of its own
contributions, never against another row of the batch.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cxr_audit.provenance.gating import (
    FROZEN_ENCODERS,
    MarkerMissing,
    PartitionAccessError,
    read_marker,
    require_partition_access,
)
from cxr_audit.provenance.hashing import hash_ids, sha256_file

FrozenFlagMissing = MarkerMissing   # v3 name (tests/test_leakage.py): the encoder freeze marker is absent

COHORT_PARTITIONS = {"padchest_gr_test": "test", "rsna": "external_rsna", "mimic": "external_mimic",
                     "mimic_mscxr": "mimic_mscxr_selected_positive"}
E25_RTOL = 1e-5


class CheckpointNotFrozen(PartitionAccessError):
    """The checkpoint's hash is not the one recorded for its fit in ``FROZEN_ENCODERS.json``."""


class ExtractionCheckError(RuntimeError):
    """A verification of §8.3 failed (alignment, dimension or the E25 identity)."""


LATENT_RECEIPT_SCHEMA = "cxr_audit.latent_reader_receipt/1"
LATENT_FILE_DIGEST_ENCODING = "sha256_file_raw_bytes"
LATENT_ROW_HASH_ENCODING = "utf8_newline_join_no_trailing_newline"      # provenance.hashing.hash_ids
LATENT_RECEIPT_ATOMICITY = "PARSE_THEN_HASH_SEPARATE_READS"             # parsed first, raw-hashed in later opens


@dataclass(frozen=True)
class LatentReceipt:
    """What :func:`read_latent_table` verified about one A file and its logits companion, built by that reader from
    values it already holds, only after its last check passed (a refused read yields none).

    ``a_file``, ``logits_file`` and ``sidecar_file`` name the files actually opened. ``a_sha256`` and
    ``logits_sha256`` are the raw-file digests the reader computed and found equal to the declarations (logits
    metadata and sidecar for A, sidecar for the logits); ``ordered_id_sha256`` is ``hash_ids`` of the parsed A
    identifiers, equal to the logits identifiers and to all three declarations. The sidecar is parsed, never hashed,
    so no sidecar digest exists. ``cell_id``, ``fit_id``, ``partition`` and ``checkpoint_sha256`` are only
    self-consistent across A, logits and sidecar: the reader compares them with no path, slot or freeze marker.
    ``heads`` equal the logit columns and the sidecar heads, compared with no frozen head order. The files are parsed
    first and raw-hashed afterwards in separate opens (``atomicity``): nothing proves the bytes parsed are the bytes
    hashed. A receipt records the reader's checks; it is not a capability, an atomic parsed-value proof or an
    independent authentication: an in-process caller could construct or reattach a self-consistent one."""

    schema: str
    a_file: str
    logits_file: str
    sidecar_file: str
    a_sha256: str
    logits_sha256: str
    file_digest_encoding: str
    rows: int
    ordered_id_sha256: str
    row_hash_encoding: str
    cell_id: str
    fit_id: str
    partition: str
    checkpoint_sha256: str
    heads: tuple[str, ...]
    atomicity: str

    def to_dict(self) -> dict[str, object]:
        """Owned plain JSON values (the heads as a list)."""

        out = {f: getattr(self, f) for f in self.__dataclass_fields__}
        out["heads"] = list(self.heads)
        return out


@dataclass
class LatentTable:
    """A of one encoder and partition, with the head logits stored beside it (never inside A)."""

    cell_id: str
    fit_id: str
    partition: str
    checkpoint_sha256: str
    sample_ids: tuple[str, ...]
    A: np.ndarray                                  # n x dim A, float32
    logits: np.ndarray                             # n x heads, float32
    failed_sample_ids: tuple[str, ...] = ()
    checks: dict = field(default_factory=dict)
    heads: tuple[str, ...] = ()                    # one identifier per logit column, in the S01 head order
    receipt: LatentReceipt | None = field(default=None, compare=False)   # only read_latent_table sets it; not persisted

    @property
    def id_hash(self) -> str:
        return hash_ids(self.sample_ids)

    def _meta(self) -> dict:
        return {"cell_id": self.cell_id, "fit_id": self.fit_id, "partition": self.partition,
                "checkpoint_sha256": self.checkpoint_sha256, "ordered_id_sha256": self.id_hash,
                "ordered_id_hash_format": "provenance.hashing.hash_ids", "n_rows": len(self.sample_ids)}

    def to_parquet(self, path: str | os.PathLike[str]) -> Path:
        """Float32 A with ``sample_id`` first, the aligned logits companion and a JSON sidecar binding both."""

        import pyarrow as pa

        _check_heads(self.heads, self.logits, len(self.sample_ids))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = self._meta()
        cols = {"sample_id": pa.array(self.sample_ids, type=pa.string())}
        width = max(4, len(str(self.A.shape[1] - 1)))
        for j in range(self.A.shape[1]):
            cols[f"a_{j:0{width}d}"] = pa.array(self.A[:, j], type=pa.float32())
        _write_table(pa.table(cols), path, {**meta, "dim_a": int(self.A.shape[1])})
        a_sha = sha256_file(path)
        lpath = logits_path(path)
        lcols = {"sample_id": pa.array(self.sample_ids, type=pa.string())}
        for k, head in enumerate(self.heads):
            lcols[f"{LOGIT_PREFIX}{head}"] = pa.array(self.logits[:, k], type=pa.float32())
        _write_table(pa.table(lcols), lpath, {**meta, "heads": list(self.heads), "a_file": path.name,
                                              "a_sha256": a_sha, "probabilities_and_decisions": PENDING_CALIBRATOR})
        sidecar = path.with_suffix(".json")
        sidecar.write_text(json.dumps({**meta, "dim_a": int(self.A.shape[1]), "heads": list(self.heads),
                                       "a_sha256": a_sha, "logits_file": lpath.name,
                                       "logits_sha256": sha256_file(lpath),
                                       "failed_sample_ids": list(self.failed_sample_ids), "checks": self.checks},
                                      indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        return path


LOGIT_PREFIX = "logit__"
PENDING_CALIBRATOR = "not_stored_pending_the_frozen_calibrator_and_thresholds"


def _check_heads(heads: Sequence[str], logits: np.ndarray, n_rows: int) -> None:
    if not heads or any(not isinstance(h, str) or not h for h in heads) or len(set(heads)) != len(heads):
        raise ExtractionCheckError("the logits need unique, non-empty head identifiers (§8.3: per-head logits)")
    if logits.ndim != 2 or logits.shape != (n_rows, len(heads)):
        raise ExtractionCheckError(f"logits of shape {logits.shape} do not match {n_rows} rows x {len(heads)} heads")


def _write_table(table, path: Path, meta: dict) -> None:
    import pyarrow.parquet as pq

    table = table.replace_schema_metadata({"cxr_audit": json.dumps(meta, sort_keys=True)})
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def logits_path(a_path: str | os.PathLike[str]) -> Path:
    """``logits_<cohort>.parquet`` beside ``A_<cohort>.parquet``."""

    a_path = Path(a_path)
    if not a_path.name.startswith("A_"):
        raise ValueError(f"an A table is named A_<cohort>.parquet, not {a_path.name!r}")
    return a_path.with_name("logits_" + a_path.name[2:])


def read_latent_table(path: str | os.PathLike[str]) -> LatentTable:
    """Reload A and its logits companion, refusing any break of their binding or alignment."""

    import pyarrow.parquet as pq

    path = Path(path)
    lpath = logits_path(path)
    sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    a_tab, l_tab = pq.read_table(path), pq.read_table(lpath)
    a_meta = json.loads(a_tab.schema.metadata[b"cxr_audit"])
    l_meta = json.loads(l_tab.schema.metadata[b"cxr_audit"])
    ids = tuple(a_tab.column("sample_id").to_pylist())
    if tuple(l_tab.column("sample_id").to_pylist()) != ids:
        raise ExtractionCheckError("the logits companion is not aligned with A element-wise")
    if not (hash_ids(ids) == a_meta["ordered_id_sha256"] == l_meta["ordered_id_sha256"]
            == sidecar["ordered_id_sha256"]):
        raise ExtractionCheckError("ordered-identifier hashes of A, its logits and the sidecar disagree")
    if l_meta["a_sha256"] != sha256_file(path) or sidecar["a_sha256"] != l_meta["a_sha256"]:
        raise ExtractionCheckError("the logits companion is bound to a different A file")
    if sidecar["logits_sha256"] != sha256_file(lpath):
        raise ExtractionCheckError("the logits companion changed after it was written")
    for key in ("cell_id", "fit_id", "partition", "checkpoint_sha256"):
        if not a_meta[key] == l_meta[key] == sidecar[key]:
            raise ExtractionCheckError(f"{key} differs between A, its logits and the sidecar")
    heads = tuple(l_meta["heads"])
    if [f"{LOGIT_PREFIX}{h}" for h in heads] != l_tab.column_names[1:] or list(heads) != sidecar["heads"]:
        raise ExtractionCheckError("logit columns do not match the recorded head identifiers")
    for tab in (a_tab, l_tab):
        if any(str(t) != "float" for t in tab.schema.types[1:]):
            raise ExtractionCheckError("A and the logits are stored as float32")

    def matrix(tab):
        cols = [tab.column(c).to_numpy() for c in tab.column_names[1:]]
        return np.column_stack(cols).astype(np.float32) if cols else np.zeros((len(ids), 0), np.float32)

    return LatentTable(cell_id=a_meta["cell_id"], fit_id=a_meta["fit_id"], partition=a_meta["partition"],
                       checkpoint_sha256=a_meta["checkpoint_sha256"], sample_ids=ids, A=matrix(a_tab),
                       logits=matrix(l_tab), failed_sample_ids=tuple(sidecar["failed_sample_ids"]),
                       checks=sidecar["checks"], heads=heads,
                       receipt=_latent_receipt(path, lpath, ids, a_meta, l_meta, sidecar, heads))


def _latent_receipt(path: Path, lpath: Path, ids: tuple, a_meta: dict, l_meta: dict, sidecar: dict,
                    heads: tuple) -> LatentReceipt | None:
    """The receipt of a read whose every check passed, from values those checks covered (no new read or hash).

    The identity and head checks compare values, not types: a coherent JSON null or container passes them. Such
    metadata cannot be recorded as immutable strings, so the receipt is ``None`` and the ordinary table is returned
    unchanged (no new refusal); a consumer that needs a receipt refuses its absence."""

    identity = {key: a_meta[key] for key in ("cell_id", "fit_id", "partition", "checkpoint_sha256")}
    if any(type(v) is not str for v in identity.values()) or any(type(h) is not str for h in heads):
        return None
    return LatentReceipt(schema=LATENT_RECEIPT_SCHEMA, a_file=path.name, logits_file=lpath.name,
                         sidecar_file=path.with_suffix(".json").name, a_sha256=l_meta["a_sha256"],
                         logits_sha256=sidecar["logits_sha256"], file_digest_encoding=LATENT_FILE_DIGEST_ENCODING,
                         rows=len(ids), ordered_id_sha256=a_meta["ordered_id_sha256"],
                         row_hash_encoding=LATENT_ROW_HASH_ENCODING, **identity, heads=tuple(heads),
                         atomicity=LATENT_RECEIPT_ATOMICITY)


def latent_path(root: str | os.PathLike[str], cell_id: str, seed: int, fit: str, cohort: str) -> Path:
    """``formal/<cell>/seed<s>/{full,fold<k>}/A_<cohort>.parquet`` (§8.3)."""

    if fit != "full" and not (fit.startswith("fold") and fit[4:].isdigit()):
        raise ValueError(f"fit must be 'full' or 'fold<k>', not {fit!r}")
    return Path(root) / "formal" / cell_id / f"seed{seed}" / fit / f"A_{cohort}.parquet"


def require_frozen_checkpoint(run_root: str | os.PathLike[str], fit_id: str, checkpoint_sha256: str) -> None:
    """Refuse unless ``FROZEN_ENCODERS.json`` validates and records exactly this hash for ``fit_id``. The fit id is the
    resolved one (``stageio.selection.resolve_slot``): for the selection-seed full slot of a factorial cell, the selected
    S06 fit ``S06-<cell>-s17-lr<x>``. A key holding a path separator is never a fit id: the marker binds its inventory
    under the key ``freeze/encoders_inventory.json`` (``stageio.selection.INVENTORY``), which can never pass for an
    encoder."""

    if not isinstance(fit_id, str) or not fit_id or "/" in fit_id or "\\" in fit_id:
        raise CheckpointNotFrozen(f"{fit_id!r} is not a fit id; {FROZEN_ENCODERS} records encoders by fit id")
    marker = read_marker(run_root, FROZEN_ENCODERS)
    recorded = marker.checkpoints.get(fit_id)
    if recorded is None:
        raise CheckpointNotFrozen(f"{fit_id} is not listed in {FROZEN_ENCODERS}")
    if recorded != checkpoint_sha256:
        raise CheckpointNotFrozen(f"{fit_id}: checkpoint hash {checkpoint_sha256} differs from the frozen {recorded}")


def _sorted_samples(samples: Iterable[tuple[str, object]]) -> list[tuple[str, object]]:
    items = list(samples)
    ids = [str(s) for s, _ in items]
    if len(set(ids)) != len(ids):
        raise ExtractionCheckError("duplicate sample ids in the extraction input")
    return sorted(((str(s), x) for s, x in items), key=lambda t: t[0])


def _e25_check(model, A: np.ndarray, logits: np.ndarray) -> dict:
    """Float64 recomputation of E25 from the stored A and the head weights (grid cells only)."""

    head = model.head
    W = head.linear.weight.detach().double().cpu().numpy()          # heads x 512
    b = head.linear.bias.detach().double().cpu().numpy()
    grid = A.astype(np.float64).reshape(A.shape[0], head.channels, 4, 4)
    Wg = W.reshape(W.shape[0], head.channels, 4, 4)
    C = np.einsum("hcrq,ncrq->nhrq", Wg, grid)                      # n x heads x 4 x 4
    lhs = C.sum(axis=(2, 3))
    rhs = logits.astype(np.float64) - b
    scale = np.maximum(np.abs(C).sum(axis=(2, 3)), np.abs(rhs))       # per object and head (module reading)
    err = np.abs(lhs - rhs)
    rel = np.divide(err, scale, out=np.zeros_like(err), where=scale > 0)
    rel[(scale == 0) & (err > 0)] = np.inf
    worst = float(rel.max()) if rel.size else 0.0
    if worst > E25_RTOL:
        n_bad = int((rel > E25_RTOL).any(axis=1).sum())
        raise ExtractionCheckError(f"E25 identity fails on {n_bad} object(s): relative error {worst:.3e} > {E25_RTOL}")
    return {"e25_max_relative_error": worst, "e25_scale": "per_object_head_sum_abs_contributions"}


def extract_latents(model, samples: Iterable[tuple[str, object]], *, partition: str,
                    run_root: str | os.PathLike[str], fit_id: str, checkpoint_sha256: str, batch_size: int = 16,
                    device: str = "cpu", heads: Sequence[str] = ()) -> LatentTable:
    """A and the head logits of one frozen encoder for one partition's rows (§8.3).

    ``samples`` yields ``(sample_id, canvas_tensor)``; the canvas is the frozen letterboxed input of §8.2. ``heads``
    names the logit columns in the S01 head order (the model holds only their count); it is required to persist them.
    """

    import torch

    require_frozen_checkpoint(run_root, fit_id, checkpoint_sha256)
    require_partition_access(partition, run_root, purpose="latents")
    items = _sorted_samples(samples)
    is_grid = hasattr(model.head, "contributions_from_latent")
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    was_training = model.training
    model.eval()
    torch.use_deterministic_algorithms(True, warn_only=False)                   # strict inside, never warn-only
    a_parts, l_parts = [], []
    try:
        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                batch = torch.stack([x for _, x in items[start:start + batch_size]]).to(device)
                a, logits = model.latent_and_logits(batch)
                a_parts.append(a.detach().float().cpu().numpy())
                l_parts.append(logits.detach().float().cpu().numpy())
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])  # the caller's switch and flag
        model.train(was_training)
    ids = [s for s, _ in items]
    A = np.concatenate(a_parts) if a_parts else np.zeros((0, model.a_dim), dtype=np.float32)
    L = np.concatenate(l_parts) if l_parts else np.zeros((0, 0), dtype=np.float32)
    if A.shape[1] != model.a_dim:
        raise ExtractionCheckError(f"A has {A.shape[1]} columns; {model.cell_id} defines dim A = {model.a_dim}")
    ok = np.isfinite(A).all(axis=1) & np.isfinite(L).all(axis=1)
    failed = tuple(s for s, good in zip(ids, ok, strict=True) if not good)
    A, L = A[ok].astype(np.float32), L[ok].astype(np.float32)
    kept = tuple(s for s, good in zip(ids, ok, strict=True) if good)
    checks = {"dim_a": int(A.shape[1]), "rows_extracted": len(kept), "rows_failed": len(failed),
              "deterministic_algorithms": True, "eval_mode": True}
    if is_grid:
        checks.update(_e25_check(model, A, L))
    if heads:
        _check_heads(tuple(heads), L, len(kept))
    return LatentTable(cell_id=model.cell_id, fit_id=fit_id, partition=partition,
                       checkpoint_sha256=checkpoint_sha256, sample_ids=kept, A=A, logits=L,
                       failed_sample_ids=failed, checks=checks, heads=tuple(heads))


def assert_aligned(*id_vectors: Sequence[str]) -> None:
    """A, B and Y identifier vectors must agree element-wise (§8.3, §14)."""

    first = list(id_vectors[0])
    for other in id_vectors[1:]:
        if list(other) != first:
            raise ExtractionCheckError("identifier vectors of A, B and Y do not agree element-wise")


def extract_external(cohort: str, checkpoint_dir: str | os.PathLike[str],
                     run_root: str | os.PathLike[str] | None = None, *, model=None,
                     samples: Iterable[tuple[str, object]] | None = None, fit_id: str | None = None,
                     checkpoint_sha256: str | None = None, **kwargs) -> LatentTable:
    """Latents of a sealed cohort; refuses (:data:`FrozenFlagMissing`) before the encoder freeze.

    ``run_root`` holds the freeze markers and defaults to ``checkpoint_dir``.
    """

    if cohort not in COHORT_PARTITIONS:
        raise ValueError(f"unknown sealed cohort {cohort!r}; expected one of {sorted(COHORT_PARTITIONS)}")
    root = Path(run_root or checkpoint_dir)
    require_partition_access(COHORT_PARTITIONS[cohort], root, purpose="latents")
    if model is None or samples is None or fit_id is None or checkpoint_sha256 is None:
        raise ValueError("model, samples, fit_id and checkpoint_sha256 are required after the gate")
    return extract_latents(model, samples, partition=COHORT_PARTITIONS[cohort], run_root=root, fit_id=fit_id,
                           checkpoint_sha256=checkpoint_sha256, **kwargs)


def extract_latents_stage(**options) -> dict:
    """S11 ``extract-latents`` stage entry: the six encoders of one cell and seed on one partition
    (:mod:`cxr_audit.stageio.fitting`)."""

    from cxr_audit.stageio.fitting import extract_stage

    return extract_stage(**options)
