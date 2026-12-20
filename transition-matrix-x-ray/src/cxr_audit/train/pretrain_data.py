"""Verified, workstation-only S02 cache access for S05. No row keys or pixels are printed."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from cxr_audit.data.chexpert_cache import MANIFEST_SCHEMA
from cxr_audit.data.chexpert_qc import POLICY, REASONS
from cxr_audit.provenance.hashing import sha256_file


def epoch_order(ids: np.ndarray, seed: int, epoch: int) -> np.ndarray:
    return np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(ids)


def intensity_scale(seed: int, epoch: int, row: int, interval: list[float]) -> float:
    return float(np.random.default_rng(np.random.SeedSequence([seed, epoch, row])).uniform(*interval))


class CanvasCache:
    def __init__(self, root: str | Path, cfg: dict[str, Any]):
        self.root = Path(root)
        path = self.root / "manifest.json"
        self.manifest = m = json.loads(path.read_text(encoding="utf-8"))
        self.manifest_sha256 = sha256_file(path)
        if m.get("schema") != MANIFEST_SCHEMA or m.get("dataset") != "chexpert":
            raise PermissionError("S05 requires the sealed CheXpert S02 cache")
        if m.get("git", {}).get("dirty") is not False:
            raise PermissionError("S02 must start from a clean committed tree; requalify the cache first")
        check = m.get("cached_vs_on_the_fly", {})
        if (m.get("canvas") != cfg["input"]["canvas"] or m.get("dtype") != "float32"
                or check.get("checked") != 20
                or check.get("bitwise_equal") != 20 or m.get("crc32_checked_on_read") is not True):
            raise PermissionError("S02 cache acceptance checks failed; debug without dropping or replacing rows")
        expected = cfg["source"]["expected_counts"]
        if (m["rows"]["train"] != expected["train_frontal_ap_pa"]
                or m["rows"]["valid"] != expected["valid_frontal_ap_pa"]
                or m["rows"]["train_patients"] != expected["train_frontal_ap_pa_patients"]):
            raise PermissionError("S02 cache counts differ from the pinned release")
        # The source section is unchanged when S04 fills in measured batch sizes.
        from cxr_audit.provenance.hashing import sha256_json
        if m["config"]["sections"]["source"] != sha256_json(cfg["source"]):
            raise PermissionError("S02 cache source differs from the pinned CheXpert release")
        for name, key in (("index.npz", "index_sha256"), ("rows.csv", "rows_csv_sha256")):
            if sha256_file(self.root / name) != m[key]:
                raise PermissionError(f"S02 {name} hash mismatch")
        eligibility = m.get("eligibility", {})
        if (cfg["data"].get("qc_eligibility") != POLICY or eligibility.get("policy") != POLICY
                or eligibility.get("confirmed") is not True or eligibility.get("ledger") != "exclusions.csv"
                or sha256_file(self.root / "exclusions.csv") != eligibility.get("sha256")):
            raise PermissionError("S05 requires the approved, confirmed and hashed QC eligibility ledger")
        if any(m["config"]["sections"][key] != sha256_json(cfg[key]) for key in ("data", "input")):
            raise PermissionError("S02 cache label or input recipe differs from S05")
        with (self.root / "exclusions.csv").open(encoding="utf-8", newline="") as fh:
            exclusions = list(csv.DictReader(fh))
        if any(row["reason"] not in REASONS for row in exclusions):
            raise PermissionError("unknown input-QC exclusion reason")
        self.shards = []
        for shard in m["shards"]:
            path = self.root / "shards" / f"{shard['id']}.npy"
            if path.stat().st_size != shard["bytes"] or sha256_file(path) != shard["sha256"]:
                raise PermissionError("S02 canvas shard hash mismatch; rebuild the cache before training")
            header = np.load(path, mmap_mode="r", allow_pickle=False)
            if header.shape != (shard["n"], cfg["input"]["canvas"], cfg["input"]["canvas"]) or header.dtype != np.float32:
                raise PermissionError("S02 canvas shard shape or dtype differs")
            del header
            self.shards.append(str(path))
        with np.load(self.root / "index.npz", allow_pickle=False) as index:
            self.index = {k: index[k] for k in index.files}
        n = expected["train_frontal_ap_pa"] + expected["valid_frontal_ap_pa"]
        if (self.index["targets"].shape != (n, 14) or self.index["mask"].shape != (n, 14)
                or any(self.index[k].shape != (n,) for k in ("failed", "split", "shard", "offset"))
                or self.index["failed"].dtype != np.bool_ or self.index["mask"].dtype != np.bool_):
            raise PermissionError("invalid S02 label index")
        if (int((self.index["split"] == 0).sum()) != expected["train_frontal_ap_pa"]
                or int((self.index["split"] == 1).sum()) != expected["valid_frontal_ap_pa"]):
            raise PermissionError("S02 index split counts differ from the manifest")
        ids = [int(row["row_id"]) for row in exclusions]
        if (sorted(ids) != np.flatnonzero(self.index["failed"]).tolist()
                or len(ids) != m["decode_failures"]):
            raise PermissionError("QC ledger and failed-row index disagree")
        if any(row["split"] != ("train", "valid")[int(self.index["split"][int(row["row_id"])])]
               for row in exclusions):
            raise PermissionError("QC ledger split differs from the index")
        excluded = {s: sum(row["split"] == s for row in exclusions) for s in ("train", "valid")}
        if eligibility["excluded"] != excluded:
            raise PermissionError("excluded counts disagree with the QC ledger")
        self.train_ids = np.flatnonzero((self.index["split"] == 0) & ~self.index["failed"])
        self.valid_ids = np.flatnonzero((self.index["split"] == 1) & ~self.index["failed"])
        if eligibility["eligible"] != {"train": len(self.train_ids), "valid": len(self.valid_ids)}:
            raise PermissionError("eligible counts disagree with the S02 index")
        if not len(self.train_ids) or not len(self.valid_ids):
            raise PermissionError("empty eligible training or monitoring split")
        shard = self.index["shard"]
        if (shard < 0).any() or (shard >= len(self.shards)).any():
            raise PermissionError("invalid S02 shard index")
        lengths = np.array([s["n"] for s in m["shards"]])
        if (self.index["offset"] < 0).any() or (self.index["offset"] >= lengths[shard]).any():
            raise PermissionError("invalid S02 offset index")


class CanvasDataset(Dataset):
    def __init__(self, cache: CanvasCache, ids: np.ndarray, *, seed: int, epoch: int,
                 augmentation: list[float] | None, mean: list[float], std: list[float]):
        self.cache, self.ids = cache, ids
        self.seed, self.epoch, self.augmentation = seed, epoch, augmentation
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        self._maps: dict[int, np.ndarray] = {}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, item):
        row = int(self.ids[item])
        index = self.cache.index
        if index["failed"][row]:
            raise PermissionError("a failed-row placeholder must never enter S05")
        shard = int(index["shard"][row])
        if shard not in self._maps:
            self._maps[shard] = np.load(self.cache.shards[shard], mmap_mode="r", allow_pickle=False)
        gray = np.array(self._maps[shard][int(index["offset"][row])], copy=True)
        if self.augmentation is not None:
            gray *= intensity_scale(self.seed, self.epoch, row, self.augmentation)
            np.clip(gray, 0, 1, out=gray)
        x = (torch.from_numpy(gray).unsqueeze(0).expand(3, -1, -1) - self.mean) / self.std
        return x, torch.from_numpy(index["targets"][row]), torch.from_numpy(index["mask"][row])
