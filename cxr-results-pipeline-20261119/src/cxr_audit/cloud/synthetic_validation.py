"""Deterministic bounded validation fixtures; pure buffers, no paths or outcomes.

The exact generator is default_rng([seed, i]).random((512, 512), dtype=float32).
This is not a source-owner validation population or a real partition-access gate.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from cxr_audit.cloud.complete_placement import CANVAS_COLUMNS, PlacementError
from cxr_audit.cloud.staging import canonical_transfer_parquet, plan_transport_rows

SCHEMA = "cxr_audit.synthetic_validation_fixture/1"
MAX_ROWS = 64


def validate(spec):
    if not (isinstance(spec, dict) and set(spec) == {"schema", "seed", "n"} and spec["schema"] == SCHEMA
            and type(spec["seed"]) is int and 0 <= spec["seed"] < 2**32
            and type(spec["n"]) is int and 1 <= spec["n"] <= MAX_ROWS):
        raise PlacementError("Synthetic validation generator specification refused")


def _npy(array):
    out = io.BytesIO()
    np.save(out, array, allow_pickle=False)
    return out.getvalue()


def generate(spec, *, secret, shard_size, start_index):
    """Generate every expected byte before the caller opens a validation copy."""
    validate(spec)
    ids = [f"SYNTHETIC_VALIDATION_{i:04d}" for i in range(spec["n"])]
    source = np.stack([np.random.default_rng([spec["seed"], i]).random((512, 512), dtype=np.float32)
                       for i in range(spec["n"])])
    plan = plan_transport_rows(ids, secret, partition="validation_select", shard_size=shard_size,
                               start_index=start_index)
    rows, packed = [], {}
    for item in plan:
        rows.append({"upload_key": item.upload_key, "partition": "validation_select", "shard": item.shard,
                     "offset": item.offset, "shape": [512, 512], "dtype": "float32"})
        packed.setdefault(item.shard, []).append(source[item.source_position])
    return {"source_rows": [{"source_id": sid, "shard": 0, "offset": i} for i, sid in enumerate(ids)],
            "source_shards": {0: _npy(source)},
            "rows_raw": canonical_transfer_parquet(pd.DataFrame(rows, columns=CANVAS_COLUMNS)),
            "shards": {index: _npy(np.stack(values)) for index, values in packed.items()}}
