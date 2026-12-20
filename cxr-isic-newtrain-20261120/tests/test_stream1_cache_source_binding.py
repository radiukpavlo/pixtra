"""Rehashed synthetic shard corruption must not sever the S01 source binding."""
import csv
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_stream1_padchest_canvas as fixtures
from PIL import Image

from cxr_audit.data import padchest_canvas as cache
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance.hashing import hash_ids, sha256_file


def rewrite_unit(folder, mutate):
    receipt_path = folder / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    geometry = pq.read_table(folder / "geometry.parquet").to_pylist()
    mutate(geometry, receipt)
    pq.write_table(pa.Table.from_pylist(geometry, schema=cache.GEOMETRY), folder / "geometry.parquet")
    with (folder / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ["sample_id", "source_row", "shard", "offset"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in geometry)
    receipt["ordered_row_sha256"] = hash_ids(row["sample_id"] for row in geometry)
    receipt["files"] = {name: sha256_file(folder / name) for name in receipt["files"]}
    receipt_path.write_text(json.dumps(receipt))


@pytest.mark.parametrize("mutation", ["sample", "source_row", "shard", "native_width", "scale", "percentile", "qc"])
def test_rehashed_included_rows_must_match_source(tmp_path, mutation):
    args, records, _ = fixtures.fixture(tmp_path, 24)
    cache.build_padchest_cache(**args)
    folder = args["out"] / "shard-000000"
    def mutate(rows, receipt):
        row = rows[21]  # after the twenty fresh-render checks
        if mutation == "sample":
            row["sample_id"] = "padchest_gr/synthetic-wrong-key"
        elif mutation == "source_row":
            row["source_row"] = 23
            row["sample_id"] = records[23]["meta"]["sample_id"]
        elif mutation == "shard":
            row["shard"] = 77
        elif mutation == "native_width":
            row["image_w"] += 1
        elif mutation == "scale":
            row["scale_x"] *= 2
        elif mutation == "percentile":
            row["p_hi"] = float("nan")
        elif mutation == "qc":
            row["qc_finite"] = False
    rewrite_unit(folder, mutate)
    before = sha256_file(folder / "receipt.json")
    with pytest.raises(BindingError, match="S02"):
        cache.build_padchest_cache(**args)
    assert sha256_file(folder / "receipt.json") == before


@pytest.mark.parametrize("mutation", ["sample", "duplicate", "reason", "outside"])
def test_rehashed_excluded_rows_must_cover_the_source_once(tmp_path, mutation):
    args, records, manifest = fixtures.fixture(tmp_path, 2)
    for record in records:
        ref = record["source_refs"][0]
        Image.fromarray(np.zeros((record["meta"]["image_height"], record["meta"]["image_width"]), dtype=np.uint16)).save(args["data_root"] / ref["path"])
        path = args["data_root"] / ref["path"]
        ref.update(bytes=path.stat().st_size, sha256=sha256_file(path))
    fixtures.save_source(args["source_manifest"], records, manifest)
    cache.build_padchest_cache(**args)
    folder = args["out"] / "shard-000000"
    def mutate(rows, receipt):
        if mutation == "sample":
            receipt["excluded"][0]["sample_id"] = "padchest_gr/synthetic-wrong-key"
        elif mutation == "duplicate":
            receipt["excluded"][1] = dict(receipt["excluded"][0])
        elif mutation == "reason":
            receipt["excluded"][0]["reason"] = ""
        elif mutation == "outside":
            receipt["excluded"][0]["source_row"] = 999
    rewrite_unit(folder, mutate)
    before = sha256_file(folder / "receipt.json")
    with pytest.raises(BindingError, match="S02"):
        cache.build_padchest_cache(**args)
    assert sha256_file(folder / "receipt.json") == before


def test_boolean_included_count_is_not_an_integer_receipt(tmp_path):
    args, _, _ = fixtures.fixture(tmp_path, 1)
    cache.build_padchest_cache(**args)
    folder = args["out"] / "shard-000000"
    rewrite_unit(folder, lambda rows, receipt: receipt.update(included=True))
    with pytest.raises(BindingError, match="S02"):
        cache.build_padchest_cache(**args)
