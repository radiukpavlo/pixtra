"""Producer-to-consumer integration of the S02 local cache (Codex review of c37f994, finding 9): stream 1's actual
producer ``cxr_audit.data.padchest_canvas.build_padchest_cache`` (00b3183) builds a cache from synthetic PNGs and a
synthetic training-only S01 ledger, and ``stageio.inputs.load_canvases`` consumes it.

The producer and its dependencies are not on this branch (``data/`` and ``provenance/`` are under the S05b freeze),
so the case runs where the producer is importable (the integration branch after the stream 1 merge) or where
``CXR_S02_PRODUCER_SRC`` names a read-only copy of stream 1's ``src/``; the producer then runs in its own
subprocess. Otherwise it is skipped. Synthetic images only; the "accepted" status set here stands in for the upstream
acceptance that no producer grants yet and is never written outside a pytest temporary folder.

The consumer refuses every real cache at its real-input hold (Codex review of e766f86, acceptance-admission
follow-up), whatever its status, so the compatibility cases lift that one hold in memory (``real_input_admitted``);
``test_the_actual_producer_cache_hits_the_real_input_hold`` runs without it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cxr_audit.stageio import inputs
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import Layout, write_json

ENV = "CXR_S02_PRODUCER_SRC"
PRODUCER = "cxr_audit.data.padchest_canvas"
BUILD = r'''
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from cxr_audit.data import padchest_canvas as cache
from cxr_audit.provenance.hashing import hash_ids, sha256_file

args = json.loads(sys.argv[1])
work = Path(args["work"])
data, source = work / "restricted", work / "s01"
data.mkdir()
source.mkdir()
records = []
for i in range(args["count"]):
    h, w = (11, 17) if i % 2 else (19, 13)
    path = data / f"private-synthetic-{i:03d}.png"
    if i in args["corrupt"]:
        path.write_bytes(b"not a png")
    else:
        arr = np.arange(h * w, dtype=np.uint16).reshape(h, w) + i
        Image.fromarray(arr.astype(np.uint8) if i % 2 else arr).save(path)
    records.append({"meta": {"sample_id": f"padchest_gr/private-synthetic-{i:03d}", "dataset": "padchest_gr",
                             "split": "train", "qc_orientation_verified": True, "image_width": w, "image_height": h},
                    "source_refs": [{"role": "image", "path": path.name, "bytes": path.stat().st_size,
                                     "sha256": sha256_file(path)}]})
normalized = source / cache.NORMALIZED
normalized.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
manifest = {"stage": "S01", "scope": "train_only", "status": "BUILT_NOT_YET_ANALYSIS_ELIGIBLE",
            "included": len(records), "pending_checks": ["saved_v3_fold_comparison"],
            "ordered_row_sha256": hash_ids(r["meta"]["sample_id"] for r in records),
            "files": {cache.NORMALIZED: sha256_file(normalized)}}
(source / "B_padchest_gr.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
report = cache.build_padchest_cache(source_manifest=source / "B_padchest_gr.manifest.json", data_root=data,
                                    out=Path(args["out"]), shard_size=args["shard_size"], workers=1,
                                    max_shards=args["max_shards"])
print(json.dumps({k: report[k] for k in ("status", "included", "excluded", "source_rows", "shards", "identity_sha256")}))
'''


def producer_env() -> dict[str, str]:
    src = os.environ.get(ENV)
    if src:
        if not (Path(src) / "cxr_audit" / "data" / "padchest_canvas.py").is_file():
            pytest.fail(f"{ENV}={src} does not hold stream 1's S02 producer")
        return {**os.environ, "PYTHONPATH": src}
    if importlib.util.find_spec(PRODUCER) is None:
        pytest.skip(f"stream 1's S02 producer is not on this branch; set {ENV} to a read-only copy of its src/")
    return dict(os.environ)


def build(tmp_path: Path, *, count: int = 17, shard_size: int = 5, corrupt=(6,), max_shards=None):
    layout = Layout(tmp_path / "run")
    out = layout.canvas_dir("padchest_gr", "train")
    out.parent.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    args = {"work": str(work), "out": str(out), "count": count, "shard_size": shard_size, "corrupt": list(corrupt),
            "max_shards": max_shards}
    res = subprocess.run([sys.executable, "-c", BUILD, json.dumps(args)], env=producer_env(), capture_output=True,
                         text=True, timeout=600, check=False)
    assert res.returncode == 0, res.stderr[-3000:]
    return layout, out, json.loads(res.stdout.strip().splitlines()[-1])


def accept(out: Path) -> None:
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    write_json(out / "manifest.json", {**manifest, "status": inputs.ACCEPTED_STATUS})


def load(layout):
    return inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=False)


def test_the_producer_cache_is_consumed_with_its_unit_identities_after_acceptance(tmp_path, real_input_admitted):
    layout, out, report = build(tmp_path)
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE" and report["excluded"] == 1
    with pytest.raises(ContractError, match="not accepted"):                  # a candidate stays refused
        load(layout)
    accept(out)
    canv = load(layout)
    assert len(canv) == 16 and "padchest_gr/private-synthetic-006" not in canv.sample_ids
    assert canv.provenance["cache_identity_sha256"] == report["identity_sha256"]
    assert (canv.provenance["source_rows"], canv.provenance["excluded"], len(canv.provenance["units"])) == (17, 1, 4)
    first = np.load(out / "shard-000000" / "canvases.npy")
    assert np.array_equal(canv.batch(0, len(first)), first)
    receipt = json.loads((out / "shard-000001" / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["identity"]["start"] == 5 and receipt["excluded"][0]["source_row"] == 6
    assert [int(x) for x in canv.geometry["source_row"]][5:7] == [5, 7]          # source rows skip the exclusion


def test_a_partial_producer_cache_is_refused_even_when_marked_accepted(tmp_path, real_input_admitted):
    layout, out, report = build(tmp_path, max_shards=2)
    assert report["status"] == "PARTIAL"
    with pytest.raises(ContractError, match="not accepted"):
        load(layout)
    accept(out)
    with pytest.raises(ContractError, match="totals"):
        load(layout)


@pytest.mark.parametrize(("edit", "message"), [
    (lambda r, identity: r["identity"].update(cache_identity_sha256="0" * 64), "not bound"),
    (lambda r, identity: r.update(identity=identity), "not bound"),
    (lambda r, identity: r["excluded"][0].update(reason="SKIPPED"), "wrong schema, reason"),
    (lambda r, identity: r["identity"].update(source_rows=4), "account for"),
])
def test_a_tampered_producer_unit_is_refused(tmp_path, real_input_admitted, edit, message):
    from cxr_audit.provenance.hashing import sha256_file

    layout, out, _ = build(tmp_path)
    accept(out)
    unit = out / "shard-000001"
    receipt = json.loads((unit / "receipt.json").read_text(encoding="utf-8"))
    edit(receipt, json.loads((out / "identity.json").read_text(encoding="utf-8")))
    write_json(unit / "receipt.json", receipt)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["units"][1]["receipt_sha256"] = sha256_file(unit / "receipt.json")
    write_json(out / "manifest.json", manifest)
    with pytest.raises(ContractError, match=message):
        load(layout)


def test_the_actual_producer_cache_hits_the_real_input_hold(tmp_path):
    layout, out, report = build(tmp_path)
    for status in (report["status"], inputs.ACCEPTED_STATUS):              # the candidate, then the status word
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        write_json(out / "manifest.json", {**manifest, "status": status})
        with pytest.raises(ContractError, match="real input admission is blocked"):
            load(layout)
