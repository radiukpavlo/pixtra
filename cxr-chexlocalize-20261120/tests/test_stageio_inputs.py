"""The S02 local-cache adapter (``cxr_audit.stageio.inputs``) on synthetic nonsquare, odd-sized images only.

Every cache is written to a pytest temporary folder with the locked ``data.canvas.to_canvas`` and the §10.1 ETM
renderer; no real canvas, checkpoint or sealed partition is read.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from cxr_audit.data.canvas import to_canvas
from cxr_audit.extract.etm_passes import etm_canvas
from cxr_audit.provenance import gating
from cxr_audit.stageio import inputs
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import Layout, write_json

SIZES = [(301, 457), (523, 311), (377, 379), (641, 333)]                 # (width, height): odd, never square
IDS = [f"padchest_gr/s{i:03d}" for i in range(len(SIZES))]


def natives():
    rng = np.random.default_rng(5)
    return [np.clip(rng.normal(80, 20, size=(h, w)), 0, 255).astype(np.uint8) for w, h in SIZES]


def cache(root, partition="train", *, etm=False, shard_size=3):
    layout = Layout(root)
    rendered = [etm_canvas(img) if etm else to_canvas(img) for img in natives()]
    folder = layout.etm_canvas_dir("padchest_gr", partition) if etm else layout.canvas_dir("padchest_gr", partition)
    inputs.write_cache(folder, partition=partition, sample_ids=IDS, canvases=[c for c, _ in rendered],
                       geometry=[inputs.etm_cache_geometry(g) if etm else g for _, g in rendered], shard_size=shard_size, etm=etm)
    return layout, folder, rendered


def test_float32_canvases_and_per_row_letterboxes_round_trip(tmp_path):
    layout, _, rendered = cache(tmp_path)
    canv = inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)
    assert canv.sample_ids == tuple(IDS) and len(canv.shards) == 2               # two shards, rows in order
    batch = canv.batch(0, 4)
    assert batch.dtype == np.float32 and 0.0 <= batch.min() and batch.max() <= 1.0
    assert all(np.array_equal(batch[i], rendered[i][0]) for i in range(len(IDS)))
    pads = {(int(canv.geometry["pad_x"][i]), int(canv.geometry["pad_y"][i])) for i in range(len(IDS))}
    assert len(pads) == len(IDS)                                                 # distinct letterbox per row
    for (w, h), s, (_, g) in zip(SIZES, IDS, rendered, strict=True):
        full = canv.to_canvas(s, [(0, 0, w, h)])[0]                              # native frame -> content box
        assert full == pytest.approx(canv.content_box(s))
        assert canv.content_box(s) == (g["pad_x"], g["pad_y"], g["pad_x"] + g["canvas_w"], g["pad_y"] + g["canvas_h"])
        x = canv.to_canvas(s, [(w / 2, h / 2, w / 2, h / 2)])[0]
        assert x[0] == pytest.approx(g["pad_x"] + g["scale_x"] * w / 2)
        assert x[1] == pytest.approx(g["pad_y"] + g["scale_y"] * h / 2)


def test_the_etm_cache_uses_the_480_renderer_inside_a_16_pixel_frame(tmp_path):
    layout, folder, _ = cache(tmp_path, etm=True)
    canv = inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True, etm=True)
    for s, (w, h) in zip(IDS, SIZES, strict=True):
        x0, y0, x1, y1 = canv.content_box(s)
        assert min(x0, y0) >= 16 and max(x1, y1) <= 512 - 16 and max(x1 - x0, y1 - y0) == 480
        assert canv.to_canvas(s, [(0, 0, w, h)])[0] == pytest.approx((x0, y0, x1, y1))
    identity = json.loads((folder / "identity.json").read_text(encoding="utf-8"))
    write_json(folder / "identity.json", {k: v for k, v in identity.items() if k != "renderer"})
    with pytest.raises(ContractError, match="identity"):                       # a primary-renderer cache is refused
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True, etm=True)


def test_a_missing_etm_cache_refuses_as_pending(tmp_path):
    layout, _, _ = cache(tmp_path)
    with pytest.raises(ContractError, match="PENDING_ETM_RENDERER"):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True, etm=True)


def test_tampering_status_and_synthetic_use_are_refused(tmp_path, real_input_admitted):
    layout, folder, _ = cache(tmp_path)
    with pytest.raises(ContractError, match="synthetic"):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=False)
    arr = np.load(folder / "shard-000001" / "canvases.npy")
    arr[0, 256, 256] = 0.5 if arr[0, 256, 256] != 0.5 else 0.25
    np.save(folder / "shard-000001" / "canvases.npy", arr)
    with pytest.raises(ContractError, match="changed after the build"):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)
    layout, folder, _ = cache(tmp_path / "status")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    write_json(folder / "manifest.json", {**manifest, "status": "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"})
    with pytest.raises(ContractError, match="not accepted"):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=False)
    with pytest.raises(ContractError, match="reads only SYNTHETIC_FIXTURE caches"):      # never a mixed root
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)
    write_json(folder / "manifest.json", {**manifest, "status": "PARTIAL"})
    with pytest.raises(ContractError, match="not accepted"):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=False)


def test_a_sealed_partition_is_refused_before_any_cache_file_is_read(tmp_path, monkeypatch):
    layout, _, _ = cache(tmp_path, partition="test")
    touched = []
    monkeypatch.setattr(inputs, "read_json", lambda p: touched.append(p))
    monkeypatch.setattr(inputs.np, "load", lambda *a, **k: touched.append(a))
    with pytest.raises(gating.PartitionAccessError):
        inputs.load_canvases(layout, "padchest_gr", "test", synthetic_allowed=True)
    assert touched == []


def test_model_input_takes_float32_only():
    norm = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
    x = inputs.model_input(np.full((2, 8, 8), 0.75, dtype=np.float32), norm)
    assert tuple(x.shape) == (2, 3, 8, 8) and float(x[0, 0, 0, 0]) == pytest.approx(1.0)
    with pytest.raises(ContractError, match="float32"):
        inputs.model_input(np.zeros((1, 8, 8), dtype=np.uint8), norm)


def test_rows_breaking_the_geometry_contract_are_refused(tmp_path):
    """Stream 1's S02 geometry contract (19 October 2026, 00:50): per-row x and y scales and the centring pad."""

    layout = Layout(tmp_path)
    rendered = [to_canvas(img) for img in natives()]
    geometry = [g for _, g in rendered]
    geometry[1] = {**geometry[1], "scale_y": geometry[1]["scale_x"] * 1.01}       # one shared scale is not allowed
    inputs.write_cache(layout.canvas_dir("padchest_gr", "train"), partition="train", sample_ids=IDS,
                       canvases=[c for c, _ in rendered], geometry=geometry)
    with pytest.raises(ContractError, match="geometry contract"):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)
    geometry[1] = {**rendered[1][1], "pad_x": rendered[1][1]["pad_x"] + 1}
    inputs.write_cache(layout.canvas_dir("padchest_gr", "train"), partition="train", sample_ids=IDS,
                       canvases=[c for c, _ in rendered], geometry=geometry)
    with pytest.raises(ContractError, match="geometry contract"):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)


# --- finding 9 (Codex review of c37f994): stream 1's per-unit S02 identity ------------------------------------------

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def edit_receipt(folder, k, edit):
    """Edit unit ``k``'s receipt and re-bind its hash in the manifest, so the deeper checks are reached."""

    from cxr_audit.provenance.hashing import sha256_file

    unit = folder / f"shard-{k:06d}"
    receipt = read(unit / "receipt.json")
    edit(receipt)
    write_json(unit / "receipt.json", receipt)
    manifest = read(folder / "manifest.json")
    manifest["units"][k]["receipt_sha256"] = sha256_file(unit / "receipt.json")
    write_json(folder / "manifest.json", manifest)


def edit_manifest(folder, edit):
    manifest = read(folder / "manifest.json")
    edit(manifest)
    write_json(folder / "manifest.json", manifest)


def test_each_unit_carries_its_own_identity_bound_to_the_cache_identity(tmp_path):
    from cxr_audit.provenance.hashing import sha256_json

    layout, folder, _ = cache(tmp_path)
    identity = read(folder / "identity.json")
    receipt = read(folder / "shard-000001" / "receipt.json")
    assert receipt["identity"] == {"cache_identity_sha256": sha256_json(identity), "index": 1, "start": 3,
                                   "source_rows": 1, "source_records_sha256": receipt["identity"]["source_records_sha256"]}
    canv = inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)
    prov = canv.provenance
    assert prov["cache_identity_sha256"] == sha256_json(identity) == read(folder / "manifest.json")["identity_sha256"]
    assert [u["source_records_sha256"] for u in prov["units"]] == \
        [read(folder / f"shard-{k:06d}" / "receipt.json")["identity"]["source_records_sha256"] for k in (0, 1)]
    assert (prov["source_rows"], prov["included"], prov["excluded"]) == (4, 4, 0)


@pytest.mark.parametrize(("edit", "message"), [
    (lambda r, identity: r.update(identity=identity), "not bound"),          # the global identity, as c37f994 expected
    (lambda r, identity: r.pop("schema"), "is not cxr_audit.padchest_cache_unit/1"),        # stream 1 00b3183
    (lambda r, identity: r.update(schema="cxr_audit.padchest_cache_unit/0"), "is not cxr_audit.padchest_cache_unit"),
    (lambda r, identity: r["identity"].update(cache_identity_sha256="0" * 64), "not bound"),
    (lambda r, identity: r["identity"].pop("source_records_sha256"), "not bound"),
    (lambda r, identity: r["identity"].update(index=0), "index, start"),
    (lambda r, identity: r["identity"].update(start=4), "index, start"),
    (lambda r, identity: r["identity"].update(source_records_sha256="not-a-hash"), "source-record hash"),
    (lambda r, identity: r["identity"].update(source_rows=2), "account for"),
    (lambda r, identity: r.update(included=2), "account for"),
    (lambda r, identity: r.update(excluded=[{"sample_id": "x", "source_row": 3, "reason": "DECODE_FAILURE"}]),
     "account for"),
])
def test_a_unit_identity_or_count_that_breaks_the_s02_contract_is_refused(tmp_path, edit, message):
    layout, folder, _ = cache(tmp_path)
    identity = read(folder / "identity.json")
    edit_receipt(folder, 1, lambda r: edit(r, identity))
    with pytest.raises(ContractError, match=message):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)


@pytest.mark.parametrize(("edit", "message"), [
    (lambda m: m.update(identity_sha256="0" * 64), "not bound to this cache identity"),
    (lambda m: m.update(included=3), "totals"),
    (lambda m: m.update(excluded=1), "totals"),
    (lambda m: m.update(source_rows=5), "totals"),
    (lambda m: m.update(shards=1), "totals"),
    (lambda m: m["units"].pop(), "totals"),                                  # a missing last unit
    (lambda m: m["units"].reverse(), "out of sequence"),
    (lambda m: m["units"][0].update(excluded=1), "account for"),
])
def test_manifest_totals_sequence_and_identity_are_verified(tmp_path, edit, message):
    layout, folder, _ = cache(tmp_path)
    edit_manifest(folder, edit)
    with pytest.raises(ContractError, match=message):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)


def test_excluded_source_rows_are_accounted_and_cross_linked(tmp_path):
    layout = Layout(tmp_path)
    rendered = [to_canvas(img) for img in natives()]
    folder = layout.canvas_dir("padchest_gr", "train")
    inputs.write_cache(folder, partition="train", sample_ids=IDS, canvases=[c for c, _ in rendered],
                       geometry=[g for _, g in rendered], shard_size=3, excluded={IDS[1]: "DECODE_FAILURE"})
    canv = inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)
    assert canv.sample_ids == (IDS[0], IDS[2], IDS[3]) and canv.provenance["excluded"] == 1
    assert [int(x) for x in canv.geometry["source_row"]] == [0, 2, 3] and canv.where.tolist() == [[0, 0], [0, 1], [1, 0]]
    assert np.array_equal(canv.batch(1, 2)[0], rendered[2][0])
    for edit, message in ((lambda r: r["excluded"][0].update(reason="SKIPPED"), "wrong schema, reason"),
                          (lambda r: r["excluded"][0].update(source_row=2), "cover|cross-link"),
                          (lambda r: r["excluded"][0].update(source_row=7), "position"),
                          (lambda r: r.update(excluded=[]), "account for")):
        inputs.write_cache(folder, partition="train", sample_ids=IDS, canvases=[c for c, _ in rendered],
                           geometry=[g for _, g in rendered], shard_size=3, excluded={IDS[1]: "DECODE_FAILURE"})
        edit_receipt(folder, 0, edit)
        with pytest.raises(ContractError, match=message):
            inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)


def test_row_keys_must_cross_link_to_their_unit_and_source_range(tmp_path):
    import csv

    from cxr_audit.provenance.hashing import sha256_file

    layout, folder, _ = cache(tmp_path)
    unit = folder / "shard-000000"
    with (unit / "rows.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    rows[1][1] = "9"                                                          # a source row outside the unit's range
    with (unit / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(rows)
    edit_receipt(folder, 0, lambda r: r["files"].update({"rows.csv": sha256_file(unit / "rows.csv")}))
    with pytest.raises(ContractError, match="cross-link"):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=True)


# --- the real-input acceptance hold (Codex review of e766f86, acceptance-admission follow-up) ------------------------

HOLD = "real input admission is blocked"


def _accepted(folder, **extra):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    write_json(folder / "manifest.json", {**manifest, "status": inputs.ACCEPTED_STATUS, **extra})


@pytest.mark.parametrize("etm", [False, True])
def test_a_real_context_hits_the_real_input_hold_for_cold_and_warm_caches(tmp_path, etm, monkeypatch):
    layout = Layout(tmp_path / "cold")
    with pytest.raises(ContractError, match=HOLD):                       # cold: the hold, not CacheAbsent
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=False, etm=etm)
    layout, folder, _ = cache(tmp_path / "warm", etm=etm)
    for extra in ({}, {"acceptance_status": "ACCEPTED", "acceptance_receipt_sha256": "1" * 64},
                  {"status": "COMPONENTS_INSPECTED_ACCEPTANCE_PENDING"}):
        _accepted(folder, **extra)                     # status words and forged fields on a structurally valid cache
        with pytest.raises(ContractError, match=HOLD):
            inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=False, etm=etm)
    touched = []                                       # warm, with garbage metadata: nothing is read or hashed
    (folder / "identity.json").write_bytes(b"\x00 not json")
    monkeypatch.setattr(inputs, "read_json", lambda p: touched.append(p))
    from cxr_audit.provenance import hashing

    monkeypatch.setattr(hashing, "sha256_file", lambda p: touched.append(p))     # imported where it is used
    monkeypatch.setattr(inputs.np, "load", lambda *a, **k: touched.append(a))
    with pytest.raises(ContractError, match=HOLD):
        inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=False, etm=etm)
    assert touched == []


def test_behind_the_hold_an_accepted_cache_passes_its_structural_checks(tmp_path, real_input_admitted):
    layout, folder, _ = cache(tmp_path)
    _accepted(folder)
    assert len(inputs.load_canvases(layout, "padchest_gr", "train", synthetic_allowed=False)) == len(IDS)
