"""The selection-seed full-train slot (integrator disposition
``requests/20261022_S3_seed17_selected_S06_identity_disposition.md``): for a factorial cell, seed 17 ``full`` resolves
through the authenticated S06 selection, delivered at ``S06/lr_selection.json`` and bound by the Freeze 2 inventory
that ``FROZEN_ENCODERS.json`` binds, to the selected S06 fit (stage ``S06``, role ``lr_select``), never to an S07
seed-17 fit; ``rn50_gap_v3ref``, the other seeds and the folds keep their S07/S08 ids. The generated negatives cover
a non-selected S06 fit, a changed selection or digest, a wrong run, cell, seed, rate, stage or role, a duplicate or
missing slot and an altered inventory-to-marker binding.

Generated fixtures only (synthetic selection documents, inventories, markers and tiny encoders); never evidence.
``train.fit_spec.check_selection`` takes the cell ids from ``models.factory``, which imports torch: without torch, this
module's tests replace that module by a stand-in holding the ``study_v4.yaml`` cells (with torch the real factory is
used). The checkpoint-loading tests need torch."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib.util
import json
import os
import pickle
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from cxr_audit.config import load_v4
from cxr_audit.extract import latents
from cxr_audit.provenance import gating
from cxr_audit.provenance.hashing import is_sha256, sha256_file, sha256_json
from cxr_audit.stageio import selection, synthetic
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import Layout, fit_id, read_json, write_json
from cxr_audit.stageio.selection import SelectionError
from cxr_audit.train.fit_spec import check_selection, lr_fit_id, selection_digest

CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
LR = synthetic.FIXTURE_SELECTED_LR
OTHER_LR = {c: next(lr for lr in (3.0e-5, 1.0e-4, 3.0e-4) if lr != LR[c]) for c in CELLS}   # a non-selected rate
RUN = synthetic.FIXTURE_WAVE
FOLD2 = "S08-cnxt_grid-s17-f2"
HEADS = list(synthetic.HEADS)


@pytest.fixture(autouse=True)
def cell_ids(monkeypatch):
    """Without torch only: ``models.factory`` replaced by the ``study_v4.yaml`` cells (module docstring)."""

    if importlib.util.find_spec("torch") is None:
        study = load_v4("study_v4")
        stub = types.ModuleType("cxr_audit.models.factory")
        stub.CELLS = {c["id"]: SimpleNamespace(backbone=c["backbone"]) for c in study["cells"]}
        stub.REFERENCE_CELLS = {c["id"]: SimpleNamespace(backbone=c["backbone"]) for c in study["reference_cells"]}
        stub.CELL_IDS = tuple(stub.CELLS)
        stub.ALL_CELLS = {**stub.CELLS, **stub.REFERENCE_CELLS}
        monkeypatch.setitem(sys.modules, "cxr_audit.models.factory", stub)


def h(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def chosen(rates=None) -> dict:
    rates = rates or LR
    return {c: {"learning_rate": rates[c], "record_sha256": h("record", c, rates[c]), "selected_epoch": 3,
                "selected_weights_sha256": h("weights", c, rates[c])} for c in CELLS}


def s06(cell, rate=None) -> str:
    return lr_fit_id("S06", cell, 17, LR[cell] if rate is None else rate)


def deliver(root, doc=None, *, raw=None):
    path = root / selection.SELECTION_PATH
    if raw is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    else:
        write_json(path, synthetic.selection_document(chosen()) if doc is None else doc)
    return path


def s10_hashes(block) -> dict:
    """The verified hashes the S10 writer adds per selected fit (generated values matching the document)."""

    return {e["fit_id"]: {"fit_record_sha256": h("record file", e["fit_id"]),
                          "checkpoint_sha256": h("weights", key.split("/")[0], e["learning_rate"])}
            for key, e in block["slots"].items()}


def entries_for(block) -> dict:
    out = {}
    for entry in (block.get("slots") or {}).values():
        if isinstance(entry, dict) and isinstance(entry.get("fit_id"), str) and is_sha256(entry.get("checkpoint_sha256")):
            out[entry["fit_id"]] = entry["checkpoint_sha256"]
    return out


def freeze(root, block=None, *, checkpoints=None, raw=None, bind_inventory=True):
    """Freeze 2 as the S10 writer binds the selection: the inventory with the completed block, and in
    ``FROZEN_ENCODERS.json`` each selected fit's checkpoint hash and the inventory's hash under its path."""

    if block is None:
        plain = selection.selection_block(root)
        block = selection.inventory_block(plain, s10_hashes(plain))
    inventory = root / selection.INVENTORY
    if raw is None:
        write_json(inventory, {"marker": gating.FROZEN_ENCODERS, selection.INVENTORY_FIELD: block})
    else:
        inventory.parent.mkdir(parents=True, exist_ok=True)
        inventory.write_bytes(raw)
    entries = entries_for(block) if checkpoints is None else dict(checkpoints)
    entries.update({"S07-cnxt_grid-s23": h("s07"), "S08-cnxt_grid-s17-f0": h("s08")})      # other slots unchanged
    if bind_inventory:
        entries[selection.INVENTORY] = sha256_file(inventory)
    if not (root / gating.PROTOCOL_TAG).exists():
        gating.write_marker(root, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="0" * 40,
                                                           osf_registration_id="synthetic-osf"))
    (root / gating.FROZEN_ENCODERS).unlink(missing_ok=True)
    gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints=entries))
    return block


def frozen_root(tmp_path):
    deliver(tmp_path)
    return freeze(tmp_path)


def symlink_or_skip(target, link, *, directory=False):
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symbolic links unavailable here ({exc})")


# --- resolution ----------------------------------------------------------------------------------------------------

def test_every_other_slot_keeps_its_s07_or_s08_id(tmp_path):
    frozen_root(tmp_path)
    bound = selection.read_bound_selection(tmp_path)
    for given in (None, bound, bound.slots):
        assert fit_id("rn50_gap_v3ref", 17, "full", slots=given) == "S07-rn50_gap_v3ref-s17"   # decision 22
        assert selection.resolve_slot("rn50_gap_v3ref", 17, "full", slots=given)["role"] == "full"
        for cell in CELLS:
            for seed in (23, 42, 101, 202):
                assert selection.resolve_slot(cell, seed, "full", slots=given) == {
                    "key": f"{cell}/s{seed}/full", "fit_id": f"S07-{cell}-s{seed}", "stage": "S07", "role": "full",
                    "fold": None, "learning_rate": None}
            for k in range(5):
                slot = selection.resolve_slot(cell, 17, f"fold{k}", slots=given)
                assert (slot["fit_id"], slot["stage"], slot["role"], slot["fold"]) == (
                    f"S08-{cell}-s17-f{k}", "S08", "crossfit", k)
    for bad in ("fold5", "fold", "Full"):
        with pytest.raises(ValueError, match="fit must be"):
            selection.resolve_fit_id("cnxt_grid", 17, bad)


def test_the_selection_slot_resolves_only_through_the_slots_to_the_selected_s06_fit(tmp_path):
    frozen_root(tmp_path)
    block = selection.selection_block(tmp_path)
    bound = selection.read_bound_selection(tmp_path)
    assert bound.marker_bound and isinstance(bound.slots, selection.BoundSlots)
    for cell in CELLS:
        for resolve in (selection.resolve_fit_id, fit_id):
            with pytest.raises(SelectionError, match=f"resolves only through.*no S07-{cell}-s17 fit "
                                                   r"\(the seed-17 trunk at the selection seed\) is trained"):
                resolve(cell, 17, "full")
        for given in (bound, bound.slots):
            slot = selection.resolve_slot(cell, 17, "full", slots=given)
            assert slot == {"key": f"{cell}/s17/full", "fit_id": s06(cell), "stage": "S06", "role": "lr_select",
                            "fold": None, "learning_rate": LR[cell]}
            assert fit_id(cell, 17, "full", slots=given) == s06(cell)
    assert "S07-cnxt_grid-s17" not in json.dumps(block)


def test_unauthenticated_slots_never_resolve(tmp_path):
    """Review finding 3: ``check_slots`` checks shape only, so a hand-built mapping (even one equal to the bound
    slots), the selection block before the marker, or a selection built without the marker resolves nothing."""

    frozen_root(tmp_path)
    bound = selection.read_bound_selection(tmp_path)
    plain = json.loads(json.dumps(dict(bound.slots)))
    unbound = selection.BoundSelection(bound.block, bound.cells)          # as the S10 writer builds one
    assert plain == bound.slots and unbound == bound and not unbound.marker_bound
    for given in (plain, selection.selection_block(tmp_path)["slots"], list(plain.items())):
        for resolve in (selection.resolve_fit_id, fit_id):
            for slot in (("cnxt_grid", 17, "full"), ("cnxt_grid", 23, "full"), ("cnxt_grid", 17, "fold1")):
                with pytest.raises(SelectionError, match="accepted only from read_bound_selection"):
                    resolve(*slot, slots=given)
    for given in (unbound, unbound.slots):
        with pytest.raises(SelectionError, match="was not read through the Freeze 2 marker"):
            selection.resolve_slot("cnxt_grid", 17, "full", slots=given)
    with pytest.raises(TypeError):
        bound.slots["cnxt_grid/s17/full"] = plain["cnxt_grid/s17/full"]          # read-only
    bound.slots["cnxt_grid/s17/full"]["fit_id"] = "S07-cnxt_grid-s17"            # a copy: the binding is unchanged
    assert selection.resolve_fit_id("cnxt_grid", 17, "full", slots=bound) == s06("cnxt_grid")


def test_the_selection_block_binds_the_bytes_the_digest_and_the_slots(tmp_path):
    path = deliver(tmp_path)
    doc = read_json(path)
    assert check_selection(doc, load_v4("finetune")) == doc["selection_sha256"] == selection_digest(doc)
    block = selection.selection_block(tmp_path, run_id=RUN)
    assert json.loads(json.dumps(block)) == block
    assert block == {"path": "S06/lr_selection.json", "sha256": sha256_file(path),
                     "selection_sha256": doc["selection_sha256"], "run_id": RUN,
                     "slots": {f"{c}/s17/full": {"fit_id": s06(c), "stage": "S06", "role": "lr_select",
                                                 "learning_rate": LR[c]} for c in CELLS}}
    # The non-selected grid fits are declared fixture placeholders, never written fits or measured values.
    selected = {doc["cells"][c]["fit_id"] for c in CELLS}
    assert len(doc["records_sha256"]) == 12 and selected <= set(doc["records_sha256"])
    assert all("validation_select_core_ap_by_lr" not in doc["cells"][c] for c in CELLS)
    with pytest.raises(SelectionError, match="belongs to run 'synthetic-wave', not to run 'another-run'"):
        selection.selection_block(tmp_path, run_id="another-run")


def _rehash(doc):
    doc["selection_sha256"] = selection_digest(doc)


def _select(doc, cell, rate):
    doc["cells"][cell].update(selected_learning_rate=rate, fit_id=s06(cell, rate),
                              record_sha256=doc["records_sha256"][s06(cell, rate)])


@pytest.mark.parametrize(("change", "match"), [
    (lambda d: _select(d, "cnxt_grid", OTHER_LR["cnxt_grid"]), "selection_sha256"),        # changed, digest stale
    (lambda d: d.update(selection_sha256=h("other digest")), "selection_sha256"),
    (lambda d: (d["cells"]["cnxt_grid"].update(fit_id=s06("cnxt_grid", OTHER_LR["cnxt_grid"])), _rehash(d)),
     "the selected fit"),                                                               # a non-selected fit named
    (lambda d: (d["cells"]["cnxt_grid"].update(record_sha256=h("x")), _rehash(d)), "the selected fit"),
    (lambda d: (d["cells"]["cnxt_grid"].update(selected_weights_sha256="not a hash"), _rehash(d)), "the selected fit"),
    (lambda d: (d["cells"]["cnxt_grid"].update(selected_learning_rate=5.0e-4), _rehash(d)), "is not in the grid"),
    (lambda d: (d["records_sha256"].pop(s06("rn50_gap", OTHER_LR["rn50_gap"])), _rehash(d)), "exactly the planned grid"),
    (lambda d: (d["cells"].pop("rn50_gap"), _rehash(d)), "cover every cell"),
    (lambda d: (d.update(schema="cxr_audit.lr_selection/0"), _rehash(d)), "schema"),
    (lambda d: (d.update(stage="S07"), _rehash(d)), "is not an S06 selection"),
    (lambda d: (d["identity"]["spec"].update(run_id="another-run"), _rehash(d)), "does not name its own run"),
    (lambda d: (d.update(run_id="../escape"), _rehash(d)), "simple identifier"),
])
def test_a_changed_or_inconsistent_selection_is_refused(tmp_path, change, match):
    doc = synthetic.selection_document(chosen())
    change(doc)
    deliver(tmp_path, doc)
    with pytest.raises(SelectionError, match=match):
        selection.selection_block(tmp_path)


@pytest.mark.parametrize(("raw", "match"), [
    (None, "is missing from the run root"),
    (b'{"schema": "cxr_audit.lr_selection/1", "schema": "cxr_audit.lr_selection/1"}', "duplicate key"),
    (b'{"selection_sha256": NaN}', "non-finite number"),
    (b"\xff\xfe", "is not UTF-8 JSON"),
])
def test_the_selection_is_read_strictly(tmp_path, raw, match):
    if raw is not None:
        deliver(tmp_path, raw=raw)
    with pytest.raises(SelectionError, match=match):
        selection.selection_block(tmp_path)


@pytest.mark.parametrize("rel", ["/S06/lr_selection.json", "../S06/lr_selection.json", "S06\\lr_selection.json",
                                 "__PIXTRA_DRIVE_ROOT_82179DA17054__/S06/lr_selection.json", "S06/./lr_selection.json", "S06//lr_selection.json"])
def test_only_a_normalised_run_root_relative_path_is_read(tmp_path, rel):
    deliver(tmp_path)
    with pytest.raises(SelectionError, match="normalised relative POSIX path"):
        selection.run_root_file(tmp_path, rel, "the S06 selection")


@pytest.mark.parametrize("linked", ["file", "folder"])
def test_a_linked_or_escaping_selection_is_refused(tmp_path, linked):
    outside = tmp_path / "outside"
    deliver(outside)
    root = tmp_path / "run"
    root.mkdir()
    if linked == "file":
        (root / "S06").mkdir()
        symlink_or_skip(outside / selection.SELECTION_PATH, root / selection.SELECTION_PATH)
    else:
        symlink_or_skip(outside / "S06", root / "S06", directory=True)
    with pytest.raises(SelectionError, match="is a link"):
        selection.selection_block(root)


# --- the slot mapping -----------------------------------------------------------------------------------------------

def _slot(slots, cell="cnxt_grid"):
    return slots[f"{cell}/s17/full"]


@pytest.mark.parametrize(("change", "match"), [
    (lambda s: s.pop("rn50_gap/s17/full"), r"missing \['rn50_gap/s17/full'\]"),                       # missing slot
    (lambda s: s.update({"rn50_gap_v3ref/s17/full": dict(_slot(s))}), r"extra \['rn50_gap_v3ref/s17/full'\]"),
    (lambda s: s.update({"cnxt_grid/s23/full": dict(_slot(s))}), r"extra \['cnxt_grid/s23/full'\]"),
    (lambda s: s.update({"cnxt_gap/s17/full": dict(_slot(s))}), "is not the S06 fit of cnxt_gap"),  # another cell's fit
    (lambda s: _slot(s).update(stage="S07"), "not stage 'S07'"),                                      # wrong stage
    (lambda s: _slot(s).update(role="full"), "with role 'full'"),                                     # wrong role
    (lambda s: _slot(s).update(learning_rate=OTHER_LR["cnxt_grid"]), "is not the S06 fit of cnxt_grid"),   # rate
    (lambda s: _slot(s).update(learning_rate=5.0e-4), "is not in the frozen grid"),
    (lambda s: _slot(s).update(learning_rate="1e-04"), "is not in the frozen grid"),
    (lambda s: _slot(s).update(fit_id=s06("cnxt_gap", LR["cnxt_grid"])), "is not the S06 fit of cnxt_grid"),  # cell
    (lambda s: _slot(s).update(fit_id="S06-cnxt_grid-s23-lr1e-04"), "is not the S06 fit of cnxt_grid"),       # seed
    (lambda s: _slot(s).update(fit_id="S07-cnxt_grid-s17", stage="S07", role="full"), "not stage 'S07'"),     # alias
    (lambda s: _slot(s).update(note="extra"), "a slot holds exactly"),
    (lambda s: _slot(s).pop("role"), "a slot holds exactly"),
    (lambda s: _slot(s).update(checkpoint_sha256="0" * 64), "a slot holds exactly"),       # half the S10 hashes
])
def test_an_incomplete_or_inconsistent_slot_mapping_is_refused(tmp_path, change, match):
    deliver(tmp_path)
    slots = json.loads(json.dumps(selection.selection_block(tmp_path)["slots"]))
    change(slots)
    with pytest.raises(SelectionError, match=match):
        selection.check_slots(slots)
    with pytest.raises(SelectionError, match="must be a mapping"):
        selection.check_slots(list(slots.items()))


@pytest.mark.parametrize("value", [None, 42, True, [{}], "fit"], ids=["none", "int", "bool", "list", "str"])
def test_a_malformed_slot_entry_is_a_typed_refusal(tmp_path, value):
    """871cce8 review, LOW L1: an entry that is not a mapping is refused with SelectionError, never a raw TypeError."""

    deliver(tmp_path)
    block = selection.selection_block(tmp_path)
    plain = json.loads(json.dumps(block["slots"]))
    hashed = json.loads(json.dumps(selection.inventory_block(block, s10_hashes(block))["slots"]))
    for slots, require_hashes in ((plain, False), (hashed, True)):     # every other slot valid for its mode
        selection.check_slots(slots, require_hashes=require_hashes)
        slots["cnxt_grid/s17/full"] = value
        with pytest.raises(SelectionError, match="cnxt_grid/s17/full: a slot holds exactly"):
            selection.check_slots(slots, require_hashes=require_hashes)


def test_the_s10_hashes_complete_exactly_the_selected_fits(tmp_path):
    deliver(tmp_path)
    block = selection.selection_block(tmp_path)
    hashes = s10_hashes(block)
    done = selection.inventory_block(block, hashes)
    assert {k: v for k, v in done.items() if k != "slots"} == {k: v for k, v in block.items() if k != "slots"}
    assert all(set(e) == set(selection.IDENTITY_FIELDS) | set(selection.CHECKPOINT_FIELDS)
               for e in done["slots"].values())
    for bad in ({k: v for k, v in hashes.items() if k != s06("rn50_gap")},
                {**hashes, s06("rn50_gap", OTHER_LR["rn50_gap"]): hashes[s06("rn50_gap")]},
                {**hashes, s06("cnxt_grid"): {"fit_record_sha256": h("a")}}):
        with pytest.raises(SelectionError, match="for exactly the selected fits"):
            selection.inventory_block(block, bad)
    with pytest.raises(SelectionError, match="lower-case SHA-256"):
        selection.inventory_block(block, {**hashes, s06("cnxt_grid"): {"fit_record_sha256": "A" * 64,
                                                                        "checkpoint_sha256": h("b")}})


# --- the Freeze 2 binding -------------------------------------------------------------------------------------------

def test_the_marker_bound_inventory_gives_the_selected_s06_slots(tmp_path):
    block = frozen_root(tmp_path)
    bound = selection.read_bound_selection(tmp_path)
    assert bound.slots == block["slots"] == selection.bound_slots(tmp_path)
    marker = read_json(tmp_path / gating.FROZEN_ENCODERS)["checkpoints"]
    for cell in CELLS:
        assert selection.resolve_fit_id(cell, 17, "full", slots=bound.slots) == s06(cell)
        assert marker[s06(cell)] == bound.slots[f"{cell}/s17/full"]["checkpoint_sha256"]
        assert f"S07-{cell}-s17" not in marker and s06(cell, OTHER_LR[cell]) not in marker
    assert marker[selection.INVENTORY] == sha256_file(tmp_path / selection.INVENTORY)
    with pytest.raises(latents.CheckpointNotFrozen, match="is not a fit id"):     # the inventory is never an encoder
        latents.require_frozen_checkpoint(tmp_path, selection.INVENTORY, marker[selection.INVENTORY])


def _edit_slot(root, block, cell="cnxt_grid", **fields):
    block["slots"][f"{cell}/s17/full"].update(fields)
    freeze(root, block)


def _append(path, data=b" "):
    path.write_bytes(path.read_bytes() + data)


def _redeliver(root, rates):
    deliver(root, synthetic.selection_document(chosen(rates)))


def _duplicate_slot(root, block):
    text = json.dumps({selection.INVENTORY_FIELD: block}, indent=1)
    key = '"cnxt_grid/s17/full": '
    entry = json.dumps(block["slots"]["cnxt_grid/s17/full"])
    freeze(root, block, raw=text.replace(key, f"{key}{entry}, {key}", 1).encode())


@pytest.mark.parametrize(("tamper", "match"), [
    # the inventory-to-marker binding
    (lambda r, b: _append(r / selection.INVENTORY), "inventory-to-marker binding is altered"),
    (lambda r, b: _append(r / selection.INVENTORY, b"\n"), "inventory-to-marker binding is altered"),
    (lambda r, b: freeze(r, b, bind_inventory=False), "binds no freeze/encoders_inventory.json"),
    (lambda r, b: (r / selection.INVENTORY).unlink(), "is missing from the run root"),
    # the selection changed after Freeze 2, or another selection, digest or run bound
    (lambda r, b: _redeliver(r, {**LR, "cnxt_grid": OTHER_LR["cnxt_grid"]}), "differ from the delivered"),
    (lambda r, b: (b.update(selection_sha256=h("digest")), freeze(r, b)), "selection_sha256 differ from the delivered"),
    (lambda r, b: (b.update(sha256=h("bytes")), freeze(r, b)), "sha256 differ from the delivered"),
    (lambda r, b: (b.update(run_id="another-run"), freeze(r, b)), "run_id differ from the delivered"),
    (lambda r, b: (b.update(path="S06/lr_selection_v2.json"), freeze(r, b)), "path differ from the delivered"),
    (lambda r, b: (b.update(extra=1), freeze(r, b)), "must hold exactly"),
    # a non-selected S06 fit
    (lambda r, b: _edit_slot(r, b, fit_id=s06("cnxt_grid", OTHER_LR["cnxt_grid"]),
                             learning_rate=OTHER_LR["cnxt_grid"]), "the S06 selection selected S06-cnxt_grid-s17-lr1e-04"),
    (lambda r, b: freeze(r, b, checkpoints={**entries_for(b), s06("cnxt_grid", OTHER_LR["cnxt_grid"]): h("w")}),
     "did not select"),
    (lambda r, b: freeze(r, b, checkpoints={**entries_for(b), "S06-cnxt_grid-s17-lr5e-04": h("w")}),
     r"did not select: \['S06-cnxt_grid-s17-lr5e-04'\]"),                               # off the grid
    (lambda r, b: freeze(r, b, checkpoints={**entries_for(b), "S06-cnxt_grid-s23-lr1e-04": h("w")}),
     r"did not select: \['S06-cnxt_grid-s23-lr1e-04'\]"),                               # another seed
    (lambda r, b: freeze(r, b, checkpoints={**entries_for(b), "S06-rn50_gap_v3ref-s17-lr1e-04": h("w")}),
     "did not select"),                                                                 # the reference cell
    (lambda r, b: freeze(r, b, checkpoints={**entries_for(b), "S07-cnxt_grid-s17": h("w")}), "no alias stands in"),
    # wrong cell, seed, rate, stage or role
    (lambda r, b: _edit_slot(r, b, fit_id=s06("cnxt_gap", LR["cnxt_grid"])), "is not the S06 fit of cnxt_grid"),
    (lambda r, b: _edit_slot(r, b, fit_id="S06-cnxt_grid-s23-lr1e-04"), "is not the S06 fit of cnxt_grid"),
    (lambda r, b: _edit_slot(r, b, learning_rate=OTHER_LR["cnxt_grid"]), "is not the S06 fit of cnxt_grid"),
    (lambda r, b: _edit_slot(r, b, stage="S07"), "not stage 'S07'"),
    (lambda r, b: _edit_slot(r, b, role="full"), "with role 'full'"),
    # duplicate or missing slot, or a slot without its S10 hashes
    (_duplicate_slot, "duplicate key"),
    (lambda r, b: (b["slots"].pop("rn50_gap/s17/full"), freeze(r, b)), r"missing \['rn50_gap/s17/full'\]"),
    (lambda r, b: (b["slots"]["cnxt_grid/s17/full"].pop("fit_record_sha256"), freeze(r, b)), "a slot holds exactly"),
    # the checkpoint hash must agree across the marker, the inventory and the selection
    (lambda r, b: freeze(r, b, checkpoints={**entries_for(b), s06("cnxt_grid"): h("other weights")}),
     "checkpoint hash of S06-cnxt_grid-s17-lr1e-04 differs"),
    (lambda r, b: _edit_slot(r, b, checkpoint_sha256=h("other weights")), "checkpoint hash of S06-cnxt_grid"),
])
def test_an_altered_freeze_2_selection_binding_is_refused(tmp_path, tamper, match):
    block = frozen_root(tmp_path)
    tamper(tmp_path, json.loads(json.dumps(block)))
    with pytest.raises(SelectionError, match=match):
        selection.read_bound_selection(tmp_path)


def _planned(bound, **change) -> dict:
    """A factorial S07/S08 record of ``cnxt_grid`` as ``bind_selection`` and ``selected_learning_rates`` plan it from
    ``bound`` (run, digest and the selected rate) on the primary ConvNeXt-T trunk, then ``change``."""

    spec = {"run_id": bound.block["run_id"], "lr_selection_sha256": bound.block["selection_sha256"],
            "learning_rate": LR["cnxt_grid"], "pretrain_seed": 17}
    record = {"run_id": bound.block["run_id"], "cell_id": "cnxt_grid", "backbone": "convnext_tiny",
              "learning_rate": LR["cnxt_grid"], "spec": spec}
    for key, value in change.items():
        (spec if key.startswith("spec_") else record)[key.removeprefix("spec_")] = value
    return record


WRONG_RATE = OTHER_LR["cnxt_grid"]


@pytest.mark.parametrize(("change", "match"), [
    ({"run_id": "another-run"}, "belongs to run 'another-run'"),
    ({"spec_run_id": "another-run"}, r"\(spec 'another-run'\), not to the S06 selection's run"),
    ({"spec_lr_selection_sha256": "0" * 64}, "binds the S06 selection '0000"),
    ({"spec_lr_selection_sha256": None}, "binds the S06 selection None"),
    ({"spec": None}, "carries no planned spec"),
    # stream 2 adapter review H1: the right digest at another rate
    ({"learning_rate": WRONG_RATE, "spec_learning_rate": WRONG_RATE},
     (f"learning rate {WRONG_RATE!r} \\(spec {WRONG_RATE!r}\\) is not the rate the S06 selection selected for "
      f"cnxt_grid \\({LR['cnxt_grid']!r}\\)")),
    ({"spec_learning_rate": WRONG_RATE}, "is not the rate the S06 selection selected for cnxt_grid"),
    ({"learning_rate": WRONG_RATE}, "is not the rate the S06 selection selected for cnxt_grid"),
    ({"learning_rate": None}, r"learning rate None \(spec "),
    ({"spec_learning_rate": "1e-04"}, "is not the rate the S06 selection selected"),
    ({"cell_id": "rn50_gap_v3ref"}, "'rn50_gap_v3ref' is not a factorial cell the S06 selection selected a rate for"),
])
def test_a_factorial_s07_s08_fit_must_be_planned_from_the_bound_selection(tmp_path, change, match):
    """Review finding 1 (torch-free part): the selection's run check compares the document with itself, so the
    loader ties each factorial S07/S08 fit to the bound selection through its run and ``lr_selection_sha256``."""

    frozen_root(tmp_path)
    bound = selection.read_bound_selection(tmp_path)
    bound.check_planned_fit("S07-cnxt_grid-s23", _planned(bound))
    with pytest.raises(SelectionError, match=match):
        bound.check_planned_fit("S07-cnxt_grid-s23", _planned(bound, **change))


def test_the_selected_rate_is_per_cell():
    """The rate compared is the one selected for the record's own cell, not any selected rate."""

    bound = selection.BoundSelection({"run_id": RUN, "selection_sha256": h("digest")},
                                     {c: {"selected_learning_rate": LR[c]} for c in CELLS})
    gap = _planned(bound, cell_id="cnxt_gap")
    with pytest.raises(SelectionError, match="is not the rate the S06 selection selected for cnxt_gap"):
        bound.check_planned_fit("S07-cnxt_gap-s23", gap)        # cnxt_grid's rate on a cnxt_gap fit
    bound.check_planned_fit("S07-cnxt_gap-s23", _planned(bound, cell_id="cnxt_gap", learning_rate=LR["cnxt_gap"],
                                                         spec_learning_rate=LR["cnxt_gap"]))


def test_the_primary_trunk_seed_comes_from_the_pretraining_configuration():
    """Stream 2 adapter review H2: the seed a factorial W2/S08 fit starts from is ``pretraining.yaml``'s primary
    run of its backbone (never a literal here); W2b's trunks (23, 42) are sensitivity runs."""

    cfg = load_v4("pretraining")
    assert selection.primary_pretrain_seed("convnext_tiny") == selection.primary_pretrain_seed("resnet50") == 17
    assert {r["seed"] for r in cfg["runs"] if r["role"] != "primary"} == {23, 42}
    two = {"runs": [*cfg["runs"], {"backbone": "resnet50", "seed": 23, "role": "primary"}]}
    for bad in (two, {"runs": [r for r in cfg["runs"] if r["backbone"] != "resnet50"]}, {},
                {"runs": [{"backbone": "resnet50", "seed": "17", "role": "primary"}]}):
        with pytest.raises(SelectionError, match="exactly one primary trunk seed for 'resnet50'"):
            selection.primary_pretrain_seed("resnet50", pretraining=bad)


@pytest.mark.parametrize(("pretrain_seed", "backbone"), [(23, "convnext_tiny"), (42, "convnext_tiny"),
                                                         (None, "convnext_tiny"), ("17", "convnext_tiny"),
                                                         (True, "convnext_tiny"), (23, "resnet50")])
def test_a_w2b_style_spec_at_another_pretraining_seed_is_refused(pretrain_seed, backbone):
    record = {"backbone": backbone, "spec": {"pretrain_seed": 17}}
    selection.check_primary_trunk("S07-cnxt_grid-s23", record)
    record["spec"]["pretrain_seed"] = pretrain_seed
    with pytest.raises(SelectionError, match=f"starts from pretraining seed {pretrain_seed!r}, not from the primary "
                                             f"{backbone} trunk \\(seed 17\\)"):
        selection.check_primary_trunk("S07-cnxt_grid-s23", record)
    with pytest.raises(SelectionError, match="carries no planned spec"):
        selection.check_primary_trunk("S07-cnxt_grid-s23", {"backbone": backbone})


@pytest.mark.parametrize("pretrain_seed", [17, 23, 0])
def test_a_reference_fit_naming_a_pretraining_seed_is_refused(pretrain_seed):
    """Review F1 (torch-free part): the ImageNet-only reference cell names no CheXpert pretraining seed."""

    record = {"backbone": "resnet50", "spec": {"pretrain_seed": None}}
    selection.check_reference_trunk("S07-rn50_gap_v3ref-s17", record)
    record["spec"]["pretrain_seed"] = pretrain_seed
    with pytest.raises(SelectionError, match=f"names pretraining seed {pretrain_seed}, but a reference cell starts "
                                             "from ImageNet weights"):
        selection.check_reference_trunk("S07-rn50_gap_v3ref-s17", record)
    with pytest.raises(SelectionError, match="carries no planned spec"):
        selection.check_reference_trunk("S07-rn50_gap_v3ref-s17", {"backbone": "resnet50"})


# --- the run root chain (Codex source review S1) ---------------------------------------------------------------------

def _rooted(root):
    root.mkdir(parents=True)
    frozen_root(root)
    return root


def test_a_regular_root_chain_is_read_and_an_alias_or_a_file_is_refused(tmp_path):
    root = _rooted(tmp_path / "real" / "run")
    assert selection.selection_block(root)["run_id"] == RUN                         # a regular chain
    assert selection.read_bound_selection(root).marker_bound
    assert selection.run_root_chain(root) == root
    with pytest.raises(SelectionError, match="is an alias"):
        selection.selection_block(tmp_path / "real" / "elsewhere" / ".." / "run")      # never normalised
    (tmp_path / "file").write_text("x", encoding="utf-8")
    with pytest.raises(SelectionError, match="does not exist or is not a directory"):
        selection.selection_block(tmp_path / "file")


@pytest.mark.parametrize("read", [selection.selection_block, selection.read_bound_selection])
def test_a_symbolic_link_as_the_run_root_is_refused(tmp_path, read):
    root = _rooted(tmp_path / "real")
    symlink_or_skip(root, tmp_path / "link", directory=True)
    with pytest.raises(SelectionError, match="link\\b.*is a symbolic link, junction or reparse point"):
        read(tmp_path / "link")


@pytest.mark.parametrize("read", [selection.selection_block, selection.read_bound_selection])
def test_a_run_root_under_a_symbolic_link_ancestor_is_refused(tmp_path, read):
    _rooted(tmp_path / "real" / "run")
    symlink_or_skip(tmp_path / "real", tmp_path / "alias", directory=True)
    with pytest.raises(SelectionError, match="alias\\b.*is a symbolic link, junction or reparse point"):
        read(tmp_path / "alias" / "run")


def test_a_run_root_under_a_directory_junction_is_refused(tmp_path):
    """A real Windows directory junction (no privilege needed); skipped where junctions do not exist."""

    winapi = pytest.importorskip("_winapi")
    if not hasattr(winapi, "CreateJunction"):
        pytest.skip("directory junctions are not available here")
    _rooted(tmp_path / "real" / "run")
    winapi.CreateJunction(str(tmp_path / "real"), str(tmp_path / "junction"))
    for read in (selection.selection_block, selection.read_bound_selection):
        with pytest.raises(SelectionError, match="is a symbolic link, junction or reparse point"):
            read(tmp_path / "junction" / "run")


@pytest.mark.parametrize("where", ["root", "ancestor"])
def test_a_simulated_reparse_point_in_the_root_chain_is_refused(tmp_path, monkeypatch, where):
    """SIMULATED Windows reparse point (no real junction or reparse tag is created): ``selection._reparse`` reports
    the root or one ancestor as a reparse point, and every read refuses before touching the selection or inventory."""

    root = _rooted(tmp_path / "real" / "run")
    flagged = root if where == "root" else tmp_path / "real"
    real_reparse = selection._reparse
    monkeypatch.setattr(selection, "_reparse", lambda path: Path(path) == flagged or real_reparse(path))
    for read in (selection.selection_block, selection.read_bound_selection):
        with pytest.raises(SelectionError, match="is a symbolic link, junction or reparse point"):
            read(root)


# --- the immutable binding (Codex source review S2) ------------------------------------------------------------------

def test_the_verified_binding_cannot_be_changed_through_the_object(tmp_path):
    frozen_root(tmp_path)
    bound = selection.read_bound_selection(tmp_path)
    other = {"fit_id": s06("cnxt_grid", OTHER_LR["cnxt_grid"]), "learning_rate": OTHER_LR["cnxt_grid"]}
    for mutate in (lambda: bound.block["slots"]["cnxt_grid/s17/full"].update(other),
                   lambda: bound.block["slots"].__setitem__("cnxt_grid/s17/full", other),
                   lambda: bound.block.__setitem__("run_id", "another-run"),
                   lambda: bound.cells["cnxt_grid"].__setitem__("selected_learning_rate", OTHER_LR["cnxt_grid"])):
        with pytest.raises((TypeError, AttributeError)):
            mutate()
    assert not hasattr(bound.slots, "selection")                               # the selection is not exposed
    assert selection.resolve_fit_id("cnxt_grid", 17, "full", slots=bound) == s06("cnxt_grid")
    tampered = json.loads(json.dumps(selection._thaw(bound.block)))
    tampered["slots"]["cnxt_grid/s17/full"].update(other)
    object.__setattr__(bound, "block", selection._frozen(tampered))                 # below the public interface
    for given in (bound, bound.slots):
        with pytest.raises(SelectionError, match="content changed after it was verified"):
            selection.resolve_slot("cnxt_grid", 17, "full", slots=given)
    with pytest.raises(SelectionError, match="content changed after it was verified"):
        bound.check_planned_fit("S07-cnxt_grid-s23", {"run_id": RUN, "spec": {}})


def test_the_callers_source_dictionaries_cannot_change_a_verified_binding(tmp_path):
    frozen_root(tmp_path)
    bound = selection.read_bound_selection(tmp_path)
    block = json.loads(json.dumps(selection._thaw(bound.block)))
    cells = json.loads(json.dumps(selection._thaw(bound.cells)))
    rebuilt = selection.BoundSelection(block, cells)                               # as the S10 writer builds one
    before = (selection._thaw(rebuilt.block), selection._thaw(rebuilt.cells))
    block["slots"]["cnxt_grid/s17/full"]["fit_id"] = s06("cnxt_grid", OTHER_LR["cnxt_grid"])
    block["run_id"] = "another-run"
    cells["cnxt_grid"]["record_sha256"] = h("other record")
    assert (selection._thaw(rebuilt.block), selection._thaw(rebuilt.cells)) == before and rebuilt == bound
    assert not rebuilt.marker_bound
    rebuilt.verify_snapshot()
    returned = bound.slots["cnxt_grid/s17/full"]                                   # a copy for the caller
    returned["fit_id"] = "S07-cnxt_grid-s17"
    assert bound.slots["cnxt_grid/s17/full"]["fit_id"] == s06("cnxt_grid")
    assert selection.resolve_fit_id("cnxt_grid", 17, "full", slots=bound) == s06("cnxt_grid")


def _replacers():
    """``dataclasses.replace`` and, where the running Python has it (3.13+), ``copy.replace``."""

    found = [dataclasses.replace]
    if hasattr(copy, "replace"):
        found.append(copy.replace)
    return found


def test_a_replaced_binding_is_never_marker_bound(tmp_path):
    """Second adversarial review M1: the marker token is no constructor field, so ``dataclasses.replace`` /
    ``copy.replace`` build an unbound object (unchanged or changed content alike), which never resolves a slot, and a
    changed run is refused by ``check_fit``; a forged token on content :func:`read_bound_selection` never produced is
    still unbound (the digest registry)."""

    frozen_root(tmp_path)
    bound = selection.read_bound_selection(tmp_path)
    other = {"fit_id": s06("cnxt_grid", OTHER_LR["cnxt_grid"]), "learning_rate": OTHER_LR["cnxt_grid"]}
    moved = json.loads(json.dumps(selection._thaw(bound.block)))
    moved["slots"]["cnxt_grid/s17/full"].update(other)
    evil = {**selection._thaw(bound.block), "run_id": "evil"}
    for replace in _replacers():
        for block in (selection._thaw(bound.block), moved, evil):
            forged = replace(bound, block=block)
            assert not forged.marker_bound and bound.marker_bound
            for given in (forged, forged.slots):
                with pytest.raises(SelectionError, match="was not read through the Freeze 2 marker"):
                    selection.resolve_slot("cnxt_grid", 17, "full", slots=given)
        with pytest.raises(SelectionError, match="not to the S06 selection's run 'evil'"):
            replace(bound, block=evil).check_fit("cnxt_grid", 17, {"run_id": RUN}, h("w"), h("r"))
    forged = dataclasses.replace(bound, block=moved)
    object.__setattr__(forged, "_bound", selection._MARKER_BOUND)               # a forged token, below the interface
    assert not forged.marker_bound                                               # its digest was never produced
    with pytest.raises(SelectionError, match="was not read through the Freeze 2 marker"):
        selection.resolve_slot("cnxt_grid", 17, "full", slots=forged)
    with pytest.raises(TypeError):
        selection.BoundSelection(selection._thaw(bound.block), selection._thaw(bound.cells), selection._MARKER_BOUND)


def test_bound_slots_cannot_be_pointed_at_another_selection(tmp_path):
    """Review L4: a ``BoundSlots`` view is read-only; one re-pointed below the interface at an unbound selection
    refuses."""

    frozen_root(tmp_path)
    bound = selection.read_bound_selection(tmp_path)
    slots, forged = bound.slots, dataclasses.replace(bound)
    with pytest.raises(SelectionError, match="BoundSlots are read-only"):
        slots._selection = forged
    with pytest.raises(SelectionError, match="BoundSlots are read-only"):
        del slots._selection
    with pytest.raises(SelectionError, match="BoundSlots are read-only"):
        slots.extra = 1
    assert selection.resolve_fit_id("cnxt_grid", 17, "full", slots=slots) == s06("cnxt_grid")
    object.__setattr__(slots, "_selection", forged)                              # below the public interface
    with pytest.raises(SelectionError, match="was not read through the Freeze 2 marker"):
        selection.resolve_slot("cnxt_grid", 17, "full", slots=slots)


def test_a_bound_selection_is_neither_copied_nor_serialized(tmp_path):
    """Review L2: ``copy``/``deepcopy`` return the object itself (still marker-bound), and pickling refuses with a
    typed error."""

    frozen_root(tmp_path)
    bound = selection.read_bound_selection(tmp_path)
    assert copy.copy(bound) is bound and copy.deepcopy(bound) is bound
    assert copy.deepcopy({"bound": bound})["bound"] is bound and bound.marker_bound
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        with pytest.raises(SelectionError, match="a bound selection is not serializable"):
            pickle.dumps(bound, protocol=protocol)


@pytest.mark.skipif(os.name != "nt", reason="UNC and device paths are Windows paths")
@pytest.mark.parametrize("given", [r"\\localhost\C$\Windows", r"\\?\C:\Windows", r"\\.\C:\Windows",
                                   "//localhost/C$/Windows"])
def test_a_unc_or_device_run_root_is_refused_before_it_is_touched(given, monkeypatch):
    """Review m4: a UNC (``\\\\server\\share``) or device-path (``\\\\?\\``, ``\\\\.\\``) run root
    refuses before any file-system call."""

    monkeypatch.setattr(selection, "_reparse", lambda path: pytest.fail(f"{path} was touched"))
    with pytest.raises(SelectionError, match="is a UNC or device path"):
        selection.run_root_chain(given)
    with pytest.raises(SelectionError, match="is a UNC or device path"):
        selection.read_bound_selection(given)


def test_the_marker_itself_must_validate_and_link(tmp_path):
    frozen_root(tmp_path)
    _append(tmp_path / gating.PROTOCOL_TAG, b"\n")
    with pytest.raises(gating.MarkerInvalid, match="parent hash"):
        selection.read_bound_selection(tmp_path)
    (tmp_path / gating.FROZEN_ENCODERS).unlink()
    with pytest.raises(gating.MarkerMissing):
        selection.read_bound_selection(tmp_path)


def test_a_linked_inventory_is_refused(tmp_path):
    frozen_root(tmp_path)
    inventory = tmp_path / selection.INVENTORY
    copy = tmp_path / "elsewhere.json"
    shutil.copyfile(inventory, copy)
    inventory.unlink()
    symlink_or_skip(copy, inventory)
    with pytest.raises(SelectionError, match="is a link"):
        selection.read_bound_selection(tmp_path)


# --- the checkpoint loader on the synthetic run root (torch) ---------------------------------------------------------

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("seed17") / "run"
    synthetic.build_synthetic_run(root, cells=["cnxt_grid"], seeds=[17], seed=11)
    yield root
    shutil.rmtree(root.parent)  # about 0.6 GB of synthetic checkpoints on the container's tmpfs /tmp, which counts
    #                             toward its memory limit; pytest would keep it until the session ends (b418fb6 full: OOM)


def _load(root, fit="full"):
    from cxr_audit.stageio import inputs

    return inputs.load_checkpoint(Layout(root), "cnxt_grid", 17, fit, heads=HEADS, synthetic_allowed=True)


def test_the_fixture_freezes_the_selected_s06_fits_and_no_s07_seed17_fit(built, monkeypatch):
    marker = read_json(built / gating.FROZEN_ENCODERS)["checkpoints"]
    bound = selection.read_bound_selection(built)
    for cell in CELLS:
        record = read_json(built / "checkpoints" / s06(cell) / "fit_record.json")
        assert (record["stage"], record["role"], record["learning_rate"], record["fold"]) == ("S06", "lr_select",
                                                                                              LR[cell], None)
        assert record["spec"]["learning_rate"] == LR[cell] and record["fit_id"] == s06(cell)
        assert not (built / "checkpoints" / f"S07-{cell}-s17").exists() and f"S07-{cell}-s17" not in marker
        assert s06(cell, OTHER_LR[cell]) not in marker
    assert sorted(marker) == sorted([*(s06(c) for c in CELLS), *(f"S08-cnxt_grid-s17-f{k}" for k in range(5)),
                                     selection.INVENTORY])
    fit = _load(built)
    assert fit.fit_id == s06("cnxt_grid") and fit.sha256 == marker[fit.fit_id]
    assert fit.record_sha256 == bound.slots["cnxt_grid/s17/full"]["fit_record_sha256"]
    assert _load(built, "fold2").fit_id == "S08-cnxt_grid-s17-f2"                     # folds unchanged
    monkeypatch.setenv(synthetic.ENV, "1")
    assert synthetic.allow_synthetic(Layout(built)) is True


def _edit_record(root, change, *, rebind_spec=True, fid=None):
    path = root / "checkpoints" / (fid or s06("cnxt_grid")) / "fit_record.json"
    record = read_json(path)
    change(record)
    if rebind_spec:
        record["inputs"]["spec"] = sha256_json(record["spec"])
    write_json(path, record)


def _point_slot_at_a_non_selected_fit(root):
    """A real non-selected S06 fit folder, and an inventory and marker rebound to it."""

    import torch

    torch.manual_seed(0)
    state = synthetic.tiny_cell("cnxt_grid", len(HEADS)).state_dict()
    rate = OTHER_LR["cnxt_grid"]
    digest = synthetic.write_fit(Layout(root), "cnxt_grid", 17, "full", HEADS, state, learning_rate=rate)
    fid = s06("cnxt_grid", rate)
    inventory = read_json(root / selection.INVENTORY)
    inventory[selection.INVENTORY_FIELD]["slots"]["cnxt_grid/s17/full"].update(
        fit_id=fid, learning_rate=rate, checkpoint_sha256=digest,
        fit_record_sha256=sha256_file(root / "checkpoints" / fid / "fit_record.json"))
    write_json(root / selection.INVENTORY, inventory)
    marker = read_json(root / gating.FROZEN_ENCODERS)["checkpoints"]
    marker[fid] = digest
    marker[selection.INVENTORY] = sha256_file(root / selection.INVENTORY)
    (root / gating.FROZEN_ENCODERS).unlink()
    gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints=marker))


def _reformat_record(root):
    path = root / "checkpoints" / s06("cnxt_grid") / "fit_record.json"
    path.write_text(json.dumps(read_json(path), sort_keys=True) + "\n", encoding="utf-8")   # same record, other bytes


@pytest.fixture(scope="module")
def pre_s10(tmp_path_factory):
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("pre_s10") / "run"
    summary = synthetic.build_synthetic_run(root, cells=["cnxt_grid"], seeds=[17], seed=11, freeze2=False)
    assert summary["freeze2"] == synthetic.FREEZE2_DEFERRED
    yield root
    shutil.rmtree(root.parent)  # released at module end, as in ``built``


def _s10_freeze(root, *, weights=None, drop=None, synthetic_inventory=True):
    """Freeze 2 in the shape the S10 writer gives it (``stageio.checkpoints.freeze_encoders``): the inventory (schema,
    marker, mode and the ``selection`` field of ``selection.inventory_block``), then the marker freezing every fit at
    its weights digest and binding the inventory under its path. Generated stand-in, not the S10 writer itself."""

    layout = Layout(root)
    fits = {}
    for path in sorted((root / "checkpoints").glob("*/fit_record.json")):
        record = read_json(path)
        fits[record["fit_id"]] = record["outputs"]["selected_weights"]
    plain = selection.selection_block(root)
    block = selection.inventory_block(plain, {e["fit_id"]: {
        "fit_record_sha256": sha256_file(layout.fit_dir(e["fit_id"]) / "fit_record.json"),
        "checkpoint_sha256": fits[e["fit_id"]]} for e in plain["slots"].values()})
    write_json(root / selection.INVENTORY, {"schema": "cxr_audit.encoders_inventory/1",
                                            "marker": gating.FROZEN_ENCODERS, "synthetic": synthetic_inventory,
                                            selection.INVENTORY_FIELD: block})
    checkpoints = {**fits, **(weights or {})}
    checkpoints.pop(drop, None)
    checkpoints[selection.INVENTORY] = sha256_file(root / selection.INVENTORY)
    gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints=checkpoints))


def test_a_pre_s10_fixture_is_verified_before_freeze_2_and_after_the_s10_writer(pre_s10, tmp_path, monkeypatch):
    assert synthetic.FREEZE2_INVENTORY == selection.INVENTORY
    root = tmp_path / "run"
    shutil.copytree(pre_s10, root)
    layout = Layout(root)
    assert not (root / gating.FROZEN_ENCODERS).exists() and not (root / selection.INVENTORY).exists()
    assert (root / selection.SELECTION_PATH).is_file()                                 # S06 precedes S10
    synthetic.verify_marker(layout, before_freeze2=True)
    monkeypatch.setenv(synthetic.ENV, "1")
    assert synthetic.allow_synthetic(layout, before_freeze2=True) is True
    with pytest.raises(ContractError, match="before_freeze2=True"):
        synthetic.allow_synthetic(layout)                                             # S11 waits for Freeze 2
    _s10_freeze(root)
    assert synthetic.allow_synthetic(layout) is True                                  # S11 after the S10 writer
    assert selection.resolve_fit_id("cnxt_grid", 17, "full", slots=selection.bound_slots(root)) == s06("cnxt_grid")
    assert _load(root).fit_id == s06("cnxt_grid")
    with pytest.raises(ContractError, match="already exist"):
        synthetic.verify_marker(layout, before_freeze2=True)


@pytest.mark.parametrize(("change", "match"), [
    ({"weights": {s06("cnxt_grid"): h("other weights")}}, "freeze exactly the fixture's fits"),
    ({"drop": "S08-cnxt_grid-s17-f2"}, "freeze exactly the fixture's fits"),
    ({"weights": {"S07-cnxt_grid-s17": h("alias")}}, "freeze exactly the fixture's fits"),
    ({"synthetic_inventory": False}, "is not the inventory of a synthetic Freeze 2"),
])
def test_an_s10_marker_that_is_not_the_fixtures_freeze_is_refused(pre_s10, tmp_path, change, match):
    root = tmp_path / "run"
    shutil.copytree(pre_s10, root)
    _s10_freeze(root, **change)
    with pytest.raises(ContractError, match=match):
        synthetic.verify_marker(Layout(root))


def test_an_altered_s10_inventory_or_a_fixture_freeze_verified_as_pre_s10_is_refused(pre_s10, built, tmp_path):
    root = tmp_path / "run"
    shutil.copytree(pre_s10, root)
    _s10_freeze(root)
    _append(root / selection.INVENTORY)
    with pytest.raises(ContractError, match="does not bind the unchanged"):
        synthetic.verify_marker(Layout(root))
    synthetic.verify_marker(Layout(built))                                         # the fixture wrote Freeze 2
    with pytest.raises(ContractError, match="cannot be verified as a pre-S10 run root"):
        synthetic.verify_marker(Layout(built), before_freeze2=True)


@pytest.mark.parametrize(("tamper", "match"), [
    (lambda r: _edit_record(r, lambda d: d.update(stage="S07")), "differ from the requested fit"),
    (lambda r: _edit_record(r, lambda d: d.update(role="full")), "differ from the requested fit"),
    (lambda r: _edit_record(r, lambda d: d.update(learning_rate=OTHER_LR["cnxt_grid"])), "differ from the requested fit"),
    (lambda r: _edit_record(r, lambda d: d.update(seed=23)), "differ from the requested fit"),
    (lambda r: _edit_record(r, lambda d: d.update(cell_id="cnxt_gap")), "differ from the requested fit"),
    (lambda r: _edit_record(r, lambda d: d["spec"].update(learning_rate=OTHER_LR["cnxt_grid"])),
     "planned for another fit"),
    (lambda r: _edit_record(r, lambda d: d["spec"].update(role="full")), "planned for another fit"),
    (lambda r: _edit_record(r, lambda d: d["spec"].update(stage="S07")), "planned for another fit"),
    (lambda r: _edit_record(r, lambda d: d.update(run_id="another-wave")), "not to the S06 selection's run"),
    (lambda r: _edit_record(r, lambda d: d["timings"].update(note="edited")),
     "is not the record the S06 selection consumed"),
    (_reformat_record, "differs from the fit_record_sha256 the Freeze 2 inventory binds"),
    (_point_slot_at_a_non_selected_fit, "the S06 selection selected S06-cnxt_grid-s17-lr1e-04"),
    (lambda r: _append(r / selection.INVENTORY), "inventory-to-marker binding is altered"),
    (lambda r: (r / selection.SELECTION_PATH).unlink(), "is missing from the run root"),
])
def test_the_loader_takes_only_the_bound_selected_s06_fit(built, tmp_path, tamper, match):
    root = tmp_path / "run"
    shutil.copytree(built, root)
    tamper(root)
    with pytest.raises(ContractError, match=match):
        _load(root)


def _bind_another_runs_selection(root):
    """A self-consistent selection of another run (same selected fits and hashes, another ``run_id``), delivered and
    bound by a rebuilt inventory and marker: the selection's own run check passes, so only the fit binding refuses."""

    doc = read_json(root / selection.SELECTION_PATH)
    write_json(root / selection.SELECTION_PATH, synthetic.selection_document({c: {
        "learning_rate": e["selected_learning_rate"], "record_sha256": e["record_sha256"],
        "selected_epoch": e["selected_epoch"], "selected_weights_sha256": e["selected_weights_sha256"]}
        for c, e in doc["cells"].items()}, run_id="another-run"))
    (root / gating.FROZEN_ENCODERS).unlink()
    _s10_freeze(root)


def _rate(d, rate):
    d["learning_rate"] = rate
    d["spec"]["learning_rate"] = rate


@pytest.mark.parametrize(("tamper", "match"), [
    (lambda r: _edit_record(r, lambda d: _rate(d, OTHER_LR["cnxt_grid"]), fid=FOLD2),
     "is not the rate the S06 selection selected for cnxt_grid"),                      # H1: right digest, wrong rate
    (lambda r: _edit_record(r, lambda d: (_rate(d, LR["cnxt_grid"]), d["spec"].update(pretrain_seed=23)), fid=FOLD2),
     "starts from pretraining seed 23, not from the primary convnext_tiny trunk"),     # H2: a W2b-style spec
    (lambda r: _edit_record(r, lambda d: d["spec"].update(lr_selection_sha256="0" * 64), fid=FOLD2),
     "binds the S06 selection '0000"),
    (lambda r: _edit_record(r, lambda d: d["spec"].update(lr_selection_sha256=None), fid=FOLD2),
     "binds the S06 selection None"),
    (lambda r: _edit_record(r, lambda d: (d.update(run_id="another-wave"), d["spec"].update(run_id="another-wave")),
                            fid=FOLD2), "belongs to run 'another-wave'"),
    (_bind_another_runs_selection, "belongs to run 'synthetic-wave'.*not to the S06 selection's run 'another-run'"),
])
def test_the_loader_takes_only_s07_s08_fits_planned_from_the_bound_selection(built, tmp_path, tamper, match):
    """Review finding 1: a factorial S08 fit is read only beside the bound selection it was planned from."""

    root = tmp_path / "run"
    shutil.copytree(built, root)
    spec = read_json(root / "checkpoints" / FOLD2 / "fit_record.json")["spec"]
    assert spec["lr_selection_sha256"] == selection.read_bound_selection(root).block["selection_sha256"]
    tamper(root)
    with pytest.raises(ContractError, match=match):
        _load(root, "fold2")


def test_another_runs_bound_selection_lends_no_selected_fit(built, tmp_path):
    root = tmp_path / "run"
    shutil.copytree(built, root)
    _bind_another_runs_selection(root)
    assert selection.read_bound_selection(root).block["run_id"] == "another-run"
    with pytest.raises(ContractError, match="not to the S06 selection's run 'another-run'"):
        _load(root)


def test_the_loader_refuses_a_reference_fit_naming_a_pretraining_seed(built, tmp_path):
    """Review F1 at S11: the reference cell is read without a selection, and its spec names no pretraining seed."""

    import torch

    from cxr_audit.stageio import inputs

    root = tmp_path / "run"
    shutil.copytree(built, root)
    torch.manual_seed(0)
    fid = "S07-rn50_gap_v3ref-s17"
    synthetic.write_fit(Layout(root), "rn50_gap_v3ref", 17, "full", HEADS,
                        synthetic.tiny_cell("rn50_gap_v3ref", len(HEADS)).state_dict())

    def load():
        return inputs.load_checkpoint(Layout(root), "rn50_gap_v3ref", 17, "full", heads=HEADS, synthetic_allowed=True)

    assert load().fit_id == fid
    _edit_record(root, lambda d: d["spec"].update(pretrain_seed=17), fid=fid)
    with pytest.raises(ContractError, match="names pretraining seed 17, but a reference cell starts from ImageNet"):
        load()
