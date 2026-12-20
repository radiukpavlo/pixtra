"""Partition-access gate and the hash-linked freeze markers (ADR-0004 decisions 14 and 18-19; annex)."""
from __future__ import annotations

import json

import pytest
from conftest import require_module

gating = require_module("cxr_audit.provenance.gating")
freeze = require_module("cxr_audit.stageio.freeze")
H = "b" * 64


def protocol_tag():
    return gating.ProtocolTagMarker(tag="protocol-v4.0.0", tag_commit="c" * 40, osf_registration_id="osf-abc12")


def write_chain(root, upto):
    markers = [protocol_tag(), gating.FrozenEncodersMarker(checkpoints={"S06-cnxt_grid-s17-lr1e-04": H}),
               gating.FrozenRulesMarker(transitions={"T_cnxt_grid_s17": H}, cut_points={"cnxt_grid": H},
                                        rulebooks={"cnxt_grid/Y_pcgr_core": H}, tier_criteria_sha256=H),
               gating.FrozenBundleMarker(thresholds={"cnxt_grid": H}, certification={"cnxt_grid/Y_pcgr_core": H})]
    for marker in markers[:upto]:
        gating.write_marker(root, marker)


def test_train_is_always_open(tmp_path):
    assert gating.require_partition_access("train", tmp_path) == ()
    assert gating.require_partition_access("train", tmp_path, purpose="latents") == ()


def test_validation_select_needs_the_protocol_tag(tmp_path):
    with pytest.raises(gating.MarkerMissing):
        gating.require_partition_access("validation_select", tmp_path)
    write_chain(tmp_path, 1)
    assert gating.require_partition_access("validation_select", tmp_path) == (gating.PROTOCOL_TAG,)
    with pytest.raises(gating.MarkerMissing):     # pooled certification waits for the rules freeze
        gating.require_partition_access("validation_select", tmp_path, purpose="certification")


def test_validation_gate_needs_frozen_rules(tmp_path):
    write_chain(tmp_path, 2)
    with pytest.raises(gating.MarkerMissing):
        gating.require_partition_access("validation_gate", tmp_path)
    assert gating.require_partition_access("validation_gate", tmp_path, purpose="latents")[-1] == gating.FROZEN_ENCODERS
    write_chain_rest = gating.FrozenRulesMarker(transitions={"T": H}, cut_points={"c": H}, rulebooks={"r": H},
                                                tier_criteria_sha256=H)
    gating.write_marker(tmp_path, write_chain_rest)
    assert gating.require_partition_access("validation_gate", tmp_path)[-1] == gating.FROZEN_RULES
    assert gating.require_partition_access("validation_select", tmp_path, purpose="certification")[-1] == gating.FROZEN_RULES


@pytest.mark.parametrize("partition", ["test", "external_rsna", "external_mimic", "mimic_mscxr_selected_positive"])
def test_sealed_partitions_need_the_bundle_freeze(tmp_path, partition):
    write_chain(tmp_path, 3)
    with pytest.raises(gating.MarkerMissing):
        gating.require_partition_access(partition, tmp_path)
    assert gating.require_partition_access(partition, tmp_path, purpose="latents")[-1] == gating.FROZEN_ENCODERS
    with pytest.raises(gating.PartitionAccessError):
        gating.require_partition_access(partition, tmp_path, purpose="certification")
    write_chain_bundle = gating.FrozenBundleMarker(thresholds={"x": H}, certification={"y": H})
    gating.write_marker(tmp_path, write_chain_bundle)
    assert gating.require_partition_access(partition, tmp_path) == gating.MARKER_CHAIN


def test_latents_of_sealed_rows_need_the_encoder_freeze(tmp_path):
    with pytest.raises(gating.MarkerMissing):
        gating.require_partition_access("test", tmp_path, purpose="latents")
    write_chain(tmp_path, 1)
    with pytest.raises(gating.MarkerMissing):
        gating.require_partition_access("external_rsna", tmp_path, purpose="latents")


def test_markers_are_immutable_and_chained(tmp_path):
    with pytest.raises(gating.MarkerMissing):     # no predecessor
        gating.write_marker(tmp_path, gating.FrozenEncodersMarker(checkpoints={"f": H}))
    write_chain(tmp_path, 2)
    with pytest.raises(FileExistsError):
        gating.write_marker(tmp_path, protocol_tag())
    record = json.loads((tmp_path / gating.FROZEN_ENCODERS).read_text(encoding="utf-8"))
    assert record["marker"] == gating.FROZEN_ENCODERS and len(record["parent_sha256"]) == 64
    # editing the predecessor breaks the chain
    tag = json.loads((tmp_path / gating.PROTOCOL_TAG).read_text(encoding="utf-8"))
    tag["osf_registration_id"] = "osf-other"
    (tmp_path / gating.PROTOCOL_TAG).write_text(json.dumps(tag), encoding="utf-8")
    with pytest.raises(gating.MarkerInvalid):
        gating.require_partition_access("test", tmp_path, purpose="latents")


def test_malformed_markers_are_refused(tmp_path):
    with pytest.raises(gating.MarkerInvalid):
        gating.write_marker(tmp_path, gating.ProtocolTagMarker(tag="protocol-v3.0.0", tag_commit="c" * 40,
                                                               osf_registration_id="x"))
    with pytest.raises(gating.MarkerInvalid):
        gating.write_marker(tmp_path, gating.ProtocolTagMarker(tag="protocol-v4.0.0", tag_commit="short",
                                                               osf_registration_id="x"))
    (tmp_path / gating.PROTOCOL_TAG).write_text("{not json", encoding="utf-8")
    with pytest.raises(gating.MarkerInvalid):
        gating.require_partition_access("validation_select", tmp_path)


def test_unknown_partition_or_purpose_is_refused(tmp_path):
    with pytest.raises(ValueError):
        gating.require_partition_access("validation", tmp_path)
    with pytest.raises(ValueError):
        gating.require_partition_access("train", tmp_path, purpose="peek")


def _nonrule_record(root):
    """The chain fields of a NONRULE_PREFREEZE.json record (its content is the reader's, tests/test_nonrule_prefreeze.py)."""

    from cxr_audit.provenance.hashing import sha256_file

    return {"marker": freeze.NONRULE_PREFREEZE, "schema_version": freeze.NONRULE_SCHEMA_VERSION,
            "created_utc": "2026-11-12T00:00:00Z", "parent_sha256": sha256_file(root / gating.FROZEN_ENCODERS)}


def _outcome_ii_bundle(root, parent):
    """An outcome-(ii) FROZEN.json in O8's shape (INC-2 FIX13; ``freeze.NonruleBundleMarker``): no certification,
    ``other`` binding the bundle inventory, which records outcome (ii), the parent, the deferred comparator closure and
    the record's scope (this chain-only record has none, so no unit's ``thresholds.json`` is listed absent)."""

    from cxr_audit.provenance.hashing import sha256_file

    inventory = root / freeze.BUNDLE_INVENTORY
    inventory.parent.mkdir(parents=True, exist_ok=True)
    inventory.write_text(json.dumps({"outcome": "ii", "record_sha256": parent, "scope": {}, "thresholds_absent": [],
                                     "comparator_items": freeze.COMPARATOR_DEFERRED}), encoding="utf-8")
    bundle = gating.FrozenBundleMarker(thresholds={"x": H}, certification={"y": H}, parent_sha256=parent).to_dict()
    bundle.update(certification={}, other={freeze.BUNDLE_INVENTORY: sha256_file(inventory)})
    (root / gating.FROZEN).write_text(json.dumps(bundle), encoding="utf-8")


def test_outcome_ii_chain_puts_the_nonrule_record_between_freeze_2_and_the_bundle(tmp_path):
    """O1: PROTOCOL_TAG -> FROZEN_ENCODERS -> NONRULE_PREFREEZE -> FROZEN, read by stageio.freeze, while gating.py's
    own chain (FROZEN_RULES as FROZEN's parent) is unchanged."""

    from cxr_audit.provenance.hashing import sha256_file

    with pytest.raises(gating.MarkerMissing):                  # no Freeze 2 yet
        freeze.write_nonrule_marker(tmp_path, {"marker": freeze.NONRULE_PREFREEZE})
    write_chain(tmp_path, 2)
    record = _nonrule_record(tmp_path)
    with pytest.raises(gating.MarkerInvalid):                  # a parent other than FROZEN_ENCODERS.json
        freeze.write_nonrule_marker(tmp_path, {**record, "parent_sha256": "0" * 64})
    freeze.write_nonrule_marker(tmp_path, record)
    with pytest.raises(FileExistsError):
        freeze.write_nonrule_marker(tmp_path, record)
    assert freeze.run_outcome(tmp_path) == "ii"
    assert freeze.read_chain_marker(tmp_path, freeze.NONRULE_PREFREEZE).parent_sha256 == record["parent_sha256"]
    _outcome_ii_bundle(tmp_path, sha256_file(tmp_path / freeze.NONRULE_PREFREEZE))
    assert freeze.read_chain_marker(tmp_path, gating.FROZEN).thresholds == {"x": H}
    # gating.py's own chain is unchanged: it never reads an outcome-(ii) bundle. INC-2 FIX13: its validate, which runs
    # before the FROZEN_RULES parent lookup, refuses O8's empty certification
    with pytest.raises(gating.MarkerInvalid, match="certification must be a non-empty mapping"):
        gating.read_marker(tmp_path, gating.FROZEN)
    assert freeze.read_chain_marker(tmp_path, gating.FROZEN_ENCODERS) == gating.read_marker(tmp_path,
                                                                                          gating.FROZEN_ENCODERS)
    _outcome_ii_bundle(tmp_path, H)
    with pytest.raises(gating.MarkerInvalid):                  # a bundle not parented by the record
        freeze.read_chain_marker(tmp_path, gating.FROZEN)
    encoders = json.loads((tmp_path / gating.FROZEN_ENCODERS).read_text(encoding="utf-8"))
    encoders["checkpoints"]["S07-cnxt_grid-s17"] = H
    (tmp_path / gating.FROZEN_ENCODERS).write_text(json.dumps(encoders), encoding="utf-8")
    with pytest.raises(gating.MarkerInvalid):                  # editing Freeze 2 breaks the record's link
        freeze.read_chain_marker(tmp_path, freeze.NONRULE_PREFREEZE)


def test_a_run_root_never_holds_both_the_rule_freeze_and_the_nonrule_record(tmp_path):
    write_chain(tmp_path, 3)
    with pytest.raises(gating.MarkerInvalid):                  # R5 at the write
        freeze.write_nonrule_marker(tmp_path, _nonrule_record(tmp_path))
    assert freeze.run_outcome(tmp_path) == "i"
    (tmp_path / freeze.NONRULE_PREFREEZE).write_text(json.dumps(_nonrule_record(tmp_path)), encoding="utf-8")
    with pytest.raises(gating.MarkerInvalid):
        freeze.run_outcome(tmp_path)
    with pytest.raises(gating.MarkerInvalid):
        freeze.read_chain_marker(tmp_path, freeze.NONRULE_PREFREEZE)


def test_the_etm_geometry_purpose_follows_the_outcome(tmp_path):
    """O1: the validation_select reference-geometry read needs the record under outcome (ii) and FROZEN_RULES.json
    otherwise (S15's certification purpose at main); every other purpose is gating's unchanged."""

    purpose = freeze.ETM_GEOMETRY
    write_chain(tmp_path, 2)
    with pytest.raises(gating.MarkerMissing):
        freeze.require_outcome_partition_access("validation_select", tmp_path, purpose)
    with pytest.raises(gating.PartitionAccessError):
        freeze.require_outcome_partition_access("validation_gate", tmp_path, purpose)
    assert freeze.require_outcome_partition_access("validation_gate", tmp_path, "latents") == \
        gating.require_partition_access("validation_gate", tmp_path, "latents")
    freeze.write_nonrule_marker(tmp_path, _nonrule_record(tmp_path))
    assert freeze.require_outcome_partition_access("validation_select", tmp_path, purpose) == (
        gating.PROTOCOL_TAG, gating.FROZEN_ENCODERS, freeze.NONRULE_PREFREEZE)
    with pytest.raises(gating.MarkerMissing):                  # gating's certification purpose still needs the rules
        gating.require_partition_access("validation_select", tmp_path, "certification")
    other = tmp_path / "outcome_i"
    other.mkdir()
    write_chain(other, 3)
    assert freeze.require_outcome_partition_access("validation_select", other, purpose) == gating.MARKER_CHAIN[:3]


def test_external_extraction_refuses_before_the_encoder_freeze(tmp_path):
    latents = require_module("cxr_audit.extract.latents")
    with pytest.raises(latents.FrozenFlagMissing):
        latents.extract_external(cohort="rsna", checkpoint_dir=tmp_path)
