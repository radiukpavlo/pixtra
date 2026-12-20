"""D38 antecedent exclusions of every frozen D14 head (``stageio.fitting.head_exclusions``; Codex reviews of c37f994,
finding 3, and 435d1c6, finding 3): an auxiliary head excludes its own assertion(s), the location features of its
finding and, for a device or tube category, ``support_devices_any``; an unmapped auxiliary head is refused, and so is a
mapping that differs from the registry mapping of the category's source finding labels. The heads document is a
complete ``cxr_audit.heads_frozen/1`` document (Codex review of e766f86, finding 1), and the category-to-label
relationship and the symbolic location dependencies follow request 1521. Synthetic head definitions only."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.stageio import fitting
from cxr_audit.stageio.contract import (
    HEADS_SCHEMA,
    REGISTRY_HASH_ENCODING,
    ContractError,
    head_selection_policy,
    load_registry,
)
from cxr_audit.stageio.layout import Layout
from cxr_audit.stageio.synthetic import CATEGORY_LABELS_KEY, HEADS_KEY, MARKER

CORE = {"id": "Y_pcgr_core", "kind": "core", "source_category": None, "reference_feature": "opacity_core",
        "positive_train_studies": 150}
EFFUSION = {"id": "Y_aux_effusion", "kind": "auxiliary", "source_category": "pleural effusion",
            "positive_train_studies": 120,
            "antecedent_exclusions": {"assertions": ["pleural_effusion"], "location_features": []}}
DEVICE = {"id": "Y_aux_electrical_device", "kind": "auxiliary", "source_category": "pacemaker",
          "positive_train_studies": 110,
          "antecedent_exclusions": {"assertions": ["device_electrical"], "location_features": []}}
ELIGIBLE = ["pleural_effusion", "box_union_fraction", "device_electrical", "support_devices_any", "opacity_core"]
DROP = object()


def s01_bindings():
    """The fields a ``heads_frozen/1`` document repeats from its S01 manifest (policy, its hash, the registry)."""

    policy = head_selection_policy()
    return {"head_selection_policy": policy, "head_selection_policy_sha256": sha256_json(policy),
            "registry_sha256": load_registry().sha256, "registry_hash_encoding": REGISTRY_HASH_ENCODING}


def frozen_doc(root, heads, **overrides):
    """A complete ``cxr_audit.heads_frozen/1`` document bound to a synthetic S01 manifest under ``root``; an override
    of :data:`DROP` removes that field."""

    s01 = Layout(root).contract("padchest_gr", "manifest")
    s01.parent.mkdir(parents=True, exist_ok=True)
    if not s01.exists():
        s01.write_text('{"synthetic": "S01 manifest stand-in"}', encoding="utf-8")
    doc = {"schema": HEADS_SCHEMA, "heads_status": "FROZEN", "source_s01_manifest_sha256": sha256_file(s01),
           **s01_bindings(), "head_order": [h["id"] for h in heads], "head_definitions": json.loads(json.dumps(heads))}
    return {k: v for k, v in {**doc, **overrides}.items() if v is not DROP}


def labels_of(heads):
    """The fixture's category-to-finding-label relationship: each auxiliary category labels its own findings."""

    return {h["source_category"]: [h["source_category"]] for h in heads
            if h.get("kind") == "auxiliary" and isinstance(h.get("source_category"), str) and h["source_category"]}


@pytest.fixture()
def run(tmp_path, monkeypatch):
    def make(*heads, candidate=None, labels=None, s01=None, edit=None, **overrides):
        doc = frozen_doc(tmp_path, heads, **overrides)
        if edit is not None:
            edit(doc)
        marker = {"synthetic": True, HEADS_KEY: doc, CATEGORY_LABELS_KEY: labels_of(heads) if labels is None else labels}
        (tmp_path / MARKER).write_text(json.dumps(marker), encoding="utf-8")
        monkeypatch.setattr(fitting, "manifest_heads", lambda ctx: [h["id"] for h in heads])
        man = {"head_order": [h["id"] for h in heads], **s01_bindings(), **(s01 or {})}
        if candidate is not None:
            man["head_definitions"] = candidate
        monkeypatch.setattr(fitting, "read_manifest", lambda *a, **k: man)
        return SimpleNamespace(root=tmp_path, layout=Layout(tmp_path), synthetic=True, registry=load_registry())
    return make


def names(feats):
    return [f.name for f in feats]


def test_an_effusion_head_never_uses_its_own_assertion(run):
    ctx = run(CORE, EFFUSION)
    excluded, audit = fitting.head_exclusions(ctx, "Y_aux_effusion")
    assert "pleural_effusion" in excluded and audit["source_category"] == "pleural effusion"
    assert audit["assertions"] == ["pleural_effusion"] and audit["device_category"] is False
    assert "pleural_effusion" not in names(fitting.antecedent_features(ctx, ELIGIBLE, "Y_aux_effusion"))
    assert "pleural_effusion" in names(fitting.antecedent_features(ctx, ELIGIBLE, "Y_pcgr_core"))  # not the core's
    core_excluded, core_audit = fitting.head_exclusions(ctx, "Y_pcgr_core")
    assert {"opacity_core", "alveolar_pattern", "consolidation", "infiltrates"} <= set(core_excluded)
    assert core_audit["reference_feature"] == "opacity_core"


def test_a_device_head_also_excludes_support_devices_any(run):
    ctx = run(CORE, DEVICE)
    excluded, audit = fitting.head_exclusions(ctx, "Y_aux_electrical_device")
    assert {"device_electrical", "support_devices_any"} <= set(excluded) and audit["device_category"] is True
    assert "pleural_effusion" not in excluded


@pytest.mark.parametrize("edit", [
    lambda h: h.pop("antecedent_exclusions"),
    lambda h: h["antecedent_exclusions"].update(assertions=[]),
    lambda h: h["antecedent_exclusions"].pop("location_features"),
    lambda h: h["antecedent_exclusions"].update(assertions=["not_a_registry_feature"]),
    lambda h: h["antecedent_exclusions"].update(assertions=["box_union_fraction"]),     # not a finding assertion
    lambda h: h["antecedent_exclusions"].update(assertions=["cardiomegaly"]),           # valid, but not this category
    lambda h: h["antecedent_exclusions"].update(assertions=["pleural_effusion", "atelectasis"]),   # one too many
    lambda h: h["antecedent_exclusions"].update(location_features=["core_left"]),         # not this finding's location
    lambda h: h.update(source_category="Pleural Effusion"),                             # not the exact label
    lambda h: h.update(source_category="no such category"),                             # no registry assertion
])
def test_an_unmapped_auxiliary_head_is_refused(run, edit):
    head = json.loads(json.dumps(EFFUSION))
    edit(head)
    ctx = run(CORE, head)
    with pytest.raises(ContractError, match="Y_aux_effusion"):
        fitting.head_exclusions(ctx, "Y_aux_effusion")
    with pytest.raises(ContractError):
        fitting.antecedent_features(ctx, ELIGIBLE, "Y_aux_effusion")


def test_head_definitions_keep_the_order_and_the_s01_category_provenance(run):
    with pytest.raises(ContractError, match="core head"):
        fitting.head_definitions(run(EFFUSION, CORE))
    ctx = run(CORE, {**EFFUSION, "source_category": ""})
    with pytest.raises(ContractError, match="source category"):
        fitting.head_definitions(ctx)
    candidate = [{k: h.get(k) for k in ("id", "kind", "source_category")} for h in (CORE, EFFUSION)]
    assert set(fitting.head_definitions(run(CORE, EFFUSION, candidate=candidate))) == {"Y_pcgr_core", "Y_aux_effusion"}
    candidate[1]["source_category"] = "another category"
    with pytest.raises(ContractError, match="source categories"):
        fitting.head_definitions(run(CORE, EFFUSION, candidate=candidate))
    with pytest.raises(ContractError, match="not a frozen D14 head"):
        fitting.head_exclusions(run(CORE, EFFUSION), "Y_aux_unknown")


def test_the_device_exclusion_follows_the_real_category(run):
    wrong = {**DEVICE, "antecedent_exclusions": {"assertions": ["device_nsg_tube"], "location_features": []}}
    with pytest.raises(ContractError, match="differs from the registry mapping"):
        fitting.head_exclusions(run(CORE, wrong), "Y_aux_electrical_device")
    tube = {**DEVICE, "id": "Y_aux_nsg_tube", "source_category": "NSG tube",
            "antecedent_exclusions": {"assertions": ["device_nsg_tube"], "location_features": []}}
    excluded, audit = fitting.head_exclusions(run(CORE, tube), "Y_aux_nsg_tube")
    assert audit["device_category"] is True and "support_devices_any" in excluded
    mapping = fitting.category_mapping(load_registry(), ["scoliosis"])
    assert {k: mapping[k] for k in ("assertions", "location_features", "device_category", "unmapped_labels")} == {
        "assertions": ["aux_scoliosis"], "location_features": [], "device_category": False, "unmapped_labels": []}


def test_location_features_of_the_finding_must_be_listed_completely(run):
    ctx = run(CORE, EFFUSION)
    reg = ctx.registry
    spec = dataclasses.replace(reg["core_left"], name="effusion_left", dependencies=("pleural_effusion",),
                               pcgr_location_tokens=("left",))
    ctx.registry = dataclasses.replace(reg, features=(*reg.features, spec))
    with pytest.raises(ContractError, match="location features"):          # the listed map omits effusion_left
        fitting.head_exclusions(ctx, "Y_aux_effusion")
    complete = {**EFFUSION, "antecedent_exclusions": {"assertions": ["pleural_effusion"],
                                                      "location_features": ["effusion_left"]}}
    ctx2 = run(CORE, complete)
    ctx2.registry = ctx.registry
    excluded, audit = fitting.head_exclusions(ctx2, "Y_aux_effusion")
    assert "effusion_left" in excluded and audit["location_features"] == ["effusion_left"]


# --- stream-2 review of 435d1c6, finding 4: one frozen-heads schema, read the same way by streams 2 and 3 -----------

@pytest.mark.parametrize(("overrides", "message"), [
    ({"heads_status": "CANDIDATE_NOT_FROZEN"}, "is not frozen"),                       # stream 2's probe C
    ({"heads_status": None}, "is not frozen"),
    ({"head_order": None}, "has no head_order list"),                                   # a definitions-only file
    ({"head_order": ["Y_aux_effusion", "Y_pcgr_core"]}, "differ from its head_order"),  # probe C: contradicting
    ({"head_order": ["Y_pcgr_core"]}, "differ from its head_order"),
    ({"source_s01_manifest_sha256": "0" * 64}, "does not bind this run's S01 manifest"),
    ({"source_s01_manifest_sha256": None}, "does not bind this run's S01 manifest"),
])
def test_a_candidate_or_inconsistent_heads_file_is_refused(run, overrides, message):
    ctx = run(CORE, EFFUSION, **overrides)
    with pytest.raises(ContractError, match=message):
        fitting.head_definitions(ctx)
    with pytest.raises(ContractError, match=message):
        fitting.frozen_head_order(ctx)


def test_the_heads_file_order_must_be_the_contract_order(run, monkeypatch):
    ctx = run(CORE, EFFUSION)
    assert fitting.frozen_head_order(ctx) == ["Y_pcgr_core", "Y_aux_effusion"]
    monkeypatch.setattr(fitting, "manifest_heads", lambda ctx: ["Y_pcgr_core"])
    with pytest.raises(ContractError, match="differ from the contract head_order"):
        fitting.head_definitions(ctx)


def test_the_s01_binding_follows_the_manifest_bytes(run):
    ctx = run(CORE, EFFUSION)
    fitting.head_definitions(ctx)
    ctx.layout.contract("padchest_gr", "manifest").write_text('{"edited": true}', encoding="utf-8")
    with pytest.raises(ContractError, match="does not bind this run's S01 manifest"):
        fitting.head_definitions(ctx)


# --- Codex review of e766f86, finding 1: the complete heads_frozen/1 contract, one field at a time ------------------

def _core(doc):
    return doc["head_definitions"][0]


def _aux(doc):
    return doc["head_definitions"][1]


@pytest.mark.parametrize(("edit", "message"), [
    (lambda d: d.pop("schema"), "schema None is not"),                               # Codex's probe cases
    (lambda d: d.update(schema="unregistered/999"), "is not cxr_audit.heads_frozen/1"),
    (lambda d: d.pop("head_selection_policy"), "are not exactly the"),
    (lambda d: d.update(head_selection_policy_sha256="0" * 64), "not the canonical hash"),
    (lambda d: d.update(registry_sha256="0" * 64), "do not name this run's registry"),
    (lambda d: _aux(d).update(positive_train_studies=-1), "not a non-negative integer"),
    (lambda d: _aux(d).update(positive_train_studies=1), "below the frozen policy's"),
    (lambda d: d.pop("registry_hash_encoding"), "are not exactly the"),                # further single fields
    (lambda d: d.update(registry_hash_encoding="yaml_bytes"), "do not name this run's registry"),
    (lambda d: d.update(note="an extra field"), "are not exactly the"),
    (lambda d: d.update(head_selection_policy={"min_positive_train_studies": 1}), "not the consumed S01 policy"),
    (lambda d: d.update(head_selection_policy={"min_positive_train_studies": float(head_selection_policy()[
        "min_positive_train_studies"])}), "not the consumed S01 policy"),             # equal in value, not in type
    (lambda d: d.update(head_selection_policy={**head_selection_policy(), "extra": 1}), "not the consumed S01 policy"),
    (lambda d: _aux(d).update(positive_train_studies=True), "not a non-negative integer"),   # never a Boolean
    (lambda d: _aux(d).update(positive_train_studies=120.0), "not a non-negative integer"),
    (lambda d: _core(d).pop("positive_train_studies"), "not a non-negative integer"),
    (lambda d: _core(d).update(positive_train_studies=False), "not a non-negative integer"),
    (lambda d: _core(d).update(antecedent_exclusions={"assertions": ["opacity_core"], "location_features": []}),
     "sole core-exclusion authority"),                                               # no inline core alternative
    (lambda d: _core(d).update(source_category="opacity"), "source_category null"),
    (lambda d: _core(d).update(reference_feature="consolidation"), "reference_feature opacity_core"),
    (lambda d: _core(d).update(note="extra"), "needs exactly the fields"),
    (lambda d: _aux(d).update(note="extra"), "needs exactly the fields"),
    (lambda d: _aux(d).update(antecedent_exclusions={"assertions": ["pleural_effusion"], "location_tokens": []}),
     "needs exactly the fields"),                                                    # the retired spelling
    (lambda d: _aux(d)["antecedent_exclusions"].update(extra=[]), "needs exactly the fields"),
    (lambda d: _aux(d)["antecedent_exclusions"].update(assertions=[1]), "needs exactly the fields"),
    (lambda d: (d["head_order"].append("Y_aux_effusion"), d["head_definitions"].append(_aux(d))), "repeat a head"),
])
def test_every_field_of_the_heads_frozen_contract_is_checked(run, edit, message):
    ctx = run(CORE, EFFUSION, edit=edit)
    with pytest.raises(ContractError, match=message):
        fitting.head_definitions(ctx)
    with pytest.raises(ContractError, match=message):
        fitting.head_exclusions(ctx, "Y_aux_effusion")


def test_the_complete_contract_is_accepted_and_bound_to_its_s01_manifest(run):
    defs = fitting.head_definitions(run(CORE, EFFUSION))
    assert list(defs) == ["Y_pcgr_core", "Y_aux_effusion"] and defs["Y_aux_effusion"]["positive_train_studies"] == 120
    for key, value in (("head_selection_policy_sha256", "0" * 64), ("registry_sha256", "1" * 64),
                       ("head_selection_policy", {"min_positive_train_studies": 7}), ("registry_hash_encoding", None)):
        with pytest.raises(ContractError, match=f"{key} differs from the S01 manifest"):
            fitting.head_definitions(run(CORE, EFFUSION, s01={key: value}))
    candidate = [{"id": "Y_pcgr_core", "kind": "core", "source_category": None},
                 {"id": "Y_aux_effusion", "kind": "auxiliary", "source_category": "pleural effusion",
                  "positive_train_studies": 120}]                                     # stream 1's S01 candidate shape
    fitting.head_definitions(run(CORE, EFFUSION, candidate=candidate))
    candidate[1]["positive_train_studies"] = 121                                      # a count changed after S01
    with pytest.raises(ContractError, match="and counts"):
        fitting.head_definitions(run(CORE, EFFUSION, candidate=candidate))


def test_a_real_context_stops_at_the_real_input_hold_before_the_s01_manifest_is_hashed(tmp_path, monkeypatch):
    import shutil

    import yaml

    from cxr_audit.config import repo_root
    from cxr_audit.provenance import hashing

    repo = tmp_path / "repo"
    (repo / "configs/base_model").mkdir(parents=True)
    shutil.copy(repo_root() / "configs/base_model/classifier.yaml", repo / "configs/base_model/classifier.yaml")
    reg = load_registry()
    run_root = tmp_path / "run"
    doc = frozen_doc(run_root, (CORE, EFFUSION))
    (repo / "configs/base_model/heads.frozen.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    monkeypatch.setenv("CXR_AUDIT_REPO", str(repo))
    touched = []
    monkeypatch.setattr(hashing, "sha256_file", lambda p: touched.append(p))
    ctx = SimpleNamespace(root=run_root, layout=Layout(run_root), synthetic=False, registry=reg)
    with pytest.raises(ContractError, match="real input admission is blocked"):
        fitting.head_definitions(ctx)
    assert touched == []
    (repo / "configs/base_model/heads.frozen.yaml").write_text(yaml.safe_dump({**doc, "schema": "x/1"}),
                                                                encoding="utf-8")
    with pytest.raises(ContractError, match="is not cxr_audit.heads_frozen/1"):      # the document is checked first
        fitting.head_definitions(ctx)


# --- request 1521: the category-to-finding relationship and the symbolic location dependencies ----------------------

def test_a_real_run_has_no_category_to_finding_relationship_yet(run):
    ctx = run(CORE, EFFUSION)
    ctx.synthetic = False
    with pytest.raises(ContractError, match="PENDING_SOURCE_CATEGORY_MAPPING"):
        fitting.source_category_labels(ctx, "Y_aux_effusion", "pleural effusion")


@pytest.mark.parametrize(("labels", "message"), [
    ({}, "lists no source finding labels"),                                      # no relationship for the category
    ({"pleural effusion": []}, "lists no source finding labels"),
    ({"pleural effusion": ["pleural effusion", "pleural effusion"]}, "lists no source finding labels"),
    ({"pleural effusion": ["pleural effusion", "synthetic label no registry token carries"]},
     "UNSUPPORTED_CATEGORY_MAPPING"),                                            # an incomplete mapping
    ({"pleural effusion": ["Pleural effusion"]}, "UNSUPPORTED_CATEGORY_MAPPING"),   # case is never folded
])
def test_the_category_labels_must_be_listed_and_completely_mapped(run, labels, message):
    with pytest.raises(ContractError, match=message):
        fitting.head_exclusions(run(CORE, EFFUSION, labels=labels), "Y_aux_effusion")


def test_a_category_label_broader_than_one_assertion_needs_every_assertion(run):
    reg = load_registry()
    wide = ["pleural effusion", "cardiomegaly"]
    assertions = fitting.category_mapping(reg, wide)["assertions"]
    assert {"cardiomegaly", "pleural_effusion"} <= set(assertions)
    with pytest.raises(ContractError, match="differs from the registry mapping"):
        fitting.head_exclusions(run(CORE, EFFUSION, labels={"pleural effusion": wide}), "Y_aux_effusion")
    both = {**EFFUSION, "antecedent_exclusions": {"assertions": assertions, "location_features": []}}
    excluded, audit = fitting.head_exclusions(run(CORE, both, labels={"pleural effusion": wide}), "Y_aux_effusion")
    assert {"cardiomegaly", "pleural_effusion"} <= set(excluded) and audit["source_category_labels"] == wide


def test_core_finding_assertions_expand_to_the_rules_yaml_core_exclusions():
    from cxr_audit.config import load_v4

    reg = load_registry()
    core = fitting.core_finding_assertions(reg)
    assert core == sorted(load_v4("rules")["tautology_exclusions"]["Y_pcgr_core"])
    block_b = sorted(f.name for f in reg.features if f.block == "B")
    assert block_b and {"core_left", "core_bilateral", "core_zone_count"} <= set(block_b)
    for name in block_b:                         # every block-B feature resolves, derived ones through their parents
        assert fitting.location_dependencies(reg, name, core) == set(core)
    # a category whose finding is a core finding excludes every location feature of the core findings
    assert fitting.category_mapping(reg, ["consolidation"])["location_features"] == block_b
    assert fitting.category_mapping(reg, ["pleural effusion"])["location_features"] == []


def test_an_unresolved_dependency_symbol_is_refused_never_an_empty_list(run):
    reg = load_registry()
    odd = dataclasses.replace(reg["core_left"], name="effusion_side", dependencies=("effusion_assertions",),
                              pcgr_location_tokens=("left",))
    ctx = run(CORE, EFFUSION)
    ctx.registry = dataclasses.replace(reg, features=(*reg.features, odd))
    with pytest.raises(ContractError, match="'effusion_assertions' has no canonical expansion"):
        fitting.head_exclusions(ctx, "Y_aux_effusion")
    rules = dataclasses.replace(reg, features=tuple(dataclasses.replace(f, tautology_for=()) if f.name == "infiltrates"
                                                    else f for f in reg.features))
    with pytest.raises(ContractError, match="differ from the configs/v4/rules.yaml tautology exclusions"):
        fitting.core_finding_assertions(rules)
