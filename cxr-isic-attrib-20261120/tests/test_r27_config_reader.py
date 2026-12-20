"""The R27 discovery constants come from ``configs/v4/rules.yaml`` only (A7-CFG-20261022-K11; ``stageio.fitting.
discovery_constants``): the S14 chain uses the config values and records their source, a missing or malformed key is
refused and never replaced by a module value, and the library defaults of ``semtra.roughsets`` and ``semtra.wedd``
equal the config. The altered values below are generated test inputs, never study values."""

from __future__ import annotations

import copy

import pytest

from cxr_audit.config import load_v4
from cxr_audit.semtra import roughsets, wedd
from cxr_audit.stageio import fitting
from cxr_audit.stageio.contract import ContractError

KEYS = {"max_per_class": "candidate_ladder.max_candidates_per_class",
        "min_class_support": "eligibility.min_consequent_class_support_train_anchors",
        "max_disagreement": "eligibility.max_post_discretization_object_disagreement"}


def rules_with(name: str, value):
    cfg = copy.deepcopy(load_v4("rules"))
    block, key = fitting.R27_KEYS[name]
    cfg[block][key] = value
    return cfg


def config_value(cfg, name: str):
    block, key = fitting.R27_KEYS[name]
    return cfg[block][key]


def test_the_frozen_config_values_are_read_with_their_source():
    cfg = load_v4("rules")
    constants = fitting.discovery_constants(cfg)
    assert set(constants) == set(KEYS)
    for name, key in KEYS.items():
        assert constants[name] == {"value": config_value(cfg, name), "key": key, "source": "configs/v4/rules.yaml"}


def test_the_library_defaults_equal_the_config():
    constants = fitting.discovery_constants(load_v4("rules"))
    assert roughsets.POOL_LIMIT_PER_CLASS == constants["max_per_class"]["value"]
    assert roughsets.CONSEQUENT_MIN_SUPPORT == constants["min_class_support"]["value"]
    assert wedd.MAX_OBJECT_DISAGREEMENT == constants["max_disagreement"]["value"]


def test_the_chain_uses_the_config_value_not_the_module_value():
    cfg = rules_with("max_per_class", 7)
    cfg = {**cfg, "eligibility": {"min_consequent_class_support_train_anchors": 3,
                                  "max_post_discretization_object_disagreement": 0.25}}
    constants = fitting.discovery_constants(cfg)
    settings = fitting.chain_settings(cfg, "Y_pcgr_core", (), constants)
    assert (settings.max_per_class, settings.min_class_support, settings.max_disagreement) == (7, 3, 0.25)
    assert {c["source"] for c in constants.values()} == {fitting.R27_SOURCE}


@pytest.mark.parametrize("name", sorted(KEYS))
def test_a_missing_key_is_refused_never_replaced_by_a_module_value(name):
    cfg = copy.deepcopy(load_v4("rules"))
    block, key = fitting.R27_KEYS[name]
    del cfg[block][key]
    with pytest.raises(ContractError, match=f"{block}.{key} is missing"):
        fitting.discovery_constants(cfg)


@pytest.mark.parametrize("block", ["candidate_ladder", "eligibility"])
@pytest.mark.parametrize("section", ["drop", None, [], "eligibility"])
def test_a_missing_or_malformed_section_is_refused(block, section):
    cfg = copy.deepcopy(load_v4("rules"))
    if section == "drop":
        del cfg[block]
    else:
        cfg[block] = section
    with pytest.raises(ContractError, match="is missing"):
        fitting.discovery_constants(cfg)


@pytest.mark.parametrize(("name", "value"), [
    *((n, v) for n in ("max_per_class", "min_class_support") for v in (None, "50", True, 0, -1, 2.5, 20.0)),
    *(("max_disagreement", v) for v in (None, "0.10", True, float("nan"), float("inf"), -0.01, 1.5)),
])
def test_a_malformed_value_is_refused(name, value):
    with pytest.raises(ContractError, match="must be a"):
        fitting.discovery_constants(rules_with(name, value))


def test_no_pending_module_default_source_remains():
    assert not hasattr(fitting, "R27_PENDING")
    assert "module_default" not in repr(fitting.discovery_constants(load_v4("rules")))
