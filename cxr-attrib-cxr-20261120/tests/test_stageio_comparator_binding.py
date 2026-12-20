"""G2-a synthetic controls, AUTHORED_NOT_RUN under allocation 20261029-1757.

Only parsed in-memory objects are supplied. These controls do not qualify any
receipt, authenticate context, or claim execution at the Freeze 3 boundary.
"""

from __future__ import annotations

import builtins
from copy import deepcopy
from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

from cxr_audit.stageio.comparator_binding import (
    COMPARATOR_LATENT_KEYS,
    BindingProblem,
    ComparatorBindingContextError,
    comparator_latent_problems,
)

MISSING = "COMPARATOR_LATENT_MISSING"
WRONG_UNIT = "COMPARATOR_LATENT_WRONG_UNIT"
UNBOUND = "COMPARATOR_LATENT_UNBOUND"
DIFFERS = "COMPARATOR_LATENT_DIGEST_DIFFERS"
MARK = "ARBITRARY_RECEIPT_VALUE"
BAD_SHAPES = (None, True, False, 0, 1, 1.0, "scalar", [], ())
BAD_DIGESTS = (
    *BAD_SHAPES, {}, b"a" * 64, "a" * 63, "a" * 65, "A" * 64,
    "g" * 64, " " + "a" * 64, "a" * 64 + "\n", "a" * 64 + "\x00",
)
BAD_PATHS = (
    # "scalar" itself is valid; this named case now supplies a genuinely malformed path.
    None, True, False, 0, 1, 1.0, pytest.param("scalar/", id="scalar"), [], (),
    {}, b"formal/a.parquet", "", "/absolute/file", "../file",
    "formal/../file", "formal/./file", "formal//file", "formal/file/",
    "__PIXTRA_DRIVE_ROOT_82179DA17054__/file", "C:file", "formal\\file", "formal/file\x00", "formal/file\n",
    "formal/file.", "formal/file ", "formal/NUL.json", "formal/a*b",
)


@pytest.fixture
def scene():
    expected = {}
    for fit in ("full", "fold0", "fold1", "fold2", "fold3", "fold4"):
        parent = f"formal/cnxt_grid/seed17/{fit}"
        expected[f"latent_{fit}"] = f"{parent}/A_train.parquet"
        expected[f"latent_{fit}_logits"] = f"{parent}/logits_train.parquet"
        expected[f"latent_{fit}_sidecar"] = f"{parent}/A_train.json"
    frozen = {path: f"{index:064x}" for index, path in enumerate(expected.values())}
    inputs = {key: {"path": path, "sha256": frozen[path]} for key, path in expected.items()}
    return {"inputs": inputs}, expected, frozen


def check(scene):
    receipt, expected, frozen = scene
    return comparator_latent_problems(receipt, expected_latents=expected, frozen_entries=frozen)


def test_exact_positive_and_canonical_triple_order(scene):
    assert COMPARATOR_LATENT_KEYS == (
        "latent_full", "latent_full_logits", "latent_full_sidecar",
        "latent_fold0", "latent_fold0_logits", "latent_fold0_sidecar",
        "latent_fold1", "latent_fold1_logits", "latent_fold1_sidecar",
        "latent_fold2", "latent_fold2_logits", "latent_fold2_sidecar",
        "latent_fold3", "latent_fold3_logits", "latent_fold3_sidecar",
        "latent_fold4", "latent_fold4_logits", "latent_fold4_sidecar",
    )
    assert check(scene) == ()
    assert isinstance(check(scene), tuple)


@pytest.mark.parametrize("key", COMPARATOR_LATENT_KEYS)
def test_each_key_is_required(scene, key):
    del scene[0]["inputs"][key]
    assert check(scene) == (BindingProblem(key, MISSING),)


@pytest.mark.parametrize("key", COMPARATOR_LATENT_KEYS)
@pytest.mark.parametrize("suffix", ("", "_logits", "_sidecar"))
def test_well_formed_wrong_unit_precedes_unbound_or_digest(scene, key, suffix):
    entry = scene[0]["inputs"][key]
    entry["path"] = scene[1][f"latent_full{suffix}"].replace("seed17", "seed23")
    entry["sha256"] = "f" * 64
    assert entry["path"] not in scene[2]
    assert check(scene) == (BindingProblem(key, WRONG_UNIT),)
    scene[2][entry["path"]] = entry["sha256"]
    assert check(scene) == (BindingProblem(key, WRONG_UNIT),)
    scene[2][entry["path"]] = "e" * 64
    assert check(scene) == (BindingProblem(key, WRONG_UNIT),)
    # A valid one-component path reaches WRONG_UNIT, not the malformed-path refusal.
    entry["path"] = "scalar"
    assert check(scene) == (BindingProblem(key, WRONG_UNIT),)


@pytest.mark.parametrize("key", COMPARATOR_LATENT_KEYS)
def test_expected_path_absent_from_frozen_is_unbound(scene, key):
    del scene[2][scene[1][key]]
    scene[0]["inputs"][key]["sha256"] = "f" * 64
    assert check(scene) == (BindingProblem(key, UNBOUND),)


@pytest.mark.parametrize("key", COMPARATOR_LATENT_KEYS)
def test_direct_digest_difference_at_each_entry(scene, key):
    scene[0]["inputs"][key]["sha256"] = "f" * 64
    assert check(scene) == (BindingProblem(key, DIFFERS),)


@pytest.mark.parametrize("value", BAD_SHAPES)
def test_malformed_receipt_or_inputs_collects_all_18_missing(scene, value):
    _, expected, frozen = scene
    want = tuple(BindingProblem(key, MISSING) for key in COMPARATOR_LATENT_KEYS)
    assert comparator_latent_problems(value, expected_latents=expected, frozen_entries=frozen) == want
    scene[0]["inputs"] = value
    assert check(scene) == want


def test_missing_inputs_and_empty_frozen_context_are_not_empty_scope(scene):
    _, expected, frozen = scene
    assert comparator_latent_problems({}, expected_latents=expected, frozen_entries=frozen) == tuple(
        BindingProblem(key, MISSING) for key in COMPARATOR_LATENT_KEYS
    )
    scene[2].clear()
    assert check(scene) == tuple(BindingProblem(key, UNBOUND) for key in COMPARATOR_LATENT_KEYS)


@pytest.mark.parametrize("value", BAD_SHAPES)
def test_malformed_entry_is_missing(scene, value):
    scene[0]["inputs"]["latent_full"] = value
    assert check(scene) == (BindingProblem("latent_full", MISSING),)


@pytest.mark.parametrize("field", ("path", "sha256"))
def test_missing_entry_field_is_missing(scene, field):
    del scene[0]["inputs"]["latent_full"][field]
    assert check(scene) == (BindingProblem("latent_full", MISSING),)


@pytest.mark.parametrize("value", BAD_PATHS)
def test_malformed_path_precedes_other_refusals(scene, value):
    scene[0]["inputs"]["latent_full"]["path"] = value
    scene[0]["inputs"]["latent_full"]["sha256"] = "f" * 64
    scene[2].clear()
    assert check(scene)[0] == BindingProblem("latent_full", MISSING)


@pytest.mark.parametrize("value", BAD_DIGESTS)
def test_strict_digest_precedes_wrong_unit(scene, value):
    entry = scene[0]["inputs"]["latent_full"]
    entry.update(path="formal/cnxt_grid/seed23/full/A_train.parquet", sha256=value)
    assert check(scene) == (BindingProblem("latent_full", MISSING),)


@pytest.mark.parametrize("context", ("expected_latents", "frozen_entries"))
@pytest.mark.parametrize("value", BAD_SHAPES)
def test_context_container_refusal_is_typed_even_with_bad_receipt(scene, context, value):
    _, expected, frozen = scene
    kwargs = {"expected_latents": expected, "frozen_entries": frozen, context: value}
    with pytest.raises(ComparatorBindingContextError):
        comparator_latent_problems(None, **kwargs)


@pytest.mark.parametrize("change", ("empty", "missing", "extra", "nonstring"))
def test_expected_keys_must_be_exact(scene, change):
    expected = scene[1]
    if change == "empty":
        expected.clear()
    elif change == "missing":
        del expected["latent_full"]
    elif change == "extra":
        expected["transition_full"] = "transitions/full.npz"
    else:
        expected[True] = expected.pop("latent_full")
    with pytest.raises(ComparatorBindingContextError):
        check(scene)


@pytest.mark.parametrize("malformed_receipt", (False, True))
def test_renamed_expected_key_is_context_refusal_before_receipt(scene, malformed_receipt):
    receipt, expected, frozen = scene
    expected["latent_fold5"] = expected.pop("latent_full")
    with pytest.raises(ComparatorBindingContextError):
        comparator_latent_problems(
            None if malformed_receipt else receipt,
            expected_latents=expected, frozen_entries=frozen,
        )


@pytest.mark.parametrize("value", BAD_PATHS)
def test_bad_expected_path_is_context_refusal(scene, value):
    scene[1]["latent_full"] = value
    with pytest.raises(ComparatorBindingContextError):
        check(scene)


def test_duplicate_expected_paths_are_context_refusal(scene):
    scene[1]["latent_full"] = scene[1]["latent_full_logits"]
    with pytest.raises(ComparatorBindingContextError):
        check(scene)


@pytest.mark.parametrize("value", BAD_PATHS)
def test_bad_frozen_path_is_context_refusal(scene, value):
    # Container keys are represented by a hashable malformed path separately.
    if isinstance(value, (dict, list)):
        value = ("container",)
    scene[2][value] = "f" * 64
    with pytest.raises(ComparatorBindingContextError):
        check(scene)


@pytest.mark.parametrize("value", BAD_DIGESTS)
def test_bad_frozen_digest_is_context_refusal(scene, value):
    scene[2][scene[1]["latent_full"]] = value
    with pytest.raises(ComparatorBindingContextError):
        check(scene)


def test_mixed_failures_are_complete_and_in_triple_order(scene):
    inputs = scene[0]["inputs"]
    del inputs["latent_full"]
    inputs["latent_full_logits"]["path"] = "formal/other/seed17/full/logits_train.parquet"
    del scene[2][scene[1]["latent_full_sidecar"]]
    inputs["latent_fold0"]["sha256"] = "f" * 64
    want = (
        BindingProblem("latent_full", MISSING),
        BindingProblem("latent_full_logits", WRONG_UNIT),
        BindingProblem("latent_full_sidecar", UNBOUND),
        BindingProblem("latent_fold0", DIFFERS),
    )
    assert check(scene) == want
    scene[0]["inputs"] = dict(reversed(list(inputs.items())))
    reversed_context = dict(reversed(list(scene[1].items())))
    assert comparator_latent_problems(
        scene[0], expected_latents=reversed_context, frozen_entries=scene[2],
    ) == want


def test_caller_objects_are_unchanged_and_output_records_are_frozen(scene):
    scene[0]["inputs"]["latent_full"]["sha256"] = "f" * 64
    before = deepcopy(scene)
    problems = check(scene)
    assert scene == before
    assert problems == (BindingProblem("latent_full", DIFFERS),)
    with pytest.raises(FrozenInstanceError):
        problems[0].code = MISSING


def test_read_only_mappings_and_nonlatent_inputs_stay_outside_scope(scene):
    receipt, expected, frozen = scene
    receipt["inputs"]["transition_full"] = {"path": None, "sha256": False}
    receipt["inputs"]["b_train"] = MARK
    receipt["inputs"]["latent_full"]["legacy_extra"] = MARK
    frozen["transitions/cnxt_grid/seed17/full/transition.npz"] = "f" * 64
    receipt["inputs"] = MappingProxyType({k: MappingProxyType(v) if isinstance(v, dict) else v
                                          for k, v in receipt["inputs"].items()})
    assert comparator_latent_problems(
        MappingProxyType(receipt), expected_latents=MappingProxyType(expected),
        frozen_entries=MappingProxyType(frozen),
    ) == ()


def test_errors_never_echo_arbitrary_receipt_or_context_values(scene):
    scene[0]["inputs"]["latent_full"] = {"path": MARK + "\n", "sha256": MARK}
    assert repr(check(scene)) == repr((BindingProblem("latent_full", MISSING),))
    scene[1]["latent_full"] = MARK + "\n"
    with pytest.raises(ComparatorBindingContextError) as exc:
        check(scene)
    assert MARK not in str(exc.value)
    assert len(str(exc.value)) < 160


def test_receipt_equals_disk_placeholder_but_differs_from_frozen_without_io(scene, monkeypatch):
    receipt, _, frozen = scene
    disk_placeholder = dict(frozen)  # Synthetic digest map only: no actual file is created or opened.
    path = receipt["inputs"]["latent_full"]["path"]
    disk_placeholder[path] = "f" * 64
    receipt["inputs"]["latent_full"]["sha256"] = disk_placeholder[path]
    assert receipt["inputs"]["latent_full"]["sha256"] == disk_placeholder[path]
    assert disk_placeholder[path] != frozen[path]

    def no_open(*args, **kwargs):
        raise AssertionError("the parsed-record equality core must not open any file")

    monkeypatch.setattr(builtins, "open", no_open)
    assert check(scene) == (BindingProblem("latent_full", DIFFERS),)
