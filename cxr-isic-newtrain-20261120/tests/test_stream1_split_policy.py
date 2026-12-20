"""Allocation configuration drift and fixed synthetic hash vectors."""
from hashlib import sha256

import pytest
import yaml

from cxr_audit.data import padchest_tables, split_policy
from cxr_audit.data.splits import assign_validation_subroles, select_anchors


@pytest.fixture
def policy_file(tmp_path, monkeypatch):
    original = (split_policy.repo_root() / "configs/splits.yaml").read_bytes()
    path = tmp_path / "configs/splits.yaml"
    path.parent.mkdir()
    path.write_bytes(original)
    monkeypatch.setattr(split_policy, "repo_root", lambda: tmp_path)
    return path


@pytest.mark.parametrize("keys,value", [
    (("padchest_gr", "source_split"), "generated"),
    (("padchest_gr", "validation_subroles", "hash_salt"), "changed|"),
    (("padchest_gr", "validation_subroles", "hash_salt"), None),
    (("padchest_gr", "validation_subroles", "strata"), ["positive", "negative"]),
    (("padchest_gr", "validation_subroles", "rule"), "odd rank -> select"),
    (("padchest_gr", "validation_subroles", "freeze_before_model_search"), False),
    (("padchest_gr", "validation_subroles", "freeze_before_model_search"), 1),
    (("anchors", "hash_salt"), "changed|"),
    (("anchors", "rule"), "largest hash"),
    (("anchors", "partitions"), ["train", "test"]),
])
def test_changed_policy_refuses_both_allocators(policy_file, keys, value):
    config = yaml.safe_load(policy_file.read_text())
    target = config
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    policy_file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Split configuration"):
        select_anchors({"padchest_gr/p": ["padchest_gr/a"]})
    with pytest.raises(ValueError, match="Split configuration"):
        assign_validation_subroles({"padchest_gr/p": "positive"})


@pytest.mark.parametrize("raw", [b"", b"[", b"{}", b"null", b"[]", b"\xff"])
def test_invalid_policy_refuses_without_source_access(policy_file, raw, monkeypatch, tmp_path):
    policy_file.write_bytes(raw)
    monkeypatch.setattr(padchest_tables, "verify_source", lambda *a: pytest.fail("Source opened"))
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="Split configuration"):
        padchest_tables.build_training_tables(object(), out)
    assert not out.exists() and not out.with_suffix(".pending").exists()


def test_missing_config_never_uses_silent_defaults(policy_file):
    policy_file.unlink()
    with pytest.raises(ValueError, match="Split configuration"):
        select_anchors({"padchest_gr/p": ["padchest_gr/a"]})


def test_policy_binds_exact_bytes_and_does_not_cache(policy_file):
    first = split_policy.load_split_policy()
    assert first.sha256 == sha256(policy_file.read_bytes()).hexdigest()
    policy_file.write_bytes(policy_file.read_bytes() + b"\n# synthetic comment\n")
    second = split_policy.load_split_policy()
    assert first.sha256 != second.sha256
    assert first.anchor_salt == second.anchor_salt == "anchor-v3|"
    assert first.validation_salt == second.validation_salt == "validation-v3|"


def test_explicit_salts_cannot_override_frozen_config(policy_file):
    with pytest.raises(ValueError, match="Anchor salt"):
        select_anchors({"padchest_gr/p": ["padchest_gr/a"]}, salt="another|")
    with pytest.raises(ValueError, match="Validation salt"):
        assign_validation_subroles({"padchest_gr/p": "positive"}, salt="another|")


def test_fixed_synthetic_vectors(policy_file):
    # Pinned independently from the documented UTF-8 SHA-256 strings; no runtime
    # re-derivation and no claim that this is the real saved-v3 comparison.
    patients = {f"padchest_gr/p{i}": "positive" for i in range(8)}
    assert assign_validation_subroles(patients) == {
        "padchest_gr/p0": "validation_select", "padchest_gr/p1": "validation_select",
        "padchest_gr/p2": "validation_gate", "padchest_gr/p3": "validation_gate",
        "padchest_gr/p4": "validation_select", "padchest_gr/p5": "validation_gate",
        "padchest_gr/p6": "validation_select", "padchest_gr/p7": "validation_gate",
    }
    assert select_anchors({"padchest_gr/p0": ["padchest_gr/a", "padchest_gr/b", "padchest_gr/c"]}) == {
        "padchest_gr/p0": "padchest_gr/c",
    }
    assert select_anchors({"padchest_gr/p1": ["padchest_gr/c", "padchest_gr/b", "padchest_gr/a"]}) == {
        "padchest_gr/p1": "padchest_gr/a",
    }


def test_rank_key_matches_independently_computed_utf8_sha256_vectors():
    # Expected bytes/digests were computed independently on 19 October 2026 with
    # .NET SHA256.ComputeHash(Encoding.UTF8.GetBytes(salt + patient)), not by the
    # Python allocator. These synthetic vectors pin concatenation, separators,
    # Unicode UTF-8 and the patient-ID tiebreaker; they do not accept saved folds.
    from cxr_audit.data.splits import _key
    vectors = [
        ("pilot01-outer|", "padchest_gr/synthetic-p01",
         "461ab19196962190ae10523167db5fb78721ca6e7711ae73dc842ea79da64e4c"),
        ("pilot01-outer|", "padchest_gr/synthetic-p02",
         "70f677a018613520821847f1a5efb0d512135c9063b9297267f1e6320139ac1b"),
        ("pilot01-outer|", "padchest_gr/синтетичний-α",
         "47a583acceb02622d7a3f317acbe88431e8faf26b44913d30b575a39b846b503"),
        ("anchor-v3|padchest_gr/synthetic-p01|", "padchest_gr/synthetic-s02",
         "db69f8ee3bb2e82fd2f4a6f4fc0dd4cfdb414a37a3fb0e17e0602621bbb19725"),
    ]
    for salt, patient, digest in vectors:
        assert _key(salt, patient) == (digest, patient)
    # Fixed public SHA-256 reference vector: the exact preimage is ASCII abc.
    assert _key("ab", "c") == ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "c")
