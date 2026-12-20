"""Generated-only identity controls; these expectations confer no source authority."""
import json
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from cxr_audit import cli
from cxr_audit.data import source_identity as identity
from cxr_audit.data import split_policy, splits
from cxr_audit.provenance import stage_start


def row(study="study", image="image", patient="patient", partition="train"):
    return {"s": study, "i": image, "p": patient, "partition": partition}


def project(rows, *, strata=None):
    contract = identity.generated_contract()
    provenance = identity.generated_provenance(rows, contract, validation_strata=strata)
    return identity.project_identity(rows, mode="synthetic_fixture", contract=contract, provenance=provenance,
                                     validation_strata=strata)


def assert_partition(result, *, invalid=0, conflict=0, consistent=0):
    assert result.report["row_classes"] == {
        "invalid": invalid,
        "identity_conflict": conflict,
        "locally_consistent": consistent,
    }
    assert result.report["total_rows"] == invalid + conflict + consistent


def assert_withheld(result):
    assert result.index_rows == ()
    assert result.validation_subroles == ()


def assert_nonadmitting(report):
    for flag in ("accepted", "source_authenticated", "read_authorized", "upload_authorized"):
        assert report[flag] is False
    assert report["real_input_acceptance"] == "HELD"


@pytest.fixture
def execution(monkeypatch):
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})
    return stage_start.CodeExecution(stage="S01", run_id="generated-identity", code_commit="a" * 40)


def test_identity_error_is_a_permission_refusal():
    assert issubclass(identity.IdentityError, PermissionError)


def test_repeated_rows_collapse_without_losing_source_multiplicity():
    rows = [row("01", "001", "0001"), row("02", "002", "0001"),
            row("01", "001", "0001"), row("01", "001", "0001")]
    result = project(rows)
    assert isinstance(result.index_rows, tuple)
    assert [(r.study_id, r.image_id, r.patient_id, r.official_split, r.source_rows)
            for r in result.index_rows] == [
        ("01", "001", "0001", "train", 3),
        ("02", "002", "0001", "train", 1),
    ]
    assert sum(r.source_rows for r in result.index_rows) == len(rows)
    assert all(type(r.source_rows) is int for r in result.index_rows)
    assert_partition(result, consistent=4)
    assert {key: result.report[key] for key in (
        "projected_identities", "projected_source_rows", "repeated_rows_conserved",
        "unique_studies", "unique_images", "unique_patients",
    )} == {
        "projected_identities": 2, "projected_source_rows": 4, "repeated_rows_conserved": 2,
        "unique_studies": 2, "unique_images": 2, "unique_patients": 1,
    }


def test_identity_rows_are_frozen_and_legacy_records_are_fresh_exact_strings():
    result = project([row("001", "0002", "00003")])
    projected = result.index_rows[0]
    assert isinstance(projected, identity.IdentityRow)
    assert projected.index_record() == {
        "StudyID": "001", "ImageID": "0002", "PatientID": "00003", "split": "train",
    }
    assert all(type(v) is str for v in projected.index_record().values())
    with pytest.raises(FrozenInstanceError):
        projected.study_id = "changed"
    record = projected.index_record()
    record["PatientID"] = "changed"
    assert projected.index_record()["PatientID"] == "00003"


def test_projection_and_provenance_do_not_mutate_any_caller_inputs():
    rows = [row("s1", "i1", "p1", "validation"), row("s1", "i1", "p1", "validation")]
    strata = {"padchest_gr/p1": "positive"}
    contract = identity.generated_contract()
    original = deepcopy((rows, contract, strata))
    provenance = identity.generated_provenance(rows, contract, validation_strata=strata)
    saved_provenance = deepcopy(provenance)
    identity.project_identity(rows, mode="synthetic_fixture", contract=contract, provenance=provenance,
                              validation_strata=strata)
    assert (rows, contract, strata) == original
    assert provenance == saved_provenance


def test_projection_order_is_deterministic_while_every_duplicate_is_conserved():
    rows = [row("z", "iz", "pz"), row("a", "ia", "pa"), row("z", "iz", "pz")]
    forward, reverse = project(rows), project(list(reversed(rows)))
    assert forward.index_rows == reverse.index_rows
    assert forward.validation_subroles == reverse.validation_subroles == ()
    assert [r.study_id for r in forward.index_rows] == ["a", "z"]
    assert [r.source_rows for r in forward.index_rows] == [1, 2]
    assert_partition(forward, consistent=3)
    assert_partition(reverse, consistent=3)


@pytest.mark.parametrize("values", [
    ("0001", "001", "01", "1"),
    ("Case", "case", " CASE "),
    ("\u00e9", "e\u0301", "\u03b1", "\u0430"),
    ("../generated-private", "/generated-private", "__PIXTRA_DRIVE_ROOT_82179DA17054__\\generated-private", "a/b", "a\\b"),
    ("null", "None", "nan", "NaN"),
])
def test_opaque_identities_are_never_cast_trimmed_normalized_or_treated_as_paths(values):
    rows = [row(value, value, value) for value in values]
    result = project(rows)
    assert len(result.index_rows) == len(values)
    assert {r.study_id for r in result.index_rows} == set(values)
    assert {r.image_id for r in result.index_rows} == set(values)
    assert {r.patient_id for r in result.index_rows} == set(values)
    assert all(r.source_rows == 1 for r in result.index_rows)
    assert_partition(result, consistent=len(values))


@pytest.mark.parametrize("field", ["s", "i", "p"])
@pytest.mark.parametrize("value", ["x" * 1024, "\u00e9" * 512])
def test_identity_limit_accepts_exactly_1024_utf8_bytes(field, value):
    source = row()
    source[field] = value
    result = project([source])
    projected = result.index_rows[0].index_record()
    assert projected[{"s": "StudyID", "i": "ImageID", "p": "PatientID"}[field]] == value
    assert_partition(result, consistent=1)


@pytest.mark.parametrize("field", ["s", "i", "p"])
@pytest.mark.parametrize("value", [None, True, False, 0, 1, 1.5, [], {}, "", " \t\n", "\u00a0",
                                  "x" * 1025, "\u00e9" * 513, "\ud800"])
def test_invalid_identity_values_are_counted_and_withhold_the_entire_index(field, value):
    invalid = row("bad-study", "bad-image", "bad-patient")
    invalid[field] = value
    result = project([row(), invalid])
    assert_partition(result, invalid=1, consistent=1)
    assert_withheld(result)


@pytest.mark.parametrize("partition", ["train", "validation", "test"])
def test_official_split_vocabulary_is_preserved_without_reallocation(partition):
    result = project([row(partition=partition)])
    assert result.index_rows[0].official_split == partition
    assert result.index_rows[0].index_record()["split"] == partition
    assert result.validation_subroles == ()
    assert_partition(result, consistent=1)


@pytest.mark.parametrize("partition", [None, True, 0, 1, 1.0, [], {}, "", "valid", "TRAIN",
                                      " train", "train ", "validation_select", "validation_gate"])
def test_unknown_aliases_types_and_subroles_are_not_official_splits(partition):
    result = project([row(partition=partition), row("other-s", "other-i", "other-p")])
    assert_partition(result, invalid=1, consistent=1)
    assert_withheld(result)


@pytest.mark.parametrize("invalid", [
    None, [], "PRIVATE_NON_ROW", 7,
    {"s": "s", "i": "i", "p": "p"},
    {"s": "s", "i": "i", "p": "p", "partition": "train", "label": "PRIVATE_LABEL"},
    {"StudyID": "s", "ImageID": "i", "PatientID": "p", "split": "train"},
])
def test_row_shapes_are_a_conserved_class_not_silently_discarded(invalid):
    result = project([row(), invalid, deepcopy(invalid)])
    assert_partition(result, invalid=2, consistent=1)
    assert_withheld(result)


@pytest.mark.parametrize("conflicts", [
    [row("s", "i1", "p"), row("s", "i2", "p")],
    [row("s1", "i", "p"), row("s2", "i", "p")],
    [row("s", "i", "p1"), row("s", "i", "p2")],
    [row("s1", "i1", "p", "train"), row("s2", "i2", "p", "validation")],
    [row("s1", "i1", "p", "validation"), row("s2", "i2", "p", "test")],
    [row("s", "i", "p", "train"), row("s", "i", "p", "test")],
])
def test_every_participant_in_a_cardinality_or_split_conflict_is_contaminated(conflicts):
    rows = [*conflicts, deepcopy(conflicts[0]), row("unrelated-s", "unrelated-i", "unrelated-p")]
    result = project(rows)
    assert_partition(result, conflict=3, consistent=1)
    assert_withheld(result)


def test_overlapping_conflicts_and_invalid_rows_keep_an_exclusive_row_partition():
    rows = [row("sa", "ia", "pa"), row("sa", "ia", "pa"),
            row("sa", "ib", "pb"), row("sc", "ib", "pc", "validation"),
            row("sd", "id", "pc", "test"), row("clean", "clean", "clean"),
            {"s": "PRIVATE_INCOMPLETE"}, None]
    result = project(rows)
    assert_partition(result, invalid=2, conflict=5, consistent=1)
    assert_withheld(result)
    assert result.report["diagnostics"] == {
        "FIELD_SET_REFUSED": 2,
        "STUDY_IMAGE_CARDINALITY_CONFLICT": 3,
        "STUDY_PATIENT_CONFLICT": 3,
        "IMAGE_STUDY_CONFLICT": 2,
        "PATIENT_OFFICIAL_SPLIT_CONFLICT": 2,
    }
    assert result.report["diagnostic_counts_overlap"] is True
    assert sum(result.report["diagnostics"].values()) > result.report["total_rows"]
    assert result.report["status"] == "GENERATED_IDENTITY_UNRESOLVED"


def test_missing_validation_strata_preserves_official_index_without_inventing_labels(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Missing strata must not load or exercise an allocation recipe")

    monkeypatch.setattr(identity, "load_split_policy", forbidden)
    monkeypatch.setattr(identity, "assign_validation_subroles", forbidden)
    rows = [row("t", "it", "pt"), row("v", "iv", "pv", "validation"),
            row("e", "ie", "pe", "test")]
    result = project(rows)
    assert len(result.index_rows) == 3
    assert {r.official_split for r in result.index_rows} == {"train", "validation", "test"}
    assert result.validation_subroles == ()
    assert_partition(result, consistent=3)
    assert result.report["validation_subroles"] == "PENDING_EXPLICIT_DEVELOPMENT_STRATA"
    assert result.report["split_recipe_sha256"] is None
    assert_nonadmitting(result.report)


def test_validation_recipe_matches_independent_fixed_vectors_and_singleton():
    # Fixed expectations already established by test_stream1_split_policy.py;
    # neither expected allocation nor expected ordering calls the allocator.
    rows = [row(f"s{i}", f"i{i}", f"p{i}", "validation") for i in range(8)]
    rows += [row("single", "single-i", "single", "validation")]
    strata = {f"padchest_gr/p{i}": "positive" for i in range(8)}
    strata["padchest_gr/single"] = "negative"
    expected = (
        ("padchest_gr/p0", "validation_select"),
        ("padchest_gr/p1", "validation_select"),
        ("padchest_gr/p2", "validation_gate"),
        ("padchest_gr/p3", "validation_gate"),
        ("padchest_gr/p4", "validation_select"),
        ("padchest_gr/p5", "validation_gate"),
        ("padchest_gr/p6", "validation_select"),
        ("padchest_gr/p7", "validation_gate"),
        ("padchest_gr/single", "validation_select"),
    )
    result = project(rows, strata=strata)
    assert result.validation_subroles == expected
    assert project(list(reversed(rows)), strata=dict(reversed(list(strata.items())))).validation_subroles == expected
    assert all(r.official_split == "validation" for r in result.index_rows)


@pytest.mark.parametrize("stratum", ["positive", "negative", "indeterminate"])
def test_each_explicit_singleton_stratum_uses_select(stratum):
    result = project([row(partition="validation")], strata={"padchest_gr/patient": stratum})
    assert result.validation_subroles == (("padchest_gr/patient", "validation_select"),)


@pytest.mark.parametrize("stratum", [True, False, 0, 1, 0.0, 1.0, None, [], {}, "", "POSITIVE",
                                    "positive ", "unknown"])
def test_validation_strata_reject_implicit_label_coercion(stratum):
    with pytest.raises(identity.IdentityError, match="^IDENTITY_VALIDATION_STRATA_REFUSED$"):
        project([row(partition="validation")], strata={"padchest_gr/patient": stratum})


@pytest.mark.parametrize("strata", [
    {}, {"patient": "positive"}, {"padchest_gr/other": "positive"},
    {"padchest_gr/patient": "positive", "padchest_gr/extra": "negative"},
    {"padchest_gr/patient": "positive", "padchest_gr/train-p": "negative"},
    {"padchest_gr/patient": "positive", "padchest_gr/test-p": "indeterminate"},
    [], "PRIVATE_STRATA", True,
])
def test_strata_must_cover_exactly_the_namespaced_validation_patients(strata):
    rows = [row(partition="validation"), row("train-s", "train-i", "train-p"),
            row("test-s", "test-i", "test-p", "test")]
    with pytest.raises(identity.IdentityError, match="^IDENTITY_VALIDATION_STRATA_REFUSED$") as error:
        project(rows, strata=strata)
    assert "PRIVATE_STRATA" not in str(error.value)


def test_repeated_validation_patient_is_allocated_once_not_once_per_source_row():
    source = row(partition="validation")
    rows = [source, deepcopy(source), row("other-s", "other-i", "patient", "validation")]
    result = project(rows, strata={"padchest_gr/patient": "indeterminate"})
    assert len(result.index_rows) == 2
    assert sum(r.source_rows for r in result.index_rows) == 3
    assert result.validation_subroles == (("padchest_gr/patient", "validation_select"),)
    assert_partition(result, consistent=3)


def test_generated_contract_is_explicit_fixed_and_fresh():
    expected = {
        "schema": "cxr_audit.generated_identity_contract/1", "scope": "generated_only",
        "fields": {"study": "s", "image": "i", "patient": "p", "official_split": "partition"},
        "identifier_type": "exact_nonempty_utf8_string", "max_identifier_bytes": 1024,
        "string_normalization": "none", "official_split_vocabulary": ["train", "validation", "test"],
        "split_mapping": "identity_only", "study_image_cardinality": "one_to_one",
        "source_row_cardinality": "many_rows_per_identity_with_multiplicity",
        "index_order": "exact_unicode_tuple_study_image_patient_split",
        "unresolved_policy": "withhold_entire_index", "max_rows": 10_000,
    }
    contract = identity.generated_contract()
    assert contract == expected
    contract["fields"]["study"] = "invented-alias"
    contract["official_split_vocabulary"].append("valid")
    assert identity.generated_contract() == expected


def test_generated_provenance_matches_independent_canonical_sha256_vectors():
    # Literal canonical JSON preimages (sorted keys, ASCII escapes, LF) hashed
    # with .NET SHA256/UTF8, without importing or executing the Python module.
    contract = identity.generated_contract()
    expected = {
        "schema": "cxr_audit.generated_identity_provenance/1", "scope": "generated_only",
        "attribution": "SYNTHETIC_NOT_SOURCE_AUTHORITY", "source_rows": 1,
        "payload_sha256": "7313130cba30a8b52b9d113dd68de34264e53f75653c8464f5ae32fcfbd53015",
        "payload_bytes": 54,
        "field_contract_sha256": "9be37ca9a7aaed92af187c81f84135f219d609c6c33dc0e62b8283ab560d6139",
        "validation_strata_sha256": "38e0b9de817f645c4bec37c0d4a3e58baecccb040f5718dc069a72c7385a0bed",
    }
    rows = [row("01", "001", "0001")]
    assert identity.generated_provenance(rows, contract) == expected
    assert project(rows).report["generated_input_closure"] == expected
    with_strata = identity.generated_provenance(rows, contract, {"padchest_gr/patient": "positive"})
    assert with_strata == {
        **expected,
        "validation_strata_sha256": "d4dbdd2c6a60ef88787586089409a8c439a1653fd3997bc5e196d9d6195f0f9a",
    }
    assert identity.generated_provenance([dict(reversed(list(rows[0].items())))], contract) == expected


@pytest.mark.parametrize("mutation", ["identity", "split", "repeat", "omit", "order", "strata"])
def test_stale_closure_refuses_every_bound_input_change_without_mutating_inputs(mutation):
    rows = [row("s1", "i1", "p1", "validation"), row("s2", "i2", "p2", "validation")]
    strata = {"padchest_gr/p1": "positive", "padchest_gr/p2": "negative"}
    contract = identity.generated_contract()
    provenance = identity.generated_provenance(rows, contract, strata)
    if mutation == "identity":
        rows[0]["s"] = "PRIVATE_CHANGED_ID"
    elif mutation == "split":
        rows[0]["partition"] = "test"
    elif mutation == "repeat":
        rows.append(deepcopy(rows[0]))
    elif mutation == "omit":
        rows.pop()
    elif mutation == "order":
        rows.reverse()
    else:
        strata["padchest_gr/p1"] = "indeterminate"
    before = deepcopy((rows, contract, provenance, strata))
    with pytest.raises(identity.IdentityError, match="^IDENTITY_PROVENANCE_CLOSURE_REFUSED$"):
        identity.project_identity(rows, mode="synthetic_fixture", contract=contract, provenance=provenance,
                                  validation_strata=strata)
    assert (rows, contract, provenance, strata) == before


@pytest.mark.parametrize("field,value", [
    ("schema", "PRIVATE_SCHEMA"), ("scope", "production"), ("attribution", "SOURCE_AUTHORITY"),
    ("source_rows", True), ("source_rows", 1.0), ("source_rows", 2),
    ("payload_bytes", True), ("payload_bytes", 54.0), ("payload_bytes", 55),
    ("payload_sha256", "0" * 64), ("field_contract_sha256", "1" * 64),
    ("validation_strata_sha256", "2" * 64), ("extra", "PRIVATE_VALUE"),
    ("payload_sha256", None),
])
def test_provenance_has_exact_keys_types_counts_and_all_three_pins(field, value):
    rows = [row("01", "001", "0001")]
    contract = identity.generated_contract()
    provenance = identity.generated_provenance(rows, contract)
    provenance[field] = value
    with pytest.raises(identity.IdentityError, match="^IDENTITY_PROVENANCE_CLOSURE_REFUSED$") as error:
        identity.project_identity(rows, mode="synthetic_fixture", contract=contract, provenance=provenance)
    assert "PRIVATE_" not in str(error.value)
    provenance = identity.generated_provenance(rows, contract)
    del provenance["attribution"]
    with pytest.raises(identity.IdentityError, match="^IDENTITY_PROVENANCE_CLOSURE_REFUSED$"):
        identity.project_identity(rows, mode="synthetic_fixture", contract=contract, provenance=provenance)


@pytest.mark.parametrize("field,value", [
    ("fields", {"study": "StudyID", "image": "i", "patient": "p", "official_split": "partition"}),
    ("fields", {"study": "s", "image": "i", "patient": "s", "official_split": "partition"}),
    ("fields", {"study": "s", "image": "i", "patient": "p"}),
    ("official_split_vocabulary", ["train", "valid", "test"]),
    ("official_split_vocabulary", ["test", "validation", "train"]),
    ("identifier_type", "integer_or_string"), ("string_normalization", "NFC"),
    ("split_mapping", {"valid": "validation"}), ("study_image_cardinality", "many_to_many"),
    ("source_row_cardinality", "deduplicate_and_forget"), ("max_identifier_bytes", 1024.0),
    ("max_rows", True), ("scope", "source_authenticated"), ("extra", "PRIVATE_CONTRACT"),
])
def test_repinning_an_unknown_contract_does_not_authenticate_or_adopt_it(field, value):
    rows = [row()]
    contract = identity.generated_contract()
    contract[field] = value
    provenance = identity.generated_provenance(rows, contract)
    with pytest.raises(identity.IdentityError, match="^IDENTITY_FIELD_CONTRACT_REFUSED$"):
        identity.project_identity(rows, mode="synthetic_fixture", contract=contract, provenance=provenance)


@pytest.mark.parametrize("kind", ["string_subclass", "dict_subclass", "stratum_subclass"])
def test_exact_string_and_row_types_exclude_subclasses(kind):
    class Text(str):
        pass

    class Record(dict):
        pass

    if kind == "stratum_subclass":
        with pytest.raises(identity.IdentityError, match="^IDENTITY_VALIDATION_STRATA_REFUSED$"):
            project([row(partition="validation")], strata={"padchest_gr/patient": Text("positive")})
    else:
        source = row()
        if kind == "string_subclass":
            source["s"] = Text("study")
        else:
            source = Record(source)
        result = project([source])
        assert_partition(result, invalid=1)
        assert_withheld(result)


def test_aggregate_report_has_a_fixed_private_schema_and_no_split_or_subrole_census():
    result = project([row("PRIVATE_STUDY", "PRIVATE_IMAGE", "PRIVATE_PATIENT", "validation")])
    assert set(result.report) == {
        "schema", "scope", "status", "total_rows", "row_classes", "diagnostics",
        "diagnostic_counts_overlap", "projected_identities", "projected_source_rows",
        "repeated_rows_conserved", "unique_studies", "unique_images", "unique_patients",
        "index_available", "validation_subroles", "split_recipe_sha256", "generated_input_closure",
        "accepted", "source_authenticated", "read_authorized", "upload_authorized",
        "real_input_acceptance", "remaining_requirements",
    }
    assert result.report["schema"] == "cxr_audit.generated_identity_inspection/1"
    assert result.report["scope"] == "generated_only"
    assert result.report["status"] == "GENERATED_PROJECTION_ONLY"
    assert result.report["index_available"] is True
    assert_nonadmitting(result.report)
    for rows in (
        [row("../PRIVATE_STUDY", "PRIVATE_IMAGE", "PRIVATE_PATIENT", "validation")],
        [row("PRIVATE_STUDY", "PRIVATE_IMAGE", "PRIVATE_PATIENT"),
         row("PRIVATE_STUDY", "PRIVATE_IMAGE_2", "PRIVATE_PATIENT_2"),
         {"s": "PRIVATE_INCOMPLETE", "label": "PRIVATE_LABEL"}],
    ):
        encoded = json.dumps(project(rows).report, sort_keys=True)
        assert "PRIVATE_" not in encoded


def test_explicit_allocation_reuses_the_configured_recipe_and_refuses_policy_failure(monkeypatch):
    allocator = splits.assign_validation_subroles
    policy = split_policy.load_split_policy()
    seen = []

    def allocate(patients, salt=None):
        seen.append((deepcopy(patients), salt))
        return allocator(patients, salt=salt)

    monkeypatch.setattr(identity, "assign_validation_subroles", allocate)
    strata = {"padchest_gr/patient": "positive"}
    result = project([row(partition="validation")], strata=strata)
    assert seen == [(strata, "validation-v3|")]
    assert result.report["split_recipe_sha256"] == policy.sha256

    def broken_policy():
        raise ValueError("PRIVATE_POLICY_PATH PRIVATE_POLICY_VALUE")

    monkeypatch.setattr(identity, "load_split_policy", broken_policy)
    with pytest.raises(identity.IdentityError, match="^IDENTITY_REGISTERED_RECIPE_REFUSED$"):
        project([row(partition="validation")], strata=strata)


def test_missing_mode_refuses_before_any_input_path_or_code_access(monkeypatch):
    class Untouchable:
        def __deepcopy__(self, memo):
            pytest.fail("Missing mode inspected caller input")

        def __fspath__(self):
            pytest.fail("Missing mode inspected a path")

    def forbidden(*args, **kwargs):
        pytest.fail("Missing mode reached projection, input, path, or code access")

    monkeypatch.setattr(identity, "_project_identity", forbidden)
    monkeypatch.setattr(identity, "load_split_policy", forbidden)
    monkeypatch.setattr(identity, "_directory", forbidden)
    monkeypatch.setattr(identity.os, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(stage_start, "git_state", forbidden)
    bomb = Untouchable()
    with pytest.raises(TypeError, match="required keyword-only argument: 'mode'"):
        identity.project_identity(bomb, contract=bomb, provenance=bomb, validation_strata=bomb)


@pytest.mark.parametrize("mode", ["production", "unknown", None, True])
def test_production_and_unknown_modes_refuse_before_any_path_code_or_input_access(monkeypatch, mode):
    class Untouchable:
        def __deepcopy__(self, memo):
            pytest.fail("Refused mode inspected caller input")

        def __fspath__(self):
            pytest.fail("Refused mode inspected a path")

    def forbidden(*args, **kwargs):
        pytest.fail("Refused mode accessed code, source, or generated inputs")

    monkeypatch.setattr(identity, "_fixture", forbidden)
    monkeypatch.setattr(identity, "_directory", forbidden)
    monkeypatch.setattr(stage_start, "git_state", forbidden)
    bomb = Untouchable()
    with pytest.raises(identity.IdentityError, match="^IDENTITY_PRODUCTION_ACTIVATION_HELD$"):
        identity.project_identity(bomb, contract=bomb, provenance=bomb, validation_strata=bomb, mode=mode)
    with pytest.raises(identity.IdentityError, match="^IDENTITY_PRODUCTION_ACTIVATION_HELD$"):
        identity.produce_identity_inspection(mode=mode, case=bomb, out=bomb, code_execution=bomb)


@pytest.mark.parametrize("case,total,classes,projected,repeated,subroles", [
    ("repeated_rows", 3, (0, 0, 3), 2, 1, "GENERATED_RECIPE_EXERCISED_NOT_AUTHENTICATED"),
    ("opaque_identity", 2, (0, 0, 2), 2, 0, "GENERATED_RECIPE_EXERCISED_NOT_AUTHENTICATED"),
    ("conflicting_identity", 4, (0, 3, 1), 0, 0, "WITHHELD_IDENTITY_UNRESOLVED"),
    ("missing_strata", 3, (0, 0, 3), 2, 1, "PENDING_EXPLICIT_DEVELOPMENT_STRATA"),
])
def test_generated_publication_contains_only_aggregate_reports_and_retains_pending(
    tmp_path, execution, case, total, classes, projected, repeated, subroles,
):
    out = tmp_path / "identity-result"
    report = identity.produce_identity_inspection(mode="synthetic_fixture", case=case,
                                                  out=out, code_execution=execution)
    assert {p.name for p in out.iterdir()} == {"pending.json", "report.json.pending", "report.json"}
    assert json.loads((out / "report.json").read_bytes()) == report
    assert (out / "report.json.pending").read_bytes() == (out / "report.json").read_bytes()
    assert (out / "report.json").stat().st_nlink == 2
    assert json.loads((out / "pending.json").read_bytes())["status"] == "INCOMPLETE_GENERATED_IDENTITY_ATTEMPT"
    assert report["stage"] == "S01"
    assert report["total_rows"] == total
    assert report["row_classes"] == dict(zip(("invalid", "identity_conflict", "locally_consistent"), classes, strict=True))
    assert report["projected_identities"] == projected
    assert report["repeated_rows_conserved"] == repeated
    assert report["validation_subroles"] == subroles
    assert_nonadmitting(report)
    encoded = (out / "report.json").read_text()
    assert all(value not in encoded for value in (
        "generated-study-01", "generated-image-01", "generated-patient-01", "../opaque/", str(out),
    ))


@pytest.mark.parametrize("missing", ["case", "out", "code_execution", "unknown_case", "wrong_stage"])
def test_generated_options_refuse_before_code_or_output_access(tmp_path, execution, monkeypatch, missing):
    options = {"mode": "synthetic_fixture", "case": "repeated_rows",
               "out": tmp_path / "unused", "code_execution": execution}
    if missing == "unknown_case":
        options["case"] = "PRIVATE_UNKNOWN_CASE"
    elif missing == "wrong_stage":
        options["code_execution"] = stage_start.CodeExecution("S02", "generated-identity", "a" * 40)
    else:
        options[missing] = None
    monkeypatch.setattr(identity, "_directory", lambda *a: pytest.fail("Invalid options accessed paths"))
    monkeypatch.setattr(stage_start, "git_state", lambda *a: pytest.fail("Invalid options accessed code"))
    with pytest.raises(identity.IdentityError, match="^IDENTITY_GENERATED_ONLY_OPTIONS_REQUIRED$"):
        identity.produce_identity_inspection(**options)
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_existing_target_is_never_reused_or_overwritten(tmp_path, execution, kind):
    out = tmp_path / "existing"
    if kind == "file":
        out.write_bytes(b"PRIVATE_EXISTING_TARGET")
        sentinel = out
    else:
        out.mkdir()
        sentinel = out / "sentinel"
        sentinel.write_bytes(b"PRIVATE_EXISTING_TARGET")
    with pytest.raises(identity.IdentityError, match="^IDENTITY_OUTPUT_EXISTS$"):
        identity.produce_identity_inspection(mode="synthetic_fixture", case="repeated_rows",
                                             out=out, code_execution=execution)
    assert sentinel.read_bytes() == b"PRIVATE_EXISTING_TARGET"
    if kind == "directory":
        assert {p.name for p in out.iterdir()} == {"sentinel"}


@pytest.mark.parametrize("part", ["train", "validation", "validation_select", "validation_gate", "test",
                                 "RSNA", "MIMIC", "data", "archive", "ckpt", "secrets", "credentials"])
def test_sealed_or_restricted_output_paths_refuse_before_directory_access(tmp_path, execution, monkeypatch, part):
    out = tmp_path / part / "identity-result"
    monkeypatch.setattr(identity, "_directory", lambda *a: pytest.fail("Sealed output directory accessed"))
    with pytest.raises(identity.IdentityError, match="^IDENTITY_OUTPUT_PATH_REFUSED$"):
        identity.produce_identity_inspection(mode="synthetic_fixture", case="repeated_rows",
                                             out=out, code_execution=execution)
    assert not (tmp_path / part).exists()


def test_output_inside_code_is_refused_before_any_attempt_is_created(execution, monkeypatch):
    out = Path(identity.__file__).resolve().parents[3] / "identity-output-must-not-exist"
    monkeypatch.setattr(identity, "_directory", lambda *a: pytest.fail("Code output directory accessed"))
    with pytest.raises(identity.IdentityError, match="^IDENTITY_OUTPUT_INSIDE_CODE_REFUSED$"):
        identity.produce_identity_inspection(mode="synthetic_fixture", case="repeated_rows",
                                             out=out, code_execution=execution)
    assert not out.exists()


@pytest.mark.parametrize("after_link", [False, True])
def test_failed_publication_keeps_pending_and_failure_without_exposing_native_values(
    tmp_path, execution, monkeypatch, after_link,
):
    out = tmp_path / "incomplete-result"
    link = identity.os.link

    def fail(*args, **kwargs):
        if after_link:
            link(*args, **kwargs)
        raise OSError("PRIVATE_NATIVE_PATH PRIVATE_NATIVE_VALUE")

    monkeypatch.setattr(identity.os, "link", fail)
    with pytest.raises(identity.IdentityError, match="^IDENTITY_PRIVATE_OPERATION_REFUSED$"):
        identity.produce_identity_inspection(mode="synthetic_fixture", case="repeated_rows",
                                             out=out, code_execution=execution)
    assert (out / "pending.json").is_file()
    assert (out / "report.json.pending").is_file()
    assert (out / "report.json").exists() is after_link
    assert json.loads((out / "failure.json").read_bytes()) == {
        "status": "INCOMPLETE_REFUSED", "reason": "IDENTITY_PRIVATE_OPERATION_REFUSED",
    }
    failure_text = (out / "failure.json").read_text()
    assert "PRIVATE_NATIVE_PATH" not in failure_text
    assert "PRIVATE_NATIVE_VALUE" not in failure_text
    if after_link:
        assert (out / "report.json").read_bytes() == (out / "report.json.pending").read_bytes()


def test_code_drift_after_staging_preserves_an_incomplete_attempt(tmp_path, execution, monkeypatch):
    out = tmp_path / "code-drift"

    def check(self):
        if (out / "report.json.pending").exists():
            raise PermissionError("PRIVATE_CHANGED_CODE")

    monkeypatch.setattr(stage_start.CodeExecution, "require_unchanged", check)
    with pytest.raises(identity.IdentityError, match="^IDENTITY_PRIVATE_OPERATION_REFUSED$"):
        identity.produce_identity_inspection(mode="synthetic_fixture", case="repeated_rows",
                                             out=out, code_execution=execution)
    assert (out / "pending.json").is_file() and (out / "report.json.pending").is_file()
    assert (out / "failure.json").is_file() and not (out / "report.json").exists()


@pytest.mark.parametrize("extra", [
    ["--binding", "PRIVATE_SOURCE_PATH"], ["--data-root", "PRIVATE_SOURCE_PATH"],
    ["--schema-only"], ["--unit-size", "1"], ["--header-case", "stored_lf"],
    ["--inspect-zip-header", "synthetic_fixture"], ["--witness-case", "ordered_pair"],
])
def test_S01_generated_route_rejects_mixed_options_before_io(tmp_path, monkeypatch, capsys, extra):
    out = tmp_path / "unused-cli-output"

    def forbidden(*args, **kwargs):
        pytest.fail("Mixed S01 options reached code or identity I/O")

    monkeypatch.setattr(stage_start, "git_state", forbidden)
    monkeypatch.setattr(identity, "produce_identity_inspection", forbidden)
    assert cli.main(["S01", "--run-id", "generated-identity", "--inspect-source-identity", "synthetic_fixture",
                     "--identity-case", "repeated_rows", "--out", str(out), *extra]) == 4
    assert "PRIVATE_SOURCE_PATH" not in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("kind", ["empty", "tuple", "mapping", "null", "over_limit", "at_limit"])
def test_row_container_type_and_explicit_limit_never_truncate_input(kind):
    rows = {"empty": [], "tuple": (), "mapping": {}, "null": None}.get(kind)
    if kind in ("over_limit", "at_limit"):
        rows = [row()] * (10_001 if kind == "over_limit" else 10_000)
    if kind == "at_limit":
        result = project(rows)
        assert_partition(result, consistent=10_000)
        assert len(result.index_rows) == 1
        assert result.index_rows[0].source_rows == 10_000
        assert result.report["repeated_rows_conserved"] == 9_999
    else:
        with pytest.raises(identity.IdentityError, match="^IDENTITY_ROW_LIMIT_REFUSED$"):
            project(rows)


def test_recipe_pin_drift_refuses_instead_of_blessing_a_mixed_configuration(monkeypatch):
    policy = split_policy.load_split_policy()
    reads = []

    def drifting_policy():
        reads.append(None)
        return policy if len(reads) == 1 else replace(policy, sha256="0" * 64)

    monkeypatch.setattr(identity, "load_split_policy", drifting_policy)
    with pytest.raises(identity.IdentityError, match="^IDENTITY_REGISTERED_RECIPE_DRIFT$"):
        project([row(partition="validation")], strata={"padchest_gr/patient": "positive"})


def test_S01_production_refuses_before_code_or_path_io(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Production CLI accessed code, paths, or generated inputs")

    monkeypatch.setattr(stage_start, "git_state", forbidden)
    monkeypatch.setattr(identity, "_directory", forbidden)
    monkeypatch.setattr(identity, "_fixture", forbidden)
    assert cli.main(["S01", "--inspect-source-identity", "production"]) == 4
    assert "IDENTITY_PRODUCTION_ACTIVATION_HELD" in capsys.readouterr().err


def test_S01_generated_route_publishes_the_nonadmitting_identity_report(tmp_path, execution, capsys):
    out = tmp_path / "cli-identity-result"
    assert cli.main(["S01", "--run-id", "generated-identity", "--inspect-source-identity", "synthetic_fixture",
                     "--identity-case", "repeated_rows", "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_bytes())
    assert report["schema"] == "cxr_audit.generated_identity_inspection/1"
    assert report["total_rows"] == 3 and report["projected_source_rows"] == 3
    assert report["repeated_rows_conserved"] == 1
    assert_nonadmitting(report)
    output = capsys.readouterr()
    assert "generated-patient-01" not in output.out + output.err


@pytest.mark.parametrize("extra", [
    {"inspect_source_identity": "synthetic_fixture"}, {"identity_case": "repeated_rows"},
])
@pytest.mark.parametrize("legacy", ["membership", "header", "structure"])
def test_legacy_isolated_modes_keep_their_typed_refusal_before_any_identity_io(monkeypatch, extra, legacy):
    from cxr_audit.data import membership_capture as n4
    from cxr_audit.data import padchest_gr, release_structure, zip_header

    def forbidden(*args, **kwargs):
        pytest.fail("Mixed mode reached code, source, fixture or publication I/O")

    monkeypatch.setattr(padchest_gr, "require_clean_checkout", forbidden)
    monkeypatch.setattr(identity, "produce_identity_inspection", forbidden)
    monkeypatch.setattr(n4, "produce_membership_witness", forbidden)
    monkeypatch.setattr(zip_header, "produce_header_inspection", forbidden)
    monkeypatch.setattr(release_structure, "inspect_release_structure", forbidden)
    options = {"out": "PRIVATE_OUTPUT", "run_id": "generated-mixed"}
    if legacy == "membership":
        options.update(membership_witness="synthetic_fixture", witness_case="ordered_pair")
        error, reason = n4.MembershipCaptureError, "N4_GENERATED_ONLY_OPTIONS_REQUIRED"
    elif legacy == "header":
        options.update(inspect_zip_header="synthetic_fixture", header_case="stored_lf")
        error, reason = zip_header.HeaderError, "HEADER_GENERATED_ONLY_OPTIONS_REQUIRED"
    else:
        options.update(inspect_release_structure="header", source_receipt="PRIVATE_RECEIPT",
                       source_receipt_sha256="a" * 64, data_root="PRIVATE_SOURCE")
        error, reason = release_structure.ReleaseStructureError, "STRUCTURE_OPTIONS_REFUSED"
    with pytest.raises(error, match="^" + reason + "$"):
        padchest_gr.cohort_build(**options, **extra)
