"""Single-S01-CLI head inventory publication on actual synthetic producer artifacts."""
import json

import pytest
import test_stream1_head_support as source_tests

from cxr_audit import cli
from cxr_audit.data import head_candidates_io as io
from cxr_audit.data import padchest_tables
from cxr_audit.data.padchest_gr import BindingError, load_release
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.stage_start import CodeExecution

release_fixture = source_tests.release_fixture


@pytest.fixture
def built(release_fixture, tmp_path, monkeypatch):
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})
    root, binding, _ = release_fixture
    folder = tmp_path / "source"
    padchest_tables.build_training_tables(load_release(binding, root=root), folder)
    return folder / "B_padchest_gr.manifest.json", tmp_path / "output" / "head_candidate_inventory.json"


def inspect(built, **kwargs):
    source, out = built
    return io.inspect_training_heads(candidate_manifest=source, out=out,
                                     code_execution=CodeExecution("S01", "synthetic-inspection", "a" * 40), **kwargs)


def test_actual_single_cli_writes_only_nonadmitting_inventory(built, capsys):
    source, out = built
    before = source.read_bytes()
    assert cli.main(["cohort-build", "--run-id", "synthetic-heads", "--inspect-heads",
                     "--candidate-manifest", str(source), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["schema"] == "cxr_audit.head_candidate_inventory/1"
    assert report["heads_status"] == "CANDIDATE_NOT_FROZEN" and not report["analysis_eligible"]
    assert not report["frozen_head_file_written"] and source.read_bytes() == before
    assert report["head_order"] == json.loads(before)["head_order"]
    assert report["code_execution"]["scope"] == "code_identity_only"
    assert "sample_id" not in capsys.readouterr().out
    assert not out.with_name("heads.frozen.yaml").exists()


@pytest.mark.parametrize("scope", ["test", "validation_gate", "validation_select", "external_mimic"])
def test_scope_refusal_precedes_table_reads(built, monkeypatch, scope):
    source, out = built
    doc = json.loads(source.read_bytes()); doc["scope"] = scope
    source.write_text(json.dumps(doc))
    monkeypatch.setattr(io.pq, "read_table", lambda *a, **kw: pytest.fail("payload opened before scope gate"))
    with pytest.raises(BindingError, match="before payload"): inspect(built)
    assert not out.exists()


def test_repeated_json_fields_and_raw_parser_text_are_refused(built):
    source, out = built
    source.write_bytes(b'{"stage":"private-synthetic-value",' + source.read_bytes()[1:])
    with pytest.raises(BindingError) as caught: inspect(built)
    assert "private-synthetic-value" not in str(caught.value) and str(source) not in str(caught.value)
    assert not out.exists()


def test_existing_evidence_is_never_overwritten(built):
    _, out = built
    out.parent.mkdir(); out.write_bytes(b"prior evidence")
    with pytest.raises(BindingError, match="new head_candidate"): inspect(built)
    assert out.read_bytes() == b"prior evidence"


def test_hashed_label_corruption_refuses_without_publication(built):
    source, out = built
    (source.parent / "train/Y_padchest_gr.parquet").write_bytes(b"private synthetic bad payload")
    with pytest.raises(BindingError) as caught: inspect(built)
    assert "private synthetic" not in str(caught.value) and not out.exists()


def test_input_drift_before_publication_is_preserved_and_refused(built, monkeypatch):
    source, out = built
    original = io.build_head_candidate_inventory
    def mutate(**kwargs):
        result = original(**kwargs)
        source.write_bytes(source.read_bytes() + b" ")
        return result
    monkeypatch.setattr(io, "build_head_candidate_inventory", mutate)
    with pytest.raises(BindingError): inspect(built)
    assert source.read_bytes().endswith(b" ") and not out.exists()


def test_promoted_descriptor_is_not_a_candidate(built):
    source, out = built
    doc = json.loads(source.read_bytes()); doc["analysis_eligible"] = True
    source.write_text(json.dumps(doc))
    with pytest.raises(BindingError, match="promoted"): inspect(built)
    assert not out.exists()


def test_output_cannot_alias_input_tree_or_frozen_file(built):
    source, _ = built
    for out in (source.parent / "head_candidate_inventory.json", source.parent.parent / "heads.frozen.yaml"):
        with pytest.raises(BindingError): inspect((source, out))
        assert not out.exists()


def test_relationship_and_taxonomy_must_be_paired(built, tmp_path):
    with pytest.raises(BindingError, match="together"):
        inspect(built, category_relationship=tmp_path / "mapping" / "relationship.json")


def test_credential_routes_are_refused_without_opening(built, tmp_path):
    source, out = built
    with pytest.raises(BindingError, match="credential"):
        inspect((tmp_path / ".env" / source.name, out))


def test_single_cli_v2_relationship_checks_captured_table_without_authentication(built, tmp_path):
    from test_stream1_taxonomy_table import fragment, relationship

    from cxr_audit.provenance.hashing import sha256_bytes

    source, out = built
    taxonomy = tmp_path / "taxonomy" / "table.html"
    taxonomy.parent.mkdir()
    taxonomy.write_bytes(fragment())
    relation = taxonomy.with_name("relationship.json")
    relation.write_text(json.dumps(relationship(fragment(), sha256_bytes(source.read_bytes()))))
    assert cli.main(["cohort-build", "--run-id", "synthetic-table-heads", "--inspect-heads",
                     "--candidate-manifest", str(source), "--out", str(out),
                     "--category-relationship", str(relation), "--taxonomy-source", str(taxonomy)]) == 0
    report = json.loads(out.read_text())
    assert report["category_relationship_overlaps"] == [
        {"finding_label": "consolidation", "categories": ["Consolidation", "Other"]}]
    assert any(d["code"] == "CAPTURED_PAPER_TABLE_MEMBERSHIP_MATCHES_NOT_RELEASE_AUTHENTICATED"
               for d in report["diagnostics"])
    assert not report["original_source_authenticated"] and not report["relationship_authenticated"]
    assert not report["frozen_head_file_written"] and not report["analysis_eligible"]
