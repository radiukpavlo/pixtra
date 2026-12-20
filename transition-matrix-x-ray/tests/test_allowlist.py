"""CPE-CXR-1 upload allowlist (ADR-0004 decisions 10-11, amended by decisions 31 and 35)."""
from __future__ import annotations

import pytest
from conftest import require_module

allowlist = require_module("cxr_audit.cloud.allowlist")
SHA = "a" * 64


def item(dataset="padchest_gr", partition="train", kind="canvas", path="canvases_512.npy"):
    return {"dataset": dataset, "partition": partition, "kind": kind, "path": path, "sha256": SHA, "bytes": 10}


def check(rows, destination="modal"):
    return allowlist.validate_upload_manifest(rows, destination)


@pytest.mark.parametrize("destination", ["modal"])
def test_padchest_training_side_is_allowed_only_to_modal(destination):
    out = check([item(), item(partition="validation_select", kind="labels", path="labels.csv"),
                 item(kind="manifest", path="manifest.parquet")], destination=destination)
    assert [i.kind for i in out] == ["canvas", "labels", "manifest"]


@pytest.mark.parametrize("destination", ["modal", "colab_drive"])
@pytest.mark.parametrize("partition", ["validation_gate", "test", "external_rsna", "external_mimic"])
def test_sealed_padchest_partitions_are_refused(partition, destination):
    with pytest.raises(allowlist.CloudPolicyError):
        check([item(partition=partition)], destination=destination)


@pytest.mark.parametrize("destination", ["colab", "colab_drive", "drive", "google_drive", "s3"])
def test_only_the_two_named_destinations(destination):
    with pytest.raises(allowlist.CloudPolicyError, match="unknown destination"):
        check([item()], destination=destination)


@pytest.mark.parametrize("dataset", ["mimic", "mimic_cxr_jpg", "MIMIC-CXR", "chest_imagenome", "ms_cxr"])
@pytest.mark.parametrize("destination", ["modal", "colab_drive"])
def test_mimic_is_always_refused(dataset, destination):
    with pytest.raises(allowlist.CloudPolicyError, match="workstation only"):
        check([item(dataset=dataset)], destination=destination)


def test_rsna_is_refused():
    with pytest.raises(allowlist.CloudPolicyError):
        check([item(dataset="rsna", partition="external_rsna")])


@pytest.mark.parametrize("kind,path", [("canvas", "chexpert_384.npy"), ("labels", "chexpert_labels.csv"),
                                       ("manifest", "chexpert_manifest.json"), ("weights", "trunk.pt")])
@pytest.mark.parametrize("dataset", ["chexpert", "CheXpert", "chexpert_v1_0"])
@pytest.mark.parametrize("destination", ["modal", "colab_drive"])
def test_chexpert_data_never_leave_the_workstation(dataset, kind, path, destination):
    with pytest.raises(allowlist.CloudPolicyError, match="stay on the workstation"):
        check([item(dataset=dataset, kind=kind, path=path)], destination=destination)


def test_pretrained_trunk_weights_go_only_as_weights():
    trunk = item(dataset="pretrained_trunk", partition="chexpert_s05", kind="weights",
                 path="convnext_tiny_seed17_trunk.safetensors")
    assert check([trunk])[0].kind == "weights"
    with pytest.raises(allowlist.CloudPolicyError):
        check([trunk], destination="colab_drive")
    with pytest.raises(allowlist.CloudPolicyError):
        check([{**trunk, "kind": "canvas", "path": "x.npy"}])            # no data under the weights key
    with pytest.raises(allowlist.CloudPolicyError):
        check([item(kind="weights", path="w.pt")])                        # no weights under a data key


@pytest.mark.parametrize("kind,path", [("original_image", "x.png"), ("report_text", "reports.json"),
                                       ("canvas", "image.png"), ("labels", "labels.json"), ("b_table", "B.parquet")])
def test_only_derived_canvas_label_and_manifest_files(kind, path):
    with pytest.raises(allowlist.CloudPolicyError):
        check([item(kind=kind, path=path)])


def test_malformed_and_empty_manifests_are_refused():
    with pytest.raises(allowlist.CloudPolicyError):
        check([])
    with pytest.raises(allowlist.CloudPolicyError):
        check([{**item(), "sha256": "XYZ"}])
    with pytest.raises(allowlist.CloudPolicyError):
        check([{"dataset": "padchest_gr"}])
    with pytest.raises(allowlist.CloudPolicyError):
        check([item(), item()])                          # duplicate paths
    with pytest.raises(allowlist.CloudPolicyError):
        check([item()], destination="s3")
