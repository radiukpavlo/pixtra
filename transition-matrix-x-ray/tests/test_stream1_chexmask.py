"""Synthetic CheXmask source/decoder/frame controls; never opens real masks."""
import csv
import io

import numpy as np
import pytest

from cxr_audit.data.chexmask import (
    DECODER_COMMIT,
    DECODER_FORMAT,
    decode_masks,
    decode_rle,
    load_masks,
)
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.semantics.build_b import extract, synthetic_record


def test_rle_index_and_row_order_are_not_assumed_by_array_shape():
    actual = decode_rle("2 2 6 1", 2, 4)
    np.testing.assert_array_equal(actual, [[False, True, True, False], [False, True, False, False]])


@pytest.mark.parametrize("encoded", ["0 2", "1 0", "1 9", "2 3 4 2", "6 1 2 1", "1", "1.0 2", "-1 2"])
def test_bad_rle_refuses(encoded):
    with pytest.raises(BindingError):
        decode_rle(encoded, 2, 4)


def mask_row():
    return {"ImageID": "synthetic.png", "Dice RCA (Mean)": "0.80", "Height": "3", "Width": "6",
            "Left Lung": "5 2 11 2 17 2", "Right Lung": "1 2 7 2 13 2", "Heart": "6 1 12 1"}


def test_mask_quality_dimension_and_orientation_gates():
    row = mask_row()
    record = decode_masks(row, width=6, height=3, orientation_verified=True)
    assert record["side_check"] == "passed" and len(record["decode_sha256"]) == 64
    assert decode_masks(row, width=7, height=3, orientation_verified=True)["qc_reason"] == "MASK_DIMENSION_MISMATCH"
    assert decode_masks({**row, "Dice RCA (Mean)": ".69"}, width=6, height=3,
                        orientation_verified=True)["qc_reason"] == "MASK_QC_FAIL"
    assert decode_masks(row, width=6, height=3, orientation_verified=False)["side_check"] == "failed"
    assert decode_masks(None, width=6, height=3, orientation_verified=True) is None
    with pytest.raises(BindingError):
        decode_masks({**row, "Dice RCA (Mean)": "nan"}, width=6, height=3, orientation_verified=True)


def test_mask_subset_never_decodes_unselected_records(tmp_path):
    row = mask_row()
    handle = io.StringIO()
    writer = csv.DictWriter(handle, list(row))
    writer.writeheader()
    writer.writerows([row, {**row, "ImageID": "sealed.png", "Left Lung": "DO NOT DECODE"}])
    path = tmp_path / "masks.csv"
    path.write_text(handle.getvalue())
    source = {"path": "masks.csv", "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    decoder = {"commit": DECODER_COMMIT, "format": DECODER_FORMAT, "verified": True}
    selected = load_masks(root=tmp_path, source=source, image_ids={"synthetic.png"}, decoder_binding=decoder)
    assert set(selected) == {"synthetic.png"}
    with pytest.raises(BindingError, match="not verified"):
        load_masks(root=tmp_path, source=source, image_ids={"synthetic.png"}, decoder_binding={})


def test_ctr_uses_maximum_row_width_not_projected_whole_mask_span():
    record = synthetic_record()
    record["meta"].update(image_width=10, image_height=10)
    left, right, heart = (np.zeros((10, 10), dtype=bool) for _ in range(3))
    left[:, 6:] = True
    right[:, :3] = True
    heart[0, 7:9] = True
    heart[1, 8:10] = True
    record["mask_record"] = {"dice_rca_mean": .9, "height": 10, "width": 10, "side_check": "passed",
                             "left": left, "right": right, "heart": heart}
    row, _, _ = extract(record)
    assert row["mask_ctr_proxy"] == .2


@pytest.mark.parametrize("failure", ["duplicate_required", "duplicate_extra", "blank_extra", "padded_extra",
                                      "extra_value", "missing_value", "bad_quote", "bad_utf8"])
def test_ambiguous_mask_csv_refuses_and_restores_parser_limit(tmp_path, failure):
    row = mask_row()
    header, values = list(row), list(row.values())
    if failure == "duplicate_required":
        header.append("Dice RCA (Mean)")
        values.append("0.99")
    elif failure == "duplicate_extra":
        header.extend(["extra", "extra"])
        values.extend(["PRIVATE_SYNTHETIC_SENTINEL", "ignored"])
    elif failure in {"blank_extra", "padded_extra"}:
        header.append("" if failure == "blank_extra" else " extra")
        values.append("PRIVATE_SYNTHETIC_SENTINEL")
    elif failure == "extra_value":
        values.append("PRIVATE_SYNTHETIC_SENTINEL")
    elif failure == "missing_value":
        values.pop()
    handle = io.StringIO(newline="")
    writer = csv.writer(handle)
    writer.writerow(header)
    writer.writerow(values)
    payload = handle.getvalue().encode()
    if failure == "bad_quote":
        payload = (",".join(header) + '\nsynthetic.png,.8,3,6,"PRIVATE_SYNTHETIC_SENTINEL,1 1,2 1\n').encode()
    elif failure == "bad_utf8":
        payload = payload.replace(b"synthetic.png", b"synthetic.png\xffPRIVATE_SYNTHETIC_SENTINEL")
    path = tmp_path / "masks.csv"
    path.write_bytes(payload)
    source = {"path": path.name, "bytes": len(payload), "sha256": sha256_file(path)}
    decoder = {"commit": DECODER_COMMIT, "format": DECODER_FORMAT, "verified": True}
    limit = csv.field_size_limit()
    with pytest.raises(BindingError, match="CheXmask") as error:
        load_masks(root=tmp_path, source=source, image_ids={"synthetic.png"}, decoder_binding=decoder)
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in str(error.value)
    assert str(tmp_path) not in str(error.value)
    assert csv.field_size_limit() == limit and path.read_bytes() == payload


@pytest.mark.parametrize("too_wide", [False, True])
def test_mask_csv_rejects_ragged_unselected_rows(tmp_path, too_wide):
    row = mask_row()
    handle = io.StringIO(newline="")
    writer = csv.writer(handle)
    writer.writerow(list(row))
    writer.writerow(list(row.values()))
    unselected = ["sealed.png", "DO_NOT_INTERPRET", "3", "6", "DO_NOT_DECODE", "1 1", "2 1"]
    writer.writerow(unselected + ["PRIVATE_SYNTHETIC_SENTINEL"] if too_wide else unselected[:-1])
    path = tmp_path / "masks.csv"
    path.write_text(handle.getvalue())
    source = {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    decoder = {"commit": DECODER_COMMIT, "format": DECODER_FORMAT, "verified": True}
    with pytest.raises(BindingError, match="row width"):
        load_masks(root=tmp_path, source=source, image_ids={"synthetic.png"}, decoder_binding=decoder)


def test_mask_csv_preserves_exact_ids_and_rle_with_quoted_unretained_metadata(tmp_path):
    row = {**mask_row(), "ImageID": "00007.png"}
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, [*row, "unused_metadata"])
    writer.writeheader()
    writer.writerow({**row, "unused_metadata": "Synthetic, quoted\nmultiline \u0434\u0430\u043d\u0456"})
    writer.writerow({**row, "ImageID": "sealed.png", "Left Lung": "DO NOT DECODE", "unused_metadata": "ignored"})
    path = tmp_path / "masks.csv"
    path.write_bytes(('\ufeff' + handle.getvalue()).encode())
    source = {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    decoder = {"commit": DECODER_COMMIT, "format": DECODER_FORMAT, "verified": True}
    limit = csv.field_size_limit()
    assert load_masks(root=tmp_path, source=source, image_ids={"00007.png"}, decoder_binding=decoder) == {"00007.png": row}
    assert csv.field_size_limit() == limit
