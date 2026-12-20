"""Synthetic source-parser controls: malformed tables cannot alter verified joins."""
import zipfile

import pytest

from cxr_audit.data.padchest_gr import BindingError, _csv


@pytest.mark.parametrize("zipped", [False, True])
@pytest.mark.parametrize("payload", [
    b"StudyID,StudyID\nsynthetic,PRIVATE_SYNTHETIC_SENTINEL\n",
    b"StudyID,\nsynthetic,PRIVATE_SYNTHETIC_SENTINEL\n",
    b"StudyID, ImageID\nsynthetic,PRIVATE_SYNTHETIC_SENTINEL\n",
    b"StudyID,ImageID\nsynthetic,image,PRIVATE_SYNTHETIC_SENTINEL\n",
    b"StudyID,ImageID\nPRIVATE_SYNTHETIC_SENTINEL\n",
    b'StudyID,ImageID\n"PRIVATE_SYNTHETIC_SENTINEL,image\n',
    b"StudyID,ImageID\nsynthetic,\xffPRIVATE_SYNTHETIC_SENTINEL\n",
    b"StudyID,ImageID\n",
    b"",
])
def test_malformed_csv_refuses_without_echoing_source(tmp_path, zipped, payload):
    path = tmp_path / ("source.zip" if zipped else "source.csv")
    if zipped:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("master.csv", payload)
    else:
        path.write_bytes(payload)
    with pytest.raises(BindingError, match="Source CSV") as error:
        _csv(path, "master.csv" if zipped else None)
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in str(error.value)


@pytest.mark.parametrize("zipped", [False, True])
def test_valid_csv_preserves_quoted_multiline_utf8_and_leading_zero_ids(tmp_path, zipped):
    payload = '\ufeffStudyID,label_group,note\r\n0007,"Synthetic, category","Synthetic line one\nline two"\r\n0008,Opacity,\u0434\u0430\u043d\u0456\r\n'.encode()
    path = tmp_path / ("source.zip" if zipped else "source.csv")
    if zipped:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("master.csv", payload)
    else:
        path.write_bytes(payload)
    assert _csv(path, "master.csv" if zipped else None) == [
        {"StudyID": "0007", "label_group": "Synthetic, category", "note": "Synthetic line one\nline two"},
        {"StudyID": "0008", "label_group": "Opacity", "note": "\u0434\u0430\u043d\u0456"},
    ]
