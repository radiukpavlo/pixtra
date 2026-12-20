"""Synthetic tests of s14b (PI FINAL 20261118-1337 item 2): the information-only aggregate comparison of the pilot 01
and rebuilt CheXmask train subsets, and its call in run_prelim_cpu.sh. No real data: two small synthetic parquets."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PILOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PILOT / "steps"), str(PILOT)]
import s14b_chexmask_subset_compare as S14B
from cxr_pilot import prelim_schema as PS

IDS = [f"img_{i:03d}_secret.png" for i in range(6)]
RLE = [f"{i * 7} 13 {i * 11} 5" for i in range(6)]


def frame(order=None, **over):
    df = pd.DataFrame({"ImageID": IDS, "dice_rca_mean": np.linspace(0.8, 0.9, 6), "rle_left": RLE,
                       "rle_right": RLE[::-1], "rle_heart": RLE, "height": [512] * 6, "width": [480] * 6})
    for k, v in over.items():
        df[k] = v
    return df.iloc[order].reset_index(drop=True) if order is not None else df


@pytest.fixture
def env(tmp_path):
    (tmp_path / "pilot01").mkdir()
    (tmp_path / "cache").mkdir()
    cfg = tmp_path / "prelim01.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"pilot01_cache": str(tmp_path / "pilot01"), "cache": str(tmp_path / "cache"),
                                             "results": str(tmp_path / "results")}}), encoding="utf-8")
    return tmp_path, cfg


def write(env, a, b):
    root, _cfg = env
    if a is not None:
        a.to_parquet(root / "pilot01" / S14B.SUBSET, index=False)
    if b is not None:
        b.to_parquet(root / "cache" / S14B.SUBSET, index=False)


def run(env, capsys):
    root, cfg = env
    rc = S14B.main(["--s03-config", str(cfg)])
    out = capsys.readouterr().out
    path = root / "results" / S14B.OUT_NAME
    return rc, out, (json.loads(path.read_text(encoding="utf-8")) if path.exists() else None), path


def no_values_leak(out, text):
    for v in IDS + RLE:
        assert v not in out and v not in text


def test_identical_files_are_equal_everywhere(env, capsys):
    write(env, frame(), frame())
    rc, out, res, path = run(env, capsys)
    assert rc == 0 and all(res["equal"].values()) and res["image_ids"] == {"n_shared": 6, "n_only_pilot01": 0,
                                                                         "n_only_rebuilt": 0}
    PS.validate_result(res)
    lines = [ln for ln in out.splitlines() if ln.startswith(S14B.LINE)]
    assert len(lines) == 1 and json.loads(lines[0][len(S14B.LINE):])["equal"]["content_sha256"] is True
    no_values_leak(out, path.read_text(encoding="utf-8"))


def test_row_and_column_order_do_not_change_the_content_hash(env, capsys):
    b = frame(order=[5, 3, 1, 0, 2, 4])[["width", "rle_heart", "ImageID", "height", "rle_right", "rle_left",
                                        "dice_rca_mean"]]
    write(env, frame(), b)
    rc, _out, res, _p = run(env, capsys)
    assert rc == 0 and res["equal"]["content_sha256"] and res["equal"]["content_sha256_common_columns"]
    assert not res["equal"]["column_order"] and res["equal"]["column_set"] and not res["equal"]["file_sha256"]


def test_a_value_dtype_or_column_difference_is_information_only(env, capsys):
    b = frame(height=[512.0] * 6).drop(columns=["rle_heart"])
    b.loc[2, "rle_left"] = "1 1"
    write(env, frame(), b)
    rc, out, res, path = run(env, capsys)
    assert rc == 0
    eq = res["equal"]
    assert not eq["dtypes"] and not eq["column_set"] and not eq["content_sha256"] and not eq["content_sha256_common_columns"]
    assert eq["n_rows"] and res["common_columns"] == ["ImageID", "dice_rca_mean", "height", "rle_left", "rle_right", "width"]
    assert res["files"]["rebuilt"]["dtypes"]["height"] == "float64"
    no_values_leak(out, path.read_text(encoding="utf-8"))


def test_row_count_and_id_differences_are_counted(env, capsys):
    b = pd.concat([frame().iloc[1:], frame().iloc[[0]].assign(ImageID="img_new_secret.png")], ignore_index=True)
    write(env, frame(), b)
    rc, out, res, path = run(env, capsys)
    assert rc == 0 and res["image_ids"] == {"n_shared": 5, "n_only_pilot01": 1, "n_only_rebuilt": 1}
    assert "img_new_secret.png" not in path.read_text(encoding="utf-8") and "img_new_secret" not in out


@pytest.mark.parametrize("case", ["missing_pilot01", "missing_rebuilt", "no_imageid", "output_exists", "unreadable"])
def test_fail_closed_writes_nothing(env, capsys, case):
    root, _cfg = env
    if case == "missing_pilot01":
        write(env, None, frame())
    elif case == "missing_rebuilt":
        write(env, frame(), None)
    elif case == "no_imageid":
        write(env, frame().rename(columns={"ImageID": "image"}), frame())
    elif case == "unreadable":
        write(env, None, frame())
        (root / "pilot01" / S14B.SUBSET).write_bytes(b"not a parquet")
    else:
        write(env, frame(), frame())
        (root / "results").mkdir()
        (root / "results" / S14B.OUT_NAME).write_text("{}", encoding="utf-8")
    rc, out, res, _p = run(env, capsys)
    code = {"missing_pilot01": "MISSING_PILOT01", "missing_rebuilt": "MISSING_REBUILT", "no_imageid": "NO_IMAGEID_COLUMN",
            "output_exists": "OUTPUT_EXISTS", "unreadable": "UNREADABLE_PILOT01"}[case]
    assert rc == 2 and out.strip() == S14B.STOP + code
    assert res is None or res == {}


def test_prelim01_config_points_at_both_files():
    paths = yaml.safe_load((PILOT / "configs" / "prelim01.yaml").read_text(encoding="utf-8"))["paths"]
    assert paths["pilot01_cache"] == "/cache/pilot01" and paths["cache"] == "/artifacts/prelim01/cache"
    assert paths["results"] == "/artifacts/prelim01/results"


def test_wrapper_runs_s14b_once_before_the_per_cell_steps_only_on_the_flag():
    text = (PILOT / "run_prelim_cpu.sh").read_text(encoding="utf-8")
    i = text.index('case "${PRELIM_CHEXMASK_COMPARE:-0}" in')
    assert text.index('s14_trainonly_extract.py" --verify') < i < text.index('if [ "$AGG_ONLY" -eq 0 ]; then')
    block = text[i:text.index("esac", i)]
    assert block.count("s14b_chexmask_subset_compare.py") == 1 and '[ "$AGG_ONLY" -eq 0 ] ||' in block
    assert "0) ;;" in block and '*) die "PRELIM_CHEXMASK_COMPARE must be 0 or 1"' in block
    assert text.count("s14b_chexmask_subset_compare.py") == 1
    bash = usable_bash()
    r = subprocess.run([bash, "-n", str(PILOT / "run_prelim_cpu.sh")], capture_output=True, check=False)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-300:]


def usable_bash() -> str:
    """A real bash for the syntax check: CXR_TEST_BASH if set; on Windows Git Bash only (never the System32 WSL shim,
    which needs a WSL distro); elsewhere bash on PATH. No usable bash fails the test with a clear message."""
    env = os.environ.get("CXR_TEST_BASH")
    if env:
        cands = [env]
    elif os.name == "nt":
        cands = [r"__PIXTRA_DRIVE_ROOT_82179DA17054__\Program Files\Git\bin\bash.exe", r"__PIXTRA_DRIVE_ROOT_82179DA17054__\Program Files\Git\usr\bin\bash.exe"]
    else:
        cands = [shutil.which("bash") or ""]
    for c in cands:
        if c and Path(c).is_file() and "system32" not in c.lower():
            return c
    pytest.fail("no usable bash for the run_prelim_cpu.sh syntax check (set CXR_TEST_BASH to Git Bash on Windows)")
