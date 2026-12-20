"""Recovery edge cases found in the pre-lock review; all tensors are synthetic."""

import pytest
import torch

from cxr_audit.train.checkpoint import load_latest, save_checkpoint, verify_checkpoint


def _save(folder, step):
    return save_checkpoint(folder, step, {"step": step, "weight": torch.tensor([float(step)])})[0]


def test_unreadable_checksum_falls_back_to_previous_checkpoint(tmp_path):
    _save(tmp_path, 100)
    newest = _save(tmp_path, 200)
    newest.with_name(newest.name + ".sha256").write_bytes(b"\xff\xfe\x00")

    state, info = load_latest(tmp_path)

    assert state["step"] == 100
    assert info["which"] == "previous"
    assert info["rejected"] == [newest.name]


def test_save_after_fallback_retains_two_verified_checkpoints(tmp_path):
    previous = _save(tmp_path, 100)
    damaged = _save(tmp_path, 200)
    damaged.write_bytes(b"interrupted write")
    state, _ = load_latest(tmp_path)
    assert state["step"] == 100

    # A resumed run can save before it reaches the step of the damaged checkpoint.
    resumed = _save(tmp_path, 150)
    assert verify_checkpoint(previous) is not None
    assert verify_checkpoint(resumed) is not None

    resumed.write_bytes(b"another power cut")
    state, _ = load_latest(tmp_path)
    assert state["step"] == 100


@pytest.mark.parametrize("keep", [0, -1])
def test_invalid_retention_is_rejected_before_writing(tmp_path, keep):
    with pytest.raises(ValueError, match="keep"):
        save_checkpoint(tmp_path, 1, {"weight": torch.ones(1)}, keep=keep)
    assert not list(tmp_path.iterdir())
