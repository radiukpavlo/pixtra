"""Synthetic controls: interrupted S05 training, final partial accumulation, and per-image replay."""
import copy

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from cxr_audit.config import load_v4
from cxr_audit.train.checkpoint import load_latest
from cxr_audit.train.pretrain_core import (
    configure_pretraining,
    lr_factor,
    masked_bce,
    optimizer_step,
)
from cxr_audit.train.pretrain_data import epoch_order, intensity_scale
from cxr_audit.train.pretrain_loop import fit_epochs

# Exercise the real recipe schema: a hand-written fixture hid a startup KeyError.
CFG = load_v4("pretraining")


def _model():
    configure_pretraining(17)
    return torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(.3), torch.nn.Linear(5, 2))


def _loader(epoch, position):
    ids = epoch_order(np.arange(11), 17, epoch)[position:]
    x = torch.arange(33, dtype=torch.float32).reshape(11, 3) / 33
    y = (x[:, :2] > .4).float()
    mask = torch.ones_like(y, dtype=torch.bool)
    dataset = TensorDataset(x[ids], y[ids], mask[ids])
    return DataLoader(dataset, batch_size=2, generator=torch.Generator().manual_seed(99))


def _fit(model, folder, *, resume=False, stop=None, monitor=None):
    return fit_epochs(model=model, cfg=CFG, loader_factory=_loader,
                      monitor=monitor or (lambda model, epoch: {"synthetic_epoch": epoch}),
                      n_train=11, microbatch=2, accumulation=4, folder=folder,
                      identity={"synthetic": True}, device=torch.device("cpu"), resume=resume,
                      stop_after_steps=stop)


def _equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("stop", [1, 2, 4])
def test_resume_matches_uninterrupted_optimizer_rng_and_schedule(tmp_path, stop):
    full, split = tmp_path / "full", tmp_path / "split"
    _fit(_model(), full)
    paused = _fit(_model(), split, stop=stop)
    assert paused["status"] == "paused"
    finished = _fit(_model(), split, resume=True)
    assert finished["status"] == "trained" and finished["global_step"] == 6
    left, right = load_latest(full)[0], load_latest(split)[0]
    for key in ("model", "optimizer", "scheduler"):
        _equal(left[key], right[key])
    assert torch.equal(left["rng"]["torch"], right["rng"]["torch"])
    assert left["progress"]["history"] == right["progress"]["history"]


def test_cut_during_monitoring_repeats_monitoring_without_retraining_epoch(tmp_path):
    full, split = tmp_path / "full", tmp_path / "split"
    _fit(_model(), full)

    def cut(model, epoch):
        raise InterruptedError("synthetic power cut during monitoring")

    with pytest.raises(InterruptedError):
        _fit(_model(), split, monitor=cut)
    state, _ = load_latest(split)
    assert state["progress"]["position_in_epoch"] == 11
    _fit(_model(), split, resume=True)
    _equal(load_latest(full)[0]["model"], load_latest(split)[0]["model"])


def test_final_partial_group_uses_actual_microbatch_count_and_masks():
    model = torch.nn.Linear(3, 2)
    reference = copy.deepcopy(model)
    batches = [(torch.ones(n, 3), torch.zeros(n, 2), torch.tensor([[True, False]]).expand(n, -1)) for n in (2, 1)]
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    expected = torch.optim.SGD(reference.parameters(), lr=.1)
    expected.zero_grad()
    sum(masked_bce(reference(x), y, m) / 2 for x, y, m in batches).backward()
    expected.step()
    optimizer_step(model, opt, batches, torch.device("cpu"))
    _equal(model.state_dict(), reference.state_dict())


def test_resume_data_order_and_augmentation_do_not_depend_on_worker_rng():
    ids = np.arange(101)
    order = epoch_order(ids, 17, 1)
    np.random.seed(999)
    assert np.array_equal(order[64:], epoch_order(ids, 17, 1)[64:])
    scales = [intensity_scale(17, 1, int(i), [.95, 1.05]) for i in order]
    assert scales[64:] == [intensity_scale(17, 1, int(i), [.95, 1.05]) for i in order[64:]]
    assert all(.95 <= s <= 1.05 for s in scales)
    assert not np.array_equal(order, epoch_order(ids, 17, 2))


def test_lr_warmup_and_decay_endpoints():
    assert lr_factor(0, 100, .05) == 0
    assert lr_factor(5, 100, .05) == 1
    assert lr_factor(100, 100, .05) == 0


def test_resume_never_silently_starts_from_imagenet(tmp_path):
    with pytest.raises(PermissionError, match="no checkpoint verifies"):
        _fit(_model(), tmp_path, resume=True)
