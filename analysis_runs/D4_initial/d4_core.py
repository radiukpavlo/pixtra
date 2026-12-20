"""D4 extraction/cohort core; preparation only, never executed here.

This file has no CLI, filesystem access, checkpoint loading, data loading, source
imports, output writes, scheduler, or launch path. A separately authorized root
runner must admit and hash every input, resolve the exact frozen namespaces, and
provide the already restored retained classifier and aligned arrays/loaders.
Those prerequisites are specified in D4_STATIC_DESIGN.md. Nothing in this file
is an approval token or an implementation qualification.

`np`, `torch`, `train`, `heads`, and `analysis` are injected, pinned namespaces.
No classifier training, calibration fit, optional diagnostic, or new recipe is
performed. All new transition fitting delegates to frozen fit_transition.
"""


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _state_fingerprint(model):
    """Internal no-mutation check; caller separately verifies checkpoint bytes."""
    import hashlib

    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(value.dtype).encode("ascii") + b"\0")
        digest.update(str(tuple(value.shape)).encode("ascii") + b"\0")
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def extract_control_position(
    *, model, batches, device, imaging, saved_a32, saved_probs, temperatures,
    np, torch, train, heads, width_head_class,
):
    """Return A512 in canonical train-row order from ONE retained control fold.

    Caller supplies batches from the frozen, unaugmented CanvasRGBSet/loader
    (x, ignored_label, canonical_row_index), the exact saved A32/probs from that
    fold, and its saved select-fitted temperatures. No temperature is fitted.
    Strict bitwise replay is the default: a mismatch stops this proposal. A root
    runner may substitute only a previously authorized numeric-replay policy,
    pinned before outcomes, with residual evidence; never loosen it adaptively.
    """
    n = len(saved_a32)
    h = model.cell.head
    _require(isinstance(h, width_head_class), "retained head type differs")
    _require(model.a_dim == 32 and h.linear.in_features == 32,
             "retained classifier is not width 32")
    _require((heads.GRID_CHANNELS, heads.GRID_MAP_SIZE,
              heads.GRID_POOL, heads.GRID_SIZE) == (32, 16, 4, 4),
             "frozen grid geometry differs")
    _require(saved_a32.shape == (n, 32) and saved_probs.shape == (n, 2),
             "saved control arrays have wrong shape")
    _require(saved_a32.dtype == np.float32, "saved A32 dtype differs")
    _require(np.isfinite(saved_a32).all() and np.isfinite(saved_probs).all(),
             "saved control arrays are not finite")
    temperatures = np.asarray(temperatures, dtype=np.float64)
    _require(temperatures.shape == (2,) and np.isfinite(temperatures).all()
             and (temperatures > 0).all(), "saved temperatures are invalid")

    model.eval()
    model.requires_grad_(False)
    _require(not any(module.training for module in model.modules()),
             "an inference module remains in training mode")
    _require(all(t.dtype == torch.float32 for t in model.state_dict().values()
                 if t.is_floating_point()), "model is not strict FP32")
    before = _state_fingerprint(model)
    a512 = np.empty((n, 512), dtype=np.float32)
    seen = np.zeros(n, dtype=bool)
    checked_grid_recipe = False
    with torch.inference_mode():
        for x, _ignored_label, row in batches:
            r = row.detach().cpu().numpy()
            _require(r.ndim == 1 and np.issubdtype(r.dtype, np.integer),
                     "batch row indices are not integers")
            _require(len(np.unique(r)) == len(r) and ((r >= 0) & (r < n)).all(),
                     "batch row indices repeat or leave the train index")
            _require(not seen[r].any(), "an extraction row was repeated")
            _require(x.dtype == torch.float32 and tuple(x.shape[1:]) == (3, 512, 512),
                     "canvas batch shape or dtype differs")
            x = train.normalise_rgb(x.to(device), imaging["imagenet_mean"],
                                    imaging["imagenet_std"])
            fmap = model.feature_map(x)
            _require(fmap.ndim == 4 and tuple(fmap.shape[-2:]) == (16, 16),
                     "retained trunk geometry differs")
            z = h.relu(h.bn(h.conv(fmap)))
            _require(tuple(z.shape[1:]) == (32, 16, 16),
                     "retained projection geometry differs")
            grid = torch.nn.functional.avg_pool2d(z, kernel_size=4, stride=4)
            spatial = torch.flatten(grid, 1)  # channel, row, column; NO transpose
            pooled = z.mean(dim=(2, 3))        # exact retained classifier A32
            logits = h.linear(pooled)
            if not checked_grid_recipe:
                # Unbound frozen method uses only conv/bn/relu on this same head.
                # It also enforces the frozen 16x16 shape and exact block pool.
                reference = heads.GridBottleneckHead.grid(h, fmap)
                _require(torch.equal(grid, reference), "frozen grid recipe replay differs")
                _require(torch.equal(spatial, torch.flatten(reference, 1)),
                         "frozen flatten order differs")
                checked_grid_recipe = True
            p32 = pooled.float().cpu().numpy()
            out = spatial.float().cpu().numpy()
            raw = logits.double().cpu().numpy()
            probabilities = 1.0 / (1.0 + np.exp(-raw / temperatures))
            _require(np.isfinite(out).all() and np.isfinite(raw).all(),
                     "control map or logits are not finite")
            _require(np.array_equal(p32, saved_a32[r]), "retained A32 replay differs")
            _require(np.array_equal(probabilities, saved_probs[r]),
                     "retained classifier probability replay differs")
            a512[r] = out
            seen[r] = True
    _require(checked_grid_recipe and seen.all(), "canonical train rows are incomplete")
    _require(_state_fingerprint(model) == before, "classifier state changed")
    return np.arange(n), a512


def validate_cohort(*, B, groups, roles, settings, np):
    """Validate roles already assigned upstream; never assign or rebalance them."""
    n = len(B)
    _require(B.ndim == 2 and B.shape[1] == 23, "semantic target shape differs")
    _require(not np.isinf(B).any(), "infinite targets are not admissible missingness")
    _require(np.asarray(groups).shape == (n,), "groups and targets differ in length")
    _require(roles.shape == (n, 5), "exact five frozen role columns required")
    _require(np.isin(roles, ("fit", "select", "gate", "heldout")).all(),
             "unrecognized role")
    _require(((roles == "heldout").sum(axis=1) == 1).all(),
             "each training row must be held out exactly once")
    # Root must reject missing group IDs BEFORE casting groups to string.
    for group in np.unique(groups):
        group_roles = roles[np.asarray(groups) == group]
        _require(all(len(np.unique(group_roles[:, f])) == 1 for f in range(5)),
                 "a detected-duplicate group crosses roles in one fold")
    lambdas = np.asarray(settings["lambdas"], dtype=np.float64)
    _require(lambdas.ndim == 1 and len(lambdas) > 0 and np.isfinite(lambdas).all()
             and (lambdas >= 0).all() and (np.diff(lambdas) > 0).all(),
             "frozen larger-lambda tie rule needs the admitted increasing grid")
    for f in range(5):
        fit, held = roles[:, f] == "fit", roles[:, f] == "heldout"
        _require(fit.any() and held.any(), "empty fit or heldout role")
        _require(len(np.unique(np.asarray(groups)[fit])) >= settings["n_inner"],
                 "too few fit groups for the frozen inner folds")


# The separate d4_run.py owns global replay/reference gates before any fits.
