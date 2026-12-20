"""S15's declared read closure ``ETM_READS`` (schema R11 45ff66d5: section 4.2, R9, R15 and open item O7).

Synthetic files only. The class-M check (R9) in both marker modes, the closure rows and their admission (R15's
classes, the pre-refusal exception only when FROZEN.json exists, class M only in synthetic mode, class R only under
outcome (ii)), the static comparison of the real branch past its refusal, the instrumented reader itself, and the
real-mode tripwire: a real S15 opens only closure (or outcome-(i) gate) files and refuses at
``contract.require_real_input_acceptance``. The instrumented synthetic S15 runs (outcome (i), unchanged outputs, and
the pre-refusal reads) are in tests/test_stageio_e2e.py, which builds the only synthetic run that reaches S15.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import etm_read_audit as audit
import pytest

from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.stageio import evaluation, synthetic
from cxr_audit.stageio.common import DATASET, PRIMARY_SEED
from cxr_audit.stageio.contract import ContractError

CELL = "cnxt_grid"
FIT = "S07-cnxt_grid-s17"
FIXTURE, DEFERRED = synthetic.FREEZE2_FIXTURE, synthetic.FREEZE2_DEFERRED
BOTH, REAL, SYN = ("real", "synthetic"), ("real",), ("synthetic",)
OUT = f"etm/{{cell}}/seed{PRIMARY_SEED}"
ANY, II = ("i", "ii"), ("ii",)
# Section 4.2's table at R11, row by row: (path, class, branches, factorial cells only, fixture mode only, outcomes).
SCHEMA_ROWS = [
    ("PROTOCOL_TAG.json", "D", BOTH, False, False, ANY),
    ("FROZEN_ENCODERS.json", "D", BOTH, False, False, ANY),
    ("freeze/encoders_inventory.json", "D", REAL, True, False, ANY),            # the real selection route (R11)
    ("freeze/encoders_inventory.json", "D", SYN, False, False, ANY),            # every cell: the deferred verifier
    ("S06/lr_selection.json", "C", BOTH, True, False, ANY),
    ("checkpoints/{fit_id}/best_weights.pt", "D", BOTH, False, False, ANY),
    ("checkpoints/{fit_id}/best_weights.pt.sha256", "D", BOTH, False, False, ANY),
    ("checkpoints/{fit_id}/fit_record.json", "D", BOTH, False, False, ANY),
    (f"contracts/B_{DATASET}.manifest.json", "D", BOTH, False, False, ANY),
    ("contracts/train_allocations.manifest.json", "D", BOTH, False, False, ANY),
    ("contracts/train_allocations.parquet", "D", BOTH, False, False, ANY),
    (f"contracts/train/reference_geometry_{DATASET}.parquet", "D", BOTH, False, False, ANY),
    (f"contracts/validation_select/reference_geometry_{DATASET}.parquet", "D", BOTH, False, False, ANY),
    ("repo:configs/base_model/heads.frozen.yaml", "D", REAL, False, False, ANY),
    ("SYNTHETIC_RUN.json", "D", SYN, False, False, ANY),
    ("repo:configs/**", "D", BOTH, False, False, ANY),
    ("repo:registry/**", "D", BOTH, False, False, ANY),
    ("repo:uv.lock", "D", BOTH, False, False, II),                       # R27 table row (INC-2 FIX9; FIX13)
    (f"transitions/{{cell}}/seed{PRIMARY_SEED}/full/transition.npz", "D", BOTH, False, False, ANY),
    (f"canvases/{DATASET}/etm/train/**", "D", BOTH, False, False, ANY),
    (f"canvases/{DATASET}/etm/validation_select/**", "D", BOTH, False, False, ANY),
    ("contracts/*.manifest.json", "M", SYN, False, False, ANY),
    ("canvases/**/identity.json", "M", SYN, False, False, ANY),
    ("canvases/**/manifest.json", "M", SYN, False, False, ANY),
    ("checkpoints/*/fit_record.json", "M", SYN, False, False, ANY),
    ("S06/lr_selection.json", "M", SYN, False, False, ANY),
    ("freeze/encoders_inventory.json", "M", SYN, False, True, ANY),
    ("NONRULE_PREFREEZE.json", "R", BOTH, False, False, II),
    ("freeze/nonrule_inventory.json", "R", BOTH, False, False, II),
    ("execution_evidence/*.json", "E", BOTH, False, False, II),               # S15's own evidence only (R14; INC-2)
    (f"{OUT}/etm.json", "O", BOTH, False, False, ANY),
    (f"{OUT}/etm.json.tmp", "O", BOTH, False, False, ANY),
    (f"{OUT}/operators.npz", "O", BOTH, False, False, ANY),
    (f"{OUT}/stage_record.json", "O", BOTH, False, False, ANY),
    (f"{OUT}/attempts/*.json", "O", BOTH, False, False, II),                  # section 6 attempt entries (R11)
]


def klass(rel: str, **kwargs):
    base = {"cell": CELL, "fit_id": FIT, "synthetic": False}
    return evaluation.etm_read_class(rel, **{**base, **kwargs})


def write_fixture(root: Path, mode: str) -> set[str]:
    """A minimal synthetic run root of ``mode``: a file for each fixture glob and the marker binding P and K."""

    rels = [f"contracts/B_{DATASET}.manifest.json", f"canvases/{DATASET}/train/identity.json",
            f"canvases/{DATASET}/etm/train/manifest.json", "checkpoints/S07-a/fit_record.json", "S06/lr_selection.json",
            "PROTOCOL_TAG.json"]
    if mode == FIXTURE:
        rels += ["FROZEN_ENCODERS.json", synthetic.FREEZE2_INVENTORY]
    for rel in rels:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps({"file": rel}), encoding="utf-8")
    p = set(synthetic.fixture_files(root, freeze2=mode))
    write_marker(root, mode, {rel: sha256_file(root / rel) for rel in sorted(p | set(synthetic.fixture_markers(mode)))})
    return p


def write_marker(root: Path, mode: str, fixtures: dict[str, str]) -> None:
    marker = {"schema": synthetic.MARKER_SCHEMA, "synthetic": True, "seed": 1, "freeze2": mode, "fixtures": fixtures}
    (root / synthetic.MARKER).write_text(json.dumps(marker), encoding="utf-8")


# --- the closure -----------------------------------------------------------------------------------------------------

def test_the_closure_rows_are_the_schema_derivation():
    """Fails without O7: ``ETM_READS`` does not exist at cfe0ad4f."""

    assert [(r.path, r.klass, r.branches, r.factorial_only, r.fixture_only, r.outcomes)
            for r in evaluation.ETM_READS] == SCHEMA_ROWS
    assert evaluation.ETM_PRE_REFUSAL_READS == ("FROZEN.json", "freeze/bundle_inventory.json")
    assert evaluation.ETM_OUTCOME_I_GATE_READS == ("FROZEN_RULES.json", "freeze/rules_inventory.json")


@pytest.mark.parametrize("synthetic_mode", [False, True])
def test_every_etm_canvas_file_of_both_partitions_is_class_d_and_no_other_cache_is(synthetic_mode):
    """Every file under ``canvases/<dataset>/etm/{train,validation_select}/`` (shards, receipts, memory-mapped members,
    at any depth) is D; the ETM cache of another partition and the primary cache are not (in synthetic mode a primary
    cache identity is admitted only through class M). Fails without O7: no ``etm_read_class``."""

    for part in ("train", "validation_select"):
        for name in ("identity.json", "manifest.json", "rows.csv", "geometry.parquet", "units/u000/canvases.npy",
                     "units/u000/receipt.json", "units/u000/shards/s0/canvases.npy"):
            assert klass(f"canvases/{DATASET}/etm/{part}/{name}", synthetic=synthetic_mode) == "D"
    assert klass(f"canvases/{DATASET}/etm/test/identity.json", synthetic=synthetic_mode) is None
    assert klass(f"canvases/{DATASET}/etm/train", synthetic=synthetic_mode) is None
    primary = f"canvases/{DATASET}/train/identity.json"
    assert klass(primary, synthetic=synthetic_mode, class_m={primary}) == ("M" if synthetic_mode else None)


def test_the_real_branch_past_its_refusal_is_declared_statically():
    """P3: each real-branch read after ``contract.py:481``, derived from the callees' own path code, is admitted in
    real mode. Fails without O7: no ``etm_read_class``."""

    from cxr_audit.config import v4_config_path
    from cxr_audit.stageio import selection
    from cxr_audit.stageio.freeze import HEADS_FROZEN
    from cxr_audit.stageio.inputs import FIT_FILES
    from cxr_audit.stageio.layout import Layout

    root = Path("run")
    layout = Layout(root)
    cell = selection.factorial_cells()[0]
    paths = [layout.contract(DATASET, k) for k in ("manifest", "allocations_manifest", "allocations")]
    paths += [layout.outcome(DATASET, "reference_geometry", p) for p in ("train", "validation_select")]
    paths += [layout.fit_dir(FIT) / name for name in FIT_FILES]
    paths += [root / selection.SELECTION_PATH, root / selection.INVENTORY]
    paths += [layout.transition(cell, PRIMARY_SEED, "full")]
    paths += [layout.etm_canvas_dir(DATASET, p) / "units" / "u000" / "canvases.npy"
              for p in ("train", "validation_select")]
    rels = [p.relative_to(root).as_posix() for p in paths]
    rels += ["repo:" + v4_config_path(n, Path(".")).as_posix() for n in ("study_v4", "finetune", "models")]
    rels += ["repo:" + HEADS_FROZEN, f"{OUT.format(cell=cell)}/etm.json", f"{OUT.format(cell=cell)}/operators.npz"]
    assert len(set(rels)) == 19                      # 13 run-root inputs, 3 configs, the heads file, 2 outputs
    assert [rel for rel in rels if klass(rel, cell=cell) is None] == []
    assert klass(f"checkpoints/S07-other/{FIT_FILES[0]}", cell=cell) is None          # another fit's weights
    assert klass(f"transitions/{cell}/seed{PRIMARY_SEED}/fold0/transition.npz", cell=cell) is None
    assert klass(f"contracts/test/reference_geometry_{DATASET}.parquet", cell=cell) is None
    assert klass("SYNTHETIC_RUN.json", cell=cell) is None                               # synthetic branch only


@pytest.mark.parametrize("synthetic_mode", [False, True])
def test_the_pre_refusal_reads_are_admitted_only_when_frozen_json_exists(synthetic_mode):
    """R15: FROZEN.json and its inventory only when FROZEN.json exists; class R only under outcome (ii); the outcome-(i)
    gate reads are never closure reads. Fails without O7: no ``etm_read_class``."""

    for rel in ("FROZEN.json", "freeze/bundle_inventory.json"):
        assert klass(rel, synthetic=synthetic_mode) is None
        assert klass(rel, synthetic=synthetic_mode, frozen_present=True) == "PRE_REFUSAL"
    for rel in ("NONRULE_PREFREEZE.json", "freeze/nonrule_inventory.json"):
        assert klass(rel, synthetic=synthetic_mode) is None
        assert klass(rel, synthetic=synthetic_mode, outcome="ii") == "R"
    for rel in ("FROZEN_RULES.json", "freeze/rules_inventory.json"):
        assert klass(rel, synthetic=synthetic_mode, frozen_present=True, outcome="ii") is None


def test_a_class_m_read_is_admitted_in_synthetic_mode_only():
    """Fails without O7: no ``etm_read_class``."""

    other = "checkpoints/S07-cnxt_gap-s17/fit_record.json"                     # not the S15 fit: M only
    assert klass(other, synthetic=True, class_m={other}) == "M"
    assert klass(other, synthetic=True) is None
    assert klass(other, synthetic=False, class_m={other}) is None
    assert klass("SYNTHETIC_RUN.json", synthetic=True) == "D"


@pytest.mark.parametrize("synthetic_mode", [False, True])
def test_the_section_6_attempt_entries_are_o_writes_under_outcome_ii_only(tmp_path, synthetic_mode):
    """Codex O7 finding 1 = reviewer 2 O7 finding 1 (R11): ``etm/<cell>/seed17/attempts/<utc>.json`` is an O write
    under outcome (ii), and nothing else under ``attempts/`` (another cell or seed, a nested folder) or beside it is.
    Fails at ac4b7fff: no row admits the attempt entries."""

    entry = f"etm/{CELL}/seed{PRIMARY_SEED}/attempts/20261111T220000Z.json"
    assert klass(entry, synthetic=synthetic_mode, outcome="ii") == "O"
    assert klass(entry, synthetic=synthetic_mode) is None                          # outcome (i): no attempt entries
    for other in (f"etm/cnxt_gap/seed{PRIMARY_SEED}/attempts/20261111T220000Z.json",
                  f"etm/{CELL}/seed23/attempts/20261111T220000Z.json",
                  f"etm/{CELL}/seed{PRIMARY_SEED}/attempts/nested/20261111T220000Z.json",
                  f"etm/{CELL}/seed{PRIMARY_SEED}/attempt.json", f"etm/{CELL}/seed{PRIMARY_SEED}/attempts.json"):
        assert klass(other, synthetic=synthetic_mode, outcome="ii") is None
    stray = f"etm/cnxt_gap/seed{PRIMARY_SEED}/attempts/x.json"
    events = [(str(tmp_path / entry), True), (str(tmp_path / stray), True)]
    assert audit.unlisted(events, run_root=tmp_path, cell=CELL, fit_id=FIT, synthetic=synthetic_mode,
                          frozen_present=False, outcome="ii") == [(stray, True)]


EVIDENCE_REL = f"execution_evidence/{'c' * 64}.json"


@pytest.mark.parametrize("synthetic_mode", [False, True])
def test_class_e_admits_only_this_invocations_evidence_under_outcome_ii(synthetic_mode):
    """Schema R14 class E (INC-2 O7 delta): only the path this S15 invocation's ``--image-evidence`` names, under
    outcome (ii); another evidence file (such as the writer's from another container), any file with no invocation
    path, and the same path under outcome (i) are refused."""

    assert klass(EVIDENCE_REL, synthetic=synthetic_mode, outcome="ii", evidence=EVIDENCE_REL) == "E"
    assert klass(EVIDENCE_REL, synthetic=synthetic_mode, outcome="ii") is None
    assert klass(f"execution_evidence/{'d' * 64}.json", synthetic=synthetic_mode, outcome="ii",
                 evidence=EVIDENCE_REL) is None
    assert klass(EVIDENCE_REL, synthetic=synthetic_mode, outcome="i", evidence=EVIDENCE_REL) is None
    assert klass("execution_evidence/other.txt", synthetic=synthetic_mode, outcome="ii",
                 evidence="execution_evidence/other.txt") is None


# --- descriptor attribution of the audit (reviewer 2 R16 finding 1; allocation 20261112-003700Z Job A) ---------------

needs_pin = pytest.mark.skipif(not (hasattr(os, "O_PATH") and os.path.isdir("/proc/self/fd")),
                               reason="O_PATH pins and /proc/self/fd reopens: the Linux container")


def _evidence_root(tmp_path: Path) -> Path:
    root = tmp_path / "run"
    (root / "execution_evidence").mkdir(parents=True)
    (root / EVIDENCE_REL).write_text("{}", encoding="utf-8")
    (root / "generated.json").write_text("{}", encoding="utf-8")
    return root


def _unlisted_ii(events, root: Path) -> list[tuple[str, bool]]:
    return audit.unlisted(events, run_root=root, cell=CELL, fit_id=FIT, synthetic=True, frozen_present=False,
                          outcome="ii", evidence=EVIDENCE_REL)


@needs_pin
def test_the_admitted_evidence_pin_and_reopen_are_seen_and_classified_e(tmp_path):
    """The production admission (``freeze.read_evidence_file``) opens the run root and ``execution_evidence`` as
    directory anchors, pins the leaf with O_PATH and reopens it through /proc/self/fd. The audit attributes the pin
    (by its ``dir_fd``) and the reopen (by the pinned descriptor) to the evidence path, which is class E, so the read
    is seen and admitted, and nothing is unattributed."""

    from cxr_audit.stageio import freeze

    root = _evidence_root(tmp_path)
    with audit.recorded_opens(root) as events:
        assert freeze.read_evidence_file(root, EVIDENCE_REL) == b"{}"
    kinds = [(kind, path) for kind, path, _ in events.descriptors]
    leaf = str(root / EVIDENCE_REL)
    assert kinds == [("dir", str(root)), ("dir", str(root / "execution_evidence")), ("pin", leaf), ("reopen", leaf)]
    assert audit.opened(events, root) == {EVIDENCE_REL}
    assert _unlisted_ii(events, root) == []
    assert ("pin", leaf) in kinds and not any(p.startswith(audit.UNATTRIBUTED) for _, p in kinds)


@needs_pin
def test_a_pin_and_reopen_of_an_unlisted_file_are_caught(tmp_path):
    """A metadata-only pin of a generated file outside the closure, by ``dir_fd``, and its /proc/self/fd reopen are
    both attributed to that file and reported, not dropped."""

    root = _evidence_root(tmp_path)
    with audit.recorded_opens(root) as events:
        anchor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        pin = os.open("generated.json", os.O_PATH | os.O_NOFOLLOW, dir_fd=anchor)
        fd = os.open(f"/proc/self/fd/{pin}", os.O_RDONLY)
        for d in (fd, pin, anchor):
            os.close(d)
    assert [k for k, _, _ in events.descriptors] == ["dir", "pin", "reopen"]
    assert _unlisted_ii(events, root) == [("generated.json", False)]
    assert sum(1 for path, _ in events if path == str(root / "generated.json")) == 2


@needs_pin
def test_a_reopen_of_an_unknown_descriptor_or_an_unmapped_dir_fd_is_caught(tmp_path):
    """A /proc/self/fd reopen of a descriptor opened before the recording, and a ``dir_fd`` open relative to such a
    descriptor, have no attributable path: both are reported as unattributed. A closed descriptor is dropped from the
    map, so a reused number is never attributed to its older path."""

    root = _evidence_root(tmp_path)
    outside = os.open(root / "generated.json", os.O_RDONLY)
    outside_dir = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with audit.recorded_opens(root) as events:
            fd = os.open(f"/proc/self/fd/{outside}", os.O_RDONLY)
            os.close(fd)
            pin = os.open("generated.json", os.O_PATH | os.O_NOFOLLOW, dir_fd=outside_dir)
            os.close(pin)
    finally:
        os.close(outside)
        os.close(outside_dir)
    found = _unlisted_ii(events, root)
    assert (f"{audit.UNATTRIBUTED}/proc/self/fd/{outside}", False) in found
    assert (f"{audit.UNATTRIBUTED}generated.json", False) in found
    assert len(found) == 2


@needs_pin
def test_a_closed_descriptor_is_not_attributed_after_its_number_is_reused(tmp_path):
    """After ``os.close`` the map forgets the descriptor. A file then opened by the builtin ``open`` (not through the
    wrapped ``os.open``) may take the same number; a /proc/self/fd reopen of it is unattributed, never the closed
    file's path."""

    root = _evidence_root(tmp_path)
    with audit.recorded_opens(root) as events:
        first = os.open(root / EVIDENCE_REL, os.O_RDONLY)
        os.close(first)
        with open(root / "generated.json", "rb") as handle:                  # the hook records it; the map does not
            n = handle.fileno()
            fd = os.open(f"/proc/self/fd/{n}", os.O_RDONLY)
            os.close(fd)
    reopened = [path for kind, path, _ in events.descriptors if kind == "reopen"]
    assert reopened == [f"{audit.UNATTRIBUTED}/proc/self/fd/{n}"]
    assert (reopened[0], False) in _unlisted_ii(events, root)


@needs_pin
@pytest.mark.parametrize("api", ["builtin", "pathlib"])
def test_a_procfs_reopen_by_builtin_open_or_path_open_is_attributed_or_reported(tmp_path, api):
    """Codex INC-2 finding 4: the audit hook resolves a builtin ``open`` or ``Path.open`` of ``/proc/self/fd/<n>``
    through the same descriptor map as ``os.open``. A descriptor opened before the recording is unattributed and
    reported; the reopen of a known pin of the evidence file is attributed to it, class E, and not reported."""

    def reopen(path: str) -> bytes:
        with (open(path, "rb") if api == "builtin" else Path(path).open("rb")) as handle:
            return handle.read()

    root = _evidence_root(tmp_path)
    outside = os.open(root / "generated.json", os.O_RDONLY)
    try:
        with audit.recorded_opens(root) as events:
            reopen(f"/proc/self/fd/{outside}")
            anchor = os.open(root / "execution_evidence", os.O_RDONLY | os.O_DIRECTORY)
            pin = os.open(Path(EVIDENCE_REL).name, os.O_PATH | os.O_NOFOLLOW, dir_fd=anchor)
            assert reopen(f"/proc/self/fd/{pin}") == b"{}"
            os.close(pin)
            os.close(anchor)
    finally:
        os.close(outside)
    assert _unlisted_ii(events, root) == [(f"{audit.UNATTRIBUTED}/proc/self/fd/{outside}", False)]
    assert sum(1 for path, _ in events if path == str(root / EVIDENCE_REL)) == 2           # the pin and the reopen
    assert audit.opened(events, root) == {EVIDENCE_REL}


@needs_pin
def test_a_directory_anchor_through_an_unknown_dir_fd_is_reported(tmp_path):
    """Codex R17 fix-check finding 1: an ``O_DIRECTORY`` anchor opened relative to a descriptor the map does not know
    is unattributed, and :func:`unlisted` reports it rather than passing it to ``classify``."""

    root = _evidence_root(tmp_path)
    outside_dir = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with audit.recorded_opens(root) as events:
            anchor = os.open("execution_evidence", os.O_RDONLY | os.O_DIRECTORY, dir_fd=outside_dir)
            os.close(anchor)
    finally:
        os.close(outside_dir)
    assert events.dirs == [f"{audit.UNATTRIBUTED}execution_evidence"]
    assert _unlisted_ii(events, root) == [(f"{audit.UNATTRIBUTED}execution_evidence", False)]


@needs_pin
def test_an_o_path_directory_open_is_an_anchor_not_a_pin(tmp_path):
    """Codex R17 fix-check finding 2: ``O_PATH | O_DIRECTORY`` on the run root and on ``execution_evidence`` is a
    traversal anchor (kind ``dir``), never a file read, and, attributed, it is not reported."""

    root = _evidence_root(tmp_path)
    with audit.recorded_opens(root) as events:
        anchor = os.open(root, os.O_PATH | os.O_DIRECTORY)
        folder = os.open("execution_evidence", os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=anchor)
        os.close(folder)
        os.close(anchor)
    assert [kind for kind, _, _ in events.descriptors] == ["dir", "dir"]
    assert events.dirs == [str(root), str(root / "execution_evidence")]
    assert list(events) == [] and _unlisted_ii(events, root) == []


@needs_pin
@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="/dev/fd: the Linux container")
@pytest.mark.parametrize("api", ["builtin", "os_open"])
def test_a_dev_fd_reopen_of_an_unknown_descriptor_is_reported(tmp_path, api):
    """Reviewer 2 FIX1 fix-check finding 1: ``/dev/fd/<n>`` (a link to /proc/self/fd) is a reopen too. A descriptor
    opened before the recording, reopened through it by builtin ``open`` or by ``os.open``, is unattributed and
    reported, never dropped as a path outside both roots."""

    root = _evidence_root(tmp_path)
    outside = os.open(root / "generated.json", os.O_RDONLY)
    try:
        with audit.recorded_opens(root) as events:
            if api == "builtin":
                with open(f"/dev/fd/{outside}", "rb") as handle:
                    handle.read()
            else:
                os.close(os.open(f"/dev/fd/{outside}", os.O_RDONLY))
    finally:
        os.close(outside)
    assert _unlisted_ii(events, root) == [(f"{audit.UNATTRIBUTED}/dev/fd/{outside}", False)]


def test_the_standard_stream_paths_are_descriptors_0_to_2():
    """Reviewer 2 FIX1 fix-check finding 1 (integrator 015500Z item 2): /dev/stdin, /dev/stdout and /dev/stderr are
    descriptors 0-2, attributed only when the map holds them, else unattributed; another process's /proc/<pid>/fd is
    always unattributed; an ordinary path is not a descriptor path."""

    known = {1: "/run/out.json"}
    assert audit._procfs_target("/dev/stdout", known) == "/run/out.json"
    assert audit._procfs_target("/dev/fd/1", known) == "/run/out.json"
    for name in ("/dev/stdin", "/dev/stderr", "/dev/fd/7"):
        assert audit._procfs_target(name, known) == audit.UNATTRIBUTED + name
    other = f"/proc/{os.getpid() + 1}/fd/1"
    assert audit._procfs_target(other, known) == audit.UNATTRIBUTED + other
    assert audit._procfs_target("/dev/null", known) is None


# --- INC-2 FIX3: general descriptor-alias attribution and the realpath fallback (integrator 20261112-020300Z) -------

needs_dev_fd = pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="/dev/fd: the Linux container")


@needs_pin
@needs_dev_fd
@pytest.mark.parametrize("flags", ["rdonly", "path"])
@pytest.mark.parametrize("spelling", ["/proc/self/fd/{n}", "/dev/fd/{n}"])
def test_a_directory_reopen_through_a_descriptor_alias_is_an_anchor(tmp_path, flags, spelling):
    """The R18 fix-checks (Codex and reviewer 2 LOW): ``O_DIRECTORY`` takes precedence over the reopen kind. A procfs
    or /dev/fd reopen of a known directory descriptor, with ``O_RDONLY | O_DIRECTORY`` or ``O_PATH | O_DIRECTORY``, is a
    ``dir`` anchor (never a file read); it keeps the directory escape check, so through a link that leaves the run root
    it is reported as an escape."""

    root = _evidence_root(tmp_path)
    (tmp_path / "outside").mkdir()
    (root / "link_out").symlink_to(tmp_path / "outside", target_is_directory=True)
    mode = os.O_RDONLY if flags == "rdonly" else os.O_PATH
    with audit.recorded_opens(root) as events:
        for target in (root, root / "link_out"):
            anchor = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
            os.close(os.open(spelling.format(n=anchor), mode | os.O_DIRECTORY))
            os.close(anchor)
    assert [kind for kind, _, _ in events.descriptors] == ["dir"] * 4
    assert events.dirs == [str(root), str(root), str(root / "link_out"), str(root / "link_out")]
    assert list(events) == []
    assert _unlisted_ii(events, root) == [("escape:link_out", False)]


@needs_pin
@needs_dev_fd
def test_an_absolute_descriptor_alias_ignores_dir_fd(tmp_path):
    """Codex FIX2 fix-check finding 1: as POSIX does, ``dir_fd`` applies only to a relative name. ``/dev/fd/<n>`` given
    with an explicit ``dir_fd`` is still a reopen: an unknown ``n`` is reported, a known pin is attributed (class E)."""

    root = _evidence_root(tmp_path)
    outside = os.open(root / "generated.json", os.O_RDONLY)
    outside_dir = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with audit.recorded_opens(root) as events:
            os.close(os.open(f"/dev/fd/{outside}", os.O_RDONLY, dir_fd=outside_dir))
            anchor = os.open(root / "execution_evidence", os.O_RDONLY | os.O_DIRECTORY)
            pin = os.open(Path(EVIDENCE_REL).name, os.O_PATH | os.O_NOFOLLOW, dir_fd=anchor)
            os.close(os.open(f"/dev/fd/{pin}", os.O_RDONLY, dir_fd=outside_dir))
            os.close(pin)
            os.close(anchor)
    finally:
        os.close(outside)
        os.close(outside_dir)
    assert [kind for kind, _, _ in events.descriptors] == ["reopen", "dir", "pin", "reopen"]
    assert _unlisted_ii(events, root) == [(f"{audit.UNATTRIBUTED}/dev/fd/{outside}", False)]
    assert audit.opened(events, root) == {EVIDENCE_REL}


@needs_pin
@pytest.mark.parametrize("spelling", ["/proc/self/task/{tid}/fd/{n}", "/proc/self/fd/{d}/generated.json",
                                      "//proc/self/fd/{n}", "/proc/./self/fd/{n}"])
def test_every_spelling_of_an_unknown_descriptor_reopen_is_reported(tmp_path, spelling):
    """Reviewer 2 FIX2 fix-check finding 1 (ruling option (a), normalize): a ``task/<tid>`` spelling, a name under a
    directory descriptor (a trailing component), and ``//`` or ``/./`` spellings of a descriptor opened before the
    recording are each a reopen of an unknown descriptor, reported as unattributed."""

    root = _evidence_root(tmp_path)
    n = os.open(root / "generated.json", os.O_RDONLY)
    d = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    path = spelling.format(tid=threading.get_native_id(), n=n, d=d)
    try:
        with audit.recorded_opens(root) as events, open(path, "rb") as handle:
            handle.read()
    finally:
        os.close(n)
        os.close(d)
    assert _unlisted_ii(events, root) == [(audit.UNATTRIBUTED + audit._normalize(path), False)]


@needs_pin
def test_a_task_spelling_and_a_name_under_a_known_directory_descriptor_are_attributed(tmp_path):
    """The known-pin positive: ``/proc/self/task/<tid>/fd/<pin>`` and ``/proc/self/fd/<anchor>/<leaf>`` are attributed
    to the evidence file (class E), so nothing is reported."""

    root = _evidence_root(tmp_path)
    leaf = Path(EVIDENCE_REL).name
    with audit.recorded_opens(root) as events:
        anchor = os.open(root / "execution_evidence", os.O_RDONLY | os.O_DIRECTORY)
        pin = os.open(leaf, os.O_PATH | os.O_NOFOLLOW, dir_fd=anchor)
        for path in (f"/proc/self/task/{threading.get_native_id()}/fd/{pin}", f"/proc/self/fd/{anchor}/{leaf}"):
            with open(path, "rb") as handle:
                assert handle.read() == b"{}"
        os.close(pin)
        os.close(anchor)
    assert _unlisted_ii(events, root) == []
    assert audit.opened(events, root) == {EVIDENCE_REL}


@needs_pin
@pytest.mark.parametrize("alias", ["proc_root", "outside_link"])
def test_an_inbound_alias_into_the_run_root_is_classified_by_its_realpath(tmp_path, alias):
    """The realpath fallback (also reviewer 2's FIX1 note N1): ``/proc/self/root/<run root>/<sealed file>`` and a link
    placed outside both roots that points at a sealed run-root file lie lexically outside both roots; classified by
    their realpath, the sealed read is reported."""

    root = _evidence_root(tmp_path)
    sealed = root / "contracts" / "test" / f"Y_{DATASET}.parquet"
    sealed.parent.mkdir(parents=True)
    sealed.write_bytes(b"x")
    if alias == "proc_root":
        path = f"/proc/self/root{sealed}"
    else:
        link = tmp_path / "outside_link.parquet"
        link.symlink_to(sealed)
        path = str(link)
    with audit.recorded_opens(root) as events, open(path, "rb") as handle:
        handle.read()
    assert _unlisted_ii(events, root) == [(sealed.relative_to(root).as_posix(), False)]


# --- INC-2 FIX4: attribution at observation time, relative descriptor names, the hook's directory kind -------------
# (integrator 20261112-021300Z items 1-3 and addendum 20261112-021500Z item 4)


def _sealed(root: Path) -> Path:
    sealed = root / "contracts" / "test" / f"Y_{DATASET}.parquet"
    sealed.parent.mkdir(parents=True)
    sealed.write_bytes(b"x")
    return sealed


@needs_pin
@pytest.mark.parametrize("after", ["removed", "retargeted"])
def test_an_outside_link_changed_after_the_open_is_still_reported(tmp_path, after):
    """Reviewer 2 FIX3 fix-check finding 1 (option (a)): a link placed outside both roots into a sealed run-root file
    is resolved when the open is observed. Removed, or retargeted at a file outside both roots, before
    :func:`unlisted`, the read is still reported against the run-root file."""

    root = _evidence_root(tmp_path)
    sealed = _sealed(root)
    link = tmp_path / "outside_link.parquet"
    link.symlink_to(sealed)
    with audit.recorded_opens(root) as events, open(link, "rb") as handle:
        handle.read()
    link.unlink()
    if after == "retargeted":
        (tmp_path / "elsewhere.parquet").write_bytes(b"y")
        link.symlink_to(tmp_path / "elsewhere.parquet")
    assert _unlisted_ii(events, root) == [(sealed.relative_to(root).as_posix(), False)]


@needs_pin
def test_a_proc_cwd_read_is_reported_after_the_working_directory_changes(tmp_path, monkeypatch):
    """Reviewer 2 FIX3 fix-check finding 1: ``/proc/self/cwd/<rel>`` read with the run root as the working directory,
    then a change of working directory before :func:`unlisted`: the read is still reported."""

    root = _evidence_root(tmp_path)
    rel = _sealed(root).relative_to(root).as_posix()
    monkeypatch.chdir(root)
    with audit.recorded_opens(root) as events, open(f"/proc/self/cwd/{rel}", "rb") as handle:
        handle.read()
    monkeypatch.chdir(tmp_path)
    assert _unlisted_ii(events, root) == [(rel, False)]


@needs_pin
def test_a_dotdot_descriptor_alias_closed_before_unlisted_is_reported(tmp_path):
    """Reviewer 2 FIX3 fix-check finding 1: ``/proc/self/../self/fd/<n>`` (a ``..`` spelling, not a descriptor path
    by the grammar) of a sealed file's descriptor, read and then closed before :func:`unlisted`: resolved when it was
    observed, the read is reported against the sealed file."""

    root = _evidence_root(tmp_path)
    sealed = _sealed(root)
    n = os.open(sealed, os.O_RDONLY)
    try:
        with audit.recorded_opens(root) as events, open(f"/proc/self/../self/fd/{n}", "rb") as handle:
            handle.read()
    finally:
        os.close(n)
    assert _unlisted_ii(events, root) == [(sealed.relative_to(root).as_posix(), False)]


@needs_pin
@pytest.mark.parametrize("api", ["builtin", "path"])
def test_a_relative_descriptor_name_in_proc_fd_is_matched(tmp_path, api):
    """Codex FIX3 fix-check finding 1: with ``/proc/self/fd`` as the working directory, a relative ``str(n)`` opened by
    builtin ``open`` or ``Path.open`` joins the working directory before the descriptor matcher. An unknown ``n``,
    closed and the working directory restored before :func:`unlisted`, is reported as unattributed; a known class-E pin
    (the control) is attributed to the evidence file."""

    root = _evidence_root(tmp_path)
    outside = os.open(root / "generated.json", os.O_RDONLY)
    saved = os.getcwd()
    try:
        with audit.recorded_opens(root) as events:
            anchor = os.open(root / "execution_evidence", os.O_RDONLY | os.O_DIRECTORY)
            pin = os.open(Path(EVIDENCE_REL).name, os.O_PATH | os.O_NOFOLLOW, dir_fd=anchor)
            os.chdir("/proc/self/fd")
            here = os.getcwd()
            for n in (outside, pin):
                with open(str(n), "rb") if api == "builtin" else Path(str(n)).open("rb") as handle:
                    handle.read()
            os.chdir(saved)
            os.close(pin)
            os.close(anchor)
    finally:
        os.chdir(saved)
        os.close(outside)
    assert _unlisted_ii(events, root) == [(f"{audit.UNATTRIBUTED}{here}/{outside}", False)]
    assert audit.opened(events, root) == {EVIDENCE_REL}


@needs_pin
@needs_dev_fd
@pytest.mark.parametrize("flags", ["rdonly", "path"])
@pytest.mark.parametrize("spelling", ["/proc/self/fd/{n}", "/dev/fd/{n}"])
def test_the_hook_takes_directory_precedence_too(tmp_path, flags, spelling):
    """Codex R19 fix-check finding 1: an ``os.open`` saved before the recording is seen only by the audit hook, which
    takes the kind from the wrapped ``os.open``'s own function. A procfs or /dev/fd reopen of a known directory
    descriptor with ``O_RDONLY | O_DIRECTORY`` or ``O_PATH | O_DIRECTORY`` is a ``dir`` anchor, never a file read, and
    keeps the escape check."""

    raw_open = os.open
    root = _evidence_root(tmp_path)
    (tmp_path / "outside").mkdir()
    (root / "link_out").symlink_to(tmp_path / "outside", target_is_directory=True)
    mode = (os.O_RDONLY if flags == "rdonly" else os.O_PATH) | os.O_DIRECTORY
    assert audit._open_kind(mode, True) == "dir"
    with audit.recorded_opens(root) as events:
        for target in (root, root / "link_out"):
            anchor = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
            os.close(raw_open(spelling.format(n=anchor), mode))
            os.close(anchor)
    assert [kind for kind, _, _ in events.descriptors] == ["dir", "dir"]            # the wrapped anchors only
    assert events.dirs == [str(root), str(root), str(root / "link_out"), str(root / "link_out")]
    assert list(events) == []
    assert _unlisted_ii(events, root) == [("escape:link_out", False)]


# --- INC-2 FIX5: unresolved aliases, captured root identities, an unwrapped relative dir_fd open ---------------------
# (integrator 20261112-022900Z items 1-3: Codex FIX4 fix-check findings 1-2, reviewer 2 FIX4 note N2)


@needs_pin
def test_an_unresolved_symbolic_alias_is_unattributed(tmp_path):
    """Codex FIX4 fix-check finding 1: a self-referential link ``x -> x`` outside both roots, opened (ELOOP caught) and
    pinned with ``O_PATH | O_NOFOLLOW``, does not resolve: both opens are unattributed and reported, never dropped as
    lying outside both roots."""

    root = _evidence_root(tmp_path)
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    with audit.recorded_opens(root) as events:
        with pytest.raises(OSError), loop.open("rb"):
            pass
        os.close(os.open(loop, os.O_PATH | os.O_NOFOLLOW))
    assert list(events) == [(audit.UNATTRIBUTED + str(loop), False)] * 2
    assert _unlisted_ii(events, root) == [(audit.UNATTRIBUTED + str(loop), False)]


@needs_pin
def test_a_new_output_write_still_resolves_through_its_parent(tmp_path):
    """Codex FIX4 fix-check finding 1, the control: a write naming an output that does not exist yet, under a fully
    resolved parent, is classified normally: an O output is admitted and any other new file is reported by name."""

    root = _evidence_root(tmp_path)
    out = root / OUT.format(cell=CELL) / "etm.json"
    out.parent.mkdir(parents=True)
    with audit.recorded_opens(root) as events:
        out.write_text("{}", encoding="utf-8")
        (root / "new_unlisted.json").write_text("{}", encoding="utf-8")
    assert all(not path.startswith(audit.UNATTRIBUTED) and path.real for path, _ in events)
    assert _unlisted_ii(events, root) == [("new_unlisted.json", True)]


@needs_pin
def test_a_relative_root_after_a_change_of_working_directory_uses_the_captured_identity(tmp_path, monkeypatch):
    """Codex FIX4 fix-check finding 2, scenario A: recorded with the relative root ``run`` under working directory A
    and classified after a change to B. The identities captured when the recording started classify the sealed read; a
    root not captured is resolved when classified, under B, and drops it (the stated root-stability condition)."""

    from cxr_audit.config import repo_root

    a, b = tmp_path / "A", tmp_path / "B"
    b.mkdir()
    rel = _sealed(_evidence_root(a)).relative_to(a / "run").as_posix()
    monkeypatch.chdir(a)
    with audit.recorded_opens(Path("run")) as events, open(Path("run") / rel, "rb") as handle:
        handle.read()
    monkeypatch.chdir(b)
    assert _unlisted_ii(events, Path("run")) == [(rel, False)]
    path = next(p for p, _ in events if p.endswith(rel))
    assert audit.classify(path, Path("run"), repo_root()) is None


@needs_pin
def test_a_root_link_retargeted_before_classification_uses_the_captured_identity(tmp_path):
    """Codex FIX4 fix-check finding 2, scenario B: the run root named through ``run_alias -> run_A``, retargeted at
    ``run_B`` after the recording. The captured identities keep the read an ordinary in-root read; a root not captured
    is resolved when classified and calls it an escape (the stated root-stability condition)."""

    from cxr_audit.config import repo_root

    run_a, run_b, alias = tmp_path / "run_A", tmp_path / "run_B", tmp_path / "run_alias"
    rel = _sealed(run_a).relative_to(run_a).as_posix()
    run_b.mkdir()
    alias.symlink_to(run_a, target_is_directory=True)
    with audit.recorded_opens(alias) as events, open(alias / rel, "rb") as handle:
        handle.read()
    alias.unlink()
    alias.symlink_to(run_b, target_is_directory=True)
    assert _unlisted_ii(events, alias) == [(rel, False)]
    path = next(p for p, _ in events if p.endswith(rel))
    assert audit.classify(path, alias, repo_root()) == (rel, True)


@needs_pin
def test_an_unwrapped_relative_os_open_with_dir_fd_is_unattributed(tmp_path):
    """Reviewer 2 FIX4 note N2 (and R20 note N1): an ``os.open`` saved before the recording is seen only by the audit
    hook, whose event carries no ``dir_fd``. A relative name, a file or an ``O_DIRECTORY`` anchor, is unattributed and
    reported, never joined to the working directory."""

    raw_open = os.open
    root = _evidence_root(tmp_path)
    anchor = raw_open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with audit.recorded_opens(root) as events:
            os.close(raw_open("generated.json", os.O_RDONLY, dir_fd=anchor))
            os.close(raw_open("execution_evidence", os.O_RDONLY | os.O_DIRECTORY, dir_fd=anchor))
    finally:
        os.close(anchor)
    assert list(events) == [(audit.UNATTRIBUTED + "generated.json", False)]
    assert events.dirs == [audit.UNATTRIBUTED + "execution_evidence"]
    assert _unlisted_ii(events, root) == [(audit.UNATTRIBUTED + "execution_evidence", False),
                                          (audit.UNATTRIBUTED + "generated.json", False)]


# --- INC-2 FIX6: the O_NOFOLLOW test before descriptor substitution, one root key -----------------------------------
# (integrator 20261112-024100Z items 1-2: Codex FIX5 fix-check findings 1-2)


@needs_pin
def test_a_nofollow_pin_of_a_known_descriptor_link_is_unattributed(tmp_path):
    """Codex FIX5 fix-check finding 1: ``/proc/self/fd/<n>`` of a known class-E descriptor is itself a symbolic link,
    so an ``O_PATH | O_NOFOLLOW`` open of it pins the link, not the file. The ``O_NOFOLLOW`` test runs on the spelling
    given, before the descriptor-alias substitution: the pin is unattributed and reported, and its descriptor is not
    mapped as the target. The control: an ordinary ``O_RDONLY`` reopen of the same spelling is still class E."""

    root = _evidence_root(tmp_path)
    leaf = str(root / EVIDENCE_REL)
    with audit.recorded_opens(root) as events:
        n = os.open(leaf, os.O_RDONLY)
        link = f"/proc/self/fd/{n}"
        pin = os.open(link, os.O_PATH | os.O_NOFOLLOW)
        assert pin not in events.fds
        os.close(pin)
        os.close(os.open(link, os.O_RDONLY))
        os.close(n)
    kinds = [(kind, path) for kind, path, _ in events.descriptors]
    assert kinds == [("open", leaf), ("pin", audit.UNATTRIBUTED + link), ("reopen", leaf)]
    assert _unlisted_ii(events, root) == [(audit.UNATTRIBUTED + link, False)]
    assert audit.opened(events, root) == {EVIDENCE_REL}


@needs_pin
def test_a_nofollow_pin_of_a_known_descriptor_link_seen_by_the_hook_is_unattributed(tmp_path):
    """Codex FIX5 fix-check finding 1, the hook-only path: an ``os.open`` saved before the recording is seen only by
    the audit hook. Its ``O_PATH | O_NOFOLLOW`` open of ``/proc/self/fd/<n>``, for a descriptor the wrapped ``os.open``
    mapped, is unattributed and reported; its ``O_RDONLY`` reopen (the control) is attributed to the class-E file."""

    raw_open = os.open
    root = _evidence_root(tmp_path)
    leaf = str(root / EVIDENCE_REL)
    with audit.recorded_opens(root) as events:
        n = os.open(leaf, os.O_RDONLY)
        link = f"/proc/self/fd/{n}"
        os.close(raw_open(link, os.O_PATH | os.O_NOFOLLOW))
        os.close(raw_open(link, os.O_RDONLY))
        os.close(n)
    assert list(events) == [(leaf, False), (audit.UNATTRIBUTED + link, False), (leaf, False)]
    assert _unlisted_ii(events, root) == [(audit.UNATTRIBUTED + link, False)]
    assert audit.opened(events, root) == {EVIDENCE_REL}


@needs_pin
@pytest.mark.parametrize("spelling", ["./run", "run/"])
def test_a_string_root_spelling_keeps_its_captured_identity(tmp_path, monkeypatch, spelling):
    """Codex FIX5 fix-check finding 2: the captured root key and the lookup key are normalized alike, so the string
    roots ``./run`` and ``run/``, given unchanged to ``recorded_opens`` and to ``opened`` and ``unlisted``, keep the
    identity captured under working directory A after a change to B."""

    a, b = tmp_path / "A", tmp_path / "B"
    b.mkdir()
    rel = _sealed(_evidence_root(a)).relative_to(a / "run").as_posix()
    monkeypatch.chdir(a)
    with audit.recorded_opens(spelling) as events, open(os.path.join(spelling, rel), "rb") as handle:
        handle.read()
    monkeypatch.chdir(b)
    assert _unlisted_ii(events, spelling) == [(rel, False)]
    assert audit.opened(events, spelling) == {rel}


# --- INC-2 FIX7: a missing path resolves through its nearest existing ancestor ---------------------------------------
# (integrator 20261112-064200Z failure B: the focused run of 575f79dc alone)


@needs_pin
def test_a_missing_path_resolves_through_its_nearest_existing_ancestor(tmp_path):
    """INC-2 FIX7: a name that does not exist, under one or more folders that do not exist either, resolves through its
    nearest existing ancestor. Outside both roots (an import's probe of a ``.pyc`` in a missing ``__pycache__``, or a
    deeper missing path) it is out of scope; under the run root it is classified by its run-root path, so an unlisted
    one is still reported, as is a real unlisted stage read. A missing path under a dangling link stays unattributed."""

    root = _evidence_root(tmp_path)
    outside = tmp_path / "outside"
    (outside / "pkg").mkdir(parents=True)
    dangling = outside / "dangling"
    dangling.symlink_to(outside / "nowhere", target_is_directory=True)
    missing = [outside / "pkg" / "__pycache__" / "mod.cpython-312.pyc", outside / "gone" / "deeper" / "x.json",
               root / "missing_dir" / "x.json", dangling / "sub" / "x.json"]
    with audit.recorded_opens(root) as events:
        for path in missing:
            with pytest.raises(FileNotFoundError), open(path, "rb"):
                pass
        (root / "generated.json").read_bytes()
    real = os.path.realpath(outside)
    assert [getattr(p, "real", None) for p, _ in events][:2] == [
        os.path.join(real, "pkg", "__pycache__", "mod.cpython-312.pyc"), os.path.join(real, "gone", "deeper", "x.json")]
    assert _unlisted_ii(events, root) == [("generated.json", False), ("missing_dir/x.json", False),
                                          (audit.UNATTRIBUTED + str(dangling / "sub" / "x.json"), False)]


def test_an_import_inside_the_recording_is_not_reported_and_a_stage_read_still_is(tmp_path, monkeypatch):
    """INC-2 FIX7 (failures 1 and 2 of the integrator's focused run): a module first imported inside the recording, with
    no bytecode cache folder (as in the read-only container image), makes the interpreter open its source and probe a
    ``.pyc`` in a ``__pycache__`` that does not exist, both outside both roots. Neither is reported, and an unlisted
    run-root read in the same recording still is."""

    import importlib
    import sys

    name = "fix7_fresh_module"
    root = _evidence_root(tmp_path)
    mods = tmp_path / "mods"
    mods.mkdir()
    (mods / f"{name}.py").write_text("VALUE = 7\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(mods))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    sys.modules.pop(name, None)
    try:
        with audit.recorded_opens(root) as events:
            assert importlib.import_module(name).VALUE == 7
            (root / "generated.json").read_bytes()
    finally:
        sys.modules.pop(name, None)
    cache = os.path.join(os.path.realpath(mods), "__pycache__")
    assert not (mods / "__pycache__").exists()
    assert any(str(getattr(p, "real", "")).startswith(cache) for p, _ in events)   # the probe was recorded
    assert _unlisted_ii(events, root) == [("generated.json", False)]


# --- INC-2 FIX9: class V, the reads of the record's section 7 checks (schema R27) -------------------------------------
# (integrator ruling 20261112-080300Z, option (i): the S15 instrumented test's 122 unlisted reads)


def test_class_v_admits_only_bound_reads_inside_the_record_checks(tmp_path, monkeypatch):
    """INC-2 FIX9 (schema R27 section 4.2, class V): under outcome (ii) a read observed inside
    ``freeze.check_nonrule_record`` is admitted when its path is in the verification set. Reported stay: an unbound
    read inside the window, a bound read before or after it, a write inside it, every such read under outcome (i), and
    every such read once the events are copied to a plain list (no windows)."""

    from cxr_audit.stageio import freeze

    root = _evidence_root(tmp_path)
    bound, unbound = root / "formal" / "x" / "A_train.parquet", root / "generated.json"
    written = bound.parent / "w.json"
    bound.parent.mkdir(parents=True)
    bound.write_bytes(b"x")

    def checks(*_args, **_kwargs):
        bound.read_bytes()
        unbound.read_bytes()
        written.write_text("{}", encoding="utf-8")

    kwargs = {"run_root": root, "cell": CELL, "fit_id": FIT, "synthetic": True, "frozen_present": False,
              "outcome": "ii", "evidence": EVIDENCE_REL,
              "verification": {"formal/x/A_train.parquet", "formal/x/w.json"}}
    monkeypatch.setattr(freeze, "check_nonrule_record", checks)
    with audit.recorded_opens(root) as inside:
        freeze.check_nonrule_record(None, None)
    assert len(inside.windows) == 1 and inside.windows[0][1] - inside.windows[0][0] == len(inside) == 3
    assert audit.unlisted(inside, **kwargs) == [("formal/x/w.json", True), ("generated.json", False)]
    everything = [("formal/x/A_train.parquet", False), ("formal/x/w.json", True), ("generated.json", False)]
    assert audit.unlisted(inside, **{**kwargs, "outcome": "i"}) == everything
    assert audit.unlisted(list(inside), **kwargs) == everything

    # INC-2 FIX10 (reviewer 2 FIX9 note N1): the read before and the read after the window name distinct bound paths,
    # so an off-by-one at either end of the window cannot hide behind the other side's report of the same path
    before, after = bound.parent / "A_before.parquet", bound.parent / "A_after.parquet"
    for path in (before, after):
        path.write_bytes(b"x")
    monkeypatch.setattr(freeze, "check_nonrule_record", lambda *_args, **_kwargs: None)
    with audit.recorded_opens(root) as around:
        before.read_bytes()
        freeze.check_nonrule_record(None, None)
        after.read_bytes()
    assert around.windows == [(1, 1, frozenset())]
    both = {"formal/x/A_before.parquet", "formal/x/A_after.parquet"}
    assert audit.unlisted(around, **{**kwargs, "verification": both}) == [
        ("formal/x/A_after.parquet", False), ("formal/x/A_before.parquet", False)]

    def refusing(*_args, **_kwargs):
        bound.read_bytes()
        raise freeze.NonruleRecordError([("R8", "SYNTHETIC-TEST-ONLY refusal")])

    monkeypatch.setattr(freeze, "check_nonrule_record", refusing)
    with audit.recorded_opens(root) as refused, pytest.raises(freeze.NonruleRecordError):
        freeze.check_nonrule_record(None, None)
    assert refused.windows == [(0, 1, frozenset())]           # a refusing check grants nothing (INC-2 FIX10)
    assert audit.unlisted(refused, **{k: v for k, v in kwargs.items() if k != "verification"}) == [
        ("formal/x/A_train.parquet", False)]


RECEIPT_REL = "transitions/b/seed17/transition_fit_full_train_only.json"
SHA0 = "0" * 64


def _ctx(root: Path):
    import types

    from cxr_audit.stageio.layout import Layout

    return types.SimpleNamespace(root=root, layout=Layout(root))


def _latent_names(ctx, part: str) -> list[str]:
    from cxr_audit.stageio import freeze

    return [freeze._rel(ctx, p) for p in freeze.latent_files(ctx, "b", PRIMARY_SEED, "full", part)]


def _receipt_bytes(ctx, parts=("train", "validation_select"), **change) -> bytes:
    """A labelled synthetic full-train-only receipt with the R23 structure (section 4.7) for unit ``b/s17``."""

    from cxr_audit.stageio import freeze
    from cxr_audit.stageio.fitting import FULL_TRAIN_ONLY_PRODUCER

    reads = []
    for part in parts:
        a, logits, sidecar = _latent_names(ctx, part)
        reads.append({"fit": "full", "partition": part, "schema": freeze.PRODUCER_READ_SCHEMA,
                      "atomicity": freeze.PRODUCER_ATOMICITY, "sidecar_digest_source": freeze.PRODUCER_SIDECAR_DIGEST,
                      "a_file": a, "logits_file": logits, "sidecar_file": sidecar, "a_sha256": SHA0,
                      "logits_sha256": SHA0, "sidecar_sha256": SHA0, **change})
    doc = {"synthetic_test_only": True, "producer_receipts": {
        "schema": freeze.PRODUCER_RECEIPTS_SCHEMA, "producer": FULL_TRAIN_ONLY_PRODUCER, "reads": reads}}
    return json.dumps(doc, sort_keys=True).encode("utf-8")


def _verified_record(receipt_sha256: str) -> dict:
    """A labelled synthetic record as ``check_nonrule_record`` returns it, with one entry of each binding kind."""

    return {
        "freeze_chain": {"protocol_tag": {"path": "PROTOCOL_TAG.json", "sha256": SHA0},
                         "frozen_encoders": {"path": "FROZEN_ENCODERS.json", "sha256": SHA0},
                         "encoder_inventory": {"path": "freeze/encoders_inventory.json", "sha256": SHA0}},
        "synthetic_run_sha256": SHA0, "inventory": {"path": "freeze/nonrule_inventory.json", "sha256": SHA0},
        "s12_paths": {"a/s17": {"path": "joint", "path_evidence": {"path": "transitions/a/seed17/transition_fit.json",
                                                                   "sha256": SHA0}},
                      "b/s17": {"path": "full_train_only",
                                "path_evidence": {"path": RECEIPT_REL, "sha256": receipt_sha256}}},
        "locked": {"products": {"reconstructed/a.parquet": {"sha256": SHA0},
                                "reconstructed/no_digest.parquet": {"sha256": None}},
                   "decoders": {"transitions/a/seed17/transition_fit.json": {"file_sha256": SHA0}},
                   "etm_inputs": {"checkpoints/S06-a-s17-lr1e-04/best_weights.pt": {
                       "sha256": SHA0, "role": "checkpoint_weights", "partition": None, "binding": "file_sha256"},
                       GEOMETRY_SEALED: {"sha256": SHA0, "role": "reference_geometry",
                                         "partition": "validation_select", "binding": "manifest_recorded_sha256"}},
                   "repo_inputs": {"configs/v4/study_v4.yaml": {"sha256": SHA0}}},
        "rule_files_present": {"thresholds/a/seed17/thresholds.json": {"sha256": SHA0}},
    }


GEOMETRY_SEALED = "contracts/validation_select/reference_geometry_padchest_gr.parquet"


def test_the_verification_set_is_the_verified_records_digest_bindings_and_its_authenticated_receipts(tmp_path):
    """INC-2 FIX9, FIX10 (schemas R27, R28 class V): :func:`evaluation.etm_verification_reads` of the record the checks
    returned is every path the record binds with a SHA-256 in its own entry (never an entry without one, and never the
    sealed geometry bound by ``manifest_recorded_sha256``), the record's JSON schema in the repository, and the R23
    files of a full-train-only receipt only when the receipt's bytes hash to ``path_evidence.sha256`` and hold the R23
    structure (Codex fix-check 1 finding 1). It opens no file."""

    import hashlib

    from cxr_audit.stageio import freeze

    root = tmp_path / "run"
    ctx = _ctx(root)
    data = _receipt_bytes(ctx)
    record = _verified_record(hashlib.sha256(data).hexdigest())
    base = {"PROTOCOL_TAG.json", "FROZEN_ENCODERS.json", "freeze/encoders_inventory.json", synthetic.MARKER,
            "freeze/nonrule_inventory.json", "transitions/a/seed17/transition_fit.json", RECEIPT_REL,
            "reconstructed/a.parquet", "checkpoints/S06-a-s17-lr1e-04/best_weights.pt",
            "thresholds/a/seed17/thresholds.json", "repo:configs/v4/study_v4.yaml",
            "repo:" + freeze.NONRULE_JSON_SCHEMA}
    latents = {*_latent_names(ctx, "train"), *_latent_names(ctx, "validation_select")}
    granted = evaluation.etm_verification_reads(ctx, record, {RECEIPT_REL: data})
    assert granted == base | latents
    assert GEOMETRY_SEALED not in granted and "reconstructed/no_digest.parquet" not in granted
    assert not root.exists()                                                    # nothing was opened or made

    def receipt_names(blob: bytes | None, digest: str | None = None) -> set[str]:
        sha = digest or (hashlib.sha256(blob).hexdigest() if blob is not None else SHA0)
        return set(evaluation.etm_verification_reads(ctx, _verified_record(sha), {} if blob is None else {
            RECEIPT_REL: blob})) - base

    assert receipt_names(None) == set()                                         # no bytes read at window time
    assert receipt_names(data + b" ", hashlib.sha256(data).hexdigest()) == set()   # bytes not the bound ones
    unbound = _receipt_bytes(ctx, a_file="generated.json")                      # digest-true, R23 names wrong
    assert receipt_names(unbound) == set()
    assert receipt_names(_receipt_bytes(ctx, fit="fold1")) == set()             # not the full-train read set
    assert receipt_names(_receipt_bytes(ctx, parts=("validation_select",))) == set()   # (full, train) not first
    assert receipt_names(_receipt_bytes(ctx, a_sha256=None)) == set()           # a read without its digest
    assert receipt_names(_receipt_bytes(ctx, schema="x")) == set()
    assert receipt_names(b"\xff") == set()                                      # not UTF-8 JSON
    assert evaluation.etm_read_class("reconstructed/a.parquet", cell="a", fit_id="x", synthetic=True, outcome="ii",
                                     verification=granted) == "V"
    assert evaluation.etm_read_class("reconstructed/a.parquet", cell="a", fit_id="x", synthetic=True, outcome="i",
                                     verification=granted) is None


def test_class_v_is_captured_at_the_window_and_never_from_files_read_later(tmp_path, monkeypatch):
    """INC-2 FIX10 (Codex fix-check 1 finding 1; schema R28): the verification set is fixed when the checks return the
    record they verified, from that record and the receipt bytes read then. An unbound read inside the window stays
    reported after the record and a receipt on disk are changed to name it, and after they are restored (removed)."""

    from cxr_audit.stageio import freeze

    root = _evidence_root(tmp_path)
    ctx = _ctx(root)
    verified = _verified_record(SHA0)                    # its receipt is absent at window time: none of its names
    product = root / "reconstructed" / "a.parquet"
    product.parent.mkdir(parents=True)
    product.write_bytes(b"a")

    def checks(*_args, **_kwargs):
        product.read_bytes()
        (root / "generated.json").read_bytes()
        return verified

    monkeypatch.setattr(freeze, "check_nonrule_record", checks)
    with audit.recorded_opens(root) as events:
        freeze.check_nonrule_record(ctx, None)
    ((start, end, granted),) = events.windows
    assert (start, end) == (0, 2)
    assert "reconstructed/a.parquet" in granted and "generated.json" not in granted
    assert not set(_latent_names(ctx, "train")) & granted
    assert _unlisted_ii(events, root) == [("generated.json", False)]

    changed = {**verified, "locked": {**verified["locked"], "products": {
        **verified["locked"]["products"], "generated.json": {"sha256": SHA0}}}}
    (root / freeze.NONRULE_PREFREEZE).write_text(json.dumps(changed), encoding="utf-8")
    (root / RECEIPT_REL).parent.mkdir(parents=True)
    (root / RECEIPT_REL).write_bytes(_receipt_bytes(ctx, a_file="generated.json"))
    assert _unlisted_ii(events, root) == [("generated.json", False)]
    (root / freeze.NONRULE_PREFREEZE).unlink()
    (root / RECEIPT_REL).unlink()
    assert _unlisted_ii(events, root) == [("generated.json", False)]
    assert events.windows == [(start, end, granted)]


# --- INC-2 FIX11: the sealed outcome payloads are phase-aware (schema R29; Codex FIX10 fix-check 2 finding 1) ---------

SEALED_PAYLOADS = [f"contracts/{part}/{kind}_{DATASET}.parquet" for part in evaluation.ETM_SEALED_PARTITIONS
                   for kind in ("B", "Y", "reference_geometry")]


@pytest.mark.parametrize("synthetic_mode", [False, True])
def test_a_sealed_payload_is_refused_under_outcome_ii_before_any_row_or_class_v(synthetic_mode):
    """INC-2 FIX11: under outcome (ii) every sealed outcome payload of validation_select, validation_gate and test is
    refused, also when class V would name it, except the validation_select geometry read in Phase B (after the
    attempt entry, outside the record checks), which then matches its D row. Outcome (i), the train geometry and the
    validation_select ETM canvases are unchanged."""

    assert GEOMETRY_SEALED in SEALED_PAYLOADS and evaluation.ETM_PHASE_B_READS == (GEOMETRY_SEALED,)
    assert len(SEALED_PAYLOADS) == 9
    for rel in SEALED_PAYLOADS:
        assert evaluation.etm_sealed_payload(rel)
        assert klass(rel, synthetic=synthetic_mode, outcome="ii", verification={rel}) is None
        assert klass(rel, synthetic=synthetic_mode, outcome="ii", verification={rel}, frozen_present=True,
                     class_m={rel}) is None
        expected = "D" if rel == GEOMETRY_SEALED else None
        assert klass(rel, synthetic=synthetic_mode, outcome="ii", phase_b=True) == expected
        assert klass(rel, synthetic=synthetic_mode, outcome="i") == expected                    # as before FIX11
    train = f"contracts/train/reference_geometry_{DATASET}.parquet"
    assert not evaluation.etm_sealed_payload(train)
    assert klass(train, synthetic=synthetic_mode, outcome="ii") == "D"
    canvas = f"canvases/{DATASET}/etm/validation_select/identity.json"
    assert not evaluation.etm_sealed_payload(canvas) and klass(canvas, synthetic=synthetic_mode, outcome="ii") == "D"
    assert evaluation.etm_attempt_entry(f"etm/{CELL}/seed{PRIMARY_SEED}/attempts/20261112T000000Z.json", CELL)
    assert not evaluation.etm_attempt_entry(f"etm/other/seed{PRIMARY_SEED}/attempts/20261112T000000Z.json", CELL)
    assert not evaluation.etm_attempt_entry(f"etm/{CELL}/seed{PRIMARY_SEED}/etm.json", CELL)


def test_a_premature_geometry_read_stays_reported_in_any_window_or_before_the_attempt_entry(tmp_path, monkeypatch):
    """INC-2 FIX11 (Codex FIX10 fix-check 2 finding 1's regression): a read of the sealed validation_select geometry
    inside a successful checker window and inside a refusing one stays reported, even when the window's verification
    set names it. So does a read before S15's attempt entry, and a read after it inside a later window. The designed
    Phase B read, after the attempt entry and outside every window, is admitted."""

    from cxr_audit.stageio import freeze

    root = _evidence_root(tmp_path)
    ctx = _ctx(root)
    geometry = root / GEOMETRY_SEALED
    geometry.parent.mkdir(parents=True)
    geometry.write_bytes(b"sealed synthetic stand-in")
    attempt = root / "etm" / CELL / f"seed{PRIMARY_SEED}" / "attempts" / "20261112T000000Z.json"
    attempt.parent.mkdir(parents=True)
    reported = [(GEOMETRY_SEALED, False)]

    def succeeding(*_args, **_kwargs):
        geometry.read_bytes()
        return _verified_record(SHA0)

    def refusing(*_args, **_kwargs):
        geometry.read_bytes()
        raise freeze.NonruleRecordError([("R8", "SYNTHETIC-TEST-ONLY refusal")])

    monkeypatch.setattr(freeze, "check_nonrule_record", succeeding)
    with audit.recorded_opens(root) as ok:
        freeze.check_nonrule_record(ctx, None)
    assert GEOMETRY_SEALED not in ok.windows[0][2]                      # FIX10: V excludes it ...
    assert _unlisted_ii(ok, root) == reported                          # ... and FIX11: the D row does not admit it
    assert audit.unlisted(ok, run_root=root, cell=CELL, fit_id=FIT, synthetic=True, frozen_present=False,
                          outcome="ii", evidence=EVIDENCE_REL, verification={GEOMETRY_SEALED}) == reported

    monkeypatch.setattr(freeze, "check_nonrule_record", refusing)
    with audit.recorded_opens(root) as refused, pytest.raises(freeze.NonruleRecordError):
        freeze.check_nonrule_record(ctx, None)
    assert refused.windows == [(0, 1, frozenset())] and _unlisted_ii(refused, root) == reported

    entry = {"synthetic_test_only": True}
    with audit.recorded_opens(root) as early:                           # outside any window, before the attempt
        geometry.read_bytes()
        freeze._write_once(attempt.with_name("early.json"), entry)
    assert _unlisted_ii(early, root) == reported

    monkeypatch.setattr(freeze, "check_nonrule_record", succeeding)
    with audit.recorded_opens(root) as late_window:                     # after the attempt, but inside a window
        freeze._write_once(attempt.with_name("late.json"), entry)
        freeze.check_nonrule_record(ctx, None)
    assert late_window.created and _unlisted_ii(late_window, root) == reported

    with audit.recorded_opens(root) as phase_b:                         # the designed Phase B read
        freeze._write_once(attempt, entry)                              # the section 6 writer: O_CREAT | O_EXCL
        geometry.read_bytes()
    assert phase_b.created == [0] and _unlisted_ii(phase_b, root) == []
    assert _unlisted_ii(list(phase_b), root) == reported                # FIX12: a plain list holds no creation


def test_only_an_observed_exclusive_creation_of_a_new_attempt_entry_starts_phase_b(tmp_path):
    """INC-2 FIX12 (Codex FIX11 fix-check 3 finding 1; schema R30): Phase B starts only at the observed, successful
    ``O_CREAT | O_EXCL`` write-mode creation of a new attempt entry of this cell (``freeze._write_once``). An
    ``O_RDONLY | O_CREAT`` reopen of an existing older attempt (recorded as a write, and an admitted O open), an
    ordinary read of it, a non-exclusive write, a failed exclusive open of an existing entry and another cell's new
    entry each leave a later geometry read reported; the real new entry then admits it."""

    from cxr_audit.stageio import freeze

    root = _evidence_root(tmp_path)
    geometry = root / GEOMETRY_SEALED
    geometry.parent.mkdir(parents=True)
    geometry.write_bytes(b"sealed synthetic stand-in")
    attempts = root / "etm" / CELL / f"seed{PRIMARY_SEED}" / "attempts"
    attempts.mkdir(parents=True)
    old = attempts / "20261111T000000Z.json"
    old.write_text("{}", encoding="utf-8")                             # a prior attempt entry, before the recording
    entry = {"synthetic_test_only": True}
    reported = [(GEOMETRY_SEALED, False)]

    with audit.recorded_opens(root) as reopened:                        # Codex's scenario, then the real new entry
        os.close(os.open(old, os.O_RDONLY | os.O_CREAT))
        geometry.read_bytes()
        freeze._write_once(attempts / "20261112T000000Z.json", entry)
    assert (str(old), True) in [(str(p), w) for p, w in reopened]       # the generic write flag still holds ...
    assert reopened.created == [2]                                      # ... but only the new entry was a creation
    assert _unlisted_ii(reopened, root) == reported

    with audit.recorded_opens(root) as plain_read:
        old.read_bytes()
        geometry.read_bytes()
    assert _unlisted_ii(plain_read, root) == reported

    with audit.recorded_opens(root) as overwrite:                       # a write, but not an exclusive creation
        os.close(os.open(attempts / "20261112T000001Z.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC))
        geometry.read_bytes()
    assert overwrite.created == [] and _unlisted_ii(overwrite, root) == reported

    with audit.recorded_opens(root) as refused_create:                  # O_EXCL on an existing entry fails
        with pytest.raises(FileExistsError):
            os.open(old, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        geometry.read_bytes()
    assert refused_create.created == [] and _unlisted_ii(refused_create, root) == reported

    other = root / "etm" / "other_cell" / f"seed{PRIMARY_SEED}" / "attempts" / "20261112T000000Z.json"
    with audit.recorded_opens(root) as elsewhere:                       # another cell's new entry
        freeze._write_once(other, entry)
        geometry.read_bytes()
    assert elsewhere.created == [0] and (GEOMETRY_SEALED, False) in _unlisted_ii(elsewhere, root)

    with audit.recorded_opens(root) as designed:
        freeze._write_once(attempts / "20261112T000002Z.json", entry)
        geometry.read_bytes()
    assert designed.created == [0] and _unlisted_ii(designed, root) == []


@pytest.mark.parametrize("rel", ["../FROZEN_RULES.json", "/PROTOCOL_TAG.json", "__PIXTRA_DRIVE_ROOT_82179DA17054__/run/PROTOCOL_TAG.json",
                                 "canvases\\padchest_gr\\etm\\train\\identity.json", "repo:configs/../pyproject.toml",
                                 "repo:/etc/passwd", "", "repo:"])
def test_a_path_r15_refuses_is_never_admitted(rel):
    assert klass(rel, synthetic=True, frozen_present=True, outcome="ii", class_m={rel}) is None


# --- R9's class-M check, both marker modes ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", [FIXTURE, DEFERRED])
def test_class_m_is_the_projection_of_the_marker(tmp_path, mode):
    """M = P, the marker keys are P union K and K stays out of M: K is PROTOCOL_TAG.json and FROZEN_ENCODERS.json in
    fixture mode (P then holds the Freeze 2 inventory), PROTOCOL_TAG.json alone in deferred mode. Fails without O7: no
    ``etm_class_m``."""

    p = write_fixture(tmp_path, mode)
    k = set(synthetic.fixture_markers(mode))
    assert k == ({"PROTOCOL_TAG.json", "FROZEN_ENCODERS.json"} if mode == FIXTURE else {"PROTOCOL_TAG.json"})
    assert (synthetic.FREEZE2_INVENTORY in p) is (mode == FIXTURE)
    m = evaluation.etm_class_m(tmp_path)
    assert m == p and not m & k
    assert evaluation.etm_class_m_globs(mode) == ((*synthetic.FIXTURE_GLOBS, synthetic.FREEZE2_INVENTORY)
                                                  if mode == FIXTURE else synthetic.FIXTURE_GLOBS)


def _extra_key(root, mode):
    data = json.loads((root / synthetic.MARKER).read_text(encoding="utf-8"))
    write_marker(root, mode, {**data["fixtures"], "contracts/extra.manifest.json": "0" * 64})


def _missing_k(root, mode):
    data = json.loads((root / synthetic.MARKER).read_text(encoding="utf-8"))
    write_marker(root, mode, {k: v for k, v in data["fixtures"].items() if k != "PROTOCOL_TAG.json"})


def _wrong_digest(root, mode):
    path = root / "checkpoints" / "S07-a" / "fit_record.json"
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")


def _unlisted_file(root, mode):
    path = root / "checkpoints" / "S07-b" / "fit_record.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")


@pytest.mark.parametrize("mode", [FIXTURE, DEFERRED])
@pytest.mark.parametrize("change", [_extra_key, _missing_k, _wrong_digest, _unlisted_file])
def test_class_m_refuses_a_marker_that_is_not_the_projection(tmp_path, mode, change):
    """A marker key outside P union K, a missing member of K, a member of P with a wrong digest, and a fixture file
    the marker does not list are each refused (R9). Fails without O7: no ``etm_class_m``."""

    write_fixture(tmp_path, mode)
    change(tmp_path, mode)
    with pytest.raises(ContractError, match="R9"):
        evaluation.etm_class_m(tmp_path)


@pytest.mark.parametrize("mode", [FIXTURE, DEFERRED])
def test_class_m_refuses_declared_globs_that_differ_from_synthetic_py(tmp_path, monkeypatch, mode):
    """Fails without O7: no ``etm_class_m``."""

    write_fixture(tmp_path, mode)
    monkeypatch.setattr(synthetic, "FIXTURE_GLOBS", (*synthetic.FIXTURE_GLOBS, "rules/*.json"))
    with pytest.raises(ContractError, match="R9"):
        evaluation.etm_class_m(tmp_path)


# --- the instrumentation and the real-mode tripwire ------------------------------------------------------------------

def test_the_instrumentation_catches_an_unlisted_read_and_passes_a_listed_one(tmp_path):
    """Run-root and repository opens through ``Path``, ``np.load`` (memory map) and PyArrow's native Parquet reader are
    recorded; listed reads and an O write pass; an unlisted run-root read, an unlisted repository read and a write to a
    D input are caught. Fails without O7: no ``etm_read_class`` (and no instrumented reader)."""

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from cxr_audit.config import repo_root

    tag, out = tmp_path / "PROTOCOL_TAG.json", tmp_path / OUT.format(cell=CELL) / "etm.json"
    geometry = tmp_path / "contracts" / "validation_select" / f"reference_geometry_{DATASET}.parquet"
    sealed = tmp_path / "contracts" / "test" / f"Y_{DATASET}.parquet"
    cache = tmp_path / "canvases" / DATASET / "etm" / "train" / "units" / "u000" / "canvases.npy"
    for path in (geometry, sealed, cache, out):
        path.parent.mkdir(parents=True, exist_ok=True)
    tag.write_text("{}", encoding="utf-8")
    pq.write_table(pa.table({"a": [1]}), geometry)
    pq.write_table(pa.table({"a": [1]}), sealed)
    np.save(cache, np.zeros(3))
    kwargs = {"run_root": tmp_path, "cell": CELL, "fit_id": FIT, "synthetic": False, "frozen_present": False}
    with audit.recorded_opens(tmp_path) as listed:
        tag.read_text(encoding="utf-8")
        pq.read_table(geometry)
        mapped = np.load(cache, mmap_mode="r")
        (repo_root() / "configs" / "v4" / "models.yaml").read_bytes()
        out.write_text("{}", encoding="utf-8")
    assert mapped.shape == (3,)
    del mapped
    rel = {p: p.relative_to(tmp_path).as_posix() for p in (geometry, sealed, cache)}
    expected = {"PROTOCOL_TAG.json", rel[geometry], rel[cache], "repo:configs/v4/models.yaml"}
    assert expected <= audit.opened(listed, tmp_path)
    assert audit.opened(listed, tmp_path, write=True) == {out.relative_to(tmp_path).as_posix()}
    assert audit.unlisted(listed, **kwargs) == []
    with audit.recorded_opens(tmp_path) as caught:
        pq.read_table(sealed)
        (repo_root() / "pyproject.toml").read_bytes()
        with tag.open("a", encoding="utf-8"):
            pass
    assert set(audit.unlisted(caught, **kwargs)) == {(rel[sealed], False), ("repo:pyproject.toml", False),
                                                     ("PROTOCOL_TAG.json", True)}


def test_real_mode_tripwire_s15_refuses_at_real_input_acceptance(tmp_path, monkeypatch):
    """Reviewer 2 R8 finding 3 (P3): a real run root with a valid Freeze 1 chain and a valid frozen-heads file reaches
    ``frozen_head_order`` -> ``contract.read_manifest`` and refuses at ``require_real_input_acceptance`` before the
    master manifest is opened; every open before the refusal is a closure read (or an outcome-(i) gate read) and none
    is a write. This test fails as soon as S15 no longer refuses there, which starts the instrumented re-check of the
    real branch past ``contract.py:481``. Fails without O7: no ``etm_read_class``."""

    import shutil

    import yaml

    from cxr_audit import cli
    from cxr_audit.config import REPO_ENV, repo_root
    from cxr_audit.provenance import gating
    from cxr_audit.stageio import contract
    from cxr_audit.stageio.freeze import HEADS_FROZEN, RULES_INVENTORY

    repo, root = tmp_path / "repo", tmp_path / "run"
    for name in ("configs", "registry"):
        shutil.copytree(repo_root() / name, repo / name)
    monkeypatch.setenv(REPO_ENV, str(repo))
    monkeypatch.delenv(synthetic.ENV, raising=False)
    policy = contract.head_selection_policy()
    heads = {"schema": contract.HEADS_SCHEMA, "heads_status": "FROZEN", "source_s01_manifest_sha256": "0" * 64,
             "head_selection_policy": policy, "head_selection_policy_sha256": sha256_json(policy),
             "registry_sha256": contract.load_registry().sha256,
             "registry_hash_encoding": contract.REGISTRY_HASH_ENCODING,
             "head_order": [h["id"] for h in synthetic.HEAD_DEFINITIONS],
             "head_definitions": [{**h, "positive_train_studies": policy["min_positive_train_studies"]}
                                  for h in synthetic.HEAD_DEFINITIONS]}
    (repo / HEADS_FROZEN).parent.mkdir(parents=True, exist_ok=True)
    (repo / HEADS_FROZEN).write_text(yaml.safe_dump(heads, sort_keys=False), encoding="utf-8")
    (root / RULES_INVENTORY).parent.mkdir(parents=True)
    (root / RULES_INVENTORY).write_text(json.dumps({"synthetic": False}), encoding="utf-8")
    gating.write_marker(root, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="a" * 40,
                                                       osf_registration_id="tripwire-test"))
    gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints={FIT: "0" * 64}))
    inventory = {RULES_INVENTORY: sha256_file(root / RULES_INVENTORY)}            # binds the real-mode inventory
    gating.write_marker(root, gating.FrozenRulesMarker(transitions=inventory, cut_points={"cut_points": "0" * 64},
                                                       rulebooks={"rulebook": "0" * 64}, tier_criteria_sha256="0" * 64))
    original, raised = contract.require_real_input_acceptance, []

    def spy(what):
        try:
            original(what)
        except ContractError:
            raised.append(what)
            raise

    monkeypatch.setattr(contract, "require_real_input_acceptance", spy)
    with audit.recorded_opens(root) as events:
        assert cli.main(["etm", "--cell", CELL, "--run-root", str(root)]) == cli.EXIT_REFUSED
    assert raised == [f"B_{DATASET}.manifest.json"]                     # refused there, and only there
    reads = audit.opened(events, root)
    assert "repo:" + HEADS_FROZEN in reads and "FROZEN_RULES.json" in reads
    assert f"contracts/B_{DATASET}.manifest.json" not in reads
    assert audit.opened(events, root, write=True) == set()
    assert audit.unlisted(events, run_root=root, cell=CELL, fit_id=FIT, synthetic=False, frozen_present=False) == []


def test_a_parquet_path_collection_is_recorded_and_unobservable_sources_are_refused(tmp_path):
    """Codex O7 finding 4 = reviewer 2 O7 finding 4: a one-element path list reaches PyArrow's native reader, so each of
    its paths is recorded and the unlisted payload is caught. A directory (dataset) source and an unknown source form
    are refused, because their member opens cannot be observed. Fails at ac4b7fff: the list was dropped unrecorded."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    sealed = tmp_path / "contracts" / "test" / f"Y_{DATASET}.parquet"
    sealed.parent.mkdir(parents=True)
    pq.write_table(pa.table({"a": [1]}), sealed)
    kwargs = {"run_root": tmp_path, "cell": CELL, "fit_id": FIT, "synthetic": False, "frozen_present": False}
    with audit.recorded_opens(tmp_path) as events:
        pq.read_table([str(sealed)])
    assert audit.unlisted(events, **kwargs) == [(sealed.relative_to(tmp_path).as_posix(), False)]
    with audit.recorded_opens():
        with pytest.raises(audit.UnobservedSource):
            pq.read_table(str(sealed.parent))
        with pytest.raises(audit.UnobservedSource):
            pq.read_table(object())


def test_a_native_arrow_file_is_refused_and_in_memory_or_python_files_pass(tmp_path):
    """Reviewer 2 O7 fix-check finding 1: an ``OSFile``, a ``memory_map`` or an ``input_stream`` of a path opens its
    file natively, unobserved by the hook, so every audited reader and the writer refuse it. An in-memory Arrow
    source (``BufferReader``, ``BufferOutputStream``), a ``PythonFile`` and a Python file object pass, and the hook
    records the Python opens behind them. Fails at f369f8e5: any ``pa.NativeFile`` passed unrecorded."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    sealed = tmp_path / "contracts" / "test" / f"Y_{DATASET}.parquet"
    sealed.parent.mkdir(parents=True)
    pq.write_table(pa.table({"a": [1]}), sealed)
    kwargs = {"run_root": tmp_path, "cell": CELL, "fit_id": FIT, "synthetic": False, "frozen_present": False}
    with audit.recorded_opens(tmp_path) as events:
        for native in (pa.memory_map, pa.OSFile, pa.input_stream):
            with native(str(sealed)) as source, pytest.raises(audit.UnobservedSource):
                pq.read_table(source)
        with pa.OSFile(str(sealed)) as source, pytest.raises(audit.UnobservedSource):
            pq.ParquetFile(source)
        with pa.memory_map(str(sealed)) as source, pytest.raises(audit.UnobservedSource):
            pq.read_schema(source)
        with pa.OSFile(str(tmp_path / "out.parquet"), mode="w") as sink, pytest.raises(audit.UnobservedSource):
            pq.write_table(pa.table({"a": [2]}), sink)
        assert audit.unlisted(events, **kwargs) == []
        assert pq.read_table(pa.BufferReader(sealed.read_bytes())).num_rows == 1
        with sealed.open("rb") as handle:
            assert pq.read_table(handle).num_rows == 1
        with sealed.open("rb") as handle:
            assert pq.read_table(pa.PythonFile(handle, mode="r")).num_rows == 1
        pq.write_table(pa.table({"a": [3]}), pa.BufferOutputStream())
    assert audit.unlisted(events, **kwargs) == [(sealed.relative_to(tmp_path).as_posix(), False)]


def test_an_escaping_link_and_data_the_old_exclusions_hid_are_caught(tmp_path, monkeypatch):
    """Codex O7 finding 3 = reviewer 2 O7 finding 2: paths keep their lexical root, so an in-root link whose target is
    outside both roots is reported as an escape (even under a listed name), and only the repository's own code
    (``src/cxr_audit`` modules and bytecode cache, the top-level ``.venv/``) is excluded. A ``.pth`` weights file, data
    named like code or under a nested ``site-packages`` or ``.venv`` folder, and a written ``.py`` file are caught.
    Fails at ac4b7fff: the escapes resolved outside both roots and the exclusions dropped the rest."""

    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq

    from cxr_audit.config import REPO_ENV, repo_root

    run, outside, repo = tmp_path / "run", tmp_path / "outside", tmp_path / "repo"
    (run / "contracts" / "test").mkdir(parents=True)
    outside.mkdir()
    pq.write_table(pa.table({"a": [1]}), outside / "payload.parquet")
    (outside / "tag.json").write_text("{}", encoding="utf-8")
    try:
        (run / "contracts" / "test" / f"Y_{DATASET}.parquet").symlink_to(outside / "payload.parquet")
        (run / "PROTOCOL_TAG.json").symlink_to(outside / "tag.json")
    except OSError:
        pytest.skip("this platform cannot create symbolic links")
    # INC-2 FIX7: classifying a real-branch read consults the factorial cells, which load study_v4.yaml from the
    # repository root this test redirects; the copy is made before the recording, so it is never an open under audit.
    study = repo / "configs" / "v4" / "study_v4.yaml"
    study.parent.mkdir(parents=True)
    shutil.copyfile(repo_root() / "configs" / "v4" / "study_v4.yaml", study)
    hidden = ["artifacts/w.pth", "data/payload.py", "evidence/.venv/payload.json", "lib/site-packages/x.json",
              "src/cxr_audit/notes.json"]
    code = ["src/cxr_audit/mod.py", ".venv/lib/site-packages/pkg/data.json"]
    for rel in (*hidden, *code):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(b"x")
    cache = repo / "src" / "cxr_audit" / "__pycache__" / "mod.cpython-312.pyc.140000"
    cache.parent.mkdir()
    monkeypatch.setenv(REPO_ENV, str(repo))
    with audit.recorded_opens(run) as events:
        pq.read_table(run / "contracts" / "test" / f"Y_{DATASET}.parquet")
        (run / "PROTOCOL_TAG.json").read_text(encoding="utf-8")
        for rel in (*hidden, *code):
            (repo / rel).read_bytes()
        (repo / "src" / "cxr_audit" / "new.py").write_text("", encoding="utf-8")
        cache.write_bytes(b"")
    found = set(audit.unlisted(events, run_root=run, cell=CELL, fit_id=FIT, synthetic=False, frozen_present=False))
    assert found == {(f"escape:contracts/test/Y_{DATASET}.parquet", False), ("escape:PROTOCOL_TAG.json", False),
                     *(("repo:" + rel, False) for rel in hidden), ("repo:src/cxr_audit/new.py", True)}


def test_an_escape_through_repository_code_or_the_venv_is_reported_not_excluded(tmp_path, monkeypatch):
    """Codex O7 fix-check finding 1: the escape is decided before the code exclusion, so a ``src/cxr_audit`` module
    name or a top-level ``.venv/`` file that links outside both roots is reported, read and write. A real module read
    and a real ``.venv`` read stay excluded. Fails at f369f8e5: the exclusion returned before the escape check."""

    from cxr_audit.config import REPO_ENV

    run, outside, repo = tmp_path / "run", tmp_path / "outside", tmp_path / "repo"
    for folder in (run, outside, repo / "src" / "cxr_audit", repo / ".venv"):
        folder.mkdir(parents=True)
    (outside / "payload.py").write_bytes(b"x")
    (outside / "payload.parquet").write_bytes(b"x")
    links = {"src/cxr_audit/alias.py": outside / "payload.py", ".venv/alias.parquet": outside / "payload.parquet"}
    try:
        for rel, target in links.items():
            (repo / rel).symlink_to(target)
    except OSError:
        pytest.skip("this platform cannot create symbolic links")
    code = ["src/cxr_audit/mod.py", ".venv/data.json"]
    for rel in code:
        (repo / rel).write_bytes(b"x")
    monkeypatch.setenv(REPO_ENV, str(repo))
    with audit.recorded_opens(run) as events:
        for rel in links:
            (repo / rel).read_bytes()
            with (repo / rel).open("ab"):
                pass
        for rel in code:
            (repo / rel).read_bytes()
    assert all(audit.classify(str(repo / rel), run, repo) is None for rel in code)
    found = set(audit.unlisted(events, run_root=run, cell=CELL, fit_id=FIT, synthetic=False, frozen_present=False))
    assert found == {("escape:repo:" + rel, write) for rel in links for write in (False, True)}


def test_a_parent_traversal_after_a_link_is_reported_not_normalized_away(tmp_path, monkeypatch):
    """Codex O7 fix-check finding 2: ``R/hop`` links to ``U/subdir`` with ``U`` outside both roots, so the system opens
    ``R/hop/../PROTOCOL_TAG.json`` as ``U/PROTOCOL_TAG.json``. The open is recorded with its ``..`` and reported as an
    escape, not admitted as the D file ``R/PROTOCOL_TAG.json``. A ``..`` with no link keeps its normalized identity.
    Fails at f369f8e5: the recorder and ``classify`` collapsed ``hop/..`` lexically."""

    if os.name == "nt":
        pytest.skip("Windows collapses '..' before it resolves links, so this open stays inside the run root")
    from cxr_audit.config import REPO_ENV

    run, outside, repo = tmp_path / "run", tmp_path / "outside", tmp_path / "repo"
    for folder in (run / "sub", outside / "subdir", repo):
        folder.mkdir(parents=True)
    generated = json.dumps({"generated": "outside both roots"}).encode()
    (outside / "PROTOCOL_TAG.json").write_bytes(generated)
    (run / "PROTOCOL_TAG.json").write_bytes(b"{}")
    try:
        (run / "hop").symlink_to(outside / "subdir", target_is_directory=True)
    except OSError:
        pytest.skip("this platform cannot create symbolic links")
    monkeypatch.setenv(REPO_ENV, str(repo))
    traversal = os.path.join(str(run), "hop", os.pardir, "PROTOCOL_TAG.json")
    benign = os.path.join(str(run), "sub", os.pardir, "PROTOCOL_TAG.json")
    with audit.recorded_opens(run) as events:
        assert Path(traversal).read_bytes() == generated      # pathlib keeps the ".." it is given
        assert Path(benign).read_bytes() == b"{}"
    assert (traversal, False) in events
    assert audit.classify(traversal, run, repo) == ("hop/../PROTOCOL_TAG.json", True)
    assert audit.classify(benign, run, repo) == ("PROTOCOL_TAG.json", False)
    assert klass("PROTOCOL_TAG.json") == "D"
    assert audit.unlisted(events, run_root=run, cell=CELL, fit_id=FIT, synthetic=False,
                          frozen_present=False) == [("escape:hop/../PROTOCOL_TAG.json", False)]


@pytest.fixture(scope="module")
def deferred_post_s10(tmp_path_factory):
    """A post-S10 run root of a ``deferred`` synthetic marker: the suite's synthetic run before Freeze 2, then Freeze 2
    in the S10 writer's shape (the generated stand-in of tests/test_seed17_selection.py)."""

    pytest.importorskip("torch")
    from test_seed17_selection import _s10_freeze

    root = tmp_path_factory.mktemp("deferred_post_s10") / "run"
    assert synthetic.build_synthetic_run(root, cells=["cnxt_grid"], seeds=[17], seed=11,
                                         freeze2=False)["freeze2"] == DEFERRED
    _s10_freeze(root)
    return root


def test_the_deferred_verifier_reads_the_freeze2_inventory_for_a_nonfactorial_cell_as_d(deferred_post_s10,
                                                                                        monkeypatch):
    """Codex O7 finding 2 = reviewer 2 O7 finding 3 (R11): S15 for a non-factorial cell on a post-S10 ``deferred``
    root. ``context`` -> ``verify_marker`` -> ``_verify_freeze2`` reads the Freeze 2 inventory before the gate, which
    then refuses (no ``FROZEN_RULES.json``). The read is D for every cell in the synthetic branch, never M (outside P in
    deferred mode); the real selection route stays factorial-only; every open is admitted. Fails at ac4b7fff: the
    inventory was admitted for factorial cells only."""

    from cxr_audit import cli
    from cxr_audit.stageio import selection
    from cxr_audit.stageio.layout import CELLS

    root, inventory = deferred_post_s10, synthetic.FREEZE2_INVENTORY
    cell = next(c for c in CELLS if c not in selection.factorial_cells())
    monkeypatch.setenv(synthetic.ENV, "1")
    class_m = evaluation.etm_class_m(root)
    assert inventory not in class_m
    with audit.recorded_opens(root) as events:
        assert cli.main(["etm", "--cell", cell, "--run-root", str(root)]) == cli.EXIT_REFUSED
    assert {inventory, "FROZEN_ENCODERS.json", synthetic.MARKER} <= audit.opened(events, root)
    assert klass(inventory, cell=cell, synthetic=True, class_m=class_m) == "D"
    assert klass(inventory, cell=cell, synthetic=False) is None
    assert audit.opened(events, root, write=True) == set()
    assert audit.unlisted(events, run_root=root, cell=cell, fit_id=f"S07-{cell}-s17", synthetic=True,
                          frozen_present=False, class_m=class_m) == []
