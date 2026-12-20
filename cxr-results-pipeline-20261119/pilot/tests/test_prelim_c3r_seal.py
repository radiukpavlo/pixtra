"""The C3 seal checked at its own commit in C3r (gap 6, option A; ``prelim_g3_stage.check_seal_at``), without a stub of
``check_cell``: a real synthetic seal (``prelim_admit.seal_cell`` through the G2 test fixture) is admitted at a child
commit that adds a module, and refused when a seal-listed file differs at the seal commit, when the seal commit is not
an ancestor of HEAD, or when the seal's file list differs from the files at the seal commit. A throwaway git
repository in the test folder holds copies of the CPU step files and pilot/cxr_pilot/*.py; no real data."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
sys.path[:0] = [str(PILOT / "tests"), str(PILOT), str(REPO / "src")]
from cxr_pilot import prelim_admit as PA
from cxr_pilot import prelim_g3_stage as G
from test_prelim_admit import env, s03  # noqa: F401  (pytest fixtures)

CELL = "rn50_grid"
GIT = ["git", "-c", "user.name=synthetic", "-c", "user.email=__PIXTRA_CONTACT_FAA296D58B7D__", "-c", "core.autocrlf=false",
       "-c", "commit.gpgsign=false"]


def git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def commit(repo: Path, msg: str) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def world(env, tmp_path):  # noqa: F811
    env.full_cell(CELL)                                       # the real seal, hashed from this checkout's files
    repo = tmp_path / "gitrepo"
    repo.mkdir()
    git(repo, "init", "-q")
    files = [*PA.CPU_STEP_FILES, *sorted(p.relative_to(REPO).as_posix() for p in (PILOT / "cxr_pilot").glob("*.py"))]
    for f in files:
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / f, repo / f)
    (repo / "pilot" / "cxr_pilot" / "sub").mkdir()
    (repo / "pilot" / "cxr_pilot" / "sub" / "nested.py").write_text("# not top level\n", encoding="ascii")
    parent = commit(repo, "seal commit")
    return env, repo, parent


def test_seal_made_at_parent_is_admitted_at_a_child_adding_a_module(world):
    ev, repo, parent = world
    (repo / "pilot" / "cxr_pilot" / "added_after_c3.py").write_text("X = 1\n", encoding="ascii")
    commit(repo, "child adds a module")
    got = G.check_seal_at(ev.ctx, CELL, parent, repo)
    assert got["admitted"] is True and got["reason"] == PA.ADMITTED
    assert got == PA.check_cell(ev.ctx, CELL)                # same record as the G2 check at the sealing tree


def test_seal_refused_when_a_listed_file_differs_at_the_seal_commit(world):
    ev, repo, _parent = world
    f = repo / "pilot" / "cxr_pilot" / "prelim_admit.py"
    f.write_text(f.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8", newline="\n")
    changed = commit(repo, "a seal-listed file differs")
    got = G.check_seal_at(ev.ctx, CELL, changed, repo)
    assert got["admitted"] is False and got["reason"] == PA.SEAL_STALE


def test_seal_refused_when_the_file_list_differs_at_the_seal_commit(world):
    ev, repo, _parent = world
    (repo / "pilot" / "cxr_pilot" / "extra_at_seal_commit.py").write_text("Y = 2\n", encoding="ascii")
    extra = commit(repo, "the seal commit holds a module the seal did not hash")
    got = G.check_seal_at(ev.ctx, CELL, extra, repo)
    assert got["reason"] == PA.SEAL_STALE and got["detail"] == "SEAL_CODE"


def test_seal_refused_when_the_seal_commit_is_not_an_ancestor(world):
    ev, repo, parent = world
    git(repo, "checkout", "-q", "-b", "side")
    (repo / "pilot" / "cxr_pilot" / "side.py").write_text("Z = 3\n", encoding="ascii")
    side = commit(repo, "side branch")
    git(repo, "checkout", "-q", "-")
    got = G.check_seal_at(ev.ctx, CELL, side, repo)
    assert got["reason"] == PA.SEAL_STALE and got["detail"] == "SEAL_CODE"
    assert G.check_seal_at(ev.ctx, CELL, parent, repo)["admitted"] is True


def test_seal_refused_when_a_seal_input_changed(world):
    ev, repo, parent = world
    raw = ev.p["artifacts"] / CELL / PA.RAW_RESULTS / PA.RAW_RESULT_FILES[0]
    raw.write_text('{"changed": true}', encoding="utf-8")
    assert G.check_seal_at(ev.ctx, CELL, parent, repo)["reason"] == PA.SEAL_STALE


def test_unknown_seal_commit_is_a_code_identity_stop(world):
    ev, repo, _parent = world
    with pytest.raises(G.StageStop) as exc:
        G.check_seal_at(ev.ctx, CELL, "0" * 40, repo)
    assert exc.value.code == "CODE_IDENTITY"
