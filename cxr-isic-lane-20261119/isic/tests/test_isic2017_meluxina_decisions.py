"""Static checks of the MeluXina decisions 20261119-115830Z (items 1, 2, 5): the run root on project home, the
hash-pinned PyPI requirement file (pins checked against uv.lock and the uv-compiled CUDA 13.0 closure, offline) and `--requeue` on the job files that rely on
run_step.sh's exit-99 path. No network, no site. Exploratory, not pre-registered."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
CFG = ISIC / "configs" / "isic2017.yaml"
REQ = ISIC / "requirements" / "isic2017_linux_x86_64_cp312.txt"
RUN_ROOT = "__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017"


def test_run_root_on_project_home_without_scratch():
    text = CFG.read_text(encoding="utf-8")
    paths = yaml.safe_load(text)["paths"]
    assert paths["root"] == RUN_ROOT
    for k, v in paths.items():
        assert v == RUN_ROOT or v.startswith(RUN_ROOT + "/"), k
    assert paths["ckpt"] == RUN_ROOT + "/ckpt"
    assert "/project/scratch" not in text
    assert "/project/scratch" not in (ISIC / "scripts" / "env_bootstrap.sh").read_text(encoding="utf-8")


def _requirements() -> list[tuple[str, str, list[str], str]]:
    """(name, version, hashes, comment) per requirement; continuation lines joined."""
    logical, cur = [], ""
    for raw in REQ.read_text(encoding="ascii").splitlines():
        if cur:
            cur += " " + raw.strip()
        elif raw.strip() and not raw.lstrip().startswith(("#", "--")):
            cur = raw.strip()
        if cur and not cur.endswith("\\"):
            logical.append(cur)
            cur = ""
    out = []
    for line in logical:
        body, _, comment = line.partition("#")
        m = re.match(r"([A-Za-z0-9_.-]+)==(\S+)", body.strip())
        assert m, line
        out.append((m.group(1).lower(), m.group(2), re.findall(r"--hash=sha256:([0-9a-f]{64})", body), comment))
    return out


# The PyPI torch 2.14.0 Linux wheel's CUDA 13.0 closure, from one `uv pip compile` for x86_64-manylinux_2_28 /
# CPython 3.12 (integrator GO 20261119-144710Z; nvJitLink and cuda-bindings constrained to 13.0.*, integrator
# 20261119-153600Z item 3), and the two PyPI JSON wheel hashes of 20261119-144134Z.
PYPI_CLOSURE = {
    "torch": "2.14.0", "torchvision": "0.29.0", "cuda-toolkit": "13.0.3.0", "cuda-bindings": "13.0.3",
    "cuda-pathfinder": "1.9.1", "nvidia-cublas": "13.1.1.3", "nvidia-cuda-cupti": "13.0.85",
    "nvidia-cuda-nvrtc": "13.0.88", "nvidia-cuda-runtime": "13.0.96", "nvidia-cudnn-cu13": "9.24.0.43",
    "nvidia-cufft": "12.0.0.61", "nvidia-cufile": "1.15.1.6", "nvidia-curand": "10.4.0.35",
    "nvidia-cusolver": "12.0.4.66", "nvidia-cusparse": "12.6.3.3", "nvidia-cusparselt-cu13": "0.8.1",
    "nvidia-nccl-cu13": "2.30.7", "nvidia-nvjitlink": "13.0.88", "nvidia-nvshmem-cu13": "3.4.5",
    "nvidia-nvtx": "13.0.85"}
PYPI_WHEEL_SHA256 = {
    "torch": "fecffb58f51fd643d213acd68da21cc3fc19bea05a3bc64b4ee55128f47a4963",
    "torchvision": "0e631a2f8b24732672d35224d2574ff89a78d56bef5364ef6094a625fa5f1771"}


def test_requirement_file_pins_and_hashes_match_uv_lock_and_the_pypi_closure():
    data = REQ.read_bytes()
    assert b"\r" not in data and data.isascii()
    options = [x for x in REQ.read_text(encoding="ascii").splitlines() if x.startswith("--")]
    assert options == ["--index-url https://pypi.org/simple", "--only-binary :all:"]    # PyPI only
    reqs = _requirements()
    names = [n for n, _, _, _ in reqs]
    assert len(names) == len(set(names)) == 43                  # one == pin per package, the whole closure
    reqs = {n: (v, h, c) for n, v, h, c in reqs}
    assert "tzdata" not in reqs                                 # a Windows-only marker; never on Linux
    for name, version in PYPI_CLOSURE.items():                  # the CUDA 13.0 closure, every PyPI file hashed
        assert reqs[name][0] == version and reqs[name][1], name
        assert len(set(reqs[name][1])) == len(reqs[name][1]), name
    for name, sha in PYPI_WHEEL_SHA256.items():
        assert sha in reqs[name][1], name
    lock = {p["name"]: p for p in tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))["package"]}
    rest = {n: r for n, r in reqs.items() if n not in PYPI_CLOSURE}
    assert len(rest) == 23 and "triton" in rest
    for name in ("numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "pyyaml", "pillow"):
        assert name in rest
    for name, (version, hashes, comment) in rest.items():       # unchanged: the exact uv.lock Linux wheel
        assert len(hashes) == 1 and lock[name]["version"] == version, name
        wheels = {w["hash"].split(":")[1]: w["url"] for w in lock[name].get("wheels", [])}
        url = wheels[hashes[0]]
        assert "none-any" in url or ("cp312" in url and "manylinux" in url and "x86_64" in url), url


def test_env_bootstrap_verify_check_now_passes_on_the_requirement_file():
    r"""env_bootstrap.sh refuses while `grep -q '\[VERIFY\]'` matches the requirement file; that check is still there
    and no longer matches, and every requirement carries at least one hash (pip --require-hashes)."""
    script = (ISIC / "scripts" / "env_bootstrap.sh").read_text(encoding="utf-8")
    check = r"""if grep -q '\[VERIFY\]' "$REQ"; then stop "the requirement file still has [VERIFY] pins"; fi"""
    assert check in script.splitlines()
    assert "--require-hashes --only-binary :all: -r \"$REQ\"" in script
    assert re.search(r"\[VERIFY\]", REQ.read_text(encoding="ascii")) is None
    assert all(h for _, _, h, _ in _requirements())


def test_requeue_on_job_files_that_use_the_exit_99_path():
    slurm = ISIC / "slurm"
    for f in ("fit_fold.sbatch", "fit_full.sbatch", "smoke.sbatch"):
        text = (slurm / f).read_text(encoding="utf-8")
        assert "run_step.sh" in text                          # the exit-99 path (fit.py or, after inc3, fit_start.py)
        assert "#SBATCH --requeue" in text.splitlines(), f
    assert "--requeue" in (slurm / "smoke_requeue.sh").read_text(encoding="utf-8")
    assert "--requeue" not in (slurm / "access_test.sbatch").read_text(encoding="utf-8")
    assert 'if [ "$COUNT" -gt "$MAX_RESTARTS" ]' in (slurm / "run_step.sh").read_text(encoding="utf-8")


def test_plan_and_checklist_carry_the_vpn_condition():
    for f in ("MELUXINA_PLAN_DRAFT.md", "MELUXINA_FIRST_LOGIN_CHECKLIST.md"):
        text = (ISIC / f).read_text(encoding="utf-8")
        assert text.isascii()
        assert '"VPN off or MeluXina unreachable"' in text and "No retry loop" in text, f
        assert "-o ConnectTimeout=20 meluxina-agent hostname" in text, f
