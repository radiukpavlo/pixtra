#!/bin/bash
# Build the ISIC study environment on MeluXina (MeluXina plan section 2, route D: PyPI wheels pinned with hashes;
# integrator decision 20261119-115830Z item 2). NOT RUN. It runs in the later environment-build session, only with the
# integrator's go, in a code folder unpacked and verified by isic/scripts/code_archive.py.
# No download.pytorch.org, no uv, no module: a CPython 3.12 interpreter given by path ([VERIFY] its source in that
# session), a venv inside the code folder, and pip in hash-checking mode from pypi.org only. This script refuses while
# any [VERIFY] line is left in the requirement file (fail closed). Since the data commit of integrator GO
# 20261119-144710Z the file has none: torch, torchvision and the CUDA 13.0 closure are pinned with hashes.
# Usage: bash isic/scripts/env_bootstrap.sh <ISIC_ROOT> <COMMIT> <PYTHON3.12>
set -euo pipefail
ROOT=${1:?usage: env_bootstrap.sh ISIC_ROOT COMMIT PYTHON3.12}
COMMIT=${2:?usage: env_bootstrap.sh ISIC_ROOT COMMIT PYTHON3.12}
PY312=${3:?usage: env_bootstrap.sh ISIC_ROOT COMMIT PYTHON3.12}
CODE="$ROOT/code/$COMMIT"
REQ="$CODE/isic/requirements/isic2017_linux_x86_64_cp312.txt"

stop() { echo "ENV_STOP $*"; exit 2; }
ver=$("$PY312" -c 'import sys; print("%d.%d" % sys.version_info[:2])') || stop "$PY312 does not run"
[ "$ver" = "3.12" ] || stop "python $ver, expected 3.12"
[ "$(cat "$CODE/CODE_COMMIT" 2>/dev/null)" = "$COMMIT" ] || stop "code folder not unpacked for $COMMIT"
"$PY312" -I "$CODE/isic/scripts/code_archive.py" verify --code-dir "$CODE" \
    --manifest "$ROOT/code/isic-code-${COMMIT:0:12}.tar.manifest.json" || stop "code manifest"
[ ! -e "$CODE/.venv" ] || stop ".venv exists; an environment is never rebuilt in place"
[ -f "$REQ" ] || stop "requirement file missing"
if grep -q '\[VERIFY\]' "$REQ"; then stop "the requirement file still has [VERIFY] pins"; fi

export PIP_CACHE_DIR="$ROOT/pip-cache" PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
"$PY312" -m venv "$CODE/.venv"
"$CODE/.venv/bin/python" -m pip install --require-hashes --only-binary :all: -r "$REQ"
mkdir -p "$ROOT/receipts"
cd "$CODE"
.venv/bin/python -I -B - "$CODE" "$REQ" "$ROOT/receipts/env_receipt_${COMMIT:0:12}.json" <<'PY'
import hashlib, json, os, subprocess, sys
code, req, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path[:0] = [os.path.join(code, "src")]
import torch, torchvision
import cxr_audit.models.factory  # noqa: F401  (import check of the model factory)
freeze = subprocess.run([sys.executable, "-I", "-m", "pip", "freeze", "--all"], capture_output=True, text=True,
                        check=True).stdout.splitlines()
rec = {"schema": "isic2017.env_receipt/2", "commit": open(os.path.join(code, "CODE_COMMIT")).read().strip(),
       "route": "pypi_require_hashes", "python": sys.version.split()[0],
       "requirements_sha256": hashlib.sha256(open(req, "rb").read()).hexdigest(),
       "torch": torch.__version__, "torchvision": torchvision.__version__, "torch_cuda": torch.version.cuda,
       "cudnn": torch.backends.cudnn.version(), "cuda_available_here": torch.cuda.is_available(), "freeze": freeze}
if os.path.exists(out):
    raise SystemExit(f"ENV_STOP {out} exists")
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(rec, fh, indent=2, sort_keys=True)
    fh.write("\n")
print("ENV_OK", out)
PY
