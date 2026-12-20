#!/bin/bash
# Build the ISIC study environment from uv.lock on MeluXina (MeluXina plan section 2, option B). NOT RUN in phase 1.
# Runs on a login node after the access test, in a code folder unpacked and verified by isic/scripts/code_archive.py.
# uv.lock is only read: `uv sync --locked` refuses to run if the lock and pyproject.toml disagree.
# Usage: bash isic/scripts/env_bootstrap.sh <ISIC_ROOT> <COMMIT>
set -euo pipefail
ROOT=${1:?usage: env_bootstrap.sh ISIC_ROOT COMMIT}
COMMIT=${2:?usage: env_bootstrap.sh ISIC_ROOT COMMIT}
CODE="$ROOT/code/$COMMIT"
UV="$ROOT/tools/uv"
EXPECTED_UV="0.12.19"                       # pyproject [tool.uv] required-version >=0.12.18,<0.13
SCRATCH=${ISIC_SCRATCH:-/project/scratch/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017}   # [VERIFY] at the access test

stop() { echo "ENV_STOP $*"; exit 2; }
[ -x "$UV" ] || stop "uv binary missing at $UV"
ver=$("$UV" --version | awk '{print $2}')
[ "$ver" = "$EXPECTED_UV" ] || stop "uv version $ver, expected $EXPECTED_UV"
[ "$(cat "$CODE/CODE_COMMIT" 2>/dev/null)" = "$COMMIT" ] || stop "code folder not unpacked for $COMMIT"
python3 "$CODE/isic/scripts/code_archive.py" verify --code-dir "$CODE" \
    --manifest "$ROOT/code/isic-code-${COMMIT:0:12}.tar.manifest.json" || stop "code manifest"
[ ! -e "$CODE/.venv" ] || stop ".venv exists; an environment is never rebuilt in place"

export UV_CACHE_DIR="$SCRATCH/uv-cache" UV_PYTHON_INSTALL_DIR="$ROOT/python" UV_NO_CONFIG=1
cd "$CODE"
"$UV" sync --locked
mkdir -p "$ROOT/receipts"
UV="$UV" .venv/bin/python -I -B - "$CODE" "$ROOT/receipts/env_receipt_${COMMIT:0:12}.json" <<'PY'
import hashlib, json, os, subprocess, sys
code, out = sys.argv[1], sys.argv[2]
sys.path[:0] = [os.path.join(code, "src")]
import torch, torchvision
import cxr_audit.models.factory  # noqa: F401  (import check of the model factory)
freeze = subprocess.run([os.environ["UV"], "pip", "freeze", "--python", os.path.join(code, ".venv/bin/python")],
                        capture_output=True, text=True, check=True).stdout.splitlines()
lock = open(os.path.join(code, "uv.lock"), "rb").read()
rec = {"schema": "isic2017.env_receipt/1", "commit": open(os.path.join(code, "CODE_COMMIT")).read().strip(),
       "python": sys.version.split()[0], "uv_lock_sha256": hashlib.sha256(lock).hexdigest(),
       "torch": torch.__version__, "torchvision": torchvision.__version__, "torch_cuda": torch.version.cuda,
       "cudnn": torch.backends.cudnn.version(), "cuda_available_here": torch.cuda.is_available(), "freeze": freeze}
if os.path.exists(out):
    raise SystemExit(f"ENV_STOP {out} exists")
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(rec, fh, indent=2, sort_keys=True)
    fh.write("\n")
print("ENV_OK", out)
PY
