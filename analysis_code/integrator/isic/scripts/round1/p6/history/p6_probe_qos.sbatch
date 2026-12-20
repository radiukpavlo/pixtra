#!/bin/bash -l
#SBATCH --job-name=r1-p6-synthetic
#SBATCH --account=__R1_HPC_PROJECT_ID__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
[ "$#" -eq 4 ] || exit 2
runner=$1
runner_sha=$2
precheck=$3
precheck_sha=$4
root=__R1_ISIC2017_PROJECT_HOME__
code=$root/code/025af3d9e9c98277037bc3b84c11ab991056cb85
venv=$root/code/fd6af2a7d522a521d94e1e6dbf6c85578a1a1454/.venv
receipt=$root/receipts/env_receipt_fd6af2a7d522.json
for digest in "$runner_sha" "$precheck_sha"; do
    [[ $digest =~ ^[0-9a-f]{64}$ ]] || exit 2
done
echo "$runner_sha  $runner" | sha256sum --status -c -
echo "$precheck_sha  $precheck" | sha256sum --status -c -
echo "f4fb05f28065af64b20a2dc304d88ca06ee0017fb7bee1fd78d48a718f00ee1e  $receipt" | sha256sum --status -c -
[ "$(printenv SLURM_RESTART_COUNT || true)" = "" ] || [ "$SLURM_RESTART_COUNT" = 0 ] || exit 2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE
exec "$venv/bin/python" -I -B "$runner" "$code" "$venv" "$receipt"
