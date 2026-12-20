#!/bin/bash -l
#SBATCH --job-name=r1-k1-k2
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=18:00:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
stop() { printf 'STUDY wrapper STOP %s\n' "$1"; exit 1; }
check_hash() { printf '%s  %s\n' "$1" "$2" | sha256sum --status -c - 2>/dev/null || stop "$3"; }
[[ $# -eq 4 ]] || stop arguments
run=$1
mode=$2
authority_sha=$3
precheck_sha=$4
root=__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017
venv=$root/code/fd6af2a7d522a521d94e1e6dbf6c85578a1a1454/.venv
[[ $mode == E0 || $mode == K1 || $mode == K2 ]] || stop mode
[[ ${run%/*} == "$root/records" && ${run##*/} == r1_k1_k2_* && -d $run && ! -L $run ]] || stop run_directory
[[ $authority_sha =~ ^[0-9a-f]{64}$ && $precheck_sha =~ ^[0-9a-f]{64}$ ]] || stop hash_arguments
[[ -z ${SLURM_RESTART_COUNT:-} || $SLURM_RESTART_COUNT == 0 ]] || stop restart
[[ ! -v SLURM_ARRAY_TASK_ID && ! -e $root/records/R1_PAUSE ]] || stop array_or_pause
[[ ! -e $run/STARTED.json && ! -e $run/RESULTS ]] || stop already_started
check_hash "$authority_sha" "$run/AUTHORITY.json" authority
check_hash "$precheck_sha" "$run/PRECHECK.md" precheck
check_hash f4fb05f28065af64b20a2dc304d88ca06ee0017fb7bee1fd78d48a718f00ee1e "$root/receipts/env_receipt_fd6af2a7d522.json" runtime
# The pinset is verified before submission and again inside the allocation.
( cd "$run"; sha256sum --status -c PAYLOAD.sha256 ) || stop payload
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE
set -o noclobber
if [[ $mode == K1 ]]; then
    srun --ntasks=1 --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 --exact \
        env CUDA_VISIBLE_DEVICES= "$venv/bin/python" -I -B -u "$run/k1_paired_auroc.py" "$run" "$authority_sha" \
        2>"$run/STEP.stderr" || stop task_step_exit
elif [[ $mode == E0 ]]; then
    srun --ntasks=1 --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 --exact \
        env CUDA_VISIBLE_DEVICES= "$venv/bin/python" -I -B -u "$run/k2_masking.py" E0 "$run" "$authority_sha" \
        2>"$run/STEP.stderr" || stop task_step_exit
else
    srun --ntasks=1 --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 --exact \
        "$venv/bin/python" -I -B -u "$run/k2_masking.py" K2 "$run" "$authority_sha" \
        2>"$run/STEP.stderr" || stop task_step_exit
fi
