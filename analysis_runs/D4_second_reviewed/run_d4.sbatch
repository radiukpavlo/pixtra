#!/bin/bash -l
#SBATCH --job-name=r2-d4
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:28:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
stop() { printf 'D4 wrapper STOP %s\n' "$1"; exit 1; }
[[ $# -eq 4 ]] || stop arguments
run=$1
authority_sha=$2
pinset_sha=$3
python=$4
root=__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017
[[ ${run%/*} == "$root/records" && ${run##*/} == r2_d4_second_* && -d $run && ! -L $run ]] || stop run_directory
[[ $authority_sha =~ ^[0-9a-f]{64}$ && $pinset_sha =~ ^[0-9a-f]{64}$ ]] || stop pins
[[ -z ${SLURM_RESTART_COUNT:-} || $SLURM_RESTART_COUNT == 0 ]] || stop restart
[[ ! -v SLURM_ARRAY_TASK_ID && ! -e $root/records/R2_PAUSE ]] || stop array_or_pause
[[ ! -e $run/STARTED.json && ! -e $run/RESULTS && ! -e $run/RESULTS.pending ]] || stop already_started
cd "$run"
printf '%s  PINSET.json\n%s  AUTHORITY.json\n' "$pinset_sha" "$authority_sha" | sha256sum --status -c - || stop authority_pins
sha256sum --status -c PAYLOAD.sha256 || stop payload
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_CACHE_DISABLE=1
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE
set -o noclobber
# Exactly one task step; CUDA visibility comes only from Slurm GPU binding.
srun --ntasks=1 --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 --exact \
    "$python" -I -B -u "$run/d4_run.py" "$authority_sha" "$pinset_sha" \
    2>"$run/STEP.stderr" || stop task_step_exit
