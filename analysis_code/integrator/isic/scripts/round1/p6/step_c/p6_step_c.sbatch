#!/bin/bash -l
#SBATCH --job-name=r1-p6-step-c
#SBATCH --account=__R1_HPC_PROJECT_ID__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --no-requeue
set -euo pipefail
umask 077

stop() {
    printf 'P6 step_c wrapper STOP %s\n' "$1"
    exit 1
}

check_hash() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --status -c - 2>/dev/null || stop "$3"
}

[[ $# -eq 3 ]] || stop arguments
run=$1
authority_sha=$2
precheck_sha=$3
root=__R1_ISIC2017_PROJECT_HOME__
venv=$root/code/fd6af2a7d522a521d94e1e6dbf6c85578a1a1454/.venv
receipt=$root/receipts/env_receipt_fd6af2a7d522.json

[[ ${run%/*} == "$root/records" && ${run##*/} == r1_p6_step_c_* \
    && -d $run && ! -L $run ]] || stop run_directory
[[ $authority_sha =~ ^[0-9a-f]{64}$ && $precheck_sha =~ ^[0-9a-f]{64}$ ]] || stop hash_arguments
[[ -z ${SLURM_RESTART_COUNT:-} || $SLURM_RESTART_COUNT == 0 ]] || stop restart
[[ ! -v SLURM_ARRAY_TASK_ID ]] || stop array_task
[[ ! -e $run/STARTED.json && ! -L $run/STARTED.json \
    && ! -e $run/RESULTS && ! -L $run/RESULTS ]] || stop already_started
check_hash "$authority_sha" "$run/AUTHORITY.json" authority_hash
check_hash "$precheck_sha" "$run/PRECHECK.md" precheck_hash
check_hash 831448bdb8188f7096cb38d4b1a4084e12b63b1e26d93729848926a136d4da34 "$run/p6_extract.py" runner_hash
check_hash 46933309a20e2ab345768624cc7ef7277f03edb8d9cc66fc5735aa225cdc29c4 "$run/p6_frozen_intervals.py" interval_runner_hash
check_hash 4bafda9da8d84659ff544c0b6ca87419c3ce2748821d76d8cf47750546000fbc "$run/p6_amendment.md" amendment_hash
check_hash 576741d653f684ca12b0cfb239b2688cd62c0b12059e6574c47816525c56052e "$run/PI_FINAL_0059.md" final_hash
check_hash cca02935bf4849f873c05edfcac62d66cc88c7acb452941206b47c16a5409936 "$run/STEP_AB_RESULT.md" step_ab_result_hash
check_hash f4fb05f28065af64b20a2dc304d88ca06ee0017fb7bee1fd78d48a718f00ee1e "$receipt" environment_receipt_hash

export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE
set -o noclobber

srun --ntasks=1 --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 --exact \
    "$venv/bin/python" -I -B -u "$run/p6_extract.py" "$run" "$authority_sha" "$precheck_sha" \
    2>"$run/STEP_C.stderr" || stop task_step_exit
