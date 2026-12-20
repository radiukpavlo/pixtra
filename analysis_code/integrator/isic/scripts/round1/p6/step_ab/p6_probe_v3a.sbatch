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

stop() {
    printf 'P6 wrapper STOP %s\n' "$1"
    exit 1
}

check_hash() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --status -c - 2>/dev/null || stop "$3"
}

report_gpu_list() {
    local name=$1 raw entry count=0
    local -a entries
    if ! [[ -v $name ]]; then
        printf '%s context=batch state=unset entries=unknown\n' "$name"
        return
    fi
    raw=${!name}
    if [[ -z $raw ]]; then
        printf '%s context=batch state=empty entries=0\n' "$name"
        return
    fi
    IFS=, read -r -a entries <<< "$raw"
    for entry in "${entries[@]}"; do
        if [[ -n ${entry//[[:space:]]/} ]]; then
            count=$((count + 1))
        fi
    done
    printf '%s context=batch state=set entries=%d\n' "$name" "$count"
}

[[ $# -eq 6 ]] || stop arguments
runner=$1
runner_sha=$2
precheck=$3
precheck_sha=$4
final=$5
amendment=$6
root=__R1_ISIC2017_PROJECT_HOME__
code=$root/code/025af3d9e9c98277037bc3b84c11ab991056cb85
venv=$root/code/fd6af2a7d522a521d94e1e6dbf6c85578a1a1454/.venv
receipt=$root/receipts/env_receipt_fd6af2a7d522.json

[[ $runner_sha == b29b06caffe4a183ce251a13b8464383e40f2140569457eda37ed8931f39c344 ]] || stop runner_hash_argument
[[ $precheck_sha =~ ^[0-9a-f]{64}$ ]] || stop precheck_hash_argument
check_hash "$runner_sha" "$runner" runner_hash
check_hash "$precheck_sha" "$precheck" precheck_hash
check_hash 576741d653f684ca12b0cfb239b2688cd62c0b12059e6574c47816525c56052e "$final" final_hash
check_hash c77c38f42bcd18b0a8b7441f3a8919b8943dfdeca2a15b21611ec2982a82bd02 "$amendment" amendment_hash
check_hash f4fb05f28065af64b20a2dc304d88ca06ee0017fb7bee1fd78d48a718f00ee1e "$receipt" environment_receipt_hash
[[ -z ${SLURM_RESTART_COUNT:-} || $SLURM_RESTART_COUNT == 0 ]] || stop restart

export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE
printf 'p6_gpu_request job_gres=1 step_per_task=1\n'
report_gpu_list CUDA_VISIBLE_DEVICES
report_gpu_list SLURM_JOB_GPUS
report_gpu_list SLURM_STEP_GPUS

srun --ntasks=1 --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 --exact \
    "$venv/bin/python" -I -B -u "$runner" "$code" "$venv" "$receipt" 2>/dev/null \
    || stop task_step_exit
