#!/bin/bash -l
# ISIC access test job (MeluXina plan 4.2): one GPU for 5 minutes, hardware and driver facts only. NOT RUN in phase 1.
# Partition, QoS and GPU flag names are [VERIFY] values; the access receipt fixes them before any study job.
#SBATCH --job-name=isic-access
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:05:00
#SBATCH --output=%x_%j.out
set -uo pipefail
echo "host $(hostname) at $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi | head -5
lscpu | grep -E '^(Model name|CPU\(s\)|Socket)'
free -g | head -2
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
