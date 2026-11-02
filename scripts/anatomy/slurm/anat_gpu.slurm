#!/bin/bash
#SBATCH --job-name=anat_gpu
#SBATCH --output=results/anatomy/logs/%x-%j.out
#SBATCH --error=results/anatomy/logs/%x-%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --requeue
# Anatomy GPU jobs (QUICEXT-25 training/inference). Scripts resume from their own checkpoints,
# so a preempted+requeued job continues. Usage: sbatch -J <name> anat_gpu.slurm <script.py> [args]
cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
echo "=== $(date) node=$(hostname) job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) :: $@"
$PYTHON "$@"; RC=$?
echo "=== done $(date) rc=$RC"
exit $RC
