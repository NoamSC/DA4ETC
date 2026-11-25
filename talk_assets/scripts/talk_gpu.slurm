#!/bin/bash
#SBATCH --job-name=talk_gpu
#SBATCH --output=talk_assets/logs/%x-%j.out
#SBATCH --error=talk_assets/logs/%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --requeue
# Talk-asset GPU jobs (copy of scripts/anatomy/slurm/anat_gpu.slurm; logs to talk_assets/logs; clip+mask stats as the repro runs).
# Usage (repo root): sbatch -J <name> talk_assets/scripts/talk_gpu.slurm <script.py> [args]
cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export CESNET_NORM_STATS=${CESNET_NORM_STATS:-normalization_stats_clipmask.npz}
echo "=== $(date) node=$(hostname) job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) git=$(git rev-parse --short HEAD) :: $@"
$PYTHON "$@"; RC=$?
echo "=== done $(date) rc=$RC"
exit $RC
