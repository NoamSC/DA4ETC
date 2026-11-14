#!/bin/bash
#SBATCH --job-name=tls_ua_noalign
#SBATCH --output=results/anatomy/logs/%x-%j.out
#SBATCH --error=results/anatomy/logs/%x-%j.err
#SBATCH --open-mode=append
#SBATCH --time=23:59:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=6
# A5d matched control for TLS UniAlign (repro/baseline_unialign_w16): identical run (from scratch, week 16, 100 epochs, day
# domains, label smoothing, ensembling, same seed) with --alpha 0 (no alignment loss); then vanilla inference over all weeks.
# Resumes from unialign_state.pth on requeue; inference skips existing weeks.
cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
$PYTHON scripts/baselines/unialign_train.py --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 --week 16 \
    --exp_name repro/baseline_unialign_noalign_w16/week_16 --num_epochs 100 --alpha 0 || exit 1
$PYTHON scripts/inference/run_inference.py --method vanilla --experiment_dir exps/repro/baseline_unialign_noalign_w16 \
    --train_week week_16 --output_dir results/inference_repro/baseline_unialign_noalign_w16 --num_jobs 1 --job_id 0
echo "=== done $(date)"
