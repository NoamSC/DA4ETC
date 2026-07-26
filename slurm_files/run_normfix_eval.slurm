#!/bin/bash
#SBATCH --job-name=normfix_eval
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=02:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

# Evaluate the clip+mask normfix source model vs the legacy 600-d baseline.
# Each model scored under ITS OWN training-time normalization. Writes
# results/critics/normfix_eval.{json,md}. GPU (frozen forward inference).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_normfix_eval_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_normfix_eval_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

$PYTHON scripts/analysis/normfix_compare.py \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --baseline_dir exps/cesnet_multimodal_each_week_train_v01/week_1 \
    --baseline_stats normalization_stats.npz \
    --normfix_dir exps/cesnet_multimodal_normfix_v01/week_1 \
    --normfix_stats normalization_stats_clipmask.npz \
    --source_week 1 \
    --eval_weeks 16 25 40 52

echo "Completed normfix evaluation"
