#!/bin/bash
#SBATCH --job-name=arcface_5ep_eval
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

# Downstream eval of the 5-epoch ArcFace week-16 embedder. Runs the full margin-sweep
# evaluator in one shot: forward inference weeks 16-52 (--arcface, s from config.json),
# open-space vs collision fraction, collision depth, energy/maxlogit detector AUROC, and
# untouched frozen all-180 macro-F1 (P2). Appends a row tagged by exp_dir to
# results/critics/arcface_margin_sweep.{json,md}. Submitted afterany the training job.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_arcface_5ep_eval_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_arcface_5ep_eval_${SLURM_JOB_ID}.err"

mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true

exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

$PYTHON scripts/analysis/arcface_margin_sweep_eval.py \
    --exp_dir exps/cesnet_multimodal_arcface_5ep_w16_v01/week_16

echo "Completed 5-epoch ArcFace downstream eval for week 16"
