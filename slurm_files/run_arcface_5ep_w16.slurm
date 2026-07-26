#!/bin/bash
#SBATCH --job-name=arcface_5ep_w16
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=16:30:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

# 5-epoch ArcFace week-16 multimodal source model. Recipe is IDENTICAL to the
# 100-epoch baseline (run_cesnet_multimodal_arcface_w16.slurm) EXCEPT num_epochs=5.
# Tests whether a less source-overfit embedder generalizes better to drifted weeks.
# NEW exp_name (cesnet_multimodal_arcface_5ep_w16_v01) so it does not clobber the
# 100-epoch run (cesnet_multimodal_arcface_w16_v01).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

EXP_NAME_FULL="cesnet_multimodal_arcface_5ep_w16_v01/week_16"
EXPNAME=$(echo "$EXP_NAME_FULL" | sed 's/\//_/g' | sed 's/[{}]//g')

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_JOB_ID}.err"

mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true

exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

$PYTHON scripts/train/train_per_week_cesnet.py \
    --week 16 \
    --val_week 40 \
    --exp_name "$EXP_NAME_FULL" \
    --lambda_rgl 0.0 \
    --lambda_dann 0.0 \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 5 \
    --multimodal \
    --arcface \
    --arcface_s 30.0 \
    --arcface_m 0.5 \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2'

echo "Completed 5-epoch ArcFace multimodal training for week 16"
