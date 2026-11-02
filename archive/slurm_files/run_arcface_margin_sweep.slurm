#!/bin/bash
#SBATCH --job-name=arcface_margin_sweep
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=16:30:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4

# ArcFace angular-margin / scale sweep on the week-16 multimodal source model.
#
# Question: the baseline ArcFace (m=0.5, s=30) did NOT open the space -- 96.4% of
# drifted flows still collide into another application's cone, only 3.6% open.
# BUT the collisions are SHALLOW, not deep: colliders sit at cosine ~0.618 to the
# wrong proxy versus ~0.908 for genuine members. Because they are shallow (not
# maxed), a LARGER angular margin might push them further toward truly-open space.
# This array trains that grid; the analysis (arcface_margin_sweep_eval.py) is run
# by the orchestrator after each model lands.
#
# FAIL-FAST PRIORITY ORDER (highest margin first = most likely to open the space):
#   idx 0: m=0.9 s=30    idx 1: m=0.7 s=30    idx 2: m=0.9 s=48
#   idx 3: m=0.7 s=16    idx 4: m=0.5 s=16
# The baseline m=0.5/s=30 point already exists
# (exps/cesnet_multimodal_arcface_w16_v01/week_16) and is NOT retrained here.
#
# Recipe is IDENTICAL to the baseline arcface run
# (run_cesnet_multimodal_arcface_w16.slurm) except for --arcface_m/--arcface_s and
# --num_epochs 60. 60 epochs is plenty: the baseline best was epoch 92 (val 77.04%)
# but val was flat from ~epoch 17 at ~76%, so the extra epochs bought nothing and
# only burned GPU. best_model.pth is val-selected on val_week 40.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# (m, s) grid in fail-fast priority order.
MS=(0.9 0.7 0.9 0.7 0.5)
SS=(30  30  48  16  16)

M=${MS[$SLURM_ARRAY_TASK_ID]}
S=${SS[$SLURM_ARRAY_TASK_ID]}

# exp-dir tag: m -> two digits (0.9 -> 09), s -> integer.
MTAG=$(echo "$M" | sed 's/0\.//')       # 0.9 -> 9 ; 0.5 -> 5 ; 0.7 -> 7
MTAG="0${MTAG}"                          # -> 09 / 05 / 07
STAG=$(printf '%.0f' "$S")               # 30 / 48 / 16

EXP_NAME_FULL="cesnet_multimodal_arcface_m${MTAG}_s${STAG}_w16_v01/week_16"
EXPNAME=$(echo "$EXP_NAME_FULL" | sed 's/\//_/g' | sed 's/[{}]//g')

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"

mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true

exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "ArcFace margin sweep: task ${SLURM_ARRAY_TASK_ID}  m=${M}  s=${S}  exp=${EXP_NAME_FULL}"

$PYTHON scripts/train/train_per_week_cesnet.py \
    --week 16 \
    --val_week 40 \
    --exp_name "$EXP_NAME_FULL" \
    --lambda_rgl 0.0 \
    --lambda_dann 0.0 \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 60 \
    --multimodal \
    --arcface \
    --arcface_s "$S" \
    --arcface_m "$M" \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2'

echo "Completed ArcFace margin-sweep training  m=${M}  s=${S}  (${EXP_NAME_FULL})"
