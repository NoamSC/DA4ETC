#!/bin/bash
#SBATCH --job-name=re_wkrt_vt
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=16:30:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=41-52
#
# CORRECTED weekly-retrain anchor (lab-labels item 4, 2026-10-23): identical recipe to
# slurm_files/repro/weekly_retrain.slurm, but best_model.pth is chosen on a 5% validation split held
# out from the week's train.parquet (scripts/train/train_week_valfromtrain.py), NOT on the scored
# test rows. Final-quarter weeks 41-52 only (what gap-closed needs).
#
# (original header follows)
# REPRO (new backbone: clip+mask norm + cosine LR) per-week RETRAIN ORACLE.
# Train on week i, validate/select on week i (default val_week==week => the
# diagonal-oracle model), 100 epochs to match the NEW vanilla recipe. Structural
# clone of dann_fwd_w16.slurm (TMPDIR/logging/env) + train call from
# run_retrain_week79_fill.slurm, with the new-backbone recipe and repro namespace.
# Output: exps/repro/weekly_retrain/<week>/weights/best_model.pth
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DATASET_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2

WEEK=$SLURM_ARRAY_TASK_ID
W2=$(printf "%02d" "$WEEK")

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_wkrt_vt_w${W2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_wkrt_vt_w${W2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export CESNET_LR_SCHED=cosine
export VAL_FROM_TRAIN=0.05 VAL_FROM_TRAIN_SEED=12345

echo "=== REPRO weekly-retrain ORACLE: train+val WEEK-2022-${W2} | clipmask+cosine | node=$(hostname) ==="
$PYTHON scripts/train/train_week_valfromtrain.py \
    --multimodal \
    --mlp_shared_size 600 \
    --week "$WEEK" \
    --exp_name "repro/weekly_retrain_valtrain/{}" \
    --dataset_root "$DATASET_ROOT" \
    --lambda_rgl 0.0 \
    --lambda_dann 0.0 \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 100 \
    --batch_size 64 \
    --num_workers 2 \
    --seed 42
STATUS=$?
echo "=== REPRO weekly-retrain exit ${STATUS}: WEEK-2022-${W2} ==="
exit $STATUS
