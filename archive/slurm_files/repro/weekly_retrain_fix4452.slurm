#!/bin/bash
#SBATCH --job-name=re_wkret_fix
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
#SBATCH --array=44-52%9
#
# ORACLE FIX: weeks 44-52 were preempted at epoch 6-69 (should be 100), which
# deflated the final-quarter oracle macro-F1 to 0.840 and inflated gap-closed.
# This re-runs the EXACT weekly_retrain.slurm recipe (clip+mask norm, cosine LR,
# 100 epochs, train+val on week i, seed 42) but restricted to weeks 44-52 and
# with --override (fresh restart, the current suspect checkpoints are deleted).
# Output: exps/repro/weekly_retrain/<week>/weights/model_weights_epoch_100.pth
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DATASET_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2

WEEK=$SLURM_ARRAY_TASK_ID
W2=$(printf "%02d" "$WEEK")

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_wkret_fix_w${W2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_wkret_fix_w${W2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export CESNET_LR_SCHED=cosine

echo "=== ORACLE-FIX weekly-retrain: train+val WEEK-2022-${W2} | clipmask+cosine | 100ep | --override | node=$(hostname) ==="
$PYTHON scripts/train/train_per_week_cesnet.py \
    --multimodal \
    --mlp_shared_size 600 \
    --week "$WEEK" \
    --exp_name "repro/weekly_retrain/{}" \
    --dataset_root "$DATASET_ROOT" \
    --lambda_rgl 0.0 \
    --lambda_dann 0.0 \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 100 \
    --batch_size 64 \
    --num_workers 2 \
    --seed 42 \
    --override
STATUS=$?
echo "=== ORACLE-FIX weekly-retrain exit ${STATUS}: WEEK-2022-${W2} ==="
exit $STATUS
