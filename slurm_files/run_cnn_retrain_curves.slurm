#!/bin/bash
#SBATCH --job-name=cnn_retrain_inf
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-3

# REAL retrain curves for the CNN-backbone maintenance-strategies figure:
# weekly-retrain diagonal (model week_w on week w) + the two 6-month forwards
# (week_27 on 28..52, week_42 on 43..52), from exps/cesnet_cnn.
# Skip-existing + atomic writes; safe to resubmit to fill gaps.
# Output: results/inference/cesnet-tls-year22/cnn/{weekly_retrain_diagonal,
#         retrain_w27_fwd,retrain_w42_fwd}/WEEK-2022-XX.npz

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_cnn_retrain_inf_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_cnn_retrain_inf_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== CNN retrain curves shard ${SLURM_ARRAY_TASK_ID}/4 ==="
$PYTHON scripts/inference/run_retrain_curves.py \
    --experiment_dir exps/cesnet_cnn \
    --week_dir_format 'WEEK-2022-{w:02d}' \
    --out_root results/inference/cesnet-tls-year22/cnn \
    --num-shards 4 --shard-id "$SLURM_ARRAY_TASK_ID" \
    --batch_size 64
STATUS=$?
echo "=== exit ${STATUS} ==="
exit $STATUS
