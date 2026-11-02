#!/bin/bash
#SBATCH --job-name=re_wkret_diag
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-3
#
# REPRO (new backbone: clip+mask norm) DIAGONAL inference of the per-week retrain
# ORACLE: each week-i oracle model (exps/repro/weekly_retrain/WEEK-2022-i) frozen-
# evaluated on week i's test split. Clone of run_retrain_curves.slurm; the
# diagonal pairs (mw==ew) are the oracle row. week_dir_format overridden to
# WEEK-2022-{w:02d} because train_per_week_cesnet names the diagonal run dir
# WEEK-2022-NN (default val_week==week). The two 6-month-forward pairs that
# run_retrain_curves also builds skip (no week_27/week_42 model in this exp).
# CESNET_NORM_STATS clipmask => create_week_loader scores with the new backbone.
# Output: results/inference_repro/weekly_retrain_diagonal/WEEK-2022-NN.npz
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

NUM_SHARDS=4

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TAG="re_wkrt_vt_diag_${SLURM_ARRAY_TASK_ID}"
OUTFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz

echo "=== REPRO weekly-retrain diagonal inference shard ${SLURM_ARRAY_TASK_ID}/${NUM_SHARDS} | clipmask | node=$(hostname) ==="
$PYTHON scripts/inference/run_retrain_curves.py \
    --num-shards $NUM_SHARDS \
    --shard-id "$SLURM_ARRAY_TASK_ID" \
    --experiment_dir exps/repro/weekly_retrain_valtrain \
    --week_dir_format 'WEEK-2022-{w:02d}' \
    --out_root results/inference_repro/valtrain \
    --device cuda:0 \
    --batch_size 64
STATUS=$?
echo "=== REPRO weekly-retrain diagonal shard ${SLURM_ARRAY_TASK_ID} exit ${STATUS} ==="
exit $STATUS
