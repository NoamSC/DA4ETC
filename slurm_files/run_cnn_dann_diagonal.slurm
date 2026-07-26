#!/bin/bash
#SBATCH --job-name=cnn_dann_diag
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
#SBATCH --array=0-7

# Diagonal inference for the CNN DANN forward-transfer sweeps: for each target
# week, load THAT week's DANN-aligned model and evaluate it frozen on that week.
# Array tasks 0-3 -> week-16 sweep shards, 4-7 -> week-1 sweep shards.
# Skip-existing; safe to resubmit to fill gaps as trainings land.
# Output: results/inference/cesnet-tls-year22/cnn/dann_fwd_w{16,01}_diagonal/

NUM_JOBS=4
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

if [ "$SLURM_ARRAY_TASK_ID" -lt 4 ]; then
    SRC=16
    EXP=exps/cesnet_tls_dann_fwd_w16_cnn_v01
    OUT=results/inference/cesnet-tls-year22/cnn/dann_fwd_w16_diagonal
    SHARD=$SLURM_ARRAY_TASK_ID
else
    SRC=01
    EXP=exps/cesnet_tls_dann_fwd_w01_cnn_v01
    OUT=results/inference/cesnet-tls-year22/cnn/dann_fwd_w01_diagonal
    SHARD=$((SLURM_ARRAY_TASK_ID - 4))
fi

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_cnn_dann_diag_w${SRC}_${SHARD}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_cnn_dann_diag_w${SRC}_${SHARD}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== CNN DANN diagonal: source ${SRC}, shard ${SHARD}/${NUM_JOBS} -> ${OUT} ==="
$PYTHON scripts/inference/run_dann_diagonal_inference.py \
    --experiment_dir "$EXP" \
    --source_week "$SRC" \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir "$OUT" \
    --batch_size 64 \
    --num_workers 0 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --num_jobs $NUM_JOBS \
    --job_id $SHARD
STATUS=$?
echo "=== exit ${STATUS} ==="
exit $STATUS
