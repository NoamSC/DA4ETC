#!/bin/bash
#SBATCH --job-name=ll_dannlast
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-3
#SBATCH --exclude=n-301
#
# Phase 2b F1 (LABEL-FREE checkpoint): DANN diagonal inference from the LAST epoch (model_weights_epoch_50.pth),
# not best_model.pth (chosen on the scored target rows). Clone of repro/dann_diag_infer_w16.slurm otherwise.
# REPRO (new backbone: clip+mask norm) DANN forward-transfer DIAGONAL inference,
# WEEK-16 source. For each target week N (17-52) it loads the repro DANN model
# aligned wk16->N (exps/repro/dann_fwd_w16/WEEK-2022-16_val_WEEK-2022-N) and
# frozen-evaluates on week N's test split. Exact clone of run_dann_diagonal.slurm
# calling convention (script run_dann_diagonal_inference.py, args --experiment_dir/
# --source_week/--output_dir/--num_jobs/--job_id), + clipmask stats env so
# create_week_loader scores with the new backbone, + repro namespace.
# Output: results/inference_repro/dann_fwd_w16_lastepoch_diagonal/WEEK-2022-N.npz
NUM_JOBS=4

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TAG="ll_dannlast_${SLURM_ARRAY_TASK_ID}"
OUTFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz

if ! $PYTHON -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" 2>/dev/null; then
    echo "=== GPU dead on $(hostname); requeueing task ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} ==="
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" 2>/dev/null
    sleep 30
    exit 1
fi

echo "=== REPRO DANN diagonal (wk16) inference shard ${SLURM_ARRAY_TASK_ID}/${NUM_JOBS} | clipmask ==="
$PYTHON scripts/inference/run_dann_diagonal_lastepoch.py \
    --experiment_dir exps/repro/dann_fwd_w16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --source_week 16 \
    --output_dir results/inference_repro/dann_fwd_w16_lastepoch_diagonal \
    --batch_size 64 \
    --num_workers 2 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --num_jobs $NUM_JOBS \
    --job_id $SLURM_ARRAY_TASK_ID
STATUS=$?
echo "=== REPRO DANN diagonal (wk16) shard ${SLURM_ARRAY_TASK_ID} exit ${STATUS} ==="
exit $STATUS
