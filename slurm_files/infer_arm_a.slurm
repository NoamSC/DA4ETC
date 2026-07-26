#!/bin/bash
#SBATCH --job-name=infer_armA
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=01:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-52

# Frozen-source inference for arm A (clipmask + cosine LR, week-1 source, best val 94.6%)
# across all 53 weeks, sharded 8 ways. MUST use the clip+mask normalization stats the
# model was trained with (via CESNET_NORM_STATS) -- otherwise a norm mismatch tanks acc.
# Output: results/inference/cesnet_mm_abl_cmsched_w1/WEEK-2022-NN.npz (true/pred/softmax/embeddings)

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_infer_armA_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_infer_armA_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
echo "wk1 vanilla inference week-shard ${SLURM_ARRAY_TASK_ID}  CESNET_NORM_STATS=$CESNET_NORM_STATS  node=$(hostname)"

$PYTHON scripts/inference/run_inference.py \
    --method vanilla \
    --experiment_dir exps/cesnet_mm_abl_cmsched \
    --train_week WEEK-2022-01 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/cesnet_mm_abl_cmsched_w1 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --batch_size 64 \
    --num_workers 2 \
    --num_jobs 53 \
    --job_id ${SLURM_ARRAY_TASK_ID}

echo "Completed infer arm A shard ${SLURM_ARRAY_TASK_ID}"
