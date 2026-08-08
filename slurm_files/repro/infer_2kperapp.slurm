#!/bin/bash
#SBATCH --job-name=infer_2kperapp
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#
# Dense per-app embedding cache for the frozen week-16 vanilla multimodal model.
# Reuses the EXACT auditfix provenance:
#   checkpoint  exps/cesnet_multimodal_each_week_train_v01/week_16/weights/best_model.pth
#   norm stats  <DATA_ROOT>/normalization_stats.npz (default z-score; CESNET_NORM_STATS unset)
#   features    outputs['features'] (600-dim penultimate layer, same as run_vanilla)
# The ONLY change vs run_inference.py --method vanilla is the sampler: up to 2000
# flows per app per week (seed 42) instead of a 10% fractional subsample, and ALL
# embeddings are saved (not a 10% subsample). Weeks 16..52 in one GPU job.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TAG="infer_2kperapp_${SLURM_JOB_ID}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_${TAG}.out"
ERRFILE="logs/${TIMESTAMP}_${TAG}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== dense 2k/app cache weeks 16..52 -> results/inference/w16_vanilla_2kperapp ==="
$PYTHON scripts/inference/run_inference_2kperapp.py \
    --experiment_dir exps/cesnet_multimodal_each_week_train_v01 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_week week_16 \
    --checkpoint_name best_model.pth \
    --output_dir results/inference/w16_vanilla_2kperapp \
    --per_app_cap 2000 \
    --batch_size 64 \
    --num_workers 4 \
    --seed 42 \
    --device 'cuda:0' \
    --min_week_index 16 \
    --max_week_index 52
echo "=== exit $? ==="
