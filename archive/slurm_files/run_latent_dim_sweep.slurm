#!/bin/bash
#SBATCH --job-name=latent_dim_sweep
#SBATCH --output=logs/latent_dim_sweep/slurm-%A_%a.out.tmp
#SBATCH --error=logs/latent_dim_sweep/slurm-%A_%a.err.tmp
#SBATCH --time=16:30:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4

# Latent (shared-MLP embedding) dimension architecture search over the multimodal
# CESNET backbone. Trains one variant per array task on the source week
# (WEEK-2022-01), best-on-val checkpointing (best_model.pth), then forward-evals it.
# Everything except mlp_shared_size is IDENTICAL to the array job that produced the
# current 600-d source model (run_cesnet_multimodal_array.slurm): week 1, val_week 40,
# lambda 0, train_data_frac 1.0, train_per_epoch 0.1, num_epochs 100, seed 42.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs/latent_dim_sweep results/critics/latent_dim_search
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

DIMS=(32 64 128 256 600)
DIM=${DIMS[$SLURM_ARRAY_TASK_ID]}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/latent_dim_sweep/${TIMESTAMP}_dim${DIM}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/latent_dim_sweep/${TIMESTAMP}_dim${DIM}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/latent_dim_sweep/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/latent_dim_sweep/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

EXP_NAME="cesnet_multimodal_latent_search_v01/dim_${DIM}"
echo "=== Training latent dim ${DIM} (task ${SLURM_ARRAY_TASK_ID}) -> ${EXP_NAME} ==="

$PYTHON scripts/train/train_per_week_cesnet.py \
    --week 1 \
    --val_week 40 \
    --exp_name "${EXP_NAME}" \
    --mlp_shared_size ${DIM} \
    --lambda_rgl 0.0 \
    --lambda_dann 0.0 \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 100 \
    --multimodal \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2'

echo "=== Forward-eval latent dim ${DIM} ==="
$PYTHON scripts/analysis/latent_dim_eval.py \
    --exp_dir "exps/${EXP_NAME}" \
    --source_week 1 \
    --eval_weeks 16 25 40 52 \
    --out "results/critics/latent_dim_search/dim_${DIM}.json"

echo "=== DONE latent dim ${DIM} ==="
