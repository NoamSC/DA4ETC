#!/bin/bash
#SBATCH --job-name=latent_smoke
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=0:40:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_latent_smoke_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_latent_smoke_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== 1-epoch smoke: latent=32, tiny fracs, catches data-path bugs ==="
$PYTHON scripts/train/train_per_week_cesnet.py \
    --week 1 \
    --val_week 40 \
    --exp_name "latent_smoke/dim_32" \
    --mlp_shared_size 32 \
    --lambda_rgl 0.0 \
    --lambda_dann 0.0 \
    --train_data_frac 0.02 \
    --train_per_epoch_data_frac 1.0 \
    --num_epochs 1 \
    --multimodal \
    --override \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2'

echo "=== smoke: forward-eval on the just-trained smoke model ==="
$PYTHON scripts/analysis/latent_dim_eval.py \
    --exp_dir exps/latent_smoke/dim_32 \
    --eval_weeks 16 40 \
    --out results/critics/latent_dim_search/_smoke_dim32.json

echo "SMOKE DONE"
