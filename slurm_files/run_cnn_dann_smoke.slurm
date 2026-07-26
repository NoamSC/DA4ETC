#!/bin/bash
#SBATCH --job-name=cnn_dann_smoke
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=02:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# SMOKE TEST for CNN-backbone DANN before launching the full forward-transfer
# arrays: source week 16 -> target week 20, tiny data fraction, 3 epochs.
# Verifies the ConfigurableCNN domain-classifier branch + GRL trains end-to-end
# with the CURRENT trainer (last proven in the old cesnet_v10/v11 searches).
# Success criterion: runs to completion, dann loss reported and moving (not a
# constant 2*ln2 with a 50% domain classifier would still be OK at this tiny
# scale — we mainly need no crashes and a saved best_model.pth).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DATASET_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_cnn_dann_smoke_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_cnn_dann_smoke_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== CNN DANN smoke: SOURCE WEEK-2022-16 -> TARGET WEEK-2022-20, tiny fracs ==="
$PYTHON scripts/train/train_per_week_cesnet.py \
    --week 16 \
    --val_week 20 \
    --exp_name "debug_cnn_dann_smoke/{}" \
    --dataset_root "$DATASET_ROOT" \
    --lambda_dann 1.0 \
    --lambda_rgl 0.1 \
    --lambda_grl_gamma 10 \
    --train_data_frac 0.02 \
    --val_data_frac 0.02 \
    --train_per_epoch_data_frac 1.0 \
    --num_epochs 3 \
    --batch_size 64 \
    --num_workers 0 \
    --learning_rate 3e-3 \
    --skip_sanity_check \
    --override
STATUS=$?
echo "=== CNN DANN smoke exit ${STATUS} ==="
exit $STATUS
