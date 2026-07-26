#!/bin/bash
#SBATCH --job-name=seed_dann_tr
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=17-52%10
#
# Multi-SEED forward-transfer DANN training for Table V seed-variance bars.
# Mirrors run_dann_fwd_w16.slurm EXACTLY except:
#   - training seed set via --seed $SEED  (config.SEED override)
#   - experiment namespaced per seed so seeds do not collide
# SEED is passed via --export=ALL,SEED=<n>. Array task = TARGET week (17..52).
# Output: exps/cesnet_tls_dann_fwd_w16_seed${SEED}_v01/WEEK-2022-16_val_WEEK-2022-NN/weights/best_model.pth

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DATASET_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2

: "${SEED:?must pass --export=ALL,SEED=<n>}"
SRC_WEEK=16
TGT_WEEK=$SLURM_ARRAY_TASK_ID
TGT2=$(printf "%02d" "$TGT_WEEK")

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_seed${SEED}_dann_tr_w16_to_w${TGT2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_seed${SEED}_dann_tr_w16_to_w${TGT2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

if [ "$TGT_WEEK" -eq "$SRC_WEEK" ]; then
    echo "=== TGT ${TGT2} == source; degenerate, skipping ==="
    exit 0
fi

echo "=== SEED ${SEED} DANN fwd: SOURCE WEEK-2022-16 -> TARGET WEEK-2022-${TGT2} ==="
$PYTHON scripts/train/train_per_week_cesnet.py \
    --multimodal \
    --week "$SRC_WEEK" \
    --val_week "$TGT_WEEK" \
    --seed "$SEED" \
    --exp_name "cesnet_tls_dann_fwd_w16_seed${SEED}_v01/{}" \
    --dataset_root "$DATASET_ROOT" \
    --lambda_dann 1.0 \
    --lambda_rgl 0.1 \
    --lambda_grl_gamma 10 \
    --train_data_frac 1.0 \
    --val_data_frac 0.1 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 50 \
    --batch_size 64 \
    --num_workers 0 \
    --learning_rate 3e-3
STATUS=$?
echo "=== SEED ${SEED} DANN fwd exit ${STATUS}: 16 -> ${TGT2} ==="
exit $STATUS
