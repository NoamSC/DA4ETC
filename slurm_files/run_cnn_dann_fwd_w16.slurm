#!/bin/bash
#SBATCH --job-name=cnn_dann_w16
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
#SBATCH --array=17-52%16

# FORWARD-TRANSFER DANN for the CNN (flowpic) backbone, week-16 source.
# Mirror of run_dann_fwd_w16.slurm minus --multimodal: source WEEK-2022-16 is
# aligned to target week $SLURM_ARRAY_TASK_ID's test split via the GRL domain
# head (transductive UDA). Same hyperparameters as the multimodal sweep:
# lambda_dann=1.0, lambda_rgl=0.1, gamma=10, frac 1.0/0.1/0.1, 50 epochs, bs 64.
# Only FORWARD targets (17-52) — the maintenance figure plots weeks > source.
# NO --override: preemption/requeue resumes from the last epoch checkpoint.
# Output: exps/cesnet_tls_dann_fwd_w16_cnn_v01/WEEK-2022-16_val_WEEK-2022-NN/

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DATASET_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2

SRC_WEEK=16
TGT_WEEK=$SLURM_ARRAY_TASK_ID
TGT2=$(printf "%02d" "$TGT_WEEK")

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_cnn_dann_w16_to_w${TGT2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_cnn_dann_w16_to_w${TGT2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== CNN DANN forward-transfer: SOURCE WEEK-2022-16 -> TARGET WEEK-2022-${TGT2} ==="
$PYTHON scripts/train/train_per_week_cesnet.py \
    --week "$SRC_WEEK" \
    --val_week "$TGT_WEEK" \
    --exp_name "cesnet_tls_dann_fwd_w16_cnn_v01/{}" \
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
    --learning_rate 3e-3 \
    --skip_sanity_check
STATUS=$?
echo "=== CNN DANN forward-transfer exit ${STATUS} for SOURCE 16 -> TARGET ${TGT2} ==="
exit $STATUS
