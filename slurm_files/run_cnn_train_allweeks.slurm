#!/bin/bash
#SBATCH --job-name=cnn_train_all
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
#SBATCH --array=0-52%24

# Train the flowpic CNN (ConfigurableCNN, NOT multimodal) on EVERY week of
# CESNET-TLS-Year22 for the CNN-backbone weekly-retrain baseline of the
# maintenance-strategies figure. Same recipe as run_cnn_train.slurm (the
# deployed CNN sources): frac 1.0, per-epoch 0.1, 30 epochs, bs 256, lr 3e-3.
# Weeks 1 and 16 already exist in exps/cesnet_cnn -> skipped.
# NO --override: on preemption/requeue the run resumes from the last epoch
# checkpoint (train_per_week_cesnet auto-resume).
# Checkpoints -> exps/cesnet_cnn/WEEK-2022-XX/weights/best_model.pth

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

WEEK=$SLURM_ARRAY_TASK_ID
WEEK2=$(printf "%02d" "$WEEK")

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_cnn_train_all_w${WEEK2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_cnn_train_all_w${WEEK2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

DATASET_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2

if [ "$WEEK" -eq 1 ] || [ "$WEEK" -eq 16 ]; then
    echo "=== Week ${WEEK2} already trained (deployed CNN source); skipping ==="
    exit 0
fi

echo "=== Training flowpic CNN on week ${WEEK} (WEEK-2022-${WEEK2}) ==="
# --skip_sanity_check: the mock-batch sanity check builds a wrongly-shaped flowpic
# (1,256,256) that breaks the conv1d CNN; the real loader yields (256,256) correctly.
$PYTHON scripts/train/train_per_week_cesnet.py \
    --week "$WEEK" \
    --exp_name "cesnet_cnn/{}" \
    --dataset_root "$DATASET_ROOT" \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 30 \
    --batch_size 256 \
    --learning_rate 3e-3 \
    --num_workers 0 \
    --skip_sanity_check
STATUS=$?

echo "=== train exit ${STATUS}; checkpoint -> exps/cesnet_cnn/WEEK-2022-${WEEK2}/weights/best_model.pth ==="
exit $STATUS
