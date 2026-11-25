#!/bin/bash
#SBATCH --job-name=v3_tls_retrain
#SBATCH --output=talk_assets/v3/logs/%x-%A_%a.out
#SBATCH --error=talk_assets/v3/logs/%x-%A_%a.err
#SBATCH --time=16:30:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=33
# Talk v3 item A: TLS weekly retraining with every flow labeled ("oracle"), the paper's recipe verbatim
# (slurm_files/lab_labels/weekly_retrain_valtrain.slurm: train on week i's train.parquet, checkpoint on a 5% split held out
# from it (VAL_FROM_TRAIN=0.05, seed 12345), clip+mask stats, cosine LR, 100 epochs x 10% rows, batch 64, seed 42).
# Only the output directory differs: talk_assets/v3/exps/weekly_retrain_valtrain/WEEK-2022-NN (the paper's run dir is not
# touched). TMPDIR under /tmp (the 16 Nov fix for the shared-memory crash that killed the original week-33 run at epoch 71).
cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
WEEK=$SLURM_ARRAY_TASK_ID
export TMPDIR="/tmp/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export CESNET_LR_SCHED=cosine
export VAL_FROM_TRAIN=0.05 VAL_FROM_TRAIN_SEED=12345
echo "=== $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) job=${SLURM_ARRAY_JOB_ID}_${WEEK} restart=${SLURM_RESTART_COUNT:-0} git=$(git rev-parse --short HEAD)"
$PYTHON scripts/train/train_week_valfromtrain.py \
    --multimodal \
    --mlp_shared_size 600 \
    --week "$WEEK" \
    --exp_name "../talk_assets/v3/exps/weekly_retrain_valtrain/{}" \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --lambda_rgl 0.0 \
    --lambda_dann 0.0 \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 100 \
    --batch_size 64 \
    --num_workers 2 \
    --seed 42
STATUS=$?
echo "=== $(date) exit ${STATUS}: WEEK-2022-${WEEK} ==="
exit $STATUS
