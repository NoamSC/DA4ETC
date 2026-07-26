#!/bin/bash
#SBATCH --job-name=fsnet_dann_train
#SBATCH --output=logs/fsnet_dann_train_%A_%a.out
#SBATCH --error=logs/fsnet_dann_train_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --array=17-52

# ── FS-Net DANN forward-transfer sweep (train-time domain-adversarial baseline) ──
# One model per target week: labeled SOURCE = WEEK-2022-16, unlabeled TARGET =
# WEEK-2022-<array-id>. GRL + domain-classifier head on the 256-d FS-Net embedding
# (models/fsnet_etc.py), mirroring the multimodal DANN recipe. FS-Net's recon
# (autoencoder) loss is kept; total loss = class CE + recon CE + lambda_dann*domain CE.
# Checkpoints: exps/cesnet_fsnet_dann_fwd_w16_v01/week_<target>/weights/best_model.pth.
# Diagonal frozen inference is a follow-up job (fsnet_dann_infer.slurm).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TARGET=${SLURM_ARRAY_TASK_ID}

echo "=== FS-Net DANN: source WEEK-2022-16 -> target WEEK-2022-${TARGET} ==="
$PY scripts/train/train_fsnet_cesnet.py \
    --week 16 --val_week ${TARGET} \
    --lambda_dann 1.0 --lambda_rgl 0.1 --lambda_grl_gamma 10 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_data_frac 0.25 --num_epochs 30 --patience 6 \
    --batch_size 128 --learning_rate 1e-3 --num_workers 4 \
    --exp_name cesnet_fsnet_dann_fwd_w16_v01 --override \
    || { echo "DANN TRAIN FAILED (target ${TARGET})"; exit 1; }
echo "=== DANN train done (target WEEK-2022-${TARGET}) ==="
