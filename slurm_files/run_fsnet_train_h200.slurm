#!/bin/bash
#SBATCH --job-name=fsnet_train_h200_src16
#SBATCH --output=logs/fsnet_train_h200_%j.out
#SBATCH --error=logs/fsnet_train_h200_%j.err
#SBATCH --time=10:00:00
#SBATCH --partition=gpu-h200-killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4

# H200 FALLBACK for the FS-Net model-agnosticism backbone. Identical to
# run_fsnet_train_infer.slurm except it targets the gpu-h200-killable partition
# with --gres=gpu:h200:1 (node advertises gpu:h200:8). DO NOT submit unless the
# non-H200 FS-Net run FAILS backbone_sanity_check.py -- this exists only for a
# fast re-run.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# ── MEDIC model-agnosticism: faithful FS-Net (Liu et al., INFOCOM 2019) ──
# bi-GRU encoder-decoder over the packet-LENGTH sequence + reconstruction aux
# loss + compound (encoder+decoder) classification feature. NO raw packets.
# Source week WEEK-2022-16 (healthy source), SEED 42, best-on-val + early stop.

echo "=== [1/3] tiny 1-epoch GPU SMOKE (frac<=0.02) ==="
$PY scripts/train/train_fsnet_cesnet.py \
    --week 16 --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --exp_name cesnet_fsnet_smoke --train_data_frac 0.02 --smoke --override \
    || { echo "SMOKE FAILED"; exit 1; }
echo "=== smoke ok ==="

echo "=== [2/3] FULL TRAIN ==="
$PY scripts/train/train_fsnet_cesnet.py \
    --week 16 --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_data_frac 0.25 --num_epochs 30 --patience 6 \
    --batch_size 128 --learning_rate 1e-3 --num_workers 4 \
    --exp_name cesnet_fsnet_src16 --override \
    || { echo "TRAIN FAILED"; exit 1; }
echo "=== train done ==="

echo "=== [3/3] FROZEN FORWARD INFERENCE weeks 16..52 ==="
$PY scripts/inference/run_fsnet_inference.py \
    --exp_dir exps/cesnet_fsnet_src16 --train_week week_16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/fsnet_source16 \
    --batch_size 256 --num_workers 4 --min_week_index 16 \
    || { echo "INFERENCE FAILED"; exit 1; }

echo "fsnet train+inference (H200) done"
