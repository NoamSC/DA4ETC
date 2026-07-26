#!/bin/bash
#SBATCH --job-name=fsnet_unialign_infer
#SBATCH --output=logs/fsnet_unialign_infer_%j.out
#SBATCH --error=logs/fsnet_unialign_infer_%j.err
#SBATCH --time=06:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# ── Frozen forward inference of the FS-Net UniAlign source model, weeks 16..52 ──
# Reuses scripts/inference/run_fsnet_inference.py UNCHANGED (vanilla frozen fwd).
# Protocol: data_sample_frac=0.1, seed=42, embed_seed=0.

echo "=== FS-Net UniAlign FROZEN INFERENCE weeks 16..52 ==="
$PY scripts/inference/run_fsnet_inference.py \
    --exp_dir exps/baseline_unialign_fsnet_w16 --train_week week_16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/fsnet_unialign_w16 \
    --batch_size 256 --num_workers 4 --min_week_index 16 \
    || { echo "INFERENCE FAILED"; exit 1; }
echo "=== fsnet unialign inference done ==="
