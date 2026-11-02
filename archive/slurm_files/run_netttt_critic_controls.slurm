#!/bin/bash
#SBATCH --job-name=netttt_ctrl
#SBATCH --output=logs/netttt-ctrl-%A_%a.out
#SBATCH --error=logs/netttt-ctrl-%A_%a.err
#SBATCH --time=2:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-1
#
# Critic fairness controls for the self-training baseline (weeks 20/30/45/50):
#   array 0: stricter silver threshold 0.9999 (3 epochs, as main run)
#   array 1: fewer epochs (1) at the prescribed 0.997 threshold
# Separate output dirs -> never clobbers baseline_netttt_st_w16.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

if [ "${SLURM_ARRAY_TASK_ID}" = "0" ]; then
    CFG="--conf_threshold 0.9999 --ft_epochs 3 --output_dir results/inference/critic_netttt_ctrl_t9999"
else
    CFG="--conf_threshold 0.997 --ft_epochs 1 --output_dir results/inference/critic_netttt_ctrl_ep1"
fi
echo "=== netttt critic control ${SLURM_ARRAY_TASK_ID}: $CFG ==="
$PYTHON scripts/baselines/netttt_selftrain.py \
    --experiment_dir exps/cesnet_multimodal_each_week_train_v01 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_week week_16 \
    --batch_size 64 \
    --num_workers 0 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --device cuda:0 \
    --weeks 20 30 45 50 \
    $CFG
echo "=== exit $? ==="
