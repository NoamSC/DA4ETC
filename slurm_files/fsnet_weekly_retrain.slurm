#!/bin/bash
#SBATCH --job-name=fsnet_wkretrain
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=10:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --array=17-52
# FS-Net WEEKLY FULL RETRAIN oracle: train FS-Net from scratch on week W's data
# (source recipe: frac 0.25, 30 epochs, patience 6 -- a genuine full-network
# retrain, NOT a cold-LR head refit), then diagonal inference (model-W on week W).
# One array task per week 17-52. Diagonals -> results/inference/fsnet_weekly_retrain_diagonal.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
W=${SLURM_ARRAY_TASK_ID}
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_fsnetwkretrain_${SLURM_ARRAY_JOB_ID}_${W}.out"
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp "$OUT" 2>/dev/null || true
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp "logs/${TS}_fsnetwkretrain_${SLURM_ARRAY_JOB_ID}_${W}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"logs/${TS}_fsnetwkretrain_${SLURM_ARRAY_JOB_ID}_${W}.err"

echo "FS-Net weekly full retrain  week=${W}  node=$(hostname)"
DIAG=results/inference/fsnet_weekly_retrain_diagonal/WEEK-2022-$(printf %02d ${W}).npz
if [ -f "$DIAG" ]; then echo "diagonal exists, skipping week ${W}"; exit 0; fi

$PY scripts/train/train_fsnet_cesnet.py \
    --week ${W} --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_data_frac 0.25 --num_epochs 30 --patience 6 \
    --batch_size 128 --learning_rate 1e-3 --num_workers 4 \
    --exp_name cesnet_fsnet_retrain --override \
    || { echo "TRAIN week ${W} FAILED"; exit 1; }

$PY scripts/inference/run_fsnet_inference.py \
    --exp_dir exps/cesnet_fsnet_retrain --train_week week_${W} \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/fsnet_weekly_retrain_diagonal \
    --batch_size 256 --num_workers 4 --only_week ${W} --min_week_index ${W} \
    || { echo "DIAG INFER week ${W} FAILED"; exit 1; }
echo "done week ${W}"
