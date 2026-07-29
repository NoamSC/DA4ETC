#!/bin/bash
#SBATCH --job-name=proteus_fsnet
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-5

# Proteus (deng2026proteus) "Continuous unsup. fine-tuning" maintenance baseline,
# frozen FS-Net (models/fsnet_etc.py) source week 16, reset-per-week, weeks 17..52.
# 6 shards (array 0-5), each ~6 weeks x 100 epochs.
# Output: results/inference/proteus_fsnet_w16/WEEK-2022-NN.npz  (skips existing).
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_proteusfsnet_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_proteusfsnet_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp "$OUTFILE" 2>/dev/null || true
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "Proteus FS-Net maintenance  shard=${SLURM_ARRAY_TASK_ID}/6  node=$(hostname)"
$PYTHON scripts/baselines/proteus_fsnet_maintenance.py \
    --exp_dir exps/cesnet_fsnet_src16 \
    --train_week week_16 \
    --source_week_dir WEEK-2022-16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/proteus_fsnet_w16 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --embed_seed 0 \
    --batch_size 256 \
    --num_workers 4 \
    --epochs 100 \
    --gmm_threshold 0.6 \
    --week_start 17 \
    --week_end 52 \
    --num_shards 6 \
    --shard ${SLURM_ARRAY_TASK_ID} \
    --device cuda:0
echo "Completed Proteus FS-Net shard ${SLURM_ARRAY_TASK_ID}"
