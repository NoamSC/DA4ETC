#!/bin/bash
#SBATCH --job-name=unialign_inf
#SBATCH --output=logs/unialign_inf_%A_%a.out
#SBATCH --error=logs/unialign_inf_%A_%a.err
#SBATCH --open-mode=append
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-3

# Frozen forward inference of the UniAlign-trained week-16 model over all
# weeks (benchmark protocol: vanilla, frac 0.1, seed 42, shared norm stats).
# Requeue-safe: run_inference.py skips weeks whose .npz already exists.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

$PYTHON scripts/inference/run_inference.py \
    --method vanilla \
    --experiment_dir exps/baseline_unialign_w16 \
    --train_week week_16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/baseline_unialign_w16 \
    --num_jobs 4 \
    --job_id ${SLURM_ARRAY_TASK_ID}

echo "Completed UniAlign inference shard ${SLURM_ARRAY_TASK_ID}"
