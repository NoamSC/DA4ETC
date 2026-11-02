#!/bin/bash
#SBATCH --job-name=mm_week79_fill
#SBATCH --output=logs/mm_week79_%A_%a.out
#SBATCH --error=logs/mm_week79_%A_%a.err
#SBATCH --time=16:30:00
#SBATCH --partition=gpu-h100-killable
#SBATCH --signal=USR1@120
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=7,9
#
# Fill the two corrupt per-week models (weeks 7, 9 — zero-byte checkpoints from
# the Feb-1 quota incident). EXACT replica of run_cesnet_multimodal_array.slurm
# recipe (incl. --val_week 40 selection, for parity with all 51 sibling models).
# --override clears the zero-byte corpses so resume logic doesn't crash on them.

cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
WEEK=${SLURM_ARRAY_TASK_ID}

$PYTHON scripts/train/train_per_week_cesnet.py \
    --week ${WEEK} \
    --val_week 40 \
    --exp_name "cesnet_multimodal_each_week_train_v01/week_${WEEK}" \
    --lambda_rgl 0.0 \
    --lambda_dann 0.0 \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 100 \
    --multimodal \
    --override \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2'

echo "Completed multimodal training for week ${WEEK}"
