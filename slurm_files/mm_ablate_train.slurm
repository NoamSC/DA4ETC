#!/bin/bash
#SBATCH --job-name=mm_ablate
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

# Multimodal source-week (week 1) training-recipe ablation. One knob per submission,
# passed via sbatch --export. Vars: EXP, NORM_STATS, LR_SCHED, LRATE, EPOCHS.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_${EXP}_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${EXP}_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export CESNET_NORM_STATS="${NORM_STATS}"
export CESNET_LR_SCHED="${LR_SCHED}"

echo "ARM=$EXP NORM_STATS=$CESNET_NORM_STATS LR_SCHED=$CESNET_LR_SCHED LR=$LRATE EPOCHS=$EPOCHS"

$PYTHON scripts/train/train_per_week_cesnet.py \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --week 1 \
    --multimodal \
    --mlp_shared_size 600 \
    --batch_size 64 \
    --train_data_frac 1.0 \
    --train_per_epoch_data_frac 0.1 \
    --val_data_frac 0.1 \
    --num_epochs ${EPOCHS} \
    --learning_rate ${LRATE} \
    --seed 42 \
    --exp_name "${EXP}/{}" \
    --override

echo "Completed $EXP"
