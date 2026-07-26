#!/bin/bash
#SBATCH --job-name=lpft_fsnet
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --array=41-52

# LP-FT (linear-probe-then-fine-tune) continuous training on the FS-NET backbone.
# One job per forward week (array index = week). Skip-existing + atomic writes.
# Anchors (backbone_fsnet_maintenance_bootstrap.json): deployed 0.534 /
# MEDIC-narrow 0.664 / MEDIC-wide 0.647 / oracle 0.817. Budget B=900 (wide).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
WEEK=${SLURM_ARRAY_TASK_ID}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_lpft_fsnet_w${WEEK}_${SLURM_ARRAY_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_lpft_fsnet_w${WEEK}_${SLURM_ARRAY_JOB_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "[slurm] LP-FT FS-Net job $SLURM_ARRAY_JOB_ID week=$WEEK"

$PYTHON scripts/critics/lpft_fsnet.py \
    --weeks "$WEEK" \
    --device cuda:0 \
    --lp_epochs 6 \
    --ft_epochs 8 \
    --ft_patience 3 \
    --lp_lr 1e-3 \
    --ft_lr 1e-5 \
    --batch_size 64 \
    --budget 900

echo "[slurm] done week=$WEEK exit=$?"
