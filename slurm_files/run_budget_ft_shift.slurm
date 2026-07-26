#!/bin/bash
#SBATCH --job-name=ft_shift
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=8:30:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

# Budget-matched full-net fine-tune with CURRENT-WEEK LABEL-SHIFT INJECTED.
# ONE job per (variant, week) for parallelism.
# Env args: $PRIOR (uniform|estimated_bbse|estimated_rlls|real), $WEEKS (e.g. 41),
#           $BUDGET (default 900), $BUY_MODE (default budget).
# Out: results/critics/budget_ft_shift/<PRIOR>/. Skip-existing.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

PRIOR=${PRIOR:?set PRIOR=uniform|estimated_bbse|estimated_rlls|real}
WEEKS=${WEEKS:?set WEEKS e.g. 41}
BUDGET=${BUDGET:-900}
BUY_MODE=${BUY_MODE:-budget}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_ft_shift_${PRIOR}_w${WEEKS}_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_ft_shift_${PRIOR}_w${WEEKS}_${SLURM_JOB_ID}.err"

mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true

exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "[slurm] job $SLURM_JOB_ID prior=$PRIOR weeks=$WEEKS budget=$BUDGET buy_mode=$BUY_MODE"

$PYTHON scripts/critics/budget_matched_finetune_shift.py \
    --weeks "$WEEKS" \
    --train_prior "$PRIOR" \
    --budget "$BUDGET" \
    --buy_mode "$BUY_MODE" \
    --device cuda:0 \
    --epochs 8 \
    --patience 3 \
    --lr 1e-4 \
    --batch_size 64

echo "[slurm] done prior=$PRIOR weeks=$WEEKS"
