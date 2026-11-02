#!/bin/bash
#SBATCH --job-name=budget_ft_sm
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=16:30:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

# Budget-matched full-net fine-tune + SOFTMAX save (prior-comparison variant).
# BYTE-IDENTICAL finetune/inference to run_budget_matched_finetune.slurm; only
# additionally saves the fine-tuned softmax (float16) to a DISTINCT out dir.
# Args: $WEEKS (default 41-52), $BUY_MODE (default budget).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

WEEKS=${WEEKS:-41-52}
BUY_MODE=${BUY_MODE:-budget}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_budget_ft_sm_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_budget_ft_sm_${SLURM_JOB_ID}.err"

mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true

exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "[slurm] job $SLURM_JOB_ID weeks=$WEEKS buy_mode=$BUY_MODE (softmax variant)"

$PYTHON scripts/critics/budget_matched_finetune_sm.py \
    --weeks "$WEEKS" \
    --buy_mode "$BUY_MODE" \
    --device cuda:0 \
    --epochs 8 \
    --patience 3 \
    --lr 1e-4 \
    --batch_size 64

echo "[slurm] done weeks=$WEEKS"
