#!/bin/bash
#SBATCH --job-name=budget_ft
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=16:30:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

# Budget-matched FULL-NETWORK fine-tune reviewer defense.
# Fine-tunes the W16 source net on the EXACT MEDIC-wide bank each forward week
# (17..52), frozen-infers under the benchmark protocol, writes per-week npz.
# The script skip-existing per-week + atomic writes -> killable-preemption safe.
#
# Args passed through: $WEEKS (default 17-52), $BUY_MODE (default exact).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

WEEKS=${WEEKS:-17-52}
BUY_MODE=${BUY_MODE:-exact}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_budget_ft_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_budget_ft_${SLURM_JOB_ID}.err"

mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true

exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "[slurm] job $SLURM_JOB_ID weeks=$WEEKS buy_mode=$BUY_MODE"

$PYTHON scripts/critics/budget_matched_finetune.py \
    --weeks "$WEEKS" \
    --buy_mode "$BUY_MODE" \
    --device cuda:0 \
    --epochs 8 \
    --patience 3 \
    --lr 1e-4 \
    --batch_size 64

echo "[slurm] done weeks=$WEEKS"
