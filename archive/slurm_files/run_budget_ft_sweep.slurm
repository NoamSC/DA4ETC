#!/bin/bash
#SBATCH --job-name=budget_ft_sweep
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

# Label-BUDGET SWEEP of the class-BALANCED (leak-free) full-net fine-tune.
# One job per (budget, week). --budget B => build_bank_rows draws B flat-random
# buys/week (override of the repair_core BUDGET=900). Balanced training, softmax
# save, seed, source-cap all identical to the honest B=900 bal run.
# Distinct out dir per budget: results/critics/budget_ft_sweep/B<budget>/. Skip-existing.
# Args (env): $BUDGET (required), $WEEKS (required, one week).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

WEEKS=${WEEKS:?set WEEKS}
BUDGET=${BUDGET:?set BUDGET}
BUY_MODE=${BUY_MODE:-budget}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_budget_ft_sweep_B${BUDGET}_w${WEEKS}_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_budget_ft_sweep_B${BUDGET}_w${WEEKS}_${SLURM_JOB_ID}.err"

mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true

exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "[slurm] job $SLURM_JOB_ID BUDGET=$BUDGET weeks=$WEEKS buy_mode=$BUY_MODE (BALANCED sweep)"

$PYTHON scripts/critics/budget_matched_finetune_bal.py \
    --weeks "$WEEKS" \
    --budget "$BUDGET" \
    --buy_mode "$BUY_MODE" \
    --out_dir "results/critics/budget_ft_sweep/B${BUDGET}" \
    --device cuda:0 \
    --epochs 8 \
    --patience 3 \
    --lr 1e-4 \
    --batch_size 64

echo "[slurm] done BUDGET=$BUDGET weeks=$WEEKS"
