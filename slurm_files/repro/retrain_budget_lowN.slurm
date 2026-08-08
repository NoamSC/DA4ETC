#!/bin/bash
#SBATCH --job-name=re_retrbudget_lowN
#SBATCH --output=logs/re_retrbudget_lowN_%A_%a.out
#SBATCH --error=logs/re_retrbudget_lowN_%A_%a.err
#SBATCH --time=6:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-4
#
# REPRO retrain-vs-label-budget curve -- LOW-N EXTENSION.
# Clone of retrain_budget.slurm (N=100..2000) extended DOWN to {5,10,25,50}/app so
# the from-scratch retrain curve on fig:kchoice starts at the SAME leftmost budget
# as the full-network fine-tune curve (which ft_budget_curve_lowN.slurm took to
# N=5). Fixes the "weekly retrain line starts late" gap on the figure.
# GRID: one array task per eval week in {41,44,47,50,52}; each task retrains all
# four low budgets for that week. Output npz land next to the existing N>=100 npz
# (WEEK-<w>_N<N>.npz); build_kchoice_repro_jsons.py globs WEEK-*_N*.npz so they
# are picked up automatically on re-aggregation.
# Output: results/critics_repro/retrain_budget_curve/WEEK-<w>_N{5,10,25,50}.npz
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs exps/repro/retrain_budget/tmp
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export RETRAIN_SRC_EXP=exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16

WEEKS=(41 44 47 50 52)
W=${WEEKS[$SLURM_ARRAY_TASK_ID]}

echo "=== REPRO retrain-budget LOW-N: week $W (task $SLURM_ARRAY_TASK_ID) | clipmask eval ==="
$PYTHON scripts/critics/retrain_budget_curve.py \
    --week $W \
    --budgets 5,10,25,50 \
    --device cuda:0 --epochs 60 --patience 8 --lr 1e-3 \
    --batch_size 64 --num_workers 6 --seed 42 \
    --out_dir results/critics_repro/retrain_budget_curve \
    --tmp_dir exps/repro/retrain_budget/tmp
echo "=== done week $W ==="
