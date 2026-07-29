#!/bin/bash
#SBATCH --job-name=re_ftbudget
#SBATCH --output=logs/re_ftbudget_%A_%a.out
#SBATCH --error=logs/re_ftbudget_%A_%a.err
#SBATCH --time=6:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-24
#
# REPRO full-network FINE-TUNE vs label-budget curve, NEW clip+mask backbone.
# GRID: budget N in {100,250,500,1000,2000} x eval week in {41,44,47,50,52} = 25
# cells, ONE array task per (N, week) cell (parallel). Each fine-tunes the whole
# wk16 source net at budget N for its week (leak-free, class-balanced, diagonal
# train-w/eval-w), frozen-infers on that week's test, and writes a per-cell json.
# Matches retrain_budget.slurm cell-for-cell so FT vs from-scratch are comparable.
# Output: results/critics_repro/ft_budget_curve/cell_N<N>_w<week>.json (resumable)
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs exps/repro/ft_budget/tmp
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# clip+mask normalization (train + eval parity via CESNET_NORM_STATS)
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
# NEW clip+mask wk16 source whose WEIGHTS are fine-tuned (not just architecture)
export BMF_SRC_EXP=exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16

BUDGETS=(100 250 500 1000 2000)
WEEKS=(41 44 47 50 52)
NW=${#WEEKS[@]}                     # 5
BI=$(( SLURM_ARRAY_TASK_ID / NW ))  # budget index 0..4
WI=$(( SLURM_ARRAY_TASK_ID % NW ))  # week index 0..4
N=${BUDGETS[$BI]}
W=${WEEKS[$WI]}

echo "=== REPRO FT-budget-curve: N=$N/app week=$W (task $SLURM_ARRAY_TASK_ID) | clipmask ==="
$PYTHON scripts/scratch/ft_budget_curve_cell.py \
    --week $W --budget $N \
    --device cuda:0 --epochs 8 --patience 3 --lr 1e-4 \
    --batch_size 64 --num_workers 6 --seed 42 \
    --out_dir results/critics_repro/ft_budget_curve \
    --tmp_dir exps/repro/ft_budget/tmp
echo "=== done N=$N week=$W ==="
