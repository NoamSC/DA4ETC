#!/bin/bash
#SBATCH --job-name=re_retrbudget
#SBATCH --output=logs/re_retrbudget_%A_%a.out
#SBATCH --error=logs/re_retrbudget_%A_%a.err
#SBATCH --time=8:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-4
#
# REPRO retrain-vs-label-budget scaling curve. Clone of retrain_budget_curve.slurm:
# per-week (FQ weeks 41-52 subset {41,44,47,50,52}) x per-budget {100,250,500,
# 1000,2000} from-scratch retrain, diagonal frozen-infer. Routes npz to the repro
# critics path and temp parquet into exps/repro/retrain_budget. Eval loader honors
# CESNET_NORM_STATS=clipmask (create_week_loader) for new-backbone scoring parity.
# NOTE: retrain_budget_curve.py hardcodes SRC_CKPT (=exps/.../week_16, used only
# for architecture/shape when re-initialized from scratch) and its TRAIN-side
# NORM_STATS (=normalization_stats.npz); neither is CLI-overridable, so the seed
# source dir + train-side stats stay at originals (see report ambiguity note).
# Output: results/critics_repro/retrain_budget_curve/WEEK-<w>_N<N>.npz
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
# Seed architecture from the NEW clip+mask wk16 source (weights are reinit'd from
# scratch; this only supplies config/architecture). NORM_STATS now honors the env
# above for the TRAIN loader too (retrain_budget_curve.py patched), fixing the
# train/eval normalization mismatch.
export RETRAIN_SRC_EXP=exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16

WEEKS=(41 44 47 50 52)
W=${WEEKS[$SLURM_ARRAY_TASK_ID]}

echo "=== REPRO retrain-budget-curve: week $W (task $SLURM_ARRAY_TASK_ID) | clipmask eval ==="
$PYTHON scripts/critics/retrain_budget_curve.py \
    --week $W \
    --budgets 100,250,500,1000,2000 \
    --device cuda:0 --epochs 60 --patience 8 --lr 1e-3 \
    --batch_size 64 --num_workers 6 --seed 42 \
    --out_dir results/critics_repro/retrain_budget_curve \
    --tmp_dir exps/repro/retrain_budget/tmp
echo "=== done week $W ==="
