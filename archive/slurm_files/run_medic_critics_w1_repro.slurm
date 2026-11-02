#!/bin/bash
#SBATCH --job-name=medic_w1_repro
#SBATCH --output=logs/medic_w1_repro_%j.out
#SBATCH --error=logs/medic_w1_repro_%j.err
#SBATCH --time=8:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# ---- W1 regime env, NEW backbone (clip+mask) repro caches ----
export REPAIR_INF_DIR=/home/anatbr/students/noamshakedc/da4etc/results/inference_repro/week_1_vanilla
export JR_REF_WEEK=1
export JR_PANEL=/home/anatbr/students/noamshakedc/da4etc/figs_repro/isolation_w1/isolation_scores_cache.npz
export JR_THR=0.25739818846752
export MEDIC_EST_CACHE=/home/anatbr/students/noamshakedc/da4etc/figs_repro/isolation_w1/estimator_variants_cache.npz
# regime-independent weekly-retrain oracle (NEW backbone diagonal)
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal

echo "==== W1 MEDIC maintenance (default = hindsight THR ~0.257, tau=0.22-analogue) ===="
$PY scripts/analysis/medic_fullrlls_maintenance.py --tag w1 \
    --seed 42 --out_suffix _repro --out_dir results/critics_repro --n_jobs 16

echo "==== W1 MEDIC maintenance (label-free tau=0.10 operating point) ===="
$PY scripts/analysis/medic_fullrlls_maintenance.py --tag w1 \
    --seed 42 --tau_labelfree 0.10 --out_suffix _tau0p10_repro \
    --out_dir results/critics_repro --n_jobs 16

echo "medic w1 repro done"
