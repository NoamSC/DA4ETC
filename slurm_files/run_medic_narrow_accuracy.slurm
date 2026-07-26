#!/bin/bash
#SBATCH --job-name=medic_narrow_acc
#SBATCH --output=logs/medic_narrow_acc_%j.out
#SBATCH --error=logs/medic_narrow_acc_%j.err
#SBATCH --time=2:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# ---- W16 canonical regime env (per medic_fullrlls_maintenance.py docstring) ----
export REPAIR_INF_DIR=/home/anatbr/students/noamshakedc/da4etc/results/inference_auditfix/week_16_vanilla_bs64
export JR_REF_WEEK=16
export JR_PANEL=/home/anatbr/students/noamshakedc/da4etc/figs/isolation_w16/isolation_scores_cache.npz
export JR_THR=0.21595234348064105
export MEDIC_EST_CACHE=/home/anatbr/students/noamshakedc/da4etc/figs/isolation_w16/estimator_variants_cache.npz

echo "==== MEDIC-narrow per-week accuracy (canonical P2, W16) ===="
$PY scripts/analysis/medic_narrow_accuracy.py

echo "medic narrow accuracy done"
