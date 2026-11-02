#!/bin/bash
#SBATCH --job-name=medic_critics
#SBATCH --output=logs/medic_critics_%j.out
#SBATCH --error=logs/medic_critics_%j.err
#SBATCH --time=8:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# ---- W16 regime env (canonical, per medic_fullrlls_maintenance.py docstring) ----
export REPAIR_INF_DIR=/home/anatbr/students/noamshakedc/da4etc/results/inference_auditfix/week_16_vanilla_bs64
export JR_REF_WEEK=16
export JR_PANEL=/home/anatbr/students/noamshakedc/da4etc/figs/isolation_w16/isolation_scores_cache.npz
export JR_THR=0.21595234348064105
export MEDIC_EST_CACHE=/home/anatbr/students/noamshakedc/da4etc/figs/isolation_w16/estimator_variants_cache.npz

echo "==== EXPERIMENT B step 1: label-free tau (reference-week self-null) ===="
$PY scripts/analysis/labelfree_tau_cesnet.py --tag w16 --z 2.0

# read the RLLS label-free tau back out
TAU=$($PY -c "import json; print(json.load(open('results/critics/labelfree_tau_w16.json'))['rlls_null']['tau_labelfree'])")
echo "label-free RLLS tau = $TAU"

echo "==== EXPERIMENT A: 5-seed maintenance sweep (medic + flat reseeded) ===="
for S in 42 1 2 3 4; do
  echo "---- seed $S ----"
  $PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 \
      --seed $S --out_suffix _seed$S --n_jobs 16
done

echo "==== EXPERIMENT B step 2: MEDIC-narrow under label-free tau (seed 42) ===="
$PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 \
    --seed 42 --tau_labelfree $TAU --out_suffix _labelfree --n_jobs 16

echo "==== aggregate both deliverable JSONs ===="
$PY scripts/analysis/critics_aggregate.py both

echo "medic critics done"
