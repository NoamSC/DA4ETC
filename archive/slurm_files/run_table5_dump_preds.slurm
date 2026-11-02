#!/bin/bash
#SBATCH --job-name=t5_dump
#SBATCH --output=logs/t5_dump_%j.out
#SBATCH --error=logs/t5_dump_%j.err
#SBATCH --time=3:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "==== Table-V error bars: seed-42 dump of per-flow medic+flat preds ===="
# --out_suffix _dumpcheck so the summary json does NOT clobber the canonical
# seed42 anchor; the per-flow npz (table5_preds_w16_seed42.npz) is what we need.
$PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 \
    --seed 42 --dump_preds --out_suffix _dumpcheck --n_jobs 16
echo "==== exit $? ===="
