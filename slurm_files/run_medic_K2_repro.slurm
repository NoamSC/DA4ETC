#!/bin/bash
#SBATCH --job-name=medic_K2
#SBATCH --output=logs/medic_K2_%j.out
#SBATCH --error=logs/medic_K2_%j.err
#SBATCH --time=6:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# W16 regime, NEW backbone repro caches, tau=0.22 (hindsight THR default). K=2 narrow.
export REPAIR_INF_DIR=/home/anatbr/students/noamshakedc/da4etc/results/inference/cesnet_mm_repro_w16_vanilla
export JR_REF_WEEK=16
export JR_PANEL=/home/anatbr/students/noamshakedc/da4etc/figs_repro/isolation_scores_cache.npz
export JR_THR=0.21595234348064105
export MEDIC_EST_CACHE=/home/anatbr/students/noamshakedc/da4etc/figs_repro/estimator_variants_cache.npz
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal

echo "==== MEDIC-narrow maintenance at K=2 (scarce regime), tau=0.22, +dump_preds ===="
$PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 --K 2 \
    --seed 42 --out_suffix _K2_repro --out_dir results/critics_repro \
    --dump_preds --n_jobs 16
echo "medic K2 done"
