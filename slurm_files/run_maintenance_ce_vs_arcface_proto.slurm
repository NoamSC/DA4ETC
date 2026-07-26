#!/bin/bash
#SBATCH --job-name=mnt_cvap
#SBATCH --partition=cpu-killable
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/mnt_cvap_%j.out
#SBATCH --error=logs/mnt_cvap_%j.err

# Maintenance parity figure: CE+MEDIC (LR head) vs ArcFace+prototype (Mahalanobis
# nearest-centroid head) on the SAME axes, sharing the IDENTICAL targeted paid bank.
# CPU-only (numpy/sklearn cold head fits, joblib-parallel across weeks). NO GPU.

set -e
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# One BLAS thread per joblib worker; joblib parallelises across the 36 weeks.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "=== CE pass (untouched + MEDIC-LR + flat) ==="
$PY scripts/analysis/fig_maintenance_ce_vs_arcface_proto.py --embedder ce --n_jobs 14

echo "=== ArcFace pass (untouched + prototype-Maha) ==="
$PY scripts/analysis/fig_maintenance_ce_vs_arcface_proto.py --embedder arcface --n_jobs 14

echo "=== merge + figure + anchor check ==="
$PY scripts/analysis/fig_maintenance_ce_vs_arcface_proto.py --merge

echo "=== DONE ==="
