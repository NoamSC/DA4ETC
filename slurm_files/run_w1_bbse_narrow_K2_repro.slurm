#!/bin/bash
#SBATCH --job-name=w1_bbse_narrow
#SBATCH --output=logs/w1_bbse_narrow_%j.out
#SBATCH --error=logs/w1_bbse_narrow_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export REPAIR_INF_DIR=/home/anatbr/students/noamshakedc/da4etc/results/inference_repro/week_1_vanilla
export JR_REF_WEEK=1
export JR_PANEL=/home/anatbr/students/noamshakedc/da4etc/figs_repro/isolation_w1/isolation_scores_cache.npz
export JR_THR=0.25739818846752
export MEDIC_EST_CACHE=/home/anatbr/students/noamshakedc/da4etc/figs_repro/isolation_w1/estimator_variants_cache.npz
$PY scripts/scratch/w1_bbse_narrow_K2_repro.py
echo "Completed w1_bbse_narrow_K2_repro"
