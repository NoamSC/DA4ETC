#!/bin/bash
#SBATCH --job-name=wide_bbse_kcurve
#SBATCH --output=logs/wide_bbse_kcurve_%j.out
#SBATCH --error=logs/wide_bbse_kcurve_%j.err
#SBATCH --time=3:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export REPAIR_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
export JR_REF_WEEK=16
export JR_PANEL=$PWD/figs_repro/isolation_scores_cache.npz
export MEDIC_EST_CACHE=$PWD/figs_repro/estimator_variants_cache.npz
$PY scripts/scratch/wide_bbse_kcurve_repro.py
echo done
