#!/bin/bash
#SBATCH --job-name=noise_K2
#SBATCH --output=logs/noise_K2_%j.out
#SBATCH --error=logs/noise_K2_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export REPAIR_INF_DIR=/home/anatbr/students/noamshakedc/da4etc/results/inference/cesnet_mm_repro_w16_vanilla
export JR_REF_WEEK=16
export JR_PANEL=/home/anatbr/students/noamshakedc/da4etc/figs_repro/isolation_scores_cache.npz
export JR_THR=0.21595234348064105
export MEDIC_EST_CACHE=/home/anatbr/students/noamshakedc/da4etc/figs_repro/estimator_variants_cache.npz

# K=2 label-noise robustness (medic_only, confusion noise), 5 seeds x {0.1,0.3}
for F in 0.1 0.3; do
  for S in 0 1 2 3 4; do
    $PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 --K 2 \
        --medic_only --noise_frac $F --noise_mode confusion --noise_seed $S \
        --out_suffix _K2_noise-confusion-f${F}-s${S}_repro \
        --out_dir results/critics_repro --n_jobs 16
  done
done
echo "noise K2 done"
