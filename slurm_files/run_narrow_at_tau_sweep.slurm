#!/bin/bash
#SBATCH --job-name=narrow_tau
#SBATCH --output=logs/narrow_tau_%A_%a.out
#SBATCH --error=logs/narrow_tau_%A_%a.err
#SBATCH --time=2:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=14
#SBATCH --array=0-8

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# OWAD ECDF-quantile vs Gaussian mean+2sigma tau for MEDIC-narrow. One array task
# per calibration setting. Narrow-only for the sweep tasks; task 0 (gauss) also
# computes flat/deployed/retrain (the MEDIC-wide control, detector-independent).
# CPU-only -> cpu-killable, NO --gres.

case $SLURM_ARRAY_TASK_ID in
  0) ARGS="--mode gauss" ;;                       # baseline + wide control (full)
  1) ARGS="--mode ecdf_global --q 90    --medic_only" ;;
  2) ARGS="--mode ecdf_global --q 95    --medic_only" ;;
  3) ARGS="--mode ecdf_global --q 97.5  --medic_only" ;;
  4) ARGS="--mode ecdf_global --q 97.72 --medic_only" ;;
  5) ARGS="--mode ecdf_global --q 99    --medic_only" ;;
  6) ARGS="--mode ecdf_perapp --q 95    --medic_only" ;;
  7) ARGS="--mode ecdf_perapp --q 97.72 --medic_only" ;;
  8) ARGS="--mode ecdf_perapp --q 99    --medic_only" ;;
  *) echo "bad task id"; exit 1 ;;
esac

echo "task $SLURM_ARRAY_TASK_ID : $ARGS"
$PY scripts/scratch/narrow_at_tau.py --tag w16 $ARGS
echo "narrow_at_tau task $SLURM_ARRAY_TASK_ID done"
