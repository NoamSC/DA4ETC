#!/bin/bash
#SBATCH --job-name=re_widealloc
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=14

# NEW-backbone (multimodal CESNET, clip+mask, W16 source) reproduction of the two
# MEDIC-wide allocation-ablation rows currently NaN in tab:ablation:
#   (1) distribution held fixed at the reference week  (flat_src_pred)
#   (2) equal weight per application                   (flat_perapp)
# Anchor = deployable MEDIC-wide (flat_bbse_pred), must reproduce FQ ~0.727.
# Writes ONLY results/critics_repro/wide_allocation_ablation_repro.json.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_widealloc_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_widealloc_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export REPAIR_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal

echo "=== wide-allocation ablation (new backbone, W16) | node=$(hostname) ==="
$PYTHON scripts/scratch/wide_allocation_ablation_repro.py --n_jobs 14
echo "=== DONE ==="
