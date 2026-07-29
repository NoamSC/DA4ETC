#!/bin/bash
#SBATCH --job-name=re_abl_t010
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16

# Re-anchor Table IV component ablation + detector-value decomposition at tau=0.10
# (paper's committed operating point) on the NEW wk16 backbone. CPU-only.
# Writes ONLY results/critics_repro/ablation_table_tau0p10_repro.json and
# results/critics_repro/detector_value_tau0p10_repro.json (constraint-safe).
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_abl_t010_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_abl_t010_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

export CESNET_NORM_STATS=normalization_stats_clipmask.npz   # convention only
export REPAIR_INF_DIR="$PWD/results/inference/cesnet_mm_repro_w16_vanilla"
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"

echo "=== tau=0.10 ablation + detector value (new wk16 backbone) | node=$(hostname) ==="
$PYTHON scripts/scratch/tau0p10_ablation_detector_repro.py --n_jobs 16
echo "=== done: results/critics_repro/{ablation_table_tau0p10_repro,detector_value_tau0p10_repro}.json ==="
