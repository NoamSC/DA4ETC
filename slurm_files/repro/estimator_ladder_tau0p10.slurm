#!/bin/bash
#SBATCH --job-name=re_estlad
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16

# Appendix-A repair-correction estimator ladder at tau=0.10 (paper operating point)
# on the NEW wk16 backbone. CPU-only. Detection held fixed on the RLLS tau=0.10 gate;
# only the repair prior varies across arms (uncorrected / naive-predicted / argmax /
# bbse-soft / bbse-hard / EM / RLLS / oracle-true). RLLS arm = sanity anchor ~0.773.
# Writes ONLY results/critics_repro/estimator_ladder_tau0p10_repro.json.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_estlad_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_estlad_${SLURM_JOB_ID}.err"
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

echo "=== tau=0.10 repair-correction estimator ladder (new wk16 backbone) | node=$(hostname) ==="
$PYTHON scripts/scratch/estimator_ladder_tau0p10_repro.py --n_jobs 16
echo "=== done: results/critics_repro/estimator_ladder_tau0p10_repro.json ==="
