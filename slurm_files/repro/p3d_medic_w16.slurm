#!/bin/bash
#SBATCH --job-name=re_medic16
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16

# P3d (wk16, CPU): estimator-variants cache + MEDIC-narrow maintenance curve on the
# NEW backbone. Independent of DANN/CoTTA -> runs in parallel with the GPU sweeps.
# Writes ONLY to repro paths / suffixed filenames; the paper's canonical caches are
# never touched. Feeds the MEDIC line of fig_maintenance_p2_family (fig 1).
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_medic16_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_medic16_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
INFDIR=results/inference/cesnet_mm_repro_w16_vanilla

echo "=== [1/2] estimator-variants cache (ref wk16, new backbone) | node=$(hostname) ==="
$PYTHON scripts/analysis/isolation_estimator_variants.py \
    --inference_dir "$INFDIR" \
    --reference_week 16 \
    --output_dir figs_repro \
    --recompute

echo "=== [2/2] MEDIC-narrow full-RLLS maintenance (wk16) -> _repro suffix ==="
export REPAIR_INF_DIR="$INFDIR"
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"
# Oracle from the NEW-backbone weekly-retrain diagonal, NOT the old-backbone default.
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal
$PYTHON scripts/analysis/medic_fullrlls_maintenance.py --tag w16 --out_suffix _repro --n_jobs 16

echo "=== done: figs_repro/estimator_variants_cache.npz + results/critics/medic_fullrlls_maintenance_w16_repro.json ==="
