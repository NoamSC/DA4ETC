#!/bin/bash
#SBATCH --job-name=p2_cpu
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

# P2 CPU caches: (1) metrics-grid cache via plot_paper_figures (writes cache into
# the new inference dir; figs go to figs_repro), and (2) t-SNE shared-refit cache
# (env-routed to repro paths). Both are CPU-only (read npz embeddings, no model fwd).
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs figs_repro results/tsne_cache

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_p2_cpu_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_p2_cpu_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
echo "P2 CPU caches (wk16 repro) | node=$(hostname)"
set -e

echo "=== [1/2] metrics-grid cache (ref week 16) ==="
$PYTHON archive/plot_paper_figures.py \
    --inference_dir results/inference/cesnet_mm_repro_w16_vanilla \
    --reference_week 16 \
    --recompute \
    --output_dir figs_repro

echo "=== [2/2] t-SNE shared-refit cache (compute) ==="
export TSNE_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
export TSNE_CACHE=results/tsne_cache/tsne_shared_all_weeks_repro.npz
export TSNE_OUT=figs_repro/tsne_hero
$PYTHON scripts/viz/tsne_shared_refit.py --stage compute --backend sklearn

echo "Completed P2 CPU caches"
