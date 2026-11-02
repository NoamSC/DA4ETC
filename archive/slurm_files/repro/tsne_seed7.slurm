#!/bin/bash
#SBATCH --job-name=tsne_s7
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16

# Re-run the new-backbone t-SNE with a DIFFERENT seed (7 vs the original 42),
# WITHOUT overriding: new cache + new figure dir. Lets us check the tSNE story is
# seed-robust. Reads the same new-backbone vanilla inference + label mapping.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs figs_repro/tsne_seed7 results/tsne_cache
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_tsne_s7_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_tsne_s7_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export TSNE_SEED=7
export TSNE_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
export TSNE_CACHE=results/tsne_cache/tsne_shared_all_weeks_repro_seed7.npz
export TSNE_OUT=figs_repro/tsne_seed7

echo "=== [1/2] t-SNE compute (seed 7) -> $TSNE_CACHE | node=$(hostname) ==="
$PYTHON scripts/viz/tsne_shared_refit.py --stage compute --backend sklearn

echo "=== [2/2] render 4 hero panels (seed 7) -> $TSNE_OUT ==="
$PYTHON scripts/viz/fig1_hero_shared.py

echo "=== done: seed-7 tSNE cache + figs in figs_repro/tsne_seed7 (originals untouched) ==="
