#!/bin/bash
#SBATCH --job-name=re_f78
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=05:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16

# fig7 (repair_head_bakeoff) + fig8 (medic_k_crossover) caches on the NEW backbone.
# CPU, over the repro vanilla inference. repair_head_bakeoff has --out_json (clean);
# medic_k_crossover hardcodes results/critics/*.json + figs/critics/*.png -> backup/restore.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro figs_repro results/critics figs/critics
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_f78_${SLURM_JOB_ID}.out"; ERRFILE="logs/${TIMESTAMP}_re_f78_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
set -e

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export REPAIR_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"

echo "=== [1/2] repair_head_bakeoff (fig7) -> results/critics_repro ==="
$PYTHON scripts/analysis/repair_head_bakeoff.py \
    --out_json results/critics_repro/repair_head_bakeoff.json --n_jobs 16

echo "=== [2/2] medic_k_crossover (fig8) with backup/restore of canonical outputs ==="
KX=results/critics/medic_k_crossover.json
KXFIG=figs/critics/fig_medic_k_crossover.png
[ -f "$KX" ] && cp -f "$KX" "$KX.bak_repro" || true
[ -f "$KXFIG" ] && cp -f "$KXFIG" "$KXFIG.bak_repro" || true
restore() {
    [ -f "$KX.bak_repro" ] && mv -f "$KX.bak_repro" "$KX" || true
    [ -f "$KXFIG.bak_repro" ] && mv -f "$KXFIG.bak_repro" "$KXFIG" || true
    echo "[restore] canonical k_crossover outputs restored"
}
trap restore EXIT
$PYTHON scripts/analysis/medic_k_crossover.py --n_jobs 16
cp -f "$KX" results/critics_repro/medic_k_crossover_repro.json
[ -f "$KXFIG" ] && cp -f "$KXFIG" figs_repro/fig_medic_k_crossover_repro.png || true
echo "=== done: repair_head_bakeoff.json + medic_k_crossover_repro.json in results/critics_repro ==="
