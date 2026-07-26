#!/bin/bash
#SBATCH --job-name=re_abl16cpu
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=10:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16

# tab:ablation reproduction on the NEW wk16 backbone -- CPU arms. cpu-killable.
# Runs (in order, set -e):
#   [1] ablation_arms.py         -> new component arms (anchor/windowed5/windowed10/warm30/warm100)
#   [2] detector_value_experiments.py -> cost-to-parity + temporal-gating (E1/E2)
#   [3] build_ablation_table.py  -> aggregates arms into the ablation table
#
# CLOBBER HANDLING (all three write HARDCODED canonical paths with NO CLI override):
#   * ablation_arms.py OUT   = results/critics/ablation/ablation_arms_w16.json  (hardcoded)
#       and it HARD-ASSERTS bit-exact anchor vs results/critics/medic_fullrlls_maintenance_w16.json
#       (module const CANON). On the new backbone that canonical is the OLD backbone,
#       so the anchor would sys.exit(1). We therefore back up BOTH the OUT file and the
#       canonical medic json, TEMPORARILY substitute the repro medic json
#       (results/critics/medic_fullrlls_maintenance_w16_repro.json, produced by
#       p3d_medic_w16.slurm) as the canonical so the anchor validates on the NEW
#       backbone, then restore everything. See FLAG (A) in the handoff.
#   * detector_value_experiments.py writes results/critics/detector_value.json +
#       figs/critics/fig_detector_value.png (hardcoded). Backed up + restored; the
#       new-backbone artifacts are copied out to results/critics_repro/ +
#       figs_repro/ before restore. See FLAG (B).
#   * build_ablation_table.py reads ~13 hardcoded results/critics/*.json (mostly
#       OLD-backbone numbers) and writes results/critics/ablation_table.{json,md}
#       (hardcoded). Only ablation/ablation_arms_w16.json is regenerated here on the
#       new backbone; every other input row is still the OLD backbone. We back up +
#       restore the two outputs and copy the produced table to results/critics_repro/.
#       See FLAG (C): the resulting table is a HYBRID (new arms rows + old aggregate
#       rows) -- treat only the ablation_arms-derived rows as new-backbone.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro figs_repro results/critics/ablation figs/critics
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_abl16cpu_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_abl16cpu_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

export CESNET_NORM_STATS=normalization_stats_clipmask.npz   # convention only (see FLAG D)
INFDIR=results/inference/cesnet_mm_repro_w16_vanilla

# MEDIC/repair embedder + panel + estimator inputs (same as p3d_medic_w16.slurm)
export REPAIR_INF_DIR="$INFDIR"
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"

CANON=results/critics/medic_fullrlls_maintenance_w16.json
CANON_REPRO=results/critics/medic_fullrlls_maintenance_w16_repro.json
ARMS_OUT=results/critics/ablation/ablation_arms_w16.json
DV_JSON=results/critics/detector_value.json
DV_FIG=figs/critics/fig_detector_value.png
TBL_JSON=results/critics/ablation_table.json
TBL_MD=results/critics/ablation_table.md

# --- backup canonical/clobberable files, restore on ANY exit ------------------
BK=$(mktemp -d)
restore() {
    for f in "$CANON" "$ARMS_OUT" "$DV_JSON" "$DV_FIG" "$TBL_JSON" "$TBL_MD"; do
        b="$BK/$(echo "$f" | tr '/' '_')"
        if [ -f "$b" ]; then cp -f "$b" "$f"; else rm -f "$f"; fi
    done
    echo "[restore] canonical results/critics/* + figs/critics/* restored from backup"
}
trap restore EXIT
for f in "$CANON" "$ARMS_OUT" "$DV_JSON" "$DV_FIG" "$TBL_JSON" "$TBL_MD"; do
    [ -f "$f" ] && cp -f "$f" "$BK/$(echo "$f" | tr '/' '_')" || true
done

# substitute the repro medic json as canonical so ablation_arms' anchor validates
# on the NEW backbone (restored by the trap afterwards)
if [ ! -f "$CANON_REPRO" ]; then
    echo "[FATAL] $CANON_REPRO missing -- run slurm_files/repro/p3d_medic_w16.slurm first"; exit 1
fi
cp -f "$CANON_REPRO" "$CANON"

echo "=== [1/3] ablation_arms.py (new component arms, new backbone) | node=$(hostname) ==="
$PYTHON scripts/analysis/ablation_arms.py --n_jobs 16
cp -f "$ARMS_OUT" results/critics_repro/ablation_arms_w16_repro.json
echo "[copied] -> results/critics_repro/ablation_arms_w16_repro.json"

echo "=== [2/3] detector_value_experiments.py (E1 cost-to-parity + E2 temporal gating) ==="
$PYTHON scripts/analysis/detector_value_experiments.py --n_jobs 16
cp -f "$DV_JSON" results/critics_repro/detector_value_repro.json
[ -f "$DV_FIG" ] && cp -f "$DV_FIG" figs_repro/fig_detector_value_repro.png || true
echo "[copied] -> results/critics_repro/detector_value_repro.json (+ figs_repro/fig_detector_value_repro.png)"

echo "=== [3/3] build_ablation_table.py (aggregate; HYBRID new-arms + old-aggregate rows) ==="
$PYTHON scripts/analysis/build_ablation_table.py
cp -f "$TBL_JSON" results/critics_repro/ablation_table_repro.json
cp -f "$TBL_MD" results/critics_repro/ablation_table_repro.md
echo "[copied] -> results/critics_repro/ablation_table_repro.{json,md}"

echo "=== done tab_ablation_cpu (canonical files will be restored by trap on exit) ==="
