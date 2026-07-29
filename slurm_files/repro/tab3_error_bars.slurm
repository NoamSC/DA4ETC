#!/bin/bash
#SBATCH --job-name=re_tab3eb
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=10:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#
# PIPELINE 2: Table III error bars (#23) on the NEW wk16 backbone, at the
# tau=0.10 operating point. Two stages, all CPU:
#   [A] 5-seed MEDIC full-RLLS maintenance at tau=0.10 (seeds 1,2,3,4,42) ->
#       results/critics_repro/medic_fullrlls_maintenance_w16_seed{s}.json
#       plus a per-flow preds dump (seed 42) -> table5_preds_w16_seed42.npz
#   [B] table5_error_bars.py: B=1000 eval-bootstrap +/-std on ALL tab:maint rows
#       + 5-seed MEDIC seed_std footnote.
# All paths routed to results/critics_repro via env; canonical results/critics
# is never touched. Oracle/baseline dirs point at the NEW-backbone repro npz.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_tab3eb_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_tab3eb_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
INFDIR=results/inference/cesnet_mm_repro_w16_vanilla
# MEDIC pipeline inputs (same convention as p3d_medic_w16.slurm)
export REPAIR_INF_DIR="$INFDIR"
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal

echo "=== [A] 5-seed MEDIC maintenance @ tau=0.10 (new backbone) | node=$(hostname) ==="
for S in 1 2 3 4 42; do
    echo "--- seed ${S} ---"
    EXTRA=""
    if [ "$S" -eq 42 ]; then EXTRA="--dump_preds"; fi
    $PYTHON scripts/analysis/medic_fullrlls_maintenance.py \
        --tag w16 --seed "$S" --tau_labelfree 0.10 \
        --out_dir results/critics_repro --out_suffix "_seed${S}" \
        --n_jobs 16 $EXTRA
done
# table5_error_bars expects filenames medic_fullrlls_maintenance_w16_seed{s}.json;
# the --out_suffix _seed{S} produces exactly that. preds dump (seed42) lands as
# results/critics_repro/table5_preds_w16_seed42.npz (out_dir honored by dump path).

echo "=== [B] table5_error_bars (B=1000 eval-bootstrap + 5-seed std) ==="
export VAN_DIR="$INFDIR"
export RETRAIN_FWD_DIR=results/inference_repro/retrain_w42_fwd
export COTTA_DIR=results/inference_repro/week_16_cotta
export DANN_DIR=results/inference_repro/dann_fwd_w16_diagonal
export ST_DIR=results/inference_repro/baseline_netttt_st_w16
export DE_DIR=results/inference_repro/baseline_droidevolver_w16
export UNIALIGN_DIR=results/inference_repro/baseline_unialign_w16
export MEDIC_SEED_DIR=results/critics_repro
export TABLE5_PREDS_NPZ=results/critics_repro/table5_preds_w16_seed42.npz
export TABLE5_OUT_JSON=results/critics_repro/table5_error_bars_repro.json
$PYTHON scripts/analysis/table5_error_bars.py

echo "=== done tab3 error bars -> results/critics_repro/table5_error_bars_repro.json ==="
