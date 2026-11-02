#!/bin/bash
#SBATCH --job-name=re_detect16
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

# tab:detection reproduction on the NEW wk16 backbone (clip+mask+cosine). CPU-only.
# Four analyses, all routed to results/critics_repro/ + figs_repro/ so no canonical
# results/critics/*.json or figs/** original is ever touched:
#   [1] auroc_anomaly_detection.py       -> figs_repro/detection/auroc_anomaly_results.json
#   [2] natural_falsealarm_scan.py       -> results/critics_repro/natural_falsealarm/ (STEP-1 scan only)
#   [3] labelshift_severity_sweep.py     -> figs_repro/ (reuses the repro ablation cache)
#   [4] MEDIC maintenance tau sweep      -> results/critics_repro/medic_fullrlls_maintenance_w16_tau*.json
# The tau sweep fills tab:detection's FQ column: one MEDIC-narrow maintenance run per
# operating-point tau on the RLLS statistic R_rlls, via --tau_labelfree, plus the
# label-free tau=0.018 (ref-week self-null mean+2sigma). Each writes a distinct
# _tau-suffixed json under --out_dir results/critics_repro.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro figs_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_detect16_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_detect16_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

# clip+mask norm stats (only consumed by scripts that read raw parquet; the
# detection scripts here read precomputed inference .npz, so this is exported for
# convention/consistency only). See FLAG in the handoff: the file is currently
# absent on disk; harmless for this job.
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
INFDIR=results/inference/cesnet_mm_repro_w16_vanilla
CKPT=exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/weights/best_model.pth

echo "=== [1/4] AUROC anomaly detection (ref wk16, new backbone) | node=$(hostname) ==="
# --inference_dir/--reference_week/--output_dir are all CLI args; output_dir
# routed to figs_repro/detection so figs/auroc_anomaly_results.json is untouched.
$PYTHON scripts/analysis/auroc_anomaly_detection.py \
    --inference_dir "$INFDIR" \
    --reference_week 16 \
    --output_dir figs_repro/detection

echo "=== [2/4] natural false-alarm SCAN (STEP-1 only; ref wk16) ==="
# --results_dir/--fig_dir are CLI args -> repro-routed. Step-1 scan needs the
# dataset label_mapping.json (--dataset_root). No --legacy => no deprecated
# global-monitor steps. Only the scan (scan_candidates.json) feeds the paper.
$PYTHON scripts/analysis/natural_falsealarm_scan.py \
    --inference_dir "$INFDIR" \
    --reference_week 16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --results_dir results/critics_repro/natural_falsealarm \
    --fig_dir figs_repro/natural_falsealarm

echo "=== [3/4] label-shift severity sweep (ref wk16, new backbone) ==="
# Ground-truth + Ours/Naive positives are reused from the repro ablation cache in
# --output_dir (figs_repro/isolation_scores_cache.npz or estimator_variants_cache.npz),
# so --output_dir MUST be figs_repro. --checkpoint = the new wk16 head for MFWDD/OOD.
$PYTHON scripts/analysis/labelshift_severity_sweep.py \
    --inference_dir "$INFDIR" \
    --reference_week 16 \
    --output_dir figs_repro \
    --checkpoint "$CKPT" \
    --recompute

echo "=== [4/4] MEDIC-narrow maintenance tau operating-point sweep ==="
# tab:detection FQ column. medic_fullrlls_maintenance.py reads its embedder/panel/
# estimator inputs from env (set below, same as p3d_medic_w16.slurm) and routes
# output cleanly via --out_dir + --out_suffix (NO clobber of results/critics/*).
export REPAIR_INF_DIR="$INFDIR"
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"
for TAU in 0.05 0.10 0.15 0.22; do
    SUF=$(echo "$TAU" | tr '.' 'p')   # 0.05 -> 0p05
    echo "--- tau=${TAU} (R_rlls operating point) -> _tau${SUF}_repro ---"
    $PYTHON scripts/analysis/medic_fullrlls_maintenance.py \
        --tag w16 --tau_labelfree "$TAU" \
        --out_dir results/critics_repro --out_suffix "_tau${SUF}_repro" \
        --n_jobs 16
done
echo "--- label-free tau=0.018 (ref-week self-null) -> _taulabelfree_repro ---"
$PYTHON scripts/analysis/medic_fullrlls_maintenance.py \
    --tag w16 --tau_labelfree 0.018 \
    --out_dir results/critics_repro --out_suffix "_taulabelfree_repro" \
    --n_jobs 16

echo "=== done tab_detection: figs_repro/detection/, results/critics_repro/natural_falsealarm/, "
echo "     figs_repro/labelshift_sweep_results.json, results/critics_repro/medic_fullrlls_maintenance_w16_tau*_repro.json ==="
