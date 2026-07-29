#!/bin/bash
#SBATCH --job-name=wk1_maint_cpu
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

# fig:maint_w1 / fig:appendixE (week-10 analysis) wk1 CPU stages, new multimodal
# backbone. Reference week = 1, source = week_1_vanilla. All stages CPU-only
# (read precomputed inference npz + classifier weights; no GPU forward).
#   [1/4] precision_isolation_ablation.py (ref1)  -> isolation_scores_cache.npz + isolation_metrics.json
#   [2/4] isolation_estimator_variants.py  (ref1) -> estimator_variants_cache.npz
#   [3/4] medic_fullrlls_maintenance.py --tag w1  -> medic_fullrlls_maintenance_w1_repro.json
#   [4/4] plot_paper_figures.py (ref1)            -> metrics_cache_ref1_grid9.npz (decomp)
# Writes ONLY to figs_repro/, results/critics_repro/, results/inference_repro/.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs figs_repro/isolation_w1 results/critics_repro

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_wk1_maint_cpu_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_wk1_maint_cpu_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
echo "wk1 maintenance CPU stages (ref_week=1, new backbone) | node=$(hostname)"
set -e

VAN=results/inference_repro/week_1_vanilla
CKPT=exps/cesnet_mm_abl_cmsched/WEEK-2022-01/weights/best_model.pth
ISO_DIR=figs_repro/isolation_w1
DSROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2

echo "=== [1/4] precision_isolation_ablation (ref week 1) ==="
$PYTHON scripts/analysis/precision_isolation_ablation.py \
    --inference_dir "$VAN" \
    --checkpoint "$CKPT" \
    --reference_week 1 \
    --dataset_root "$DSROOT" \
    --output_dir "$ISO_DIR" \
    --recompute

echo "=== [2/4] isolation_estimator_variants (ref week 1) ==="
$PYTHON scripts/analysis/isolation_estimator_variants.py \
    --inference_dir "$VAN" \
    --reference_week 1 \
    --output_dir "$ISO_DIR"

# Read the wk1 monitor operating point (ours.thr) produced by stage 1.
THR=$($PYTHON -c "import json;print(json.load(open('$ISO_DIR/isolation_metrics.json'))['operating_point']['ours']['thr'])")
echo "wk1 monitor operating point JR_THR = $THR"

echo "=== [3/4] medic_fullrlls_maintenance --tag w1 ==="
export REPAIR_INF_DIR=$(pwd)/$VAN
export JR_REF_WEEK=1
export JR_PANEL=$(pwd)/$ISO_DIR/isolation_scores_cache.npz
export JR_THR=$THR
export MEDIC_EST_CACHE=$(pwd)/$ISO_DIR/estimator_variants_cache.npz
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal
$PYTHON scripts/analysis/medic_fullrlls_maintenance.py --tag w1 \
    --seed 42 --n_jobs 16 \
    --out_dir results/critics_repro --out_suffix _repro

echo "=== [4/4] plot_paper_figures metrics-grid cache (ref week 1) ==="
$PYTHON archive/plot_paper_figures.py \
    --inference_dir "$VAN" \
    --dataset_root "$DSROOT" \
    --reference_week 1 --em --recompute \
    --skip a b c c2 d e f g h i

echo "Completed wk1 maintenance CPU stages"
