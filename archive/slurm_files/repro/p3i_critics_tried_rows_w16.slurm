#!/bin/bash
#SBATCH --job-name=re_tried16
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16

# P3i (wk16, CPU-ONLY): fill the two "we tried" rows of tab:maint on the NEW
# backbone -- ROW 5 Prototype few-shot repair, ROW 4 Open-set-triggered repair.
# Both operate on cached embeddings/softmax + the frozen wk16 checkpoint head, no
# GPU. Protocol IDENTICAL to medic_fullrlls_maintenance.py (repair_core paid bank,
# forward weeks 17..52, FQ 41..52, all-180 macro-F1); baselines (static + weekly
# retrain) read from the MEDIC repro json so gap-closed is comparable. K=2 =>
# ~5k paid shots == the paper ~5k label budget for these rows. Writes ONLY to
# results/critics_repro/; the canonical caches are never touched.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_tried16_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_tried16_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
INFDIR=results/inference/cesnet_mm_repro_w16_vanilla
CKPT="$PWD/exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/weights/best_model.pth"

# repair_core / joint_repair_allflagged config: point the paid-bank + panel + label
# map at the repro backbone (env-overridable; NOT the old-backbone defaults).
export REPAIR_INF_DIR="$INFDIR"
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export JR_THR=0.21595234348064105
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"
export REPAIR_LABEL_MAP=/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json
export OSR_CHECKPOINT="$CKPT"

echo "=== [1/2] ROW 5 Prototype few-shot repair (wk16, new backbone) | node=$(hostname) ==="
$PYTHON scripts/analysis/prototype_fewshot_maintenance.py \
    --tag w16 --K 2 --n_jobs 16 \
    --out_dir results/critics_repro

echo "=== [2/2] ROW 4 Open-set-triggered repair (wk16, new backbone) ==="
$PYTHON scripts/analysis/openset_triggered_maintenance.py \
    --tag w16 --K 2 --n_jobs 16 \
    --checkpoint "$CKPT" \
    --out_dir results/critics_repro

echo "=== done: results/critics_repro/{prototype_fewshot,openset_triggered}_maintenance_w16_repro.json ==="
