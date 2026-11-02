#!/bin/bash
#SBATCH --job-name=cnn_ours
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-1

# "Ours" for the CNN backbone: build detector-v5 flags (quantile-transferred
# calibration, build_flags_v5_cnn.py) then run the paid-bank weekly LR head
# (joint_repair_discriminative.py, same flags as the multimodal jobs 637345/637549:
# --decision multinomial --bank paid --fast --shots current --holdout --K 10
# --head_cap 150). Task 0 -> week-16 regime, task 1 -> week-1 regime.
# Depends on the CNN isolation caches (run_cnn_isolation_cache.slurm).
# The maintenance figure parses the '[wk N] ... globalF1 X -> Y' lines from this log.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

REGIMES=(week16 week1)
REFS=(16 1)
SRCS=(16 01)
PANELS=(figs/isolation_w16_cnn figs/isolation_cnn)
TAGS=(discdetv5cnn discdetv5w1cnn)
REGIME=${REGIMES[$SLURM_ARRAY_TASK_ID]}
REF=${REFS[$SLURM_ARRAY_TASK_ID]}
SRC=${SRCS[$SLURM_ARRAY_TASK_ID]}
PANEL=${PANELS[$SLURM_ARRAY_TASK_ID]}
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

echo "=== CNN ${REGIME}: build flags v5 ==="
$PY scripts/analysis/build_flags_v5_cnn.py --regime "$REGIME" || exit 1

THRJSON="results/detection_round2/flags_${REGIME}_cnn_thresholds.json"
THR=$($PY -c "import json;print(json.load(open('$THRJSON'))['thr_R'])")
echo "=== CNN ${REGIME}: thr_R=${THR}; run paid-bank weekly LR head (K10, --fast) ==="

env JR_PANEL=$(pwd)/${PANEL}/isolation_scores_cache.npz \
    JR_THR=$THR \
    JR_REF_WEEK=$REF \
    REPAIR_INF_DIR=$(pwd)/results/inference/cesnet-tls-year22/cnn/train_week_${SRC} \
    REPAIR_SOURCE_WEEK=$REF \
  $PY scripts/analysis/joint_repair_discriminative.py \
    --decision multinomial --bank paid --fast --shots current --holdout \
    --K 10 --head_cap 150 \
    --flags "results/detection_round2/flags_v5_${REGIME}_cnn.npz" \
    --out "results/repair/joint_repair_disc_head_paid_K10_detv5_${REGIME}_cnn_v01/metrics.json"
echo "=== exit $? ==="
