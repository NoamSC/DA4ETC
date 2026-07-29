#!/bin/bash
#SBATCH --job-name=re_cadence
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-2
#
# PIPELINE 3: cadence-retrain forward inference for the currently-NaN tab:maint
# (Table III) rows on the NEW backbone. All per-week retrain-oracle models already
# exist (exps/repro/weekly_retrain/WEEK-2022-{17..52}); this just runs the
# off-diagonal forward-inference each cadence needs (diagonal weeks are copied
# from results/inference_repro/weekly_retrain_diagonal).
#   task 0 -> monthly full retrain (every 4 weeks) -> results/inference_repro/retrain_monthly/
#   task 1 -> retrain every 6 months (weeks 17,41) -> results/inference_repro/retrain_6mo/
#   task 2 -> MFWDD-triggered retrain              -> results/inference_repro/mfwdd_triggered/
# Scoring (P2 macro-F1) of these dirs is done downstream by the parent.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

CADENCES=(monthly sixmo mfwdd)
CAD=${CADENCES[$SLURM_ARRAY_TASK_ID]}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TAG="re_cadence_${CAD}"
OUTFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz

echo "=== REPRO cadence=${CAD} retrain inference (new backbone) | node=$(hostname) ==="
$PYTHON scripts/scratch/cadence_retrain_infer_repro.py \
    --cadence "$CAD" \
    --period 4 --ksig 2.0 \
    --cache figs_repro/isolation_scores_cache.npz \
    --out_root results/inference_repro \
    --device cuda:0 \
    --batch_size 64
STATUS=$?
echo "=== REPRO cadence=${CAD} exit ${STATUS} ==="
exit $STATUS
