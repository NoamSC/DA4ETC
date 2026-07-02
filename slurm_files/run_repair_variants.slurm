#!/bin/bash
#SBATCH --job-name=repair_variants
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=01:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-15
#
# Few-shot REPAIR bake-off: run each variant through the shared harness for both
# source regimes. Tasks 0-7 = week16, 8-15 = week1. Output:
# results/repair/var_<variant>_<regime>/metrics.json  (score with hybrid_compare).
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

VARIANTS=(ncm simpleshot cosine mahalanobis logreg logreg_confuser multiproto transductive)
REGIMES=(week16 week1)
NV=${#VARIANTS[@]}
RID=$(( SLURM_ARRAY_TASK_ID / NV ))
VID=$(( SLURM_ARRAY_TASK_ID % NV ))
VAR=${VARIANTS[$VID]}
REG=${REGIMES[$RID]}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TAG="repvar_${VAR}_${REG}"
OUTFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== variant=$VAR regime=$REG ==="
$PYTHON scripts/analysis/repair_variants/harness.py \
    --regime $REG \
    --variant scripts/analysis/repair_variants/variant_${VAR}.py \
    --K 10 --seeds 1 42 \
    --out results/repair/var_${VAR}_${REG}/metrics.json
echo "=== exit $? ==="
