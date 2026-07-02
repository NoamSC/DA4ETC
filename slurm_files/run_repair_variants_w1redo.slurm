#!/bin/bash
#SBATCH --job-name=repvar_w1
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-4
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
VARIANTS=(mahalanobis logreg logreg_confuser multiproto transductive)
VAR=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
TS=$(date +%Y%m%d_%H%M%S); TAG="repvar_${VAR}_week1"
OUTFILE="logs/${TS}_${TAG}_${SLURM_ARRAY_JOB_ID}.out"; ERRFILE="logs/${TS}_${TAG}_${SLURM_ARRAY_JOB_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null||true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
echo "=== $VAR week1 ==="
$PYTHON scripts/analysis/repair_variants/harness.py --regime week1 \
  --variant scripts/analysis/repair_variants/variant_${VAR}.py --K 10 --seeds 1 42 \
  --out results/repair/var_${VAR}_week1/metrics.json
echo "=== exit $? ==="
