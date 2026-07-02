#!/bin/bash
#SBATCH --job-name=disc_fair
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=03:30:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-5
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
ARGS=(
  "--clf lr --feat raw --clusters 3 --holdout --shots stale   --K 50"
  "--clf lr --feat raw --clusters 3 --holdout --shots current --K 50"
  "--clf lr --feat raw --clusters 3 --holdout --shots current --K 50 --promote_thr 0.8"
  "--clf lr --feat raw --clusters 3 --holdout --shots stale   --K 300"
  "--clf lr --feat raw --clusters 3 --holdout --shots current --K 300"
  "--clf lr --feat raw --clusters 3 --holdout --shots current --K 300 --promote_thr 0.8"
)
A=${ARGS[$SLURM_ARRAY_TASK_ID]}
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_discfair_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "=== $A ==="; $PY scripts/analysis/joint_repair_discriminative.py $A; echo "=== exit $? ==="
