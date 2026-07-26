#!/bin/bash
#SBATCH --job-name=ftm_sw2
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16
#SBATCH --array=0-7%2
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TASKS=/home/anatbr/students/noamshakedc/env/claude/config/jobs/8618d41f/tmp/ftm_tasks.tsv
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_ftmsw2_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$TASKS")
TAG=$(echo "$LINE" | cut -f1); W=$(echo "$LINE" | cut -f2); FLAGS=$(echo "$LINE" | cut -f3-)
echo "=== sw2 task $SLURM_ARRAY_TASK_ID  tag=$TAG  week=$W  flags=[$FLAGS] ==="
$PY scripts/critics/finetune_methods.py $FLAGS --weeks $W --device cuda:0
echo "=== exit $? ==="
