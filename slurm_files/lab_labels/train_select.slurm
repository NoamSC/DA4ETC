#!/bin/bash
#SBATCH --job-name=ll_tsel
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-25
# Lab-labels item 4: lab-style session selection inside train.parquet (weekly-retrain / MFWDD lab rows), CPU only.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_tsel_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"; ERRFILE="${OUTFILE%.out}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
read W K < <($PYTHON -c "import json;t=json.load(open('results/critics_repro/lab_labels/train_select_tasks.json'))[$SLURM_ARRAY_TASK_ID];print(t[0],t[1])")
$PYTHON scripts/data_prep/lab_labels_train_select.py --week "$W" --K "$K"
