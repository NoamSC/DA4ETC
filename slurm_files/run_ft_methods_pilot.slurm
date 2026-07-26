#!/bin/bash
#SBATCH --job-name=ftm_pilot
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-3
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_ftmpilot_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
W=41
case $SLURM_ARRAY_TASK_ID in
  0) echo "=== PILOT lpft w$W ===";     $PY scripts/critics/finetune_methods.py --method lpft --weeks $W --device cuda:0 ;;
  1) echo "=== PILOT ewc l1000 w$W ==="; $PY scripts/critics/finetune_methods.py --method ewc --ewc_lambda 1000 --weeks $W --device cuda:0 ;;
  2) echo "=== PILOT lora r8 w$W ===";   $PY scripts/critics/finetune_methods.py --method lora --lora_rank 8 --weeks $W --device cuda:0 ;;
  3) echo "=== PILOT surgical w$W ===";  $PY scripts/critics/finetune_methods.py --method surgical --weeks $W --device cuda:0 ;;
esac
echo "=== exit $? ==="
