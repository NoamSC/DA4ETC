#!/bin/bash
#SBATCH --job-name=ll_next
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=24:00:00
#SBATCH --partition=gpu-h100-killable
#SBATCH --gres=gpu:h100:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --array=0
# Lab-labels undertraining check (user 2026-10-24): one network run with --epoch_mult (env METHOD, POINT, MULT); per-week resume on requeue
# results -> points_net/<method>_ep<N>__<point>.json
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_next_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"; ERRFILE="${OUTFILE%.out}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
if [ -z "$CUDA_VISIBLE_DEVICES" ] && [ -n "$SLURM_JOB_GPUS" ]; then export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS; fi
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then echo "no GPU allocated to this job -> abort"; exit 4; fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
$PYTHON -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'allocated GPU free {f/1e9:.1f} / {t/1e9:.1f} GB', flush=True); assert f > 20e9, 'allocated GPU is not free -> abort'" || exit 3
$PYTHON scripts/analysis/lab_labels_nettrain.py --method "$METHOD" --point "$POINT" --epoch_mult "$MULT"
