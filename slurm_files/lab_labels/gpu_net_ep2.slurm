#!/bin/bash
#SBATCH --job-name=ll_nep2
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=24:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --constraint="l40s|a6000|a5000|geforce_rtx_3090"
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-22
# Phase 3 longer schedules (user 2026-10-28): full fine-tune at 16 epochs (7 cells <= ~100k labels/wk x 3 seeds) + scratch at 60 epochs
# near the ft/scratch crossover (K25 S4, K100 S1, K100 S4; seed 0). One run per task; per-week resume on requeue/TIMEOUT. >=24 GB GPUs.
# Lab-labels Phase 3 / item 4 network heads (scripts/analysis/lab_labels_nettrain.py), one run per array task
# (task list: results/critics_repro/lab_labels/nettasks_ep2.json). Each run writes its own JSON; requeued/preempted tasks skip finished runs. fp32 training.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_nep2_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"; ERRFILE="${OUTFILE%.out}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
if [ -z "$CUDA_VISIBLE_DEVICES" ] && [ -n "$SLURM_JOB_GPUS" ]; then export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS; fi
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then echo "no GPU allocated to this job -> abort"; exit 4; fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
$PYTHON -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'allocated GPU free {f/1e9:.1f} / {t/1e9:.1f} GB', flush=True); assert f > 20e9, 'allocated GPU is not free -> abort'" || exit 3
$PYTHON scripts/analysis/lab_labels_nettrain.py --task_file results/critics_repro/lab_labels/nettasks_ep2.json --task "$SLURM_ARRAY_TASK_ID" --stride 23 --epoch_mult 2
