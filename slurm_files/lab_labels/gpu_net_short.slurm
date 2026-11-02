#!/bin/bash
#SBATCH --job-name=ll_nshort
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=24:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-19
# Lab-labels Phase 3 / item 4 network heads (scripts/analysis/lab_labels_nettrain.py); each array task runs every --stride-th entry
# (task list: results/critics_repro/lab_labels/nettasks_short.json). Each run writes its own JSON; requeued/preempted tasks skip finished runs. fp32 training.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_nshort_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"; ERRFILE="${OUTFILE%.out}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
if [ -z "$CUDA_VISIBLE_DEVICES" ] && [ -n "$SLURM_JOB_GPUS" ]; then export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS; fi
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then echo "no GPU allocated to this job -> abort"; exit 4; fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
$PYTHON -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'allocated GPU free {f/1e9:.1f} / {t/1e9:.1f} GB', flush=True); assert f > 20e9, 'allocated GPU is not free -> abort'" || exit 3
$PYTHON scripts/analysis/lab_labels_nettrain.py --task_file results/critics_repro/lab_labels/nettasks_short.json --task "$SLURM_ARRAY_TASK_ID" --stride 20
