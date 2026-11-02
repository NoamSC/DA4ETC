#!/bin/bash
#SBATCH --job-name=ll_gitem4
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=23:00:00
#SBATCH --partition=gpu-h100-killable
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-1
# Lab-labels item 4 (embedding-based arms): all-apps pred-class / random-week vs lab sessions; prototype + open-set NCM (a) uniform vs (b) sessions; dense pool, GPU head
# GPU head = scipy L-BFGS-B (sklearn 1.3.2 call) + torch fp64 loss/grad (lab_labels_gpu_head.py); fp64 needs a datacenter GPU.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_gitem4_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"; ERRFILE="${OUTFILE%.out}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
# These nodes do not cgroup-isolate GPUs (nvidia-smi lists all 8): use ONLY the allocated device.
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset} SLURM_STEP_GPUS=${SLURM_STEP_GPUS:-unset} GPU_DEVICE_ORDINAL=${GPU_DEVICE_ORDINAL:-unset}"
if [ -z "$CUDA_VISIBLE_DEVICES" ] && [ -n "$SLURM_JOB_GPUS" ]; then export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS; fi
# No GPU allocated by SLURM (e.g. a job moved with scontrol): never fall back to device 0 of a shared node.
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then echo "no GPU allocated to this job -> abort"; exit 4; fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
$PYTHON -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'allocated GPU free {f/1e9:.1f} / {t/1e9:.1f} GB', flush=True); assert f > 40e9, 'allocated GPU is not free -> abort before fitting'" || exit 3
$PYTHON scripts/analysis/lab_labels_grid.py --run_subset item4 --backend gpu --pool dense \
    --shard "$SLURM_ARRAY_TASK_ID" --nshards 2 --n_jobs 1
