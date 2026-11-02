#!/bin/bash
#SBATCH --job-name=ll_gE1
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=gpu-h100-killable
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-0
# Lab-labels: E1 default point (6 arms x 5 seeds) on the GPU head, standard pool -> points_gpu/
# GPU head = scipy L-BFGS-B (sklearn 1.3.2 call) + torch fp64 loss/grad (lab_labels_gpu_head.py); fp64 needs a datacenter GPU.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_gE1_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"; ERRFILE="${OUTFILE%.out}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PYTHON scripts/analysis/lab_labels_grid.py --run_subset default --backend gpu --pool standard \
    --shard "$SLURM_ARRAY_TASK_ID" --nshards 1 --n_jobs 1
