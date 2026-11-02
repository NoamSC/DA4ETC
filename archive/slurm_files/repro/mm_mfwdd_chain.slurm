#!/bin/bash
#SBATCH --job-name=mm_mfwdd_chain
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-7
# REAL held-forward MULTIMODAL MFWDD full-retrain chain (tab:maint Row 2).
# Fires [17,19,24,27,29]. Produces the FORWARD (held) inference pairs only;
# the fire-week diagonal already exists. 8 shards over ~31 pairs.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_mmmfwddchain_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp "$OUT" 2>/dev/null || true
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp "logs/${TS}_mmmfwddchain_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"logs/${TS}_mmmfwddchain_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
echo "MM MFWDD chain shard ${SLURM_ARRAY_TASK_ID}/8  node=$(hostname)"
$PY scripts/inference/run_mm_mfwdd_chain.py \
    --num-shards 8 --shard-id ${SLURM_ARRAY_TASK_ID} \
    --device cuda:0 --batch_size 64
echo "done shard ${SLURM_ARRAY_TASK_ID}"
