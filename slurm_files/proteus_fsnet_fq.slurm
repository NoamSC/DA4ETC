#!/bin/bash
#SBATCH --job-name=proteus_fsnet_fq
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-11
# Supplement to job 691671: one FINAL-QUARTER week (41-52) per task, so the FQ
# weeks land in parallel (~3-4h each) instead of being each shard's timed-out tail.
# Skip-existing in the script prevents any collision with the main shards.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
WEEKS=(41 42 43 44 45 46 47 48 49 50 51 52)
W=${WEEKS[$SLURM_ARRAY_TASK_ID]}
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_proteusfsnetfq_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_w${W}.out"
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp "$OUT" 2>/dev/null || true
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp "logs/${TS}_proteusfsnetfq_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_w${W}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"logs/${TS}_proteusfsnetfq_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_w${W}.err"
echo "Proteus FS-Net FQ supplement  week=${W}  node=$(hostname)"
$PYTHON scripts/baselines/proteus_fsnet_maintenance.py \
    --output_dir results/inference/proteus_fsnet_w16 \
    --data_sample_frac 0.1 --seed 42 --embed_seed 0 \
    --batch_size 256 --num_workers 4 --epochs 100 --gmm_threshold 0.6 \
    --weeks ${W} --num_shards 1 --shard 0 --device cuda:0
echo "Completed FQ week ${W}"
