#!/bin/bash
#SBATCH --job-name=proteus_gap
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-8

# Gap-fill for Proteus job 687400: the 9 weeks that shards 0 and 5 never produced
# (they crashed on a size-1 BatchNorm batch, since fixed with drop_last=is_train).
# One week per array task -> all 9 run in parallel. Skips existing NPZs.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

MISSING=(17 23 29 35 40 41 46 47 52)
W=${MISSING[$SLURM_ARRAY_TASK_ID]}

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_proteusgap_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_w${W}.out"
ERRFILE="logs/${TIMESTAMP}_proteusgap_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_w${W}.err"
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp "$OUTFILE" 2>/dev/null || true
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "Proteus gap-fill  week=${W}  node=$(hostname)"
$PYTHON scripts/baselines/proteus_cesnet_maintenance.py \
    --experiment_dir exps/cesnet_multimodal_each_week_train_v01 \
    --train_week week_16 \
    --source_week_dir WEEK-2022-16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/proteus_w16 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --embed_seed 0 \
    --batch_size 256 \
    --num_workers 4 \
    --epochs 100 \
    --gmm_threshold 0.6 \
    --week_start ${W} \
    --week_end ${W} \
    --num_shards 1 \
    --shard 0 \
    --device cuda:0
echo "Completed Proteus gap-fill week ${W}"
