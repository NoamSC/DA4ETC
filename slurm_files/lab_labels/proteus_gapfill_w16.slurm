#!/bin/bash
#SBATCH --job-name=ll_proteus
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=24:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-12
#SBATCH --requeue
#SBATCH --exclude=n-301,n-303

# Phase 2b P3 (user OK 2026-11-01): fill the 13 new-backbone weeks the repro run never produced (shards 0-1 were
# cancelled, week 52 missing). One week per task (reset-per-week, so weeks are independent); unchanged recipe.
# Proteus (deng2026proteus) "Continuous unsup. fine-tuning" row of tab:maint, on the
# NEW clip+mask backbone (NOT the old exps/cesnet_multimodal_each_week_train_v01).
# Reset-per-week from the new wk16 source, target weeks 17..52, 6 shards.
# Output: results/inference_repro/proteus_w16/WEEK-2022-NN.npz (skips existing).
# NOTE: heaviest job (100 epochs x 36 weeks) — may not finish in one overnight window;
# skip-existing makes it resumable and partial weeks still give an indicative row.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/inference_repro/proteus_w16
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_ll_proteus_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_ll_proteus_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp "$OUTFILE" 2>/dev/null || true
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
WEEKS=(17 18 23 24 29 30 35 36 41 42 47 48 52)
W=${WEEKS[$SLURM_ARRAY_TASK_ID]}
echo "Proteus REPRO (new backbone) week=${W} | node=$(hostname) | stats=$CESNET_NORM_STATS"
$PYTHON scripts/baselines/proteus_cesnet_maintenance.py \
    --experiment_dir exps/cesnet_mm_repro_w16_nw2 \
    --train_week WEEK-2022-16 \
    --source_week_dir WEEK-2022-16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference_repro/proteus_w16 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --embed_seed 0 \
    --batch_size 256 \
    --num_workers 4 \
    --epochs 100 \
    --gmm_threshold 0.6 \
    --weeks ${W} \
    --device cuda:0
echo "Completed Proteus REPRO shard ${SLURM_ARRAY_TASK_ID}"
