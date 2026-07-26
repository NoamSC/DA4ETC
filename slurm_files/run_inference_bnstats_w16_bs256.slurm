#!/bin/bash
#SBATCH --job-name=bnstats_w16_bs256
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-3

# AdaBN (BN test-batch statistics, NO gradient updates) for the CESNET-TLS-Year22
# WEEK-16 source model across all 53 weeks, at BATCH 256 to match the P2 maintenance
# protocol (CoTTA is week_16_cotta_bs256, TENT is week_16_tent_bs256). Same seed/frac
# as those runs -> directly comparable, and scorable under P2 to add an AdaBN row to
# the merged maintenance table. 53 weeks split across 4 array tasks via --num_jobs/--job_id.

NUM_JOBS=4
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

EXPNAME="bnstats_w16_bs256_${SLURM_ARRAY_TASK_ID}of${NUM_JOBS}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_ARRAY_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_ARRAY_JOB_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export CESNET_NORM_STATS=normalization_stats_clipmask.npz

$PYTHON scripts/inference/run_inference.py \
    --method bnstats \
    --experiment_dir 'exps/cesnet_mm_repro_w16_nw2' \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2' \
    --train_week 'WEEK-2022-16' \
    --output_dir 'results/inference_repro/week_16_bnstats' \
    --batch_size 256 \
    --num_workers 0 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --embed_seed 0 \
    --device 'cuda:0' \
    --num_jobs $NUM_JOBS \
    --job_id $SLURM_ARRAY_TASK_ID

echo "Completed AdaBN (bnstats) w16 bs256 inference (task ${SLURM_ARRAY_TASK_ID}/${NUM_JOBS})"
