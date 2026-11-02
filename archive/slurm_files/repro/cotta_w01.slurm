#!/bin/bash
#SBATCH --job-name=re_cotta01
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=8:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-52%12
#
# REPRO (new backbone: clip+mask norm) CoTTA inference, WEEK-1 source.
# Clone of run_inference_cotta.slurm with clipmask stats env, repro namespace, and
# per-week sharding (--num_jobs 53). Source model dir is the wk1 abl-cmsched run
# (train_week subdir WEEK-2022-01). Uses run_inference.py --method cotta (same
# CoTTA hyperparams as the wk16 repro job) for protocol parity across sources.
# Output: results/inference_repro/week_1_cotta/WEEK-2022-NN.npz
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

NUM_JOBS=53

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TAG="re_cotta01_${SLURM_ARRAY_TASK_ID}"
OUTFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz

echo "=== REPRO CoTTA wk1 inference shard ${SLURM_ARRAY_TASK_ID}/${NUM_JOBS} | clipmask | node=$(hostname) ==="
$PYTHON scripts/inference/run_inference.py \
    --method cotta \
    --experiment_dir 'exps/cesnet_mm_abl_cmsched' \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2' \
    --train_week 'WEEK-2022-01' \
    --output_dir 'results/inference_repro/week_1_cotta' \
    --batch_size 64 \
    --num_workers 2 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --embed_seed 0 \
    --device 'cuda:0' \
    --cotta_lr 1e-3 \
    --cotta_steps 1 \
    --rst_m 0.01 \
    --ap 0.9 \
    --n_aug 32 \
    --noise_std 0.02 \
    --num_jobs $NUM_JOBS \
    --job_id $SLURM_ARRAY_TASK_ID
STATUS=$?
echo "=== REPRO CoTTA wk1 shard ${SLURM_ARRAY_TASK_ID} exit ${STATUS} ==="
exit $STATUS
