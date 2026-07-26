#!/bin/bash
#SBATCH --job-name=baseline_netttt
#SBATCH --output=logs/netttt-%A_%a.out
#SBATCH --error=logs/netttt-%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-3
#
# Confidence-thresholded self-training baseline (chen2025drift silver samples,
# NetTTT-family label-free adaptation) on the frozen week-16 source model,
# evaluated episodically on weeks 17..52.
# Weeks are sharded across the array via --num_jobs/--job_id (skip-existing
# resume, atomic npz writes -> safe under --requeue).
#
# Optional env: EXTRA_ARGS (e.g. "--weeks 20" for the single-week sanity run).
NUM_JOBS=${NUM_JOBS:-4}
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

export CESNET_NORM_STATS=normalization_stats_clipmask.npz
echo "=== baseline_netttt shard ${SLURM_ARRAY_TASK_ID}/${NUM_JOBS} EXTRA_ARGS='${EXTRA_ARGS:-}' ==="
$PYTHON scripts/baselines/netttt_selftrain.py \
    --experiment_dir exps/cesnet_mm_repro_w16_nw2 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_week WEEK-2022-16 \
    --output_dir results/inference_repro/baseline_netttt_st_w16 \
    --batch_size 64 \
    --num_workers 0 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --device cuda:0 \
    --num_jobs $NUM_JOBS \
    --job_id $SLURM_ARRAY_TASK_ID \
    ${EXTRA_ARGS:-}
echo "=== exit $? ==="
