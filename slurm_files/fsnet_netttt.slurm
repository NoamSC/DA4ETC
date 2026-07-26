#!/bin/bash
#SBATCH --job-name=fsnet_netttt
#SBATCH --output=logs/fsnet_netttt-%A_%a.out
#SBATCH --error=logs/fsnet_netttt-%A_%a.err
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
# Self-training / NetTTT baseline ON THE FS-NET BACKBONE.
# Confidence-thresholded self-training (chen2025drift silver samples) on the
# frozen FS-Net week-16 source model (exps/cesnet_fsnet_src16/week_16), evaluated
# episodically on weeks 17..52. FS-Net loads via load_model_from_checkpoint's
# fsnet_etc branch; CE uses out['class_preds']. GPU -> killable + gres.
# Weeks sharded across the array via --num_jobs/--job_id (skip-existing resume,
# atomic npz writes -> safe under --requeue).
#
# Optional env: EXTRA_ARGS (e.g. "--weeks 20" for a single-week sanity run).
NUM_JOBS=${NUM_JOBS:-4}
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

echo "=== fsnet_netttt shard ${SLURM_ARRAY_TASK_ID}/${NUM_JOBS} EXTRA_ARGS='${EXTRA_ARGS:-}' ==="
$PYTHON scripts/baselines/netttt_selftrain.py \
    --experiment_dir exps/cesnet_fsnet_src16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_week week_16 \
    --output_dir results/inference/fsnet_netttt_st_w16 \
    --batch_size 64 \
    --num_workers 0 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --device cuda:0 \
    --num_jobs $NUM_JOBS \
    --job_id $SLURM_ARRAY_TASK_ID \
    ${EXTRA_ARGS:-}
echo "=== exit $? ==="
