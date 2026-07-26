#!/bin/bash
#SBATCH --job-name=cnn_cotta
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-15
#
# CoTTA for the CNN (flowpic) backbone of the maintenance-strategies figure.
# Same protocol/hyperparameters as the multimodal auditfix bs256 runs
# (cotta_lr 1e-3, 1 step, rst_m 0.01, ap 0.9, n_aug 32, noise 0.02, per-week
# reset, data_sample_frac 0.1, seed 42). 16 array tasks = 2 sources x 8 week
# shards (flowpic forward passes are slower than multimodal, hence 8 shards).
# Array task i: source = WEEKS[i/8], shard = i%8.
# Output: results/inference/cesnet-tls-year22/cnn/cotta_bs256_train_week_{01,16}/

NUM_JOBS=8
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

SRC_WEEKS=(01 16)
SRC=${SRC_WEEKS[$((SLURM_ARRAY_TASK_ID / NUM_JOBS))]}
SHARD=$((SLURM_ARRAY_TASK_ID % NUM_JOBS))

OUTDIR="results/inference/cesnet-tls-year22/cnn/cotta_bs256_train_week_${SRC}"

TAG="cnn_cotta_w${SRC}_shard${SHARD}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== CNN CoTTA source WEEK-2022-${SRC} shard ${SHARD}/${NUM_JOBS} -> ${OUTDIR} ==="
$PYTHON scripts/inference/run_inference.py \
    --method cotta \
    --experiment_dir exps/cesnet_cnn \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --train_week "WEEK-2022-${SRC}" \
    --output_dir "$OUTDIR" \
    --batch_size 256 \
    --num_workers 0 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --embed_seed 0 \
    --device 'cuda:0' \
    --cotta_lr 1e-3 \
    --cotta_steps 1 \
    --num_jobs $NUM_JOBS \
    --job_id $SHARD
echo "=== exit $? : ${OUTDIR} ==="
