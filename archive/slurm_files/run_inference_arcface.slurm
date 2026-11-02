#!/bin/bash
#SBATCH --job-name=infer_arcface
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=08:00:00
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
# FROZEN-source forward inference for the ArcFace multimodal backbone (week-16 source).
# Canonical parity with results/inference_auditfix/week_16_vanilla_bs64/: same seeded
# deterministic loader (data_sample_frac=0.1, seed=42, embed_seed=0, bs64, _v2 dataset,
# shared normalization_stats.npz), so per-week true_labels / embedding_indices line up
# across backbones. The cosine head is read via --arcface: pred=argmax(cosine),
# softmax=softmax(s*cosine) with s=ARCFACE_S=30.0, embeddings=penultimate features,
# raw cosines saved under 'cosine_logits'. Only forward weeks (index >= 16) are written.
# Uses the FROZEN snapshot best_model_SNAPSHOT.pth (best_model.pth is being rewritten
# by a still-running training job).
NUM_JOBS=4
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

METHOD=vanilla
TRAIN_WEEK=week_16
BATCH=64
EXP_DIR=exps/cesnet_multimodal_arcface_w16_v01
DATA_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2
OUTDIR="results/inference_auditfix/week_16_arcface_bs64"

TAG="arcface_${TRAIN_WEEK}_bs${BATCH}_${SLURM_ARRAY_TASK_ID}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${TAG}_${SLURM_ARRAY_JOB_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== arcface vanilla ${TRAIN_WEEK} bs${BATCH} shard ${SLURM_ARRAY_TASK_ID}/${NUM_JOBS} -> ${OUTDIR} ==="
$PYTHON scripts/inference/run_inference.py \
    --method "$METHOD" \
    --arcface \
    --arcface_s 30.0 \
    --checkpoint_name best_model_SNAPSHOT.pth \
    --experiment_dir "$EXP_DIR" \
    --dataset_root "$DATA_ROOT" \
    --train_week "$TRAIN_WEEK" \
    --output_dir "$OUTDIR" \
    --batch_size "$BATCH" \
    --num_workers 0 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --embed_seed 0 \
    --min_week_index 16 \
    --device 'cuda:0' \
    --num_jobs $NUM_JOBS \
    --job_id $SLURM_ARRAY_TASK_ID
echo "=== exit $? : ${OUTDIR} ==="
