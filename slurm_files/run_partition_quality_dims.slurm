#!/bin/bash
#SBATCH --job-name=partition_dims
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-2

# PARTITION QUALITY at three embedding dims: does 600-d over-parameterize the
# space for 180 applications and artificially smear separability?
#   task 0 -> full 600-d   task 1 -> PCA-64   task 2 -> PCA-32
# One-vs-all SVM (+ geometry) separability, CE vs ArcFace, SAME paired flow set.
# CPU-only sklearn => cpu-killable, NO gpu gres.
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
mkdir -p results/critics figs/critics

DIMS=(0 64 32)
D=${DIMS[$SLURM_ARRAY_TASK_ID]}
if [ "$D" = "0" ]; then TAG=600; else TAG=$D; fi

echo "=== partition quality SVM: CE vs ArcFace on W16, dim=$TAG (pca_dim=$D) ==="
$PY scripts/analysis/partition_quality_svm.py \
    --pca_dim $D \
    --out_json results/critics/partition_quality_d${TAG}.json \
    --out_md   results/critics/partition_quality_d${TAG}.md \
    --out_fig  figs/critics/fig_partition_quality_d${TAG}.png

echo "=== DONE partition_quality dim=$TAG ==="
