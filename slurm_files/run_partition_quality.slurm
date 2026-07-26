#!/bin/bash
#SBATCH --job-name=partition_quality
#SBATCH --output=logs/slurm-%A.out.tmp
#SBATCH --error=logs/slurm-%A.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

# PARTITION QUALITY: one-vs-all SVM (+ geometry) separability of the 180
# applications on the source week (W16), CE vs ArcFace embedder, on the SAME
# paired flow set (intersection of embedding_indices). CPU-only sklearn work
# => cpu-killable, NO gpu gres.
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
mkdir -p results/critics figs/critics

echo "=== partition quality SVM: CE vs ArcFace on W16 ==="
$PY scripts/analysis/partition_quality_svm.py \
    --out_json results/critics/partition_quality.json \
    --out_md   results/critics/partition_quality.md \
    --out_fig  figs/critics/fig_partition_quality.png

echo "=== DONE partition_quality ==="
