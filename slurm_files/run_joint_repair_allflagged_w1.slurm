#!/bin/bash
#SBATCH --job-name=joint_repair_allflagged_w1
#SBATCH --output=logs/slurm-%A.out.tmp
#SBATCH --error=logs/slurm-%A.err.tmp
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

# WEEK-1 SOURCE variant of the ALL-FLAGGED joint few-shot repair -> GLOBAL
# macro-F1 over the forward year. Mirrors run_joint_repair_allflagged.slurm but
# drives the Week-1 reference via env vars (frozen Week-1 source, weeks 2..52,
# 10% embeddings from week_1_vanilla_bs64). Monitor panel figs/isolation (ref
# week 1), operating point THR=0.3536258632788629. K=50, 5 seeds. Pure numpy,
# no GPU. Outputs -> results/repair/joint_repair_allflagged_w1_v01/metrics.json
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
mkdir -p results/repair/joint_repair_allflagged_w1_v01

echo "=== ALL-FLAGGED joint repair, forward year (Week-1 source, multimodal) ==="
env \
  REPAIR_INF_DIR=/home/anatbr/students/noamshakedc/da4etc/results/inference_auditfix/week_1_vanilla_bs64 \
  REPAIR_SOURCE_WEEK=1 \
  JR_PANEL=/home/anatbr/students/noamshakedc/da4etc/figs/isolation/isolation_scores_cache.npz \
  JR_THR=0.3536258632788629 \
  JR_REF_WEEK=1 \
  JR_OUT_RES=/home/anatbr/students/noamshakedc/da4etc/results/repair/joint_repair_allflagged_w1_v01 \
  $PY scripts/analysis/joint_repair_allflagged.py

echo "=== DONE joint_repair_allflagged_w1 ==="
