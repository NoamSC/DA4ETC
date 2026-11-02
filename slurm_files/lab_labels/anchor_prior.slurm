#!/bin/bash
#SBATCH --job-name=ll_anchpr
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --array=41-52
# TLS weekly-retrain anchor under the frozen source-prior correction (user 2026-11-01; same rule as agent 2's QUIC anchor).
# CPU only: re-runs the corrected anchor's inference (no softmax was stored) and scores raw / re-weighted / uniform-source.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_anchpr_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"; ERRFILE="${OUTFILE%.out}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export CUDA_VISIBLE_DEVICES=
$PYTHON scripts/analysis/lab_labels_anchor_prior.py --week "$SLURM_ARRAY_TASK_ID"
