#!/bin/bash
#SBATCH --job-name=ll_p8
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-1
# Phase 2b P8 (user OK 2026-11-01): prototype + open-set repair (NCM head, K=2) under lab sessions with LABEL-FREE flags
# (lf_rlls = label-free detector tau 0.0094; lf_osr = max-logit residual, threshold fixed on weeks 17-20). CPU only (NCM).
# Out: results/critics_repro/lab_labels/points_dense/*_fllf_{rlls,osr}_s{0,1,2}.json
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_p8_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"; ERRFILE="${OUTFILE%.out}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
export CUDA_VISIBLE_DEVICES=
$PYTHON scripts/analysis/lab_labels_grid.py --run_subset p8 --backend sklearn --pool dense \
    --shard "$SLURM_ARRAY_TASK_ID" --nshards 2 --n_jobs 1
