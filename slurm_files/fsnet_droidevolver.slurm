#!/bin/bash
#SBATCH --job-name=fsnet_de_pp
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=36:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#
# DroidEvolver++ baseline ON THE FS-NET BACKBONE.
# Post-hoc, pure numpy/sklearn on the frozen FS-Net source-16 embeddings
# (results/inference/fsnet_source16, 256-d). CPU-only -> cpu-killable, NO gres.
# Weeks 17..52 streamed in order, source week 16. Checkpoint/skip-existing +
# atomic week-boundary writes -> safe under --requeue.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_fsnet_droidevolver_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "=== DroidEvolver++ (FS-Net), weeks 17..52, source week 16 ==="
$PY scripts/baselines/droidevolver_pp_fsnet.py \
    --output_dir results/inference/fsnet_droidevolver_w16
echo "=== exit $? ==="
