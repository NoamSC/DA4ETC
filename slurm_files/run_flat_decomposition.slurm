#!/bin/bash
#SBATCH --job-name=flatdecomp
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_flatdecomp_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
echo "=== flat_decomposition (H5 subset split / H6 flagged-only / H7 +unflagged sweep / H8 poaching) full weeks 17-52 ==="
$PY scripts/analysis/flat_decomposition.py --n_jobs 16
echo "=== exit $? ==="
