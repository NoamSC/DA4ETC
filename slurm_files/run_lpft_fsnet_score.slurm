#!/bin/bash
#SBATCH --job-name=lpft_fsnet_score
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=02:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

# Score LP-FT FS-Net vs the FS-Net MEDIC anchors (all-180 macro-F1, P2, FQ 41..52)
# + stable-subset (never-flagged) forgetting. CPU-only analysis (numpy/sklearn),
# so cpu-killable (NO gpu). Writes results/critics/ft_lpft_fsnet.json.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_lpft_fsnet_score_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_lpft_fsnet_score_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8

echo "[slurm] scoring LP-FT FS-Net (job $SLURM_JOB_ID)"
$PYTHON scripts/critics/lpft_fsnet_score.py --weeks 41-52 \
    --out results/critics/ft_lpft_fsnet.json
echo "[slurm] done exit=$?"
