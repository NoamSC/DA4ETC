#!/bin/bash
#SBATCH --job-name=ema_bank
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=10:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs results/critics figs/critics
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_ema_bank_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
NJ=16

# ema_maha sweeps H in {2,4,8} on BOTH CE and ArcFace; ema_lr on CE. All three write
# incrementally into the SAME results/critics/ema_bank_repair.json (each config keyed
# {arm}_H{H}_{embedder}); the LAST call also (re)builds the merged md + figure.
echo "=== ema_maha CE H=2,4,8 ==="
$PY scripts/analysis/ema_bank_repair.py --arm ema_maha --embedder ce \
    --half_life 2,4,8 --n_jobs $NJ --no_fig
echo "=== ema_maha ArcFace H=2,4,8 ==="
$PY scripts/analysis/ema_bank_repair.py --arm ema_maha --embedder arcface \
    --half_life 2,4,8 --n_jobs $NJ --no_fig
echo "=== ema_lr CE H=2,4,8 (also builds md+fig) ==="
$PY scripts/analysis/ema_bank_repair.py --arm ema_lr --embedder ce \
    --half_life 2,4,8 --n_jobs $NJ
echo "=== exit $? ==="
