#!/bin/bash
#SBATCH --job-name=bank_mgmt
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
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_bankmgmt_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
# one BLAS thread/worker; joblib parallelizes across weeks (n_jobs=16)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
echo "=== bank_management_repair (all arms) ==="
# shared bank built once; JSON is written incrementally so a timeout keeps
# finished arms. Order: cheap LR arms first, then Maha arms.
$PY scripts/analysis/bank_management_repair.py \
    --arm flat,medic_lr_accumulate,targeted_refresh_lr,windowed_lr,medic_maha_accumulate,windowed_maha,rolling5_maha \
    --n_jobs 16
echo "=== exit $? ==="
