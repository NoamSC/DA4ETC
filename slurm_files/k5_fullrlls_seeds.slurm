#!/bin/bash
#SBATCH --job-name=k5_seeds
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=05:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16
#SBATCH --array=0-4
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs results/critics_k5
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
SEEDS=(1 2 3 4 42); S=${SEEDS[$SLURM_ARRAY_TASK_ID]}
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_k5_seed${S}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
echo "=== k5 fullrlls seed=$S ==="
EXTRA=""
if [ "$S" = "42" ]; then EXTRA="--dump_preds --preds_out results/critics_k5/table5_preds_w16_seed42.npz"; fi
$PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 --K 5 --seed $S \
    --out_dir results/critics_k5 --out_suffix _seed${S} $EXTRA
echo "=== exit $? ==="
