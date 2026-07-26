#!/bin/bash
#SBATCH --job-name=e5_noise
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=14
#SBATCH --array=0-29%10
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs results/critics/e5_label_noise
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_e5noise_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 30 runs: frac {0.1,0.2,0.3} x mode {uniform,confusion} x seed {0..4}
ID=$SLURM_ARRAY_TASK_ID
FRACS=(0.1 0.2 0.3)
MODES=(uniform confusion)
FRAC=${FRACS[$((ID/10))]}
MODE=${MODES[$(((ID%10)/5))]}
SEED=$((ID%5))
SUF="_noise-${MODE}-f${FRAC}-s${SEED}"
echo "=== E5 noise run id=$ID frac=$FRAC mode=$MODE seed=$SEED ==="

export REPAIR_INF_DIR="$PWD/results/inference_auditfix/week_16_vanilla_bs64"
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs/isolation_w16/isolation_scores_cache.npz"
export JR_THR=0.21595234348064105
export MEDIC_EST_CACHE="$PWD/figs/isolation_w16/estimator_variants_cache.npz"
$PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 --n_jobs 14 \
  --medic_only --noise_frac "$FRAC" --noise_mode "$MODE" --noise_seed "$SEED" \
  --out_dir results/critics/e5_label_noise --out_suffix "$SUF"
echo "=== exit $? ==="
