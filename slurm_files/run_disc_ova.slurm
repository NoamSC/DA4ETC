#!/bin/bash
#SBATCH --job-name=disc_ova
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=03:30:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-4
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
# tasks 0-3 week16; task 4 = week1 winner (env-set)
ARGS=(
  "--clf lr --feat raw --clusters 3 --shots current --neg allprior --holdout --K 50 --promote_thr 0.9"
  "--clf lr --feat raw --clusters 3 --shots current --neg allprior --holdout --K 50 --promote_thr 0.95"
  "--clf lr --feat raw --clusters 3 --shots current --neg allprior --holdout --K 150 --promote_thr 0.9"
  "--clf lr --feat raw --clusters 3 --shots current --neg allprior --holdout --K 50 --gate_thr 0.5 --gate_scope confuser"
)
TS=$(date +%Y%m%d_%H%M%S)
if [ "$SLURM_ARRAY_TASK_ID" -eq 4 ]; then
  OUT="logs/${TS}_discova_w1_${SLURM_ARRAY_JOB_ID}.out"
  mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_4.out.tmp" "$OUT" 2>/dev/null||true; mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_4.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
  exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
  echo "=== WEEK-1 winner: current + allprior + gate ==="
  env JR_PANEL=$(pwd)/figs/isolation/isolation_scores_cache.npz JR_THR=0.3536258632788629 JR_REF_WEEK=1 \
      REPAIR_INF_DIR=$(pwd)/results/inference_auditfix/week_1_vanilla_bs64 REPAIR_SOURCE_WEEK=1 \
      $PY scripts/analysis/joint_repair_discriminative.py --clf lr --feat raw --clusters 3 \
      --shots current --neg allprior --holdout --K 50 \
      --out results/repair/joint_repair_disc_lr_raw_c3_g0.5_allprior_K50_cur_ho_week1_v01/metrics.json
else
  A=${ARGS[$SLURM_ARRAY_TASK_ID]}
  OUT="logs/${TS}_discova_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out"
  mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true; mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
  exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
  echo "=== $A ==="; $PY scripts/analysis/joint_repair_discriminative.py $A
fi
echo "=== exit $? ==="
