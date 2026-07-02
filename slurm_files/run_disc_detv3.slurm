#!/bin/bash
#SBATCH --job-name=disc_detv3
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-1
# Full repair stack with detector-v3 flags (v2 + swap-gated shape rule),
# both regimes.  v3 flags built by scripts/analysis/build_flags_v3.py.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_discdetv3_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
W1ENV="JR_PANEL=$(pwd)/figs/isolation/isolation_scores_cache.npz JR_THR=0.3536258632788629 JR_REF_WEEK=1 REPAIR_INF_DIR=$(pwd)/results/inference_auditfix/week_1_vanilla_bs64 REPAIR_SOURCE_WEEK=1"
F16=results/detection_gap/flags_v3_week16.npz
F1=results/detection_gap/flags_v3_week1.npz
case $SLURM_ARRAY_TASK_ID in
  0) echo "=== w16 detv3 head K10 ==="; $PY scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid --fast --flags $F16 --shots current --holdout --K 10 --head_cap 150 --out results/repair/joint_repair_disc_head_paid_K10_detv3_week16_v01/metrics.json ;;
  1) echo "=== w1 detv3 head K10 ===";  env $W1ENV $PY scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid --fast --flags $F1 --shots current --holdout --K 10 --head_cap 150 --out results/repair/joint_repair_disc_head_paid_K10_detv3_week1_v01/metrics.json ;;
esac
echo "=== exit $? ==="
