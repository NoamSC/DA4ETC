#!/bin/bash
#SBATCH --job-name=detv5_verify
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#
# VERIFICATION: does the published CESNET v5 result depend on the --fast warm-start
# (30-iter cap)? Same config as run_disc_detv5.slurm but WITHOUT --fast (fresh
# max_iter=200 fit each week). Compare delta_vs_frozen_softmax to published
# +0.086 (W16) / +0.208 (W1). Separate _VERIFY_nofast output path -- never
# overwrites the published metrics.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_detv5verify_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true; mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

echo "=== W16 detv5 head K10 paid, NO --fast (fresh fit each week) ==="
$PY scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid --shots current --holdout --K 10 --head_cap 150 \
    --flags results/detection_round2/flags_v5_week16.npz \
    --out results/repair/joint_repair_disc_head_paid_K10_detv5_week16_VERIFY_nofast/metrics.json

echo "=== W1 detv5 head K10 paid, NO --fast (fresh fit each week) ==="
$PY scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid --shots current --holdout --K 10 --head_cap 150 \
    --flags results/detection_round2/flags_v5_week1.npz \
    --out results/repair/joint_repair_disc_head_paid_K10_detv5_week1_VERIFY_nofast/metrics.json
echo "=== done ==="
