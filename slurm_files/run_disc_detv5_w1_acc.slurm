#!/bin/bash
#SBATCH --job-name=detv5w1_acc
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_discdetv5w1acc_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true; mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "=== w1 detv5w1 (adj_tv add-on) head K10 paid ==="
env JR_PANEL=$(pwd)/figs/isolation/isolation_scores_cache.npz JR_THR=0.3536258632788629 JR_REF_WEEK=1 REPAIR_INF_DIR=$(pwd)/results/inference_auditfix/week_1_vanilla_bs64 REPAIR_SOURCE_WEEK=1 $PY scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid --fast --shots current --holdout --K 10 --head_cap 150 \
    --flags results/detection_round2/flags_v5_week1.npz \
    --out results/repair/joint_repair_disc_head_paid_K10_detv5w1_week1_accrun_v01/metrics.json
echo "=== exit $? ==="
