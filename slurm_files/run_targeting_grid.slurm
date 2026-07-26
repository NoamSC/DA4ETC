#!/bin/bash
#SBATCH --job-name=targeting_grid
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-11
# Real full-year targeted-repair grid to rule out that "flat beats targeted"
# is a hyperparameter artifact. globalF1 in the log == canonical all-180 P2
# (verified: ksweep K10 logged 0.7005 = canonical recompute). Flat = 0.728.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
# tag:flagfile-suffix:K
CFG=(005:005:5 005:005:9 005:005:20 \
     010:010:5 010:010:20 \
     015:015:12 015:015:20 \
     022:022:13 022:022:20 \
     2s:2s:50 2s:2s:95 2s:2s:150)
IFS=: read TAG FSUF K <<< "${CFG[$SLURM_ARRAY_TASK_ID]}"
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_tgrid_thr${TAG}_K${K}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "=== targeting grid: pure-detector thr${TAG}, K=${K} ==="
$PY scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid --fast --shots current --holdout --K $K --head_cap 150 \
    --flags results/detection_round2/flags_pure_thr${FSUF}_week16.npz \
    --out results/repair/tgrid_w16/thr${TAG}_K${K}/metrics.json
echo "=== exit $? ==="
