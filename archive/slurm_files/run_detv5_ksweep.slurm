#!/bin/bash
#SBATCH --job-name=detv5_ksweep
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-5
# K-sensitivity sweep for the MEDIC repair step (Appendix: choice of K).
# Same detection flags as the paper's detv5 W16 run; only K varies.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
KS=(1 3 5 10 25 50)
K=${KS[$SLURM_ARRAY_TASK_ID]}
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_discdetv5k${K}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "=== w16 detv5 K-sweep: K=$K ==="
$PY scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid --fast --shots current --holdout --K $K --head_cap 150 \
    --flags results/detection_round2/flags_v5_week16.npz \
    --out results/repair/ksweep_w16/K${K}/metrics.json
echo "=== exit $? ==="
