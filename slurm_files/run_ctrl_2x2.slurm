#!/bin/bash
#SBATCH --job-name=ctrl_2x2
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=05:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-1
# 2x2 decomposition controls:
#   task 0 = CELL A "flat + arbitrary": OWAD-port update machinery, 900 uniform-random
#            flows/week, two selection seeds (42, 7) for the noise note.
#   task 1 = CELL B "targeted + informed": MEDIC detv5 pipeline, current + paid shots
#            chosen by max deployed-softmax entropy instead of random draw.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_ctrl2x2_task${SLURM_ARRAY_TASK_ID}_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    echo "=== CELL A flat+arbitrary sel_seed=42 ==="
    $PY scripts/baselines/flat_random_ctrl.py --sel_seed 42
    echo "=== CELL A flat+arbitrary sel_seed=7 ==="
    $PY scripts/baselines/flat_random_ctrl.py --sel_seed 7
else
    echo "=== CELL B targeted+informed (MEDIC detv5, entropy shots) ==="
    $PY scripts/baselines/medic_informed_shots.py --decision multinomial --bank paid \
        --fast --shots current --holdout --K 10 --head_cap 150 \
        --flags results/detection_round2/flags_v5_week16.npz \
        --out results/repair/medic_informed_shots_K10_detv5_week16_v01/metrics.json
fi
echo "=== exit $? ==="
