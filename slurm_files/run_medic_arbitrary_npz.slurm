#!/bin/bash
#SBATCH --job-name=medic_arbnpz
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=6:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
# MEDIC detv5 corner rerun (arbitrary rng.choice shots, byte-identical config to
# logs/20260702_201810_discdetv5_637345.out) through a copy that ALSO saves
# per-week prediction npz -> results/inference/baseline_medic_arbitrary_w16/.
# Needed for the per-application "why flat beats targeting" decomposition.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_medic_arbnpz_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

$PY scripts/scratch/medic_arbitrary_savenpz.py --decision multinomial --bank paid \
    --fast --shots current --holdout --K 10 --head_cap 150 \
    --flags results/detection_round2/flags_v5_week16.npz
echo "=== exit $? ==="
