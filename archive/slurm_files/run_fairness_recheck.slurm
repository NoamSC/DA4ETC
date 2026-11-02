#!/bin/bash
#SBATCH --job-name=fair_recheck
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
# Fairness re-check: FLAT at EXACT CE-targeted budget, swept over selection seeds,
# vs CE(BBSE)-targeted repair. Settles budget-surplus + lucky-draw fairness concerns.
# CPU-only (LR head refits) -> cpu-killable, NO gpu gres.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_fair_recheck_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "host $(hostname) start $(date)"
$PY scripts/analysis/fairness_recheck_flat_vs_targeted.py --k 5 --flat_seeds 42 1 2 7 123
echo "end $(date)"
