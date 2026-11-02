#!/bin/bash
#SBATCH --job-name=medic_combfig
#SBATCH --output=logs/slurm-%A.out.tmp
#SBATCH --error=logs/slurm-%A.err.tmp
#SBATCH --time=00:20:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
# Builds the (#4) two-panel combined figure once both maintenance JSONs exist.
# Submit dependent on the critics job:
#   sbatch --dependency=afterok:<criticsJobID> run_medic_maintenance_combinefig.slurm
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs figs/critics
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_medic_combfig_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
$PY scripts/analysis/medic_fullrlls_maintenance.py --combine
echo "=== combine exit $? ==="
