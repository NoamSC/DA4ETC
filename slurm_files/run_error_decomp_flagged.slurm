#!/bin/bash
#SBATCH --job-name=err_decomp_flag
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=04:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
# Error decomposition by DETECTOR-FLAGGED status: on the apps MEDIC (BBSE-detector
# targeted repair) actually CORRECTS, does MEDIC beat flat -- and does flat's
# aggregate edge come from the unflagged&degraded tail MEDIC never touches?
# Arms {untouched, flat, bbse_targeted(=MEDIC)} (arcface dropped). Warm-start
# canonical fit, K=5. CPU only.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_err_decomp_flagged_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "host $(hostname) start $(date)"
$PY scripts/analysis/error_decomposition_by_flagged.py --fit warm --k 5 --weeks 17 52
echo "end $(date)"
