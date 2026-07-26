#!/bin/bash
#SBATCH --job-name=ctrl_k3s7
#SBATCH --output=logs/slurm-%A.out.tmp
#SBATCH --error=logs/slurm-%A.err.tmp
#SBATCH --time=6:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
# Seed-robustness check for the hybrid-K3 winner: sel_seed 7 (vs the 42 already run).
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_ctrl_hybridK3_sel7_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "=== HYBRID flag-K=3 sel_seed=7 (seed-robustness of the winner) ==="
$PY scripts/baselines/hybrid_flags_spill_K_ctrl.py --K 3 --sel_seed 7
echo "=== exit $? ==="
