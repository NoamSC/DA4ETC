#!/bin/bash
#SBATCH --job-name=e9_sev_seeds
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=cpu-killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --array=42-46

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

SEED=${SLURM_ARRAY_TASK_ID}
EXPNAME="e9_sev_seed${SEED}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_ARRAY_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_${EXPNAME}_${SLURM_ARRAY_JOB_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

# --- E9-lite: 5-seed detection-robustness severity sweep (Week-1 estimator
# panel, same config as jobs 540003/540028; seed varied, seed-suffixed
# outputs so figs/isolation/labelshift_sweep_results_estimators.json is
# never touched).  Explicit --suffix pins seed 42 to a fresh cache too,
# used as a determinism check against the existing seed-42 JSON.
# NOTE: results/inference/week_1_inference per-week npz were pruned; the
# auditfix vanilla dir is the same frozen week-1 model under the audited
# protocol (verified: per-class F1 matches isolation cache to <=0.004). ---
$PYTHON scripts/analysis/labelshift_severity_sweep.py \
    --inference_dir results/inference_auditfix/week_1_vanilla_bs64 \
    --reference_week 1 \
    --output_dir figs/isolation \
    --no_mfwdd \
    --variant_estimators \
    --seed $SEED \
    --suffix _estimators_seed${SEED}

echo "Completed e9_sev_seed${SEED}"
