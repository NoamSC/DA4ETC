#!/bin/bash
#SBATCH --job-name=seed_unialign_inf
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#
# UniAlign INFERENCE-ONLY (models already trained at exps/baseline_unialign_w16_seedN).
# run_inference resumes (skips existing week npz). Eval flows fixed at --seed 42.
# SEED via --export=ALL,SEED=<n>. Output: results/inference/baseline_unialign_w16_seed${SEED}/

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
: "${SEED:?must pass --export=ALL,SEED=<n>}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_seed${SEED}_unialign_inf_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_seed${SEED}_unialign_inf_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== SEED ${SEED} UniAlign inference-only (eval seed 42) ==="
$PYTHON scripts/inference/run_inference.py \
    --method vanilla \
    --experiment_dir "exps/baseline_unialign_w16_seed${SEED}" \
    --train_week week_16 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --output_dir "results/inference/baseline_unialign_w16_seed${SEED}"
STATUS=$?
echo "=== SEED ${SEED} UniAlign infer exit ${STATUS} ==="
exit $STATUS
