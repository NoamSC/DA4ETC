#!/bin/bash
#SBATCH --job-name=seed_dann_inf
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
# Diagonal inference for a seed-namespaced DANN sweep. Eval flows fixed at
# --seed 42 (identical to the seed-42 Table V protocol) so the ONLY thing that
# varies across seed dirs is the trained model. SEED via --export=ALL,SEED=<n>.
# Output: results/inference/dann_fwd_w16_diagonal_seed${SEED}/

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
: "${SEED:?must pass --export=ALL,SEED=<n>}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_seed${SEED}_dann_infer_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_seed${SEED}_dann_infer_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== SEED ${SEED} DANN diagonal inference (eval seed 42) ==="
$PYTHON scripts/inference/run_dann_diagonal_inference.py \
    --experiment_dir "exps/cesnet_tls_dann_fwd_w16_seed${SEED}_v01" \
    --source_week 16 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --output_dir "results/inference/dann_fwd_w16_diagonal_seed${SEED}"
STATUS=$?
echo "=== SEED ${SEED} DANN infer exit ${STATUS} ==="
exit $STATUS
