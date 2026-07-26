#!/bin/bash
#SBATCH --job-name=seed_unialign
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=6:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#
# Multi-SEED UniAlign (training-time domain alignment). Vary TRAINING seed;
# evaluate with fixed eval flows (--seed 42) so only the trained model differs.
# SEED via --export=ALL,SEED=<n>.
# Output: results/inference/baseline_unialign_w16_seed${SEED}/

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DATASET_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2
: "${SEED:?must pass --export=ALL,SEED=<n>}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_seed${SEED}_unialign_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_seed${SEED}_unialign_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== SEED ${SEED} UniAlign train (week 16) ==="
$PYTHON scripts/baselines/unialign_train.py \
    --week 16 \
    --seed "$SEED" \
    --exp_name "baseline_unialign_w16_seed${SEED}/week_16" \
    --dataset_root "$DATASET_ROOT" \
    --num_epochs 100 --batch_per_domain 64 --per_epoch_frac 0.1 --val_frac 0.1 \
    --lr 3e-3 --weight_decay 1e-4 --alpha 0.5 --label_smoothing 0.1
STATUS=$?
if [ $STATUS -ne 0 ]; then echo "=== SEED ${SEED} UniAlign TRAIN FAILED ${STATUS} ==="; exit $STATUS; fi

echo "=== SEED ${SEED} UniAlign inference (eval seed 42) ==="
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
