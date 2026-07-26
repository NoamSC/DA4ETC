#!/bin/bash
#SBATCH --job-name=re_dann01
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=2-52%12
#
# REPRO (clip+mask + cosine) DANN forward-transfer, week-1 source. For fig_appendixE.
# FORWARD targets only (2-52). Output: exps/repro/dann_fwd_w01/WEEK-2022-01_val_WEEK-2022-NN/
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DATASET_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2

SRC_WEEK=1
TGT_WEEK=$SLURM_ARRAY_TASK_ID
TGT2=$(printf "%02d" "$TGT_WEEK")

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_dann01_to_w${TGT2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_dann01_to_w${TGT2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export CESNET_LR_SCHED=cosine

if [ "$TGT_WEEK" -eq "$SRC_WEEK" ]; then
    echo "=== TGT ${TGT2} == source; degenerate, skipping ==="; exit 0
fi

echo "=== REPRO DANN fwd: SRC WEEK-2022-01 -> TGT WEEK-2022-${TGT2} | clipmask+cosine | node=$(hostname) ==="
$PYTHON scripts/train/train_per_week_cesnet.py \
    --multimodal \
    --mlp_shared_size 600 \
    --week "$SRC_WEEK" \
    --val_week "$TGT_WEEK" \
    --exp_name "repro/dann_fwd_w01/{}" \
    --dataset_root "$DATASET_ROOT" \
    --lambda_dann 1.0 \
    --lambda_rgl 0.1 \
    --lambda_grl_gamma 10 \
    --train_data_frac 1.0 \
    --val_data_frac 0.1 \
    --train_per_epoch_data_frac 0.1 \
    --num_epochs 50 \
    --batch_size 64 \
    --num_workers 2 \
    --learning_rate 3e-3 \
    --seed 42
STATUS=$?
echo "=== REPRO DANN fwd exit ${STATUS}: SRC 01 -> TGT ${TGT2} ==="
exit $STATUS
