#!/bin/bash
#SBATCH --job-name=re_dann16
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
#SBATCH --array=17-52%12
#
# REPRO (new backbone: clip+mask norm + cosine LR) DANN forward-transfer, week-16 source.
# Clone of run_dann_fwd_w16.slurm with: (1) clipmask stats + cosine schedule env, so the
# DANN source model shares the NEW vanilla backbone; (2) repro exp namespace so the paper's
# original sweep is untouched. FORWARD targets only (17-52); source==target is degenerate.
# Output: exps/repro/dann_fwd_w16/WEEK-2022-16_val_WEEK-2022-NN/weights/best_model.pth
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DATASET_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2

SRC_WEEK=16
TGT_WEEK=$SLURM_ARRAY_TASK_ID
TGT2=$(printf "%02d" "$TGT_WEEK")

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_dann16_to_w${TGT2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_dann16_to_w${TGT2}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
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

echo "=== REPRO DANN fwd: SRC WEEK-2022-16 -> TGT WEEK-2022-${TGT2} | clipmask+cosine | node=$(hostname) ==="
$PYTHON scripts/train/train_per_week_cesnet.py \
    --multimodal \
    --mlp_shared_size 600 \
    --week "$SRC_WEEK" \
    --val_week "$TGT_WEEK" \
    --exp_name "repro/dann_fwd_w16/{}" \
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
echo "=== REPRO DANN fwd exit ${STATUS}: SRC 16 -> TGT ${TGT2} ==="
exit $STATUS
