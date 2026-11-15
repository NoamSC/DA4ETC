#!/bin/bash
#SBATCH --job-name=tls_dann_l0
#SBATCH --output=results/anatomy/logs/%x-%A_%a.out
#SBATCH --error=results/anatomy/logs/%x-%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=41-52
#
# lambda-0 control for the TLS DANN result (NUMBERS A5b/A5d; night task N35). Exact clone of
# slurm_files/repro/dann_fwd_w16.slurm (same script, start = from scratch, source week 16, target = week N's
# 10% test sample as unlabeled target batches, 50 epochs x 10% rows, lr 3e-3 cosine, batch 64, seed 42,
# clip+mask stats) with ONLY --lambda_dann 1.0 -> 0.0: target batches still share the BatchNorm forward,
# the domain classifier gets no loss. SKIP_TSNE=1 only skips the per-epoch t-SNE html (own RandomState,
# no effect on training). Weeks 41-52 = the last-12-week evaluation. Resumes from its own epoch checkpoint.
# Output: exps/repro/dann_l0_fwd_w16/WEEK-2022-16_val_WEEK-2022-NN/weights/model_weights_epoch_50.pth
cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TGT_WEEK=$SLURM_ARRAY_TASK_ID
LAM=${LAM:-0.0}                       # LAM=1.0 -> reproduction check of the original DANN (same code today)
if [ "$LAM" = "0.0" ]; then EXP=repro/dann_l0_fwd_w16; else EXP=repro/dann_rerun_fwd_w16; fi
export TMPDIR="${TMPBASE:-/dev/shm}/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
# n-h200 (1210748_47): torch_shm_manager "could not generate a random directory" under /dev/shm -> fall back to /tmp
if ! D=$(mktemp -d -p "$TMPDIR" 2>/dev/null); then export TMPDIR="/tmp/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT; else rmdir "$D"; fi
echo "TMPDIR=$TMPDIR shm_free=$(df -h /dev/shm | tail -1 | awk '{print $4}')"
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export CESNET_LR_SCHED=cosine
export SKIP_TSNE=1
echo "=== $(date) node=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} restart=${SLURM_RESTART_COUNT:-0} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) :: DANN lambda=${LAM} 16 -> ${TGT_WEEK} exp=${EXP}"
if ! $PYTHON -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" 2>/dev/null; then
    echo "=== GPU dead on $(hostname); requeueing"; scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; sleep 30; exit 1
fi
$PYTHON scripts/train/train_per_week_cesnet.py \
    --multimodal \
    --mlp_shared_size 600 \
    --week 16 \
    --val_week "$TGT_WEEK" \
    --exp_name "${EXP}/{}" \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --lambda_dann "$LAM" \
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
RC=$?
echo "=== done $(date) rc=$RC"
exit $RC
