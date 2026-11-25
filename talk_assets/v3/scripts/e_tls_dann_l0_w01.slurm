#!/bin/bash
#SBATCH --job-name=v3_e_dann_l0_w01
#SBATCH --output=talk_assets/v3/logs/%x-%A_%a.out
#SBATCH --error=talk_assets/v3/logs/%x-%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu-h100-killable
#SBATCH --gres=gpu:h100:1
#SBATCH --requeue
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=2-20
# Talk v3 item E: lambda-0 control of the week-1 DANN (item B1). Exact clone of archive/slurm_files/repro/dann_fwd_w01.slurm
# (the run behind archive/exps/repro/dann_fwd_w01: from scratch, source week 1 labeled, target week N unlabeled, 50 epochs x
# 10% rows, lr 3e-3 cosine, batch 64, seed 42, GRL 0.1 / gamma 10, clip+mask stats) with ONLY --lambda_dann 1.0 -> 0.0 (target
# batches still go through the network and its BatchNorm; the domain classifier gets no loss), as the week-16 control
# scripts/anatomy/slurm/b14_tls_dann_l0.slurm. SKIP_TSNE=1 skips a per-epoch t-SNE html only. Output (not under exps/):
# talk_assets/v3/exps/dann_l0_fwd_w01/WEEK-2022-01_val_WEEK-2022-NN/weights/model_weights_epoch_50.pth
cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TGT_WEEK=$SLURM_ARRAY_TASK_ID
export TMPDIR="/tmp/${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export CESNET_LR_SCHED=cosine
export SKIP_TSNE=1
echo "=== $(date) node=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${TGT_WEEK} restart=${SLURM_RESTART_COUNT:-0} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) :: DANN lambda=0 1 -> ${TGT_WEEK}"
$PYTHON scripts/train/train_per_week_cesnet.py \
    --multimodal \
    --mlp_shared_size 600 \
    --week 1 \
    --val_week "$TGT_WEEK" \
    --exp_name "../talk_assets/v3/exps/dann_l0_fwd_w01/{}" \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --lambda_dann 0.0 \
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
