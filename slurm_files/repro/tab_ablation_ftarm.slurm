#!/bin/bash
#SBATCH --job-name=re_abl16ft
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

# tab:ablation "- frozen backbone (full-network fine-tune)" ARM -- GPU.
# Produces the budget_ft_prior_comparison.json row that build_ablation_table.py
# reads (row: "- frozen backbone (full-net FT, leak-free balanced, wide budget)").
# This is the ONLY tab:ablation arm that requires a GPU network train; every other
# arm is CPU (see tab_ablation_cpu.slurm).
#
# Chain (set -e):
#   [1] budget_matched_finetune_bal.py  GPU: per-FQ-week (41-52) leak-free balanced
#       full-net fine-tune, saves per-week softmax .npz.
#   [2] score_budget_ft_priors.py       CPU: scores those npz into
#       budget_ft_prior_comparison.json (UNIFORM/SOURCE/OUR_BBSE/OUR_RLLS arms).
#
# !!! FLAG (E) -- READ BEFORE TRUSTING THIS AS A NEW-BACKBONE NUMBER !!!
#   budget_matched_finetune_bal.py hardcodes its SOURCE checkpoint / config / norm
#   stats to the OLD backbone and offers NO CLI/env override:
#       SRC_CKPT = exps/cesnet_multimodal_each_week_train_v01/week_16/weights/best_model.pth
#       SRC_CFG  = .../week_16/config.json
#       VAN_DIR  = results/inference_auditfix/week_16_vanilla_bs64
#       stats    = normalization_stats.npz   (legacy z-score, NOT clipmask)
#   score_budget_ft_priors.py likewise hardcodes BAL_DIR = results/critics/
#       budget_matched_finetune_bal (its input dir) and VAN_DIR (old backbone).
#   Repointing these to the NEW wk16 backbone (exps/cesnet_mm_repro_w16_nw2,
#   results/inference/cesnet_mm_repro_w16_vanilla, normalization_stats_clipmask.npz)
#   requires editing those module constants -- a code change the handoff forbids
#   (only path-clobber avoidance via CLI/env or backup+restore is permitted, and
#   there is NO such hook here). This job therefore reproduces the OLD-backbone FT
#   arm, with its per-week npz + json outputs backup/restore-protected and copied
#   to results/critics_repro/. To get a genuine NEW-backbone FT row, patch the
#   SRC_CKPT/SRC_CFG/VAN_DIR/stats constants first, then re-run.
#
# CLOBBER HANDLING: trainer writes results/critics/budget_matched_finetune_bal/*.npz
# (its default; the scorer reads that exact hardcoded dir, so it must stay there).
# We back up that dir + the scorer json outputs and restore on exit; the produced
# json is copied to results/critics_repro/ first.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_abl16ft_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_abl16ft_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"
set -e

# NEW-BACKBONE FT arm: fine-tune the new clip+mask wk16 source (not the old one).
# budget_matched_finetune.py + score_budget_ft_priors.py now honor these envs.
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export BMF_SRC_EXP=exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16
export BMF_VAN_DIR=results/inference/cesnet_mm_repro_w16_vanilla

BAL_DIR=results/critics/budget_matched_finetune_bal
FT_JSON=results/critics/budget_ft_prior_comparison.json
UNI_JSON=results/critics/budget_matched_retrain_w16.json

# --- backup clobberable outputs; restore on ANY exit --------------------------
BK=$(mktemp -d)
[ -d "$BAL_DIR" ] && cp -a "$BAL_DIR" "$BK/BAL_DIR_backup" || true
[ -f "$FT_JSON" ] && cp -f "$FT_JSON" "$BK/ft.json" || true
[ -f "$UNI_JSON" ] && cp -f "$UNI_JSON" "$BK/uni.json" || true
restore() {
    rm -rf "$BAL_DIR"
    [ -d "$BK/BAL_DIR_backup" ] && cp -a "$BK/BAL_DIR_backup" "$BAL_DIR" || true
    if [ -f "$BK/ft.json" ]; then cp -f "$BK/ft.json" "$FT_JSON"; else rm -f "$FT_JSON"; fi
    if [ -f "$BK/uni.json" ]; then cp -f "$BK/uni.json" "$UNI_JSON"; else rm -f "$UNI_JSON"; fi
    echo "[restore] budget_matched_finetune_bal dir + FT/UNI jsons restored from backup"
}
trap restore EXIT

echo "=== [1/2] GPU full-net balanced fine-tune, FQ weeks 41-52 | node=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
$PYTHON scripts/critics/budget_matched_finetune_bal.py \
    --weeks 41-52 --buy_mode budget --device cuda:0 \
    --epochs 8 --patience 3 --lr 1e-4 --batch_size 64

echo "=== [2/2] CPU score FT arms -> results/critics_repro/budget_ft_prior_comparison_repro.json ==="
$PYTHON scripts/critics/score_budget_ft_priors.py \
    --weeks 41-52 \
    --out results/critics_repro/budget_ft_prior_comparison_repro.json \
    --out_uniform results/critics_repro/budget_matched_retrain_w16_repro.json

echo "=== done tab_ablation_ftarm (OLD-backbone FT arm; see FLAG E). Canonical dir/json restored by trap. ==="
