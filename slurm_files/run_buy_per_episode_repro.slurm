#!/bin/bash
#SBATCH --job-name=ep_repro
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
# NEW-BACKBONE (clip+mask, cosine LR, wk16) repro of the episode/buy-once policy
# behind the paper's MEDIC-method footnote. Uses the canonical new-backbone
# full-RLLS flag panel (figs_repro/*, BBSE=2509 RLLS=2508 thr_rlls=0.2219 ->
# 317 episodes, <=3,170 labels). Writes ONLY to results/critics_repro/.
# CPU-only -> cpu-killable, NO --gres (repo policy).
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs results/critics_repro
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export REPAIR_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_ep_repro_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

# (Re)build the new-backbone episode plan (seconds), then run the policy 17..52.
$PY scripts/scratch/build_buy_per_episode_plan_repro.py
PLAN=results/critics_repro/buy_per_episode_plan_repro.npz
$PY scripts/scratch/buy_once_runner_repro.py --arm buy_per_episode --plan "$PLAN" --weeks 17 52
RC=$?
echo "=== runner exit $RC ==="
[ $RC -ne 0 ] && exit $RC

$PY - <<'EOF'
import json
d = json.load(open("results/critics_repro/episode_policy_repro.json"))
print("=== NEW-BACKBONE episode/buy-once policy (wk16) ===")
print("n_episodes:", d["n_episodes"], "distinct classes:", d["n_distinct_classes_bought"])
print("labels_bought (total):", d["labels_bought"])
print("FQ macro-F1 (41-52):", round(d["p2_final_quarter"], 4),
      "| frozen FQ:", round(d["p2_frozen_final_quarter"], 4))
print("whole-year macro-F1 (17-52):", round(d["p2_whole"], 4))
EOF
echo "=== exit $? ==="
