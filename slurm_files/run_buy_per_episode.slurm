#!/bin/bash
#SBATCH --job-name=buy_episode
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=12:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
# TRUE episode-based MEDIC-narrow arm: canonical W16 full-RLLS flag schedule
# (1,970 (app,week) pairs), episodes = maximal consecutive flagged runs per app,
# K=10 buy at EACH episode's first week (345 episodes, <=3,450 labels).
# Plan: scripts/scratch/build_buy_per_episode_plan.py -> results/critics/buy_per_episode_plan.npz
# Runner: scripts/scratch/buy_once_runner.py --arm buy_per_episode (bank-refit
# machinery verbatim; P2 all-180 macro-F1 on the shared W16 subsample).
# CPU-only -> cpu-killable, NO --gres (repo policy).
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export REPAIR_INF_DIR=results/inference_auditfix/week_16_vanilla_bs64
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_buy_per_episode_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

PLAN=results/critics/buy_per_episode_plan.npz
$PY scripts/scratch/buy_once_runner.py --arm buy_per_episode --plan "$PLAN" --weeks 17 52
RC=$?
echo "=== runner exit $RC ==="
[ $RC -ne 0 ] && exit $RC

# Brief markdown summary next to the JSON.
$PY - <<'EOF'
import json
J = "results/critics/buy_per_episode_w16.json"
d = json.load(open(J))
md = "results/critics/buy_per_episode_w16.md"
wk = sorted(d["weeks"])
with open(md, "w") as f:
    f.write("# TRUE episode-based MEDIC-narrow (buy_per_episode, W16)\n\n")
    f.write("Canonical W16 full-RLLS flag schedule (1,970 (app,week) pairs); episodes = "
            "maximal consecutive flagged runs per app; K=10 bought at EACH episode's "
            "first week, kept in the paid bank forever; weekly final-layer (warm LR) "
            "refit; P2 all-180 macro-F1 on the shared 10% W16 subsample, same-week "
            "purchases held out of eval. Plan: results/critics/buy_per_episode_plan.npz "
            "(scripts/scratch/build_buy_per_episode_plan.py).\n\n")
    f.write(f"- n_episodes: **{d['n_episodes']}** (distinct apps {d['n_distinct_classes_bought']})\n")
    f.write(f"- labels_bought: **{d['labels_bought']}**\n")
    f.write(f"- FQ macro-F1 (weeks 41-52): **{d['p2_final_quarter']:.4f}** "
            f"(frozen {d['p2_frozen_final_quarter']:.4f})\n")
    f.write(f"- whole-year macro-F1 (17-52): {d['p2_whole']:.4f} "
            f"(frozen {d['p2_frozen_whole']:.4f})\n\n")
    f.write("| week | labels | cum | frozen | after |\n|---|---|---|---|---|\n")
    for k in wk:
        w = d["weeks"][k]
        f.write(f"| {k} | {w['labels_spent']} | {w['cumulative_labels']} | "
                f"{w['p2_frozen']:.4f} | {w['p2_after']:.4f} |\n")
print("wrote", md)
EOF
echo "=== exit $? ==="
