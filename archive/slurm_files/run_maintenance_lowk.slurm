#!/bin/bash
#SBATCH --job-name=mnt_lowk
#SBATCH --output=logs/mnt_lowk_%j.out
#SBATCH --error=logs/mnt_lowk_%j.err
#SBATCH --time=05:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16

# Smallest-bank maintenance comparison: run fig_maintenance_ce_vs_arcface_proto.py
# at K=1 and K=2 (1-2 labels per flagged app-week), flat budget matched to the
# targeted total at each K. Then combine with the existing K=10 run into one
# FQ-vs-K table + figure. CPU-only sklearn => cpu-killable, NO gpu gres.
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
CRIT=results/critics
S=scripts/analysis/fig_maintenance_ce_vs_arcface_proto.py

# preserve the existing K=10 final (0.631 arcface+proto reconciled run) before the
# K=1/2 merges overwrite the shared FINAL_JSON path.
cp $CRIT/maintenance_ce_vs_arcface_proto.json $CRIT/maintenance_ce_vs_arcface_proto_K10.json
cp $CRIT/maintenance_ce_vs_arcface_proto.md   $CRIT/maintenance_ce_vs_arcface_proto_K10.md 2>/dev/null

for K in 1 2; do
  if [ "$K" -eq 1 ]; then B=53; else B=106; fi
  echo "================= K=$K  matched_flat_budget=$B ================="
  $PY $S --embedder ce      --K $K --budget $B
  $PY $S --embedder arcface --K $K --budget $B
  $PY $S --merge --force_plot --K $K --budget $B
  cp $CRIT/maintenance_ce_vs_arcface_proto.json $CRIT/maintenance_ce_vs_arcface_proto_K${K}.json
  cp $CRIT/maintenance_ce_vs_arcface_proto.md   $CRIT/maintenance_ce_vs_arcface_proto_K${K}.md
  cp figs/critics/fig_maintenance_ce_vs_arcface_proto.png figs/critics/fig_maintenance_ce_vs_arcface_proto_K${K}.png
done

echo "================= combined summary ================="
$PY scripts/analysis/lowk_summary.py
echo "=== DONE mnt_lowk ==="
