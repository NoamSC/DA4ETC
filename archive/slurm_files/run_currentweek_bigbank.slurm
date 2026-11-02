#!/bin/bash
#SBATCH --job-name=cw_bigbank
#SBATCH --output=logs/%A_cw_bigbank.out
#SBATCH --error=logs/%A_cw_bigbank.err
#SBATCH --time=06:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16

# CURRENT-WEEK-ONLY big-bank repair (K~500, no past): each detection buys ~all
# current-week labels for the flagged app, source dropped for it (strict) vs kept
# (keepsource). Tested on ArcFace+Maha, CE+LR, CE+Maha. CPU-only sklearn =>
# cpu-killable, NO gpu gres.
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
mkdir -p results/critics figs/critics

AF=results/critics/currentweek_bigbank_arcface.json
CE=results/critics/currentweek_bigbank_ce.json

echo "=== ArcFace: Maha, strict + keepsource ==="
$PY scripts/analysis/currentweek_bigbank_repair.py --embedder arcface \
    --heads maha --variants strict,keepsource --K 500 --n_jobs 16 --out_json $AF

echo "=== CE: LR + Maha, strict + keepsource ==="
$PY scripts/analysis/currentweek_bigbank_repair.py --embedder ce \
    --heads lr,maha --variants strict,keepsource --K 500 --n_jobs 16 --out_json $CE

echo "=== merge -> md + fig ==="
$PY scripts/analysis/currentweek_bigbank_repair.py --merge \
    --merge_jsons $AF,$CE \
    --out_json results/critics/currentweek_bigbank_repair.json \
    --out_md results/critics/currentweek_bigbank_repair.md \
    --out_fig figs/critics/fig_currentweek_bigbank_repair.png

echo "=== DONE cw_bigbank ==="
