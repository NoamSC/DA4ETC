#!/bin/bash
#SBATCH --job-name=bank_multimodal
#SBATCH --output=logs/slurm-%A.out.tmp
#SBATCH --error=logs/slurm-%A.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

# Does a multi-jump application build a bimodal/polymodal accumulated label bank?
# GMM-BIC #modes + Hartigan dip + Sarle BC + regime-silhouette per class, both
# embedders, correlated with #jumps. CPU-only sklearn/scipy => cpu-killable, NO gres.
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
mkdir -p results/critics figs/critics

echo "=== bank multimodality vs jumps ==="
$PY scripts/analysis/bank_multimodality.py \
    --out_json results/critics/bank_multimodality.json \
    --out_md   results/critics/bank_multimodality.md \
    --out_fig  figs/critics/fig_bank_multimodality.png

echo "=== DONE bank_multimodality ==="
