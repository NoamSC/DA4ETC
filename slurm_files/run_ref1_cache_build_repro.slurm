#!/bin/bash
#SBATCH --job-name=ref1_cache_repro
#SBATCH --output=logs/ref1_cache_repro_%j.out
#SBATCH --error=logs/ref1_cache_repro_%j.err
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
# Rebuild ref1 grid9 decomposition cache from the NEW-backbone wk1 vanilla inference.
# Writes results/inference_repro/week_1_vanilla/metrics_cache_ref1_grid9.npz. Figures skipped.
$PYTHON archive/plot_paper_figures.py \
    --inference_dir results/inference_repro/week_1_vanilla \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --reference_week 1 --em --recompute \
    --skip a b c c2 d e f g h i
echo "Completed ref1_cache_build_repro"
