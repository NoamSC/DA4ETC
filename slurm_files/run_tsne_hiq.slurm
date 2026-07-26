#!/bin/bash
#SBATCH --job-name=tsne_hiq
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8

# High-quality refit of the Fig. 2 t-SNE panels (5000 iters instead of 1000,
# same sampling/seed/perplexity). --suffix _hiq -> new cache + new PNGs,
# originals untouched.
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
cd /home/anatbr/students/noamshakedc/da4etc

$PY scripts/viz/plot_tsne_temporal_multi.py \
    --inference_dir results/inference/week_16_inference \
    --min_week 16 --top 10 --highlight_week 16 \
    --out_dir figs --n_iter 5000 --suffix _hiq --refit

mv logs/slurm-${SLURM_JOB_ID}.out.tmp logs/slurm-${SLURM_JOB_ID}_tsne_hiq.out 2>/dev/null
mv logs/slurm-${SLURM_JOB_ID}.err.tmp logs/slurm-${SLURM_JOB_ID}_tsne_hiq.err 2>/dev/null
