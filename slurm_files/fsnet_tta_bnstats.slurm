#!/bin/bash
#SBATCH --job-name=fsnet_bnstats
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

# FS-Net AdaBN (bnstats) TTA baseline, frozen source week 16, weeks 16..52.
# Output: results/inference/fsnet_bnstats_w16/WEEK-2022-NN.npz  (skips existing).
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_fsnet_bnstats_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_fsnet_bnstats_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}_.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}_.err.tmp" "$ERRFILE" 2>/dev/null || true
mv logs/slurm-${SLURM_JOB_ID}_*.out.tmp "$OUTFILE" 2>/dev/null || true
mv logs/slurm-${SLURM_JOB_ID}_*.err.tmp "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "FS-Net bnstats TTA  node=$(hostname)"
$PYTHON scripts/inference/run_fsnet_inference.py \
    --method bnstats \
    --exp_dir exps/cesnet_fsnet_src16 \
    --train_week week_16 \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir results/inference/fsnet_bnstats_w16 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --embed_seed 0 \
    --batch_size 256 \
    --num_workers 4 \
    --min_week_index 16
echo "Completed FS-Net bnstats TTA"
