#!/bin/bash
#SBATCH --job-name=tta_confound
#SBATCH --output=logs/slurm-%A.out.tmp
#SBATCH --error=logs/slurm-%A.err.tmp
#SBATCH --time=2:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_tta_confound_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_tta_confound_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

$PYTHON scripts/scratch/tta_batch_composition_confound.py \
    --experiment_dir 'exps/cesnet_multimodal_each_week_train_v01' \
    --dataset_root '/home/anatbr/dataset/CESNET-TLS-Year22_v2' \
    --train_week 'week_16' \
    --weeks '17,18,19,20' \
    --batch_size 64 \
    --data_sample_frac 0.1 \
    --seed 42 \
    --device 'cuda:0' \
    --out '/home/anatbr/students/noamshakedc/env/claude/config/jobs/8618d41f/tmp/tta_confound_w16.json'

echo "Completed TTA batch-composition confound experiment"
