#!/bin/bash
#SBATCH --job-name=quic_head
#SBATCH --output=logs/quic_head_corr_%j.out
#SBATCH --error=logs/quic_head_corr_%j.err
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
echo "=== quic head corroboration ==="
$PY scripts/scratch/quic_head_corroboration.py
echo "=== exit $? ==="
