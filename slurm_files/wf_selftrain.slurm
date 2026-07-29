#!/bin/bash
#SBATCH --job-name=wf_selftrain
#SBATCH --output=logs/wf_selftrain_%j.out
#SBATCH --error=logs/wf_selftrain_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
$PY scripts/baselines/netttt_selftrain_wf.py
echo "EXIT $?"
