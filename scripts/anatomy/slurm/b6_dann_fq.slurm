#!/bin/bash
#SBATCH --job-name=b6_dann
#SBATCH --output=results/anatomy/logs/%x-%A_%a.out
#SBATCH --error=results/anatomy/logs/%x-%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --array=0-11%4
# QUICEXT-25 label-free DANN (b6_dann_quic.py, fine-tune variant) for final-quarter week i, then frozen inference of that week.
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
W=$($PY -c "import json;print(json.load(open('results/anatomy/quic/fq_weeks.json'))[$SLURM_ARRAY_TASK_ID])")
echo "=== $(date) node=$(hostname) task=$SLURM_ARRAY_TASK_ID week=$W gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
$PY scripts/anatomy/b6_dann_quic.py --week $W || exit 1
$PY scripts/anatomy/b1_infer.py --run dann_$W --weeks $W || exit 1
echo "=== done $(date)"
