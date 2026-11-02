#!/bin/bash
#SBATCH --job-name=anat_rtbal
#SBATCH --output=results/anatomy/logs/%x-%A_%a.out
#SBATCH --error=results/anatomy/logs/%x-%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --array=0-11%2
# QUICEXT-25 CLASS-BALANCED final-quarter retrain anchor (class-balanced sampling; checkpoint by mean per-app recall on the held-out train split): task i retrains on FQ week i's TRAIN split (checkpoint on a
# held-out 10% of that train split; test rows never read) and then scores that week's TEST split.
# Both steps resume/skip (checkpoint per epoch; inference skips existing outputs). <=2 concurrent.
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
W=$($PY -c "import json;print(json.load(open('results/anatomy/quic/fq_weeks.json'))[$SLURM_ARRAY_TASK_ID])")
echo "=== $(date) node=$(hostname) task=$SLURM_ARRAY_TASK_ID week=$W gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
$PY scripts/anatomy/b1_train_source.py --week $W --labels /home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/$W.parquet --tag retrainbal --balanced --select balacc || exit 1
$PY scripts/anatomy/b1_infer.py --run retrainbal_$W --weeks $W || exit 1
echo "=== done $(date)"
