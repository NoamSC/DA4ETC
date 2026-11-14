#!/bin/bash
#SBATCH --job-name=b6_ctrl
#SBATCH --output=results/anatomy/logs/%x-%A_%a.out
#SBATCH --error=results/anatomy/logs/%x-%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --requeue
#SBATCH --array=0-12%4
# Controls for the QUIC DANN result (b6_dann_quic.py): tasks 0-11 = lambda_dann 0 (target batches, no adversarial loss) for
# final-quarter week i; task 12 = source-only fine-tune (one model) scored on all final-quarter weeks and on the source week.
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
echo "=== $(date) node=$(hostname) task=$SLURM_ARRAY_TASK_ID gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [ "$SLURM_ARRAY_TASK_ID" -lt 12 ]; then
  W=$($PY -c "import json;print(json.load(open('results/anatomy/quic/fq_weeks.json'))[$SLURM_ARRAY_TASK_ID])")
  $PY scripts/anatomy/b6_dann_quic.py --week $W --lambda_dann 0 || exit 1
  $PY scripts/anatomy/b1_infer.py --run dann_l0_$W --weeks $W || exit 1
else
  WS=$($PY -c "import json;print(','.join(json.load(open('results/anatomy/quic/fq_weeks.json')) + ['2024-W41']))")
  $PY scripts/anatomy/b6_dann_quic.py --week 2025-W10 --no_target || exit 1
  $PY scripts/anatomy/b1_infer.py --run dann_srconly --weeks $WS || exit 1
fi
echo "=== done $(date)"
