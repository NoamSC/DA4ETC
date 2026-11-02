#!/bin/bash
#SBATCH --job-name=e10_wf_seed
#SBATCH --output=logs/e10_wf_seed_%A_%a.out
#SBATCH --error=logs/e10_wf_seed_%A_%a.err
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=43-46

# E10 WF seed variance: retrain the day-0 source model with a new seed, then
# frozen vanilla inference over all splits. Never overwrites the canonical
# seed-42 artifacts (exps/wf_temporal/day0_source, results/inference/wf_day0_vanilla).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
S=$SLURM_ARRAY_TASK_ID
CKPT=exps/wf_temporal/day0_source_seed${S}/best_model.pth

if [ ! -f "$CKPT" ]; then
  $PYTHON scripts/train/train_wf_temporal.py \
      --mode plain --source train --val valid \
      --epochs 40 --lr 2e-3 --batch_size 256 --seq_len 5000 \
      --seed ${S} --out ${CKPT}
else
  echo "checkpoint exists, skipping training: $CKPT"
fi

$PYTHON scripts/inference/infer_wf_temporal.py \
    --ckpt ${CKPT} --method vanilla --run_name wf_day0_vanilla_seed${S} \
    --splits train valid day14 day30 day90 day150 day270 --batch_size 512

echo "Completed E10 WF seed ${S}"
