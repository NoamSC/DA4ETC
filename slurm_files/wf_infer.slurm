#!/bin/bash
#SBATCH --job-name=wf_infer
#SBATCH --output=logs/wf_infer_%A_%a.out
#SBATCH --error=logs/wf_infer_%A_%a.err
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-1

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
CKPT=exps/wf_temporal/day0_source/best_model.pth

if [ $SLURM_ARRAY_TASK_ID -eq 0 ]; then
  # frozen deployed model over all splits (train/valid for reference+bank, days forward)
  $PYTHON scripts/inference/infer_wf_temporal.py \
      --ckpt $CKPT --method vanilla --run_name wf_day0_vanilla \
      --splits train valid day14 day30 day90 day150 day270 --batch_size 512
else
  # CoTTA continual test-time adaptation across the day axis
  $PYTHON scripts/inference/infer_wf_temporal.py \
      --ckpt $CKPT --method cotta --run_name wf_day0_cotta --continual \
      --splits day14 day30 day90 day150 day270 --batch_size 256
fi
echo "Completed WF inference task $SLURM_ARRAY_TASK_ID"
