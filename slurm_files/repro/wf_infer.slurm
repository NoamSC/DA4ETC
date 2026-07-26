#!/bin/bash
#SBATCH --job-name=repro_wf_infer
#SBATCH --output=logs/repro_wf_infer_%A_%a.out
#SBATCH --error=logs/repro_wf_infer_%A_%a.err
#SBATCH --time=4:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-2

# CLONE OF: slurm_files/wf_infer.slurm (task 0) + slurm_files/wf_infer_tta.slurm (tasks 1,2)
# Produces the three caches the figure reads: vanilla, cotta_episodic, tent.
# infer_wf_temporal.py hardcodes parent results/inference/<run_name> and does
# mkdir(parents=True), so run_name "../inference_repro/<name>" routes cleanly to
# results/inference_repro/<name> while leaving originals untouched.
# Recipes (methods/batch_size/splits) preserved verbatim from the WF templates.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/inference_repro
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

# Reuse the existing day-0 source model. To reproduce from a repro-trained
# checkpoint instead, point CKPT at exps/repro/wf_temporal/day0_source/best_model.pth.
CKPT=exps/wf_temporal/day0_source/best_model.pth

if [ $SLURM_ARRAY_TASK_ID -eq 0 ]; then
  # frozen deployed model over all splits (train/valid for reference+bank, days forward)
  $PYTHON scripts/inference/infer_wf_temporal.py \
      --ckpt $CKPT --method vanilla --run_name ../inference_repro/wf_day0_vanilla \
      --splits train valid day14 day30 day90 day150 day270 --batch_size 512
elif [ $SLURM_ARRAY_TASK_ID -eq 1 ]; then
  # episodic CoTTA (reset to source each day = the standard/best setting)
  $PYTHON scripts/inference/infer_wf_temporal.py \
      --ckpt $CKPT --method cotta --run_name ../inference_repro/wf_day0_cotta_episodic \
      --splits day14 day30 day90 day150 day270 --batch_size 256
else
  # TENT (BN-affine entropy minimization, episodic per day)
  $PYTHON scripts/inference/infer_wf_temporal.py \
      --ckpt $CKPT --method tent --run_name ../inference_repro/wf_day0_tent \
      --splits day14 day30 day90 day150 day270 --batch_size 256
fi
echo "Completed WF inference task $SLURM_ARRAY_TASK_ID (repro)"
