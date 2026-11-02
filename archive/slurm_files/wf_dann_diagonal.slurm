#!/bin/bash
#SBATCH --job-name=wf_dann
#SBATCH --output=logs/wf_dann_%A_%a.out
#SBATCH --error=logs/wf_dann_%A_%a.err
#SBATCH --time=5:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DAYS=(day14 day30 day90 day150 day270)
D=${DAYS[$SLURM_ARRAY_TASK_ID]}

# transductive DANN: source=day-0 labeled, target=day-N unlabeled; select on day-0
# valid, dump predictions on the full target day-N.
$PYTHON scripts/train/train_wf_temporal.py \
    --mode dann --source train --target $D --val valid --lambda_dann 0.1 \
    --epochs 40 --lr 2e-3 --batch_size 256 --seq_len 5000 \
    --out exps/wf_temporal/dann_$D/best_model.pth \
    --dump_split $D \
    --dump_val_npz results/inference/wf_dann_diagonal/$D.npz

echo "Completed WF DANN $D"
