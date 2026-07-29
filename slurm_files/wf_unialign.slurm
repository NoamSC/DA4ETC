#!/bin/bash
#SBATCH --job-name=wf_unialign
#SBATCH --output=logs/wf_unialign_%j.out
#SBATCH --error=logs/wf_unialign_%j.err
#SBATCH --time=8:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
set -e
$PY scripts/baselines/unialign_wf.py --exp_name wf_unialign
# forward-day inference from the trained UniAlign checkpoint (vanilla frozen eval)
$PY scripts/inference/infer_wf_temporal.py \
    --ckpt exps/wf_unialign/best_model.pth --method vanilla --run_name wf_unialign
echo "EXIT $?"
