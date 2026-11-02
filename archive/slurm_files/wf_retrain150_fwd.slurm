#!/bin/bash
#SBATCH --job-name=wf_rt150fwd
#SBATCH --output=logs/wf_rt150fwd_%j.out
#SBATCH --error=logs/wf_rt150fwd_%j.err
#SBATCH --time=1:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
# "Retrain every 6 months": the ~6-month retrain (day150 snapshot) held forward.
# Evaluate the day150 retrain model on day150 (diagonal) + day270 (forward hold).
$PY scripts/inference/infer_wf_temporal.py \
    --ckpt exps/wf_temporal/retrain_day150/best_model.pth --method vanilla \
    --run_name wf_retrain150_held --splits day150 day270
echo "EXIT $?"
