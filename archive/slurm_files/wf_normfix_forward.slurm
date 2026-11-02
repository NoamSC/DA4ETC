#!/bin/bash
#SBATCH --job-name=wf_nfwd
#SBATCH --output=logs/wf_nfwd_%j.out
#SBATCH --error=logs/wf_nfwd_%j.err
#SBATCH --time=1:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python scripts/analysis/wf_normfix_forward_eval.py
