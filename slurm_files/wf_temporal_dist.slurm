#!/bin/bash
#SBATCH --job-name=wf_tempdist
#SBATCH --partition=cpu-killable
#SBATCH --time=2:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/wf_tempdist_%j.out
cd /home/anatbr/students/noamshakedc/da4etc
/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python scripts/analysis/wf_temporal_distribution.py
