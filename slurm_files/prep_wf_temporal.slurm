#!/bin/bash
#SBATCH --job-name=prep_wftemp
#SBATCH --partition=cpu-killable
#SBATCH --time=3:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/prep_wftemp_%j.out
cd /home/anatbr/students/noamshakedc/da4etc
/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python scripts/data_prep/prepare_wf_temporal.py --split all --seq_len 5000
