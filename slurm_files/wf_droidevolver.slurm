#!/bin/bash
#SBATCH --job-name=wf_droid
#SBATCH --output=logs/wf_droid_%j.out
#SBATCH --error=logs/wf_droid_%j.err
#SBATCH --time=6:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
$PY scripts/baselines/droidevolver_pp_wf.py
echo "EXIT $?"
