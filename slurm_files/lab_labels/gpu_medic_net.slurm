#!/bin/bash
#SBATCH --job-name=medic_net
#SBATCH --output=logs/medic_net-%A_%a.out
#SBATCH --error=logs/medic_net-%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:v100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-3
# MEDIC targeting study, network heads (medic_target.py --net): block (equal), ft on oracle / shift targeting, ft equal sanity.

cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
if [ -z "$CUDA_VISIBLE_DEVICES" ] && [ -n "$SLURM_JOB_GPUS" ]; then export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS; fi
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then echo "no GPU allocated to this job -> abort"; exit 4; fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
R=equal,oracle,oracle_recent,shift,drift
case $SLURM_ARRAY_TASK_ID in
  0) ARGS="--net block --rules equal --K 5,25,100 --seeds 0,1,2";;
  1) ARGS="--net ft --rules oracle --K 5,25,100 --seeds 0,1,2";;
  2) ARGS="--net ft --rules shift --K 5,25,100 --seeds 0,1,2";;
  3) ARGS="--net ft --rules equal --K 5 --seeds 0";;
  4) ARGS="--net ft --rules equal,shift --K 5 --seeds 3,4,5";;
esac
echo "=== $(date) node=$(hostname) :: $ARGS"
$PYTHON scripts/analysis/medic_target.py $ARGS --n_jobs 1
echo "=== done $(date) rc=$?"
