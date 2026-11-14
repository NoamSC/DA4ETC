#!/bin/bash
#SBATCH --job-name=medic_tgt
#SBATCH --output=logs/medic_tgt-%A_%a.out
#SBATCH --error=logs/medic_tgt-%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:v100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=6
#SBATCH --array=0-3
# MEDIC targeting study (scripts/analysis/medic_target.py): GPU refit head (fp64 -> datacenter GPU), dense pool.
# Tasks 0-2: all rules at K=5 / 25 / 100, beta 0.5; task 3: pure targeting (beta 0); tasks 4-6: boost by extra sessions (--by_sessions).
cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
if [ -z "$CUDA_VISIBLE_DEVICES" ] && [ -n "$SLURM_JOB_GPUS" ]; then export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS; fi
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then echo "no GPU allocated to this job -> abort"; exit 4; fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
R=equal,oracle,oracle_recent,shift,drift
case $SLURM_ARRAY_TASK_ID in
  0) ARGS="--rules $R --K 5 --seeds 0,1,2";;
  1) ARGS="--rules $R --K 25 --seeds 0,1,2";;
  2) ARGS="--rules $R --K 100 --seeds 0,1,2";;
  3) ARGS="--rules oracle,shift --K 5,25 --seeds 0,1,2 --beta 0.0";;
  4) ARGS="--rules oracle,oracle_recent,shift --K 5 --seeds 0,1,2 --by_sessions";;
  5) ARGS="--rules oracle,oracle_recent,shift --K 25 --seeds 0,1,2 --by_sessions";;
  6) ARGS="--rules oracle --K 25 --seeds 0,1,2 --beta 0.0 --by_sessions";;
  7) ARGS="--rules equal --K 5,25,100 --seeds 0,1,2 --stress frozen_client";;
  8) ARGS="--rules equal --K 5,25,100 --seeds 0,1,2 --stress other_asn";;
  9) ARGS="--rules equal --K 5,25,100 --seeds 0,1,2 --stress frozen_client --fallback";;
  10) ARGS="--rules equal --K 5,25,100 --seeds 0,1,2 --stress other_asn --fallback";;
esac
echo "=== $(date) node=$(hostname) :: $ARGS"
$PYTHON scripts/analysis/medic_target.py $ARGS --n_jobs 1
echo "=== done $(date) rc=$?"
