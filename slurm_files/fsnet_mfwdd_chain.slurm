#!/bin/bash
#SBATCH --job-name=fsnet_mfwdd_chain
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-33
# MFWDD full-retrain held-forward chains: fires at wk 17 & 21.
# model-17 -> weeks 18,19,20 ; model-21 -> weeks 22..52. One (model,week) per task.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
# build (model,week) list
MODELS=(17 17 17); WEEKS_=(18 19 20)
for w in $(seq 22 52); do MODELS+=(21); WEEKS_+=($w); done
M=${MODELS[$SLURM_ARRAY_TASK_ID]}; W=${WEEKS_[$SLURM_ARRAY_TASK_ID]}
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_mfwddchain_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_m${M}w${W}.out"
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp "$OUT" 2>/dev/null || true
mv logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp "logs/${TS}_mfwddchain_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"logs/${TS}_mfwddchain_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
echo "MFWDD chain: model-${M} on week-${W}  node=$(hostname)"
OUTDIR=results/inference/fsnet_mfwdd_chain_m${M}
$PY scripts/inference/run_fsnet_inference.py \
    --exp_dir exps/cesnet_fsnet_retrain --train_week week_${M} \
    --dataset_root /home/anatbr/dataset/CESNET-TLS-Year22_v2 \
    --output_dir ${OUTDIR} --batch_size 256 --num_workers 4 --only_week ${W}
echo "done model-${M} week-${W}"
