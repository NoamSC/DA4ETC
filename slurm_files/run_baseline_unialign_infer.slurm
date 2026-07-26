#!/bin/bash
#SBATCH --job-name=unialign_infer
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-3
# Frozen forward inference of the UniAlign-trained week-16 source model
# (exps/baseline_unialign_w16), standard benchmark protocol.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_unialign_infer_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
$PY scripts/inference/run_inference.py --method vanilla \
    --experiment_dir exps/repro/baseline_unialign_w16 --train_week week_16 \
    --output_dir results/inference_repro/baseline_unialign_w16 \
    --num_jobs 4 --job_id $SLURM_ARRAY_TASK_ID
echo "=== exit $? ==="
