#!/bin/bash
#SBATCH --job-name=ll_labsm
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=killable
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4
# Lab-labels item 4: same inference with softmax saved (prior-mismatch diagnostic for the weekly-retrain / MFWDD lab rows); new *_sm dirs
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TS}_ll_labsm_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"; ERRFILE="${OUTFILE%.out}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"; exec 2>>"$ERRFILE"
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
O=results/inference_repro/lablabels
case $SLURM_ARRAY_TASK_ID in
  0) $PYTHON scripts/inference/run_forward_eval.py --experiment_dir exps/repro/lablabels_retrain_K1000 --diag --eval_weeks 41-52 --out_dir $O/weekly_retrain_lab_K1000_sm --save_softmax ;;
  1) $PYTHON scripts/inference/run_forward_eval.py --experiment_dir exps/repro/lablabels_retrain_K1000000 --diag --eval_weeks 41-52 --out_dir $O/weekly_retrain_lab_Kmax_sm --save_softmax ;;
  2) $PYTHON scripts/inference/run_forward_eval.py --experiment_dir exps/repro/weekly_retrain_valtrain --model_week 22 --eval_weeks 41-52 --out_dir $O/mfwdd_published_sm --save_softmax ;;
  3) $PYTHON scripts/inference/run_forward_eval.py --experiment_dir exps/repro/lablabels_retrain_K1000 --model_week 22 --eval_weeks 41-52 --out_dir $O/mfwdd_lab_K1000_sm --save_softmax ;;
  4) $PYTHON scripts/inference/run_forward_eval.py --experiment_dir exps/repro/lablabels_retrain_K1000000 --model_week 22 --eval_weeks 41-52 --out_dir $O/mfwdd_lab_Kmax_sm --save_softmax ;;
esac
