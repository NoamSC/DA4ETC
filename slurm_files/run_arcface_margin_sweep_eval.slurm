#!/bin/bash
#SBATCH --job-name=arcface_sweep_eval
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-4
#
# Per-model analysis for the ArcFace margin/scale sweep. Submit with a dependency:
#   sbatch --dependency=afterany:<TRAIN_ARRAY_ID> slurm_files/run_arcface_margin_sweep_eval.slurm
# Each task runs arcface_margin_sweep_eval.py on one swept model: forward inference
# weeks 16-52 (--arcface, s from config), then open-space vs collision fraction,
# collision depth, energy/maxlogit detector AUROC, and untouched all-180 macro-F1.
# GPU because it runs run_inference.py. Appends one row to the sweep json/md.
#
# exp-dir mapping MUST match the training array (run_arcface_margin_sweep.slurm):
#   idx 0: m09_s30   idx 1: m07_s30   idx 2: m09_s48   idx 3: m07_s16   idx 4: m05_s16

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs

PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

EXP_DIRS=(
  "exps/cesnet_multimodal_arcface_m09_s30_w16_v01/week_16"
  "exps/cesnet_multimodal_arcface_m07_s30_w16_v01/week_16"
  "exps/cesnet_multimodal_arcface_m09_s48_w16_v01/week_16"
  "exps/cesnet_multimodal_arcface_m07_s16_w16_v01/week_16"
  "exps/cesnet_multimodal_arcface_m05_s16_w16_v01/week_16"
)
EXP_DIR=${EXP_DIRS[$SLURM_ARRAY_TASK_ID]}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TAG=$(echo "$EXP_DIR" | sed 's/\//_/g')
OUTFILE="logs/${TIMESTAMP}_sweepeval_${TAG}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
ERRFILE="logs/${TIMESTAMP}_sweepeval_${TAG}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

BEST="${EXP_DIR}/weights/best_model.pth"
if [ ! -f "$BEST" ]; then
  echo "SKIP: no best_model.pth at $BEST (training task likely failed)"
  exit 0
fi

echo "ArcFace sweep eval: task ${SLURM_ARRAY_TASK_ID}  exp=${EXP_DIR}"
$PYTHON scripts/analysis/arcface_margin_sweep_eval.py --exp_dir "$EXP_DIR"
echo "Completed ArcFace sweep eval for ${EXP_DIR}"
