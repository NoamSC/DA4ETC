#!/bin/bash
#SBATCH --job-name=rpl_eval
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=02:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#
# CPU analysis for the RPL/ARPL open-space-reserving backbone. Submit with:
#   sbatch --dependency=afterany:<RPL_INFERENCE_ID> slurm_files/run_rpl_eval.slurm
# CPU-only (numpy/sklearn) -> cpu-killable, NO --gres.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_rpl_eval_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_rpl_eval_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

INF_DIR=results/inference_auditfix/week_16_rpl_bs64
if [ ! -d "$INF_DIR" ] || [ -z "$(ls -A "$INF_DIR" 2>/dev/null)" ]; then
  echo "SKIP: no RPL inference at $INF_DIR (inference job likely failed)"
  exit 0
fi

echo "RPL eval on $INF_DIR"
$PYTHON scripts/analysis/rpl_eval.py --inference_dir "$INF_DIR" --reference_week 16 --run_collision
echo "Completed RPL eval"
