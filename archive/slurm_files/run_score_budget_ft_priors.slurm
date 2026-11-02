#!/bin/bash
#SBATCH --job-name=score_bft_priors
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=1:00:00
#SBATCH --partition=cpu-killable
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2

# CPU scoring of the balanced budget-FT under UNIFORM/SOURCE/OUR-BBSE/OUR-RLLS priors.
# NO gpu. Args: $WEEKS (default 17-52).

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
WEEKS=${WEEKS:-17-52}

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_score_bft_priors_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_score_bft_priors_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "[slurm] job $SLURM_JOB_ID score budget-FT priors weeks=$WEEKS"
$PYTHON scripts/critics/score_budget_ft_priors.py --weeks "$WEEKS"
echo "[slurm] done"
