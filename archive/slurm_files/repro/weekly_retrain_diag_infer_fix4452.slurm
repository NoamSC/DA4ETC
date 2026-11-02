#!/bin/bash
#SBATCH --job-name=re_diag_fix
#SBATCH --output=logs/slurm-%A.out.tmp
#SBATCH --error=logs/slurm-%A.err.tmp
#SBATCH --time=06:00:00
#SBATCH --partition=killable
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#
# ORACLE FIX re-inference: after weeks 44-52 are retrained to 100 epochs, the
# undertrained diagonal npz for those weeks must be overwritten. run_retrain_curves
# SKIPS existing npz, so we first delete ONLY the 44-52 diagonal npz, then run a
# single-process pass -- every other week's npz still exists and is skipped, so
# only 44-52 are recomputed against the freshly-trained best_model.pth.
# Output: results/inference_repro/weekly_retrain_diagonal/WEEK-2022-{44..52}.npz
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_re_diag_fix_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_re_diag_fix_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

export TMPDIR="/dev/shm/${USER}_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export CESNET_NORM_STATS=normalization_stats_clipmask.npz

DIAG=results/inference_repro/weekly_retrain_diagonal
echo "=== ORACLE-FIX re-inference: deleting undertrained npz 44-52 then recomputing | node=$(hostname) ==="
for W in 44 45 46 47 48 49 50 51 52; do
    rm -f "${DIAG}/WEEK-2022-${W}.npz"
    echo "  deleted ${DIAG}/WEEK-2022-${W}.npz"
done

$PYTHON scripts/inference/run_retrain_curves.py \
    --num-shards 1 \
    --shard-id 0 \
    --experiment_dir exps/repro/weekly_retrain \
    --week_dir_format 'WEEK-2022-{w:02d}' \
    --out_root results/inference_repro \
    --device cuda:0 \
    --batch_size 64
STATUS=$?
echo "=== ORACLE-FIX re-inference exit ${STATUS} ==="
exit $STATUS
