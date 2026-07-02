#!/bin/bash
#SBATCH --job-name=disc_repair
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-5
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
# clf feat clusters
CFGS=("lr raw 1" "lr raw 2" "lr protodist 1" "lr protodist 2" "svm protodist 2" "svm_rbf protodist 2")
read CLF FEAT CL <<< "${CFGS[$SLURM_ARRAY_TASK_ID]}"
TS=$(date +%Y%m%d_%H%M%S); TAG="disc_${CLF}_${FEAT}_c${CL}"
OUT="logs/${TS}_${TAG}_${SLURM_ARRAY_JOB_ID}.out"; ERR="logs/${TS}_${TAG}_${SLURM_ARRAY_JOB_ID}.err"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "$ERR" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"$ERR"
echo "=== clf=$CLF feat=$FEAT clusters=$CL ==="
$PY scripts/analysis/joint_repair_discriminative.py --clf $CLF --feat $FEAT --clusters $CL
echo "=== exit $? ==="
