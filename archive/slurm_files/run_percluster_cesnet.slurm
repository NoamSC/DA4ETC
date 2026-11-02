#!/bin/bash
#SBATCH --job-name=pc_cesnet
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=08:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-11
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_pccesnet_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
# tasks 0-5 -> week_16 shards 0..5/6 ; tasks 6-11 -> week_1 shards 0..5/6
TID=$SLURM_ARRAY_TASK_ID
if [ "$TID" -lt 6 ]; then REG=week_16; SH=$TID; else REG=week_1; SH=$((TID-6)); fi
echo "=== regime=$REG shard=$SH/6 ==="
$PY scripts/analysis/percluster_repair_cesnet.py --regime $REG --shard ${SH}/6
echo "=== exit $? ==="
