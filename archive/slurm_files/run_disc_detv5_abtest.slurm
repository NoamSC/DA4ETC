#!/bin/bash
#SBATCH --job-name=detv5_ab
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
# A/B determinism test on ONE node: pristine (git HEAD) vs accuracy-instrumented
# joint_repair_discriminative.py, identical W16 detv5 config. If their [wk]
# lines (acc segment stripped) match bit-exactly, the instrumentation edit is
# behavior-neutral; any residual diff vs the July-2 original log is node/BLAS
# environment, not code.
cd /home/anatbr/students/noamshakedc/da4etc; mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_discdetv5ab_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true; mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
echo "=== node: $(hostname) ==="
echo "=== ARM A: pristine (git HEAD) ==="
$PY scripts/analysis/_pristine_jrd_abtest.py --decision multinomial --bank paid --fast --shots current --holdout --K 10 --head_cap 150 \
    --flags results/detection_round2/flags_v5_week16.npz \
    --out results/repair/joint_repair_disc_head_paid_K10_detv5_week16_ABTEST_pristine/metrics.json
echo "=== ARM A exit $? ==="
echo "=== ARM B: instrumented (working tree) ==="
$PY scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid --fast --shots current --holdout --K 10 --head_cap 150 \
    --flags results/detection_round2/flags_v5_week16.npz \
    --out results/repair/joint_repair_disc_head_paid_K10_detv5_week16_ABTEST_instr/metrics.json
echo "=== ARM B exit $? ==="
