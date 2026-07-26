#!/bin/bash
#SBATCH --job-name=repro_wf_medic
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=02:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8

# CLONE OF: slurm_files/run_wf_medic_rlls.slurm (structure) driving the two
# analyses that produce the figure's MEDIC inputs:
#   1) scripts/analysis/wf_ours_repair.py     -> wf_ours_curve.json (MEDIC-narrow curve)
#   2) scripts/analysis/wf_flat_vs_targeted.py -> wf_flat_vs_targeted.json (MEDIC-wide/flat)
# Both are CPU numpy/sklearn analyses -> cpu-killable, NO --gres (repo policy).
# Both read the frozen-inference run dir via --run (a name under results/inference/);
# to consume the repro vanilla cache we pass "../inference_repro/wf_day0_vanilla".
# Outputs routed to the repro namespace (results/critics_repro/, figs_repro/wf_temporal/)
# so originals stay untouched. wf_flat_vs_targeted reads the MEDIC curve via
# --ours_json, so it is pointed at the repro wf_ours_curve.json written in step 1.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro figs_repro/wf_temporal
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_repro_wf_medic_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8

echo "=== step 1: MEDIC-narrow curve (wf_ours_curve.json) ==="
$PY scripts/analysis/wf_ours_repair.py \
    --run ../inference_repro/wf_day0_vanilla \
    --out figs_repro/wf_temporal/wf_ours_curve.json
echo "=== exit step 1 $? ==="

echo "=== step 2: flat-vs-targeted (wf_flat_vs_targeted.json) ==="
$PY scripts/analysis/wf_flat_vs_targeted.py \
    --run ../inference_repro/wf_day0_vanilla \
    --ours_json figs_repro/wf_temporal/wf_ours_curve.json \
    --out results/critics_repro/wf_flat_vs_targeted.json
echo "=== exit step 2 $? ==="
