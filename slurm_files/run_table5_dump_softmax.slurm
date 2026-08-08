#!/bin/bash
#SBATCH --job-name=t5_softmax
#SBATCH --output=logs/t5_softmax_%j.out
#SBATCH --error=logs/t5_softmax_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

ROOT=/home/anatbr/students/noamshakedc/da4etc

echo "############ W16 regime: per-flow MEDIC+flat softmax dump ############"
export REPAIR_INF_DIR=$ROOT/results/inference_auditfix/week_16_vanilla_bs64
export JR_REF_WEEK=16
export JR_PANEL=$ROOT/figs/isolation_w16/isolation_scores_cache.npz
export JR_THR=0.21595234348064105
export MEDIC_EST_CACHE=$ROOT/figs/isolation_w16/estimator_variants_cache.npz
# --out_suffix _softmaxdump so the summary json does NOT clobber the canonical
# medic_fullrlls_maintenance_w16.json; --preds_out gives a clearly-named npz that
# does NOT overwrite the existing table5_preds_w16_seed42.npz.
$PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 \
    --seed 42 --dump_preds --out_suffix _softmaxdump --n_jobs 16 \
    --out_dir results/critics_repro \
    --preds_out results/critics_repro/table5_preds_w16_softmax.npz
echo "==== W16 exit $? ===="

echo "############ W1 regime: per-flow MEDIC+flat softmax dump ############"
export REPAIR_INF_DIR=$ROOT/results/inference_auditfix/week_1_vanilla_bs64
export JR_REF_WEEK=1
export JR_PANEL=$ROOT/figs/isolation/isolation_scores_cache.npz
export JR_THR=0.3536258632788629
export MEDIC_EST_CACHE=$ROOT/figs/isolation/estimator_variants_cache.npz
$PY scripts/analysis/medic_fullrlls_maintenance.py --tag w1 \
    --seed 42 --dump_preds --out_suffix _softmaxdump --n_jobs 16 \
    --out_dir results/critics_repro \
    --preds_out results/critics_repro/table5_preds_w1_softmax.npz
echo "==== W1 exit $? ===="
