#!/bin/bash
#SBATCH --job-name=e5noise_re
#SBATCH --output=logs/slurm-%A_%a.out.tmp
#SBATCH --error=logs/slurm-%A_%a.err.tmp
#SBATCH --time=4:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=14
#SBATCH --array=0-4

# E5 label-noise ablation reproduced on the NEW multimodal CESNET backbone
# (clip+mask + cosine LR, week-16 source). Confusion-mode noise at frac=0.3
# (the footnote's 30% setting), 5 seeds. Writes ONLY to results/critics_repro/.
# Paper caches under results/critics/ and paper/ are never touched.
cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs results/critics_repro
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
TS=$(date +%Y%m%d_%H%M%S)
OUT="logs/${TS}_e5noise_re_${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out"
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.tmp" "$OUT" 2>/dev/null||true
mv "logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null||true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

SEED=$SLURM_ARRAY_TASK_ID
FRAC=0.3
MODE=confusion
SUF="_noise-${MODE}-f${FRAC}-s${SEED}_repro"
echo "=== E5-repro noise NEW backbone: frac=$FRAC mode=$MODE seed=$SEED | node=$(hostname) ==="

# NEW backbone (week-16 source) env, mirrors slurm_files/repro/p3d_medic_w16.slurm
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
INFDIR=results/inference/cesnet_mm_repro_w16_vanilla
export REPAIR_INF_DIR="$INFDIR"
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal

$PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 --n_jobs 14 \
  --medic_only --noise_frac "$FRAC" --noise_mode "$MODE" --noise_seed "$SEED" \
  --out_dir results/critics_repro --out_suffix "$SUF"
echo "=== exit $? ==="
