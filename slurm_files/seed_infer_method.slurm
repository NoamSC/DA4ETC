#!/bin/bash
#SBATCH --job-name=seed_infer
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#
# Multi-SEED rerun of one below-untouched adaptation baseline for Table V seed
# bars. METHOD in {bnstats,tent,cotta,netttt,droid}; SEED via --export.
# These vary the full inference/adaptation seed (data subsample + adaptation
# RNG); footnoted as such. GPU for NN methods, CPU for droid (submit with the
# matching --partition/--gres on the sbatch command line).
# Output dirs are seed-namespaced.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
DATASET_ROOT=/home/anatbr/dataset/CESNET-TLS-Year22_v2
: "${SEED:?must pass --export=ALL,SEED=<n>,METHOD=<m>}"
: "${METHOD:?must pass METHOD in bnstats|tent|cotta|netttt|droid}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTFILE="logs/${TIMESTAMP}_seed${SEED}_${METHOD}_${SLURM_JOB_ID}.out"
ERRFILE="logs/${TIMESTAMP}_seed${SEED}_${METHOD}_${SLURM_JOB_ID}.err"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUTFILE" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "$ERRFILE" 2>/dev/null || true
exec 1>>"$OUTFILE"
exec 2>>"$ERRFILE"

echo "=== SEED ${SEED} METHOD ${METHOD} ==="
case "$METHOD" in
  bnstats)
    $PYTHON scripts/inference/run_inference.py --method bnstats \
        --train_week week_16 --batch_size 64 --data_sample_frac 0.1 --seed "$SEED" \
        --output_dir "results/inference/seed_bnstats_w16_seed${SEED}" ;;
  tent)
    $PYTHON scripts/inference/run_inference.py --method tent \
        --train_week week_16 --batch_size 64 --data_sample_frac 0.1 --seed "$SEED" \
        --tent_lr 1e-3 --tent_steps 1 \
        --output_dir "results/inference/seed_tent_w16_seed${SEED}" ;;
  cotta)
    $PYTHON scripts/inference/run_inference.py --method cotta \
        --train_week week_16 --batch_size 256 --data_sample_frac 0.1 --seed "$SEED" \
        --cotta_lr 1e-3 --cotta_steps 1 --rst_m 0.01 --ap 0.9 --n_aug 32 --noise_std 0.02 \
        --output_dir "results/inference/seed_cotta_w16_seed${SEED}" ;;
  netttt)
    $PYTHON scripts/baselines/netttt_selftrain.py \
        --train_week week_16 --data_sample_frac 0.1 --seed "$SEED" \
        --conf_threshold 0.997 --ft_lr 1e-4 --ft_epochs 3 --ft_batch_size 500 \
        --output_dir "results/inference/seed_netttt_st_w16_seed${SEED}" ;;
  droid)
    $PYTHON scripts/baselines/droidevolver_pp.py --seed "$SEED" \
        --output_dir "results/inference/seed_droidevolver_w16_seed${SEED}" ;;
  *) echo "unknown METHOD $METHOD"; exit 2 ;;
esac
STATUS=$?
echo "=== SEED ${SEED} METHOD ${METHOD} exit ${STATUS} ==="
exit $STATUS
