#!/bin/bash
#SBATCH --job-name=cnn_scan
#SBATCH --output=logs/slurm-%j.out.tmp
#SBATCH --error=logs/slurm-%j.err.tmp
#SBATCH --time=03:00:00
#SBATCH --partition=cpu-killable
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2

# Post-cancellation integrity scan for the CNN-backbone campaign (see
# CNN_BACKBONE_RESUME.md). Verifies every result npz (full CRC read) and every
# training checkpoint (torch.load) that downstream stages consume, and lists
# leftover .tmp partial writes. Writes a machine-readable report; deletions are
# done by hand afterwards, not here.

cd /home/anatbr/students/noamshakedc/da4etc
mkdir -p logs
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python

TS=$(date +%Y%m%d_%H%M%S); OUT="logs/${TS}_cnn_scan_${SLURM_JOB_ID}.out"
mv "logs/slurm-${SLURM_JOB_ID}.out.tmp" "$OUT" 2>/dev/null || true
mv "logs/slurm-${SLURM_JOB_ID}.err.tmp" "${OUT%.out}.err" 2>/dev/null || true
exec 1>>"$OUT"; exec 2>>"${OUT%.out}.err"

$PY - <<'EOF'
import glob, os
import numpy as np
import torch

REPORT = 'results/inference/cesnet-tls-year22/cnn/integrity_report.txt'
lines = []

npz_globs = [
    'results/inference/cesnet-tls-year22/cnn/train_week_01/*.npz',
    'results/inference/cesnet-tls-year22/cnn/train_week_16/*.npz',
    'results/inference/cesnet-tls-year22/cnn/cotta_bs256_train_week_01/*.npz',
    'results/inference/cesnet-tls-year22/cnn/cotta_bs256_train_week_16/*.npz',
    'results/inference/cesnet-tls-year22/cnn/weekly_retrain_diagonal/*.npz',
    'results/inference/cesnet-tls-year22/cnn/retrain_w27_fwd/*.npz',
    'results/inference/cesnet-tls-year22/cnn/retrain_w42_fwd/*.npz',
]
n_ok = 0
for g in npz_globs:
    for f in sorted(glob.glob(g)):
        try:
            z = np.load(f)
            for k in z.files:
                a = z[k]
                if a.dtype.kind in 'fiu':
                    _ = a.sum()
            n_ok += 1
        except Exception as e:
            lines.append(f'BAD_NPZ {f} {type(e).__name__}: {str(e)[:80]}')
            print(lines[-1], flush=True)
print(f'npz ok: {n_ok}', flush=True)

ckpt_globs = [
    'exps/cesnet_cnn/WEEK-2022-*/weights/*.pth',
    'exps/cesnet_tls_dann_fwd_w16_cnn_v01/*/weights/*.pth',
    'exps/cesnet_tls_dann_fwd_w01_cnn_v01/*/weights/*.pth',
]
c_ok = 0
for g in ckpt_globs:
    for f in sorted(glob.glob(g)):
        try:
            torch.load(f, map_location='cpu', weights_only=False)
            c_ok += 1
        except Exception as e:
            lines.append(f'BAD_CKPT {f} {type(e).__name__}: {str(e)[:80]}')
            print(lines[-1], flush=True)
print(f'ckpt ok: {c_ok}', flush=True)

for f in glob.glob('results/inference/cesnet-tls-year22/cnn/**/*.tmp*', recursive=True):
    lines.append(f'TMP {f}')
    print(lines[-1], flush=True)

with open(REPORT, 'w') as fh:
    fh.write('\n'.join(lines) + ('\n' if lines else 'ALL_CLEAN\n'))
print(f'report -> {REPORT} ({len(lines)} findings)', flush=True)
EOF
echo "=== scan exit $? ==="
