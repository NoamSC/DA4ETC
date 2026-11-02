#!/bin/bash
#SBATCH --job-name=anat_cpu
#SBATCH --output=results/anatomy/logs/%x-%j.out
#SBATCH --error=results/anatomy/logs/%x-%j.err
#SBATCH --time=06:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
# Anatomy analyses (CPU only, no gres). Usage:
#   sbatch -J <name> scripts/anatomy/slurm/anat_cpu.slurm scripts/anatomy/<script>.py [args...]
cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
echo "=== $(date) node=$(hostname) job=${SLURM_JOB_ID} :: $@"
$PYTHON "$@"; RC=$?
echo "=== done $(date) rc=$RC"
exit $RC
