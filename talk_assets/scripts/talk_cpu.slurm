#!/bin/bash
#SBATCH --job-name=talk_cpu
#SBATCH --output=talk_assets/logs/%x-%j.out
#SBATCH --error=talk_assets/logs/%x-%j.err
#SBATCH --time=06:00:00
#SBATCH --partition=cpu-killable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
# Talk-asset CPU jobs (copy of scripts/anatomy/slurm/anat_cpu.slurm; no gres; logs to talk_assets/logs).
# Usage (repo root): sbatch -J <name> talk_assets/scripts/talk_cpu.slurm <script.py> [args]
cd /home/anatbr/students/noamshakedc/da4etc
PYTHON=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
echo "=== $(date) node=$(hostname) job=${SLURM_JOB_ID} git=$(git rev-parse --short HEAD) :: $@"
$PYTHON "$@"; RC=$?
echo "=== done $(date) rc=$RC"
exit $RC
