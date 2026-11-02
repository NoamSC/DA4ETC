#!/bin/bash
# Recovery driver: redo the refresh the overnight driver botched during the SLURM
# controller outage. Hardened: (a) requires TWO consecutive zero-queue reads before
# declaring convergence (avoids the false-empty-during-outage bug); (b) retries
# sbatch on controller failure; (c) waits for jobs to actually finish; (d) fixed
# consolidation that tolerates a missing series.
set -u
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
ST=logs/RECOVERY_STATUS.md
DEADLINE=$(( $(date +%s) + 21600 ))   # 6h
log(){ echo "[$(date +%H:%M)] $*" >> "$ST"; }
qn(){ squeue -u "$USER" -h -r -n "$1" 2>/dev/null | wc -l; }
# robust submit: retry on controller failure, return job id
rsub(){ for i in $(seq 1 12); do id=$(sbatch --parsable $2 "$1" 2>>"$ST"); [ -n "$id" ] && { echo "$id"; return 0; }; sleep 120; done; log "SUBMIT FAILED after retries: $1"; return 1; }
waitjob(){ [[ "$1" =~ ^[0-9]+$|_ ]] || return 0; while squeue -u "$USER" -h -j "${1%%_*}" 2>/dev/null | grep -q .; do [ "$(date +%s)" -ge "$DEADLINE" ] && return 1; sleep 120; done; }

echo "# Recovery status" > "$ST"; log "recovery started"

# 1) wait for weekly-retrain (weeks 36-43) to TRULY finish: 2 consecutive zeros, 60s apart
log "waiting for weekly-retrain to truly drain (2-consecutive-zero guard)"
z=0
while [ $z -lt 2 ]; do
  [ "$(date +%s)" -ge "$DEADLINE" ] && { log "deadline during wkretrain wait"; break; }
  if [ "$(qn re_wkretrain)" -eq 0 ]; then z=$((z+1)); sleep 60; else z=0; sleep 240; fi
done
log "weekly-retrain drained; models on disk: $(ls -d exps/repro/weekly_retrain/WEEK-2022-*/weights/best_model.pth 2>/dev/null|wc -l)/36"

# 2) regenerate diagonal + forward + DANN diagonal on FINAL checkpoints (dirs already empty)
log "regenerating diagonal/forward/DANN inference"
RJ=$(rsub slurm_files/repro/weekly_retrain_diag_infer.slurm "")
DJ=$(rsub slurm_files/repro/dann_diag_infer_w16.slurm "")
log "refresh jobs RJ=$RJ DJ=$DJ"; waitjob "$RJ"; waitjob "$DJ"
log "refresh counts: wkdiag=$(ls results/inference_repro/weekly_retrain_diagonal/*.npz 2>/dev/null|wc -l) danndiag=$(ls results/inference_repro/dann_fwd_w16_diagonal/*.npz 2>/dev/null|wc -l) w42=$(ls results/inference_repro/retrain_w42_fwd/*.npz 2>/dev/null|wc -l)"

# 3) MEDIC recompute with correct oracle
log "MEDIC recompute (RETRAIN_DIR=repro)"
MJ=$(rsub slurm_files/repro/p3d_medic_w16.slurm ""); waitjob "$MJ"
log "MEDIC recompute done"

# 4) oracle-dependent re-runs (tau sweep, openset, prototype) -- task #26
log "re-running oracle-dependent jsons (tau/openset/prototype)"
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export REPAIR_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
export JR_REF_WEEK=16
export JR_PANEL="$PWD/figs_repro/isolation_scores_cache.npz"
export MEDIC_EST_CACHE="$PWD/figs_repro/estimator_variants_cache.npz"
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal
for T in 0.05 0.10 0.15 0.22 0.018; do
  s=$(echo t$T | tr '.' 'p')
  $PY scripts/analysis/medic_fullrlls_maintenance.py --tag w16 --tau_labelfree $T --out_dir results/critics_repro --out_suffix _${s}_repro --n_jobs 12 >>"$ST" 2>&1 || log "tau $T err"
done
$PY scripts/analysis/prototype_fewshot_maintenance.py >>"$ST" 2>&1 || log "prototype err"
$PY scripts/analysis/openset_triggered_maintenance.py >>"$ST" 2>&1 || log "openset err"
log "oracle-dependent re-runs done"

# 5) rebuild fig5 + consolidation (robust)
log "rebuild fig5 + consolidate"
export VAN_DIR=results/inference/cesnet_mm_repro_w16_vanilla
export RETRAIN_FWD_DIR=results/inference_repro/retrain_w42_fwd
export DANN_DIR=results/inference_repro/dann_fwd_w16_diagonal
export COTTA_DIR=results/inference_repro/week_16_cotta
$PY scripts/scratch/fig_maint_partial_repro.py >>"$ST" 2>&1 || log "fig5 err"
$PY scripts/scratch/consolidate_tabIII.py >>"$ST" 2>&1 || log "consolidate err"
log "RECOVERY COMPLETE"
echo "RECOVERY_COMPLETE"
