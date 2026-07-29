#!/bin/bash
# Autonomous overnight driver (~7.5h budget) for the new-backbone reproduction.
# Sequences wk16 completion FIRST (converge -> refresh oracle -> rebuild fig5/numbers),
# then submits wk1 + WF tracks with leftover capacity. Deterministic + idempotent +
# heavily logged. Heavy compute stays in SLURM; this only orchestrates.
set -u
cd /home/anatbr/students/noamshakedc/da4etc
PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
ST=logs/OVERNIGHT_STATUS.md          # human-readable status for the morning
CAP=88                               # submit-headroom target
DEADLINE=$(( $(date +%s) + 27000 ))  # ~7.5h hard stop

log(){ echo "[$(date +%H:%M)] $*" >> "$ST"; }
qn(){ squeue -u "$USER" -h -r 2>/dev/null | wc -l; }
qnamed(){ squeue -u "$USER" -h -r -n "$1" 2>/dev/null | wc -l; }
room(){ [ "$(qn)" -lt "$CAP" ]; }
# wait until a named job set is fully gone (converged/finished), or deadline
wait_gone(){ while [ "$(qnamed "$1")" -gt 0 ]; do [ "$(date +%s)" -ge "$DEADLINE" ] && return 1; sleep 300; done; return 0; }
# submit only if headroom; retry a few times
submit(){ for i in 1 2 3 4 5 6; do if room; then sbatch $2 "$1" >>"$ST" 2>&1 && return 0; fi; sleep 300; done; log "SKIP (no room after retries): $1"; return 1; }

echo "# Overnight reproduction status" > "$ST"
log "driver started; deadline ~7.5h; queue=$(qn)"

############ PHASE 1: wait for wk16 DANN + weekly-retrain sweeps to converge ############
log "PHASE1: waiting for wk16 DANN + weekly-retrain sweeps to drain (keeping capacity for wk16)"
wait_gone re_dann16 && log "DANN wk16 sweep drained" || log "DANN wait hit deadline"
wait_gone re_wkretrain && log "weekly-retrain sweep drained" || log "wkretrain wait hit deadline"

############ PHASE 2: refresh oracle/DANN diagonal on FINAL checkpoints ############
# stale npz came from mid-training checkpoints; delete + regenerate from final models.
log "PHASE2: refreshing diagonal/forward inference on final checkpoints"
rm -f results/inference_repro/weekly_retrain_diagonal/*.npz \
      results/inference_repro/retrain_w27_fwd/*.npz \
      results/inference_repro/retrain_w42_fwd/*.npz \
      results/inference_repro/dann_fwd_w16_diagonal/*.npz 2>/dev/null
RJ=$(sbatch --parsable slurm_files/repro/weekly_retrain_diag_infer.slurm 2>>"$ST")
DJ=$(sbatch --parsable slurm_files/repro/dann_diag_infer_w16.slurm 2>>"$ST")
log "refresh jobs: weekly-retrain-diag=$RJ dann-diag=$DJ"
# wait for both refresh jobs to finish
for J in "$RJ" "$DJ"; do
  if [[ "$J" =~ ^[0-9]+$ ]]; then
    while squeue -u "$USER" -h -j "$J" 2>/dev/null | grep -q .; do [ "$(date +%s)" -ge "$DEADLINE" ] && { log "refresh wait deadline"; break; }; sleep 120; done
  fi
done
log "refresh done: wkretrain_diag=$(ls results/inference_repro/weekly_retrain_diagonal/*.npz 2>/dev/null|wc -l) dann_diag=$(ls results/inference_repro/dann_fwd_w16_diagonal/*.npz 2>/dev/null|wc -l) w42_fwd=$(ls results/inference_repro/retrain_w42_fwd/*.npz 2>/dev/null|wc -l)"

############ PHASE 3: recompute MEDIC maintenance with the CORRECT (new) oracle ############
log "PHASE3: recomputing MEDIC maintenance with new-backbone oracle (RETRAIN_DIR=repro)"
MJ=$(sbatch --parsable slurm_files/repro/p3d_medic_w16.slurm 2>>"$ST")
if [[ "$MJ" =~ ^[0-9]+$ ]]; then
  while squeue -u "$USER" -h -j "$MJ" 2>/dev/null | grep -q .; do [ "$(date +%s)" -ge "$DEADLINE" ] && break; sleep 120; done
fi
log "MEDIC recompute done ($MJ)"

############ PHASE 4: rebuild fig5 + emit consolidated tab:maint numbers ############
log "PHASE4: rebuilding fig5 + consolidating tab:maint numbers on new backbone"
export CESNET_NORM_STATS=normalization_stats_clipmask.npz
export VAN_DIR=results/inference/cesnet_mm_repro_w16_vanilla
export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal
export RETRAIN_FWD_DIR=results/inference_repro/retrain_w42_fwd
export DANN_DIR=results/inference_repro/dann_fwd_w16_diagonal
export COTTA_DIR=results/inference_repro/week_16_cotta
$PY scripts/scratch/fig_maint_partial_repro.py >>"$ST" 2>&1 || log "fig5 partial build error (see log)"
# consolidated numbers table across every tab:maint row json we produced
$PY - >>"$ST" 2>&1 <<'PYEOF' || log "consolidation error"
import json,glob,numpy as np,os
ROOT='/home/anatbr/students/noamshakedc/da4etc'
def curve_dir(d):
    import numpy as np
    out={}
    van=ROOT+'/results/inference/cesnet_mm_repro_w16_vanilla'
    for w in range(17,53):
        p=f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz'
        if not os.path.exists(p): continue
        z=np.load(p); t,pr=z['true_labels'],z['pred_labels']
        N=180;f1=np.zeros(N)
        for c in range(N):
            tp=np.sum((t==c)&(pr==c));fp=np.sum((t!=c)&(pr==c));fn=np.sum((t==c)&(pr!=c))
            dd=2*tp+fp+fn;f1[c]=2*tp/dd if dd>0 else 0
        out[w]=float(f1.mean())
    return out
def wyfq(c):
    ws=sorted(c); wy=np.mean([c[w] for w in ws]); fq=np.mean([c[w] for w in ws if w>=41]); return wy,fq
pw=json.load(open(f'{ROOT}/results/critics/medic_fullrlls_maintenance_w16_repro.json'))['per_week']
rows={}
for k,lab in [('deployed','Static'),('medic','MEDIC-narrow'),('flat','MEDIC-wide'),('retrain','Retrain-weekly(json)')]:
    c={int(w):v for w,v in pw[k].items()}; rows[lab]=wyfq(c)
for d,lab in [('results/inference_repro/weekly_retrain_diagonal','Retrain-weekly(diag)'),
              ('results/inference_repro/dann_fwd_w16_diagonal','DANN'),
              ('results/inference_repro/week_16_cotta','CoTTA'),
              ('results/inference_repro/week_16_tent','TENT'),
              ('results/inference_repro/week_16_bnstats','AdaBN'),
              ('results/inference_repro/baseline_netttt_st_w16','Self-training'),
              ('results/inference_repro/baseline_droidevolver_w16','DroidEvolver++'),
              ('results/inference_repro/baseline_unialign_w16','UniAlign')]:
    c=curve_dir(d)
    if c: rows[lab]=wyfq(c)
for jf,lab in [('results/critics_repro/prototype_fewshot_maintenance_w16_repro.json','Prototype(we tried)'),
               ('results/critics_repro/openset_triggered_maintenance_w16_repro.json','Open-set(we tried)')]:
    try:
        j=json.load(open(f'{ROOT}/{jf}')); rows[lab]=(j.get('whole'),j.get('final_quarter'))
    except Exception as e: pass
# gap-closed vs REAL new oracle (diag), fallback json
dep=rows.get('Static'); orc=rows.get('Retrain-weekly(diag)') or rows.get('Retrain-weekly(json)')
print("\n=== tab:maint (NEW backbone) whole-year / final-quarter macro-F1 ===")
for lab,(wy,fq) in rows.items():
    gc=''
    if dep and orc and (orc[1]-dep[1]): gc=f"  gapFQ={100*(fq-dep[1])/(orc[1]-dep[1]):.0f}%"
    print(f"  {lab:22s} wy={wy:.3f} fq={fq:.3f}{gc}")
json.dump({k:{'whole':v[0],'fq':v[1]} for k,v in rows.items()}, open(f'{ROOT}/results/critics_repro/tabIII_consolidated.json','w'), indent=1)
print("-> results/critics_repro/tabIII_consolidated.json")
PYEOF
log "PHASE4 done -> figs_repro/fig_maintenance_p2_family_PARTIAL.png + results/critics_repro/tabIII_consolidated.json"

############ PHASE 5: submit wk1 + WF tracks with leftover overnight capacity ############
log "PHASE5: submitting wk1 + WF tracks (leftover capacity)"
submit slurm_files/repro/dann_fwd_w01.slurm "--partition=gpu-h100-killable --gres=gpu:1"
for wf in slurm_files/repro/wf_base_vanilla.slurm slurm_files/repro/wf_retrain_diagonal.slurm \
          slurm_files/repro/wf_dann_diagonal.slurm slurm_files/repro/wf_infer.slurm; do
  [ -f "$wf" ] && submit "$wf" ""
done
log "wk1 DANN + WF submitted where room allowed; driver entering idle-watch"

############ idle watch until deadline ############
while [ "$(date +%s)" -lt "$DEADLINE" ]; do sleep 600; done
log "driver reached deadline; final queue=$(qn). DONE."
echo "OVERNIGHT_DRIVER_COMPLETE"
