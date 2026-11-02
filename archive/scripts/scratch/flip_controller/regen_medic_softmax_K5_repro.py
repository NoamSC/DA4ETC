#!/usr/bin/env python
"""Regenerate per-FLOW softmax dumps for the SHIPPED repro MEDIC curves that back
the flip-controller backtest, so the label-free controllers have per-flow signals.

K=5 VARIANT: narrow MEDIC uses K=5 (vs K=2 in regen_medic_softmax_repro.py).

Two streams, reproduced with the EXACT machinery + panels of the shipped drivers:

  * MEDIC-narrow = k2_config_decision_repro.py 'BBSE+accum' (but K=5)
      packs_acc(bpanel) + AB.medic_worker_bbseprior
      (BBSE-countmatched detection panel + BBSE-hard current-week prior, K=5, tau=0.22)
      shipped K5 curve: whole 0.7883 / FQ 0.7569  (results/critics_repro/k5_gate_repro.json row "5")

  * MEDIC-wide  = wide_allocation_ablation_repro.py 'flat_bbse_pred'  (unchanged)
      FP.prep + FB.make_bbse_buy(pi_bbse, by_pred=True) + cold LR head (no prior adj)
      shipped curve: whole 0.8085 / FQ 0.7856 / w17 0.8716

For each week we dump y_eval (true), pred, and the per-flow adjusted-softmax
(180-dim, argmax == pred by construction) under keys
  medic_true_W / medic_pred_W / medic_softmax_W   (narrow, K=5)
  flat_true_W  / flat_pred_W  / flat_softmax_W    (wide)
matching the layout the flip harness (streams.load_medic_week) already expects.

Output: results/critics_repro/flip/perapp/medic_softmax_K5degraded_wide.npz

RUN (CPU-only; cpu-killable, NO --gres):
  export CESNET_NORM_STATS=normalization_stats_clipmask.npz
  export REPAIR_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
  export JR_REF_WEEK=16
  export JR_PANEL=$PWD/figs_repro/isolation_scores_cache.npz
  export MEDIC_EST_CACHE=$PWD/figs_repro/estimator_variants_cache.npz
  export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal
  python scripts/scratch/flip_controller/regen_medic_softmax_K5_repro.py
"""
import os, sys, time, json
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
sys.path.insert(0, str(ROOT / 'scripts/scratch'))

# --- shipped repro env (identical to the two drivers' slurm) -----------------
os.environ.setdefault('CESNET_NORM_STATS', 'normalization_stats_clipmask.npz')
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'))
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs_repro/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT / 'figs_repro/estimator_variants_cache.npz'))
os.environ.setdefault('RETRAIN_DIR', 'results/inference_repro/weekly_retrain_diagonal')

import warnings; warnings.filterwarnings('ignore')
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

import repair_core as rc
import labelprior_repair as LP
import medic_fullrlls_maintenance as MF
import joint_repair_allflagged as jr
import tau0p22_K2_ablation_repro as AB          # narrow panels + workers
import flat_bbse_repair as FB                    # wide machinery
import flat_perapp_repair as FP

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START
TAU = 0.22; K = 5
CLS = np.arange(N)
WEEKS = list(range(17, 53))
EVAL = list(range(FQ, 53))
NJ = int(os.environ.get('FLIP_NJOBS', '14'))
MAXIT = 200
OUT = ROOT / 'results/critics_repro/flip/perapp/medic_softmax_K5degraded_wide.npz'


def _fq(cur):  return float(np.mean([cur[w] for w in EVAL if w in cur]))
def _whole(cur): return float(np.mean([cur[w] for w in WEEKS if w in cur]))


# --------------------------------------------------------------------------- #
# NARROW worker: MEDIC head + BBSE-hard prior, WITH per-flow softmax dump.
# Byte-identical to AB.medic_worker_bbseprior except it also returns preds/proba.
# --------------------------------------------------------------------------- #
def narrow_worker_dump(pack, Xval, yval, max_iter):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = LP.bbse_target_prior(clf, Xval, yval, Xe, clf.classes_.astype(int))
    f1, yt, pr, sm = LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis,
                                        return_preds=True, return_proba=True)
    return w, float(f1), yt.astype(np.int32), pr.astype(np.int32), sm.astype(np.float32)


# --------------------------------------------------------------------------- #
# WIDE worker: cold balanced LR head, NO prior adjustment (argmax of predict),
# WITH per-flow softmax dump. Byte-identical F1 to rc.fit_eval_lr; softmax =
# clf.predict_proba scattered to 180-dim, argmax == pred by construction.
# --------------------------------------------------------------------------- #
def wide_worker_dump(payload, max_iter):
    w, Xb, yb, Xe, ye, _ = payload
    clf = LogisticRegression(max_iter=max_iter, C=1.0, class_weight='balanced',
                             solver='lbfgs', n_jobs=1).fit(Xb, yb)
    classes = clf.classes_.astype(int)
    proba_local = clf.predict_proba(Xe)             # (n, n_present)
    pred_local = np.argmax(proba_local, axis=1)
    pred = classes[pred_local]
    f1 = jr.macro_f1_all(ye, pred, CLS)
    sm = np.zeros((len(pred), N), dtype=np.float32)
    sm[:, classes] = proba_local.astype(np.float32)
    return w, float(f1), np.asarray(ye).astype(np.int32), pred.astype(np.int32), sm


def main():
    dump = {}
    t_all = time.time()

    # ==================== NARROW (k2 BBSE+accum, K=5) =====================
    print('[ctx] building narrow context ...', flush=True); t0 = time.time()
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    rpanel, nrlls = AB.build_rlls_tau_panel(bbse, TAU)
    bpanel, nbm, bthr = AB.build_bbse_countmatched_panel(bbse, nrlls)
    print(f'[flags] RLLS@tau{TAU}={nrlls} BBSE-cm={nbm} ({time.time()-t0:.0f}s)', flush=True)

    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for c in np.unique(slab):
        ii = np.where(slab == c)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    # packs_acc(bpanel) -- EXACTLY k2_config_decision_repro.packs_acc
    npacks = [MF.pack_of(rc.prep_targeted(bpanel, w, ctx['bank_f'], ctx['bank_idx'],
                                          ctx['src_by_class'], K=K, seed=rc.SEL_SEED))
              for w in WEEKS]
    t0 = time.time()
    nres = Parallel(n_jobs=NJ, backend='loky')(
        delayed(narrow_worker_dump)(p, Xval, yval, MAXIT) for p in npacks)
    narrow_curve = {}
    for w, f1, yt, pr, sm in nres:
        narrow_curve[w] = f1
        dump[f'medic_true_{w}'] = yt
        dump[f'medic_pred_{w}'] = pr
        dump[f'medic_softmax_{w}'] = sm
    print(f'[narrow] whole={_whole(narrow_curve):.4f} FQ={_fq(narrow_curve):.4f} '
          f'w17={narrow_curve[17]:.4f} ({time.time()-t0:.0f}s)', flush=True)
    del npacks, nres

    # ==================== WIDE (flat_bbse_pred) ===========================
    print('[wide] building cache + BBSE buys ...', flush=True); t0 = time.time()
    allw = sorted(set([REF] + list(range(REF, 53))))
    cache = FP.build_cache(allw)
    pred_by_week = {w: FB.frozen_preds(w) for w in allw}
    true_ref = cache[REF][1]; pred_ref = pred_by_week[REF]
    pi_bbse = {w: FB.bbse_prior(true_ref, pred_ref, pred_by_week[w]) for w in allw}
    buy_fn = FB.make_bbse_buy(pi_bbse, True, pred_by_week)   # by_pred=True -> flat_bbse_pred
    wpayloads = [FP.prep(cache, w, buy_fn, FB.BUDGET, FB.HEAD_CAP, FB.SEL_SEED,
                         FB.HEAD_SEED)[0] for w in WEEKS]
    print(f'[wide] prepped ({time.time()-t0:.0f}s)', flush=True); t0 = time.time()
    wres = Parallel(n_jobs=NJ, backend='loky')(
        delayed(wide_worker_dump)(p, MAXIT) for p in wpayloads)
    wide_curve = {}
    for w, f1, yt, pr, sm in wres:
        wide_curve[w] = f1
        dump[f'flat_true_{w}'] = yt
        dump[f'flat_pred_{w}'] = pr
        dump[f'flat_softmax_{w}'] = sm
    print(f'[wide] whole={_whole(wide_curve):.4f} FQ={_fq(wide_curve):.4f} '
          f'w17={wide_curve[17]:.4f} ({time.time()-t0:.0f}s)', flush=True)

    # ==================== write + verify ==================================
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, weeks=np.array(WEEKS), fq_start=FQ, **dump)
    print(f'[npz] -> {OUT}  ({len(dump)//3} arm-weeks x3)', flush=True)

    # recompute F1 straight from dumped preds (independent of returned f1)
    def curve_from_dump(pfx):
        c = {}
        for w in WEEKS:
            k = f'{pfx}_true_{w}'
            if k in dump:
                c[w] = float(jr.macro_f1_all(dump[k], dump[f'{pfx}_pred_{w}'], CLS))
        return c
    nc = curve_from_dump('medic'); wc = curve_from_dump('flat')
    report = dict(
        out=str(OUT),
        narrow=dict(whole=_whole(nc), fq=_fq(nc), w17=nc.get(17),
                    ship_whole=0.7883, ship_fq=0.7569),
        wide=dict(whole=_whole(wc), fq=_fq(wc), w17=wc.get(17),
                  ship_whole=0.8085, ship_fq=0.7856, ship_w17=0.8716),
        per_week_narrow={str(w): nc[w] for w in WEEKS if w in nc},
        per_week_wide={str(w): wc[w] for w in WEEKS if w in wc},
    )
    print('\n=== VERIFY (dumped-pred F1 vs shipped curve) ===')
    d = report['narrow']
    print(f'  narrow whole {d["whole"]:.4f} (ship {d["ship_whole"]:.4f}, '
          f'd={d["whole"]-d["ship_whole"]:+.4f})  FQ {d["fq"]:.4f} '
          f'(ship {d["ship_fq"]:.4f}, d={d["fq"]-d["ship_fq"]:+.4f})')
    d = report['wide']
    print(f'  wide   whole {d["whole"]:.4f} (ship {d["ship_whole"]:.4f}, '
          f'd={d["whole"]-d["ship_whole"]:+.4f})  FQ {d["fq"]:.4f} '
          f'(ship {d["ship_fq"]:.4f}, d={d["fq"]-d["ship_fq"]:+.4f})  '
          f'w17 {d["w17"]:.4f} (ship {d["ship_w17"]:.4f})')
    json.dump(report, open(ROOT / 'results/critics_repro/flip/perapp/medic_softmax_K5degraded_wide_verify.json', 'w'),
              indent=2)
    print(f'\n[done] total {time.time()-t_all:.0f}s', flush=True)


if __name__ == '__main__':
    main()
