#!/usr/bin/env python
"""ABLATION: isolate the value of MEDIC's "zero-recall / stopped-predicting
direct flag" (paper main.tex:492-493). Same tau=0.10 protocol as
tau0p10_ablation_detector_repro.py (which is the canonical Table IV harness).

INVESTIGATION FINDING (encoded in this script's logic):
  There is NO separate "direct zero-recall flag" union anywhere in the shipped
  pipeline. The flag set used by MEDIC-narrow is EXACTLY
      is_flagged(panel,w,c) == (R_rlls[w,c] > tau) AND (Ntrue[w,c] >= N_MIN=30)
  (repair_core.is_flagged, repair_core.py:126-131). Ntrue is the FULL-DATA
  GROUND-TRUTH per-(week,class) support -- i.e. "is application c genuinely
  present in this week's traffic", NOT "how many flows the model predicted as
  c". So the N_MIN gate does NOT suppress an app the model has stopped
  predicting: as long as the app is really there (Ntrue>=30) it can be flagged,
  and it is flagged iff its RLLS label-prior residual R_rlls crosses tau. A
  stopped-predicting app is therefore caught (if at all) purely through the RLLS
  residual, not through any dedicated direct-flag path.

COUNTERFACTUAL WE BUILD:
  "stopped-predicting" (zero-recall) flagged (week,class) = a flagged (w,c) where
  the FROZEN W16 model's recall of c on week w is <= REC_EPS (near-zero: the model
  has effectively stopped predicting c, or predicts almost none of c's true flows
  as c). We ablate exactly these flags: remove them from panel['flagged_weeks']
  so those disappeared apps are never repaired, and measure the FQ macro-F1 hit
  vs the full narrow arm. This quantifies how much of MEDIC-narrow's FQ score is
  actually attributable to catching (via RLLS) apps the model stopped predicting.

Protocol: FQ = weeks 41-52, all-180 macro-F1, W16 source, cold balanced LR head,
RLLS current-week prior (narrow), buys held out. tau=0.10 on R_rlls. NEW wk16
backbone. Identical to tau0p10_ablation_detector_repro's `full` arm.

Writes ONLY under results/critics_repro/. RUN (CPU-only, cpu-killable NO gres):
  python scripts/scratch/tau0p10_ablation_zero_recall_flag.py [--quick]
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))

INFDIR = 'results/inference/cesnet_mm_repro_w16_vanilla'
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / INFDIR))
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs_repro/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT / 'figs_repro/estimator_variants_cache.npz'))

import warnings; warnings.filterwarnings('ignore')
import repair_core as rc                        # noqa: E402
import labelprior_repair as LP                  # noqa: E402
import medic_prior_estimators as PE             # noqa: E402
import medic_fullrlls_maintenance as MF         # noqa: E402
from joblib import Parallel, delayed            # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; THR = rc.THR; NMIN = rc.N_MIN
TAU = 0.10
REC_EPS = 0.02        # frozen recall <= this => model has "stopped predicting" c
OUT = Path(os.environ.get('ABL_ZR_OUT',
           str(ROOT / 'results/critics_repro/ablation_zero_recall_flag.json')))


def build_rlls_tau_panel(bbse_panel, tau):
    """RLLS detection panel at fixed label-free operating point tau on R_rlls,
    identical to medic_fullrlls_maintenance --tau_labelfree and to the detector
    repro's build_rlls_tau_panel."""
    est = os.environ['MEDIC_EST_CACHE']
    c = np.load(est)
    wn = c['week_nums'].astype(int); R = c['R_rlls']
    row_of = {int(wn[i]): i for i in range(len(wn))}
    Nt = np.zeros_like(R)
    for i, w in enumerate(wn):
        if int(w) in bbse_panel['row_of']:
            Nt[i] = bbse_panel['Nt'][bbse_panel['row_of'][int(w)]]
    fwd = sorted(w for w in wn if w > REF and w in row_of)
    Rsh = R - tau + THR
    panel = dict(R=Rsh, Nt=Nt, row_of=row_of, fwd_all=fwd)
    panel['flagged_weeks'] = {cc: [w for w in fwd if rc.is_flagged(panel, w, cc)]
                              for cc in range(N)}
    nfl = sum(len(v) for v in panel['flagged_weeks'].values())
    return panel, nfl


def frozen_recall_table():
    """Per-(week,class) frozen-W16 recall + predicted-as-c count on the FULL week
    file (pred_labels / true_labels), for every forward week. recall[w][c] = frac
    of true-c flows the frozen model predicts as c; npred[w][c] = #flows predicted
    as c. Zero-recall app == the model has effectively stopped predicting c."""
    rec, npred, ntrue = {}, {}, {}
    for w in range(REF + 1, 53):
        f = ROOT / INFDIR / f'WEEK-2022-{w:02d}.npz'
        if not f.exists():
            continue
        d = np.load(f)
        t, p = d['true_labels'], d['pred_labels']
        rc_w = np.full(N, np.nan); np_w = np.zeros(N, int); nt_w = np.zeros(N, int)
        for cc in range(N):
            tm = t == cc
            nt = int(tm.sum())
            nt_w[cc] = nt
            np_w[cc] = int((p == cc).sum())
            if nt > 0:
                rc_w[cc] = float(((p == cc) & tm).sum()) / nt
        rec[w] = rc_w; npred[w] = np_w; ntrue[w] = nt_w
    return rec, npred, ntrue


def classify_flags(panel, rec):
    """Split panel flags into zero-recall (stopped-predicting) vs the rest, using
    the frozen recall table. Returns (zero_recall_set, stats)."""
    zr = {}          # (w,c) pairs that are flagged AND frozen-recall<=REC_EPS
    n_flag = 0
    for cc in range(N):
        for w in panel['flagged_weeks'][cc]:
            n_flag += 1
            r = rec.get(w, np.full(N, np.nan))[cc]
            if np.isfinite(r) and r <= REC_EPS:
                zr[(w, cc)] = float(r)
    return zr


def ablate_zero_recall(panel, zr):
    """Return a copy of panel with zero-recall flags removed from flagged_weeks
    ONLY (used for reporting flag counts and for the historical-bank loop in
    prep_targeted). The eval-side (current-week held shots) is handled separately
    in prep_targeted_ablated so the held-out EVAL ROWS stay byte-identical to the
    full arm and the delta is apples-to-apples."""
    fw = {cc: [w for w in panel['flagged_weeks'][cc] if (w, cc) not in zr]
          for cc in range(N)}
    ab = dict(panel, flagged_weeks=fw)
    return ab


def prep_targeted_ablated(full_panel, abl_panel, zr, w, bank_f, bank_idx,
                          src_by_class, K=rc.K, head_cap=rc.HEAD_CAP, seed=rc.SEL_SEED):
    """MEDIC-narrow prep for the ablation. Held-out EVAL rows are computed from the
    FULL panel (identical to the full arm -> same eval set). But a zero-recall
    (w,c) is NOT repaired: its historical paid shots are dropped (abl_panel's
    flagged_weeks) AND its current-week held shots, while still removed from eval
    (leakage-safe), are NOT added to the training bank. So those disappeared apps
    go unrepaired, everything else identical to the full arm."""
    # eval split from the FULL panel -> identical held mask & eval rows as full arm
    emb_e, lab_e, held, repairable, shots = rc.eval_split(full_panel, w, K, seed)
    Xb, yb = rc._source_rows(src_by_class, bank_f, head_cap, seed)
    # accumulated historical paid bank, using the ABLATED flagged_weeks
    fw = abl_panel['flagged_weeks']
    for cc in range(N):
        rows = []
        for u in fw[cc]:
            if u >= w:
                break
            ii = bank_idx.get((u, cc))
            if ii is None or len(ii) == 0:
                continue
            r2 = np.random.RandomState((cc * 1000 + u) % (2**31))
            sel = ii[r2.choice(len(ii), min(K, len(ii)), replace=False)]
            rows.append(sel)
        if rows:
            sel = np.concatenate(rows)
            Xb.append(bank_f[sel]); yb.append(np.full(len(sel), cc))
    # current-week held shots: add to bank ONLY if (w,c) is NOT a zero-recall flag
    for c, sidx in shots.items():
        if (w, c) in zr:
            continue                       # disappeared app -> do not repair this week
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))


def medic_worker(pack, Xval, yval, max_iter, use_prior=True):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    if not use_prior:
        return w, float(LP.eval_with_prior(clf, Xe, ye))
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = PE.estimate_priors(clf, Xval, yval, Xe)['rlls']
    return w, float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis))


def run_parallel(worker, packs, n_jobs, *wargs):
    res = Parallel(n_jobs=n_jobs, backend='loky')(delayed(worker)(p, *wargs) for p in packs)
    return {w: v for w, v in res}


def pack_targeted(panel, weeks, ctx, K=rc.K):
    return [MF.pack_of(rc.prep_targeted(panel, w, ctx['bank_f'], ctx['bank_idx'],
                                        ctx['src_by_class'], K=K, seed=rc.SEL_SEED))
            for w in weeks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=16)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()
    weeks = [42, 48] if args.quick else list(range(17, 53))
    eval_weeks = [42, 48] if args.quick else list(range(FQ, 53))

    print(f'[cfg] tau={TAU} REF={REF} weeks {weeks[0]}..{weeks[-1]} FQ {FQ}..52 '
          f'REC_EPS={REC_EPS} inf={INFDIR}', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    rpanel, nrlls = build_rlls_tau_panel(bbse, TAU)
    print(f'[flags] RLLS@tau{TAU} total flags = {nrlls}', flush=True)

    # ---- frozen recall table + classify zero-recall flags ------------------
    rec, npred, ntrue = frozen_recall_table()
    zr = classify_flags(rpanel, rec)
    zr_apps = sorted(set(cc for (_, cc) in zr))
    print(f'[zero-recall] {len(zr)} of {nrlls} flags are stopped-predicting '
          f'(frozen recall<= {REC_EPS}); across {len(zr_apps)} distinct apps', flush=True)
    # how many of those fall in the FQ eval weeks
    zr_fq = {k: v for k, v in zr.items() if k[0] >= FQ}
    print(f'[zero-recall] {len(zr_fq)} of those flags land in FQ weeks {FQ}..52 '
          f'({len(set(c for _,c in zr_fq))} distinct apps)', flush=True)

    apanel = ablate_zero_recall(rpanel, zr)
    n_ab = sum(len(v) for v in apanel['flagged_weeks'].values())
    print(f'[ablation] panel after removing zero-recall flags: {n_ab} flags '
          f'(removed {nrlls - n_ab})', flush=True)

    # ---- RLLS validation split (rng 7, <=80/class) -------------------------
    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    def fqm(cur):
        v = [cur[w] for w in eval_weeks if w in cur]
        return float(np.mean(v)) if v else float('nan')

    # ---- (0) FULL narrow -- SANITY ANCHOR (must be ~0.773) -----------------
    t0 = time.time()
    mpacks = pack_targeted(rpanel, weeks, ctx, K=10)
    full = run_parallel(medic_worker, mpacks, args.n_jobs, Xval, yval,
                        args.head_max_iter, True)
    fq_full = fqm(full)
    print(f'[full   ] FQ={fq_full:.4f}  ({time.time()-t0:.0f}s)', flush=True)
    anchor_ok = args.quick or abs(fq_full - 0.773) <= 0.004
    if not anchor_ok:
        print(f'[FATAL] anchor {fq_full:.4f} != 0.773 (|d|>0.004). Aborting.', flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(ABORTED=True, fq_full=fq_full, tau=TAU), open(OUT, 'w'), indent=2)
        sys.exit(1)
    del mpacks

    # ---- (1) ABLATION: no zero-recall flag ---------------------------------
    # Eval rows identical to full (from rpanel); zero-recall (w,c) unrepaired in
    # BOTH the historical bank and the current-week paid path.
    t0 = time.time()
    apacks = [MF.pack_of(prep_targeted_ablated(rpanel, apanel, zr, w, ctx['bank_f'],
                                               ctx['bank_idx'], ctx['src_by_class'], K=10))
              for w in weeks]
    abl = run_parallel(medic_worker, apacks, args.n_jobs, Xval, yval,
                       args.head_max_iter, True)
    fq_abl = fqm(abl)
    print(f'[no-zr  ] FQ={fq_abl:.4f}  d={fq_abl-fq_full:+.4f}  ({time.time()-t0:.0f}s)',
          flush=True)
    del apacks

    # ---- write ------------------------------------------------------------
    zr_records = []
    for (w, cc), r in sorted(zr.items()):
        zr_records.append(dict(week=int(w), cls=int(cc), frozen_recall=float(r),
                               n_pred_as_c=int(npred.get(w, np.zeros(N))[cc]),
                               n_true=int(ntrue.get(w, np.zeros(N))[cc]),
                               in_fq=bool(w >= FQ)))
    out = dict(
        finding=('No separate direct zero-recall flag is implemented. The shipped '
                 'flag set is is_flagged=(R_rlls>tau AND Ntrue>=N_MIN); Ntrue is '
                 'ground-truth support so the N_MIN gate does NOT suppress '
                 'stopped-predicting apps. Stopped-predicting apps are caught only '
                 'via the RLLS label-prior residual. This ablation removes flags '
                 'whose frozen-W16 recall<=REC_EPS to measure that path.'),
        implemented_separately=False,
        evidence='scripts/analysis/repair_core.py:126-131 (is_flagged); '
                 'Ntrue=Ntrue in figs_repro/isolation_scores_cache.npz (ground-truth '
                 'support, not predicted flows).',
        protocol='FQ 41-52, all-180 macro-F1, W16 source, cold balanced LR + RLLS '
                 'prior; buys held out. tau=0.10 on R_rlls. NEW wk16 backbone. '
                 'inf=%s' % INFDIR,
        tau=TAU, rec_eps=REC_EPS, n_flags_rlls=int(nrlls),
        n_zero_recall_flags=len(zr), n_zero_recall_flags_in_fq=len(zr_fq),
        n_zero_recall_apps=len(zr_apps),
        n_zero_recall_apps_in_fq=len(set(c for _, c in zr_fq)),
        n_flags_after_ablation=int(n_ab),
        full_medic_narrow_fq=fq_full,
        ablation_no_zero_recall_flag_fq=fq_abl,
        delta_vs_full=fq_abl - fq_full,
        anchor_ok=bool(anchor_ok),
        weeks=weeks, eval_weeks=eval_weeks,
        zero_recall_flags=zr_records,
        per_week_full={str(w): full[w] for w in weeks if w in full},
        per_week_ablation={str(w): abl[w] for w in weeks if w in abl},
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=2)
    print(f'[json] -> {OUT}', flush=True)

    print('\n==== zero-recall direct-flag ablation @ tau=0.10 ====')
    print(f'  full MEDIC-narrow FQ            {fq_full:.4f}   (anchor, expect ~0.773)')
    print(f'  - no zero-recall direct flag    {fq_abl:.4f}   d={fq_abl-fq_full:+.4f}')
    print(f'  zero-recall flags removed: {len(zr)} (of {nrlls}); {len(zr_fq)} in FQ; '
          f'{len(zr_apps)} apps ({len(set(c for _,c in zr_fq))} in FQ)')
    print(f'  proposed row:  \\quad no direct zero-recall flag & {fq_abl:.3f} & '
          f'${fq_abl-fq_full:+.3f}$ \\\\')


if __name__ == '__main__':
    main()
