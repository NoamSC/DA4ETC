#!/usr/bin/env python
"""STICKY-FLAG counterfactual for tab:ablation (design claim main.tex:494-495).

The shipped MEDIC re-evaluates flags every week: an app is flagged only in the
specific weeks its RLLS residual exceeds tau, buys K labels only those weeks,
and the flag clears once the residual falls back (bought labels persist in the
bank for all later refits). This driver adds the missing counterfactual: STICKY
flags -- once app c is first flagged at week w0, it stays flagged for EVERY week
w >= w0 and buys K labels every subsequent week, whether or not its residual fell
back. Everything else (bank accumulation, cold balanced LR head, RLLS current-week
prior, repair, eval split, seeds) is identical to the full MEDIC-narrow arm.

Because it uses is_flagged() (which reads panel['R']/panel['Nt']) both for the
bank-accumulation loop AND for eval_split's current-week buys, we implement sticky
by rewriting a COPY of the RLLS-at-tau panel: for each app, from its first flagged
forward week onward we force R above THR (subject to the same Nt>=N_MIN present
gate), then rebuild flagged_weeks. So both stages see the sticky flags consistently.

Protocol matches scripts/scratch/tau0p10_ablation_detector_repro.py exactly:
FQ = weeks 41-52, all-180 macro-F1, W16 source, cold balanced LR head, RLLS
current-week prior (narrow), bought labels held out of eval, tau=0.10 on R_rlls.

SANITY GATE: reproduces the full-narrow anchor (expect FQ ~0.773, and its flag
count / label budget) before trusting the sticky number.

Writes ONLY results/critics_repro/ablation_sticky_flags.json (constraint: nothing
under results/critics/ or paper/ is touched).

RUN (CPU-only, cpu-killable NO gres):
  python scripts/scratch/tau0p10_sticky_flags_repro.py [--quick]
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
OUT = ROOT / 'results/critics_repro/ablation_sticky_flags.json'


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #
def build_rlls_tau_panel(bbse_panel, tau):
    """RLLS detection panel at label-free operating point tau on R_rlls, identical
    to medic_fullrlls_maintenance --tau_labelfree (Rsh = R_rlls - tau + THR; flagged
    iff Rsh>THR <=> R_rlls>tau)."""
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


def make_sticky_panel(rpanel):
    """STICKY transform of the re-evaluated RLLS-at-tau panel.

    For each app c whose flagged_weeks is nonempty, from its first flagged forward
    week w0 onward every forward week w>=w0 becomes flagged -- as long as the app is
    present (Nt>=N_MIN, the same present gate is_flagged already applies; a sticky
    flag cannot buy/repair an absent app anyway, eval_split requires >=15 present).

    Implemented by forcing R above THR on those (c,w) cells of a COPY, so that BOTH
    is_flagged (used by eval_split's current-week buys) and the bank-accumulation
    loop over flagged_weeks agree. Bank accumulation, prior, repair all identical.
    """
    R = rpanel['R'].copy()
    Nt = rpanel['Nt']; row_of = rpanel['row_of']; fwd = rpanel['fwd_all']
    FORCE = THR + 1.0                         # any value strictly > THR
    sticky_fw = {}
    for cc in range(N):
        fw = rpanel['flagged_weeks'][cc]
        if not fw:
            sticky_fw[cc] = []
            continue
        w0 = min(fw)
        stick = [w for w in fwd if w >= w0]   # cumulative-from-first-flag
        keep = []
        for w in stick:
            r = row_of[w]
            if Nt[r, cc] >= NMIN:             # keep present gate (repairability)
                R[r, cc] = FORCE
                keep.append(w)
        sticky_fw[cc] = keep
    panel = dict(R=R, Nt=Nt, row_of=row_of, fwd_all=fwd, flagged_weeks=sticky_fw)
    # sanity: is_flagged must agree with flagged_weeks on this panel
    for cc in range(N):
        rebuilt = [w for w in fwd if rc.is_flagged(panel, w, cc)]
        assert rebuilt == sticky_fw[cc], f'sticky mismatch class {cc}'
    nfl = sum(len(v) for v in sticky_fw.values())
    return panel, nfl


# --------------------------------------------------------------------------- #
# Worker (identical to medic_fullrlls_maintenance MEDIC-narrow arm)
# --------------------------------------------------------------------------- #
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


def labels_per_week(panel, fwd_weeks, K):
    """Actual labels this policy buys each forward week = current-week held shots
    over the repairable-flagged apps (eval_split), summed. This is the real budget
    (matches the harness's targeted_labels_per_week)."""
    per_wk = {}
    for u in fwd_weeks:
        _, _, _, _, shots = rc.eval_split(panel, u, K=K, seed=rc.SEL_SEED)
        per_wk[u] = int(sum(len(s) for s in shots.values()))
    return per_wk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=16)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()
    weeks = [42, 48] if args.quick else list(range(17, 53))
    eval_weeks = [42, 48] if args.quick else list(range(FQ, 53))
    fwd_weeks = list(range(REF + 1, 53))

    print(f'[cfg] tau={TAU} REF={REF} weeks {weeks[0]}..{weeks[-1]} FQ {FQ}..52 inf={INFDIR}', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    rpanel, nrlls = build_rlls_tau_panel(bbse, TAU)
    spanel, nsticky = make_sticky_panel(rpanel)
    print(f'[flags] RLLS@tau{TAU} re-eval={nrlls}  sticky(cumulative)={nsticky}  '
          f'(x{nsticky/nrlls:.2f})', flush=True)

    # RLLS validation split (rng 7, <=80/class) -- identical recipe everywhere.
    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    def fqm(cur):
        v = [cur[w] for w in eval_weeks if w in cur]
        return float(np.mean(v)) if v else float('nan')

    # --- label budgets (over forward weeks 17..52; harness convention) --------
    per_wk_full = labels_per_week(rpanel, fwd_weeks, rc.K)
    per_wk_stk = labels_per_week(spanel, fwd_weeks, rc.K)
    yr_full = int(sum(per_wk_full.values()))
    yr_stk = int(sum(per_wk_stk.values()))
    print(f'[budget] full-narrow labels/yr={yr_full}  sticky labels/yr={yr_stk}  '
          f'(x{yr_stk/yr_full:.2f})', flush=True)

    # === ANCHOR: full MEDIC-narrow (expect FQ ~0.773) ========================
    t0 = time.time()
    mpacks = pack_targeted(rpanel, weeks, ctx, K=rc.K)
    full = run_parallel(medic_worker, mpacks, args.n_jobs, Xval, yval,
                        args.head_max_iter, True)
    fq_full = fqm(full)
    print(f'[full  ] FQ={fq_full:.4f}  ({time.time()-t0:.0f}s)', flush=True)
    if not args.quick and abs(fq_full - 0.773) > 0.004:
        print(f'[FATAL] anchor {fq_full:.4f} != 0.773 (|d|>0.004). Aborting.', flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(ABORTED=True, fq_full=fq_full, tau=TAU, n_flags_rlls=int(nrlls)),
                  open(OUT, 'w'), indent=2)
        sys.exit(1)

    # === STICKY variant =======================================================
    t0 = time.time()
    spacks = pack_targeted(spanel, weeks, ctx, K=rc.K)
    sticky = run_parallel(medic_worker, spacks, args.n_jobs, Xval, yval,
                          args.head_max_iter, True)
    fq_stk = fqm(sticky)
    print(f'[sticky] FQ={fq_stk:.4f}  d={fq_stk-fq_full:+.4f}  ({time.time()-t0:.0f}s)', flush=True)

    # --- write ---------------------------------------------------------------
    out = dict(
        protocol='FQ 41-52, all-180 macro-F1, W16 source, cold balanced LR + RLLS '
                 'current-week prior (narrow), buys held out. tau=0.10 label-free '
                 'operating point on R_rlls. NEW wk16 backbone (clip+mask), inf=%s. '
                 'Sticky = flags held open once raised (cumulative from first flag, '
                 'present-gated), everything else identical to full narrow.' % INFDIR,
        tau=TAU,
        anchor=dict(
            full_narrow_fq=fq_full, n_flags_reeval=int(nrlls),
            labels_per_year_fwd=yr_full, labels_per_week_mean=yr_full / len(fwd_weeks),
            note='paper quotes ~44,200 labels/yr for MEDIC-narrow full arm',
        ),
        sticky=dict(
            fq=fq_stk, delta_vs_full=fq_stk - fq_full,
            n_flags_sticky=int(nsticky), flag_multiplier=nsticky / nrlls,
            labels_per_year_fwd=yr_stk, labels_per_week_mean=yr_stk / len(fwd_weeks),
            label_multiplier=yr_stk / yr_full,
            extra_labels_per_year=yr_stk - yr_full,
        ),
        weeks=weeks, eval_weeks=eval_weeks, fwd_weeks=fwd_weeks,
        per_week_fq=dict(full={str(w): full[w] for w in weeks if w in full},
                         sticky={str(w): sticky[w] for w in weeks if w in sticky}),
        per_week_labels=dict(full={str(w): per_wk_full[w] for w in fwd_weeks},
                             sticky={str(w): per_wk_stk[w] for w in fwd_weeks}),
    )
    # proposed latex row (paper style; not written to paper)
    d = fq_stk - fq_full
    ds = '$0.000$' if abs(d) < 0.0005 else f'${d:+.3f}$'
    out['proposed_latex_row'] = (
        f'\\quad flags held open once raised (sticky) & {fq_stk:.3f} & {ds} \\\\')
    verdict = 'worse' if d < -0.0005 else ('better' if d > 0.0005 else 'tied')
    out['proposed_latex_note'] = (
        f"Sticky buys {yr_stk:,} labels/yr vs the full arm's {yr_full:,} "
        f"(x{yr_stk/yr_full:.2f}); {verdict} FQ at strictly higher cost.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=2)
    print(f'[json] -> {OUT}', flush=True)

    print('\n==== STICKY-FLAG ablation @ tau=0.10 (FQ 41-52 all-180 macro-F1) ====')
    print(f'  full narrow (anchor)   FQ={fq_full:.4f}  flags={nrlls}  labels/yr={yr_full}')
    print(f'  sticky (held open)     FQ={fq_stk:.4f}  d={d:+.4f}  flags={nsticky}  labels/yr={yr_stk} (x{yr_stk/yr_full:.2f})')
    print(f'\n  proposed row: {out["proposed_latex_row"]}')
    print(f'  note: {out["proposed_latex_note"]}')


if __name__ == '__main__':
    main()
