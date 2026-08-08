#!/usr/bin/env python
"""(#4) CANONICAL MEDIC (full-RLLS) MAINTENANCE CURVE, one source regime.

Per-week (17-52 for W16, 2-52 for W1) all-180 macro-F1 for four arms:
  deployed  - frozen source model argmax (P2 p2() on the vanilla subsample)
  medic     - full-RLLS MEDIC: RLLS-detect flags (count-calibrated to BBSE) +
              cold-refit balanced LR head on the accumulating targeted bank +
              RLLS current-week label-prior logit adjustment
              (== rlls_full_medic.py rlls_detect_rlls_prior arm, per week)
  flat      - flat reference: cold balanced LR head on the random-buy forgetting
              bank, no prior correction (flat gets the current-week prior for free)
  retrain   - weekly-retrain ORACLE ceiling (model trained on week w, eval week w),
              frozen-inference P2 (regime-independent: results/inference/weekly_retrain_diagonal)

Two source regimes are selected by env vars (set by the caller / slurm), identical
to the joint_repair_allflagged convention:
  W16:  REPAIR_INF_DIR=results/inference_auditfix/week_16_vanilla_bs64  JR_REF_WEEK=16
        JR_PANEL=figs/isolation_w16/isolation_scores_cache.npz
        JR_THR=0.21595234348064105
        MEDIC_EST_CACHE=figs/isolation_w16/estimator_variants_cache.npz
  W1:   REPAIR_INF_DIR=results/inference_auditfix/week_1_vanilla_bs64   JR_REF_WEEK=1
        JR_PANEL=figs/isolation/isolation_scores_cache.npz
        JR_THR=0.3536258632788629
        MEDIC_EST_CACHE=figs/isolation/estimator_variants_cache.npz

MEDIC and flat use the repair_core held-out-current-week eval (LR head, macro_f1_all).
deployed and retrain use frozen-inference p2() on the vanilla embedding subsample.
These are the established conventions (rlls_full_medic.py + fig_maintenance_p2.py).

PERF: the multi-GB bank is indexed ONCE in the MAIN process; only small per-week
packs cross into loky workers (jumpstay/labelprior pattern). Never pickle ctx.

OUT: results/critics/medic_fullrlls_maintenance_{tag}.json  (per-week curves)
RUN (CPU-only, slurm cpu-killable, NO gres):
  python scripts/analysis/medic_fullrlls_maintenance.py --tag w16 [--quick]
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))

# The caller MUST have exported REPAIR_INF_DIR / JR_REF_WEEK / JR_PANEL / JR_THR
# before this module (and hence repair_core -> joint_repair_allflagged) imports.
# We only *default* to W16 so a bare run still works.
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'))
os.environ.setdefault('JR_REF_WEEK', '16')

import repair_core as rc                       # noqa: E402
import labelprior_repair as LP                 # noqa: E402
import medic_prior_estimators as PE            # noqa: E402
import joint_repair_allflagged as jr           # noqa: E402
from joblib import Parallel, delayed           # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; THR = rc.THR; NMIN = rc.N_MIN
CLS = np.arange(N)
RETRAIN_DIR = os.environ.get('RETRAIN_DIR', 'results/inference/weekly_retrain_diagonal')  # regime-independent oracle; env-overridable so repro uses the NEW-backbone diagonal


# --------------------------------------------------------------------------- #
# RLLS-detect panel: threshold R_rlls, calibrated to fire the SAME total count as
# the shipped BBSE panel over forward weeks. Verbatim logic of rlls_full_medic
# build_rlls_panel, but Ntrue is taken from the BBSE panel (bbse['Nt']) so it
# works for the W1 estimator cache too (which lacks its own Ntrue/F1_true).
# --------------------------------------------------------------------------- #
def build_rlls_panel(bbse_panel, match_count):
    est = os.environ.get('MEDIC_EST_CACHE',
                         str(ROOT / 'figs/isolation_w16/estimator_variants_cache.npz'))
    c = np.load(est)
    wn = c['week_nums'].astype(int); R = c['R_rlls']
    row_of = {int(wn[i]): i for i in range(len(wn))}
    # Ntrue aligned to the estimator-cache row order, sourced from the BBSE panel.
    Nt = np.zeros_like(R)
    for i, w in enumerate(wn):
        if int(w) in bbse_panel['row_of']:
            Nt[i] = bbse_panel['Nt'][bbse_panel['row_of'][int(w)]]
    fwd = sorted(w for w in wn if w > REF and w in row_of)
    cands = [R[row_of[w], cc] for w in fwd for cc in range(N)
             if Nt[row_of[w], cc] >= NMIN and np.isfinite(R[row_of[w], cc])]
    cands.sort(reverse=True)
    thr = cands[min(match_count, len(cands)) - 1]
    Rsh = R - thr + THR                        # is_flagged: Rsh>THR <=> R>thr
    panel = dict(R=Rsh, Nt=Nt, row_of=row_of, fwd_all=fwd)
    panel['flagged_weeks'] = {cc: [w for w in fwd if rc.is_flagged(panel, w, cc)]
                              for cc in range(N)}
    nfl = sum(len(v) for v in panel['flagged_weeks'].values())
    return panel, nfl, thr


# --------------------------------------------------------------------------- #
# Frozen-inference P2 (deployed + retrain oracle). Uses the regime's own vanilla
# subsample indices for row alignment.
# --------------------------------------------------------------------------- #
def p2(true, pred):
    f1 = np.zeros(N)
    for cc in range(N):
        tm, pm = true == cc, pred == cc
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[cc] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def frozen_curve(dirname, weeks, van_dir):
    """P2 per week on the regime's vanilla embedding subsample."""
    out = {}
    for w in weeks:
        p = ROOT / dirname / f'WEEK-2022-{w:02d}.npz'
        vp = ROOT / van_dir / f'WEEK-2022-{w:02d}.npz'
        if not p.exists() or not vp.exists():
            continue
        v = np.load(vp); sub = v['embedding_indices']; t_v = v['true_labels']
        d = np.load(p); t, pr = d['true_labels'], d['pred_labels']
        if len(t) == len(t_v) and np.array_equal(t, t_v):
            t, pr = t[sub], pr[sub]
        else:
            # unaligned -> full-file (should not happen; both are 211458 full-week)
            pass
        out[w] = p2(t, pr)
    return out


# --------------------------------------------------------------------------- #
# MEDIC (full-RLLS) + flat workers. Small packs only.
# --------------------------------------------------------------------------- #
def medic_worker(pack, Xval, yval, max_iter, dump_preds=False):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = PE.estimate_priors(clf, Xval, yval, Xe)['rlls']
    if dump_preds:
        f1, yt, pr, sm = LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis,
                                            return_preds=True, return_proba=True)
        return w, float(f1), yt.astype(np.int32), pr.astype(np.int32), sm
    return w, float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis))


def flat_worker(pack, max_iter, dump_preds=False):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    if dump_preds:
        f1, yt, pr, sm = LP.eval_with_prior(clf, Xe, ye, return_preds=True,
                                            return_proba=True)
        return w, float(f1), yt.astype(np.int32), pr.astype(np.int32), sm
    return w, float(LP.eval_with_prior(clf, Xe, ye))     # no prior corr


def pack_of(payload):
    w, Xb, yb, Xe, ye, _ = payload
    return dict(w=w, Xb=Xb.astype(np.float32), yb=yb.astype(np.int64),
                Xe=Xe.astype(np.float32), ye=ye.astype(np.int64))


def combine_figure():
    """Two-panel (W1 | W16) combined maintenance figure from the two JSONs.
    Runs after both regimes finish (invoked with --combine)."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    STYLE = {'deployed': dict(label='Do nothing (frozen)', color='#c0392b', lw=1.8),
             'flat': dict(label='MEDIC-wide (ours)', color='#16a085', lw=1.6),
             'medic': dict(label='MEDIC-narrow (ours)', color='#145a32', lw=2.2,
                           marker='o', ms=3),
             'retrain': dict(label='Retrain weekly (oracle)', color='#95a5a6',
                             ls='--', lw=1.4)}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, tag, title in ((axes[0], 'w1', 'W1 source (WEEK-2022-01)'),
                           (axes[1], 'w16', 'W16 source (WEEK-2022-16)')):
        p = ROOT / f'results/critics/medic_fullrlls_maintenance_{tag}.json'
        if not p.exists():
            ax.set_title(f'{title}\n(missing json)'); continue
        d = json.load(open(p)); pw = d['per_week']
        for arm in ('retrain', 'deployed', 'flat', 'medic'):
            if arm not in pw:
                continue
            ws = sorted(int(w) for w in pw[arm])
            ax.plot(ws, [pw[arm][str(w)] for w in ws], **STYLE[arm])
        ax.set_title(title); ax.set_xlabel('Week of 2022'); ax.grid(alpha=0.3)
    axes[0].set_ylabel('Macro-$F_1$ (180 applications)')
    axes[1].legend(fontsize=8, loc='lower left', framealpha=0.9)
    plt.tight_layout()
    (ROOT / 'figs/critics').mkdir(parents=True, exist_ok=True)
    outp = ROOT / 'figs/critics/fig_medic_fullrlls_maintenance.png'
    fig.savefig(outp, dpi=200)
    print(f'[fig] -> {outp}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--combine', action='store_true',
                    help='build the two-panel figure from both regime JSONs and exit')
    ap.add_argument('--tag', choices=['w16', 'w1'])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=14)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--seed', type=int, default=rc.SEL_SEED,
                    help='reseed the buy/bank sampling for BOTH prep_targeted '
                         '(seed=) and prep_flat (sel_seed=). Default == SEL_SEED '
                         '(42) so the anchor stays bit-identical.')
    ap.add_argument('--K', type=int, default=None,
                    help='paid shots per flagged (class,week) for MEDIC-narrow. '
                         'Default None keeps repair_core.K (10). Set to reposition '
                         'the narrow operating point (e.g. 2 for the scarce regime).')
    ap.add_argument('--tau_labelfree', type=float, default=None,
                    help='EXPERIMENT B: substitute a LABEL-FREE detection '
                         'threshold (on the RLLS statistic R_rlls) for the '
                         'hindsight thr_rlls used by the MEDIC-narrow arm. Does '
                         'NOT disturb the hindsight default when unset.')
    ap.add_argument('--out_suffix', default='',
                    help='append to the output json filename (per-seed / per-tau '
                         'runs so they do not clobber the canonical json).')
    # ---- E5: label-noise sensitivity of the MEDIC-narrow paid bank ---------- #
    ap.add_argument('--noise_frac', type=float, default=0.0,
                    help='E5: fraction of BOUGHT labels corrupted at purchase '
                         'time (they stay corrupted in the bank forever). '
                         '0.0 (default) leaves everything byte-identical.')
    ap.add_argument('--noise_mode', choices=['uniform', 'confusion'],
                    default='uniform',
                    help='E5: uniform = random different class; confusion = '
                         'sampled from the frozen model reference-week '
                         'confusion row of the true class.')
    ap.add_argument('--noise_seed', type=int, default=0,
                    help='E5: seed of the corruption RNG (per (class,week)).')
    ap.add_argument('--out_dir', default=None,
                    help='E5: write the output json under this dir instead of '
                         'results/critics/ (never clobbers the canonical json).')
    ap.add_argument('--medic_only', action='store_true',
                    help='E5: compute only the MEDIC-narrow arm (skip flat / '
                         'deployed / retrain) to keep sweep runs cheap.')
    ap.add_argument('--dump_preds', action='store_true',
                    help='Table-V error bars: also save per-week per-flow '
                         '(true,pred) arrays for the medic + flat arms so the '
                         'eval set can be bootstrapped. Scalars are unchanged; '
                         'writes results/critics/table5_preds_{tag}_seed{seed}.npz.')
    ap.add_argument('--preds_out', default=None,
                    help='explicit output path for the --dump_preds npz (overrides '
                         'the default results/critics/table5_preds_{tag}_seed{seed}.'
                         'npz). Use to add clearly-named softmax dumps without '
                         'clobbering the canonical seed42 npz.')
    args = ap.parse_args()

    if args.K is not None:
        rc.K = args.K
        print(f'[cfg] MEDIC-narrow K overridden to {rc.K} shots/flag', flush=True)

    if args.combine:
        combine_figure()
        return
    if not args.tag:
        ap.error('--tag is required unless --combine')

    van_dir = os.environ['REPAIR_INF_DIR'].replace(str(ROOT) + '/', '')
    lo = 17 if REF == 16 else (REF + 1)          # first forward week
    weeks = ([42, 48] if args.quick else list(range(lo, 53)))
    print(f'[cfg] tag={args.tag} REF={REF} THR={THR:.5f} weeks={weeks[0]}..{weeks[-1]} '
          f'van={van_dir}', flush=True)

    print('[ctx] bank + BBSE panel ...', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    nbbse = sum(len(bbse['flagged_weeks'][cc]) for cc in range(N))
    rpanel, nrlls, thr = build_rlls_panel(bbse, nbbse)
    print(f'[flags] BBSE={nbbse} RLLS={nrlls} thr_rlls={thr:.4f}', flush=True)

    # ---- EXPERIMENT B: label-free tau on the RLLS statistic --------------- #
    # Replace the hindsight thr_rlls with a source-side null threshold. Rebuild
    # the RLLS panel so is_flagged (Rsh>THR <=> R_rlls>tau_lf) fires against it.
    if args.tau_labelfree is not None:
        est = os.environ.get('MEDIC_EST_CACHE',
                             str(ROOT / 'figs/isolation_w16/estimator_variants_cache.npz'))
        c = np.load(est)
        R = c['R_rlls']
        Rsh = R - args.tau_labelfree + THR   # is_flagged: Rsh>THR <=> R>tau_lf
        rpanel = dict(R=Rsh, Nt=rpanel['Nt'], row_of=rpanel['row_of'],
                      fwd_all=rpanel['fwd_all'])
        rpanel['flagged_weeks'] = {cc: [w for w in rpanel['fwd_all']
                                        if rc.is_flagged(rpanel, w, cc)]
                                   for cc in range(N)}
        nrlls = sum(len(v) for v in rpanel['flagged_weeks'].values())
        thr = args.tau_labelfree
        print(f'[LABEL-FREE tau] tau_lf={thr:.5f} -> RLLS flags={nrlls}', flush=True)

    # RLLS validation set for prior estimation (held-out-ish ref rows).
    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    # ---- E5: label-noise config (corrupt bought labels at purchase time) --- #
    noise_cfg = None
    if args.noise_frac > 0:
        conf = None
        if args.noise_mode == 'confusion':
            # frozen-model confusion matrix on the REFERENCE week cached npz
            refp = ROOT / van_dir / f'WEEK-2022-{REF:02d}.npz'
            d = np.load(refp)
            t, pr = d['true_labels'].astype(int), d['pred_labels'].astype(int)
            conf = np.zeros((N, N), dtype=np.float64)
            np.add.at(conf, (t, pr), 1.0)
            print(f'[noise] confusion matrix from {refp} '
                  f'({len(t)} rows, off-diag mass '
                  f'{(conf.sum()-np.trace(conf))/conf.sum():.4f})', flush=True)
        noise_cfg = dict(frac=args.noise_frac, mode=args.noise_mode,
                         seed=args.noise_seed, conf=conf)
        print(f'[noise] frac={args.noise_frac} mode={args.noise_mode} '
              f'seed={args.noise_seed}', flush=True)

    # ---- MEDIC (full-RLLS): targeted bank + RLLS flags + RLLS prior -------- #
    t0 = time.time()
    mpacks = [pack_of(rc.prep_targeted(rpanel, w, ctx['bank_f'], ctx['bank_idx'],
                                       ctx['src_by_class'], K=rc.K, seed=args.seed,
                                       noise_cfg=noise_cfg))
              for w in weeks]
    mres = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(medic_worker)(p, Xval, yval, args.head_max_iter, args.dump_preds)
        for p in mpacks)
    dump = {} if args.dump_preds else None
    if args.dump_preds:
        medic = {w: v for w, v, _, _, _ in mres}
        for w, _, yt, pr, sm in mres:
            dump[f'medic_true_{w}'] = yt; dump[f'medic_pred_{w}'] = pr
            dump[f'medic_softmax_{w}'] = sm
    else:
        medic = {w: v for w, v in mres}
    print(f'[medic] {len(weeks)} weeks in {time.time()-t0:.0f}s', flush=True)

    curves = dict(medic=medic)
    if not args.medic_only:
        # ---- flat reference: random-buy forgetting bank, no prior corr ----- #
        t0 = time.time()
        fpacks = [pack_of(rc.prep_flat(bbse, w, ctx['src_emb'], ctx['src_lab'],
                                       sel_seed=args.seed))
                  for w in weeks]
        fres = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(flat_worker)(p, args.head_max_iter, args.dump_preds)
            for p in fpacks)
        if args.dump_preds:
            flat = {w: v for w, v, _, _, _ in fres}
            for w, _, yt, pr, sm in fres:
                dump[f'flat_true_{w}'] = yt; dump[f'flat_pred_{w}'] = pr
                dump[f'flat_softmax_{w}'] = sm
        else:
            flat = {w: v for w, v in fres}
        print(f'[flat] {len(weeks)} weeks in {time.time()-t0:.0f}s', flush=True)

        # ---- deployed (frozen) + retrain oracle: frozen-inference P2 ------- #
        deployed = frozen_curve(van_dir, weeks, van_dir)
        retrain = frozen_curve(RETRAIN_DIR, weeks, van_dir)
        print(f'[frozen] deployed {len(deployed)}w  retrain {len(retrain)}w',
              flush=True)
        curves.update(deployed=deployed, flat=flat, retrain=retrain)

    def fqm(cur):
        v = [cur[w] for w in weeks if w >= FQ and w in cur]
        return float(np.mean(v)) if v else float('nan')
    summary = {k: dict(final_quarter=fqm(c),
                       whole=float(np.mean([c[w] for w in weeks if w in c])))
               for k, c in curves.items()}

    out = dict(tag=args.tag, reference_week=int(REF), thr=float(THR),
               thr_rlls=float(thr), n_flags_bbse=int(nbbse), n_flags_rlls=int(nrlls),
               seed=int(args.seed),
               tau_labelfree=(None if args.tau_labelfree is None
                              else float(args.tau_labelfree)),
               noise=(None if args.noise_frac <= 0 else
                      dict(frac=float(args.noise_frac), mode=args.noise_mode,
                           seed=int(args.noise_seed))),
               weeks=weeks, fq_start=FQ,
               config=dict(inference_dir=van_dir, panel=os.environ.get('JR_PANEL'),
                           est_cache=os.environ.get('MEDIC_EST_CACHE'),
                           retrain_dir=RETRAIN_DIR, quick=args.quick,
                           medic_only=args.medic_only),
               per_week={k: {str(w): c[w] for w in weeks if w in c}
                         for k, c in curves.items()},
               summary=summary)
    out_base = Path(args.out_dir) if args.out_dir else (ROOT / 'results/critics')
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    outp = out_base / (f'medic_fullrlls_maintenance_{args.tag}'
                       f'{args.out_suffix}.json')
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    if args.dump_preds and dump:
        if args.preds_out:
            predp = Path(args.preds_out)
            if not predp.is_absolute():
                predp = ROOT / predp
        else:
            predp = out_base / f'table5_preds_{args.tag}_seed{args.seed}.npz'
        predp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(predp, weeks=np.array(weeks), fq_start=FQ, **dump)
        print(f'[preds] -> {predp}  ({len(dump)//3} arm-weeks x3 keys)', flush=True)

    print('\n==== FQ (>= %d) / whole macro-F1 ====' % FQ)
    for k in ('deployed', 'flat', 'medic', 'retrain'):
        if k not in summary:
            continue
        print(f"  {k:10s} FQ {summary[k]['final_quarter']:.4f}  "
              f"whole {summary[k]['whole']:.4f}")
    if args.tag == 'w16' and not args.quick:
        print(f"  [anchor] medic FQ should be ~0.718; got {summary['medic']['final_quarter']:.4f}")
    print(f'[json] -> {outp}')


if __name__ == '__main__':
    main()
