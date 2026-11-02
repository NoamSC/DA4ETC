#!/usr/bin/env python
"""(#17) BUDGET/K CROSSOVER, EXTENDED TO K=1000 (W16 source, full-RLLS MEDIC vs flat).

Sweep K (paid shots per flagged app-week) in {1,2,5,10,25,50,100,250,500,1000}.
At each K compare, on FQ (weeks 41-52), all-180 macro-F1:
  medic  - full-RLLS MEDIC TARGETING: K paid shots per previously-flagged (class,week)
           on the accumulating bank + cold balanced LR head + RLLS current-week prior.
  flat   - flat reference (random buys ~ current-week label dist), no prior correction.
           To make the budgets comparable at each K, flat's per-week random-buy budget
           is set to K * (#flagged-classes-per-week averaged over fwd weeks) rounded, so
           flat spends the SAME order of labels/week as targeting does at that K
           (targeting: K per flagged class-week; flat: same total, spread at random).

CAP (no silent truncation): K is capped per app-week at the flows available.
  - repair paid bank: min(K, #bank rows for that (class,week))
  - held-out current-week shots: eval_split uses min(K, max(5, present-10))
We instrument BOTH and LOG, per K, how many (class,week) draws were capped below K and
the resulting effective mean shots, so the crossover is read against real availability.

Question: does the stronger RLLS pipeline shift the crossover vs the old (targeting wins
K=1-2, flat wins K>=10)?

OUT: results/critics/medic_k_crossover.json + figs/critics/fig_medic_k_crossover.png
RUN (CPU-only, cpu-killable NO gres). W16 regime only (env defaults to W16).
  python scripts/analysis/medic_k_crossover.py [--quick] [--K 1,2,10]
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'))
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs/isolation_w16/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT / 'figs/isolation_w16/estimator_variants_cache.npz'))

import repair_core as rc                       # noqa: E402
import labelprior_repair as LP                 # noqa: E402
import medic_prior_estimators as PE            # noqa: E402
import medic_fullrlls_maintenance as MM        # noqa: E402
from joblib import Parallel, delayed           # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START
K_DEFAULT = [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000]


def prep_targeted_K(panel, w, ctx, K, cap_log):
    """rc.prep_targeted with an explicit K, instrumenting where the K cap bites.
    Reproduces repair_core.prep_targeted body but records cap events."""
    bank_f, bank_idx, src_by_class = ctx['bank_f'], ctx['bank_idx'], ctx['src_by_class']
    flagged_weeks = panel['flagged_weeks']
    emb_e, lab_e, held, repairable, shots = rc.eval_split(panel, w, K=K, seed=rc.SEL_SEED)
    # log held-shot caps
    for c, sidx in shots.items():
        avail = int((lab_e == c).sum())
        eff = len(sidx)
        if eff < K:
            cap_log['held'].append((int(w), int(c), int(K), int(eff), int(avail)))
    Xb, yb = rc._source_rows(src_by_class, bank_f, rc.HEAD_CAP, rc.SEL_SEED)
    for cc in range(N):
        rows = []
        for u in flagged_weeks[cc]:
            if u >= w:
                break
            ii = bank_idx.get((u, cc))
            if ii is None or len(ii) == 0:
                continue
            r2 = np.random.RandomState((cc * 1000 + u) % (2**31))
            take = min(K, len(ii))
            if take < K:
                cap_log['bank'].append((int(u), int(cc), int(K), int(take), int(len(ii))))
            rows.append(ii[r2.choice(len(ii), take, replace=False)])
        if rows:
            r = np.concatenate(rows)
            Xb.append(bank_f[r]); yb.append(np.full(len(r), cc))
    for c, sidx in shots.items():
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, len(repairable))


def medic_worker(pack, Xval, yval, max_iter):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = PE.estimate_priors(clf, Xval, yval, Xe)['rlls']
    return w, float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis))


def flat_worker(pack, max_iter):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    return w, float(LP.eval_with_prior(clf, Xe, ye))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--K', default=None, help='comma list to override default sweep')
    ap.add_argument('--n_jobs', type=int, default=14)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()
    Ks = [int(x) for x in args.K.split(',')] if args.K else K_DEFAULT
    weeks = [42, 48] if args.quick else list(range(FQ, 53))   # FQ weeks (41-52)
    print(f'[cfg] K sweep {Ks}  weeks {weeks[0]}..{weeks[-1]}  REF={REF}', flush=True)

    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    nbbse = sum(len(bbse['flagged_weeks'][c]) for c in range(N))
    rpanel, nrlls, thr = MM.build_rlls_panel(bbse, nbbse)
    print(f'[flags] BBSE={nbbse} RLLS={nrlls} thr_rlls={thr:.4f}', flush=True)

    # mean #flagged classes per forward week (for flat budget matching)
    per_wk_flag = {}
    for cc in range(N):
        for w in rpanel['flagged_weeks'][cc]:
            per_wk_flag[w] = per_wk_flag.get(w, 0) + 1
    mean_flagged = float(np.mean([per_wk_flag.get(w, 0) for w in weeks])) or 1.0

    # per-week eval-subsample sizes. Flat holds its bought flows OUT of eval, so at high K
    # a budget-matched flat can buy an entire small (year-end) week and empty its eval set
    # -> LogisticRegression 0-sample crash (the K>=50 failure). Cap flat's per-week buy to
    # leave >= MIN_EVAL flows (beyond this flat has saturated = its relabel-all ceiling).
    import joint_repair_allflagged as _jr
    MIN_EVAL = 200
    wk_sizes = {w: len(_jr.load_week(w)[0]) for w in weeks}

    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    results = {}
    cap_report = {}
    for K in Ks:
        t0 = time.time()
        cap_log = {'held': [], 'bank': []}
        mpacks = [MM.pack_of(prep_targeted_K(rpanel, w, ctx, K, cap_log)) for w in weeks]
        # flat budget matched to the same order of labels/week as targeting at this K.
        flat_budget = max(1, int(round(K * mean_flagged)))
        # per-week cap so flat never empties the eval set (saturation guard)
        fpacks = [MM.pack_of(rc.prep_flat(bbse, w, ctx['src_emb'], ctx['src_lab'],
                                          budget=min(flat_budget, wk_sizes[w] - MIN_EVAL)))
                  for w in weeks]
        flat_saturated = any(flat_budget > wk_sizes[w] - MIN_EVAL for w in weeks)
        mres = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(medic_worker)(p, Xval, yval, args.head_max_iter) for p in mpacks)
        fres = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(flat_worker)(p, args.head_max_iter) for p in fpacks)
        mfq = float(np.mean([v for _, v in mres]))
        ffq = float(np.mean([v for _, v in fres]))
        n_bank_cap = len(cap_log['bank']); n_held_cap = len(cap_log['held'])
        eff_bank = ([e[3] for e in cap_log['bank']])
        results[K] = dict(medic=mfq, flat=ffq, delta=mfq - ffq,
                          flat_budget=flat_budget,
                          n_bank_capped=n_bank_cap, n_held_capped=n_held_cap,
                          mean_eff_bank_shots=(float(np.mean(eff_bank)) if eff_bank else float(K)))
        cap_report[K] = dict(bank=cap_log['bank'][:50], held=cap_log['held'][:50],
                             n_bank_capped=n_bank_cap, n_held_capped=n_held_cap)
        print(f'[K={K:4d}] MEDIC {mfq:.4f}  flat {ffq:.4f}  d={mfq-ffq:+.4f}  '
              f'flat_budget={flat_budget}  capped bank={n_bank_cap} held={n_held_cap}  '
              f'({time.time()-t0:.0f}s)', flush=True)

    # crossover: first K where flat overtakes MEDIC (delta goes negative)
    crossover = None
    for K in Ks:
        if results[K]['delta'] < 0:
            crossover = K; break

    out = dict(regime='w16', reference_week=int(REF), Ks=Ks, weeks=weeks,
               mean_flagged_per_week=mean_flagged, n_flags_rlls=int(nrlls),
               crossover_K=crossover,
               results={str(k): v for k, v in results.items()},
               cap_report={str(k): v for k, v in cap_report.items()})
    (ROOT / 'results/critics').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / 'results/critics/medic_k_crossover.json', 'w'), indent=2)

    # figure
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(Ks, [results[k]['medic'] for k in Ks], '-o', color='#145a32',
                lw=2.0, label='MEDIC (full-RLLS) targeting')
        ax.plot(Ks, [results[k]['flat'] for k in Ks], '-s', color='#16a085',
                lw=1.8, label='Flat (~ current-week)')
        if crossover:
            ax.axvline(crossover, ls=':', color='#7f8c8d',
                       label=f'crossover K={crossover}')
        ax.set_xscale('log'); ax.set_xlabel('K (paid shots per flagged app-week)')
        ax.set_ylabel('FQ macro-$F_1$ (180 apps)')
        ax.set_title('W16 source: RLLS-targeting vs flat across budget')
        ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=9)
        plt.tight_layout()
        (ROOT / 'figs/critics').mkdir(parents=True, exist_ok=True)
        fig.savefig(ROOT / 'figs/critics/fig_medic_k_crossover.png', dpi=200)
        print('[fig] -> figs/critics/fig_medic_k_crossover.png', flush=True)
    except Exception as e:
        print(f'[fig] skipped: {e}', flush=True)

    print(f'\n[crossover] flat overtakes MEDIC at K={crossover}'
          if crossover else '\n[crossover] MEDIC targeting wins at every swept K')
    print('[json] -> results/critics/medic_k_crossover.json')


if __name__ == '__main__':
    main()
