#!/usr/bin/env python
"""DETECTOR-VALUE EXPERIMENTS. Does the drift detector matter beyond the
full-budget allocation TIE (Table tab:ablation: targeted 0.718 vs uniform 0.719)?

Canonical W16 FQ protocol, repair_core machinery (cold balanced LR head, RLLS
current-week prior on the targeted arm; flat arm = no prior), all-180 macro-F1
on weeks 41-52. Three complementary readings, none of which the "just label
uniformly" baseline can answer:

  E1  COST-TO-PARITY / LABEL EFFICIENCY.  For each budget knob K, run targeted
      MEDIC and record BOTH its FQ macro-F1 AND the labels it actually buys over
      the forward year (sum of per-week held shots; K=10 ~ 534/wk ~ 19.2k/yr).
      Sweep the uniform (no-detector) per-week budget on a fine grid and read off
      how many labels uniform needs to REACH each targeted F1. Reports the label
      multiplier at parity -> reframes the "tie" as equal accuracy at unequal cost.

  E2  TEMPORAL GATING (the monitoring axis).  Match the YEARLY label total and
      compare, at that total:
        targeted        detector picks WHICH app AND (implicitly) WHICH week to spend
        uniform_matched per-week budget = targeted's actual buys THAT week (keeps the
                        detector's temporal signal, drops the within-week targeting)
        uniform_const   constant per-week budget = yearly_total / n_weeks (no detector)
      targeted - uniform_matched  = within-week allocation value (~ the full-budget tie)
      uniform_matched - uniform_const = temporal "when to spend" value of monitoring.

OUT results/critics/detector_value.json (+ figs/critics/fig_detector_value.png)
RUN CPU-only (cpu-killable, NO gres):
  python scripts/analysis/detector_value_experiments.py [--quick]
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
import joint_repair_allflagged as jr           # noqa: E402
from joblib import Parallel, delayed           # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START


# ── arms (identical fit/eval to medic_k_crossover.py) ────────────────────────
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


def prep_flat_sched(panel, w, src_X, src_lab, budget_by_week, head_cap=rc.HEAD_CAP,
                    sel_seed=rc.SEL_SEED, head_seed=rc.HEAD_SEED):
    """rc.prep_flat but with a PER-WEEK budget schedule (dict week->int)."""
    emb_e, lab_e = jr.load_week(w)
    rng = np.random.default_rng(head_seed)
    Xb, yb = [], []
    for cc in np.unique(src_lab):
        ii = np.where(src_lab == cc)[0]
        ii = ii[rng.choice(len(ii), min(head_cap, len(ii)), replace=False)]
        Xb.append(src_X[ii]); yb.append(np.full(len(ii), cc))
    for u in range(REF + 1, w):
        b = int(budget_by_week.get(u, 0))
        if b <= 0:
            continue
        e_u, l_u = jr.load_week(u)
        srng = np.random.default_rng(sel_seed * 100000 + u)
        buy = srng.choice(len(e_u), min(b, len(e_u)), replace=False)
        Xb.append(e_u[buy].astype(np.float32)); yb.append(l_u[buy].astype(np.int64))
    b = int(budget_by_week.get(w, 0))
    held = np.zeros(len(emb_e), bool)
    if b > 0:
        srng = np.random.default_rng(sel_seed * 100000 + w)
        buy = srng.choice(len(emb_e), min(b, len(emb_e)), replace=False)
        held[buy] = True
        Xb.append(emb_e[buy].astype(np.float32)); yb.append(lab_e[buy].astype(np.int64))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, None)


def targeted_labels_per_week(panel, fwd_weeks, K):
    """New paid shots bought each forward week = held shots for repairable flagged
    classes (these persist in the accumulating bank). Yearly total = their sum."""
    per_wk = {}
    for u in fwd_weeks:
        _, _, _, _, shots = rc.eval_split(panel, u, K=K, seed=rc.SEL_SEED)
        per_wk[u] = int(sum(len(s) for s in shots.values()))
    return per_wk


def run_targeted(rpanel, ctx, weeks, K, Xval, yval, n_jobs, max_iter):
    packs = [MM.pack_of(rc.prep_targeted(rpanel, w, ctx['bank_f'], ctx['bank_idx'],
                                         ctx['src_by_class'], K=K)) for w in weeks]
    res = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(medic_worker)(p, Xval, yval, max_iter) for p in packs)
    return float(np.mean([v for _, v in res]))


def run_uniform_const(bbse, ctx, weeks, B, n_jobs, max_iter):
    packs = [MM.pack_of(rc.prep_flat(bbse, w, ctx['src_emb'], ctx['src_lab'], budget=B))
             for w in weeks]
    res = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(flat_worker)(p, max_iter) for p in packs)
    return float(np.mean([v for _, v in res]))


def run_uniform_sched(bbse, ctx, weeks, sched, n_jobs, max_iter):
    packs = [MM.pack_of(prep_flat_sched(bbse, w, ctx['src_emb'], ctx['src_lab'], sched))
             for w in weeks]
    res = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(flat_worker)(p, max_iter) for p in packs)
    return float(np.mean([v for _, v in res]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=14)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()

    eval_weeks = [42, 48] if args.quick else list(range(FQ, 53))       # FQ 41-52
    Ks = [10] if args.quick else [1, 2, 5, 10, 25]
    Bgrid = [100, 400] if args.quick else [50, 100, 150, 250, 400, 550, 700, 850, 1000, 1300]
    print(f'[cfg] eval_weeks {eval_weeks[0]}..{eval_weeks[-1]}  K {Ks}  Bgrid {Bgrid}', flush=True)

    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    nbbse = sum(len(bbse['flagged_weeks'][c]) for c in range(N))
    rpanel, nrlls, thr = MM.build_rlls_panel(bbse, nbbse)
    fwd_weeks = sorted(bbse['fwd']) if 'fwd' in bbse else list(range(REF + 1, 53))
    print(f'[flags] BBSE={nbbse} RLLS={nrlls}  fwd {fwd_weeks[0]}..{fwd_weeks[-1]}', flush=True)

    # RLLS validation split for the targeted arm's prior estimator (same as k_crossover)
    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    NW = len(fwd_weeks)

    # ── E1: targeted arm + yearly label accounting ──────────────────────────
    targeted = {}
    for K in Ks:
        t0 = time.time()
        per_wk = targeted_labels_per_week(rpanel, fwd_weeks, K)
        yearly = int(sum(per_wk.values()))
        f1 = run_targeted(rpanel, ctx, eval_weeks, K, Xval, yval, args.n_jobs, args.head_max_iter)
        targeted[K] = dict(fq_f1=f1, labels_year=yearly, labels_wk=yearly / NW,
                           per_week=per_wk)
        print(f'[targeted K={K:3d}] F1={f1:.4f}  labels/yr={yearly}  /wk={yearly/NW:.0f}  '
              f'({time.time()-t0:.0f}s)', flush=True)

    # ── uniform (no-detector) budget sweep -> cost-to-parity ────────────────
    uniform = {}
    for B in Bgrid:
        t0 = time.time()
        f1 = run_uniform_const(bbse, ctx, eval_weeks, B, args.n_jobs, args.head_max_iter)
        uniform[B] = dict(fq_f1=f1, labels_wk=float(B), labels_year=B * NW)
        print(f'[uniform  B={B:4d}] F1={f1:.4f}  /wk={B}  /yr={B*NW}  ({time.time()-t0:.0f}s)',
              flush=True)

    def uniform_labels_to_reach(target_f1):
        """Min uniform per-week budget whose FQ-F1 >= target, linearly interpolated on
        the (budget, F1) grid. None if uniform never reaches it within the grid."""
        pts = sorted((v['labels_wk'], v['fq_f1']) for v in uniform.values())
        if pts[0][1] >= target_f1:                    # already reached at the smallest budget
            return pts[0][0]
        for (b0, f0), (b1, f1) in zip(pts, pts[1:]):
            if f0 < target_f1 <= f1:
                frac = (target_f1 - f0) / (f1 - f0) if f1 > f0 else 1.0
                return b0 + frac * (b1 - b0)
        return None                                    # off the top of the grid

    parity = {}
    for K, t in targeted.items():
        b_need = uniform_labels_to_reach(t['fq_f1'])
        parity[K] = dict(targeted_f1=t['fq_f1'], targeted_labels_wk=t['labels_wk'],
                         uniform_labels_wk_to_match=b_need,
                         label_multiplier=(b_need / t['labels_wk']) if b_need else None)

    # ── E2: temporal gating at matched yearly total (main-budget K) ─────────
    Kmain = 10 if 10 in targeted else Ks[-1]
    yearly = targeted[Kmain]['labels_year']
    B_const = max(1, round(yearly / NW))
    sched = {u: targeted[Kmain]['per_week'].get(u, 0) for u in fwd_weeks}   # matched per-week
    f1_matched = run_uniform_sched(bbse, ctx, eval_weeks, sched, args.n_jobs, args.head_max_iter)
    f1_const = uniform[B_const]['fq_f1'] if B_const in uniform else \
        run_uniform_const(bbse, ctx, eval_weeks, B_const, args.n_jobs, args.head_max_iter)
    temporal = dict(K=Kmain, yearly_total=yearly, B_const=B_const,
                    targeted_f1=targeted[Kmain]['fq_f1'],
                    uniform_matched_f1=f1_matched, uniform_const_f1=f1_const,
                    within_week_alloc_value=targeted[Kmain]['fq_f1'] - f1_matched,
                    temporal_gating_value=f1_matched - f1_const)
    print(f'[E2] K={Kmain} yearly={yearly} B_const={B_const}  targeted={targeted[Kmain]["fq_f1"]:.4f} '
          f'uni_matched={f1_matched:.4f} uni_const={f1_const:.4f}  '
          f'alloc={temporal["within_week_alloc_value"]:+.4f} temporal={temporal["temporal_gating_value"]:+.4f}',
          flush=True)

    out = dict(regime='w16', reference_week=int(REF), eval_weeks=eval_weeks,
               n_forward_weeks=NW, n_flags_rlls=int(nrlls),
               protocol='FQ 41-52, all-180 macro-F1, W16 source, cold LR + RLLS prior (targeted); '
                        'flat=no prior. repair_core machinery (== medic_k_crossover.py).',
               targeted={str(k): {kk: vv for kk, vv in v.items() if kk != 'per_week'}
                         for k, v in targeted.items()},
               uniform={str(b): v for b, v in uniform.items()},
               cost_to_parity={str(k): v for k, v in parity.items()},
               temporal_gating=temporal)
    (ROOT / 'results/critics').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / 'results/critics/detector_value.json', 'w'), indent=2)
    print('[json] -> results/critics/detector_value.json', flush=True)

    # figure: uniform F1-vs-labels curve with targeted points overlaid
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.6, 4.4))
        us = sorted(uniform.values(), key=lambda v: v['labels_wk'])
        ax.plot([v['labels_wk'] for v in us], [v['fq_f1'] for v in us], '-s',
                color='#16a085', lw=1.8, label='Uniform (no detector)')
        for K, t in targeted.items():
            ax.plot(t['labels_wk'], t['fq_f1'], 'o', color='#145a32', ms=7)
            ax.annotate(f'K={K}', (t['labels_wk'], t['fq_f1']), fontsize=8,
                        xytext=(4, 4), textcoords='offset points')
        ax.plot([], [], 'o', color='#145a32', label='MEDIC targeted (detector)')
        ax.set_xlabel('Labels per week'); ax.set_ylabel('FQ macro-$F_1$ (180 apps)')
        ax.set_title('Detector value: equal accuracy at fewer labels')
        ax.grid(alpha=0.3); ax.legend(fontsize=9, loc='lower right')
        plt.tight_layout()
        (ROOT / 'figs/critics').mkdir(parents=True, exist_ok=True)
        fig.savefig(ROOT / 'figs/critics/fig_detector_value.png', dpi=200)
        print('[fig] -> figs/critics/fig_detector_value.png', flush=True)
    except Exception as e:
        print(f'[fig] skipped: {e}', flush=True)


if __name__ == '__main__':
    main()
