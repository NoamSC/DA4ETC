#!/usr/bin/env python
"""DETECTOR-ALLOCATION VALUE: three ways to spend the SAME label budget.

Isolates what the drift detector buys you -- not repair, not prior correction,
purely WHERE the labels go. All three arms share the identical cold balanced-LR
head (rc.fit_eval_lr, NO RLLS/prior correction), the identical eval protocol
(all-180 macro-F1, W16 10% subsample, buyer flows held out of eval, FQ = weeks
41-52), and the same accumulating paid bank. The ONLY thing that differs is the
per-week allocation of a fixed budget B of purchased labels:

  UNIFORM  (detector-blind control): B random flows/week across present apps,
           i.e. proportional to traffic volume (rc.prep_flat). Knows nothing
           about which apps degraded.
  HARD     (detector, all-or-nothing): the whole budget B split equally across
           the flagged (degraded) apps that week; ZERO on every non-degraded
           app. "A lot on the degraded, almost none on the rest."
  SMOOTH   (detector, graded): B split across present apps in proportion to the
           severity score relu(R_corr) -- more labels where the residual says
           more is needed, tapering smoothly to ~0 for healthy apps. No hard
           threshold. "Spend more labels where they are needed."

If the detector is worthless, all three tie. If it matters, HARD and SMOOTH beat
UNIFORM at matched B, and SMOOTH -- which never wastes labels on barely-drifted
apps nor starves the worst ones -- is the most label-efficient.

OUT: results/critics/detector_allocation_value.json
     figs/critics/fig_detector_allocation_value.png
RUN (CPU-only, cpu-killable, NO --gres):
  python scripts/analysis/detector_allocation_value.py [--quick] [--B 80,200,500,900]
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

import repair_core as rc                          # noqa: E402
from joblib import Parallel, delayed              # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START
THR = rc.THR; N_MIN = rc.N_MIN
B_DEFAULT = [80, 200, 500, 900]


def largest_remainder(weights, B):
    """Apportion integer budget B across items proportional to weights (>=0).
    Returns an int array summing to B (Hamilton method). All-zero weights -> zeros."""
    w = np.asarray(weights, float)
    w = np.where(np.isfinite(w), w, 0.0)   # NaN/inf residuals -> no allocation for that app
    s = w.sum()
    if not np.isfinite(s) or s <= 0 or B <= 0:
        return np.zeros(len(w), int)
    exact = w / s * B
    base = np.floor(exact).astype(int)
    rem = B - base.sum()
    if rem > 0:
        order = np.argsort(-(exact - base))
        base[order[:rem]] += 1
    return base


def build_alloc(panel, B, mode):
    """Per forward purchase-week u -> dict {class: n_shots} under `mode`, spending
    budget B that week. Uses the SAME panel R_corr / Ntrue the detector monitors."""
    R, Nt, row_of = panel['R'], panel['Nt'], panel['row_of']
    alloc = {}
    for u in panel['fwd_all']:
        r = row_of[u]
        present = np.where(Nt[r] >= N_MIN)[0]
        if len(present) == 0:
            alloc[u] = {}; continue
        if mode == 'hard':
            flagged = present[R[r, present] > THR]
            n = largest_remainder(np.ones(len(flagged)), B)
            alloc[u] = {int(c): int(k) for c, k in zip(flagged, n) if k > 0}
        elif mode == 'smooth':
            wts = np.maximum(0.0, np.nan_to_num(R[r, present], nan=0.0))
            n = largest_remainder(wts, B)
            alloc[u] = {int(c): int(k) for c, k in zip(present, n) if k > 0}
        else:
            raise ValueError(mode)
    return alloc


def prep_alloc(panel, w, ctx, alloc, seed=rc.SEL_SEED):
    """Accumulating paid-bank prep for an arbitrary per-week allocation (HARD/SMOOTH).
    Mirrors rc.prep_targeted but the per-(week,class) shot count comes from `alloc`
    instead of a fixed K. Current-week bought shots are held out of eval, exactly
    like the targeted arm."""
    import joint_repair_allflagged as jr
    bank_f, bank_idx, src_by_class = ctx['bank_f'], ctx['bank_idx'], ctx['src_by_class']
    emb_e, lab_e = jr.load_week(w)
    rng = np.random.default_rng(seed)
    held = np.zeros(len(emb_e), bool); shots = {}; repairable = 0
    for cc, k in alloc.get(w, {}).items():
        ci = np.where(lab_e == cc)[0]
        if len(ci) < 15:
            continue
        kc = min(int(k), max(5, len(ci) - 10))
        if kc <= 0:
            continue
        sidx = ci[rng.choice(len(ci), kc, replace=False)]
        held[sidx] = True; shots[cc] = sidx; repairable += 1
    Xb, yb = rc._source_rows(src_by_class, bank_f, rc.HEAD_CAP, seed)
    for cc in range(N):
        rows = []
        for u in panel['fwd_all']:
            if u >= w:
                break
            k = alloc.get(u, {}).get(cc, 0)
            if k <= 0:
                continue
            ii = bank_idx.get((u, cc))
            if ii is None or len(ii) == 0:
                continue
            r2 = np.random.RandomState((cc * 1000 + u) % (2**31))
            rows.append(ii[r2.choice(len(ii), min(k, len(ii)), replace=False)])
        if rows:
            r = np.concatenate(rows)
            Xb.append(bank_f[r]); yb.append(np.full(len(r), cc))
    for cc, sidx in shots.items():
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), cc))
    return rc._finalize(w, Xb, yb, emb_e, lab_e, held, repairable)


def realized_labels(alloc, ctx, weeks):
    """Mean labels/week actually bought (capped by availability) over `weeks`, so the
    reported budget reflects real spend, not nominal B."""
    bank_idx = ctx['bank_idx']
    tot = 0.0
    for w in weeks:
        for cc, k in alloc.get(w, {}).items():
            ii = bank_idx.get((w, cc))
            tot += min(k, 0 if ii is None else len(ii))
    return tot / max(1, len(weeks))


def untouched_curve(panel, weeks):
    """Frozen model, no repair: source-only head, all-180 macro-F1 per week."""
    import joint_repair_allflagged as jr
    ctx = None
    return None  # computed inline in main via a source-only fit for reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--B', default=None, help='comma list of budgets to override default')
    ap.add_argument('--n_jobs', type=int, default=14)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()
    import joint_repair_allflagged as jr
    Bs = [int(x) for x in args.B.split(',')] if args.B else B_DEFAULT
    weeks = [42, 48] if args.quick else list(range(FQ, 53))
    print(f'[cfg] budgets {Bs}  weeks {weeks[0]}..{weeks[-1]}  REF={REF} THR={THR:.4f}', flush=True)

    ctx = rc.build_context(quick=False)
    panel = ctx['panel']
    per_wk_flag = [int((panel['R'][panel['row_of'][u]] > THR).sum()
                       & (panel['Nt'][panel['row_of'][u]] >= N_MIN).sum())
                   for u in weeks]  # informational only
    mean_flag = float(np.mean([int(((panel['R'][panel['row_of'][u]] > THR) &
                                    (panel['Nt'][panel['row_of'][u]] >= N_MIN)).sum())
                               for u in weeks]))
    print(f'[flags] mean flagged/present per FQ week = {mean_flag:.1f}', flush=True)

    def eval_arm(prep_packs):
        res = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(rc.fit_eval_lr)(p, args.head_max_iter) for p in prep_packs)
        return float(np.mean([f1 for _, f1, _ in res]))

    # UNTOUCHED reference (source-only head, no purchases) for context.
    unt_packs = []
    for w in weeks:
        emb_e, lab_e = jr.load_week(w)
        Xb, yb = rc._source_rows(ctx['src_by_class'], ctx['bank_f'], rc.HEAD_CAP, rc.SEL_SEED)
        held = np.zeros(len(emb_e), bool)
        unt_packs.append(rc._finalize(w, Xb, yb, emb_e, lab_e, held, 0))
    untouched = eval_arm(unt_packs)
    print(f'[untouched] FQ={untouched:.4f}', flush=True)

    hard_alloc_full = {B: build_alloc(panel, B, 'hard') for B in Bs}
    smooth_alloc_full = {B: build_alloc(panel, B, 'smooth') for B in Bs}

    results = {}
    for B in Bs:
        t0 = time.time()
        uni = eval_arm([rc.prep_flat(panel, w, ctx['src_emb'], ctx['src_lab'], budget=B)
                        for w in weeks])
        ha = hard_alloc_full[B]; sa = smooth_alloc_full[B]
        hard = eval_arm([prep_alloc(panel, w, ctx, ha) for w in weeks])
        smooth = eval_arm([prep_alloc(panel, w, ctx, sa) for w in weeks])
        results[B] = dict(
            uniform=uni, hard=hard, smooth=smooth,
            hard_minus_uniform=hard - uni, smooth_minus_uniform=smooth - uni,
            smooth_minus_hard=smooth - hard,
            labels_uniform=float(B),
            labels_hard=realized_labels(ha, ctx, weeks),
            labels_smooth=realized_labels(sa, ctx, weeks))
        print(f'[B={B:4d}] uniform {uni:.4f}  hard {hard:.4f} ({hard-uni:+.4f})  '
              f'smooth {smooth:.4f} ({smooth-uni:+.4f})  '
              f'realized H/S {results[B]["labels_hard"]:.0f}/{results[B]["labels_smooth"]:.0f} '
              f'lbl/wk  ({time.time()-t0:.0f}s)', flush=True)

    out = dict(regime='w16', reference_week=int(REF), weeks=weeks, budgets=Bs,
               thr=float(THR), mean_flagged_per_fq_week=mean_flag,
               untouched_fq=untouched,
               protocol='FQ wks 41-52, all-180 macro-F1, W16 source, canonical '
                        'subsample; cold balanced-LR head, NO prior correction, '
                        'identical across arms; only the per-week label allocation '
                        'differs. UNIFORM=rc.prep_flat (volume), HARD=equal-split over '
                        'flagged, SMOOTH=proportional to relu(R_corr) over present.',
               results={str(b): v for b, v in results.items()})
    (ROOT / 'results/critics').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / 'results/critics/detector_allocation_value.json', 'w'), indent=2)
    print('[json] -> results/critics/detector_allocation_value.json', flush=True)

    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(Bs, [results[b]['uniform'] for b in Bs], '-s', color='#c0392b',
                lw=1.8, label='Uniform (no detector, $\\propto$ volume)')
        ax.plot(Bs, [results[b]['hard'] for b in Bs], '-^', color='#2980b9',
                lw=1.8, label='Hard (all budget on flagged apps)')
        ax.plot(Bs, [results[b]['smooth'] for b in Bs], '-o', color='#145a32',
                lw=2.2, label='Smooth ($\\propto$ severity $R_{corr}$)')
        ax.axhline(untouched, ls=':', color='#7f8c8d', lw=1.2, label='Untouched')
        ax.set_xscale('log')
        ax.set_xlabel('Purchased labels per week (matched across arms)')
        ax.set_ylabel('FQ macro-$F_1$ (180 apps)')
        ax.set_title('What the detector buys: same budget, three allocations')
        ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8.5)
        plt.tight_layout()
        (ROOT / 'figs/critics').mkdir(parents=True, exist_ok=True)
        fig.savefig(ROOT / 'figs/critics/fig_detector_allocation_value.png', dpi=200)
        print('[fig] -> figs/critics/fig_detector_allocation_value.png', flush=True)
    except Exception as e:
        print(f'[fig] skipped: {e}', flush=True)


if __name__ == '__main__':
    main()
