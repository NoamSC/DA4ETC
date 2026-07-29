#!/usr/bin/env python
"""MAP WHEN THE DETECTOR HELPS: sweep detector-value decomposition across the
(tau, K) grid on the NEW wk16 backbone (clip+mask).

Motivation: at tau=0.10, K=10 the targeted MEDIC-narrow repair does NOT beat a
budget-matched no-detector uniform baseline (total_detector_value = -0.008); at
tau=0.22 it's worse (-0.016). But the K-sweep hints targeting wins at LOW budgets
(few labels/flag). This driver generalizes Part B of
scripts/scratch/tau0p10_ablation_detector_repro.py into a full (tau x K) sweep so
we can map the crossover: the (threshold, budget) regime where the detector
genuinely beats budget-matched uniform.

For each (tau, K) cell we record, on the SHARED repair_core/labelprior/estimator
machinery (protocol-identical to medic_fullrlls_maintenance):
  - narrow_fq            : targeted repair, K labels per (class,week) flag, RLLS prior
  - uniform_const_fq     : no-detector uniform at CONSTANT rate = narrow's yearly
                           total / n_forward_weeks, spread evenly over all fwd weeks
  - uniform_matched_fq   : no-detector uniform, per-week budget = narrow's ACTUAL
                           buys that week (timing-gated, same total labels)
  - total_detector_value = narrow_fq - uniform_const_fq
  - temporal_gating_value= uniform_matched_fq - uniform_const_fq
  - within_week_alloc_val= narrow_fq - uniform_matched_fq
  - labels_per_week, yearly_total, n_flags

Both budget-matched uniforms spend the SAME total labels/week as narrow in that
cell, so the comparison is honest at every point of the grid. Lower tau -> more
flags -> higher budget; higher K -> more labels/flag; so the grid spans a budget
range and results can be read on a labels/week axis too.

Protocol (identical to the shipped harness): FQ = weeks 41-52, all-180 macro-F1,
W16 source, cold balanced LR head, RLLS current-week prior for narrow, buys held
out of eval. NEW wk16 backbone (clip+mask), inf=cesnet_mm_repro_w16_vanilla.

Writes ONLY:
  results/critics_repro/detector_help_sweep_repro.json
  figs_repro/fig_detector_help_sweep.png

RUN (CPU-only, cpu-killable NO gres):
  python scripts/scratch/detector_help_sweep_repro.py --n_jobs 16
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

# reuse the panel builder + workers from the tau=0.10 driver so definitions match.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    'tau0p10_ablation_detector_repro',
    str(ROOT / 'scripts/scratch/tau0p10_ablation_detector_repro.py'))
_t010 = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_t010)  # noqa: E402
build_rlls_tau_panel = _t010.build_rlls_tau_panel
medic_worker = _t010.medic_worker
flat_worker = _t010.flat_worker
run_parallel = _t010.run_parallel
pack_targeted = _t010.pack_targeted
prep_flat_sched = _t010.prep_flat_sched
targeted_labels_per_week = _t010.targeted_labels_per_week

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; THR = rc.THR

OUT_JSON = ROOT / 'results/critics_repro/detector_help_sweep_repro.json'
OUT_FIG = ROOT / 'figs_repro/fig_detector_help_sweep.png'

TAU_GRID = [0.05, 0.10, 0.15, 0.22, 0.30, 0.40]
K_GRID = [1, 2, 5, 10]


def linear_crossover(pairs, target=0.0):
    """Given [(x, y), ...] sorted by x, find x where y crosses `target`.
    Returns (x_cross, direction) or None. direction='up' means y goes from
    below->above target as x increases; 'down' the reverse."""
    pairs = sorted(pairs)
    out = []
    for (x0, y0), (x1, y1) in zip(pairs, pairs[1:]):
        if (y0 - target) == 0:
            out.append((float(x0), 'zero'))
        if (y0 - target) < 0 <= (y1 - target) or (y0 - target) <= 0 < (y1 - target):
            frac = (target - y0) / (y1 - y0) if y1 != y0 else 0.0
            out.append((float(x0 + frac * (x1 - x0)), 'up'))
        elif (y0 - target) > 0 >= (y1 - target) or (y0 - target) >= 0 > (y1 - target):
            frac = (target - y0) / (y1 - y0) if y1 != y0 else 0.0
            out.append((float(x0 + frac * (x1 - x0)), 'down'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=16)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()

    tau_grid = [0.10, 0.22] if args.quick else TAU_GRID
    k_grid = [1, 10] if args.quick else K_GRID
    weeks = [42, 48] if args.quick else list(range(17, 53))
    eval_weeks = [42, 48] if args.quick else list(range(FQ, 53))
    fwd_weeks = list(range(REF + 1, 53))
    NW = len(fwd_weeks)

    print(f'[cfg] tau_grid={tau_grid} K_grid={k_grid} REF={REF} FQ {FQ}..52 '
          f'weeks {weeks[0]}..{weeks[-1]} inf={INFDIR}', flush=True)
    print('[ctx] bank + BBSE panel ...', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']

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

    # cache uniform-const runs by integer budget so shared budgets across cells
    # (e.g. same B_const) aren't recomputed.
    const_cache = {}

    def uniform_const_fq(B):
        B = int(B)
        if B not in const_cache:
            up = [MF.pack_of(rc.prep_flat(bbse, w, ctx['src_emb'], ctx['src_lab'], budget=B))
                  for w in eval_weeks]
            const_cache[B] = float(np.mean(list(
                run_parallel(flat_worker, up, args.n_jobs, args.head_max_iter).values())))
        return const_cache[B]

    cells = []
    grid = {}       # (tau,K) -> record
    for tau in tau_grid:
        rpanel, nfl = build_rlls_tau_panel(bbse, tau)
        for K in k_grid:
            t0 = time.time()
            # narrow: targeted repair, K labels/flag
            mpacks = pack_targeted(rpanel, weeks, ctx, K=K)
            narrow = run_parallel(medic_worker, mpacks, args.n_jobs, Xval, yval,
                                  args.head_max_iter, True)
            narrow_fq = fqm(narrow)

            # per-week narrow labels (over the FULL forward horizon, for budget book-keeping)
            per_wk = targeted_labels_per_week(rpanel, fwd_weeks, K)
            yearly = int(sum(per_wk.values()))
            B_const = max(1, round(yearly / NW))

            # uniform timing-matched: per-week budget = narrow's actual buys that week
            sched = {u: per_wk.get(u, 0) for u in fwd_weeks}
            smpacks = [MF.pack_of(prep_flat_sched(bbse, w, ctx['src_emb'], ctx['src_lab'], sched))
                       for w in eval_weeks]
            matched_fq = float(np.mean(list(
                run_parallel(flat_worker, smpacks, args.n_jobs, args.head_max_iter).values())))

            # uniform constant rate at the SAME total
            const_fq = uniform_const_fq(B_const)

            total_val = narrow_fq - const_fq
            temporal_val = matched_fq - const_fq
            within_val = narrow_fq - matched_fq

            rec = dict(
                tau=float(tau), K=int(K), n_flags=int(nfl),
                yearly_total=yearly, labels_per_week=yearly / NW, B_const=int(B_const),
                narrow_fq=narrow_fq, uniform_matched_fq=matched_fq, uniform_const_fq=const_fq,
                total_detector_value=total_val,
                temporal_gating_value=temporal_val,
                within_week_alloc_value=within_val,
                per_week_labels={str(u): int(per_wk.get(u, 0)) for u in fwd_weeks},
            )
            cells.append(rec)
            grid[(float(tau), int(K))] = rec
            print(f'[tau={tau:.2f} K={K:2d}] flags={nfl:4d} lbl/wk={yearly/NW:7.1f} '
                  f'narrow={narrow_fq:.4f} matched={matched_fq:.4f} const={const_fq:.4f} '
                  f'| total={total_val:+.4f} temporal={temporal_val:+.4f} within={within_val:+.4f} '
                  f'({time.time()-t0:.0f}s)', flush=True)
            del mpacks, smpacks

    # -------- crossover summaries -------------------------------------------- #
    # For each K: tau at which total_detector_value crosses zero (vs tau axis).
    xover_by_K = {}
    for K in k_grid:
        pts = [(grid[(t, K)]['tau'], grid[(t, K)]['total_detector_value']) for t in tau_grid]
        xover_by_K[str(K)] = dict(
            vs_tau=linear_crossover(pts, 0.0),
            # also express crossover against labels/week for that K
            vs_labels_per_week=linear_crossover(
                [(grid[(t, K)]['labels_per_week'], grid[(t, K)]['total_detector_value'])
                 for t in tau_grid], 0.0),
            total_by_tau={f'{t:.2f}': grid[(t, K)]['total_detector_value'] for t in tau_grid},
            best_tau_for_detector=max(
                tau_grid, key=lambda t: grid[(t, K)]['total_detector_value']),
            best_total=max(grid[(t, K)]['total_detector_value'] for t in tau_grid),
        )
    # For each tau: K at which total_detector_value crosses zero (vs K axis).
    xover_by_tau = {}
    for tau in tau_grid:
        pts = [(grid[(tau, K)]['K'], grid[(tau, K)]['total_detector_value']) for K in k_grid]
        xover_by_tau[f'{tau:.2f}'] = dict(
            vs_K=linear_crossover(pts, 0.0),
            total_by_K={str(K): grid[(tau, K)]['total_detector_value'] for K in k_grid},
            best_K_for_detector=max(k_grid, key=lambda K: grid[(tau, K)]['total_detector_value']),
            best_total=max(grid[(tau, K)]['total_detector_value'] for K in k_grid),
        )

    # cells with a positive total detector value = detector genuinely helps
    winners = sorted(
        [dict(tau=r['tau'], K=r['K'], labels_per_week=r['labels_per_week'],
              total_detector_value=r['total_detector_value']) for r in cells
         if r['total_detector_value'] > 0],
        key=lambda d: d['total_detector_value'], reverse=True)

    out = dict(
        protocol='FQ 41-52, all-180 macro-F1, W16 source, cold balanced LR head, RLLS '
                 'current-week prior (narrow); buys held out of eval. Detector-value '
                 'decomposition per (tau,K): narrow (K labels/flag) vs budget-matched '
                 'no-detector uniform (both constant-rate and timing-matched, same total '
                 'labels/week). NEW wk16 backbone (clip+mask), inf=%s.' % INFDIR,
        tau_grid=tau_grid, K_grid=k_grid, eval_weeks=eval_weeks,
        n_forward_weeks=NW, ref_week=REF,
        definitions=dict(
            total_detector_value='narrow_fq - uniform_const_fq (does detecting + targeting '
                                 'beat spending the same labels uniformly at constant rate?)',
            temporal_gating_value='uniform_matched_fq - uniform_const_fq (value of WHEN to '
                                  'spend: same labels, narrow timing, uniform within-week)',
            within_week_alloc_value='narrow_fq - uniform_matched_fq (value of targeting the '
                                     'flagged classes within a week vs uniform that week)'),
        grid=cells,
        summary=dict(
            crossover_by_K=xover_by_K,
            crossover_by_tau=xover_by_tau,
            detector_wins_cells=winners,
            note='total_detector_value>0 => detector-gated targeting beats budget-matched '
                 'uniform. Crossovers are linear-interpolated on the swept grid.'),
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT_JSON, 'w'), indent=2)
    print(f'\n[json] -> {OUT_JSON}', flush=True)

    # -------- plot: detector value vs labels/week, one line per K ------------ #
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        for K in k_grid:
            xs = [grid[(t, K)]['labels_per_week'] for t in tau_grid]
            ys = [grid[(t, K)]['total_detector_value'] for t in tau_grid]
            order = np.argsort(xs)
            xs = np.array(xs)[order]; ys = np.array(ys)[order]
            ax.plot(xs, ys, marker='o', label=f'K={K}')
        ax.axhline(0.0, color='k', lw=1, ls='--', alpha=0.7)
        ax.set_xlabel('labels / week (budget)')
        ax.set_ylabel('total detector value  (narrow − uniform_const)')
        ax.set_title('When does the detector help? (wk16, clip+mask)\n'
                     '>0 = detector-gated targeting beats budget-matched uniform')
        ax.legend(title='labels/flag'); ax.grid(alpha=0.3)
        fig.tight_layout()
        OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_FIG, dpi=140)
        print(f'[fig]  -> {OUT_FIG}', flush=True)
    except Exception as e:
        print(f'[fig]  SKIPPED ({e})', flush=True)

    # -------- console summary ------------------------------------------------ #
    print('\n==== detector-value grid (total = narrow - uniform_const) ====')
    hdr = 'tau\\K   ' + '   '.join(f'K={K:<2d}' for K in k_grid)
    print(hdr)
    for tau in tau_grid:
        row = f'{tau:.2f}  ' + '  '.join(
            f'{grid[(tau, K)]["total_detector_value"]:+.4f}' for K in k_grid)
        print(row)
    print('\ndetector-wins cells (total>0):', winners if winners else 'NONE in swept grid')


if __name__ == '__main__':
    main()
