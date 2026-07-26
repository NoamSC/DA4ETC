#!/usr/bin/env python
"""Flat (no-detector, uniform-labeling) maintenance FQ at an EXPLICIT per-week budget.

Motivation: the "no detector, same budget labeled uniformly" row of Table
tab:ablation is the flat arm of medic_k_crossover.py at K=10, whose budget is
flat_budget = round(K * mean_flagged_per_week) = 776 labels/week. But that is the
budget of the *crossover* RLLS-MEDIC arm (77.58 flagged apps/wk x 10), NOT the
budget of the headline MEDIC-narrow of Table tab:maint, which buys 19,225 labels
over the 36 evaluated weeks = 534 labels/week (annualized 27,800/yr). So the
ablation's uniform row spends ~45% MORE labels than MEDIC-narrow and is not a
like-for-like control.

This script reruns ONLY the flat arm (detector-free by construction: rc.prep_flat
ignores the flag panel) over the same FQ weeks (41-52), same all-180 macro-F1,
same cold balanced-LR head + no prior, for an explicit list of per-week budgets.
Budget b labels/week => b*36 total over weeks 17-52. b=534 exactly matches
MEDIC-narrow's 19,225-label budget; b=776 reproduces the current ablation flat
number (validation). Machinery imported verbatim from medic_k_crossover.py.

OUT: results/critics/flat_budget_matched_narrow.json
RUN (CPU-only, cpu-killable NO gres):
  python scripts/analysis/flat_budget_matched_narrow.py --budgets 388 534 543 776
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
import medic_fullrlls_maintenance as MM        # noqa: E402
from medic_k_crossover import flat_worker      # noqa: E402  (identical flat arm)
import joint_repair_allflagged as _jr          # noqa: E402
from joblib import Parallel, delayed           # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START
MIN_EVAL = 200                                 # same saturation guard as crossover
WEEKS_TOTAL = list(range(REF + 1, 53))         # 17..52 => label-total denominator (36 wk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', type=int, nargs='+', default=[388, 534, 543, 776])
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--out', default=str(ROOT / 'results/critics/flat_budget_matched_narrow.json'))
    args = ap.parse_args()
    weeks = list(range(FQ, 53))                # FQ eval weeks 41..52
    print(f'[cfg] flat budgets {args.budgets}  FQ weeks {weeks[0]}..{weeks[-1]}  REF={REF}', flush=True)

    ctx = rc.build_context(quick=False)
    wk_sizes = {w: len(_jr.load_week(w)[0]) for w in weeks}

    results = {}
    for b in args.budgets:
        t0 = time.time()
        fpacks = [MM.pack_of(rc.prep_flat(None, w, ctx['src_emb'], ctx['src_lab'],
                                          budget=min(b, wk_sizes[w] - MIN_EVAL)))
                  for w in weeks]
        saturated = any(b > wk_sizes[w] - MIN_EVAL for w in weeks)
        fres = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(flat_worker)(p, args.head_max_iter) for p in fpacks)
        ffq = float(np.mean([v for _, v in fres]))
        total = b * len(WEEKS_TOTAL)           # b labels/wk over 36 wk (17..52)
        results[str(b)] = dict(flat_fq=round(ffq, 4), budget_per_week=b,
                               total_labels_36wk=total,
                               annualized_labels=int(round(total * 52 / 36)),
                               saturated=bool(saturated))
        print(f'[b={b:4d}] flat FQ={ffq:.4f}  total(36wk)={total}  '
              f'annualized={int(round(total*52/36))}  saturated={saturated}  '
              f'({time.time()-t0:.0f}s)', flush=True)

    out = dict(regime='w16', reference_week=int(REF), fq_weeks=weeks,
               narrow_reference=dict(total_labels_36wk=19225, per_week=534,
                                     annualized=27800, fq=0.718),
               note='flat = detector-free uniform labeling; b=534 matches MEDIC-narrow '
                    '(19,225 labels/36wk); b=776 reproduces current ablation flat (K=10).',
               protocol='all-180 p2 macro-F1, FQ=41-52, cold balanced-LR head, no prior; '
                        'rc.prep_flat + flat_worker verbatim from medic_k_crossover.py',
               results=results)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=2)
    print(f'\n[json] -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
