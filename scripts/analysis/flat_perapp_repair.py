#!/usr/bin/env python
"""
flat_perapp_repair -- isolate the LABEL-PRIOR component of flat's win.
=====================================================================

QUESTION (fork directive): the canonical CE "flat" buys BUDGET random flows/week,
so its buys are PROPORTIONAL to each app's current-week volume -> flat implicitly
carries the current-week label prior ("representative sampling = implicit label-
shift correction", one-pager mechanism #3). Does that prior explain flat's win?

TEST: replace random labeling with a FIXED amount PER APP -- uniform allocation
across present apps at the SAME total budget, so the buys DO NOT carry the volume
prior. Everything else (source cap, accumulating buys, cold LR head, P2 eval) is
byte-identical to rc.prep_flat.

  flat        : buy `budget` flows/week UNIFORMLY AT RANDOM from the week
                (freq(app) ~ current-week volume  => has the prior).   [rc.prep_flat]
  flat_perapp : buy ~budget/n_present flows PER APP, same total budget
                (freq(app) = uniform             => no volume prior).  [here]

If flat_perapp ~ flat  -> the prior is NOT why flat wins.
If flat_perapp < flat  -> the prior helps flat (representative sampling matters).
If flat_perapp > flat  -> uniform-per-app is even better (macro-F1 rewards breadth).

Protocol P2, CE week-16 vanilla embedder (same anchors as bank_management_repair).
Weeks are pre-cached once (avoids rc.prep_flat's O(W^2) reloading). The `flat` arm
here reproduces rc.ANCHORS['flat']=0.727 as a harness sanity check.

RUN (CPU-only, slurm cpu-killable, NO gpu gres):
  python scripts/analysis/flat_perapp_repair.py            # full weeks 17..52
  python scripts/analysis/flat_perapp_repair.py --quick    # 4-week smoke
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

_DEFAULT_DIR = 'results/inference_auditfix/week_16_vanilla_bs64'
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / _DEFAULT_DIR))
os.environ.setdefault('JR_REF_WEEK', '16')

import joint_repair_allflagged as jr          # noqa: E402
import repair_core as rc                        # noqa: E402
from joblib import Parallel, delayed           # noqa: E402

REF_WEEK = rc.REF_WEEK
FQ_START = rc.FQ_START
N_CLASSES = rc.N_CLASSES
BUDGET = rc.BUDGET
HEAD_CAP = rc.HEAD_CAP
SEL_SEED = rc.SEL_SEED
HEAD_SEED = rc.HEAD_SEED


# --------------------------------------------------------------------------- #
# One-time week cache: {w: (emb float32, lab int64)} for w in REF_WEEK..52.
# --------------------------------------------------------------------------- #
def build_cache(weeks):
    need = sorted(set([REF_WEEK] + list(range(REF_WEEK + 1, max(weeks) + 1))))
    cache = {}
    for w in need:
        e, l = jr.load_week(w)
        cache[w] = (e.astype(np.float32), l.astype(np.int64))
    return cache


def _source_from_cache(cache, head_cap, head_seed):
    """Cap head_cap/app from the ref week -- identical to rc.prep_flat's source."""
    src_X, src_lab = cache[REF_WEEK]
    rng = np.random.default_rng(head_seed)
    Xb, yb = [], []
    for cc in np.unique(src_lab):
        ii = np.where(src_lab == cc)[0]
        ii = ii[rng.choice(len(ii), min(head_cap, len(ii)), replace=False)]
        Xb.append(src_X[ii])
        yb.append(np.full(len(ii), cc))
    return Xb, yb


def _random_buy(cache, u, budget, sel_seed):
    """flat: `budget` flows chosen UNIFORMLY AT RANDOM from week u (carries the
    current-week volume prior). Byte-identical seed/logic to rc.prep_flat."""
    e_u, l_u = cache[u]
    srng = np.random.default_rng(sel_seed * 100000 + u)
    buy = srng.choice(len(e_u), min(budget, len(e_u)), replace=False)
    return buy


def _perapp_buy(cache, u, budget, sel_seed):
    """flat_perapp: ~budget/n_present flows PER APP (uniform allocation, no volume
    prior). Returns the selected row indices into week u. Same total budget as
    flat (modulo apps with fewer than per_app flows)."""
    e_u, l_u = cache[u]
    apps = np.unique(l_u)
    n_present = len(apps)
    per_app = max(1, int(round(budget / n_present)))
    srng = np.random.default_rng(sel_seed * 100000 + u)
    picks = []
    for cc in apps:
        ci = np.where(l_u == cc)[0]
        take = min(per_app, len(ci))
        picks.append(ci[srng.choice(len(ci), take, replace=False)])
    return np.concatenate(picks)


# --------------------------------------------------------------------------- #
# prep for both arms; only the per-week BUY function differs.
# --------------------------------------------------------------------------- #
def prep(cache, w, buy_fn, budget, head_cap, sel_seed, head_seed):
    emb_e, lab_e = cache[w]
    Xb, yb = _source_from_cache(cache, head_cap, head_seed)
    n_bought = 0
    for u in range(REF_WEEK + 1, w):                 # accumulate prior weeks' buys
        buy = buy_fn(cache, u, budget, sel_seed)
        e_u, l_u = cache[u]
        Xb.append(e_u[buy]); yb.append(l_u[buy]); n_bought += len(buy)
    buy = buy_fn(cache, w, budget, sel_seed)          # current week (held out)
    held = np.zeros(len(emb_e), bool); held[buy] = True
    Xb.append(emb_e[buy]); yb.append(lab_e[buy])
    n_bought += len(buy)
    Xb = np.vstack(Xb).astype(np.float64)
    yb = np.concatenate(yb)
    em = ~held
    payload = (w, Xb, yb, emb_e[em].astype(np.float64), lab_e[em], None)
    return payload, len(buy)   # current-week buy count = labels/wk for this arm


def run_arm(name, weeks, cache, budget, n_jobs, head_max_iter):
    buy_fn = _random_buy if name == 'flat' else _perapp_buy
    t0 = time.time()
    prepped = [prep(cache, w, buy_fn, budget, HEAD_CAP, SEL_SEED, HEAD_SEED)
               for w in weeks]
    payloads = [p for p, _ in prepped]
    per_week_buy = {w: nb for (w, _), (_, nb) in zip(
        [(p[0], None) for p in payloads].__iter__(), [(None, nb) for _, nb in prepped])}
    res = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(rc.fit_eval_lr)(p, head_max_iter) for p in payloads)
    curve = {w: f1 for (w, f1, _) in res}
    fqv = float(np.mean([curve[w] for w in weeks if w >= FQ_START])) if any(
        w >= FQ_START for w in weeks) else float('nan')
    who = float(np.mean([curve[w] for w in weeks]))
    print(f'[{name}] {len(weeks)}wk in {time.time()-t0:.0f}s  '
          f'FQ={fqv:.4f} whole={who:.4f}  labels/wk~{int(np.mean(list(per_week_buy.values())))}',
          flush=True)
    return curve, fqv, who, per_week_buy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--budget', type=int, default=BUDGET)
    ap.add_argument('--n_jobs', type=int, default=8)
    ap.add_argument('--head_max_iter', type=int, default=rc.HEAD_MAX_ITER)
    args = ap.parse_args()

    weeks = [30, 36, 42, 48] if args.quick else list(range(17, 53))
    print(f'[cache] loading weeks {REF_WEEK}..{max(weeks)} ...', flush=True)
    t0 = time.time()
    cache = build_cache(weeks)
    print(f'[cache] {len(cache)} weeks in {time.time()-t0:.0f}s; '
          f'dim {cache[REF_WEEK][0].shape[1]}', flush=True)

    out = {'protocol': 'P2 all-180 macroF1, CE wk16 vanilla, FQ 41-52',
           'budget': args.budget, 'quick': args.quick,
           'anchors': {'flat_expected': rc.ANCHORS['flat']},
           'arms': {}}
    for name in ('flat', 'flat_perapp'):
        curve, fqv, who, lw = run_arm(name, weeks, cache, args.budget,
                                      args.n_jobs, args.head_max_iter)
        out['arms'][name] = {'fq': fqv, 'whole': who,
                             'labels_per_week': float(np.mean(list(lw.values()))),
                             'per_week': {str(w): curve[w] for w in weeks}}

    # sanity: flat arm should reproduce the 0.727 anchor on the full run
    if not args.quick:
        try:
            rc.assert_anchor('flat', out['arms']['flat']['fq'], tol=0.015)
            out['flat_anchor_ok'] = True
        except AssertionError as e:
            out['flat_anchor_ok'] = False
            out['flat_anchor_msg'] = str(e)

    f = out['arms']['flat']['fq']; p = out['arms']['flat_perapp']['fq']
    out['delta_perapp_minus_flat'] = p - f
    verdict = ('prior NOT the reason (perapp ~ flat)' if abs(p - f) < 0.01 else
               'prior HELPS flat (perapp < flat)' if p < f else
               'uniform-per-app BEATS flat (macro breadth)')
    out['verdict'] = verdict

    tag = 'quick' if args.quick else 'full'
    op = ROOT / f'results/critics/flat_perapp_repair_{tag}.json'
    op.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(op, 'w'), indent=2)
    print('\n==== SUMMARY ====')
    print(f'flat         FQ={f:.4f}  labels/wk~{out["arms"]["flat"]["labels_per_week"]:.0f}')
    print(f'flat_perapp  FQ={p:.4f}  labels/wk~{out["arms"]["flat_perapp"]["labels_per_week"]:.0f}')
    print(f'delta(perapp-flat) = {p-f:+.4f}  ->  {verdict}')
    print('wrote', op, flush=True)


if __name__ == '__main__':
    main()
