#!/usr/bin/env python
"""Across-SEED standard deviation for the trained/adapted rows of Table V.

Complements table5_error_bars.py (which gives eval-bootstrap std with the model
held fixed). This measures the OTHER uncertainty a reviewer needs: run-to-run
variance from the training/adaptation random seed. For each trained baseline we
gather up to 5 seeds {1,2,3,4,42}, compute the POINT whole-year and
final-quarter macro-F1 per seed, and report mean +/- std(ddof=1) across seeds.

Two seed regimes (footnoted in the paper):
  offline-trained models (DANN, UniAlign): seed varies TRAINING; eval flows are
      held fixed at seed 42 (identical to the Table V protocol), so only the
      trained model differs. Clean training-seed variance.
  online-adapted models (AdaBN, TENT, CoTTA, Self-training, DroidEvolver++):
      seed varies the full inference/adaptation run (data subsample + adaptation
      RNG). Upper-bounds their run variance; they sit below the untouched model
      either way.

Point estimates are the canonical seed-42 numbers already in Table V.
Output: results/critics/table5_seed_std.json  (+ printed table)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
VAN = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
N = 180
WEEKS = list(range(17, 53))
UNTOUCHED_WHOLE = 0.645
UNTOUCHED_FQ = 0.573

# method -> {seed: result_dir}. seed 42 = existing canonical dir.
SEED_DIRS = {
    'DANN': {42: 'results/inference/dann_fwd_w16_diagonal',
             **{s: f'results/inference/dann_fwd_w16_diagonal_seed{s}' for s in (1, 2, 3, 4)}},
    'UniAlign': {42: 'results/inference/baseline_unialign_w16',
                 **{s: f'results/inference/baseline_unialign_w16_seed{s}' for s in (1, 2, 3, 4)}},
    'CoTTA': {42: 'results/inference_auditfix/week_16_cotta_bs256',
              **{s: f'results/inference/seed_cotta_w16_seed{s}' for s in (1, 2, 3, 4)}},
    'TENT': {42: 'results/inference_auditfix/week_16_tent_bs64',
             **{s: f'results/inference/seed_tent_w16_seed{s}' for s in (1, 2, 3, 4)}},
    'AdaBN': {s: f'results/inference/seed_bnstats_w16_seed{s}' for s in (1, 2, 3, 4)},
    'Self-training': {42: 'results/inference/baseline_netttt_st_w16',
                      **{s: f'results/inference/seed_netttt_st_w16_seed{s}' for s in (1, 2, 3, 4)}},
    'DroidEvolver++': {42: 'results/inference/baseline_droidevolver_w16',
                       **{s: f'results/inference/seed_droidevolver_w16_seed{s}' for s in (1, 2, 3, 4)}},
}
# regime tag for the JSON / footnote
REGIME = {'DANN': 'train', 'UniAlign': 'train', 'CoTTA': 'run', 'TENT': 'run',
          'AdaBN': 'run', 'Self-training': 'run', 'DroidEvolver++': 'run'}


def macro_f1(true, pred):
    tp = np.bincount(true[true == pred], minlength=N)[:N]
    pc = np.bincount(pred, minlength=N)[:N]
    tc = np.bincount(true, minlength=N)[:N]
    denom = pc + tc
    f1 = np.divide(2 * tp, denom, out=np.zeros(N, float), where=denom > 0)
    return float(np.mean(f1))


def sub_info(w):
    v = np.load(VAN / f'WEEK-2022-{w:02d}.npz')
    return v['true_labels'], v['embedding_indices']


def rows_dir(dirname, weeks=WEEKS):
    """{week: (true, pred)} on the method's eval set (verbatim p2 alignment)."""
    out = {}
    for w in weeks:
        p = ROOT / dirname / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        d = np.load(p)
        t_v, sub = sub_info(w)
        t, pr = d['true_labels'], d['pred_labels']
        if len(t) == len(t_v) and np.array_equal(t, t_v):
            t, pr = t[sub], pr[sub]
        out[w] = (np.asarray(t), np.asarray(pr))
    return out


def whole_fq(rows, weeks):
    """(whole-year, final-quarter) macro-F1 over a FIXED week set."""
    fqw = [w for w in weeks if w >= 41]
    whole = float(np.mean([macro_f1(*rows[w]) for w in weeks]))
    fq = float(np.mean([macro_f1(*rows[w]) for w in fqw])) if fqw else float('nan')
    return whole, fq


def main():
    results = {}
    print(f"{'Method':16s} {'n':>2s}  {'whole mean±std':>18s}  {'FQ mean±std':>18s}   seeds(whole)")
    print('-' * 88)
    for method, dirs in SEED_DIRS.items():
        # load each seed's per-week rows; keep seeds with >=30 weeks in range
        seed_rows = {}
        for seed, d in sorted(dirs.items()):
            r = rows_dir(d)
            if len(r) >= 30:
                seed_rows[seed] = r
        if not seed_rows:
            print(f"{method:16s}  0  (no seed dirs present yet)")
            results[method] = {'n': 0, 'regime': REGIME[method], 'per_seed': {}}
            continue
        # common week set across all kept seeds -> apples-to-apples comparison
        common = sorted(set.intersection(*[set(r) for r in seed_rows.values()]))
        per_seed = {}
        for seed, r in seed_rows.items():
            wh, fq = whole_fq(r, common)
            per_seed[seed] = {'whole': wh, 'fq': fq, 'weeks': len(common)}
        w = np.array([v['whole'] for v in per_seed.values()])
        f = np.array([v['fq'] for v in per_seed.values()])
        n = len(w)
        w_mean, w_std = float(w.mean()), float(w.std(ddof=1)) if n > 1 else 0.0
        f_mean, f_std = float(f.mean()), float(f.std(ddof=1)) if n > 1 else 0.0
        results[method] = {
            'n': n, 'regime': REGIME[method],
            'whole_mean': w_mean, 'whole_std': w_std,
            'fq_mean': f_mean, 'fq_std': f_std,
            'whole_vs_untouched': w_mean - UNTOUCHED_WHOLE,
            'sigmas_above_untouched': (w_mean - UNTOUCHED_WHOLE) / w_std if w_std > 0 else float('inf'),
            'per_seed': per_seed,
        }
        seedstr = ' '.join(f'{s}:{per_seed[s]["whole"]:.3f}' for s in sorted(per_seed))
        print(f"{method:16s} {n:>2d}  {w_mean:.4f}±{w_std:.4f}   {f_mean:.4f}±{f_std:.4f}   {seedstr}")

    print('-' * 88)
    print(f"{'Untouched (ref)':16s}      {UNTOUCHED_WHOLE:.4f}            {UNTOUCHED_FQ:.4f}")
    out = ROOT / 'results/critics/table5_seed_std.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({'untouched_whole': UNTOUCHED_WHOLE, 'untouched_fq': UNTOUCHED_FQ,
               'seeds': [1, 2, 3, 4, 42], 'methods': results,
               'note': 'seed std across training/adaptation seeds; regime=train holds eval flows '
                       'fixed (seed 42), regime=run varies the full inference seed'},
              open(out, 'w'), indent=2)
    print(f"\n[json] -> {out}")


if __name__ == '__main__':
    main()
