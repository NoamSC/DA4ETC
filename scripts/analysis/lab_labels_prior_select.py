#!/usr/bin/env python
"""Choose ONE prior for every head on weeks 17-40 only (never the final quarter) — user amendment 8, 2026-10-30.

Candidates: BBSE (current-week prior estimated label-free) vs frozen week-16 prior (source labels). Criterion: mean
weekly all-180 macro-F1 over weeks 17-40, averaged over every head (last-layer refit, LP-FT, LoRA, full fine-tune
16 ep, scratch 30 ep) and every budget of the paper table (~900, ~4k, ~17k, ~54k, ~100k labels/wk), seed 0. Both
priors are scored on the SAME fitted models and eval rows (paired). Source-prior convention: bank counts (as in every
reported table); the uniform-source variant is reported for the networks as a secondary check.

  --refit   fit the GPU last-layer refit on weeks 17-40 for the five budgets -> points_dense_gpu_w17-40/<pid>.json
            (the networks run via lab_labels_nettrain.py --weeks 17,...,40 -> points_net/<tag>_w17-40__<pid>.json)
  --report  decision table -> docs/results/LAB_LABELS_PRIOR_SELECT.md
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import numpy as np                                              # noqa: E402

WEEKS = list(range(17, 41))
BUDGETS = [('~900', 5, 1), ('~4k', 25, 1), ('~17k', 100, 1), ('~54k', 100, 4), ('~100k', 1000, 1)]
HEADS = [('refit', 'last-layer refit'), ('lpft', 'LP-FT'), ('lora', 'LoRA'), ('ft_ep16', 'full fine-tune (16 ep)'),
         ('scratch', 'retrain from scratch (30 ep)')]
BASE = ROOT / 'results/critics_repro/lab_labels'
REFIT_DIR = BASE / 'points_dense_gpu_w17-40'


def pid(K, S, s=0):
    return f'all_equal_K{K}_S{S}_I1_L1_client-asn-day_none_shipped_gnone_mp_s{s}'


def refit():
    import lab_labels_grid as G
    pts = G.build_grid()
    ctx = G.Ctx(pool='dense')
    for _, K, S in BUDGETS:
        p = pid(K, S)
        if (REFIT_DIR / f'{p}.json').exists():
            print('exists', p); continue
        G.run_point(ctx, p, pts[p], WEEKS, 1, REFIT_DIR, 'gpu')


def per_week(head, K, S):
    if head == 'refit':
        f = REFIT_DIR / f'{pid(K, S)}.json'
    else:
        f = BASE / 'points_net' / f'{head}_w17-40__{pid(K, S)}.json'
    if not f.exists():
        return None
    d = json.load(open(f))
    pw = d['per_week_by_prior']
    assert sorted(int(w) for w in pw) == WEEKS, f
    return pw


def report():
    rows, cells = [], []
    for name, K, S in BUDGETS:
        for h, t in HEADS:
            pw = per_week(h, K, S)
            if pw is None:
                rows.append(f'| {name} | {t} | missing | | | |')
                continue
            b = np.mean([pw[str(w)]['bbse'] for w in WEEKS])
            f = np.mean([pw[str(w)]['w16_frozen'] for w in WEEKS])
            n = np.mean([pw[str(w)]['none'] for w in WEEKS])
            wins = sum(pw[str(w)]['w16_frozen'] > pw[str(w)]['bbse'] for w in WEEKS)
            extra = ''
            if 'bbse_unif_s' in pw[str(WEEKS[0])]:
                bu = np.mean([pw[str(w)]['bbse_unif_s'] for w in WEEKS])
                fu = np.mean([pw[str(w)]['w16_frozen_unif_s'] for w in WEEKS])
                extra = f'{bu:.3f} / {fu:.3f}'
            cells.append(dict(budget=name, head=t, bbse=b, w16=f, none=n))
            rows.append(f'| {name} | {t} | {n:.3f} | {b:.3f} | {f:.3f} | {f - b:+.4f} | {wins}/24 | {extra} |')
    L = ['# Prior choice on weeks 17-40 (never the final quarter)', '',
         'Criterion (user, 2026-10-30): mean weekly all-180 macro-F1 over weeks 17-40, BBSE vs frozen week-16 prior, averaged over '
         'every head and every budget of the paper table; seed 0; both priors on the same fitted models and eval rows. '
         'All-apps, equal split, lab sessions S as listed, dense pool, lag 1. Source-prior convention = bank counts (as in every '
         'table); the networks also report the uniform-source variant.', '',
         '| budget | head | none | BBSE | frozen week-16 | w16 - BBSE | weeks w16 > BBSE | networks, uniform source: BBSE / w16 |',
         '|---|---|---|---|---|---|---|---|']
    L += rows
    if len(cells) == len(BUDGETS) * len(HEADS):
        b = np.mean([c['bbse'] for c in cells]); f = np.mean([c['w16'] for c in cells])
        d = np.array([c['w16'] - c['bbse'] for c in cells])
        win = 'frozen week-16' if f > b else 'BBSE'
        L += ['', f'**Decision: {win}.** Mean over {len(cells)} head x budget cells: BBSE {b:.4f}, frozen week-16 {f:.4f} '
              f'(w16 - BBSE = {f - b:+.4f}; per-cell range {d.min():+.4f}..{d.max():+.4f}; w16 higher in {(d > 0).sum()}/{len(d)} cells).']
        for h, t in HEADS:
            dh = [c['w16'] - c['bbse'] for c in cells if c['head'] == t]
            L.append(f'- {t}: w16 - BBSE mean {np.mean(dh):+.4f} over the five budgets')
    else:
        L += ['', f'INCOMPLETE: {len(cells)}/{len(BUDGETS) * len(HEADS)} cells.']
    txt = '\n'.join(L)
    print(txt)
    (ROOT / 'docs/results/LAB_LABELS_PRIOR_SELECT.md').write_text(txt + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--refit', action='store_true')
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    if a.refit:
        refit()
    if a.report:
        report()
