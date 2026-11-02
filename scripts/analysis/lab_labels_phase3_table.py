#!/usr/bin/env python
"""One table for the paper restructure: FQ and gap closed of every Phase 3 head at ~900, ~4k, ~17k,
~54k and ~100k labeled flows per week, on one set of eval rows and anchors, under the BBSE prior and
with no prior, plus the BBSE-minus-none gain per head.

All rows: all-apps, equal split, lab recording sessions, dense pool, lag 1, FQ weeks 41-52, eval =
week w's standard embedding rows (same rows for the GPU refit, lab_labels_grid.fit_week, and the
networks, lab_labels_nettrain.run). Gap closed vs static 0.6246 / corrected weekly retrain 0.9161
(eval rows). Mean over seeds 0-2.

--ft_epochs 16 uses the 16-epoch fine-tune runs (ft_ep16) where all 3 seeds exist, else 8-epoch.
--scratch_epochs 60 likewise for scratch (scratch_ep60).
OUT: docs/results/LAB_LABELS_PHASE3_TABLE.md (and stdout)
RUN: python scripts/analysis/lab_labels_phase3_table.py [--ft_epochs 16]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NET = ROOT / 'results/critics_repro/lab_labels/points_net'
REF = ROOT / 'results/critics_repro/lab_labels/points_dense_gpu'
S0, R0 = 0.6246, 0.9161
BUDGETS = [('~900', 5, 1), ('~4k', 25, 1), ('~17k', 100, 1), ('~54k', 100, 4), ('~100k', 1000, 1)]
HEADS = [('refit', 'last-layer refit'), ('lpft', 'LP-FT'), ('lora', 'LoRA'), ('ft', 'full fine-tune'),
         ('scratch', 'retrain from scratch')]


def pid(K, S, s):
    return f'all_equal_K{K}_S{S}_I1_L1_client-asn-day_none_shipped_gnone_mp_s{s}'


def gap(f):
    return 100 * (f - S0) / (R0 - S0)


def runs(head, K, S, ep):
    if head == 'refit':
        fs = [REF / f'{pid(K, S, s)}.json' for s in range(3)]
        tag = 'GPU refit'
    else:
        base = {'ft': 8, 'scratch': 30}.get(head)
        tag = head if (ep.get(head) in (None, base)) else f'{head}_ep{ep[head]}'
        fs = [NET / f'{tag}__{pid(K, S, s)}.json' for s in range(3)]
        if head in ep and not all(f.exists() for f in fs):            # fall back to the base schedule
            tag = head
            fs = [NET / f'{head}__{pid(K, S, s)}.json' for s in range(3)]
    R = [json.load(open(f)) for f in fs if f.exists()]
    return R, tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ft_epochs', type=int, default=8)
    ap.add_argument('--scratch_epochs', type=int, default=30)
    a = ap.parse_args()
    ep = {'ft': a.ft_epochs, 'scratch': a.scratch_epochs}
    cells, tags, lw = {}, {}, {}
    for name, K, S in BUDGETS:
        for h, _ in HEADS:
            R, tag = runs(h, K, S, ep)
            cells[(name, h)] = R
            tags[(name, h)] = tag
            if h == 'refit':
                lw[name] = np.mean([r['labels_per_week'] for r in R])
    L = []
    L.append('# Phase 3 heads at five label budgets — one set of eval rows and anchors')
    L.append('')
    L.append('All-apps, equal split, lab recording sessions (client x DST_ASN x day), dense pool, lag 1, FQ = all-180 macro-F1 over '
             'weeks 41-52 on each week\'s standard eval rows (identical rows for every head). Gap closed = (FQ - 0.6246) / '
             '(0.9161 - 0.6246): static and the corrected weekly retrain (checkpoint on a train split), both on these eval rows. '
             'Mean over 3 seeds (std <= 0.005 everywhere; see LAB_LABELS_PHASE3.md). Budgets are the nearest Phase 3 grid point; '
             '~54k is S=4 sessions/app/week, the others S=1. Headline prior = frozen week-16 for every head, chosen on weeks '
             '17-40 only (+0.0062 mean weekly macro-F1 over BBSE across all heads x budgets; LAB_LABELS_PRIOR_SELECT.md); BBSE is '
             'the sensitivity block.')
    used = sorted({t for t in tags.values()})
    L.append(f'Runs used: {", ".join(used)}.')
    L.append('')
    for prior, title in [('w16_frozen', 'frozen week-16 prior (HEADLINE: chosen on weeks 17-40, LAB_LABELS_PRIOR_SELECT.md)'),
                         ('bbse', 'BBSE prior (sensitivity)'),
                         ('none', 'no prior correction')]:
        L.append(f'### FQ (gap closed), {title}')
        L.append('')
        L.append('| labels/wk | K, S | ' + ' | '.join(t for _, t in HEADS) + ' | best |')
        L.append('|---|---|' + '---|' * (len(HEADS) + 1))
        for name, K, S in BUDGETS:
            row, best = [], (-1, '')
            for h, t in HEADS:
                R = cells[(name, h)]
                if len(R) < 3:
                    row.append(f'n={len(R)}')
                    continue
                m = np.mean([r['fq_by_prior'][prior] for r in R])
                row.append(f'{m:.3f} ({gap(m):.0f}%)')
                best = max(best, (m, t))
            L.append(f'| {name} ({lw[name]:,.0f}) | {K}, {S} | ' + ' | '.join(row) + f' | {best[1]} |')
        L.append('')
    for prior, pname in [('w16_frozen', 'frozen week-16 prior'), ('bbse', 'BBSE prior')]:
        L.append(f'### Gain from the {pname} (FQ with it minus FQ with none), mean over 3 seeds [min..max over seeds]')
        L.append('')
        L.append('| labels/wk | ' + ' | '.join(t for _, t in HEADS) + ' |')
        L.append('|---|' + '---|' * len(HEADS))
        for name, K, S in BUDGETS:
            row = []
            for h, _ in HEADS:
                R = cells[(name, h)]
                d = [r['fq_by_prior'][prior] - r['fq_by_prior']['none'] for r in R]
                row.append(f'{np.mean(d):+.3f} [{min(d):+.3f}..{max(d):+.3f}]' if len(d) == 3 else f'n={len(d)}')
            L.append(f'| {name} | ' + ' | '.join(row) + ' |')
        L.append('')
    unif = []
    for name, K, S in BUDGETS:
        for h, t in HEADS:
            R = [r for r in cells[(name, h)] if 'bbse_unif_s' in r['fq_by_prior']]
            if len(R) == 3:
                unif.append(f'| {name} | {t} | ' + ' | '.join(
                    f"{np.mean([r['fq_by_prior'][k] for r in R]):.3f}" for k in ('none', 'bbse', 'bbse_unif_s')) + ' |')
    if unif:
        L.append('### Networks: source-prior convention (class-balanced sampling makes the implicit source prior uniform)')
        L.append('')
        L.append('| labels/wk | head | none | BBSE, source prior = bank counts | BBSE, source prior = uniform |')
        L.append('|---|---|---|---|---|')
        L.extend(unif)
        L.append('')
    txt = '\n'.join(L)
    print(txt)
    out = ROOT / 'docs/results/LAB_LABELS_PHASE3_TABLE.md'
    out.write_text(txt + '\n')
    print('wrote', out)




def phase3_doc():
    """Rewrite the main tables of docs/results/LAB_LABELS_PHASE3.md: all 10 Phase 3 cells, priors w16 (headline) / BBSE / none.
    Full fine-tune = 16 epochs where all 3 seeds exist (7 cells up to ~100k labels/wk), else the 8-epoch run (marked †)."""
    cellsKS = [(K, S) for K in (5, 25, 100, 1000, 1000000) for S in (1, 4)]
    T = []
    for prior, title in [('w16_frozen', 'frozen week-16 prior (HEADLINE, chosen on weeks 17-40)'), ('bbse', 'BBSE prior (sensitivity)'),
                         ('none', 'no prior')]:
        T += [f'### FQ, {title} (gap closed), mean ± std over n seeds', '',
              '| K | S | labels/wk | last-layer refit | LP-FT | LoRA | full fine-tune | retrain from scratch (30 ep) | best |',
              '|---|---|---|---|---|---|---|---|---|']
        for K, S in cellsKS:
            vals, best = [], (-1, '')
            Rr = [json.load(open(REF / f'{pid(K, S, s)}.json')) for s in range(3)]
            for h, t in HEADS:
                R, tag = runs(h, K, S, {'ft': 16})
                if not R:
                    vals.append('–'); continue
                v = [r['fq_by_prior'][prior] for r in R]
                mark = '†' if (h == 'ft' and tag == 'ft') else ''
                vals.append(f'{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f} ({gap(np.mean(v)):.0f}%){mark} n={len(v)}')
                best = max(best, (np.mean(v), t))
            T.append(f"| {'max' if K == 1000000 else K} | {S} | {np.mean([r['labels_per_week'] for r in Rr]):,.0f} | "
                     + ' | '.join(vals) + f' | {best[1]} |')
        T += ['', '† 8-epoch fine-tune (16-epoch rerun skipped at the three largest cells; it cannot change the order there).', '']
    p = ROOT / 'docs/results/LAB_LABELS_PHASE3.md'
    s = p.read_text()
    a = s.index('### FQ, ')
    b = s.index('## Where does the last-layer refit stop winning?')
    p.write_text(s[:a] + '\n'.join(T) + '\n' + s[b:])
    print('\n'.join(T))


if __name__ == '__main__':
    import sys
    if '--phase3_doc' in sys.argv:
        phase3_doc()
    else:
        main()
