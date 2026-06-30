#!/usr/bin/env python
"""Tabulate the repair bake-off: for each variant output, mean repaired recall over all
flagged-degraded class-weeks and over the 20 WORST-degraded classes (the diagnostic's
hard cases), plus lift over the frozen 'before'. Reads the harness metrics.json directly
(fast); run hybrid_compare on the winners for the full paper metrics.

    python scripts/analysis/repair_variants/leaderboard.py --regime week16
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np

DELTA = 0.15; NMIN = 30
LABEL_MAP = '/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json'
CACHE = {'week16': ('figs/isolation_w16/isolation_scores_cache.npz', 16),
         'week1': ('figs/isolation/isolation_scores_cache.npz', 1)}


def worst20(regime):
    cache, ref = CACHE[regime]
    z = np.load(cache, allow_pickle=True); wn = z['week_nums']; fwd = wn > ref
    F1t = z['F1_true'][fwd]; Nt = z['Ntrue'][fwd]; f1ref = z['f1_ref']
    present = (Nt >= NMIN) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    deg = present & (f1ref[None, :] - F1t > DELTA)
    cl = [(c, np.nanmean(F1t[deg[:, c], c])) for c in range(180) if deg[:, c].sum() >= 2]
    cl.sort(key=lambda x: x[1])
    name2idx = json.load(open(LABEL_MAP)); idx2name = {v: k for k, v in name2idx.items()}
    return {idx2name.get(c, str(c)) for c, _ in cl[:20]}


def score(path, w20):
    d = json.load(open(path)); H = d['repaired_class_history']
    allr, allb, wr = [], [], []
    for nm, es in H.items():
        for e in es:
            a = e['after_ncm_recall']['mean']; b = e['before_recall']
            allr.append(a); allb.append(b)
            if nm in w20:
                wr.append(a)
    return dict(n=len(allr), before=np.mean(allb), after=np.mean(allr),
                lift=np.mean(allr) - np.mean(allb), worst20=np.mean(wr) if wr else float('nan'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--regime', default='week16'); a = ap.parse_args()
    w20 = worst20(a.regime)
    rows = []
    for p in sorted(glob.glob(f'results/repair/var_*_{a.regime}/metrics.json')):
        v = Path(p).parent.name.replace('var_', '').replace(f'_{a.regime}', '')
        try:
            rows.append((v, score(p, w20)))
        except Exception as e:
            rows.append((v, dict(n=0, before=0, after=0, lift=0, worst20=float('nan'), err=str(e))))
    rows.sort(key=lambda r: -r[1]['after'])
    print(f"\n=== repair bake-off: {a.regime} (mean repaired recall over flagged-degraded class-weeks) ===")
    print(f"{'variant':18s}{'n':>6s}{'before':>9s}{'after':>9s}{'lift':>8s}{'worst20':>9s}")
    base = next((r[1]['after'] for r in rows if r[0] == 'ncm'), None)
    for v, s in rows:
        d = f"{s['after']-base:+.3f}" if base is not None else ''
        print(f"{v:18s}{s['n']:>6d}{s['before']:>9.3f}{s['after']:>9.3f}{s['lift']:>8.3f}{s['worst20']:>9.3f}  vs ncm {d}")


if __name__ == '__main__':
    main()
