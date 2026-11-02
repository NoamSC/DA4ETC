#!/usr/bin/env python
"""
Build the UPGRADED detector flag matrix (detector v2) for the repair pipeline.
==============================================================================

Rule (validated by the detection-gap diagnostic, Week-16: recall 0.710 -> 0.826 at
bleed 4.9 -> 8.3%):
  flag(c,t) = [R_corr(c,t) > thr]  OR  [dead-region(c,t)]
  then LATCH: once flagged, stay flagged until R_corr < release (NaN holds the latch).
dead-region(c,t): class c had a healthy reference region (f1_ref>0) but its PREDICTED
region this week has < MIN_REGION samples -- total collapse makes the entropy residual
undefined (NaN), so the deepest breaks are invisible to the score alone.

Output: results/detection_gap/flags_v2_<regime>.npz  {flags: [T,180] bool, weeks: [T]}
Consumed by joint_repair_discriminative.py --flags.
"""
import argparse, glob, re
from pathlib import Path
import numpy as np

MIN_REGION = 20
REG = {
    'week16': dict(cache='figs/isolation_w16/isolation_scores_cache.npz', ref=16,
                   thr=0.21595234348064105, release=0.15,
                   inf='results/inference_auditfix/week_16_vanilla_bs64'),
    'week1': dict(cache='figs/isolation/isolation_scores_cache.npz', ref=1,
                  thr=0.3536258632788629, release=0.15,
                  inf='results/inference_auditfix/week_1_vanilla_bs64'),
}


def region_counts(inf, weeks, n=180):
    out = np.zeros((len(weeks), n), int)
    for t, w in enumerate(weeks):
        p = np.load(Path(inf) / f'WEEK-2022-{int(w):02d}.npz')['pred_labels']
        cnt = np.bincount(p, minlength=n)
        out[t] = cnt[:n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--regime', choices=list(REG), required=True)
    args = ap.parse_args()
    cfg = REG[args.regime]
    z = np.load(cfg['cache'], allow_pickle=True)
    wn = z['week_nums']; fwd = wn > cfg['ref']; weeks = [int(x) for x in wn[fwd]]
    R = z['R_corr'][fwd]; Nt = z['Ntrue'][fwd]; f1ref = z['f1_ref']
    present = (Nt >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    nobs = region_counts(cfg['inf'], weeks)
    dead = present & (nobs < MIN_REGION) & (f1ref[None, :] > 0)
    raw = present & ((R > cfg['thr']) | dead)
    flags = raw.copy()
    for c in range(flags.shape[1]):           # latch per class
        on = False
        for t in range(flags.shape[0]):
            if raw[t, c]:
                on = True
            elif on and np.isfinite(R[t, c]) and R[t, c] < cfg['release']:
                on = False
            flags[t, c] = on and present[t, c]
    out = f'results/detection_gap/flags_v2_{args.regime}.npz'
    np.savez(out, flags=flags, weeks=np.array(weeks))
    base = present & (R > cfg['thr'])
    print(f"{args.regime}: base flags {int(base.sum())} -> v2 flags {int(flags.sum())} "
          f"(dead-region cells {int(dead.sum())}) over {len(weeks)} wk x present "
          f"{int(present.sum())} -> {out}")


if __name__ == '__main__':
    main()
