#!/usr/bin/env python
"""Table II (tab:detection) recall / false-flag operating points, NEW backbone.

MEDIC residual flagging = pres & (R_corr > tau), where R_corr is the
BBSE-corrected per-class entropy residual from the repro isolation cache
(figs_repro/isolation_scores_cache.npz), evaluated on the forward weeks
(week_nums > reference_week). Definitions match paper Sec. V (tab:detection):

  Flags       : total flagged application-weeks over the forward year.
  Recall      : fraction of DEGRADED application-weeks (per-class F1 fell
                > 0.15 vs the reference week) that are flagged.
  False-flag  : fraction of HEALTHY application-weeks (F1 drop <= 0.05)
                that are flagged.

pres = present-and-scorable class-weeks: Ntrue >= NMIN and a finite, positive
reference-week F1 for that class (identical gate to build_flags_v5_w16.py).

Output: results/critics_repro/detection_operating_points_repro.json
CPU-only, sub-second; runs under SLURM per repo policy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='figs_repro/isolation_scores_cache.npz',
                    help='repro isolation cache with R_corr / F1_true / f1_ref / Ntrue')
    ap.add_argument('--reference_week', type=int, default=16)
    ap.add_argument('--taus', type=float, nargs='+',
                    default=[0.05, 0.10, 0.15, 0.22])
    ap.add_argument('--nmin', type=int, default=30, help='min true count to score a class-week')
    ap.add_argument('--deg_drop', type=float, default=0.15,
                    help='F1 drop threshold that defines a degraded class-week')
    ap.add_argument('--heal_drop', type=float, default=0.05,
                    help='F1 drop <= this defines a healthy class-week')
    ap.add_argument('--out', default='results/critics_repro/detection_operating_points_repro.json')
    args = ap.parse_args()

    cache = ROOT / args.cache
    z = np.load(cache, allow_pickle=True)
    wn = z['week_nums']
    fwd = wn > args.reference_week
    R = z['R_corr'][fwd]
    Nt = z['Ntrue'][fwd]
    f1ref = z['f1_ref']
    F1t = z['F1_true'][fwd]

    pres = (Nt >= args.nmin) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    drop = f1ref[None, :] - F1t
    deg = pres & (drop > args.deg_drop)
    heal = pres & (drop <= args.heal_drop)
    n_deg, n_heal = int(deg.sum()), int(heal.sum())

    rows = {}
    for tau in args.taus:
        f = pres & (R > tau)
        rows[f'{tau:.2f}'] = dict(
            tau=float(tau),
            flags=int(f.sum()),
            recall=float((f & deg).sum() / n_deg) if n_deg else float('nan'),
            false_flag=float((f & heal).sum() / n_heal) if n_heal else float('nan'),
        )
        print(f"tau={tau:.2f}: flags={rows[f'{tau:.2f}']['flags']} "
              f"recall={rows[f'{tau:.2f}']['recall']:.3f} "
              f"false_flag={rows[f'{tau:.2f}']['false_flag']:.3f}", flush=True)

    out = dict(
        backbone='clipmask+cosine (new)',
        cache=str(cache),
        reference_week=int(args.reference_week),
        fwd_weeks=int(fwd.sum()),
        n_degraded_class_weeks=n_deg,
        n_healthy_class_weeks=n_heal,
        nmin=int(args.nmin),
        deg_drop=float(args.deg_drop),
        heal_drop=float(args.heal_drop),
        operating_points=rows,
    )
    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)
    print(f'[written] {outp}', flush=True)


if __name__ == '__main__':
    main()
