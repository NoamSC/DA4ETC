#!/usr/bin/env python
"""
Hybrid (DANN + few-shot repair) vs every baseline, one regime, fixed methodology.
=================================================================================

Rows: do-nothing (frozen) | BN-stats | TENT | CoTTA | DANN-diagonal | Ours
(frozen+repair) | Hybrid (DANN+repair) | Retrain ceiling (weekly).
Columns: overall accuracy, mean recall on degraded class-weeks, mean recall on the
20 worst-degraded classes, year-end (last-12-wk) macro-F1, #classes kept usable
(F1>=0.5)/wk.

"Ours" = frozen base + repair deployed (deploy-if-helps) on every flagged
(R_corr>thr) AND degraded class-week.  "Hybrid" = DANN base + repair, same rule.
By default both use the FROZEN-embedding repair (the analytic hybrid).  Pass
--dann_repair <metrics.json> to use a repair rebuilt in DANN's embedding space (the
end-to-end hybrid) for the Hybrid row.

    python scripts/analysis/hybrid_compare.py --regime week16
    python scripts/analysis/hybrid_compare.py --regime week1  --dann_repair results/repair/joint_repair_allflagged_dann_w01_v01/metrics.json

Numbers match the analytic-hybrid exploration when --dann_repair is omitted.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

DELTA_DEG = 0.15
N_MIN = 30
LABEL_MAP = '/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json'
B = 'results/inference_auditfix/'

REGIMES = {
    'week1': dict(cache='figs/isolation/isolation_scores_cache.npz', ref=1,
                  thr=0.3536258632788629, frozen=B+'week_1_vanilla_bs64',
                  dann='results/inference/dann_fwd_w01_diagonal',
                  repair='results/repair/joint_repair_allflagged_w1_v01/metrics.json',
                  tta={'BN-stats': B+'week_1_bnstats_bs64', 'TENT': B+'week_1_tent_bs64',
                       'CoTTA': B+'week_1_cotta_bs64'}),
    'week16': dict(cache='figs/isolation_w16/isolation_scores_cache.npz', ref=16,
                   thr=0.21595234348064105, frozen=B+'week_16_vanilla_bs64',
                   dann='results/inference/dann_fwd_w16_diagonal',
                   repair='results/repair/joint_repair_allflagged_v01/metrics.json',
                   tta={'BN-stats': B+'week_16_bnstats_bs64', 'TENT': B+'week_16_tent_bs64',
                        'CoTTA': B+'week_16_cotta_bs64'}),
}


def repmap(path, key, name2idx):
    if not path or not Path(path).exists():
        return {}
    H = json.load(open(path)).get('repaired_class_history', {})
    d = {}
    for nm, es in H.items():
        i = name2idx.get(nm)
        if i is None:
            continue
        for e in es:
            if e.get('is_false_alarm'):
                continue
            v = e[key]
            d[(i, int(e['week']))] = v['mean'] if isinstance(v, dict) else v
    return d


def panels(inf, weeks, nc=180):
    REC, F1 = {}, {}
    for w in weeks:
        f = Path(inf) / f'WEEK-2022-{int(w):02d}.npz'
        if not f.exists():
            continue
        d = np.load(f); t = d['true_labels']; p = d['pred_labels']
        rec = np.full(nc, np.nan); f1 = np.full(nc, np.nan)
        for c in range(nc):
            m = t == c; tp = int(((p == c) & m).sum()); fp = int(((p == c) & ~m).sum()); fn = int((m & (p != c)).sum())
            if m.sum() > 0:
                r = tp / (tp + fn) if tp + fn else 0.0; pr = tp / (tp + fp) if tp + fp else 0.0
                rec[c] = r; f1[c] = 0.0 if (pr + r) == 0 else 2 * pr * r / (pr + r)
        REC[int(w)] = rec; F1[int(w)] = f1
    return REC, F1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--regime', choices=list(REGIMES), required=True)
    ap.add_argument('--dann_repair', default=None,
                    help='repair metrics rebuilt in DANN embedding space (end-to-end hybrid)')
    ap.add_argument('--repair', default=None,
                    help='override the few-shot repair metrics.json used for the Ours row '
                         '(for benchmarking repair variants); same schema as joint_repair_allflagged')
    ap.add_argument('--output', default=None)
    args = ap.parse_args()
    cfg = dict(REGIMES[args.regime])
    if args.repair:
        cfg['repair'] = args.repair
    name2idx = json.load(open(LABEL_MAP))

    z = np.load(cfg['cache'], allow_pickle=True)
    wn = z['week_nums']; fwd = wn > cfg['ref']; wnf = [int(w) for w in wn[fwd]]
    F1t = z['F1_true'][fwd]; Nt = z['Ntrue'][fwd]; f1ref = z['f1_ref']; Rc = z['R_corr'][fwd]
    present = (Nt >= N_MIN) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    drop = f1ref[None, :] - F1t; deg = present & (drop > DELTA_DEG)
    thr = cfg['thr']
    cl = [(c, np.nanmean(F1t[deg[:, c], c])) for c in range(180) if deg[:, c].sum() >= 2]
    cl.sort(key=lambda x: x[1]); worst20 = {c for c, _ in cl[:20]}

    Rrec = repmap(cfg['repair'], 'after_ncm_recall', name2idx)
    Rf1 = repmap(cfg['repair'], 'after_ncm_f1', name2idx)
    Drec = repmap(args.dann_repair, 'after_ncm_recall', name2idx) or Rrec
    Df1 = repmap(args.dann_repair, 'after_ncm_f1', name2idx) or Rf1

    def val(base, w, c, t, sub):
        # Deploy the repair on every class-week it produced (its keys already encode the
        # monitor's flagged-and-degraded set -- frozen R_corr for Rrec, DANN R_corr for a
        # DANN-space repair), keeping it only where it beats the base (deploy-if-helps).
        x = base[w][c] if (w in base and np.isfinite(base[w][c])) else np.nan
        if sub and (c, w) in sub:
            x = max(x if np.isfinite(x) else 0.0, sub[(c, w)])
        return x

    def metrics(REC, F1, subr=None, subf=None):
        num = den = 0; dr = []; tw = []; yf = []; kp = []
        last = set(wnf[-12:])
        for t, w in enumerate(wnf):
            if w not in REC:
                continue
            cnt = 0
            for c in range(180):
                if not present[t, c]:
                    continue
                xr = val(REC, w, c, t, subr); xf = val(F1, w, c, t, subf)
                if np.isfinite(xr):
                    num += xr * Nt[t, c]; den += Nt[t, c]
                if deg[t, c] and np.isfinite(xr):
                    dr.append(xr)
                    if c in worst20:
                        tw.append(xr)
                if np.isfinite(xf) and xf >= 0.5:
                    cnt += 1
            kp.append(cnt)
            if w in last:
                col = [val(F1, w, c, t, subf) for c in range(180) if present[t, c]]
                col = [x for x in col if np.isfinite(x)]
                if col:
                    yf.append(np.mean(col))
        return dict(acc=round(num / den, 3), deg=round(float(np.mean(dr)), 3),
                    top20=round(float(np.mean(tw)), 3), yrend=round(float(np.mean(yf)), 3),
                    kept=round(float(np.mean(kp)), 1))

    pf = panels(cfg['frozen'], wnf); pd = panels(cfg['dann'], wnf)
    rows = [('Do nothing (frozen)', '0', metrics(*pf))]
    for name, d in cfg['tta'].items():
        if Path(d).exists():
            rows.append((name, '0', metrics(*panels(d, wnf))))
    rows.append(('DANN-diagonal', '0', metrics(*pd)))
    rows.append(('Ours (frozen+repair)', '25k', metrics(*pf, Rrec, Rf1)))
    hyb_tag = 'Hybrid (DANN+repair, e2e)' if args.dann_repair else 'Hybrid (DANN+repair)'
    rows.append((hyb_tag, '25k', metrics(*pd, Drec, Df1)))
    # ceiling = weekly retrain ~ reference-level (source-week self-inference)
    rr, rf = panels(cfg['frozen'], [cfg['ref']])
    if cfg['ref'] in rr:
        ref_deg = np.nanmean([rr[cfg['ref']][c] for c in range(180) if deg[:, c].sum() >= 1 and np.isfinite(rr[cfg['ref']][c])])
        ref_tw = np.nanmean([rr[cfg['ref']][c] for c in worst20 if np.isfinite(rr[cfg['ref']][c])])
        ref_kept = sum(1 for c in range(180) if np.isfinite(rf[cfg['ref']][c]) and rf[cfg['ref']][c] >= 0.5 and f1ref[c] > 0)
        ref_acc = float(np.nanmean(rr[cfg['ref']][np.isfinite(rr[cfg['ref']]) & (f1ref > 0)]))
        rows.append(('Retrain (weekly=ceiling)', '430M',
                     dict(acc=round(ref_acc, 3), deg=round(float(ref_deg), 3),
                          top20=round(float(ref_tw), 3), yrend=round(float(np.nanmean(f1ref[f1ref > 0])), 3),
                          kept=ref_kept)))

    hdr = f"{'strategy':28s}{'labels/yr':>10s}{'ovr.acc':>9s}{'deg.acc':>9s}{'top20':>8s}{'yrEndF1':>9s}{'kept':>7s}"
    print(f"\n=== {args.regime} (ref wk{cfg['ref']}, {len(wnf)} fwd weeks) ==="); print(hdr); print('-' * len(hdr))
    for name, lab, r in rows:
        print(f"{name:28s}{lab:>10s}{r['acc']:>9.3f}{r['deg']:>9.3f}{r['top20']:>8.3f}{r['yrend']:>9.3f}{r['kept']:>7.0f}")
    if args.output:
        json.dump([{'strategy': n, 'labels': l, **r} for n, l, r in rows], open(args.output, 'w'), indent=2)


if __name__ == '__main__':
    main()
