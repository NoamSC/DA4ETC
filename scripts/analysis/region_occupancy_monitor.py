#!/usr/bin/env python
"""
Region-occupancy as a CONTINUOUS monitor (user question, 2026-07-03).
=====================================================================

The v2+ detector treats region collapse as a binary rule (predicted-region count
< 20 -> flag). Question: how does true degradation scale with *how much* of the
class has migrated out of its predicted region, and does a graded occupancy score
beat / complement the binary rule and the BBSE entropy residual?

Definitions (per class c, forward week t, reference week r):
  share(c,t)      = n_pred_c(t) / N(t)                (label-free)
  occ_ratio(c,t)  = share(c,t) / share(c,r)           (label-free; <1 = drained)
  truevol(c,t)    = (Ntrue_c(t)/N(t)) / (Ntrue_c(r)/N(r))   (oracle volume)
  mig_oracle(c,t) = occ_ratio / truevol               (occupancy net of volume)
  drop(c,t)       = f1_ref(c) - F1_true(c,t);  degraded iff drop > 0.15

Scores compared (AUROC over present cells, degraded vs healthy):
  s_occ   = -log(occ_ratio)          label-free, defined everywhere
  s_mig   = -log(mig_oracle)         oracle (upper bound: volume confound removed)
  R_corr                              BBSE entropy residual (NaN on dead regions)
  s_combo = max(pct(R_corr), pct(s_occ))   rank-fusion; NaN R_corr -> occ alone

Output: figs/repair/fig_region_occupancy_monitor.png + printed table.
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DELTA_DEG, N_MIN = 0.15, 30
REG = {
    'week16': dict(cache='figs/isolation_w16/isolation_scores_cache.npz', ref=16,
                   inf='results/inference_auditfix/week_16_vanilla_bs64'),
    'week1': dict(cache='figs/isolation/isolation_scores_cache.npz', ref=1,
                  inf='results/inference_auditfix/week_1_vanilla_bs64'),
}


def auroc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    m = np.isfinite(s)
    s, y = s[m], y[m]
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan, int(m.sum())
    order = np.argsort(s)
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # midranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    mid = csum - (cnt - 1) / 2.0
    ranks = mid[inv]
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), int(m.sum())


def pct_rank(x):
    """Percentile rank in [0,1] over finite entries; NaN stays NaN."""
    out = np.full_like(x, np.nan, dtype=float)
    m = np.isfinite(x)
    v = x[m]
    order = np.argsort(np.argsort(v))
    out[m] = order / max(len(v) - 1, 1)
    return out


def run(regime):
    cfg = REG[regime]
    z = np.load(ROOT / cfg['cache'], allow_pickle=True)
    wn = z['week_nums']
    fwd = wn > cfg['ref']
    weeks = [int(x) for x in wn[fwd]]
    R = z['R_corr'][fwd]
    F1t = z['F1_true'][fwd]
    Nt = z['Ntrue'][fwd]
    f1ref = z['f1_ref']
    T, C = R.shape

    # region counts + totals, reference then forward weeks
    def counts(w):
        p = np.load(ROOT / cfg['inf'] / f'WEEK-2022-{w:02d}.npz')['pred_labels']
        return np.bincount(p, minlength=C)[:C].astype(float), float(len(p))

    nref, Nref = counts(cfg['ref'])
    share_ref = nref / Nref
    d = np.load(ROOT / cfg['inf'] / f'WEEK-2022-{cfg["ref"]:02d}.npz')
    ntrue_ref = np.bincount(d['true_labels'], minlength=C)[:C].astype(float)

    occ = np.full((T, C), np.nan)
    mig = np.full((T, C), np.nan)
    for t, w in enumerate(weeks):
        nc, Nw = counts(w)
        share = nc / Nw
        with np.errstate(divide='ignore', invalid='ignore'):
            occ[t] = np.where(share_ref > 0, share / share_ref, np.nan)
            tv = (Nt[t] / Nw) / np.where(ntrue_ref > 0, ntrue_ref / Nref, np.nan)
            mig[t] = np.where(tv > 0, occ[t] / tv, np.nan)

    present = (Nt >= N_MIN) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    drop = f1ref[None, :] - F1t
    deg = present & (drop > DELTA_DEG)

    eps = 1e-6
    s_occ = -np.log(np.clip(occ, eps, None))
    s_mig = -np.log(np.clip(mig, eps, None))

    pm = present
    rows = {}
    for name, sc in [('R_corr (entropy residual)', R),
                     ('s_occ  (occupancy, label-free)', s_occ),
                     ('s_mig  (occupancy, oracle-volume)', s_mig)]:
        a, n = auroc(sc[pm], deg[pm])
        cov = float(np.isfinite(sc[pm]).mean())
        rows[name] = (a, cov)
    pr, po = pct_rank(R[pm]), pct_rank(s_occ[pm])
    combo = np.fmax(np.nan_to_num(pr, nan=0.0), po)
    a, _ = auroc(combo, deg[pm])
    rows['combo  max(pct R, pct occ)'] = (a, 1.0)

    # graded relationship: binned mean drop vs occ_ratio
    x = occ[pm & np.isfinite(drop)]
    y = drop[pm & np.isfinite(drop)]
    gd = deg[pm & np.isfinite(drop)]
    bins = np.array([0, .05, .1, .2, .35, .5, .7, .9, 1.1, 1.5, 3, 100])
    bi = np.digitize(x, bins) - 1
    curve = [(bins[i], bins[i + 1],
              float(np.nanmean(y[bi == i])) if (bi == i).sum() > 3 else np.nan,
              float(gd[bi == i].mean()) if (bi == i).sum() > 3 else np.nan,
              int((bi == i).sum()))
             for i in range(len(bins) - 1)]

    # dead-region cells recovered by graded score before hitting <20
    return dict(regime=regime, rows=rows, curve=curve, occ=occ, drop=drop,
                deg=deg, present=pm, R=R, weeks=weeks)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    res = {r: run(r) for r in ('week16', 'week1')}

    for r, o in res.items():
        print(f"\n=== {r} ===  (present cells {int(o['present'].sum())}, "
              f"degraded {int(o['deg'].sum())})")
        print(f"{'score':40s} {'AUROC':>7s} {'coverage':>9s}")
        for k, (a, c) in o['rows'].items():
            print(f"{k:40s} {a:7.3f} {c:9.2f}")
        print("occ_ratio bin -> mean F1 drop | P(degraded) | n")
        for lo, hi, md, pd_, n in o['curve']:
            if np.isfinite(md):
                print(f"  [{lo:5.2f},{hi:5.2f})  {md:+.3f}  {pd_:.2f}  n={n}")

    o = res['week16']
    pm, occ, drop, deg = o['present'], o['occ'], o['drop'], o['deg']
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    x = np.clip(occ[pm], 1e-3, 10)
    ax[0].scatter(x[~deg[pm]], drop[pm][~deg[pm]], s=4, alpha=.15, c='tab:gray',
                  label='healthy')
    ax[0].scatter(x[deg[pm]], drop[pm][deg[pm]], s=6, alpha=.4, c='tab:red',
                  label='degraded (drop>0.15)')
    cx = [(lo + hi) / 2 for lo, hi, md, _, n in o['curve'] if np.isfinite(md)]
    cy = [md for _, _, md, _, _ in o['curve'] if np.isfinite(md)]
    ax[0].plot(cx, cy, 'k-o', lw=2, ms=4, label='binned mean drop')
    ax[0].axvline(1.0, color='k', ls=':', lw=.8)
    ax[0].set_xscale('log'); ax[0].set_xlabel('occupancy ratio (predicted-region share vs ref)')
    ax[0].set_ylabel('F1 drop vs reference'); ax[0].legend(fontsize=8)
    ax[0].set_title('Degradation vs region occupancy (W16)')

    pdx = [(lo + hi) / 2 for lo, hi, _, pd_, n in o['curve'] if np.isfinite(pd_)]
    pdy = [pd_ for _, _, _, pd_, _ in o['curve'] if np.isfinite(pd_)]
    ax[1].plot(pdx, pdy, 'o-', c='tab:red')
    ax[1].set_xscale('log'); ax[1].set_xlabel('occupancy ratio')
    ax[1].set_ylabel('P(degraded)'); ax[1].set_ylim(0, 1)
    ax[1].axvline(1.0, color='k', ls=':', lw=.8)
    ax[1].set_title('Flag-worthiness is graded, not binary')

    labels = list(o['rows'].keys())
    vals = [o['rows'][k][0] for k in labels]
    short = ['R_corr', 's_occ', 's_mig (oracle)', 'combo']
    v1 = [res['week1']['rows'][k][0] for k in labels]
    xpos = np.arange(len(labels))
    ax[2].bar(xpos - .18, vals, .36, label='Week-16', color='tab:blue')
    ax[2].bar(xpos + .18, v1, .36, label='Week-1', color='tab:orange')
    ax[2].set_xticks(xpos); ax[2].set_xticklabels(short, fontsize=9)
    ax[2].set_ylabel('AUROC (degraded-cell detection)'); ax[2].set_ylim(.5, 1)
    ax[2].legend(fontsize=8); ax[2].set_title('Continuous occupancy vs entropy residual')
    for i, (a, b) in enumerate(zip(vals, v1)):
        ax[2].text(i - .18, a + .005, f'{a:.2f}', ha='center', fontsize=8)
        ax[2].text(i + .18, b + .005, f'{b:.2f}', ha='center', fontsize=8)

    fig.tight_layout()
    out = ROOT / 'figs/repair/fig_region_occupancy_monitor.png'
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out}")

    js = {r: {'auroc': {k: v[0] for k, v in o['rows'].items()},
              'curve': o['curve']} for r, o in res.items()}
    with open(ROOT / 'results/detection_round2/region_occupancy_monitor.json', 'w') as f:
        json.dump(js, f, indent=2, default=float)


if __name__ == '__main__':
    main()
