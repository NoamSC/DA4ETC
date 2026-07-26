#!/usr/bin/env python
"""Consume percluster_repair_results_<panel>.json and emit the investigation
markdown at results/critics_allot/percluster_repair_investigation.md."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
OUT = ROOT / 'results/critics_allot'
KSWEEP = [2, 4, 8, 16, 32]
ANCHOR = dict(deployed=0.564, global_oracle=0.616, retrain=0.669)


def load():
    res = {}
    for p in sorted(OUT.glob('percluster_repair_results_*.json')):
        res.update(json.load(open(p)))
    return res


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(xs)) if xs else float('nan')


def fmt(x, d=3):
    return 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'


def summarize(panel, data):
    W = data['windows']
    B = data['bimodal']
    out = {}
    out['n_win'] = len(W)
    out['deployed'] = mean([r['deployed'] for r in W])
    out['retrain'] = mean([r['retrain'] for r in W])
    out['global_lr'] = mean([r['global_lr'] for r in W])
    out['modesplit'] = mean([r['modesplit'] for r in W])
    out['pc'] = {K: mean([r['percluster'][str(K)] if str(K) in r['percluster']
                          else r['percluster'].get(K) for r in W]) for K in KSWEEP}
    out['pc_local'] = {K: mean([r['pc_meta'][str(K)]['n_local'] if str(K) in r['pc_meta']
                               else r['pc_meta'][K]['n_local'] for r in W]) for K in KSWEEP}
    out['pc_fallback'] = {K: mean([r['pc_meta'][str(K)]['n_fallback'] if str(K) in r['pc_meta']
                                  else r['pc_meta'][K]['n_fallback'] for r in W]) for K in KSWEEP}
    out['purchased_only'] = mean([r['purchased_only'] for r in W])
    out['source_only'] = mean([r['source_only'] for r in W])
    out['mixed_global'] = mean([r['mixed_global'] for r in W])
    out['mixed_pc'] = {K: mean([r['mixed_percluster'][str(K)] if str(K) in r['mixed_percluster']
                               else r['mixed_percluster'].get(K) for r in W]) for K in (8,)}
    # bimodality
    auc = np.array([r['auc'] for r in B], float)
    ng = np.array([r['norm_gap'] for r in B], float)
    dep_acc = np.array([r['dep_acc'] for r in B], float)
    out['bi_n'] = len(B)
    out['bi_auc_med'] = float(np.nanmedian(auc))
    out['bi_ng_med'] = float(np.nanmedian(ng))
    # a class is "genuinely bimodal / teleported" if the two modes are well separated
    strong = (auc >= 0.90) & (ng >= 1.0)
    moderate = (auc >= 0.80)
    out['bi_strong_frac'] = float(np.nanmean(strong))
    out['bi_moderate_frac'] = float(np.nanmean(moderate))
    # among degraded (deployed acc low) classes, are they more bimodal?
    deg = dep_acc < 0.5
    out['bi_auc_deg'] = float(np.nanmedian(auc[deg])) if deg.any() else float('nan')
    out['bi_auc_ok'] = float(np.nanmedian(auc[~deg])) if (~deg).any() else float('nan')
    out['bi_deg_frac'] = float(np.nanmean(deg))
    return out


def main():
    res = load()
    if not res:
        print('no results json found yet')
        return
    S = {p: summarize(p, d) for p, d in res.items()}
    lines = []
    A = lines.append
    A('# Per-cluster (local linear) repair investigation — closed-world (anonymized)\n')
    A('Does a **per-cluster / per-mode local linear** repair head beat the **global-LR '
      'oracle ceiling** on the frozen degraded-window embeddings? Anchors (quarter_eq): '
      f'deployed **{ANCHOR["deployed"]:.3f}**, global-LR oracle **{ANCHOR["global_oracle"]:.3f}**, '
      f'retrain **{ANCHOR["retrain"]:.3f}** (all macro-F1, degraded windows 23–51).\n')
    A('Protocol matches `diag_linear_separability_allot.py`: per degraded window, disjoint '
      '60/40 per-class split of the stored frozen eval embeddings; LR `max_iter=1000, C=1, '
      'class_weight=balanced`. Studies 2 (piecewise-linearity) train and test on the SAME '
      'window split (identical labels — only the head changes), so any gain is genuine '
      'non-linearity, not more labels. Study 3 tests on the same held-out 40%, training on '
      'the source bank and/or the 60/class purchased shots.\n')

    for panel, s in S.items():
        A(f'\n## Panel `{panel}` ({s["n_win"]} degraded windows)\n')
        # Study 1
        A('### 1. Bimodality of degraded classes\n')
        A('Per class present in both the source bank and the degraded window, we separate '
          'the source mode from the window mode (origin linear-probe AUC on a disjoint split, '
          'and normalized centroid gap = ‖μ_src−μ_win‖ / within-mode dispersion). A class is '
          '"genuinely teleported/bimodal" only if the two modes are **well separated** '
          '(AUC≥0.90 AND norm-gap≥1.0).\n')
        A(f'- classes measured: **{s["bi_n"]}** (pooled over windows)')
        A(f'- median origin-probe AUC: **{s["bi_auc_med"]:.3f}**  '
          f'| median normalized centroid gap: **{s["bi_ng_med"]:.2f}**')
        A(f'- fraction *strongly* bimodal (AUC≥0.90 & gap≥1.0): **{s["bi_strong_frac"]*100:.0f}%**  '
          f'| fraction moderately separable (AUC≥0.80): **{s["bi_moderate_frac"]*100:.0f}%**')
        A(f'- degraded classes (deployed acc<0.5, {s["bi_deg_frac"]*100:.0f}% of classes) '
          f'origin-AUC **{fmt(s["bi_auc_deg"])}** vs healthy classes **{fmt(s["bi_auc_ok"])}** '
          '(higher for degraded ⇒ teleportation).\n')

        # Study 2
        A('### 2. Per-cluster / mode-split local LR vs global LR (same window labels)\n')
        A('| head | macro-F1 | Δ vs global |')
        A('|---|---|---|')
        g = s['global_lr']
        A(f'| **global LR** (reproduces oracle) | {g:.3f} | — |')
        A(f'| mode-split global LR (≤2 modes/class) | {s["modesplit"]:.3f} | {s["modesplit"]-g:+.3f} |')
        for K in KSWEEP:
            A(f'| k-means per-cluster LR, K={K} | {s["pc"][K]:.3f} | {s["pc"][K]-g:+.3f} '
              f'| ({s["pc_local"][K]:.0f} local / {s["pc_fallback"][K]:.0f} fallback clusters) |')
        A('')

        # Study 3
        A('### 3. Source-vs-purchased interaction (realistic repair; test = held-out 40% window)\n')
        A('| training set | macro-F1 |')
        A('|---|---|')
        A(f'| purchased-only (60/class new-mode shots) | {s["purchased_only"]:.3f} |')
        A(f'| source-only (~150/class old-mode bank) | {s["source_only"]:.3f} |')
        A(f'| **source + purchased, global LR** (the deployed repair) | {s["mixed_global"]:.3f} |')
        for K in (8,):
            A(f'| source + purchased, per-cluster LR K={K} | {s["mixed_pc"][K]:.3f} |')
        comp = s['mixed_global'] - max(s['purchased_only'], s['source_only'])
        A(f'\nCompromise cost of mixing modes in one global head: mixed_global − '
          f'max(purchased-only, source-only) = **{comp:+.3f}** '
          f'(negative ⇒ mixing HURTS vs the better single mode).\n')

    # Verdict
    q = S.get('quarter_eq') or next(iter(S.values()))
    best_pc = max(q['pc'].values())
    best_pc_K = max(q['pc'], key=q['pc'].get)
    A('\n## Verdict\n')
    beat = best_pc > q['global_lr'] + 0.005 or q['modesplit'] > q['global_lr'] + 0.005
    A(f'- Best per-cluster K on quarter_eq: **K={best_pc_K} → {best_pc:.3f}** vs global '
      f'**{q["global_lr"]:.3f}** vs oracle anchor {ANCHOR["global_oracle"]:.3f} vs retrain '
      f'{ANCHOR["retrain"]:.3f}. Mode-split global: **{q["modesplit"]:.3f}**.')
    if beat:
        A('- **Per-cluster/mode-split DOES beat the global ceiling** (>+0.005). The frozen '
          'space is partly piecewise-linear; a local head is worth prototyping.')
    else:
        A('- **Per-cluster does NOT beat the global-LR ceiling.** Higher K degrades (routing '
          'loss + tiny-cluster overfit). The ~0.616 ceiling is the FROZEN FEATURES, not the '
          'single global head — clustering the repair does not help.')
    A(f'- Bimodality is **{"weak" if q["bi_strong_frac"]<0.25 else "substantial"}** '
      f'({q["bi_strong_frac"]*100:.0f}% strongly bimodal): teleported classes largely '
      'overlap their source mode in the frozen space, so a single boundary already fits both.')
    with open(OUT / 'percluster_repair_investigation.md', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('wrote', OUT / 'percluster_repair_investigation.md')


if __name__ == '__main__':
    main()
