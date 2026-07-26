#!/usr/bin/env python
"""
CNN-backbone variant of the maintenance-strategies paper figure (backbone
ablation: ConfigurableCNN on 256x256 flowpics instead of Multimodal_CESNET).
Six curves per regime, catalogue macro-F1 over present classes, identical eval
protocol for all (data_sample_frac=0.1, seed=42, same present-class mask):

  Deployed model   frozen CNN source, results/inference/cesnet-tls-year22/cnn
  Retrain weekly   model week_w evaluated on week w (diagonal), exps/cesnet_cnn
  Retrain every 6 months  deployed until week 27 / 42, then that week's model fwd
  DANN             per-week transductive diagonal (CNN sweeps)
  CoTTA            bs256, per-week reset (auditfix protocol)
  Ours             detector v5 (quantile-transferred calibration) + paid-bank
                   weekly linear head, parsed from the run_cnn_flags_and_repair logs

Requires (see the run_cnn_* slurm files):
  figs/isolation{_w16}_cnn/isolation_scores_cache.npz
  results/inference/cesnet-tls-year22/cnn/{weekly_retrain_diagonal,
      retrain_w27_fwd,retrain_w42_fwd,dann_fwd_w{16,01}_diagonal,
      cotta_bs256_train_week_{16,01}}
  logs/*discdetv5cnn_*.out / logs/*discdetv5w1cnn_*.out
Output: figs/repair/fig_maintenance_strategies_cnn.{png,pdf}
"""
import glob, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CNN = 'results/inference/cesnet-tls-year22/cnn'


def parse_log(pat):
    fs = sorted(glob.glob(str(ROOT / pat)))
    A = {}
    if fs:
        for line in open(fs[-1]):
            m = re.match(r'\[wk\s*(\d+)\].*globalF1 ([\d.]+) -> ([\d.]+)', line)
            if m:
                A[int(m.group(1))] = float(m.group(3))
    return A


def panel_data(cache, ref):
    z = np.load(ROOT / cache, allow_pickle=True)
    wn = z['week_nums']
    fwd = wn > ref
    F1t = z['F1_true'][fwd]
    Nt = z['Ntrue'][fwd]
    f1ref = z['f1_ref']
    pres = (Nt >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    return [int(x) for x in wn[fwd]], F1t, pres


def per_class_f1(true, pred, n=180):
    f1 = np.full(n, np.nan)
    for c in np.unique(true):
        tm, pm = true == c, pred == c
        tp = np.sum(tm & pm)
        d = 2 * tp + np.sum(~tm & pm) + np.sum(tm & ~pm)
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return f1


def npz_curve(inf_dir, weeks, pres):
    """Present-class macro-F1 per week from a dir of WEEK-2022-XX.npz."""
    out = {}
    for t, w in enumerate(weeks):
        p = ROOT / inf_dir / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        d = np.load(p)
        f1 = per_class_f1(d['true_labels'], d['pred_labels'])
        out[w] = float(np.nanmean(f1[pres[t]]))
    return out


def sixmonth_curve(weeks, froz, fwd_dir, first_retrain, pres, diag):
    """Deployed (aged) model up to the retrain week; AT the retrain week the freshly
    retrained model — which is that week's weekly-retrain diagonal point (age 0), so
    the two retrain lines meet there; the same model evaluated forward afterwards."""
    fwd = npz_curve(fwd_dir, weeks, pres)

    def val(w):
        if w < first_retrain:
            return froz[w]
        if w == first_retrain:
            return diag.get(w, np.nan)      # fresh retrain == weekly diagonal here
        return fwd.get(w, np.nan)
    return {w: val(w) for w in weeks}


CFG = [
    ('Week-16 source (clean regime)',
     'figs/isolation_w16_cnn/isolation_scores_cache.npz', 16,
     f'{CNN}/dann_fwd_w16_diagonal',
     f'{CNN}/cotta_bs256_train_week_16',
     f'{CNN}/retrain_w42_fwd', 42,
     'logs/*discdetv5cnn_*.out'),
    ('Week-1 source (degraded regime)',
     'figs/isolation_cnn/isolation_scores_cache.npz', 1,
     f'{CNN}/dann_fwd_w01_diagonal',
     f'{CNN}/cotta_bs256_train_week_01',
     f'{CNN}/retrain_w27_fwd', 27,
     'logs/*discdetv5w1cnn_*.out'),
]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (title, cache, ref, dann_dir, cotta_dir, fwd_dir, retrain_wk,
         ours_pat) in zip(axes, CFG):
    weeks, F1t, pres = panel_data(cache, ref)
    froz = {w: float(np.nanmean(F1t[t][pres[t]])) for t, w in enumerate(weeks)}
    rt1 = npz_curve(f'{CNN}/weekly_retrain_diagonal', weeks, pres)
    rt26 = sixmonth_curve(weeks, froz, fwd_dir, retrain_wk, pres, rt1)
    dann = npz_curve(dann_dir, weeks, pres)
    cotta = npz_curve(cotta_dir, weeks, pres)
    ours = parse_log(ours_pat)

    def line(cur, *a, **kw):
        w = sorted(k for k in cur if np.isfinite(cur[k]))
        if w:
            ax.plot(w, [cur[x] for x in w], *a, **kw)

    line(rt1, '--', color='#95a5a6', lw=1.4, label='Retrain weekly')
    line(rt26, '--', color='#b57edc', lw=1.4, label='Retrain every 6 months')
    line(dann, '-', color='#2980b9', lw=1.6, label='DANN')
    line(cotta, '-', color='#e67e22', lw=1.4, label='CoTTA')
    line(froz, '-', color='#c0392b', lw=1.8, label='Deployed model')
    line(ours, '-', color='#145a32', lw=2.2, marker='o', ms=3, label='Ours')

    ax.set_title(title, fontsize=11)
    ax.set_xlabel('Week of 2022')
    ax.grid(alpha=0.3)
axes[0].set_ylabel('Macro-$F_1$')
h, l = axes[0].get_legend_handles_labels()
want = ['Retrain weekly', 'Ours', 'Retrain every 6 months', 'DANN', 'CoTTA',
        'Deployed model']
order = [l.index(x) for x in want if x in l]
axes[0].legend([h[i] for i in order], [l[i] for i in order],
               fontsize=9, loc='lower left', framealpha=0.9)
plt.tight_layout()
for ext in ('png', 'pdf'):
    plt.savefig(ROOT / f'figs/repair/fig_maintenance_strategies_cnn.{ext}',
                dpi=200 if ext == 'png' else None)
print('saved figs/repair/fig_maintenance_strategies_cnn.{png,pdf}')
