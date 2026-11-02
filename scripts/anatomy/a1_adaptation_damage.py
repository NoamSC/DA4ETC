#!/usr/bin/env python
"""A1: where does unsupervised adaptation help or hurt? (per-app, per-week)

For every UDA/TTA method with per-week inference outputs on the same rows as
the frozen static model, compute per-app F1 change vs static per week and
aggregate by app group (from the static model's step-vs-ramp fits, canonical
e4 procedure, degraded iff drop > THR):
  stable      eligible, drop <= THR  ("never changed")
  jump_pre    eligible, drop > THR, step wins, weeks before its changepoint
  jump_post   same apps, weeks at/after the changepoint
  ramp        eligible, drop > THR, ramp wins (all weeks)
  sparse      not fittable (< 15 present forward weeks)
Periods: whole year (weeks 17-52) and final quarter (41-52), each restricted to
weeks where the method has outputs.

Reported per group: mean dF1 over present app-weeks (Ntrue >= 30) with a 95%
app-cluster bootstrap CI, mean d-recall / d-precision, share of app-weeks
harmed (dF1 < -0.05), and the group's additive contribution to the method's
macro-F1 change (sum dF1 / 180, over ALL app-weeks, so contributions sum to the
method's macro-F1 delta), plus its share of the total negative dF1 mass.

Robustness: THR in {0.10, 0.15, 0.20, 0.25}; split-half (groups defined from
odd weeks, dF1 measured on even weeks) against selection-on-static-noise bias.

DANN: as-run checkpoints were chosen on the scored rows (LABEL_PROTOCOL_AUDIT
Table II); no last-epoch outputs exist -> reported as PENDING, with the as-run
numbers shown separately as a selection-optimistic reference.

Outputs: results/anatomy/a1_adaptation_damage.json, .md
Run (CPU): python scripts/anatomy/a1_adaptation_damage.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import (ROOT, NCLS, N_PRESENT, load_counts, f1_from_counts,  # noqa: E402
                         fit_all, jdump)

OUT = f'{ROOT}/results/anatomy/a1_adaptation_damage'
THR_MAIN = 0.15
THRS = [0.10, 0.15, 0.20, 0.25]
HARM = 0.05
NBOOT = 1000
FWD = list(range(17, 53))
FQ = set(range(41, 53))

BACKBONES = {
    'MM-w16': dict(
        static='results/inference/cesnet_mm_repro_w16_vanilla',
        methods=[
            ('AdaBN (bs256)', 'results/inference_repro/week_16_bnstats', 'all'),
            ('TENT (bs64)', 'results/inference_repro/week_16_tent', 'all'),
            ('CoTTA (bs64)', 'results/inference_repro/week_16_cotta', 'all'),
            ('Self-training', 'results/inference_repro/baseline_netttt_st_w16', 'all'),
            ('UniAlign', 'results/inference_repro/baseline_unialign_w16', 'all'),
            ('DroidEvolver++', 'results/inference_repro/baseline_droidevolver_w16', 'own'),
            ('Proteus (23/36 wk)', 'results/inference_repro/proteus_w16', 'all'),
            ('DANN as-run [REF ONLY: ckpt on scored rows]',
             'results/inference_repro/dann_fwd_w16_diagonal', 'all'),
            ('DANN last epoch (label-free, Agent-1 P1)',
             'results/inference_repro/dann_fwd_w16_lastepoch_diagonal', 'all'),
        ],
        cache_check='figs_repro/isolation_scores_cache.npz',
        fits_check='figs_repro/step_vs_ramp_fits.json'),
    'FS-w16': dict(
        static='results/inference/fsnet_source16',
        methods=[
            ('AdaBN', 'results/inference/fsnet_bnstats_w16', 'all'),
            ('TENT', 'results/inference/fsnet_tent_w16', 'all'),
            ('CoTTA', 'results/inference/fsnet_cotta_w16', 'all'),
            ('Self-training', 'results/inference/fsnet_netttt_st_w16', 'all'),
            ('UniAlign', 'results/inference/fsnet_unialign_w16', 'all'),
            ('DroidEvolver++', 'results/inference/fsnet_droidevolver_w16', 'own'),
            ('Proteus', 'results/inference/proteus_fsnet_w16', 'all'),
            ('DANN as-run [REF ONLY: ckpt on scored rows]',
             'results/inference/fsnet_dann_fwd_w16_diagonal', 'all'),
        ],
        cache_check=None, fits_check=None),
}


def static_panel(static_dir):
    cnt = load_counts(static_dir, [16] + FWD)
    f1_ref, _, _ = f1_from_counts(cnt[16])
    n_ref = cnt[16][3]
    f1_ref = np.where(n_ref > 0, f1_ref, np.nan)
    W = [w for w in FWD if w in cnt]
    F1 = np.stack([f1_from_counts(cnt[w])[0] for w in W])
    N = np.stack([cnt[w][3] for w in W])
    return cnt, np.array(W), F1, N, f1_ref


def groups_from_fits(fits, thr):
    """cls -> ('stable'|'jump'|'ramp', step_week or None); others sparse."""
    g = {}
    for c, r in fits.items():
        if r['drop'] <= thr:
            g[c] = ('stable', None)
        elif r['step_wins']:
            g[c] = ('jump', r['step_week'])
        else:
            g[c] = ('ramp', None)
    return g


def cell_group(g, c, w):
    if c not in g:
        return 'sparse'
    kind, sw = g[c]
    if kind == 'jump':
        return 'jump_pre' if w < sw else 'jump_post'
    return kind


GROUPS = ['stable', 'jump_pre', 'jump_post', 'ramp', 'sparse']


def method_deltas(static_cnt, mcnt, weeks):
    """dict w -> dict(dF1, dRec, dPrec, N) for weeks in both."""
    out = {}
    for w in weeks:
        if w not in mcnt or w not in static_cnt:
            continue
        fs, rs, ps = f1_from_counts(static_cnt[w])
        fm, rm, pm = f1_from_counts(mcnt[w])
        n = static_cnt[w][3]
        assert (mcnt[w][3] == n).all(), f'row mismatch week {w}'
        out[w] = dict(dF1=fm - fs, dRec=rm - rs, dPrec=pm - ps, N=n,
                      F1s=fs, F1m=fm)
    return out


def aggregate(deltas, g, period, rng):
    weeks = [w for w in deltas if w in period]
    res = {'n_weeks': len(weeks)}
    if not weeks:
        return res
    tot_neg = 0.0
    neg = {k: 0.0 for k in GROUPS}
    contrib = {k: 0.0 for k in GROUPS}
    cells = {k: [] for k in GROUPS}        # (cls, dF1, dRec, dPrec)
    dmacro = 0.0
    for w in weeks:
        d = deltas[w]
        dmacro += d['dF1'].mean()
        for c in range(NCLS):
            k = cell_group(g, c, w)
            v = d['dF1'][c]
            contrib[k] += v / NCLS
            if v < 0:
                neg[k] += v
                tot_neg += v
            if d['N'][c] >= N_PRESENT:
                cells[k].append((c, v, d['dRec'][c], d['dPrec'][c]))
    nw = len(weeks)
    res['d_macroF1'] = dmacro / nw
    for k in GROUPS:
        arr = np.array(cells[k], float) if cells[k] else np.zeros((0, 4))
        r = dict(n_app_weeks=int(len(arr)),
                 n_apps=int(len(np.unique(arr[:, 0]))) if len(arr) else 0,
                 contrib_macroF1=contrib[k] / nw,
                 neg_mass_share=(neg[k] / tot_neg) if tot_neg < 0 else None)
        if len(arr):
            r['mean_dF1'] = float(arr[:, 1].mean())
            r['mean_dRec'] = float(np.nanmean(arr[:, 2]))
            r['mean_dPrec'] = float(np.nanmean(arr[:, 3]))
            r['frac_harmed'] = float((arr[:, 1] < -HARM).mean())
            r['frac_helped'] = float((arr[:, 1] > HARM).mean())
            # app-cluster bootstrap CI of the app-week mean
            if rng is not None:
                apps, inv = np.unique(arr[:, 0], return_inverse=True)
                s = np.bincount(inv, weights=arr[:, 1])
                n = np.bincount(inv).astype(float)
                pick = rng.integers(0, len(apps), size=(NBOOT, len(apps)))
                bs = s[pick].sum(1) / n[pick].sum(1)
                r['ci95'] = [float(np.percentile(bs, 2.5)),
                             float(np.percentile(bs, 97.5))]
        res[k] = r
    return res


def split_half(static_W, F1, N, f1_ref, deltas, period):
    """Groups from ODD weeks (stable iff drop<=THR over odd present weeks),
    mean dF1 of stable vs degraded apps measured on EVEN weeks."""
    odd = static_W % 2 == 1
    fits = fit_all(static_W[odd], F1[odd], N[odd], f1_ref, min_weeks=8)
    out = {}
    for k_meas in ('even',):
        wk = [w for w in deltas if w % 2 == 0 and w in period]
        st, dg = [], []
        for w in wk:
            d = deltas[w]
            for c, r in fits.items():
                if d['N'][c] < N_PRESENT:
                    continue
                (st if r['drop'] <= THR_MAIN else dg).append(d['dF1'][c])
        out[k_meas] = dict(n_weeks=len(wk), n_stable_apps=sum(
            r['drop'] <= THR_MAIN for r in fits.values()),
            mean_dF1_stable=float(np.mean(st)) if st else None,
            mean_dF1_degraded=float(np.mean(dg)) if dg else None,
            n_cells_stable=len(st), n_cells_degraded=len(dg))
    return out


def main():
    rng = np.random.default_rng(0)
    report = {'config': dict(THR_MAIN=THR_MAIN, THRS=THRS, HARM=HARM,
                             N_PRESENT=N_PRESENT, NBOOT=NBOOT,
                             whole_year='17-52', final_quarter='41-52')}
    for bb, cfg in BACKBONES.items():
        print(f'=== {bb}', flush=True)
        scnt, W, F1, N, f1_ref = static_panel(cfg['static'])
        fits = fit_all(W, F1, N, f1_ref)
        chk = {}
        if cfg['cache_check']:
            cc = np.load(f"{ROOT}/{cfg['cache_check']}", allow_pickle=True)
            m = np.isfinite(cc['f1_ref']) & np.isfinite(f1_ref)
            chk['f1_ref_maxdiff_vs_cache'] = float(
                np.abs(cc['f1_ref'][m] - f1_ref[m]).max())
            stored = json.load(open(f"{ROOT}/{cfg['fits_check']}"))
            deg15 = {c: r for c, r in fits.items() if r['drop'] > 0.15}
            chk['fits_class_set_match'] = set(deg15) == {r['cls'] for r in stored}
            chk['fits_stepwins_mismatch'] = sum(
                deg15[r['cls']]['step_wins'] != r['step_wins']
                for r in stored if r['cls'] in deg15)
            chk['fits_stepweek_mismatch'] = sum(
                deg15[r['cls']]['step_week'] != r['step_week']
                for r in stored if r['cls'] in deg15)
            print('  check:', chk, flush=True)
        g = groups_from_fits(fits, THR_MAIN)
        bbrep = dict(static=cfg['static'], checks=chk,
                     n_groups={k: sum(v[0] == k for v in g.values())
                               for k in ('stable', 'jump', 'ramp')},
                     n_sparse=NCLS - len(g), methods={})
        for name, d, rows in cfg['methods']:
            print(f'  {name}', flush=True)
            mcnt = load_counts(d, FWD)
            if rows == 'own':
                # subset-only method: score static on the same rows
                ref_cnt = load_counts(cfg['static'], FWD, rows='emb', ref_dir=d,
                                      tag=f"{cfg['static'].replace('/', '__')}__on__{os.path.basename(d)}")
            else:
                ref_cnt = scnt
            deltas = method_deltas(ref_cnt, mcnt, FWD)
            mr = dict(dir=d, rows=rows, weeks=sorted(deltas))
            for pname, per in (('year', set(FWD)), ('fq', FQ)):
                mr[pname] = aggregate(deltas, g, per, rng)
                # threshold sensitivity (stable + contributions only)
                sens = {}
                for thr in THRS:
                    a = aggregate(deltas, groups_from_fits(fits, thr), per, None)
                    sens[str(thr)] = {k: dict(mean_dF1=a.get(k, {}).get('mean_dF1'),
                                              contrib=a.get(k, {}).get('contrib_macroF1'),
                                              neg_share=a.get(k, {}).get('neg_mass_share'),
                                              n_apps=a.get(k, {}).get('n_apps'))
                                      for k in GROUPS}
                mr[pname + '_thr_sens'] = sens
                mr[pname + '_split_half'] = split_half(W, F1, N, f1_ref, deltas, per)
            bbrep['methods'][name] = mr
        report[bb] = bbrep
    jdump(report, OUT + '.json')
    write_md(report)
    print('wrote', OUT + '.json', OUT + '.md')


def fmt(x, p=3, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '–'
    return f'{x:+.{p}f}' if sign else f'{x:.{p}f}'


def write_md(rep):
    L = ['# A1 adaptation damage by app group (auto-generated)', '',
         f"THR={rep['config']['THR_MAIN']}; mean dF1 over present app-weeks "
         '(Ntrue>=30), 95% app-cluster bootstrap CI; contrib = additive share '
         'of the macro-F1 change; neg = share of total negative dF1 mass.', '']
    for bb in BACKBONES:
        r = rep[bb]
        L.append(f'## {bb}  (static: `{r["static"]}`; groups {r["n_groups"]}, '
                 f'sparse {r["n_sparse"]})')
        if r['checks']:
            L.append(f'checks: {r["checks"]}')
        for per in ('fq', 'year'):
            L += ['', f'### {per}', '',
                  '| method | wks | dMacroF1 | ' + ' | '.join(
                      f'{k} mean dF1 [CI] / contrib / neg' for k in GROUPS[:4]) + ' | sparse contrib |',
                  '|---|---|---|' + '---|' * 4 + '---|']
            for name, m in r['methods'].items():
                a = m[per]
                if a['n_weeks'] == 0:
                    continue
                cells = []
                for k in GROUPS[:4]:
                    x = a[k]
                    if x.get('n_app_weeks', 0) == 0:
                        cells.append('–')
                        continue
                    ci = x.get('ci95', [np.nan, np.nan])
                    cells.append(f"{fmt(x['mean_dF1'])} [{fmt(ci[0])},{fmt(ci[1])}] / "
                                 f"{fmt(x['contrib_macroF1'])} / "
                                 f"{fmt(x['neg_mass_share'], 2, False)}")
                L.append(f"| {name} | {a['n_weeks']} | {fmt(a['d_macroF1'])} | "
                         + ' | '.join(cells) + f" | {fmt(a['sparse']['contrib_macroF1'])} |")
    with open(OUT + '.md', 'w') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
