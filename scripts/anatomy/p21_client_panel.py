#!/usr/bin/env python
"""P21 (reviewer a2, N10): fixed-client-panel anatomy on CESNET-TLS-Year22. Are the steps app changes or churn in the client
population (semester, summer)?

Rows: the static week-16 model (results/inference/cesnet_mm_repro_w16_vanilla) on the 10% test sample (meta_full), weeks 16-52,
the same rows as A1 (the all-flow fits below reproduce A1: 137 degraded, 83 step; w/o 22 June 122 / 68).
Per degraded app c (A1 rule: drop > 0.15) with anchor week t (the app's step-model changepoint on all flows = first week at the
new level; for ramp apps the same best changepoint = matched pseudo-step week):
  panel(c) = source-IP codes with >= 1 flow of c in each of the windows [t-3, t-1] and [t, t+2] (weeks >= 16).
  panel flows = every row (any label) from panel(c), so TP/FN are c's flows of the fixed clients and FP the fixed clients' other
  flows predicted as c. Weekly F1 of c on panel flows, weeks 17-52; same step-vs-ramp rule (BIC step k=3 vs ramp k=2, gate:
  fitted loss at the step >= 0.10; present = Ntrue >= 30; >= 15 present weeks). Degraded set and lost-F1 weights = all-flow A1.
Outputs per variant: step share and lost-F1 share on panel vs all flows (same apps), the paired 2x2, window drops
(pooled pre-window F1 - pooled post-window F1, and recall) on panel vs all flows with Pearson/Spearman r and n, shuffled-week
null on panel series, and step retention for steps in academic-calendar weeks vs other weeks.
Panels: 'panel' (clients with flows of c in both windows), 'panel_any' (clients with any flow in both windows: the reviewer's
literal definition; keeps the false-positive pool at the scale of all flows), and each '_noheavy' (minus the 1% source codes with
the most flows over weeks 16-52, i.e. NAT gateways / shared addresses). App sets: 'all' (A1 TLS) and 'wo_jun22' (minus the A9
cluster: exposed apps with a gated step in weeks 25-26).
Matched controls: 'thinned' = all-flow counts binomially thinned per week to the panel's size (TP/FN at the panel's share of c's
flows, FP at the panel's share of the other rows; NTHIN seeds), same rule, same apps: the step share expected from smaller samples
alone, with the client population left free to churn. Window drops of the '_noheavy' panels are compared with all rows from
non-heavy clients (no panel restriction), the others with all rows.
Privacy: source IPs are mapped to integer codes in memory only; only per-app aggregates are written.

Output: results/anatomy/paper/p21_client_panel.json
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import (ROOT, N_PRESENT, GATE, MIN_WEEKS, EXCL_W50, exposed_apps, w50_steps, fit_all, gate_steps, counts_from_labels,  # noqa: E402
                         f1_from_counts, fit_step, fit_lin, bic, jdump)

STATIC = 'results/inference/cesnet_mm_repro_w16_vanilla'
META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'
OUT = f'{ROOT}/results/anatomy/paper/p21_client_panel.json'
SRC, FWD = 16, list(range(17, 53))
THR, WIN = 0.15, 3
NPERM = int(os.environ.get('NPERM', 300))
HEAVY_Q = 0.99
NTHIN = int(os.environ.get('NTHIN', 10))
# Academic-calendar weeks (Czech universities 2022, ISO weeks): exams end / summer starts (26-28), return and winter-semester
# start (35-40, semester from 26 Sep = W39), Christmas (51-52).
CAL = set(range(26, 29)) | set(range(35, 41)) | {51, 52}


def load():
    gid, L, P, S = {}, {}, {}, {}
    for w in [SRC] + FWD:
        m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
        z = np.load(f'{ROOT}/{STATIC}/WEEK-2022-{w:02d}.npz')
        lab, pred = m['label'], z['pred_labels']
        assert (z['true_labels'] == lab).all(), w
        codes, uniq = pd.factorize(m['src_ip'])
        g = np.array([gid.setdefault(u, len(gid)) for u in uniq], np.int64)
        L[w], P[w], S[w] = lab.astype(np.int64), pred.astype(np.int64), g[codes]
        print(w, len(lab), len(uniq), flush=True)
    return L, P, S, len(gid)


def single_fit(x, y):
    n = len(y)
    sse, sw, pre, post = fit_step(x, y)
    win = bic(sse, n, 3) < bic(fit_lin(x, y), n, 2)
    return dict(step_week=int(sw), pre=float(pre), post=float(post), bic_step=bool(win), step=bool(win and pre - post >= GATE),
                n_weeks=n)


def pooled(cnts):
    c = np.sum(cnts, 0).astype(float)
    tp, fp, fn, nt = c[:4]
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else np.nan
    rec = tp / nt if nt > 0 else np.nan
    return f1, rec, int(nt)


def app_counts(L, P, S, c, mask_fn):
    """week -> [tp, fp, fn, ntrue] of class c on rows where mask_fn(w) is True."""
    out = {}
    for w in [SRC] + FWD:
        m = mask_fn(w)
        t, p = L[w][m] == c, P[w][m] == c
        tp = int((t & p).sum())
        out[w] = np.array([tp, int(p.sum()) - tp, int(t.sum()) - tp, int(t.sum()), int(m.sum())])
    return out


def thinned_fits(ac, pc, rng):
    """ac/pc: week -> [tp, fp, fn, ntrue, nrows] for all flows / panel flows. One thinned replicate -> series_fit record."""
    out = {}
    for w in [SRC] + FWD:
        tp, fp, fn, nt, nr = ac[w]
        q = pc[w][3] / nt if nt else 0.0
        qf = (pc[w][4] - pc[w][3]) / max(nr - nt, 1)
        a, b, f = rng.binomial(tp, q), rng.binomial(fp, min(qf, 1.0)), rng.binomial(fn, q)
        out[w] = np.array([a, b, f, a + f, 0])
    return series_fit(out)[0]


def series_fit(cnt):
    W = np.array(FWD)
    N = np.array([cnt[w][3] for w in FWD])
    F = np.array([f1_from_counts(cnt[w][:4, None])[0][0] for w in FWD])
    m = (N >= N_PRESENT) & np.isfinite(F)
    ref = f1_from_counts(cnt[SRC][:4, None])[0][0] if cnt[SRC][3] >= N_PRESENT else np.nan
    rec = dict(n_present=int(m.sum()), ref=float(ref), min_f1=float(F[m].min()) if m.any() else None)
    if m.sum() >= MIN_WEEKS:
        rec.update(single_fit(W[m].astype(float), F[m]))
        rec['drop'] = float(ref - F[m].min()) if np.isfinite(ref) else None
    return rec, W[m], F[m]


def perm_null(series, rng):
    fr = np.empty(NPERM)
    for p in range(NPERM):
        k = 0
        for x, y in series:
            k += single_fit(x, rng.permutation(y))['step']
        fr[p] = k / len(series)
    return fr


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return dict(n=int(ok.sum()))
    return dict(n=int(ok.sum()), pearson=float(pearsonr(a[ok], b[ok])[0]), spearman=float(spearmanr(a[ok], b[ok])[0]),
                median_all=float(np.median(a[ok])), median_panel=float(np.median(b[ok])),
                median_ratio_panel_over_all=float(np.median(b[ok] / np.where(np.abs(a[ok]) > 1e-9, a[ok], np.nan)))
                if (np.abs(a[ok]) > 1e-9).any() else None,
                share_panel_ge_half_all=float(np.mean(b[ok] >= 0.5 * a[ok])))


def summarize(apps, fits_all, gf_all, rec, name, rng):
    """apps = degraded app ids of this variant; rec[c] = per-app panel record."""
    deg_drop = {c: fits_all[c]['drop'] for c in apps}
    fit_ok = [c for c in apps if 'step' in rec[c]]
    tot = sum(deg_drop[c] for c in fit_ok)
    a_step = {c: gf_all[c]['step_wins'] for c in apps}
    p_step = {c: rec[c]['step'] for c in fit_ok}
    tab = dict(both=sum(a_step[c] and p_step[c] for c in fit_ok), all_only=sum(a_step[c] and not p_step[c] for c in fit_ok),
               panel_only=sum(p_step[c] and not a_step[c] for c in fit_ok), neither=sum(not a_step[c] and not p_step[c] for c in fit_ok))
    same_wk = [abs(rec[c]['step_week'] - gf_all[c]['step_week']) <= 1 for c in fit_ok if a_step[c] and p_step[c]]
    out = dict(n_degraded=len(apps), n_step_all_flows_all_apps=int(sum(a_step.values())),
               step_fraction_all_flows_all_apps=float(np.mean(list(a_step.values()))),
               lost_share_all_flows_all_apps=float(sum(deg_drop[c] for c in apps if a_step[c]) / sum(deg_drop.values())),
               n_panel_fittable=len(fit_ok),
               step_fraction_all_flows_same_apps=float(np.mean([a_step[c] for c in fit_ok])) if fit_ok else None,
               step_fraction_panel=float(np.mean([p_step[c] for c in fit_ok])) if fit_ok else None,
               lost_share_all_flows_same_apps=float(sum(deg_drop[c] for c in fit_ok if a_step[c]) / tot) if tot else None,
               lost_share_panel=float(sum(deg_drop[c] for c in fit_ok if p_step[c]) / tot) if tot else None,
               paired_2x2=tab, both_step_same_week_pm1=f'{sum(same_wk)} of {len(same_wk)}')
    fr, ls, nf = [], [], []
    for k in range(NTHIN):                       # replicate k: apps whose thinned series is fittable
        ok = [c for c in fit_ok if 'step' in rec[c]['_thin'][k]]
        fr.append(np.mean([rec[c]['_thin'][k]['step'] for c in ok]))
        ls.append(sum(deg_drop[c] for c in ok if rec[c]['_thin'][k]['step']) / sum(deg_drop[c] for c in ok))
        nf.append(len(ok))
    out['thinned_control'] = dict(n_seeds=NTHIN, step_fraction_mean=float(np.nanmean(fr)), step_fraction_range=[float(np.nanmin(fr)), float(np.nanmax(fr))],
                                  lost_share_mean=float(np.mean(ls)), lost_share_range=[float(min(ls)), float(max(ls))],
                                  n_fittable_mean=float(np.mean(nf)))
    # window drops (every degraded app with panel flows in both windows)
    wa = [c for c in apps if rec[c]['n_true_pre'] > 0 and rec[c]['n_true_post'] > 0]
    out['window_f1_drop'] = corr([rec[c]['win_all_f1_drop'] for c in wa], [rec[c]['win_panel_f1_drop'] for c in wa])
    out['window_f1_drop_vs_ctrl'] = corr([rec[c]['win_ctrl_f1_drop'] for c in wa], [rec[c]['win_panel_f1_drop'] for c in wa])
    out['window_recall_drop_vs_ctrl'] = corr([rec[c]['win_ctrl_rec_drop'] for c in wa], [rec[c]['win_panel_rec_drop'] for c in wa])
    out['window_recall_drop'] = corr([rec[c]['win_all_rec_drop'] for c in wa], [rec[c]['win_panel_rec_drop'] for c in wa])
    wa30 = [c for c in wa if min(rec[c]['n_true_pre'], rec[c]['n_true_post']) >= 3 * N_PRESENT]
    out['window_f1_drop_ntrue_ge90'] = corr([rec[c]['win_all_f1_drop'] for c in wa30], [rec[c]['win_panel_f1_drop'] for c in wa30])
    sa = [c for c in wa if a_step[c]]
    out['window_f1_drop_step_apps'] = corr([rec[c]['win_all_f1_drop'] for c in sa], [rec[c]['win_panel_f1_drop'] for c in sa])
    # panel coverage: share of c's flows in the windows that come from panel clients
    cov = [rec[c]['panel_cover_pre'] for c in wa] + [rec[c]['panel_cover_post'] for c in wa]
    out['panel_cover_median_pre_post'] = [float(np.median([rec[c]['panel_cover_pre'] for c in wa])),
                                          float(np.median([rec[c]['panel_cover_post'] for c in wa]))] if cov else None
    out['panel_n_clients_median'] = float(np.median([rec[c]['n_panel_clients'] for c in apps]))
    # academic calendar: retention of all-flow steps on panel flows
    st = [c for c in fit_ok if a_step[c]]
    cal = [c for c in st if gf_all[c]['step_week'] in CAL]
    oth = [c for c in st if gf_all[c]['step_week'] not in CAL]
    out['calendar'] = dict(weeks=sorted(CAL), n_all_steps_in_cal=len(cal), kept_on_panel_cal=sum(p_step[c] for c in cal),
                           n_all_steps_other=len(oth), kept_on_panel_other=sum(p_step[c] for c in oth))
    # shuffled-week null on panel series (same rule)
    ser = [(rec[c]['_x'], rec[c]['_y']) for c in fit_ok]
    if ser and NPERM:
        fr = perm_null(ser, rng)
        out['panel_null'] = dict(mean=float(fr.mean()), p95=float(np.percentile(fr, 95)),
                                 p=float((1 + (fr >= out['step_fraction_panel']).sum()) / (1 + NPERM)), n_perm=NPERM)
    print(name, {k: v for k, v in out.items() if not isinstance(v, dict)}, flush=True)
    print(name, 'win_f1', out['window_f1_drop'], 'win_rec', out['window_recall_drop'], flush=True)
    return out


def main():
    rng = np.random.default_rng(0)
    L, P, S, nsrc = load()
    # all-flow fits (= A1)
    cnt = {w: counts_from_labels(L[w], P[w]) for w in [SRC] + FWD}
    ref = np.where(cnt[SRC][3] > 0, f1_from_counts(cnt[SRC])[0], np.nan)
    fits = fit_all(np.array(FWD), np.stack([f1_from_counts(cnt[w])[0] for w in FWD]), np.stack([cnt[w][3] for w in FWD]), ref)
    gf = gate_steps(fits)
    deg = sorted(c for c, r in fits.items() if r['drop'] > THR)
    ex = exposed_apps()
    clu = {c for c in deg if gf[c]['step_wins'] and gf[c]['step_week'] in (25, 26) and c in ex}
    if EXCL_W50:  # NUMBERS A9c: wo_jun22 also drops the week-50 collection-change steps (as p10 stepmap / p25 A9_w50mech)
        clu |= w50_steps(gf)
    print('A1 check: degraded', len(deg), 'step', sum(gf[c]['step_wins'] for c in deg), 'cluster', len(clu), flush=True)
    # heavy source codes (top 1% by flows over weeks 16-52)
    tot = np.zeros(nsrc, np.int64)
    for w in S:
        tot += np.bincount(S[w], minlength=nsrc)
    heavy_thr = np.quantile(tot[tot > 0], HEAVY_Q)
    heavy = tot > heavy_thr
    res = dict(rows='static week-16 model, 10% test sample (meta_full), weeks 16-52', thr=THR, gate=GATE, window=WIN,
               n_src_codes=int(nsrc), heavy=dict(quantile=HEAVY_Q, min_flows=float(heavy_thr), n_codes=int(heavy.sum()),
                                                  flow_share=float(tot[heavy].sum() / tot.sum())),
               a1_check=dict(n_degraded=len(deg), n_step=int(sum(gf[c]['step_wins'] for c in deg)), n_cluster=len(clu)))
    recs = {k: {} for k in ('panel', 'panel_noheavy', 'panel_any', 'panel_any_noheavy')}
    nrows = {w: len(L[w]) for w in S}
    light_cnt = {}
    any_panel = {}
    for c in deg:
        t = gf[c]['step_week']
        pre = [w for w in range(t - WIN, t) if w >= SRC]
        post = [w for w in range(t, t + WIN) if w <= FWD[-1]]
        cl_pre = np.unique(np.concatenate([S[w][L[w] == c] for w in pre]))
        cl_post = np.unique(np.concatenate([S[w][L[w] == c] for w in post]))
        panel_app = np.intersect1d(cl_pre, cl_post)
        if t not in any_panel:
            any_panel[t] = np.intersect1d(np.unique(np.concatenate([S[w] for w in pre])), np.unique(np.concatenate([S[w] for w in post])))
        ac = {w: np.append(cnt[w][:, c], nrows[w]) for w in [SRC] + FWD}
        lc = app_counts(L, P, S, c, lambda w: ~heavy[S[w]])
        for var in recs:
            panel = panel_app if var.startswith('panel_noheavy') or var == 'panel' else any_panel[t]
            if var.endswith('noheavy'):
                panel = panel[~heavy[panel]]
            pc = app_counts(L, P, S, c, lambda w: np.isin(S[w], panel))
            r, x, y = series_fit(pc)
            ctrl = lc if var.endswith('noheavy') else ac
            fc_pre, rc_pre, _ = pooled([ctrl[w] for w in pre])
            fc_post, rc_post, _ = pooled([ctrl[w] for w in post])
            r['_thin'] = [thinned_fits(ac, pc, rng) for _ in range(NTHIN)]
            fa_pre, ra_pre, na_pre = pooled([ac[w] for w in pre])
            fa_post, ra_post, na_post = pooled([ac[w] for w in post])
            fp_pre, rp_pre, np_pre = pooled([pc[w] for w in pre])
            fp_post, rp_post, np_post = pooled([pc[w] for w in post])
            r.update(app=int(c), anchor=int(t), all_step=bool(gf[c]['step_wins']), all_drop=fits[c]['drop'],
                     n_panel_clients=int(len(panel)), n_true_pre=np_pre, n_true_post=np_post,
                     panel_cover_pre=np_pre / max(na_pre, 1), panel_cover_post=np_post / max(na_post, 1),
                     win_all_f1_drop=fa_pre - fa_post, win_panel_f1_drop=fp_pre - fp_post,
                     win_all_rec_drop=ra_pre - ra_post, win_panel_rec_drop=rp_pre - rp_post,
                     win_ctrl_f1_drop=fc_pre - fc_post, win_ctrl_rec_drop=rc_pre - rc_post,
                     thin_step_rate=float(np.mean([z['step'] for z in r['_thin'] if 'step' in z])) if any('step' in z for z in r['_thin']) else None,
                     _x=x, _y=y)
            recs[var][c] = r
        print(c, t, len(panel_app), recs['panel'][c].get('step'), round(recs['panel'][c]['win_all_f1_drop'], 3),
              round(recs['panel'][c]['win_panel_f1_drop'], 3), flush=True)
    for var, rec in recs.items():
        res[var] = dict(all=summarize(deg, fits, gf, rec, f'{var}/all', rng),
                        wo_jun22=summarize([c for c in deg if c not in clu], fits, gf, rec, f'{var}/wo_jun22', rng))
        res[var]['per_app'] = [{k: v for k, v in r.items() if not k.startswith('_')} for r in rec.values()]
    jdump(res, OUT)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
