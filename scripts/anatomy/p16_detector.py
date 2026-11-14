#!/usr/bin/env python
"""P16: label-free change detectors on both datasets (CPU): which applications changed, and in which weeks.

Every score uses only the static model's outputs on the week's unlabeled traffic (all rows of the test sample; QUIC: every
row, also flows of apps outside the 50, since a deployment cannot filter by true app). Labels enter only the evaluation.
Per-app scores (week v vs the mean of the previous <= 2 used weeks, source week included, as scripts/analysis/medic_target.py):
  shift = |log ratio| of the app's predicted share (pseudo-count 5 flows; = medic_target 'shift' score)
  conf  = drop in mean max-softmax of the flows predicted as the app (NaN if < 30 such flows in v or before)
  rlls  = TLS only: the entropy residual R_rlls of the old MEDIC detector vs the week-16 reference (level, not change;
          figs_repro/estimator_variants_cache.npz; flags R_rlls > tau, the tau list of lab_labels_grid)
Weekly ("when") scores: tv = total-variation distance of the predicted app mix (week v vs previous <= 2 weeks);
  conf_drop = drop of the mean max-softmax over all rows.
Ground truth (evaluation only): gated steps of the paper rule (A1: drop > 0.15, BIC step, step loss >= 0.10; TLS 83 apps,
QUIC 28), step week t = first week at the new level. An event is caught at offset d if the app is flagged in used week t+d.
Metrics per operating point: flags/wk; precision = share of flags on apps that stepped in the last 4 used weeks (R6 rule) and
its chance (random flags); recall of step events in the same week and within 4 used weeks [t, t+3] and chance; lead =
flagged in [t-3, t-1]; median lag of the first flag in [t, t+3]. rlls also vs the degraded STATE (F1 >= 0.15 below source).
Causal trigger (weekly): record in forward week v when conf_drop(v) exceeds the largest week-over-week drop seen in the
pre-deployment weeks (the static model on the unlabeled weeks before and up to its training week; TLS weeks 0-16, QUIC used
weeks up to 2024-W41) -> 'trigger' (threshold, fired forward weeks); read by medic_target / b1_repair --schedule causal.
Output: results/anatomy/paper/p16_detector.json. Run (CPU job, ~10 min): python scripts/anatomy/p16_detector.py
"""
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from anat_common import ROOT, fit_all, gate_steps, jdump, exposed_apps  # noqa: E402

OUT = f'{ROOT}/results/anatomy/paper/p16_detector.json'
PSEUDO, WIN, MINPRED, THR = 5.0, 4, 30, 0.15
SHIFT_T = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
CONF_T = [0.01, 0.02, 0.05, 0.1, 0.2]
TOPM_FRAC = [0.025, 0.05, 0.10, 0.20]           # top-M per week as a share of the apps (TLS M=18 = R6 = 10%)
RLLS_T = [0.0094, 0.018, 0.05, 0.10, 0.15, 0.22]


def week_stats(pred, conf, N):
    n = np.bincount(pred, minlength=N)[:N].astype(float)
    s = np.bincount(pred, weights=conf, minlength=N)[:N]
    return n, s, float(conf.mean())


def scores(stats, used):
    """stats: week -> (counts, conf sums, mean conf); used: [source] + forward used weeks. Returns per-app and weekly scores
    for the forward weeks (index i = used[i + 1])."""
    shift, cf, tv, gconf = [], [], [], []
    for i in range(1, len(used)):
        n, s, g = stats[used[i]]
        prev = [stats[w] for w in used[max(0, i - 2):i]]
        m = np.mean([p[0] for p in prev], 0)
        ms = np.sum([p[1] for p in prev], 0)
        mn = np.sum([p[0] for p in prev], 0)
        N = len(n)
        shift.append(np.abs(np.log((n + PSEUDO) / (n.sum() + PSEUDO * N)) - np.log((m + PSEUDO) / (m.sum() + PSEUDO * N))))
        with np.errstate(invalid='ignore', divide='ignore'):
            c_now = np.where(n >= MINPRED, s / np.maximum(n, 1), np.nan)
            c_prev = np.where(mn >= MINPRED, ms / np.maximum(mn, 1), np.nan)
        cf.append(c_prev - c_now)
        tv.append(0.5 * np.abs(n / n.sum() - m / m.sum()).sum())
        gconf.append(np.mean([p[2] for p in prev]) - g)
    return np.array(shift), np.array(cf), np.array(tv), np.array(gconf)


def evaluate(flags, events, N):
    """flags: bool [weeks x apps]; events: list of (app, week index). R6 precision/recall + event-level timing."""
    T = flags.shape[0]
    recent = np.zeros_like(flags)
    for c, t in events:
        recent[t:min(T, t + WIN), c] = True
    nf = flags.sum(1)
    rate = nf / N
    out = dict(flags_per_week=float(nf.mean()),
               precision_recent=float((flags & recent).sum() / max(1, flags.sum())),
               precision_chance=float(recent.mean()),
               false_flags_per_week=float((flags & ~recent).sum(1).mean()),
               pair_recall_recent=float((flags & recent).sum() / max(1, recent.sum())),
               weeks_without_flags=int((nf == 0).sum()))
    same, win, lead, lags, ch_same, ch_win, ch_lead, off = [], [], [], [], [], [], [], {d: 0 for d in range(-3, 4)}
    for c, t in events:
        same.append(bool(flags[t, c]))
        w = [t + d for d in range(WIN) if t + d < T]
        hit = [d for d in range(WIN) if t + d < T and flags[t + d, c]]
        win.append(bool(hit))
        if hit:
            lags.append(hit[0])
        pre = [t - d for d in (1, 2, 3) if t - d >= 0]
        lead.append(bool(pre) and bool(flags[pre, c].any()))
        ch_same.append(rate[t])
        ch_win.append(1 - np.prod(1 - rate[w]))
        ch_lead.append(1 - np.prod(1 - rate[pre]) if pre else 0.0)
        for d in range(-3, 4):
            if 0 <= t + d < T and flags[t + d, c]:
                off[d] += 1
    E = max(1, len(events))
    out.update(n_events=len(events), recall_same_week=float(np.mean(same)), recall_same_week_chance=float(np.mean(ch_same)),
               recall_4wk=float(np.mean(win)), recall_4wk_chance=float(np.mean(ch_win)),
               lead_flagged_3wk_before=float(np.mean(lead)), lead_chance=float(np.mean(ch_lead)),
               median_lag_weeks=(float(np.median(lags)) if lags else None),
               flagged_share_by_offset={str(d): off[d] / E for d in range(-3, 4)})
    return out


def operating_points(sh, cf, events, N, extra=None):
    res = dict(shift_threshold={}, shift_topM={}, conf_threshold={})
    for t in SHIFT_T:
        res['shift_threshold'][str(t)] = evaluate(sh > t, events, N)
    for q in TOPM_FRAC:
        M = max(1, int(round(q * N)))
        fl = np.zeros_like(sh, bool)
        for i in range(len(sh)):
            fl[i, np.argsort(-sh[i], kind='stable')[:M]] = True
        res['shift_topM'][str(M)] = evaluate(fl, events, N)
    for t in CONF_T:
        res['conf_threshold'][str(t)] = evaluate(np.nan_to_num(cf, nan=-1) > t, events, N)
    if extra:
        res.update(extra)
    return res


def when(tv, gconf, events, labels):
    T = len(tv)
    nst = np.bincount([t for _, t in events], minlength=T)[:T]
    big = np.argsort(-nst, kind='stable')[:3]
    out = dict(weeks=labels, tv=tv.tolist(), conf_drop=gconf.tolist(), n_steps=nst.tolist(), steps_total=int(nst.sum()),
               steps_in_top5_chance=float(nst.sum() * 5 / T))
    for name, sc in (('tv', tv), ('conf', gconf)):
        order = np.argsort(-sc, kind='stable')
        rk = {i: int(np.where(order == i)[0][0]) + 1 for i in range(T)}
        out[name + '_eval'] = dict(spearman_vs_steps=float(spearmanr(sc, nst).correlation),
                         top_step_weeks={labels[i]: dict(n_steps=int(nst[i]), rank=rk[i]) for i in big},
                         top5_weeks={labels[i]: int(nst[i]) for i in order[:5]},
                         steps_in_top5_weeks=int(nst[order[:5]].sum()))
    return out


def trigger(pre_stats, pre_weeks, gconf_fwd, fwd_labels):
    _, _, _, g = scores(pre_stats, pre_weeks)
    thr = float(np.max(g))
    return dict(calibration_weeks=[str(w) for w in pre_weeks[1:]], calibration_drops=g.tolist(), threshold=thr,
                fired=[fwd_labels[i] for i in range(len(gconf_fwd)) if gconf_fwd[i] > thr])


def tls():
    from a3_anatomy_robustness import from_cache
    inf = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
    N, used = 180, list(range(16, 53))
    stats = {}
    for w in range(0, 53):
        z = np.load(f'{inf}/WEEK-2022-{w:02d}.npz')
        stats[w] = week_stats(z['pred_labels'].astype(int), z['softmax'].max(1).astype(np.float64), N)
        print('tls', w, flush=True)
    sh, cf, tv, gc = scores(stats, used)
    W, F1, Nt, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    assert list(W) == used[1:]
    fits = gate_steps(fit_all(W, F1, Nt, ref))
    steps = {c: r['step_week'] for c, r in fits.items() if r['drop'] > THR and r['step_wins']}
    events = [(c, used[1:].index(t)) for c, t in steps.items()]
    ex = exposed_apps()
    ev_noart = [(c, i) for c, i in events if not (c in ex and used[1 + i] in (25, 26))]
    # rlls: level detector; truth = degraded state (F1 >= THR below the source, Ntrue >= 30)
    est = np.load(f'{ROOT}/figs_repro/estimator_variants_cache.npz')
    wn = list(est['week_nums'].astype(int))
    R = np.stack([est['R_rlls'][wn.index(w)] for w in used[1:]])
    present = Nt >= 30
    deg = present & (F1 <= ref[None, :] - THR)
    healthy = present & ~deg
    rl = {}
    for t in RLLS_T:
        fl = np.isfinite(R) & (R > t)
        rl[str(t)] = dict(evaluate(fl, events, N), state_recall_degraded=float((fl & deg).sum() / deg.sum()),
                          state_false_flag_healthy=float((fl & healthy).sum() / healthy.sum()),
                          state_degraded_share=float(deg.sum() / present.sum()))
    # check vs R6 (medic_target shift on the embedding-subsample rows, M = 18): 45 flags/wk, 13% precision, 63% pair recall
    res = dict(n_apps=N, n_step_apps=len(steps), weeks=used[1:],
               ops=operating_points(sh, cf, events, N, dict(rlls_threshold=rl)),
               ops_without_22june_steps=dict(shift_topM_18=operating_points(sh, cf, ev_noart, N)['shift_topM']['18'],
                                             n_events=len(ev_noart)),
               when=when(tv, gc, events, [str(w) for w in used[1:]]),
               trigger=trigger(stats, list(range(0, 17)), gc, [str(w) for w in used[1:]]))
    return res


def quic():
    import pandas as pd  # noqa: F401
    import b1_anatomy as B
    weeks, C, classes = B.panel(B.Q.SRC_RUN)
    N = len(classes)
    idx = {w: i for i, w in enumerate(weeks)}
    src = B.Q.SRC_WEEK
    fwd = [w for w in weeks if w > src and w not in B.EXCL]
    pre = [w for w in weeks if w <= src and w not in B.EXCL]
    used = pre[-3:-1] + [src] + fwd           # two pre-source weeks for the first scores
    stats = {}
    d = f'{ROOT}/results/anatomy/quic/infer_{B.Q.SRC_RUN}'
    for w in pre + fwd:
        z = np.load(f'{d}/{w}.npz')
        assert list(z['classes']) == list(classes)
        stats[w] = week_stats(z['pred'].astype(int), z['softmax'].max(1).astype(np.float64), N)
        print('quic', w, flush=True)
    sh, cf, tv, gc = scores(stats, used)
    k0 = used.index(src)                      # rows k0.. of the score arrays = forward weeks
    sh, cf, tv, gc = sh[k0:], cf[k0:], tv[k0:], gc[k0:]
    ref = np.where(C[idx[src]][3] > 0, B.f1(C[idx[src]]), np.nan)
    F1 = np.stack([B.f1(C[idx[w]]) for w in fwd])
    Nt = np.stack([C[idx[w]][3] for w in fwd])
    fits = gate_steps(fit_all(np.array([idx[w] for w in fwd], float), F1, Nt, ref))
    steps = {c: weeks[int(r['step_week'])] for c, r in fits.items() if r['drop'] > THR and r['step_wins']}
    events = [(c, fwd.index(t)) for c, t in steps.items()]
    ev_no08 = [(c, i) for c, i in events if fwd[i] != '2025-W08']
    return dict(n_apps=N, n_step_apps=len(steps), weeks=fwd,
                step_weeks={classes[c]: t for c, t in sorted(steps.items())},
                ops=operating_points(sh, cf, events, N),
                ops_without_w08=dict(operating_points(sh, cf, ev_no08, N), n_events=len(ev_no08)),
                when=when(tv, gc, events, fwd),
                trigger=trigger(stats, pre, gc, fwd))


def main():
    res = dict(script='scripts/anatomy/p16_detector.py', tls=tls(), quic=quic())
    jdump(res, OUT)
    for ds in ('tls', 'quic'):
        r = res[ds]
        print(ds, 'steps', r['n_step_apps'])
        for fam, d in r['ops'].items():
            for k, v in d.items():
                print(f"  {fam:16s} {k:7s} flags/wk {v['flags_per_week']:6.1f} prec {v['precision_recent']:.3f} "
                      f"(ch {v['precision_chance']:.3f}) rec0 {v['recall_same_week']:.2f} (ch {v['recall_same_week_chance']:.2f}) "
                      f"rec4 {v['recall_4wk']:.2f} (ch {v['recall_4wk_chance']:.2f}) lead {v['lead_flagged_3wk_before']:.2f} "
                      f"(ch {v['lead_chance']:.2f}) lag {v['median_lag_weeks']}")
        w = r['when']
        print('  trigger:', r['trigger']['threshold'], r['trigger']['fired'])
        print('  when:', w['steps_total'], w['steps_in_top5_chance'], w['tv_eval'], w['conf_eval'])


if __name__ == '__main__':
    main()
