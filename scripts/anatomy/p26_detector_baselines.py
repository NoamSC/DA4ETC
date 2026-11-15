#!/usr/bin/env python
"""P26: stronger label-free change detectors under exactly the p16 protocol (reviewer item b8; NUMBERS D).

p16's per-app 'conf' score is the max-softmax (MSP) drop, the weakest OOD baseline. This adds three standard detectors, each
computed only from the same static model's outputs / inputs on the week's unlabeled traffic (all rows, QUIC incl. flows of apps
outside the 50; flows grouped by the model's PREDICTED app, never by label):
  energy = rise of the mean energy E(x) = -logsumexp(logits) (Liu et al. 2020) of the flows predicted as the app.
           Exact logits: TLS z = features @ W.T + b of the static head (features of every row:
           results/inference/cesnet_mm_repro_w16_fullemb, weeks 16-52; reproduces the stored softmax, argmax agreement 1.0);
           TLS weekly scores use the 10% embedding subsample stored for weeks 0-52 (needed for the pre-deployment trigger).
           QUIC: a GPU re-run of the static source_final model on every test row (--extract_quic), checked against stored preds.
  cred   = drop of the mean conformal credibility (Transcend, Jordaney et al. 2017 / Barbero et al. 2022): nonconformity
           A = 1 - p_c(x) for the predicted app c, credibility = share of the SOURCE week's labeled held-out flows of class c
           (calibration set, labels of the training week only) with A >= the flow's A; class-wise calibration (classes with
           < 20 calibration flows use the pooled set).
  ks     = per-app input distribution test (MFWDD-style per-class KS): mean over the 30 packet positions of the two-sample
           Kolmogorov-Smirnov distance of the signed packet size (direction x size, 25-byte bins, padding as its own bin
           between the directions) of the flows predicted as the app, week v vs the pooled previous <= 2 weeks;
           ks_stat = ks * sqrt(n m / (n + m)) (the KS test-statistic scale; a variant).
p16 protocol, unchanged (functions imported from p16_detector): same used weeks (TLS 16-52; QUIC source + forward weeks, 2 pre-source
weeks as the first reference), score = week v vs the mean of the previous <= 2 used weeks, >= 30 predicted flows; same gated step
events (TLS 83, QUIC 28) and step week; same evaluate() (precision vs R6 'recent' rule and its chance, step-week / 4-week recall and
chance, 3-week lead and chance, lag, offsets). Operating points: top-M per week (M = 2.5/5/10/20% of apps, as shift_topM) for every
score incl. p16 conf/shift, plus 'matched' thresholds that give the same total number of flags as p16 conf > 0.02 / 0.05 / 0.1.
Weekly scores (all rows): energy rise, cred drop, ks of the pooled packet-size distribution; same 'when' evaluation (rank of the top
step weeks, steps in the top 5 weeks, Spearman) and same causal trigger rule (fire when the week's score exceeds the largest
week-over-week score over the pre-deployment weeks: TLS 0-16, QUIC used weeks up to 2024-W41).
Outputs: cache results/anatomy/p26_cache/{tls,quic}_<week>.npz; results/anatomy/paper/p26_detector_baselines.json.
Run: python p26_detector_baselines.py --extract_tls 30          (CPU; needs critics_repro input_cache for that week)
     python p26_detector_baselines.py --extract_quic all        (GPU job)
     python p26_detector_baselines.py                           (CPU analysis, after all extractions)
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from anat_common import ROOT, fit_all, gate_steps, jdump  # noqa: E402
import p16_detector as P16  # noqa: E402

CACHE = f'{ROOT}/results/anatomy/p26_cache'
OUT = f'{ROOT}/results/anatomy/paper/p26_detector_baselines.json'
TLS_INF = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
TLS_FULL = f'{ROOT}/results/inference/cesnet_mm_repro_w16_fullemb'
TLS_IN = f'{ROOT}/results/critics_repro/lab_labels/input_cache'
TLS_CK = f'{ROOT}/exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/weights/best_model.pth'
TLS_STATS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2/normalization_stats_clipmask.npz'
B, BW, MINCAL = 121, 25, 20


def size_bins(dirn, size):
    """signed size -> bin 0..120 (pad = 60); monotone in direction x size."""
    s = np.clip(np.rint(size), 1, 1500)
    k = 1 + np.floor((s - 1) / BW).astype(np.int64)
    return np.where(dirn == 0, 60, 60 + np.sign(dirn).astype(np.int64) * k)


def hist_by_pred(bins, pred, N):
    """bins [n,30] -> counts [N,30,B] grouped by predicted app."""
    h = np.zeros((N, 30, B), np.int32)
    for j in range(30):
        np.add.at(h[:, j, :], (pred, bins[:, j]), 1)
    return h


def head(ck):
    import torch
    sd = torch.load(ck, map_location='cpu', weights_only=False)
    sd = sd.get('model_state_dict', sd)
    return sd['classifier.weight'].numpy().astype(np.float64), sd['classifier.bias'].numpy().astype(np.float64)


def lse_from_emb(E, W, b, bs=50000):
    return np.concatenate([logsumexp(np.asarray(E[s:s + bs], np.float64) @ W.T + b, 1) for s in range(0, len(E), bs)])


def extract_tls(w):
    os.makedirs(CACHE, exist_ok=True)
    name = f'WEEK-2022-{w:02d}'
    z = np.load(f'{TLS_INF}/{name}.npz')
    pred = z['pred_labels'].astype(int)
    W, b = head(TLS_CK)
    lse_sub = lse_from_emb(z['embeddings'], W, b)
    chk = dict(sub_argmax_agree=float((np.argmax(z['embeddings'].astype(np.float64) @ W.T + b, 1)
                                       == pred[z['embedding_indices']]).mean()))
    lse_full = np.zeros(0, np.float32)
    fe = f'{TLS_FULL}/emb_{name}.npy'
    if os.path.exists(fe):
        E = np.load(fe, mmap_mode='r')
        assert len(E) == len(pred)
        lse_full = lse_from_emb(E, W, b).astype(np.float32)
    ppi = np.load(f'{TLS_IN}/{name}_ppi.npy', mmap_mode='r')
    assert len(ppi) == len(pred)
    assert np.array_equal(np.load(f'{TLS_IN}/{name}_lab.npy'), z['true_labels'])
    st = np.load(TLS_STATS)
    size = np.asarray(ppi[:, 2, :], np.float64) * st['ppi_std'][2] + st['ppi_mean'][2]
    bins = size_bins(np.asarray(ppi[:, 1, :]), size)
    np.savez(f'{CACHE}/tls_{w:02d}.npz', hist=hist_by_pred(bins, pred, 180), lse_full=lse_full,
             lse_sub=lse_sub.astype(np.float32), check=json.dumps(chk))
    print(name, len(pred), chk, 'full' if len(lse_full) else 'no-full', flush=True)


def extract_quic(weeks):
    import torch
    import quic_data as Q
    from models.transformer_cesnet import make_backbone
    os.makedirs(CACHE, exist_ok=True)
    rd = f'{ROOT}/results/anatomy/quic/{Q.SRC_RUN}'
    classes = json.load(open(f'{rd}/classes.json'))['classes']
    N = len(classes)
    st = dict(np.load(f'{rd}/norm_stats.npz', allow_pickle=True))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = make_backbone(num_classes=N, flowstats_input_size=44, ppi_input_channels=3,
                          lambda_rgl=0.0, lambda_grl_gamma=0.0).to(dev)
    model.load_state_dict(torch.load(f'{rd}/weights/best_model.pth', map_location=dev, weights_only=False)['model_state_dict'])
    model.eval()
    idir = f'{ROOT}/results/anatomy/quic/infer_{Q.SRC_RUN}'
    if weeks == 'all':
        weeks = sorted(f[:-4] for f in os.listdir(idir) if f.endswith('.npz'))
    else:
        weeks = weeks.split(',')
    for w in weeks:
        op = f'{CACHE}/quic_{w}.npz'
        if os.path.exists(op):
            print(w, 'exists', flush=True)
            continue
        z = np.load(f'{idir}/{w}.npz')
        d = Q.load_split(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', meta=False)
        n = len(d['fs'])
        assert n == len(z['pred'])
        lse, agree = [], 0
        with torch.no_grad():
            for s in range(0, n, 8192):
                e = min(s + 8192, n)
                p, f = Q.normalize(d['ppi'][s:e], d['fs'][s:e], st)
                lg = model((torch.from_numpy(p).to(dev), torch.from_numpy(f).to(dev)))['class_preds'].double()
                lse.append(torch.logsumexp(lg, 1).cpu().numpy())
                agree += int((lg.argmax(1).cpu().numpy() == z['pred'][s:e]).sum())
        pred = z['pred'].astype(int)
        bins = size_bins(d['ppi'][:, 1, :], d['ppi'][:, 2, :])
        chk = dict(argmax_agree=agree / n)
        np.savez(op, hist=hist_by_pred(bins, pred, N), lse_full=np.concatenate(lse).astype(np.float32), check=json.dumps(chk))
        print(w, n, chk, flush=True)


# ---------------------------------------------------------------- analysis
def calibrate(prob, true, N):
    """Transcend calibration: per class, sorted nonconformity 1 - p_true of the labeled source flows."""
    A = 1.0 - prob[np.arange(len(true)), true]
    pooled = np.sort(A)
    return [np.sort(A[true == c]) if (true == c).sum() >= MINCAL else pooled for c in range(N)]


def credibility(soft, pred, cal):
    a = 1.0 - soft[np.arange(len(pred)), pred].astype(np.float64)
    cr = np.empty(len(pred))
    for c in np.unique(pred):
        m = pred == c
        s = cal[c]
        cr[m] = (len(s) - np.searchsorted(s, a[m], side='left') + 1) / (len(s) + 1)
    return cr


def wstats(pred, soft, lse_rows, lse_week, hist, cal, N):
    """Per-week sufficient statistics: counts, sums (MSP, energy, credibility) by predicted app, weekly means, hist."""
    msp = soft.max(1).astype(np.float64)
    cr = credibility(soft, pred, cal)
    n = np.bincount(pred, minlength=N)[:N].astype(float)
    sums = dict(conf=np.bincount(pred, msp, N)[:N], cred=np.bincount(pred, cr, N)[:N])
    if lse_rows is not None:
        sums['energy'] = np.bincount(pred, -lse_rows.astype(np.float64), N)[:N]
    g = dict(conf=float(msp.mean()), cred=float(cr.mean()), energy=float(-np.mean(lse_week)))
    return dict(n=n, sums=sums, g=g, hist=hist.astype(np.int64))


def ks_dist(h1, h2):
    """mean over positions of the KS distance between binned distributions; h [..., 30, B]."""
    c1 = np.cumsum(h1, -1) / np.maximum(h1.sum(-1, keepdims=True), 1)
    c2 = np.cumsum(h2, -1) / np.maximum(h2.sum(-1, keepdims=True), 1)
    return np.abs(c1 - c2).max(-1).mean(-1)


def new_scores(S, used):
    """Per-app and weekly scores for forward weeks i = used[1:], previous <= 2 used weeks (p16.scores construction).
    Per-app: higher = more changed. energy = rise, cred/conf = drop, ks / ks_stat = input distance."""
    out = {k: [] for k in ('conf', 'energy', 'cred', 'ks', 'ks_stat')}
    wk = {k: [] for k in ('conf', 'energy', 'cred', 'ks')}
    for i in range(1, len(used)):
        cur = S[used[i]]
        prev = [S[w] for w in used[max(0, i - 2):i]]
        n, mn = cur['n'], np.sum([p['n'] for p in prev], 0)
        ok = (n >= P16.MINPRED) & (mn >= P16.MINPRED)
        for k in ('conf', 'energy', 'cred'):
            if any(k not in x['sums'] for x in [cur] + prev):
                out[k].append(np.full(len(n), np.nan))
                continue
            with np.errstate(invalid='ignore', divide='ignore'):
                now = cur['sums'][k] / np.maximum(n, 1)
                bef = np.sum([p['sums'][k] for p in prev], 0) / np.maximum(mn, 1)
            d = (now - bef) if k == 'energy' else (bef - now)
            out[k].append(np.where(ok, d, np.nan))
        hp = np.sum([p['hist'] for p in prev], 0)
        ks = ks_dist(cur['hist'], hp)
        out['ks'].append(np.where(ok, ks, np.nan))
        out['ks_stat'].append(np.where(ok, ks * np.sqrt(n * mn / np.maximum(n + mn, 1)), np.nan))
        gp = {k: np.mean([p['g'][k] for p in prev]) for k in ('conf', 'energy', 'cred')}
        wk['conf'].append(gp['conf'] - cur['g']['conf'])
        wk['cred'].append(gp['cred'] - cur['g']['cred'])
        wk['energy'].append(cur['g']['energy'] - gp['energy'])
        wk['ks'].append(float(ks_dist(cur['hist'].sum(0), hp.sum(0))))
    return {k: np.array(v) for k, v in out.items()}, {k: np.array(v) for k, v in wk.items()}


def topm(sc, M):
    fl = np.zeros(sc.shape, bool)
    s = np.nan_to_num(sc, nan=-np.inf)
    for i in range(len(s)):
        o = np.argsort(-s[i], kind='stable')[:M]
        fl[i, o[np.isfinite(s[i, o])]] = True
    return fl


def matched(sc, nflags):
    s = np.nan_to_num(sc, nan=-np.inf).ravel()
    fl = np.zeros(s.shape, bool)
    fl[np.argsort(-s, kind='stable')[:nflags]] = True
    return fl.reshape(sc.shape) & np.isfinite(sc)


def ops(per, sh, events, N):
    fam = dict(per, shift=sh)
    res = {}
    for k, sc in fam.items():
        r = dict(topM={}, matched_to_conf={})
        for q in P16.TOPM_FRAC:
            M = max(1, int(round(q * N)))
            r['topM'][str(M)] = P16.evaluate(topm(sc, M), events, N)
        for t in (0.02, 0.05, 0.1):
            nf = int((np.nan_to_num(per['conf'], nan=-1) > t).sum())
            r['matched_to_conf'][str(t)] = P16.evaluate(matched(sc, nf), events, N)
        r['coverage_app_weeks'] = float(np.isfinite(sc).mean())
        res[k] = r
    return res


def when_eval(sc, nst, labels):
    order = np.argsort(-sc, kind='stable')
    rk = {i: int(np.where(order == i)[0][0]) + 1 for i in range(len(sc))}
    big = np.argsort(-nst, kind='stable')[:3]
    return dict(spearman_vs_steps=float(spearmanr(sc, nst).correlation),
                top_step_weeks={labels[i]: dict(n_steps=int(nst[i]), rank=rk[i]) for i in big},
                top5_weeks={labels[i]: int(nst[i]) for i in order[:5]}, steps_in_top5_weeks=int(nst[order[:5]].sum()))


def weekly(wk, wk_pre, events, labels):
    T = len(labels)
    nst = np.bincount([t for _, t in events], minlength=T)[:T]
    out = dict(weeks=labels, n_steps=nst.tolist(), steps_total=int(nst.sum()), steps_in_top5_chance=float(nst.sum() * 5 / T))
    for k, sc in wk.items():
        thr = float(np.max(wk_pre[k]))
        fired = [i for i in range(T) if sc[i] > thr]
        out[k] = dict(scores=sc.tolist(), when=when_eval(sc, nst, labels),
                      trigger=dict(threshold=thr, calibration=wk_pre[k].tolist(), fired=[labels[i] for i in fired],
                                   steps_in_fired=int(nst[fired].sum()) if fired else 0))
    return out


def tls():
    from a3_anatomy_robustness import from_cache
    N, used, pre = 180, list(range(16, 53)), list(range(0, 17))
    z16 = np.load(f'{TLS_INF}/WEEK-2022-16.npz')
    cal = calibrate(z16['softmax'].astype(np.float64), z16['true_labels'].astype(int), N)
    S = {}
    for w in range(0, 53):
        z = np.load(f'{TLS_INF}/WEEK-2022-{w:02d}.npz')
        c = np.load(f'{CACHE}/tls_{w:02d}.npz')
        S[w] = wstats(z['pred_labels'].astype(int), z['softmax'], c['lse_full'] if len(c['lse_full']) else None,
                      c['lse_sub'], c['hist'], cal, N)
        print('tls', w, flush=True)
    per, wk = new_scores(S, used)
    _, wk_pre = new_scores(S, pre)
    stats16 = {w: (S[w]['n'], S[w]['sums']['conf'], S[w]['g']['conf']) for w in used}
    sh, cf, _, gc = P16.scores(stats16, used)
    assert np.allclose(np.nan_to_num(cf, nan=9), np.nan_to_num(per['conf'], nan=9)) and np.allclose(gc, wk['conf'])
    W, F1, Nt, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    fits = gate_steps(fit_all(W, F1, Nt, ref))
    steps = {c: r['step_week'] for c, r in fits.items() if r['drop'] > P16.THR and r['step_wins']}
    events = [(c, used[1:].index(t)) for c, t in steps.items()]
    return dict(n_apps=N, n_events=len(events), weeks=used[1:], ops=ops(per, sh, events, N),
                weekly=weekly(wk, wk_pre, events, [str(w) for w in used[1:]]),
                notes='energy per-app: every row (full features, weeks 16-52); weekly energy: 10% embedding subsample, weeks 0-52')


def quic():
    import pandas as pd
    import b1_anatomy as Bq
    weeks, C, classes = Bq.panel(Bq.Q.SRC_RUN)
    N = len(classes)
    idx = {w: i for i, w in enumerate(weeks)}
    src = Bq.Q.SRC_WEEK
    fwd = [w for w in weeks if w > src and w not in Bq.EXCL]
    pre = [w for w in weeks if w <= src and w not in Bq.EXCL]
    used = pre[-3:-1] + [src] + fwd
    d = f'{ROOT}/results/anatomy/quic/infer_{Bq.Q.SRC_RUN}'
    zs = np.load(f'{d}/{src}.npz')
    lab = pd.read_parquet(f'{Bq.BASE}/labels_v2_bare1/{src}.parquet')
    lab = lab[lab['SPLIT'] == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    app = pd.Series(zs['rowkey']).map(lab)
    keep = app.isin({c: i for i, c in enumerate(classes)}).to_numpy()
    true = app[keep].map({c: i for i, c in enumerate(classes)}).to_numpy().astype(int)
    cal = calibrate(zs['softmax'][keep].astype(np.float64), true, N)
    S, checks = {}, {}
    for w in pre + fwd:
        z = np.load(f'{d}/{w}.npz')
        c = np.load(f'{CACHE}/quic_{w}.npz')
        checks[w] = json.loads(str(c['check']))['argmax_agree']
        S[w] = wstats(z['pred'].astype(int), z['softmax'], c['lse_full'], c['lse_full'], c['hist'], cal, N)
        print('quic', w, flush=True)
    per, wk = new_scores(S, used)
    _, wk_pre = new_scores(S, pre)
    k0 = used.index(src)
    per = {k: v[k0:] for k, v in per.items()}
    wk = {k: v[k0:] for k, v in wk.items()}
    stats16 = {w: (S[w]['n'], S[w]['sums']['conf'], S[w]['g']['conf']) for w in used}
    sh, cf, _, gc = P16.scores(stats16, used)
    sh, cf, gc = sh[k0:], cf[k0:], gc[k0:]
    assert np.allclose(np.nan_to_num(cf, nan=9), np.nan_to_num(per['conf'], nan=9)) and np.allclose(gc, wk['conf'])
    ref = np.where(C[idx[src]][3] > 0, Bq.f1(C[idx[src]]), np.nan)
    F1 = np.stack([Bq.f1(C[idx[w]]) for w in fwd])
    Nt = np.stack([C[idx[w]][3] for w in fwd])
    fits = gate_steps(fit_all(np.array([idx[w] for w in fwd], float), F1, Nt, ref))
    steps = {c: weeks[int(r['step_week'])] for c, r in fits.items() if r['drop'] > P16.THR and r['step_wins']}
    events = [(c, fwd.index(t)) for c, t in steps.items()]
    ev_no08 = [(c, i) for c, i in events if fwd[i] != '2025-W08']
    return dict(n_apps=N, n_events=len(events), weeks=fwd, n_calibration_flows=int(keep.sum()),
                min_argmax_agree=float(min(checks.values())), ops=ops(per, sh, events, N),
                ops_without_w08=dict(ops(per, sh, ev_no08, N), n_events=len(ev_no08)),
                weekly=weekly(wk, wk_pre, events, fwd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extract_tls', type=str, default=None, help='comma-separated TLS week numbers')
    ap.add_argument('--extract_quic', type=str, default=None, help="'all' or comma-separated QUIC weeks")
    a = ap.parse_args()
    if a.extract_tls:
        for w in a.extract_tls.split(','):
            extract_tls(int(w))
        return
    if a.extract_quic:
        extract_quic(a.extract_quic)
        return
    res = dict(script='scripts/anatomy/p26_detector_baselines.py', tls=tls(), quic=quic())
    jdump(res, OUT)
    for ds in ('tls', 'quic'):
        r = res[ds]
        print(ds, 'events', r['n_events'])
        for k, d in r['ops'].items():
            for M, v in list(d['topM'].items()) + [('m' + t, v) for t, v in d['matched_to_conf'].items()]:
                print(f"  {k:8s} {M:6s} fl/wk {v['flags_per_week']:5.1f} prec {v['precision_recent']:.3f} "
                      f"(ch {v['precision_chance']:.3f}) rec0 {v['recall_same_week']:.2f} (ch {v['recall_same_week_chance']:.2f}) "
                      f"rec4 {v['recall_4wk']:.2f} lead {v['lead_flagged_3wk_before']:.2f} (ch {v['lead_chance']:.2f})")
        for k in ('conf', 'energy', 'cred', 'ks'):
            v = r['weekly'][k]
            print(' ', k, 'top5', v['when']['steps_in_top5_weeks'], v['when']['top_step_weeks'], 'trigger', v['trigger']['fired'],
                  v['trigger']['steps_in_fired'])


if __name__ == '__main__':
    main()
