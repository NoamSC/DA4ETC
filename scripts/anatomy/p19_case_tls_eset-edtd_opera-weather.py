#!/usr/bin/env python
"""Independent audit of the two TLS 22-June-artifact case studies: eset-edtd and opera-weather.

Claim audited (paper Sec. 5): "eset-edtd and opera-weather coincide with the measurement artifact (Appendix) and are not counted."
Own code (does not import c1_case_evidence / a2 / a11 logic); reads only the static week-16 predictions, meta_full, the
model-input cache and test.parquet.

1. Weekly F1 / recall / precision (static week-16 model, 10% inference sample) and an own step-vs-ramp BIC fit (protocol:
   forward weeks 17-52, week present if >= 30 true flows, >= 15 present weeks to be eligible, gate 0.10, degraded > 0.15).
2. A2 windows (3 weeks around the fitted step): JA3 (8-hex prefix) and DST_ASN distributions on ALL test-split flows of the
   app, emergent values (rho 3), U/C/E/B recall-loss cells, Shapley precision share of dF1, where lost flows go.
3. Artifact tests (switch 22 June 2022 10:38-10:52 UTC; NUMBERS A9):
   - exposure = share of PPI_LEN < 30 flows whose histogram total = PPI_LEN, 15-21 June minus 23-29 June (all test flows);
   - hourly exact-match share and recall around the switch; daily recall 15-29 June;
   - counterfactual: the server-direction histograms (PHIST_DST_SIZES, PHIST_DST_IPT) of every sampled flow are rebuilt from
     the packet sequence (the pre-switch curation recipe; checked to reproduce pre-switch histograms exactly) and the frozen
     model is re-run on CPU. If the post-switch recall comes back, the drop is the measurement change.
   - opera-weather: the request-pattern change (5th packet: client request <= 200 B) per 6-hour bin, split by exact-match
     flag, i.e. whether it starts before the switch, under the unchanged measurement regime.
OUT: results/anatomy/paper/p19_case_tls_eset-edtd_opera-weather.json
RUN: sbatch -J p19_case scripts/anatomy/slurm/anat_cpu.slurm scripts/anatomy/p19_case_tls_eset-edtd_opera-weather.py  (CPU, ~15 min; job 1203219)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
DS = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
STATIC = ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'
META = ROOT / 'results/critics_repro/lab_labels/meta_full'
ICACHE = ROOT / 'results/critics_repro/lab_labels/input_cache'
SRC = ROOT / 'exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16'
OUT = ROOT / 'results/anatomy/paper/p19_case_tls_eset-edtd_opera-weather.json'

APPS = ['eset-edtd', 'opera-weather']
CTRL = ['eset-ts', 'eset-esa', 'microsoft-diagnostic', 'google-www']   # siblings / unexposed control
FWD = list(range(17, 53))
N_PRESENT, MIN_WEEKS, GATE, THR, W, RHO = 30, 15, 0.10, 0.15, 3, 3
SW_LO, SW_HI = pd.Timestamp('2022-06-22 10:38'), pd.Timestamp('2022-06-22 10:52')   # UTC
HIST = ['PHIST_SRC_SIZES', 'PHIST_DST_SIZES', 'PHIST_SRC_IPT', 'PHIST_DST_IPT']
FS_IDX = {'PHIST_DST_SIZES': slice(16, 24), 'PHIST_DST_IPT': slice(32, 40)}           # flowstats layout (cesnet_dataloader)

name2id = json.load(open(DS / 'label_mapping.json'))
id2name = {v: k for k, v in name2id.items()}


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def prf(tp, fp, fn):
    rec = tp / (tp + fn) if tp + fn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return f1, rec, prec


# ------------------------------------------------------------------ 1. weekly panel + own fit
def weekly(cids):
    rows = {c: [] for c in cids}
    for w in [16] + FWD:
        z = np.load(STATIC / f'WEEK-2022-{w:02d}.npz')
        t, p = z['true_labels'], z['pred_labels']
        for c in cids:
            tp = int(((t == c) & (p == c)).sum()); n = int((t == c).sum()); npred = int((p == c).sum())
            f1, rec, prec = prf(tp, npred - tp, n - tp)
            rows[c].append(dict(week=w, n_true=n, tp=tp, fp=npred - tp, fn=n - tp, f1=r4(f1), recall=r4(rec), precision=r4(prec)))
    return rows


def fit(wk, excl=()):
    ref = wk[0]['f1']
    pts = [(r['week'], r['f1']) for r in wk[1:] if r['n_true'] >= N_PRESENT and r['week'] not in excl]
    x = np.array([a for a, _ in pts], float); y = np.array([b for _, b in pts], float); n = len(y)
    out = dict(ref_week16=ref, n_present=n, eligible=bool(n >= MIN_WEEKS), excluded_weeks=list(excl))
    if n < 5:
        return out
    best = min(((((y[:i] - y[:i].mean()) ** 2).sum() + ((y[i:] - y[i:].mean()) ** 2).sum(), i) for i in range(2, n - 2)))
    sse_s, i = best
    A = np.vstack([x, np.ones(n)]).T
    sse_l = float(((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2).sum())
    bic = lambda s, k: n * np.log(max(s, 1e-12) / n) + k * np.log(n)
    pre, post = y[:i].mean(), y[i:].mean()
    drop = ref - y.min()
    out.update(drop=r4(drop), degraded=bool(drop > THR), step_week=int(x[i]), level_pre=r4(pre), level_post=r4(post),
               step_size=r4(pre - post), bic_step=r4(bic(sse_s, 3)), bic_ramp=r4(bic(sse_l, 2)),
               step_wins_bic=bool(bic(sse_s, 3) < bic(sse_l, 2)),
               paper_step=bool(n >= MIN_WEEKS and drop > THR and bic(sse_s, 3) < bic(sse_l, 2) and pre - post >= GATE))
    return out


# ------------------------------------------------------------------ raw rows
def parse_hist(s):
    return np.array([json.loads(v) for v in s], dtype=np.int64)


def size_bin(v):
    return np.clip(np.floor(np.log2(np.maximum(np.asarray(v, float), 1))) - 3, 0, 7).astype(int)


def rebuild(sz, dr, ipt, d):
    """Histogram of packet sizes and same-direction inter-packet times (ms) of direction d, from the PPI sequence."""
    m = dr == d
    hs = np.bincount(size_bin(sz[m]), minlength=8)
    gaps = np.diff(np.cumsum(ipt)[m])
    hi = np.bincount(size_bin(gaps), minlength=8) if len(gaps) else np.zeros(8, int)
    return hs, hi


def load_rows(weeks):
    cols = ['ID', 'APP', 'TIME_FIRST', 'DST_ASN', 'TLS_JA3', 'TLS_SNI', 'PPI_LEN', 'PPI_SIZES', 'PPI_DIRECTIONS', 'PPI_IPT'] + HIST
    out = []
    for w in weeks:
        t = pq.read_table(DS / f'WEEK-2022-{w:02d}/test.parquet', columns=cols,
                          filters=[('APP', 'in', APPS)]).to_pandas()
        t['week'] = w
        out.append(t)
    d = pd.concat(out, ignore_index=True)
    d['t'] = pd.to_datetime(d['TIME_FIRST'])
    for h in HIST:
        d[h] = list(parse_hist(d[h]))
    d['exact'] = [(a.sum() + b.sum()) == L for a, b, L in zip(d.PHIST_SRC_SIZES, d.PHIST_DST_SIZES, d.PPI_LEN)]
    d['ja3'] = d['TLS_JA3'].fillna('').str[:8]
    d['p5'] = [(s[4] * r[4]) if len(s) > 4 else 0 for s, r in zip(d.PPI_SIZES, d.PPI_DIRECTIONS)]
    return d


def sample_rows(weeks, cid, d):
    """Sampled rows of class cid (true) in npz order, with static pred and the raw row joined by ID."""
    parts = []
    for w in weeks:
        m = np.load(META / f'WEEK-2022-{w:02d}.npz'); z = np.load(STATIC / f'WEEK-2022-{w:02d}.npz')
        assert (m['label'] == z['true_labels']).all()
        ix = np.where(m['label'] == cid)[0]
        parts.append(pd.DataFrame(dict(week=w, row=ix, ID=m['id'][ix], pred=z['pred_labels'][ix])))
    s = pd.concat(parts, ignore_index=True)
    s = s.merge(d[d.APP == id2name[cid]].drop(columns=['week']), on='ID', how='left', validate='one_to_one')
    assert s['APP'].notna().all(), 'ID join failed'
    return s


# ------------------------------------------------------------------ model counterfactual
_model = None


def model():
    global _model
    if _model is None:
        from temporal_generalization import load_model_from_checkpoint
        _model = load_model_from_checkpoint(SRC / 'weights/best_model.pth', SRC / 'config.json', 180, 'cpu').eval()
    return _model


NS = np.load(DS / 'normalization_stats_clipmask.npz')


def predict_cf(s):
    """Static prediction (check) and prediction with server histograms rebuilt from the packet sequence."""
    p0, p1, same = np.zeros(len(s), int), np.zeros(len(s), int), np.zeros(len(s), bool)
    for w, g in s.groupby('week'):
        ppi = np.load(ICACHE / f'WEEK-2022-{w:02d}_ppi.npy', mmap_mode='r')
        fs = np.load(ICACHE / f'WEEK-2022-{w:02d}_fs.npy', mmap_mode='r')
        r = g['row'].to_numpy()
        P = torch.tensor(np.asarray(ppi[r])); F0 = np.asarray(fs[r]).copy(); F1 = F0.copy()
        for k, gr in enumerate(g.itertuples()):
            hs, hi = rebuild(np.array(gr.PPI_SIZES), np.array(gr.PPI_DIRECTIONS), np.array(gr.PPI_IPT, float), -1)
            same[g.index[k]] = np.array_equal(hs, gr.PHIST_DST_SIZES) and np.array_equal(hi, gr.PHIST_DST_IPT)
            for col, v in (('PHIST_DST_SIZES', hs), ('PHIST_DST_IPT', hi)):
                sl = FS_IDX[col]
                x = np.clip(v.astype(np.float32), NS['flowstats_clip_lo'][sl], NS['flowstats_clip_hi'][sl])
                F1[k, sl] = (x - NS['flowstats_mean'][sl]) / (NS['flowstats_std'][sl] + 1e-8)
        with torch.no_grad():
            p0[g.index] = model()((P, torch.tensor(F0)))['class_preds'].argmax(1).numpy()
            p1[g.index] = model()((P, torch.tensor(F1)))['class_preds'].argmax(1).numpy()
    assert (p0 == s['pred'].to_numpy()).mean() > 0.999, 'CPU replay differs from the stored predictions'
    return p1, same


# ------------------------------------------------------------------ 2. A2 windows
def dist(v):
    return v.value_counts(normalize=True)


def tvd(a, b):
    return 0.5 * (a.reindex(a.index.union(b.index), fill_value=0) - b.reindex(a.index.union(b.index), fill_value=0)).abs().sum()


def emergent(pre, post):
    pre = pre.reindex(post.index, fill_value=0)
    return set(post.index[post >= RHO * np.maximum(pre, 0.002)])


def window_block(cid, step, d, s, rows):
    pre_w = [w for w in range(step - W, step) if 16 <= w <= 52]
    post_w = [w for w in range(step, step + W) if 16 <= w <= 52]
    app = id2name[cid]
    A = d[d.APP == app]
    a0, a1 = A[A.week.isin(pre_w)], A[A.week.isin(post_w)]
    out = dict(pre_weeks=pre_w, post_weeks=post_w, n_all_pre=len(a0), n_all_post=len(a1))
    for key, col in (('ja3', 'ja3'), ('asn', 'DST_ASN')):
        d0, d1 = dist(a0[col]), dist(a1[col])
        out[f'top_{key}_pre'] = {str(k): r4(v) for k, v in d0.head(3).items()}
        out[f'top_{key}_post'] = {str(k): r4(v) for k, v in d1.head(3).items()}
        out[f'tvd_{key}'] = r4(tvd(d0, d1))
        em = emergent(d0, d1)
        out[f'emergent_{key}_post_share'] = r4(a1[col].isin(em).mean()) if len(a1) else None
    out['top_sni_post'] = {str(k): r4(v) for k, v in dist(a1['TLS_SNI']).head(2).items()}
    # pooled F1 / R / P on the sample
    def pool(ws):
        rr = [r for r in rows if r['week'] in ws]
        tp, fp, fn = (sum(r[k] for r in rr) for k in ('tp', 'fp', 'fn'))
        return prf(tp, fp, fn), tp + fn, fp
    (f0, R0, P0), n0, fp0 = pool(pre_w); (f1, R1, P1), n1, fp1 = pool(post_w)
    f = lambda R, P: 2 * R * P / (R + P) if R + P else 0.0
    prec_part = 0.5 * ((f(R0, P0) - f(R0, P1)) + (f(R1, P0) - f(R1, P1)))
    out.update(n_sample_pre=n0, n_sample_post=n1, F1_pre=r4(f0), F1_post=r4(f1), R_pre=r4(R0), R_post=r4(R1),
               P_pre=r4(P0), P_post=r4(P1), fp_pre=fp0, fp_post=fp1,
               prec_share_dF1=r4(prec_part / (f0 - f1)) if f0 != f1 else None)
    # U/C/E/B cells on the sample (recall-loss contributions)
    s0, s1 = s[s.week.isin(pre_w)], s[s.week.isin(post_w)]
    eJ = emergent(dist(s0['ja3']), dist(s1['ja3'])); eA = emergent(dist(s0['DST_ASN']), dist(s1['DST_ASN']))
    cell = np.where(s1['ja3'].isin(eJ), np.where(s1['DST_ASN'].isin(eA), 'B', 'C'), np.where(s1['DST_ASN'].isin(eA), 'E', 'U'))
    Rpre = (s0.pred == cid).mean(); LR = Rpre - (s1.pred == cid).mean()
    out['recall_loss'] = r4(LR)
    out['cells'] = {k: dict(n=int((cell == k).sum()),
                            share_of_loss=r4((cell == k).mean() * (Rpre - (s1.pred[cell == k] == cid).mean()) / LR)
                            if (cell == k).any() and LR else 0.0) for k in 'UCEB'}
    lost = s1[s1.pred != cid].pred.map(id2name).value_counts(normalize=True)
    out['post_flows_predicted_as'] = {k: r4(v) for k, v in lost.head(4).items()}
    out['post_misclassified_share'] = r4((s1.pred != cid).mean())
    return out


# ------------------------------------------------------------------ 3. artifact block
def artifact_block(cid, d, s, p_cf, same):
    app = id2name[cid]
    A = d[(d.APP == app) & (d.PPI_LEN < 30)]
    day = A.t.dt.floor('D')
    ex = A.groupby(day).exact.agg(['mean', 'size'])
    pre = A[(A.t >= '2022-06-15') & (A.t < '2022-06-22')].exact.mean()
    post = A[(A.t >= '2022-06-23') & (A.t < '2022-06-30')].exact.mean()
    out = dict(exposure=r4(pre - post),
               exact_share_daily={str(k.date()): dict(share=r4(v['mean']), n=int(v['size']))
                                  for k, v in ex.loc['2022-06-15':'2022-06-29'].iterrows()})
    s = s.assign(ok=(s.pred == cid), ok_cf=(p_cf == cid), dst_hist_same=same)
    sd = s.groupby(s.t.dt.floor('D'))
    out['recall_daily'] = {str(k.date()): dict(recall=r4(g.ok.mean()), n=len(g)) for k, g in sd
                           if pd.Timestamp('2022-06-15') <= k <= pd.Timestamp('2022-06-29')}
    def rr(g):
        return dict(n=len(g), recall=r4(g.ok.mean()), recall_server_hist_rebuilt=r4(g.ok_cf.mean()),
                    dst_hist_already_sequence_consistent=r4(g.dst_hist_same.mean()))
    b = {'21 Jun (full day)': s[(s.t >= '2022-06-21') & (s.t < '2022-06-22')],
         '22 Jun 00:00-10:38 UTC (before switch)': s[(s.t >= '2022-06-22') & (s.t < SW_LO)],
         '22 Jun 10:52-24:00 UTC (after switch)': s[(s.t >= SW_HI) & (s.t < '2022-06-23')],
         'pre window, before switch': s[s.t < SW_LO],
         'post window (step weeks), after switch': s[s.t >= SW_HI]}
    out['recall_around_switch'] = {k: rr(g) for k, g in b.items()}
    # hourly on 22 June, all test flows: exact share; sample: recall
    H = d[(d.APP == app) & (d.t >= '2022-06-22 06:00') & (d.t < '2022-06-22 16:00')]
    hs = s[(s.t >= '2022-06-22 06:00') & (s.t < '2022-06-22 16:00')]
    out['hourly_22jun_utc'] = [dict(hour=int(h), n_all=int((H.t.dt.hour == h).sum()),
                                    exact_share=r4(H[(H.t.dt.hour == h) & (H.PPI_LEN < 30)].exact.mean()),
                                    n_sample=int((hs.t.dt.hour == h).sum()), recall=r4(hs[hs.t.dt.hour == h].ok.mean()))
                               for h in range(6, 16)]
    return out


def opera_request(d, s, cid):
    A = d[d.APP == 'opera-weather'].copy()
    A['new'] = (A.p5 > 0) & (A.p5 <= 200)
    out = dict(rule='5th packet is a client packet of <= 200 B (median 573 B before)')
    out['weekly'] = {int(w): dict(n=len(g), new_share=r4(g.new.mean()), median_p5=float(g.p5.median())) for w, g in A.groupby('week')}
    B = A[(A.t >= '2022-06-19') & (A.t < '2022-06-24')]
    out['by_6h_and_exact'] = [dict(bin=str(k), exact=bool(e), n=len(g), new_share=r4(g.new.mean()))
                              for (k, e), g in B.groupby([B.t.dt.floor('6h'), 'exact'])]
    pre = A[A.t < SW_LO]
    out['21 Jun 12:00 UTC to switch (22 Jun 10:38)'] = dict(n=int(((pre.t >= '2022-06-21 12:00')).sum()),
                                             new_share=r4(pre[pre.t >= '2022-06-21 12:00'].new.mean()),
                                             exact_share=r4(pre[(pre.t >= '2022-06-21 12:00') & (pre.PPI_LEN < 30)].exact.mean()))
    out['15-20 Jun'] = dict(n=int(((A.t >= '2022-06-15') & (A.t < '2022-06-21')).sum()),
                            new_share=r4(A[(A.t >= '2022-06-15') & (A.t < '2022-06-21')].new.mean()))
    ss = s.assign(new=(s.p5 > 0) & (s.p5 <= 200), ok=s.pred == cid)
    win = ss[(ss.t >= '2022-06-13') & (ss.t < '2022-07-04')]
    out['sample_recall_by_pattern_W24-26'] = {('new' if k else 'old'): dict(n=len(g), recall=r4(g.ok.mean()))
                                              for k, g in win.groupby('new')}
    out['sample_recall_by_pattern_before_switch_W24-25'] = {
        ('new' if k else 'old'): dict(n=len(g), recall=r4(g.ok.mean()))
        for k, g in win[win.t < SW_LO].groupby('new')}
    return out


def ctrl_block(rows_all, cid_main, step):
    out = {}
    pre_w, post_w = list(range(step - W, step)), list(range(step, step + W))
    for c in CTRL:
        cc = name2id[c]
        def pool(ws):
            rr = [r for r in rows_all[cc] if r['week'] in ws]
            tp, fp, fn = (sum(r[k] for r in rr) for k in ('tp', 'fp', 'fn'))
            return prf(tp, fp, fn), tp + fn
        (f0, R0, P0), n0 = pool(pre_w); (f1, R1, P1), n1 = pool(post_w)
        out[c] = dict(n_pre=n0, n_post=n1, F1=[r4(f0), r4(f1)], R=[r4(R0), r4(R1)], P=[r4(P0), r4(P1)])
    # who lands in eset-ts after the step
    fp = {}
    for w in post_w:
        z = np.load(STATIC / f'WEEK-2022-{w:02d}.npz'); t, p = z['true_labels'], z['pred_labels']
        m = (p == name2id['eset-ts']) & (t != name2id['eset-ts'])
        for k, v in zip(*np.unique(t[m], return_counts=True)):
            fp[id2name[int(k)]] = fp.get(id2name[int(k)], 0) + int(v)
    tot = sum(fp.values())
    out['eset-ts_false_positives_post_by_true_app'] = {k: dict(n=v, share=r4(v / tot)) for k, v in
                                                       sorted(fp.items(), key=lambda x: -x[1])[:3]}
    return out


def main():
    cids = [name2id[a] for a in APPS + CTRL]
    rows = weekly(cids)
    d = load_rows(range(22, 29))
    print('raw rows', len(d), flush=True)
    res = dict(script='scripts/anatomy/p19_case_tls_eset-edtd_opera-weather.py',
               model='exps/cesnet_mm_repro_w16_nw2 week-16 (static), 10% inference sample; raw features on all test-split flows',
               switch_utc=[str(SW_LO), str(SW_HI)], apps={})
    for app in APPS:
        cid = name2id[app]
        f = fit(rows[cid])
        step = f.get('step_week', 26)
        s = sample_rows(range(22, 29), cid, d)
        print(app, 'rows', len(s), flush=True)
        p_cf, same = predict_cf(s)
        print(app, 'counterfactual done', flush=True)
        blk = dict(weekly=rows[cid], fit=f, fit_without_weeks_25_26=fit(rows[cid], excl=(25, 26)),
                   window=window_block(cid, step, d, s, rows[cid]), artifact=artifact_block(cid, d, s, p_cf, same))
        if app == 'opera-weather':
            blk['window_at_W25'] = window_block(cid, 25, d, s, rows[cid])
            blk['request_change'] = opera_request(d, s, cid)
        else:
            blk['controls'] = ctrl_block(rows, cid, step)
        # check of the rebuild recipe: pre-switch flows whose exported histograms are exact must be reproduced
        pre = d[(d.APP == app) & (d.t < SW_LO) & d.exact & (d.PPI_LEN < 30)].head(3000)
        ok = [np.array_equal(rebuild(np.array(r.PPI_SIZES), np.array(r.PPI_DIRECTIONS), np.array(r.PPI_IPT, float), -1)[0],
                             r.PHIST_DST_SIZES) for r in pre.itertuples()]
        blk['rebuild_check_pre_switch_exact_flows'] = dict(n=len(ok), dst_sizes_reproduced=r4(np.mean(ok)))
        res['apps'][app] = blk
        print(app, json.dumps(blk['fit']), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
