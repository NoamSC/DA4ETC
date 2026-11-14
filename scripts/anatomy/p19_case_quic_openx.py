"""Audit of the QUIC openx case (paper Sec. 5: "openx has a step ... because other applications' flows are assigned to it").

Independent re-derivation from the raw week files (does not import c1_case_evidence / b1_* logic):
  inputs  results/anatomy/quic/infer_<run>/<week>.npz (rowkey, pred, classes; test split),
          CESNET-QUICEXT-25 labels_v2_bare1/<week>.parquet (ROWKEY, APP, SPLIT), weeks/<week>/test.parquet (FP_EXT, DST_ASN).
  rows    test rows whose true app is one of the 50 panel classes (as the panel); pred = argmax over the 50 classes.
  models  source_final (paper QUIC source, NUMBERS QS2), source_2024-W41 (first run, used by the c1 case file), dann_srconly (QS).
  rules   NUMBERS Protocol + ANATOMY_A2_PREREG.md: drop = F1(2024-W41) - min forward F1 (Ntrue >= 30); degraded = drop > 0.15;
          step (k=3) vs OLS ramp (k=2) by BIC on the 30 forward weeks; gate step_pre - step_post >= 0.10; windows W = 3;
          collateral = precision share (Shapley) of dF1 >= 0.6; emergent value p_post >= 3 * max(p_pre, 0.002).
Output: results/anatomy/paper/p19_case_quic_openx.json
"""
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DS = '/home/anatbr/dataset/CESNET-QUICEXT-25'
OUT = f'{ROOT}/results/anatomy/paper/p19_case_quic_openx.json'
APP = 'openx'
SRC = '2024-W41'
EXCL = {'2024-W22', '2024-W23', '2024-W44', '2024-W50', '2025-W11'}
RUNS = ['source_final', 'source_2024-W41', 'dann_srconly']
LAST = '2025-W22'


def labels(w):
    t = pq.read_table(f'{DS}/labels_v2_bare1/{w}.parquet').to_pandas()
    return t


def week_stats(run, w, lab_all):
    z = np.load(f'{ROOT}/results/anatomy/quic/infer_{run}/{w}.npz')
    classes = [str(c) for c in z['classes']]
    lab = lab_all[lab_all.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    rk = z['rowkey']
    true = pd.Series(rk).map(lab).to_numpy()
    keep = np.isin(true, classes)
    pred = np.array(classes)[z['pred'].astype(int)]
    df = pd.DataFrame({'rowkey': rk[keep], 'true': true[keep], 'pred': pred[keep]})
    return df


def prf(tp, fp, n):
    r = tp / n if n else np.nan
    p = tp / (tp + fp) if tp + fp else np.nan
    f = 2 * p * r / (p + r) if (p + r) and not np.isnan(p + r) else 0.0
    return f, r, p


def stepfit(x, y):
    n = len(y)
    best = None
    for k in range(1, n):
        a, b = y[:k].mean(), y[k:].mean()
        sse = ((y[:k] - a) ** 2).sum() + ((y[k:] - b) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, k, a, b)
    sse_s, k, a, b = best
    co = np.polyfit(x, y, 1)
    sse_l = ((np.polyval(co, x) - y) ** 2).sum()
    bic_s = n * np.log(sse_s / n) + 3 * np.log(n)
    bic_l = n * np.log(sse_l / n) + 2 * np.log(n)
    return dict(step_index=int(k), step_pre=float(a), step_post=float(b), size=float(a - b), sse_step=float(sse_s),
                sse_ramp=float(sse_l), bic_step=float(bic_s), bic_ramp=float(bic_l), step_wins=bool(bic_s < bic_l))


def window(df_by_week, pre, post, meta=None):
    def pool(ws):
        d = pd.concat([df_by_week[w] for w in ws])
        n = int((d.true == APP).sum())
        tp = int(((d.true == APP) & (d.pred == APP)).sum())
        fp = int(((d.true != APP) & (d.pred == APP)).sum())
        fp_by = d[(d.true != APP) & (d.pred == APP)].true.value_counts().head(8).to_dict()
        return dict(n=n, tp=tp, fp=fp, fp_by_app={k: int(v) for k, v in fp_by.items()}), d
    a, da = pool(pre)
    b, db = pool(post)
    Fa, Ra, Pa = prf(a['tp'], a['fp'], a['n'])
    Fb, Rb, Pb = prf(b['tp'], b['fp'], b['n'])
    # Shapley split of dF1 between recall and precision
    f = lambda r, p: 2 * p * r / (p + r)
    dF = Fa - Fb
    dR = 0.5 * ((f(Ra, Pa) - f(Rb, Pa)) + (f(Ra, Pb) - f(Rb, Pb)))
    dP = dF - dR
    out = dict(pre_weeks=pre, post_weeks=post, pre=dict(a, F1=Fa, R=Ra, P=Pa), post=dict(b, F1=Fb, R=Rb, P=Pb), dF1=dF,
               L_R=Ra - Rb, prec_share=dP / dF if dF else None, recall_share=dR / dF if dF else None)
    # prevalence counterfactuals (per-week means): post precision with the pre app volume; with the pre FP rate
    tpw_a, fpw_a = a['tp'] / len(pre), a['fp'] / len(pre)
    tpw_b, fpw_b = b['tp'] / len(post), b['fp'] / len(post)
    out['per_week'] = dict(n_pre=a['n'] / len(pre), n_post=b['n'] / len(post), fp_pre=fpw_a, fp_post=fpw_b)
    tp_cf = Rb * a['n'] / len(pre)
    out['cf_post_P_with_pre_volume'] = tp_cf / (tp_cf + fpw_b)
    out['cf_post_P_with_pre_FP'] = tpw_b / (tpw_b + fpw_a)
    out['cf_post_F1_with_pre_volume'] = f(Rb, out['cf_post_P_with_pre_volume'])
    if meta is not None:
        out['keys'] = client_server(da, db, meta, Ra, Rb)
    return out


def client_server(da, db, meta, Ra, Rb):
    res = {}
    A = da[da.true == APP].merge(meta, on='rowkey', how='left')
    B = db[db.true == APP].merge(meta, on='rowkey', how='left')
    for col in ['FP_EXT', 'DST_ASN']:
        pa = A[col].value_counts(normalize=True)
        pb = B[col].value_counts(normalize=True)
        allk = pa.index.union(pb.index)
        tvd = 0.5 * np.abs(pa.reindex(allk, fill_value=0) - pb.reindex(allk, fill_value=0)).sum()
        emer = [k for k in pb.index if pb[k] >= 3 * max(pa.get(k, 0.0), 0.002)]
        res[col] = dict(n_distinct=[int(A[col].nunique()), int(B[col].nunique())], tvd=float(tvd),
                        emergent=[str(e) for e in emer], emergent_post_share=float(pb.reindex(emer).sum()) if emer else 0.0,
                        top_pre={str(k): round(float(v), 4) for k, v in pa.head(4).items()},
                        top_post={str(k): round(float(v), 4) for k, v in pb.head(4).items()})
    ef = set(res['FP_EXT']['emergent'])
    ea = set(res['DST_ASN']['emergent'])
    B['cell'] = np.where(B.FP_EXT.astype(str).isin(ef), np.where(B.DST_ASN.astype(str).isin(ea), 'B', 'C'),
                         np.where(B.DST_ASN.astype(str).isin(ea), 'E', 'U'))
    contrib = {}
    for c in 'UCEB':
        m = B.cell == c
        s = m.mean()
        rk = (B[m].pred == APP).mean() if m.any() else 0.0
        contrib[c] = dict(share=float(s), n=int(m.sum()), contrib=float(s * (Ra - rk)) if m.any() else 0.0)
    res['cells'] = contrib
    return res


def main():
    weeks_all = sorted(f[:-8] for f in os.listdir(f'{DS}/labels_v2_bare1') if f.endswith('.parquet'))
    weeks = [w for w in weeks_all if SRC <= w <= LAST and w not in EXCL]
    fwd = [w for w in weeks if w > SRC]
    assert len(fwd) == 30, len(fwd)
    out = dict(app=APP, dataset='CESNET-QUICEXT-25', source_week=SRC, forward_weeks=fwd, script='scripts/anatomy/p19_case_quic_openx.py',
               rows='test split, true app in the 50 panel classes', runs={})
    labs = {}
    vol = {}
    for w in weeks:
        labs[w] = labels(w)
        L = labs[w]
        vol[w] = dict(all_splits=int((L.APP == APP).sum()), test=int(((L.APP == APP) & (L.SPLIT == 'test')).sum()),
                      total_rows=int(len(L)))
        print(w, vol[w], flush=True)
    out['openx_label_volume'] = vol
    win_weeks = ['2025-W01', '2025-W02', '2025-W03', '2025-W04', '2025-W05', '2025-W06', '2025-W07', '2025-W08', '2025-W09', '2025-W10']
    meta = []
    for w in win_weeks:
        t = pq.read_table(f'{DS}/weeks/{w}/test.parquet', columns=['ROWKEY', 'FP_EXT', 'DST_ASN']).to_pandas()
        t = t.rename(columns={'ROWKEY': 'rowkey'}).drop_duplicates('rowkey')
        t['FP_EXT'] = t.FP_EXT.astype(str)
        t['DST_ASN'] = t.DST_ASN.astype(str)
        meta.append(t)
    meta = pd.concat(meta).drop_duplicates('rowkey')
    for run in RUNS:
        dfs = {w: week_stats(run, w, labs[w]) for w in weeks}
        weekly = []
        for w in weeks:
            d = dfs[w]
            n = int((d.true == APP).sum())
            tp = int(((d.true == APP) & (d.pred == APP)).sum())
            fp = int(((d.true != APP) & (d.pred == APP)).sum())
            F, R, P = prf(tp, fp, n)
            top = d[(d.true != APP) & (d.pred == APP)].true.value_counts().head(4)
            weekly.append(dict(week=w, Ntrue=n, TP=tp, FP=fp, F1=F, R=R, P=P, fp_top={k: int(v) for k, v in top.items()}))
            print(run, w, n, tp, fp, round(F, 3), flush=True)
        ref = weekly[0]['F1']
        fw = [r for r in weekly[1:] if r['Ntrue'] >= 30]
        drop = ref - min(r['F1'] for r in fw)
        x = np.array([weeks_all.index(r['week']) for r in weekly[1:]], float)
        y = np.array([r['F1'] for r in weekly[1:]])
        sf = stepfit(x, y)
        sf['step_week'] = fwd[sf['step_index']]
        sf.update(ref_F1=ref, drop=drop, degraded=bool(drop > 0.15), gated_step=bool(drop > 0.15 and sf['step_wins'] and sf['size'] >= 0.10))
        r = dict(weekly=weekly, step=sf)
        # windows: the claimed step week (2025-W07) and the fitted step week; plus W = 2, 4 sensitivity at W07
        r['win_W07'] = window(dfs, ['2025-W04', '2025-W05', '2025-W06'], ['2025-W07', '2025-W08', '2025-W09'], meta)
        r['win_W07_W2'] = window(dfs, ['2025-W05', '2025-W06'], ['2025-W07', '2025-W08'])
        r['win_W07_W4'] = window(dfs, ['2025-W03', '2025-W04', '2025-W05', '2025-W06'], ['2025-W07', '2025-W08', '2025-W09', '2025-W10'], meta)
        r['win_W07_noW08'] = window(dfs, ['2025-W04', '2025-W05', '2025-W06'], ['2025-W07'])
        out['runs'][run] = r
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=1, default=float)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
