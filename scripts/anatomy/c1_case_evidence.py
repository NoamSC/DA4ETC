#!/usr/bin/env python
"""C1: per-application drift case-study evidence (TLS Year22 or QUICEXT-25), aggregates only.

Purpose: one checkable evidence file + one standard figure per app, so every sentence of a case study can be traced to a
key of the JSON. Frozen source model: TLS week-16 (results/inference/cesnet_mm_repro_w16_vanilla, weeks 17-52); QUIC
2024-W41 (results/anatomy/quic/infer_source_2024-W41, the b1_anatomy forward weeks). Changepoint t* = the protocol
step fit (anat_common/e4; paper rule: BIC step and fitted loss >= 0.10); windows as A2 (3 weeks each side; QUIC skips
excluded weeks as b1_taxonomy). --t overrides t* (descriptive runs, e.g. apps not eligible for a fit).

Computed (app flows = true label is the app):
  weekly     F1 / recall / precision / Ntrue / false positives per week (TLS: 10% inference sample; QUIC: test split)
  step       stored fit record, gated flag, stored A2 / B1 class
  a2         A2 quantities recomputed with a2_jump_taxonomy.app_metrics + classify (cells U/C/E/B, matched-pair drop,
             same-source-IP drop (TLS), AUC vs adjacent-week null), with a check against the stored taxonomy record
  keys       top client fingerprints (TLS JA3 / QUIC FP_EXT, 8-hex prefixes only), DST_ASNs and SNIs, pre vs post:
             share, recall, emergent flag; weekly share + recall of the top-3 ASNs and fingerprints (all weeks)
  pairs      matched (fingerprint, ASN) pairs (>= 20 flows both windows): recall pre vs post
  inputs     standardized mean difference (post - pre) of the 134 raw model inputs (IPT/DIR/SIZE x 30 + 44 flow stats),
             top 10, with the adjacent-week null (pre weeks t*-2 vs t*-1) and two controls: never-degraded apps
             (drop <= 0.15) on the app's dominant ASN and on other ASNs (median SMD, share with |SMD| >= the app's);
             medians / p90 of flow stats; per-position median signed size; QUIC full/resumed split (no PSK ext 41)
  lost_to    predicted classes of the app's misclassified flows, pre vs post
  collateral true classes of other apps' flows predicted as the app, pre vs post
  siblings   apps on the same dominant ASN or the same SNI domain: flows and F1 pre vs post, their own fit
  daily      daily n / recall of the app's flows in the weeks t*-1 and t*
Privacy: no IPs (source codes are an in-memory keyed hash, used only for an aggregate), no raw JA3 strings, no per-flow
rows. Figure (3 panels, drawn from the JSON only; `--fig_only` redraws every existing case): weekly F1 with the step fit,
the top destination networks' share of the app's flows, and the median signed packet size per position before vs after.

Inputs: TLS meta (results/critics_repro/lab_labels/meta_full), TLS test.parquet, QUIC weeks/<w>/test.parquet +
labels_v2_bare1, the inference dirs above, results/anatomy/a2_taxonomy.json, b1_quic_anatomy.json, b1_quic_taxonomy.json,
results/anatomy/quic/panel_source_2024-W41.npz.
Outputs: results/anatomy/cases/<tls|quic>_<app>[_t<week>].json, figs/anatomy/cases/<tls|quic>_<app>[_t<week>].png
Run: sbatch -J c1 scripts/anatomy/slurm/anat_cpu.slurm scripts/anatomy/c1_case_evidence.py --dataset tls --app docker-registry
"""
import argparse
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a2_jump_taxonomy as A  # noqa: E402
import quic_data as Q  # noqa: E402
from anat_common import ROOT, f1_from_counts, flatten_png, jdump  # noqa: E402

warnings.filterwarnings('ignore')
TLS_DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
QUIC_DS = '/home/anatbr/dataset/CESNET-QUICEXT-25'
QINF = f'{ROOT}/results/anatomy/quic/infer_source_final'   # = quic_data.SRC_RUN
OUTJ = f'{ROOT}/results/anatomy/cases'
OUTF = f'{ROOT}/figs/anatomy/cases'
W = 3
CTRL_PER_WEEK = 400          # sampled flows per control app per window week
FEAT = ([f'ipt{k}' for k in range(1, 31)] + [f'dir{k}' for k in range(1, 31)] + [f'size{k}' for k in range(1, 31)] + Q.FS8 +
        [f'{h}{k}' for h in ('phist_src_size', 'phist_dst_size', 'phist_src_ipt', 'phist_dst_ipt') for k in range(8)] +
        ['end_idle', 'end_active', 'end_eof', 'end_other'])
STATS = ['BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'DURATION', 'PPI_LEN', 'PPI_ROUNDTRIPS']


def fp_hex(x, ds):
    return x[:8] if ds == 'tls' else f'{int(x) & 0xffffffff:08x}'


def domain(s):
    s = str(s or '').strip('.').lower()
    p = s.split('.')
    return '.'.join(p[-2:]) if len(p) >= 2 else s


def parse_hist(col):
    """TLS PHIST_* string column '[a, b, ...]' -> (n, 8) float."""
    v = col.to_pylist()
    s = ','.join(x.strip()[1:-1] for x in v)
    return np.array(s.split(','), dtype=np.float64).reshape(len(v), 8)


def psk_flags(col):
    arr = col.combine_chunks()
    off = arr.offsets.to_numpy()
    cs = np.r_[0, np.cumsum(arr.values.to_numpy() == 41)]
    return (cs[off[1:]] - cs[off[:-1]]) > 0


# ---------------------------------------------------------------- dataset adapters
class TLS:
    name = 'tls'

    def __init__(self):
        from data_utils.cesnet_labels import load_label_mapping
        n2i, _ = load_label_mapping(Path(TLS_DS))
        self.classes = [None] * 180
        for k, v in n2i.items():
            self.classes[v] = k
        self.cnt, self.fits = A.static_fits()
        self.weeks = list(range(16, 53))
        self.source = 16
        self.key = open(f'{ROOT}/results/anatomy/a2_cache/.srckey', 'rb').read()
        tax = json.load(open(f'{ROOT}/results/anatomy/a2_taxonomy.json'))['main']
        self.stored = {m['app']: dict(m, set=s) for s in ('step', 'ramp') for m in tax[s]['apps'].values()}

    def label(self, w):
        return f'2022-W{w:02d}'

    def fit(self, c):
        r = self.fits.get(c)
        return None if r is None else dict(r, step_week_label=self.label(r['step_week']))

    def windows(self, t):
        return ([w for w in range(t - W, t) if 16 <= w <= 52], [w for w in range(t, t + W) if 16 <= w <= 52])

    def counts(self, w):
        return self.cnt[w]

    def week(self, w, c, ctrl, rng, feat):
        m = np.load(f'{ROOT}/results/critics_repro/lab_labels/meta_full/WEEK-2022-{w:02d}.npz')
        z = np.load(f'{ROOT}/{A.STATIC}/WEEK-2022-{w:02d}.npz')
        lab, pred = m['label'], z['pred_labels']
        assert (z['true_labels'] == lab).all()
        out = dict(all_label=lab, all_pred=pred, all_asn=m['dst_asn'])
        sel = np.where(lab == c)[0]
        ja3 = m['tls_ja3']
        out['app'] = dict(label=lab[sel], pred=pred[sel], ja3=A.ja3_code(ja3[sel]), fphex=np.array([fp_hex(x, 'tls') for x in ja3[sel]], dtype='U8'),
                          asn=m['dst_asn'][sel], day=pd.to_datetime(m['day'][sel].astype(str)).strftime('%Y-%m-%d').to_numpy())
        out['fp_by_true'] = np.bincount(lab[(pred == c) & (lab != c)], minlength=len(self.classes))
        if not feat:
            return {'app': out['app'], 'fp_by_true': out['fp_by_true']}
        csel = []
        for k in ctrl:
            ix = np.where(lab == k)[0]
            csel.append(rng.choice(ix, min(len(ix), CTRL_PER_WEEK), replace=False) if len(ix) else ix)
        csel = np.concatenate(csel) if csel else np.zeros(0, int)
        rows = np.r_[sel, csel]
        ids = m['id'][rows]
        cols = ['ID', 'PPI_SIZES', 'PPI_DIRECTIONS', 'PPI_IPT', 'DURATION', 'BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV',
                'PPI_LEN', 'PPI_DURATION', 'PPI_ROUNDTRIPS', 'PHIST_SRC_SIZES', 'PHIST_DST_SIZES', 'PHIST_SRC_IPT', 'PHIST_DST_IPT',
                'FLOW_ENDREASON_IDLE', 'FLOW_ENDREASON_ACTIVE', 'FLOW_ENDREASON_END', 'FLOW_ENDREASON_OTHER', 'TLS_SNI']
        tbl = pq.read_table(f'{TLS_DS}/WEEK-2022-{w:02d}/test.parquet', columns=cols)
        # SNI of every sampled row (for the sibling / top-SNI tables)
        pid_all = tbl['ID'].to_numpy()
        sni_all = pd.Series(tbl['TLS_SNI'].to_numpy(zero_copy_only=False), index=pid_all)
        out['all_sni'] = sni_all.reindex(m['id']).astype(str).to_numpy()
        sub = tbl.filter(pa.array(np.isin(pid_all, ids)))
        del tbl
        sid = sub['ID'].to_numpy()
        order = np.argsort(sid)
        pos = np.searchsorted(sid[order], ids)
        assert (sid[order][pos] == ids).all(), 'ID join failed'
        r = order[pos]
        sz, dr, ipt = (A.padded(sub[k], 30)[r] for k in ('PPI_SIZES', 'PPI_DIRECTIONS', 'PPI_IPT'))
        fs8 = np.stack([sub[k].to_numpy().astype(np.float64) for k in Q.FS8], 1)[r]
        ph = np.concatenate([parse_hist(sub[k]) for k in ('PHIST_SRC_SIZES', 'PHIST_DST_SIZES', 'PHIST_SRC_IPT', 'PHIST_DST_IPT')], 1)[r]
        er = np.stack([sub[k].to_numpy().astype(np.float64) for k in cols[16:20]], 1)[r]
        X = np.concatenate([ipt, dr, sz, fs8, ph, er], 1).astype(np.float32)
        a2f = np.concatenate([sz * dr, np.log1p(ipt), np.stack([fs8[:, 4], np.log1p(fs8[:, 0]), np.log1p(fs8[:, 1]),
                                                                  fs8[:, 2], fs8[:, 3], fs8[:, 5], fs8[:, 7]], 1)], 1).astype(np.float32)
        n = len(sel)
        out['app'].update(X=X[:n], feat=a2f[:n], sni=out['all_sni'][sel],
                          src=A.src_codes(m['src_ip'][sel], self.key))
        out['ctrl'] = dict(label=lab[csel], X=X[n:])
        return out


class QUIC:
    name = 'quic'

    def __init__(self):
        r = json.load(open(f'{ROOT}/results/anatomy/b1_quic_anatomy.json'))
        self.classes, self.fwd = r['classes'], r['forward_weeks']
        self.fits_by_name = r['fits']
        self.fits = {self.classes.index(a): f for a, f in r['fits'].items()}
        pan = np.load(f'{ROOT}/results/anatomy/quic/panel_source_final.npz', allow_pickle=True)
        self.pw, self.C = list(pan['weeks']), pan['C']
        self.source = '2024-W41'
        self.weeks = [self.source] + self.fwd
        tax = json.load(open(f'{ROOT}/results/anatomy/b1_quic_taxonomy.json'))
        self.stored = {a: dict(m, set=s, **{'class': m.get('cls')}) for s in ('step', 'ramp') for a, m in tax[s]['apps'].items()}

    def label(self, w):
        return w

    def fit(self, c):
        return self.fits.get(c)

    def windows(self, t):
        k = self.fwd.index(t)
        return self.fwd[max(k - W, 0):k], self.fwd[k:k + W]

    def counts(self, w):
        return self.C[self.pw.index(w)]

    def week(self, w, c, ctrl, rng, feat):
        f = f'{QUIC_DS}/weeks/{w}/test.parquet'
        cols = ['ROWKEY', 'FP_EXT', 'DST_ASN', 'QUIC_SNI', 'QUIC_TLS_EXT_TYPE', 'TIME_FIRST']
        if feat:
            cols += ['PPI'] + Q.FS8 + Q.PHIST + ['FLOW_END_REASON']
        tbl = pq.read_table(f, columns=cols)
        rk = tbl['ROWKEY'].to_numpy()
        lab = pd.read_parquet(f'{QUIC_DS}/labels_v2_bare1/{w}.parquet')
        lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
        c2i = {a: i for i, a in enumerate(self.classes)}
        app = pd.Series(rk).map(lab).map(c2i).fillna(-1).astype(int).to_numpy()   # -1 = background (not in the panel)
        z = np.load(f'{QINF}/{w}.npz')
        assert (z['rowkey'] == rk).all()
        pred = z['pred'].astype(int)
        keep = app >= 0
        out = dict(all_label=app[keep], all_pred=pred[keep], all_asn=tbl['DST_ASN'].to_numpy()[keep],
                   all_sni=tbl['QUIC_SNI'].to_numpy(zero_copy_only=False)[keep].astype(str))
        sel = np.where(app == c)[0]
        fpx = tbl['FP_EXT'].to_numpy()
        psk = psk_flags(tbl['QUIC_TLS_EXT_TYPE'])
        out['app'] = dict(label=app[sel], pred=pred[sel], ja3=fpx[sel], fphex=np.array([fp_hex(x, 'quic') for x in fpx[sel]], dtype='U8'),
                          asn=tbl['DST_ASN'].to_numpy()[sel], psk=psk[sel], sni=tbl['QUIC_SNI'].to_numpy(zero_copy_only=False)[sel].astype(str),
                          day=pd.to_datetime(tbl['TIME_FIRST'].to_numpy()[sel]).strftime('%Y-%m-%d').to_numpy())
        out['fp_by_true'] = np.bincount(app[keep][(pred[keep] == c) & (app[keep] != c)], minlength=len(self.classes))
        if not feat:
            return {'app': out['app'], 'fp_by_true': out['fp_by_true']}
        csel = []
        for k in ctrl:
            ix = np.where(app == k)[0]
            csel.append(rng.choice(ix, min(len(ix), CTRL_PER_WEEK), replace=False) if len(ix) else ix)
        csel = np.concatenate(csel) if csel else np.zeros(0, int)
        rows = np.r_[sel, csel]
        sub = tbl.take(pa.array(rows))
        del tbl
        ppi = Q.ppi_array(sub['PPI'])
        fs8 = np.stack([sub[k].to_numpy().astype(np.float64) for k in Q.FS8], 1)
        ph = np.concatenate([Q._fixed_lists(sub[k], 8) for k in Q.PHIST], 1)
        er = sub['FLOW_END_REASON'].to_numpy()
        er4 = np.stack([er == 1, er == 2, er == 3, ~np.isin(er, [1, 2, 3])], 1).astype(np.float64)
        X = np.concatenate([ppi[:, 0], ppi[:, 1], ppi[:, 2], fs8, ph, er4], 1).astype(np.float32)
        a2f = np.concatenate([ppi[:, 2] * ppi[:, 1], np.log1p(ppi[:, 0]), np.log1p(np.clip(fs8, 0, None))], 1).astype(np.float32)
        n = len(sel)
        out['app'].update(X=X[:n], feat=a2f[:n], src=np.zeros(n, np.int64))
        out['ctrl'] = dict(label=app[csel], X=X[n:])
        return out


# ---------------------------------------------------------------- helpers
def prf(c3):
    tp, fp, fn = (float(x) for x in c3)
    return dict(F1=2 * tp / max(2 * tp + fp + fn, 1), R=tp / max(tp + fn, 1) if tp + fn else None,
                P=tp / max(tp + fp, 1) if tp + fp else None)


def cat(parts, k):
    return np.concatenate([p[k] for p in parts]) if parts else np.zeros(0)


def top_table(vals, ok, n=5, other=None):
    s = pd.DataFrame(dict(v=vals, ok=ok)).groupby('v')['ok'].agg(['size', 'mean']).sort_values('size', ascending=False)
    tot = s['size'].sum()
    return [dict(key=str(k), n=int(r['size']), share=float(r['size'] / tot), recall=float(r['mean'])) for k, r in s.head(n).iterrows()]


def smd(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    sd = np.sqrt((a.var(0) + b.var(0)) / 2)
    return np.where(sd > 0, (b.mean(0) - a.mean(0)) / np.where(sd > 0, sd, 1), 0.0)


def q(x, p):
    return float(np.quantile(x, p)) if len(x) else None


# ---------------------------------------------------------------- main analysis
def run(ds, app, t_override=None):
    c = ds.classes.index(app)
    fit = ds.fit(c)
    if t_override is not None:
        t = int(t_override) if ds.name == 'tls' else t_override
    else:
        assert fit is not None, f'{app}: no protocol fit (not eligible); pass --t'
        t = fit['step_week'] if ds.name == 'tls' else fit['step_week_label']
    pre_w, post_w = ds.windows(t)
    allw = ds.weeks
    rng = np.random.default_rng(0)
    # never-degraded control apps, split by dominant ASN later
    ctrl = [k for k, f in ds.fits.items() if f['drop'] <= 0.15 and k != c]
    wk = {}
    for w in allw:
        wk[w] = ds.week(w, c, ctrl, rng, feat=w in pre_w + post_w)
        print(w, len(wk[w]['app']['label']), flush=True)

    res = dict(dataset=ds.name, app=app, cls=c, t=ds.label(t), t_override=t_override is not None,
               pre_weeks=[ds.label(w) for w in pre_w], post_weeks=[ds.label(w) for w in post_w], source=ds.label(ds.source),
               script='scripts/anatomy/c1_case_evidence.py',
               note=('TLS: 10% inference sample of the test split (meta_full row order); F1/R/P from full-week counts of that sample'
                     if ds.name == 'tls' else 'QUIC: test split, rows of the 50 panel apps (background classes excluded, as b1_anatomy)'))
    # 1. weekly series + step
    weekly = []
    for w in allw:
        cc = ds.counts(w)
        r = prf(cc[:3, c])
        weekly.append(dict(week=ds.label(w), Ntrue=int(cc[3, c]), FP=int(cc[1, c]), **r))
    res['weekly'] = weekly
    if fit is not None:
        gated = bool(fit['step_wins'] and fit['step_pre'] - fit['step_post'] >= 0.10)
        res['step'] = dict(fit, degraded=bool(fit['drop'] > 0.15), gated_step=gated, paper_step=bool(gated and fit['drop'] > 0.15))
    else:
        res['step'] = dict(eligible=False, n_present_weeks=int(sum(x['Ntrue'] >= 30 for x in weekly[1:])))
    st = ds.stored.get(app)
    res['stored_taxonomy'] = None if st is None else {k: st.get(k) for k in ('set', 'class', 't', 'L_R', 'prec_share', 'contrib', 'shares',
                                                                            'U_matched_drop', 'U_auc', 'U_auc_null', 'handshake')}
    # 2. pooled windows
    Apre = {k: cat([wk[w]['app'] for w in pre_w], k) for k in wk[pre_w[-1]]['app']}
    Bpost = {k: cat([wk[w]['app'] for w in post_w], k) for k in wk[post_w[0]]['app']}
    okA, okB = Apre['pred'] == c, Bpost['pred'] == c
    pool = lambda ws: prf(sum(ds.counts(w)[:3, c] for w in ws))  # noqa: E731
    res['window'] = dict(n_pre=int(len(okA)), n_post=int(len(okB)), pre=pool(pre_w), post=pool(post_w),
                         recall_rows_pre=float(okA.mean()) if len(okA) else None, recall_rows_post=float(okB.mean()) if len(okB) else None)
    # 3. A2 recomputed (same functions as a2_jump_taxonomy / b1_taxonomy)
    cache = {w: {k: wk[w]['app'][k] for k in ('label', 'pred', 'ja3', 'asn', 'src', 'feat')} for w in pre_w + post_w}
    cnt = {w: ds.counts(w) for w in pre_w + post_w}
    m = A.app_metrics(cache, cnt, c, t, W, A.MAIN['rho'], A.MAIN, np.random.default_rng(0), {}, pre_w=pre_w, post_w=post_w)
    if ds.name == 'quic':
        m['U_srcpaired_drop'] = None          # no client addresses in QUICEXT-25
        m['U_srcpaired_post_cover'] = None
    m['class'] = A.classify(m, A.MAIN) if not m.get('insufficient') else 'insufficient'
    m.pop('pre_weeks', None), m.pop('post_weeks', None)
    m['t'] = ds.label(t)
    m['matches_stored_class'] = None if st is None else bool(st.get('class') == m['class'])
    res['a2'] = m
    eJ = A.emergent(Apre['ja3'], Bpost['ja3'], A.MAIN['rho'], A.MAIN['eps'])
    eA = A.emergent(Apre['asn'], Bpost['asn'], A.MAIN['rho'], A.MAIN['eps'])
    # 4. top keys pre vs post
    hexmap = dict(zip(Bpost['ja3'].tolist(), Bpost['fphex'].tolist()))
    emJhex = {hexmap[x] for x in eJ if x in hexmap}
    keys = {}
    for nm, k in (('fingerprint', 'fphex'), ('asn', 'asn'), ('sni', 'sni')):
        keys[nm] = dict(pre=top_table(Apre[k], okA), post=top_table(Bpost[k], okB))
    for row in keys['fingerprint']['post']:
        row['emergent'] = row['key'] in emJhex
    for row in keys['asn']['post']:
        row['emergent'] = int(row['key']) in eA
    keys['n_distinct_fingerprints'] = [int(len(set(Apre['ja3']))), int(len(set(Bpost['ja3'])))]
    keys['emergent_fingerprints'] = sorted(emJhex)
    keys['emergent_asns'] = sorted(int(x) for x in eA)
    res['keys'] = keys
    # weekly share + recall of the top-3 ASNs / fingerprints (top by pre + post window flows)
    ws = {}
    for nm, k in (('asn', 'asn'), ('fingerprint', 'fphex')):
        tops = pd.Series(np.r_[Apre[k], Bpost[k]]).value_counts().index[:3].tolist()
        ws[nm] = {}
        for v in tops:
            ser = []
            for w in allw:
                a = wk[w]['app']
                msk = a[k] == v
                ser.append(dict(week=ds.label(w), n=int(msk.sum()), share=float(msk.mean()) if len(msk) else None,
                                recall=float((a['pred'][msk] == c).mean()) if msk.any() else None))
            ws[nm][str(v)] = ser
    res['weekly_keys'] = ws
    # per top key: recall and the first six signed packet sizes (median), pre vs post
    bk = {}
    for nm, k in (('asn', 'asn'), ('fingerprint', 'fphex')):
        bk[nm] = {}
        for v in ws[nm]:
            vv = type(Apre[k][0])(v) if len(Apre[k]) else v
            d = {}
            for side, Z, ok in (('pre', Apre, okA), ('post', Bpost, okB)):
                msk = Z[k] == vv
                Xm = Z['X'][msk]
                d[side] = dict(n=int(msk.sum()), recall=float(ok[msk].mean()) if msk.any() else None,
                               median_signed_size_first6=[float(np.median(Xm[:, 60 + j] * Xm[:, 30 + j])) for j in range(6)] if msk.any() else None,
                               server_bytes_first10_median=float(np.median((Xm[:, 60:70] * (Xm[:, 30:40] < 0)).sum(1))) if msk.any() else None)
            bk[nm][str(v)] = d
    res['keys']['by_top_key'] = bk
    # 5. matched (fingerprint, ASN) pairs
    kA = pd.Series(list(zip(Apre['fphex'], Apre['asn'])))
    kB = pd.Series(list(zip(Bpost['fphex'], Bpost['asn'])))
    ca, cb = kA.value_counts(), kB.value_counts()
    common = [k for k in ca.index if ca[k] >= 20 and cb.get(k, 0) >= 20]
    pairs = []
    for k in common[:8]:
        pairs.append(dict(fingerprint=k[0], asn=int(k[1]), n_pre=int(ca[k]), n_post=int(cb[k]),
                          recall_pre=float(okA[(kA == k).to_numpy()].mean()), recall_post=float(okB[(kB == k).to_numpy()].mean())))
    res['pairs'] = dict(n_common=len(common), post_cover=float(kB.isin(common).mean()) if len(kB) else None, top=pairs)
    # 6. what moved in the flows
    XA, XB = Apre['X'], Bpost['X']
    s = smd(XA, XB)
    a2_, b2_ = wk[pre_w[-2]]['app']['X'] if len(pre_w) >= 2 else None, wk[pre_w[-1]]['app']['X']
    snull = smd(a2_, b2_) if a2_ is not None and len(a2_) >= 30 and len(b2_) >= 30 else np.zeros(len(FEAT))
    dom_asn = pd.Series(Apre['asn']).value_counts().index[0]
    # control apps: dominant ASN in the pre window (all rows)
    lab_pre = np.concatenate([wk[w]['all_label'] for w in pre_w])
    asn_pre = np.concatenate([wk[w]['all_asn'] for w in pre_w])
    sni_pre = np.concatenate([wk[w]['all_sni'] for w in pre_w])
    dfp = pd.DataFrame(dict(l=lab_pre, a=asn_pre, s=sni_pre))
    domA = dfp.groupby('l')['a'].agg(lambda x: x.value_counts().index[0])
    domA_share = dfp.groupby('l')['a'].agg(lambda x: x.value_counts(normalize=True).iloc[0])
    topS = dfp.groupby('l')['s'].agg(lambda x: x.value_counts().index[0])
    CA = {k: cat([wk[w]['ctrl'] for w in pre_w], k) for k in ('label', 'X')}
    CB = {k: cat([wk[w]['ctrl'] for w in post_w], k) for k in ('label', 'X')}
    ctrl_smd = {'same_asn': {}, 'other_asn': {}}
    for k in ctrl:
        ma, mb = CA['label'] == k, CB['label'] == k
        if ma.sum() < 100 or mb.sum() < 100:
            continue
        g = 'same_asn' if domA.get(k) == dom_asn else 'other_asn'
        ctrl_smd[g][k] = smd(CA['X'][ma], CB['X'][mb])
    top = np.argsort(-np.abs(s))[:10]
    rows = []
    for i in top:
        r = dict(feature=FEAT[i], pre_mean=float(XA[:, i].mean()), post_mean=float(XB[:, i].mean()), smd=float(s[i]), null_smd=float(snull[i]))
        for g, d in ctrl_smd.items():
            v = np.array([x[i] for x in d.values()])
            r[f'ctrl_{g}_n'] = int(len(v))
            r[f'ctrl_{g}_median_smd'] = float(np.median(v)) if len(v) else None
            r[f'ctrl_{g}_share_abs_ge'] = float((np.abs(v) >= abs(s[i])).mean()) if len(v) else None
        rows.append(r)
    sidx = [FEAT.index(f'size{k}') for k in range(1, 31)]
    didx = [FEAT.index(f'dir{k}') for k in range(1, 31)]
    iidx = [FEAT.index(f'ipt{k}') for k in range(1, 31)]
    signed = lambda X: X[:, sidx] * X[:, didx]  # noqa: E731
    srv10 = lambda X: (X[:, sidx[:10]] * (X[:, didx[:10]] < 0)).sum(1)  # noqa: E731
    cli10 = lambda X: (X[:, sidx[:10]] * (X[:, didx[:10]] > 0)).sum(1)  # noqa: E731
    med = {}
    for nm in STATS:
        i = FEAT.index(nm)
        med[nm] = dict(pre_median=q(XA[:, i], .5), post_median=q(XB[:, i], .5), pre_p90=q(XA[:, i], .9), post_p90=q(XB[:, i], .9))
    med['server_bytes_first10'] = dict(pre_median=q(srv10(XA), .5), post_median=q(srv10(XB), .5))
    med['client_bytes_first10'] = dict(pre_median=q(cli10(XA), .5), post_median=q(cli10(XB), .5))
    def kth(X, d, K=8):                       # median size of the k-th packet in direction d (1 client, -1 server), k = 1..K
        sz, dr = X[:, sidx], X[:, didx]
        out = []
        for k in range(K):
            v = [row_s[row_d == d][k] for row_s, row_d in zip(sz, dr) if (row_d == d).sum() > k]
            out.append(float(np.median(v)) if v else None)
        return out
    pos = {}
    for nm, X in (('pre', XA), ('post', XB)):
        sg = signed(X)
        pos[nm] = dict(median_signed_size=[float(np.median(sg[:, k][X[:, didx[k]] != 0])) if (X[:, didx[k]] != 0).any() else None for k in range(12)],
                       median_client_size=[float(np.median(X[:, sidx[k]][X[:, didx[k]] > 0])) if (X[:, didx[k]] > 0).any() else None for k in range(12)],
                       median_server_size=[float(np.median(X[:, sidx[k]][X[:, didx[k]] < 0])) if (X[:, didx[k]] < 0).any() else None for k in range(12)],
                       server_share=[float((X[:, didx[k]] < 0).mean()) for k in range(12)],
                       median_kth_client_size=kth(X, 1), median_kth_server_size=kth(X, -1),
                       median_ipt=[float(np.median(X[:, iidx[k]][X[:, didx[k]] != 0])) if (X[:, didx[k]] != 0).any() else None for k in range(12)])
    res['inputs'] = dict(n=[int(len(XA)), int(len(XB))], smd_top10=rows, null_max_abs_smd=float(np.abs(snull).max()),
                         null_weeks=[ds.label(w) for w in pre_w[-2:]], app_dominant_asn=int(dom_asn),
                         n_ctrl=dict(same_asn=len(ctrl_smd['same_asn']), other_asn=len(ctrl_smd['other_asn'])),
                         ctrl_apps={g: sorted(ds.classes[k] for k in d) for g, d in ctrl_smd.items()},
                         flow_stats=med, by_position_first12=pos)
    if ds.name == 'tls':                      # same source-IP codes in both windows (aggregate only)
        both = np.intersect1d(np.unique(Apre['src']), np.unique(Bpost['src']))
        pa_, pb_ = np.isin(Apre['src'], both), np.isin(Bpost['src'], both)
        res['inputs']['same_source'] = dict(n_sources=int(len(both)), n_pre=int(pa_.sum()), n_post=int(pb_.sum()),
                                            recall_pre=float(okA[pa_].mean()) if pa_.any() else None,
                                            recall_post=float(okB[pb_].mean()) if pb_.any() else None,
                                            **{f'{nm}_median': [q(XA[pa_][:, FEAT.index(nm)], .5), q(XB[pb_][:, FEAT.index(nm)], .5)]
                                               for nm in ('PACKETS', 'PACKETS_REV', 'BYTES', 'BYTES_REV', 'DURATION')})
    if ds.name == 'quic':
        hs = {}
        for nm, ma, mb in (('full', ~Apre['psk'], ~Bpost['psk']), ('resumed', Apre['psk'], Bpost['psk'])):
            hs[nm] = dict(share_pre=float(ma.mean()), share_post=float(mb.mean()), n_pre=int(ma.sum()), n_post=int(mb.sum()),
                          recall_pre=float(okA[ma].mean()) if ma.any() else None, recall_post=float(okB[mb].mean()) if mb.any() else None,
                          server_bytes_first10_median=[q(srv10(XA[ma]), .5), q(srv10(XB[mb]), .5)],
                          mean_server_pkts_first10=[float((XA[ma][:, didx[:10]] < 0).sum(1).mean()) if ma.any() else None,
                                                    float((XB[mb][:, didx[:10]] < 0).sum(1).mean()) if mb.any() else None])
            if ma.sum() >= 30 and mb.sum() >= 30:
                sf = smd(XA[ma], XB[mb])
                hs[nm]['smd_top5'] = [dict(feature=FEAT[i], smd=float(sf[i])) for i in np.argsort(-np.abs(sf))[:5]]
        res['handshake'] = hs
    # 7. where the lost flows go / who lands in the app
    lost = {}
    for nm, ws_ in (('pre', pre_w), ('post', post_w)):
        p = np.concatenate([wk[w]['app']['pred'] for w in ws_])
        miss = p[p != c]
        vc = pd.Series(miss).value_counts()
        lost[nm] = dict(n_app=int(len(p)), n_miss=int(len(miss)),
                        top=[dict(pred=ds.classes[int(k)], n=int(v), share_of_app=float(v / len(p))) for k, v in vc.head(6).items()])
    res['lost_to'] = lost
    col = {}
    for nm, ws_ in (('pre', pre_w), ('post', post_w)):
        L = np.concatenate([wk[w]['all_label'] for w in ws_])
        P = np.concatenate([wk[w]['all_pred'] for w in ws_])
        fp = L[(P == c) & (L != c)]
        vc = pd.Series(fp).value_counts()
        col[nm] = dict(n_fp=int(len(fp)), n_tp=int(((P == c) & (L == c)).sum()),
                       top=[dict(true=ds.classes[int(k)], n=int(v)) for k, v in vc.head(6).items()])
    col['weekly_top_post'] = {x['true']: [dict(week=ds.label(w), n=int(wk[w]['fp_by_true'][ds.classes.index(x['true'])])) for w in allw]
                              for x in col['post']['top'][:3]}
    res['collateral'] = col
    # 8. siblings: same dominant ASN (>= 50% of the pre-window flows) or same SNI domain
    app_dom = domain(topS.get(c))
    sib = []
    for k in range(len(ds.classes)):
        if k == c or k not in domA.index:
            continue
        same_asn = bool(domA[k] == dom_asn and domA_share[k] >= 0.5)
        same_dom = bool(domain(topS[k]) == app_dom and app_dom)
        if not (same_asn or same_dom):
            continue
        f = ds.fit(k)
        sib.append(dict(app=ds.classes[k], same_asn=same_asn, same_domain=same_dom, top_sni=str(topS[k]),
                        n_pre=int(sum(ds.counts(w)[3, k] for w in pre_w)), n_post=int(sum(ds.counts(w)[3, k] for w in post_w)),
                        F1_pre=pool_k(ds, k, pre_w), F1_post=pool_k(ds, k, post_w),
                        fit=None if f is None else dict(step_week=f['step_week_label'], drop=f['drop'], step_wins=f['step_wins'],
                                                        step_pre=f['step_pre'], step_post=f['step_post'])))
    sib.sort(key=lambda x: (not x['same_domain'], -x['n_pre']))
    for x in sib[:6]:                         # weekly series of the closest siblings
        k = ds.classes.index(x['app'])
        x['weekly'] = [dict(week=ds.label(w), Ntrue=int(ds.counts(w)[3, k]), F1=prf(ds.counts(w)[:3, k])['F1']) for w in allw]
    res['siblings'] = dict(app_dominant_asn=int(dom_asn), app_top_sni=str(topS.get(c)), app_domain=app_dom, n=len(sib), top=sib[:15])
    # 9. daily recall around t*
    days = np.concatenate([wk[w]['app']['day'] for w in [pre_w[-1], post_w[0]]])
    okd = np.concatenate([wk[w]['app']['pred'] == c for w in [pre_w[-1], post_w[0]]])
    res['daily'] = [dict(day=str(d), n=int((days == d).sum()), recall=float(okd[days == d].mean())) for d in sorted(set(days))]
    tag = f'{ds.name}_{app}' + (f'_t{ds.label(t)}' if t_override is not None else '')
    jdump(res, f'{OUTJ}/{tag}.json')
    figure(res, tag)
    print('wrote', f'{OUTJ}/{tag}.json', flush=True)


def pool_k(ds, k, ws):
    return prf(sum(ds.counts(w)[:3, k] for w in ws))['F1']


# ---------------------------------------------------------------- figure
BLUE, ORANGE, AQUA, YELLOW, GRAY, INK = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#8a8985', '#333333'


def figure(r, tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    wk = [x['week'] for x in r['weekly']]
    xi = np.arange(len(wk))
    cut = wk.index(r['t']) - 0.5 if r['t'] in wk else None
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})   # IMC '27: two-column width 7.0 in, no text below 9 pt
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), dpi=300, gridspec_kw=dict(width_ratios=[1.25, 1.0, 1.0]))

    def style(ax, weeks=True):
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.grid(axis='y', color='#e5e5e5', lw=0.6)
        ax.tick_params(labelsize=9)
        if weeks:
            tk = [0, len(wk) // 2, len(wk) - 1]
            one_year = len({w[:4] for w in wk}) == 1
            ax.set_xticks(tk)
            ax.set_xticklabels([wk[i][5:] if one_year else wk[i][2:] for i in tk], fontsize=9)
            if cut is not None:
                ax.axvline(cut, color=GRAY, lw=0.8, ls='--')
    ax = axs[0]
    ax.plot(xi, [x['F1'] if x['Ntrue'] >= 30 and x['F1'] is not None else np.nan for x in r['weekly']], color=BLUE, lw=1.6,
            marker='o', ms=2.5, label='F1')
    f = r.get('step')
    if f and f.get('step_week_label') in wk:
        cp = wk.index(f['step_week_label']) - 0.5
        ax.plot([0, cp, cp, len(wk) - 1], [f['step_pre'], f['step_pre'], f['step_post'], f['step_post']], color=INK, lw=1, ls='--',
                label='step fit')
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(f"{r['app']}: F1", fontsize=9, loc='left')
    ax.legend(fontsize=9, frameon=False, loc='best')
    style(ax)
    ax = axs[1]
    for (v, ser), col, ls in zip(list(r['weekly_keys']['asn'].items())[:2], (BLUE, ORANGE), ('-', '--')):
        ax.plot(xi, [np.nan if x['share'] is None else x['share'] for x in ser], color=col, ls=ls, lw=1.4, label=f'AS{v}')
    ax.set_ylim(-0.03, 1.05)
    ax.set_title('flows per server network', fontsize=9, loc='left')
    ax.legend(fontsize=9, frameon=False, loc='center left')
    style(ax)
    ax = axs[2]
    bp = r['inputs']['by_position_first12']
    pos = np.arange(1, len(bp['pre']['median_signed_size']) + 1)
    ax.axhline(0, color='#bbbbbb', lw=0.6)
    ax.step(pos, bp['pre']['median_signed_size'], where='mid', color=BLUE, lw=1.4, label='before')
    ax.step(pos, bp['post']['median_signed_size'], where='mid', color=ORANGE, lw=1.4, ls='--', label='after')
    ax.set_xticks([1, 4, 8, 12])
    ax.set_xlabel('packet position', fontsize=9)
    ax.set_ylabel('bytes (+ client, − server)', fontsize=9)
    ax.set_title('median packet size', fontsize=9, loc='left')
    ax.legend(fontsize=9, frameon=False, loc='best')
    style(ax, weeks=False)
    os.makedirs(OUTF, exist_ok=True)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(f'{OUTF}/{tag}.png')
    flatten_png(f'{OUTF}/{tag}.png')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['tls', 'quic'])
    ap.add_argument('--app', help='one app, or several comma-separated')
    ap.add_argument('--fig_only', action='store_true', help='redraw every figure from the existing JSON files')
    ap.add_argument('--t', default=None, help='override the changepoint (TLS week number, QUIC label like 2024-W51)')
    a = ap.parse_args()
    if a.fig_only:
        import glob
        for f in sorted(glob.glob(f'{OUTJ}/*.json')):
            figure(json.load(open(f)), os.path.basename(f)[:-5])
        sys.exit(0)
    D = TLS() if a.dataset == 'tls' else QUIC()
    for app in a.app.split(','):
        run(D, app, a.t)
