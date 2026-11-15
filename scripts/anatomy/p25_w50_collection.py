#!/usr/bin/env python
"""P25 (night N27): is the CESNET-TLS-Year22 week-50 event (after the 12-13 Dec 2022 outage) a collection change, and does it
explain the seven week-50 step apps of the paper rule (p23 / N22)?

Windows (ISO weeks, as the A2 taxonomy): pre = W47-W49, post = W50-W52 (12-13 and 29-31 Dec are missing in the dataset);
placebo boundary = W44-W46 -> W47-W49 (same tests one boundary earlier). Volume ratios use matched weekdays:
14-18 Dec / 7-11 Dec (Wed-Sun), control 7-11 Dec / 30 Nov-4 Dec.
A. All flows (daily parquet files, train + test), per app: daily flows and IPv6 share; volume per destination ASN; share of
   post flows on keys already seen pre (DST_ASN, TLS_SNI, TLS_JA3, (ASN, SNI), client source IP); same for the placebo.
B. Model rows (static week-16 model on the 10% test sample, meta_full, = every CESNET-TLS-Year22 case number), per app:
   weekly TP / FN / FP, recall, precision, F1; volume-only counterfactual for the post window (pre recall and pre FP rate per
   other-app row, post app volume); recall and subset F1 on paths that stayed (DST_ASN, SNI with app flows in both windows of
   the all-flow data) vs paths that vanished; recall and model-input shift (standardized mean differences, SMD) on unchanged
   cells (same ASN, SNI, JA3, IPv4) with the placebo SMD as reference; IPv4-only F1; top FP source apps.
C. Model rows by histogram class (A9's per-flow link proxy): weekly recall per class for the seven apps, and for eset-edtd
   (the main source of opera-autoupdate's false positives) the share predicted as opera-autoupdate per class.
Aggregates only (source IPs are counted in memory, never stored).
Output: results/anatomy/paper/p25_w50_collection.json
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, jdump  # noqa: E402
from a2_jump_taxonomy import STATIC, META, padded  # noqa: E402

TLS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
OUT = f'{ROOT}/results/anatomy/paper/p25_w50_collection.json'
APPS = ['accuweather', 'facebook-graph', 'github', 'instagram', 'opera-autoupdate', 'seznam-search', 'whatsapp']
WEEKS = range(44, 53)
WIN = dict(pla_pre=(44, 45, 46), pre=(47, 48, 49), post=(50, 51, 52))
D0 = date(2022, 10, 31)                       # Monday of W44
DAYS = [D0 + timedelta(i) for i in range(61)]   # to 30 Dec
VOL = dict(ctl=[date(2022, 11, 30) + timedelta(i) for i in range(5)], pre=[date(2022, 12, 7) + timedelta(i) for i in range(5)],
           post=[date(2022, 12, 14) + timedelta(i) for i in range(5)])
EXTRA = ['eset-edtd']                          # source of opera-autoupdate's false positives (part C)
KEYS = ('asn', 'sni', 'ja3', 'path', 'client')
FEATS = ['log_bytes', 'log_bytes_rev', 'log_pkts', 'log_pkts_rev', 'log_dur', 'ppi_len', 'roundtrips', 'log_ppi_dur',
         'end_idle', 'end_active', 'end_end', 'end_other', 'hist_exact', 's1', 's2', 's3', 's4', 's5']


def wk(d):
    return d.isocalendar()[1]


def all_flows():
    """Per app: per-day n / IPv6 counts and per-window key counters."""
    n = {a: defaultdict(int) for a in APPS}
    v6 = {a: defaultdict(int) for a in APPS}
    cnt = {a: {w: {k: Counter() for k in KEYS} for w in WIN} for a in APPS}
    asn_day = {a: defaultdict(Counter) for a in APPS}
    cols = ['APP', 'DST_IP', 'DST_ASN', 'TLS_SNI', 'TLS_JA3', 'SRC_IP']
    for d in DAYS:
        f = glob.glob(f'{TLS}/WEEK-2022-*/{d}/flows-{d:%Y%m%d}.parquet')
        if not f:
            print('missing', d, flush=True)
            continue
        t = pq.read_table(f[0], columns=cols)
        t = t.filter(pc.is_in(t['APP'], value_set=pa.array(APPS)))
        win = next((w for w, ws in WIN.items() if wk(d) in ws), None)
        cols_ = {c: t[c].to_pylist() for c in cols}
        for app, ip, asn, sni, ja3, src in zip(*(cols_[c] for c in cols)):
            n[app][str(d)] += 1
            v6[app][str(d)] += ':' in ip
            asn_day[app][str(d)][asn] += 1
            if win:
                c = cnt[app][win]
                c['asn'][asn] += 1
                c['sni'][sni] += 1
                c['ja3'][ja3] += 1
                c['path'][(asn, sni)] += 1
                c['client'][hash(src)] += 1
        print(d, t.num_rows, flush=True)
    return n, v6, cnt, asn_day


def seen_share(cur, prev):
    tot = sum(cur.values())
    return None if tot == 0 else sum(v for k, v in cur.items() if k in prev) / tot


def part_a(n, v6, cnt, asn_day):
    res = {}
    for a in APPS:
        vs = {k: sum(n[a][str(d)] for d in ds) for k, ds in VOL.items()}
        top = Counter()
        for d in VOL['pre']:
            top.update(asn_day[a][str(d)])
        tot = sum(top.values())
        asn_rows = {}
        for asn, c in top.most_common(5):
            post = sum(asn_day[a][str(d)][asn] for d in VOL['post'])
            asn_rows[str(asn)] = dict(pre_share=c / tot, ratio_post_pre=post / c)
        res[a] = dict(
            daily={str(d): dict(n=n[a][str(d)], v6_share=(v6[a][str(d)] / n[a][str(d)]) if n[a][str(d)] else None) for d in DAYS},
            volume=dict(flows_7_11dec=vs['pre'], flows_14_18dec=vs['post'], ratio=vs['post'] / max(vs['pre'], 1),
                        control_ratio_7_11_over_30nov_4dec=vs['pre'] / max(vs['ctl'], 1), exposure=1 - vs['post'] / max(vs['pre'], 1)),
            top_asn_7_11dec=asn_rows,
            post_on_seen=dict(step={k: seen_share(cnt[a]['post'][k], cnt[a]['pre'][k]) for k in KEYS},
                              placebo={k: seen_share(cnt[a]['pre'][k], cnt[a]['pla_pre'][k]) for k in KEYS}),
            n_window={w: sum(cnt[a][w]['asn'].values()) for w in WIN})
    return res


def exact_hist(ph_src, ph_dst, ppi_len):
    """Histogram total == PPI_LEN (PPI_LEN < 30 flows; NaN otherwise), the per-flow link proxy of A9."""
    tot = np.zeros(len(ppi_len))
    for col in (ph_src, ph_dst):
        a = pc.split_pattern(pc.utf8_trim(col, characters='[] '), pattern=',')
        v = pc.cast(pc.utf8_trim_whitespace(pc.list_flatten(a)), 'int64').to_numpy()
        tot += np.bincount(pc.list_parent_indices(a).to_numpy(), weights=v.astype(float), minlength=len(ppi_len))
    return np.where(ppi_len < 30, (tot == ppi_len).astype(float), np.nan)


def model_rows():
    """Per week: rows whose true or predicted label is one of APPS, with path keys and model-input summaries."""
    lm = json.load(open(f'{TLS}/label_mapping.json'))
    ids = np.array([lm[a] for a in APPS])
    out = {}
    cols = ['ID', 'TLS_SNI', 'DST_IP', 'BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'DURATION', 'PPI_LEN', 'PPI_ROUNDTRIPS',
            'PPI_DURATION', 'FLOW_ENDREASON_IDLE', 'FLOW_ENDREASON_ACTIVE', 'FLOW_ENDREASON_END', 'FLOW_ENDREASON_OTHER',
            'PHIST_SRC_SIZES', 'PHIST_DST_SIZES', 'PPI_SIZES', 'PPI_DIRECTIONS']
    for w in WEEKS:
        m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
        z = np.load(f'{ROOT}/{STATIC}/WEEK-2022-{w:02d}.npz')
        lab, pred = m['label'], z['pred_labels']
        assert (z['true_labels'] == lab).all()
        sel = np.where(np.isin(lab, ids) | np.isin(pred, ids) | np.isin(lab, [lm[a] for a in EXTRA]))[0]
        tbl = pq.read_table(f'{TLS}/WEEK-2022-{w:02d}/test.parquet', columns=cols)
        pid = tbl['ID'].to_numpy()
        sub = tbl.filter(pa.array(np.isin(pid, m['id'][sel])))
        del tbl
        sid = sub['ID'].to_numpy()
        order = np.argsort(sid)
        pos = np.searchsorted(sid[order], m['id'][sel])
        assert (sid[order][pos] == m['id'][sel]).all(), 'ID join failed'
        r = order[pos]
        g = lambda c: sub[c].to_numpy(zero_copy_only=False)[r]  # noqa: E731
        sz, dr = padded(sub['PPI_SIZES'], 5)[r], padded(sub['PPI_DIRECTIONS'], 5)[r]
        pl = g('PPI_LEN')
        F = np.column_stack([np.log1p(g('BYTES')), np.log1p(g('BYTES_REV')), np.log1p(g('PACKETS')), np.log1p(g('PACKETS_REV')),
                             np.log1p(g('DURATION')), pl, g('PPI_ROUNDTRIPS'), np.log1p(g('PPI_DURATION')),
                             *(g(f'FLOW_ENDREASON_{k}').astype(float) for k in ('IDLE', 'ACTIVE', 'END', 'OTHER')),
                             exact_hist(sub['PHIST_SRC_SIZES'], sub['PHIST_DST_SIZES'], sub['PPI_LEN'].to_numpy())[r],
                             sz * dr])
        out[w] = dict(label=lab[sel], pred=pred[sel], asn=m['dst_asn'][sel], ja3=m['tls_ja3'][sel],
                      sni=np.array(g('TLS_SNI'), dtype=object), v6=np.array([':' in s for s in g('DST_IP')]), F=F,
                      n_rows=len(lab), n_true={c: int((lab == c).sum()) for c in ids})
        print('week', w, len(sel), flush=True)
    return out, {a: lm[a] for a in APPS}, {v: k for k, v in lm.items()}


def prf(tp, fn, fp):
    R = tp / (tp + fn) if tp + fn else None
    P = tp / (tp + fp) if tp + fp else None
    return dict(n_true=int(tp + fn), tp=int(tp), fn=int(fn), fp=int(fp), recall=R, precision=P,
                F1=(2 * tp / (2 * tp + fn + fp)) if tp + fn + fp else None)


def smd(a, b):
    out = {}
    for j, f in enumerate(FEATS):
        x, y = a[:, j], b[:, j]
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        if len(x) < 20 or len(y) < 20:
            continue
        s = np.sqrt((x.var() + y.var()) / 2)
        out[f] = float((y.mean() - x.mean()) / s) if s > 0 else 0.0
    v = np.abs(list(out.values())) if out else np.array([np.nan])
    return dict(median_abs=float(np.median(v)), max_abs=float(v.max()), n_abs_gt_0_2=int((v > 0.2).sum()), per_feature=out)


def part_b(rows, cid, names, cnt):
    res = {}
    for a in APPS:
        c = cid[a]
        rec = dict(weekly={}, windows={})
        for w in WEEKS:
            d = rows[w]
            t, p = d['label'] == c, d['pred'] == c
            rec['weekly'][f'2022-W{w:02d}'] = prf((t & p).sum(), (t & ~p).sum(), (~t & p).sum())
        cat = {k: {f: np.concatenate([rows[w][f] for w in ws]) for f in ('label', 'pred', 'asn', 'ja3', 'sni', 'v6', 'F')}
               for k, ws in WIN.items()}
        nrows = {k: sum(rows[w]['n_rows'] for w in ws) for k, ws in WIN.items()}

        def cell(k, m=None):
            d = cat[k]
            m = np.ones(len(d['label']), bool) if m is None else m
            t, p = (d['label'] == c) & m, (d['pred'] == c) & m
            return prf((t & p).sum(), (t & ~p).sum(), (~t & p).sum())
        for k in WIN:
            rec['windows'][k] = cell(k)
            rec['windows'][k]['n_other_rows'] = nrows[k] - rec['windows'][k]['n_true']
            rec['windows'][k]['ipv4_only'] = cell(k, ~cat[k]['v6'])
            fp = (cat[k]['label'] != c) & (cat[k]['pred'] == c)
            src = Counter(names[int(x)] for x in cat[k]['label'][fp])
            rec['windows'][k]['top_fp_sources'] = {s: v for s, v in src.most_common(4)}
            app = cat[k]['label'] == c
            rec['windows'][k]['top_asn_share_true'] = {str(s): v / max(app.sum(), 1) for s, v in Counter(cat[k]['asn'][app].tolist()).most_common(3)}
        # volume-only counterfactual for the post window (and the placebo's later window)
        for k0, k1, tag in (('pre', 'post', 'step'), ('pla_pre', 'pre', 'placebo')):
            a0, a1 = rec['windows'][k0], rec['windows'][k1]
            R0, fpr0 = a0['recall'], a0['fp'] / a0['n_other_rows']
            tp, fn, fp = R0 * a1['n_true'], (1 - R0) * a1['n_true'], fpr0 * a1['n_other_rows']
            f_cf = 2 * tp / (2 * tp + fn + fp)
            f_r = 2 * a1['recall'] * a1['n_true'] / (2 * a1['recall'] * a1['n_true'] + (1 - a1['recall']) * a1['n_true'] + fp)
            drop = a0['F1'] - a1['F1']
            rec[f'counterfactual_{tag}'] = dict(
                F1_before=a0['F1'], F1_after=a1['F1'], F1_volume_only=f_cf, F1_volume_and_recall=f_r,
                volume_ratio=a1['n_true'] / a0['n_true'], fp_per_other_row_ratio=(a1['fp'] / a1['n_other_rows']) / fpr0 if fpr0 else None,
                share_of_F1_drop_from_volume=((a0['F1'] - f_cf) / drop) if abs(drop) > 1e-9 else None)
        # paths that stayed vs vanished (all-flow presence of the app on (ASN, SNI) in both windows)
        for k0, k1, tag in (('pre', 'post', 'step'), ('pla_pre', 'pre', 'placebo')):
            stay = set(cnt[a][k0]['path']) & set(cnt[a][k1]['path'])
            out = {}
            for k in (k0, k1):
                d = cat[k]
                on = np.array([(x, s) in stay for x, s in zip(d['asn'].tolist(), d['sni'].tolist())])
                out[k] = dict(stayed=cell(k, on), not_stayed=cell(k, ~on), stayed_ipv4=cell(k, on & ~d['v6']),
                              share_true_on_stayed=float(on[d['label'] == c].mean()) if (d['label'] == c).any() else None)
            # unchanged cells: same ASN, SNI, JA3, IPv4 with app rows in both windows of the model rows
            key = {k: [(x, s, j) for x, s, j in zip(cat[k]['asn'].tolist(), cat[k]['sni'].tolist(), cat[k]['ja3'].tolist())]
                   for k in (k0, k1)}
            app = {k: (cat[k]['label'] == c) & ~cat[k]['v6'] for k in (k0, k1)}
            both = {kk for kk, m in zip(key[k0], app[k0]) if m} & {kk for kk, m in zip(key[k1], app[k1]) if m}
            ins = {k: app[k] & np.array([kk in both for kk in key[k]]) for k in (k0, k1)}
            out['unchanged_cells'] = dict(
                n_cells=len(both), **{f'{k}_recall': cell(k, ins[k])['recall']
                                      for k in (k0, k1)},
                **{f'{k}_n': int(ins[k].sum()) for k in (k0, k1)},
                input_smd=smd(cat[k0]['F'][ins[k0]], cat[k1]['F'][ins[k1]]))
            rec[f'paths_{tag}'] = out
        res[a] = rec
        print(a, json.dumps({k: (round(v['F1'] or 0, 3), v['n_true']) for k, v in rec['windows'].items()}),
              'cf', round(rec['counterfactual_step']['F1_volume_only'], 3), flush=True)
    return res


def part_c(rows, lm):
    """Per app and week: rows by histogram class (PPI_LEN = 30 / histogram total == PPI_LEN 'exact' / 'nonexact'), the
    model's recall in each class, and for eset-edtd the share predicted as opera-autoupdate (A9's per-flow link proxy)."""
    res = {}
    op = lm['opera-autoupdate']
    for a in APPS + EXTRA:
        c = lm[a]
        res[a] = {}
        for w in WEEKS:
            d = rows[w]
            t = d['label'] == c
            pl, ex = d['F'][t, 5], d['F'][t, 12]
            cls = np.where(pl == 30, 'full30', np.where(ex == 1, 'exact', 'nonexact'))
            hit, as_op = d['pred'][t] == c, d['pred'][t] == op
            res[a][f'2022-W{w:02d}'] = {k: dict(n=int((cls == k).sum()), share=float((cls == k).mean()) if t.any() else None,
                                                recall=float(hit[cls == k].mean()) if (cls == k).any() else None,
                                                pred_as_opera_autoupdate=float(as_op[cls == k].mean()) if (cls == k).any() else None)
                                        for k in ('exact', 'nonexact', 'full30')}
    return res


def main():
    n, v6, cnt, asn_day = all_flows()
    res = dict(apps=APPS, windows={k: [f'2022-W{w}' for w in v] for k, v in WIN.items()},
               volume_days={k: [str(d) for d in v] for k, v in VOL.items()})
    res['all_flows'] = part_a(n, v6, cnt, asn_day)
    rows, cid, names = model_rows()
    res['model'] = part_b(rows, cid, names, cnt)
    res['hist_class'] = part_c(rows, json.load(open(f'{TLS}/label_mapping.json')))
    jdump(res, OUT)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
