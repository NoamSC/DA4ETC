#!/usr/bin/env python
"""IMC27 (A3c): what in the model's INPUT changed for Google's full handshakes in 2025-W08 that the static QUIC model
(quic_data.SRC_RUN = source_final, fit on 2024-W41) had not seen in training, and which change makes it misclassify.

Populations (the 18 Google W08 jumper apps of p13, flows to AS15169; full handshake = no pre_shared_key extension 41):
  TRAIN  = 2024-W41 train split, the rows the model was FIT on (labelled rows minus the seeded 10% validation rows, exactly as
           b1_train_source / b11_source_val; checked against split.json n_fit),
  W41t   = 2024-W41 test split, PRE = 2025-W06 + W07 test (last pre-step weeks), POST = 2025-W08 + W09 test,
  CTRL   = 2025-W02 / W03 test (a non-step week pair). Controls: the same apps' resumed handshakes; Cloudflare (AS13335) full.
Stages:
  extract (CPU): per population, the model inputs (PPI 3x30, 44 flow stats) + SNI, FP_EXT, labels, cached in
    results/anatomy/p18_cache/<pop>.npz (TRAIN also keeps a class-capped sample of every class, flag in_samp; not used below).
  analyze (GPU): source_final predictions on every cached row (checked against infer_source_final for test rows), then
    1. descriptive, per period: recall, the server flight read from the server-only sequence (count of full-size datagrams,
       size of the last, partial datagram, flight length), mean leading >= 1,000 B datagrams (p13's count), client datagram size;
    2. novelty vs TRAIN: share of flows whose count / last-datagram size / both (per datagram size, 25-B bins) occurs >= 1, 20,
       100 times among TRAIN flows of the SAME app, of other apps only, or never; recall per group; whether misclassified
       flows go to the app that owned that value in TRAIN (vs chance); where each app's POST errors go;
    3. interventions (same model, same rows): give each recipient flow ONE part of a matched donor's input (same app + SNI +
       FP_EXT, else app + SNI, else app): flow stats, IPT, sizes, directions, size+direction of packets 1-10, the whole server
       flight (donor packets up to its last flight datagram), the packets after the flight, the count of full datagrams only,
       the last-datagram size only, both; plus a donor-free last-size shift by the model-free flight change. Pairs: POST <- TRAIN
       / PRE (forward), TRAIN / PRE <- POST (reverse), POST <- POST (swap-artifact baseline), PRE <- TRAIN, W03 <- W02 (no step);
       share restored = (recall_swap - recall_none) / (recall_all_inputs - recall_none);
    controls: the same interventions on the same apps' resumed handshakes and on Cloudflare full handshakes.
  figure: redraw fig_google_input.png from the JSON.
Output: results/anatomy/paper/p18_google_input.json (+ figs/anatomy/paper/fig_google_input.png).
Run: sbatch -J p18x scripts/anatomy/slurm/anat_cpu.slurm scripts/anatomy/p18_google_input.py --stage extract
     sbatch -J p18 scripts/anatomy/slurm/anat_gpu.slurm scripts/anatomy/p18_google_input.py --stage analyze
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
import quic_data as Q  # noqa: E402
from anat_common import ROOT, jdump  # noqa: E402

DS = '/home/anatbr/dataset/CESNET-QUICEXT-25'
WD = f'{DS}/weeks'
CACHE = f'{ROOT}/results/anatomy/p18_cache'
OUTJ = f'{ROOT}/results/anatomy/paper/p18_google_input.json'
OUTF = f'{ROOT}/figs/anatomy/paper/fig_google_input.png'
RUN = Q.SRC_RUN
GOOGLE, CLOUDFLARE = 15169, 13335
POPS = {'TRAIN': ('2024-W41', 'train'), 'W41t': ('2024-W41', 'test'), 'W02': ('2025-W02', 'test'), 'W03': ('2025-W03', 'test'),
        'W06': ('2025-W06', 'test'), 'W07': ('2025-W07', 'test'), 'W08': ('2025-W08', 'test'), 'W09': ('2025-W09', 'test')}
PER_CLASS = 4000   # TRAIN sample per class for the absorbing-classes check


def jumpers():
    return json.load(open(f'{ROOT}/results/anatomy/paper/p13_google_weekly.json'))['jumper_apps']


def classes():
    return json.load(open(f'{ROOT}/results/anatomy/quic/{RUN}/classes.json'))['classes']


def extract(pop):
    week, split = POPS[pop]
    op = f'{CACHE}/{pop}.npz'
    if os.path.exists(op):
        print(pop, 'cached', flush=True)
        return
    f = f'{WD}/{week}/{split}.parquet'
    d = Q.load_split(f, meta=True)
    ext = pq.read_table(f, columns=['QUIC_TLS_EXT_TYPE'])['QUIC_TLS_EXT_TYPE'].to_pylist()
    psk = np.array([41 in (v or []) for v in ext])
    lab = pd.read_parquet(f'{DS}/labels_v2_bare1/{week}.parquet')
    lab = lab[lab.SPLIT == split].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    app = pd.Series(d['ROWKEY']).map(lab).to_numpy().astype(object)
    cl = classes()
    labelled = pd.Series(app).isin(cl).to_numpy()
    fit = np.ones(len(app), bool)
    if split == 'train':   # the rows the model was fit on: labelled rows minus the seeded validation rows (b1_train_source)
        sp = json.load(open(f'{ROOT}/results/anatomy/quic/{RUN}/split.json'))
        rows = np.where(labelled)[0]
        rs = np.random.RandomState(sp['seed'])
        is_val = np.zeros(len(rows), bool)
        is_val[rs.choice(len(rows), max(1, int(sp['val_frac'] * len(rows))), replace=False)] = True
        assert int((~is_val).sum()) == sp['n_fit'], ((~is_val).sum(), sp['n_fit'])
        fit[:] = False
        fit[rows[~is_val]] = True
    asn = d['DST_ASN']
    jm = pd.Series(app).isin(jumpers()).to_numpy()
    keep = labelled & fit & ((jm & (asn == GOOGLE)) | ((asn == CLOUDFLARE) & ~psk))
    samp = np.zeros(len(app), bool)
    if split == 'train':   # class-capped sample of every class (absorbing-classes check)
        rng = np.random.RandomState(1)
        for c in cl:
            idx = np.where(labelled & fit & (app == c))[0]
            samp[rng.choice(idx, min(PER_CLASS, len(idx)), replace=False)] = True
    sel = keep | samp
    out = dict(ppi=d['ppi'][sel], fs=d['fs'][sel], app=app[sel].astype(str), psk=psk[sel], asn=asn[sel].astype(np.int64),
               sni=pd.Series(d['QUIC_SNI'][sel]).astype(str).to_numpy(), fp=pd.Series(d['FP_EXT'][sel]).astype(str).to_numpy(),
               fpc=pd.Series(d['FP_CLIENT'][sel]).astype(str).to_numpy(), rowkey=d['ROWKEY'][sel].astype(np.int64),
               t=pd.to_datetime(d['TIME_FIRST'][sel]).astype('int64').to_numpy(), in_main=keep[sel], in_samp=samp[sel])
    os.makedirs(CACHE, exist_ok=True)
    np.savez(op, **out)
    print(pop, 'rows', len(app), 'kept', int(sel.sum()), 'main', int(keep.sum()), flush=True)


# ---------------------------------------------------------------- analyze
FIT_PERIODS = {'TRAIN': ['TRAIN'], 'W41t': ['W41t'], 'W02': ['W02'], 'W03': ['W03'], 'PRE': ['W06', 'W07'], 'POST': ['W08', 'W09']}
GROUPS = {'gfull': 'Google full handshakes (18 jumper apps, AS15169, no PSK)',
          'gres': 'Google resumed handshakes (same apps, PSK)', 'cf': 'Cloudflare (AS13335) full handshakes, all apps'}
NREC = 30000        # recipients per intervention (uniform random flows)
THR = (1, 20, 100)  # "seen in training" = at least THR TRAIN flows with the same key (20 = main; 1 / 100 = robustness)


class Model:
    def __init__(self):
        import torch
        from models.transformer_cesnet import make_backbone
        rd = f'{ROOT}/results/anatomy/quic/{RUN}'
        self.torch = torch
        self.cl = classes()
        self.st = dict(np.load(f'{rd}/norm_stats.npz', allow_pickle=True))
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.m = make_backbone(num_classes=len(self.cl), flowstats_input_size=44, ppi_input_channels=3, lambda_rgl=0.0,
                               lambda_grl_gamma=0.0).to(self.dev)
        self.m.load_state_dict(torch.load(f'{rd}/weights/best_model.pth', map_location=self.dev, weights_only=False)['model_state_dict'])
        self.m.eval()

    def __call__(self, ppi, fs):
        out = []
        with self.torch.no_grad():
            for s in range(0, len(fs), 16384):
                p, f = Q.normalize(ppi[s:s + 16384], fs[s:s + 16384], self.st)
                o = self.m((self.torch.from_numpy(p).to(self.dev), self.torch.from_numpy(f).to(self.dev)))['class_preds']
                out.append(o.argmax(1).cpu().numpy())
        return np.concatenate(out)


def flight(ppi):
    """Server handshake flight read from the server-only packet sequence (client packets ignored): mx = first server datagram
    size (the connection's full datagram size), nfull = leading server datagrams of that size (+-2 B), tail = the next server
    datagram (the partial last datagram of the flight), tpos = its position in the 30-packet input; ok = mx >= 1000 B and the
    tail lies within the 30 packets."""
    D, S = ppi[:, 1], ppi[:, 2]
    srv = D < 0
    order = np.argsort(~srv, axis=1, kind='stable')
    sseq = np.take_along_axis(np.where(srv, S, 0.0), order, 1)
    mx = sseq[:, 0]
    full = np.abs(sseq - mx[:, None]) <= 2
    nfull = np.where(full.all(1), 30, np.argmin(full, axis=1))
    ok = (nfull < srv.sum(1)) & (mx >= 1000)
    k = np.minimum(nfull, 29)[:, None]
    tail = np.take_along_axis(sseq, k, 1)[:, 0]
    tpos = np.take_along_axis(order, k, 1)[:, 0]
    big = sseq >= 1000   # p13's count (leading server datagrams >= 1,000 B), for continuity with NUMBERS A3
    lead1000 = np.where(big.all(1), 30, np.argmin(big, axis=1))
    return dict(ok=ok, mx=mx.astype(int), nfull=nfull, tail=tail.astype(int), tpos=tpos, H=(mx * nfull + tail).astype(int),
                lead1000=lead1000, has_end=lead1000 < srv.sum(1))


def load_group(pops, grp):
    parts = []
    for p in pops:
        z = np.load(f'{CACHE}/{p}.npz', allow_pickle=True)   # sni / fp are object arrays of str
        m = z['in_main'] & np.isin(z['app'], jumpers()) & (z['asn'] == GOOGLE) if grp != 'cf' else z['in_main'] & (z['asn'] == CLOUDFLARE)
        m &= (~z['psk'] if grp in ('gfull', 'cf') else z['psk'])
        d = {k: z[k][m] for k in ('ppi', 'fs', 'rowkey', 't')}
        d.update({k: z[k][m].astype(str) for k in ('app', 'sni', 'fp')})
        d['pop'] = np.full(int(m.sum()), p)
        parts.append(d)
    d = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    d.update(flight(d['ppi']))
    return d


def sub(d, i):
    return {k: v[i] for k, v in d.items()}


def match(rec, don, rng):
    """one donor per recipient: same app + SNI + client fingerprint (FP_EXT), else app + SNI, else app; donors and recipients
    must both have a readable flight (ok)."""
    n = len(rec['app'])
    out, lev = np.full(n, -1), np.zeros(n, int)
    dok = np.where(don['ok'])[0]
    for L, keys in enumerate((('app', 'sni', 'fp'), ('app', 'sni'), ('app',))):
        dk = pd.Series(['|'.join(t) for t in zip(*[don[k][dok] for k in keys])])
        groups = {k: dok[v.values] for k, v in pd.Series(np.arange(len(dk))).groupby(dk.values)}
        rk = ['|'.join(t) for t in zip(*[rec[k] for k in keys])]
        for j in np.where((out < 0) & rec['ok'])[0]:
            g = groups.get(rk[j])
            if g is not None:
                out[j], lev[j] = g[rng.randint(len(g))], L + 1
    return out, lev


def _seq(ppi):
    return [r[:, r[1] != 0] for r in ppi]


def _pad(rows):
    out = np.zeros((len(rows), 3, 30), np.float32)
    for i, r in enumerate(rows):
        r = r[:, :30]
        out[i, :, :r.shape[1]] = r
    return out


def splice(rec, don, j, mode):
    """FLIGHT: the donor's packets up to and including its flight tail, then the recipient's packets after its tail;
    AFTER: the recipient's packets up to its tail, then the donor's packets after the donor's tail (IPT, direction and size
    travel with each packet)."""
    rs, ds, rt, dt = _seq(rec['ppi']), _seq(don['ppi'][j]), rec['tpos'], don['tpos'][j]
    if mode == 'FLIGHT':
        return _pad([np.concatenate([ds[i][:, :dt[i] + 1], rs[i][:, rt[i] + 1:]], 1) for i in range(len(rs))])
    return _pad([np.concatenate([rs[i][:, :rt[i] + 1], ds[i][:, dt[i] + 1:]], 1) for i in range(len(rs))])


def reshape_flight(rec, new_nfull=None, new_tail=None):
    """The recipient's own packets with only its flight changed: new_nfull full-size server datagrams (copies of its last
    full datagram inserted just before the tail with IPT 0, or its last full datagrams removed) and/or tail size new_tail."""
    rows = []
    for i, r in enumerate(_seq(rec['ppi'])):
        r = r.copy()
        nf, tp = rec['nfull'][i], rec['tpos'][i]
        srvpos = np.where(r[1] < 0)[0]
        if new_tail is not None:
            r[2, tp] = new_tail[i]
        if new_nfull is not None:
            dn = int(new_nfull[i]) - int(nf)
            if dn > 0:
                ins = np.repeat(r[:, srvpos[nf - 1]:srvpos[nf - 1] + 1], dn, 1)
                ins[0] = 0.0
                r = np.concatenate([r[:, :tp], ins, r[:, tp:]], 1)
            elif dn < 0:
                r = np.delete(r, srvpos[nf + dn:nf], 1)
        rows.append(r)
    return _pad(rows)


def intervene(model, rec, don, rng, grps, dtail=None):
    j, lev = match(rec, don, rng)
    k = j >= 0
    rec, j, lev = sub(rec, k), j[k], lev[k]
    y = np.array([model.cl.index(a) for a in rec['app']])
    res = dict(n=int(len(y)), match_app_sni_fp=int((lev == 1).sum()), match_app_sni=int((lev == 2).sum()), match_app=int((lev == 3).sum()))
    per_app = {}
    for g in grps:
        fs, ppi = rec['fs'], rec['ppi']
        if g == 'ALL':
            ppi, fs = don['ppi'][j], don['fs'][j]
        elif g in ('SIZE', 'DIR', 'IPT'):
            ppi = ppi.copy()
            c = {'IPT': 0, 'DIR': 1, 'SIZE': 2}[g]
            ppi[:, c] = don['ppi'][j][:, c]
        elif g == 'FLOWSTATS':
            fs = don['fs'][j]
        elif g == 'SIZEDIR_1-10':
            ppi = ppi.copy()
            ppi[:, 1:, :10] = don['ppi'][j][:, 1:, :10]
        elif g in ('FLIGHT', 'AFTER'):
            ppi = splice(rec, don, j, g)
        elif g == 'COUNT':
            ppi = reshape_flight(rec, new_nfull=don['nfull'][j])
        elif g == 'TAIL':
            ppi = reshape_flight(rec, new_tail=don['tail'][j])
        elif g == 'COUNT+TAIL':
            ppi = reshape_flight(rec, new_nfull=don['nfull'][j], new_tail=don['tail'][j])
        elif g in ('TAIL+d', 'TAIL-d'):   # donor-free: shift the tail by the model-free per-app flight change (no matching used)
            sgn = 1 if g == 'TAIL+d' else -1
            nt = rec['tail'] + sgn * dtail
            res[f'{g}_share_clipped'] = float(((nt < 1) | (nt > rec['mx'] - 1)).mean())   # tail kept inside (0, mx)
            ppi = reshape_flight(rec, new_tail=np.clip(nt, 1, rec['mx'] - 1))
        p = model(ppi, fs)
        ok = p == y
        res[g] = float(ok.mean())
        if g in ('NONE', 'TAIL', 'COUNT', 'ALL'):
            per_app[g] = pd.Series(ok).groupby(rec['app']).mean().round(3).to_dict()
    if 'ALL' in res:
        gap = res['ALL'] - res['NONE']
        res['share_of_gap_restored' if gap > 0 else 'share_of_induced_loss'] = {
            g: (res[g] - res['NONE']) / gap if gap > 0 else (res['NONE'] - res[g]) / (res['NONE'] - res['ALL'])
            for g in grps if g not in ('NONE', 'ALL')} if abs(gap) >= 0.05 else 'no gap (|ALL - NONE| < 0.05)'
    res['per_app_n'] = pd.Series(rec['app']).value_counts().to_dict()
    res['per_app_recall'] = per_app
    return res


def novelty(T, d, cl, pred):
    """Is each flow's flight (tail size, and full signature) a value the model saw for the SAME app in TRAIN?"""
    out = {}
    keys = {'tail': lambda x: [f'{a}|{c // 25}' for a, c in zip(x['mx'], x['tail'])],
            'count+tail': lambda x: [f'{a}|{b}|{c // 25}' for a, b, c in zip(x['mx'], x['nfull'], x['tail'])],
            'count': lambda x: [f'{a}|{b}' for a, b in zip(x['mx'], x['nfull'])]}
    y = np.array([cl.index(a) for a in d['app']])
    ok_pred = pred == y
    for name, kf in keys.items():
        tk = pd.DataFrame(dict(k=kf(sub(T, T['ok'])), app=T['app'][T['ok']]))
        cnt = tk.groupby(['k', 'app']).size()
        tot = tk.groupby('k').size()
        owner = tk.groupby('k').app.agg(lambda s: s.value_counts().index[0])
        k = np.array(kf(d))
        nown = np.array([cnt.get((a, b), 0) for a, b in zip(k, d['app'])])
        nany = tot.reindex(k).fillna(0).to_numpy()
        m = d['ok']
        r = {}
        for thr in THR:
            cat = np.where(nown >= thr, 'own', np.where(nany >= thr, 'other_only', 'unseen'))
            r[f'thr{thr}'] = {c: dict(share=float((m & (cat == c)).sum() / m.sum()), n=int((m & (cat == c)).sum()),
                                      recall=float(ok_pred[m & (cat == c)].mean()) if (m & (cat == c)).any() else None)
                              for c in ('own', 'other_only', 'unseen')}
        cat = np.where(nown >= 20, 'own', np.where(nany >= 20, 'other_only', 'unseen'))
        mm = m & (cat == 'other_only') & ~ok_pred
        if mm.any():
            o = owner.reindex(k[mm]).to_numpy()
            pc = np.array([cl[i] for i in pred[mm]])
            # chance: prediction drawn from these flows' overall error distribution, owner drawn independently
            po = pd.Series(o).value_counts(normalize=True)
            pp = pd.Series(pc).value_counts(normalize=True)
            r['misclassified_other_only'] = dict(n=int(mm.sum()), pred_is_train_owner=float(np.mean(o == pc)),
                                                 chance=float(sum(po.get(c, 0) * pp[c] for c in pp.index)))
        out[name] = r
    return out


def analyze():
    model = Model()
    cl = model.cl
    rng = np.random.RandomState(0)
    res = dict(source_model=RUN, source_week=Q.SRC_WEEK, jumper_apps=jumpers(), groups=GROUPS,
               periods={k: [POPS[p] for p in v] for k, v in FIT_PERIODS.items()},
               definitions=dict(flight='server-only sequence; mx = first server datagram size; nfull = leading server datagrams of '
                                       'size mx (+-2 B); tail = next server datagram (partial last datagram of the flight)',
                                seen=f'a key counts as seen for an app when >= THR TRAIN (fit-row) flows of that app carry it; THR {THR}, 20 = main',
                                share_restored='(recall_after_swap - recall_post) / (recall_with_all_donor_inputs - recall_post)'))
    # 0. predictions on every cached row of each period; test rows checked against the stored inference
    D = {}
    for grp in GROUPS:
        for per, pops in FIT_PERIODS.items():
            d = load_group(pops, grp)
            d['pred'] = model(d['ppi'], d['fs'])
            D[grp, per] = d
    chk = {}
    for pop in ('W08', 'W07'):
        z = np.load(f'{ROOT}/results/anatomy/quic/infer_{RUN}/{POPS[pop][0]}.npz')
        s = pd.Series(z['pred'].astype(int), index=z['rowkey'])
        s = s[~s.index.duplicated()]
        d = D['gfull', 'POST' if pop == 'W08' else 'PRE']
        m = d['pop'] == pop
        chk[pop] = float((s.reindex(d['rowkey'][m]).to_numpy() == d['pred'][m]).mean())
    res['check_pred_equals_infer_source_final'] = chk
    print('check', chk, flush=True)
    # 1. descriptive: what the inputs look like per period
    desc = {}
    for (grp, per), d in D.items():
        y = np.array([cl.index(a) for a in d['app']])
        ok = d['ok']
        e = dict(n=int(len(y)), recall=float((d['pred'] == y).mean()), flight_readable=float(ok.mean()),
                 lead1000_mean=float(d['lead1000'][d['has_end']].mean()),
                 nfull_hist={int(k): float(v) for k, v in pd.Series(np.minimum(d['nfull'][ok], 10)).value_counts(normalize=True).sort_index().items()},
                 mx_1200_share=float((d['mx'][ok] == 1200).mean()))
        if grp == 'gfull':
            m12 = ok & (d['mx'] == 1200)
            e['tail_modes_1200'] = {int(k): round(float(v), 3) for k, v in pd.Series(d['tail'][m12] // 25 * 25).value_counts(normalize=True).head(6).items()}
            e['H_median_by_app_1200'] = pd.Series(d['H'][m12]).groupby(d['app'][m12]).median().to_dict()
            gb = pd.Series(d['pred'][ok] == y[ok]).groupby(np.minimum(d['nfull'][ok], 10))
            e['recall_by_nfull'] = {int(k): dict(n=int(v.size), recall=float(v.mean())) for k, v in gb}
        desc[f'{grp}/{per}'] = e
    res['descriptive'] = desc
    # 2. novelty of the flight relative to TRAIN (same app), and where the misclassified flows go
    nov = {}
    for grp in ('gfull', 'gres'):
        T = D[grp, 'TRAIN']
        for per in ('W41t', 'W03', 'PRE', 'POST'):
            nov[f'{grp}/{per}'] = novelty(T, D[grp, per], cl, D[grp, per]['pred'])
    res['novelty_vs_train'] = nov
    dest = {}
    d = D['gfull', 'POST']
    y = np.array([cl.index(a) for a in d['app']])
    bad = d['pred'] != y
    for a in jumpers():
        m = bad & (d['app'] == a)
        dest[a] = dict(n=int((d['app'] == a).sum()), recall=float(1 - bad[d['app'] == a].mean()),
                       to={k: round(float(v), 3) for k, v in pd.Series([cl[i] for i in d['pred'][m]]).value_counts(normalize=True).head(3).items()})
    res['post_error_destinations'] = dest
    # donor-free tail shift: model-free median per-app change of the flight (1200-B connections), PRE -> POST, minus one datagram
    a, b = D['gfull', 'PRE'], D['gfull', 'POST']
    ha = pd.Series(a['H'][a['ok'] & (a['mx'] == 1200)]).groupby(a['app'][a['ok'] & (a['mx'] == 1200)]).median()
    hb = pd.Series(b['H'][b['ok'] & (b['mx'] == 1200)]).groupby(b['app'][b['ok'] & (b['mx'] == 1200)]).median()
    dH = float((ha - hb).median())
    dtail = int(round(dH - 1200))
    res['flight_change_pre_post_median_per_app_B'] = -dH
    res['tail_shift_used_B'] = dtail
    # 3. interventions
    G_main = ['NONE', 'ALL', 'FLOWSTATS', 'IPT', 'SIZE', 'DIR', 'SIZEDIR_1-10', 'FLIGHT', 'AFTER', 'COUNT', 'TAIL', 'COUNT+TAIL', 'TAIL+d', 'TAIL-d']
    G_ctrl = ['NONE', 'ALL', 'SIZEDIR_1-10', 'FLIGHT', 'AFTER', 'COUNT', 'TAIL', 'COUNT+TAIL']
    pairs = [('POST', 'TRAIN', 'forward: post-step flows get training-week inputs'),
             ('POST', 'PRE', 'forward: post-step flows get last-pre-step-week inputs'),
             ('POST', 'POST', 'swap-artifact baseline: post-step donors (same period)'),
             ('TRAIN', 'POST', 'reverse: training flows get post-step inputs'),
             ('PRE', 'POST', 'reverse: pre-step flows get post-step inputs'),
             ('PRE', 'TRAIN', 'no step: pre-step flows get training-week inputs'),
             ('W03', 'W02', 'non-step week pair: 2025-W03 flows get 2025-W02 inputs')]
    iv = {}
    for grp in GROUPS:
        for rp, dp, what in pairs:
            rec = D[grp, rp]
            rec = sub(rec, np.sort(rng.choice(len(rec['app']), min(NREC, len(rec['app'])), replace=False)))
            r = intervene(model, rec, D[grp, dp], rng, G_main if grp == 'gfull' else G_ctrl, dtail=dtail)
            r['what'] = what
            iv[f'{grp}/{rp}<-{dp}'] = r
            print(grp, rp, dp, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ('per_app_n', 'per_app_recall')}, flush=True)
            res['interventions'] = iv
            jdump(res, OUTJ)
    jdump(res, OUTJ)
    figure(res)


def figure(res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from anat_common import flatten_png
    BLUE, ORANGE, GRAY, INK = '#2a78d6', '#eb6834', '#9aa0a6', '#333333'
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 8, 'font.family': 'DejaVu Sans',
                         'axes.edgecolor': '#999999', 'xtick.color': INK, 'ytick.color': INK})
    fig = plt.figure(figsize=(3.33, 4.5))
    a1 = fig.add_axes([0.42, 0.565, 0.50, 0.385])   # left margin for the row labels
    a2 = fig.add_axes([0.16, 0.075, 0.80, 0.30])
    iv = res['interventions']['gfull/POST<-TRAIN']
    rows = [('NONE', 'nothing'), ('FLOWSTATS', 'flow statistics'), ('COUNT', '+1 full datagram'),
            ('AFTER', 'after the flight'), ('TAIL', 'last datagram size'), ('FLIGHT', 'whole server flight'),
            ('ALL', 'all inputs')]
    yy = np.arange(len(rows))[::-1]
    v = [iv[g] for g, _ in rows]
    a1.barh(yy, v, height=0.62, color=[GRAY if g in ('NONE', 'ALL') else ORANGE for g, _ in rows])
    for y, x in zip(yy, v):
        a1.text(x + 0.015, y, f'{x:.2f}', va='center', fontsize=8, color=INK)
    a1.set_yticks(yy)
    a1.set_yticklabels([t for _, t in rows])
    a1.set_xlim(0, 1.12)
    a1.set_xticks([0, 0.5, 1])
    a1.set_xlabel(f'W08-W09 recall (n = {iv["n"]:,})')
    a1.set_title('Input part set to matched training value', loc='right')
    for sp in ('top', 'right'):
        a1.spines[sp].set_visible(False)
    nov = res['novelty_vs_train']
    pers = [('W41t', '2024-W41'), ('W03', '2025-W03'), ('PRE', 'W06-W07'), ('POST', 'W08-W09')]
    x = np.arange(len(pers))
    own = [nov[f'gfull/{p}']['tail']['thr20']['own']['share'] for p, _ in pers]
    rec = [res['descriptive'][f'gfull/{p}']['recall'] for p, _ in pers]
    a2.bar(x - 0.2, own, 0.38, color=BLUE, label='size seen')
    a2.bar(x + 0.2, rec, 0.38, color=ORANGE, label='recall')
    a2.set_xticks(x)
    a2.set_xticklabels([t for _, t in pers])
    a2.set_ylim(0, 1.4)
    a2.set_yticks([0, 0.5, 1])
    a2.set_ylabel('share of flows')
    a2.set_title('Last datagram size seen for app in training', loc='right')
    a2.legend(loc='upper left', ncol=2, frameon=False)
    a2.tick_params(axis='x', labelsize=8)
    for sp in ('top', 'right'):
        a2.spines[sp].set_visible(False)
    os.makedirs(os.path.dirname(OUTF), exist_ok=True)
    fig.savefig(OUTF, dpi=300)
    flatten_png(OUTF)
    print('figure', OUTF, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['extract', 'analyze', 'figure'])
    ap.add_argument('--pops', default=','.join(POPS))
    a = ap.parse_args()
    if a.stage == 'extract':
        for p in a.pops.split(','):
            extract(p)
    elif a.stage == 'figure':   # redraw from the JSON only
        figure(json.load(open(OUTJ)))
    else:
        analyze()


if __name__ == '__main__':
    main()
