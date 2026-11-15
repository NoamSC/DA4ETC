#!/usr/bin/env python
"""IMC27 (N26; reviewer items b7 / d5): how brittle are the static models to small server-side packet-size changes like the
ones behind the observed steps (Google 2025-W08: last partial server datagram -144 B with one datagram fewer, NUMBERS A3c;
docker-registry: first server packet 1,448 -> 96 B; adobe-updater: packet 4, end of the server's first flight, +82 B; A7b/A7c),
and does that brittleness on the source week predict which applications later step?

Models and rows (same as the paper's panels): CESNET-TLS-Year22 static week-16 model (exps/cesnet_mm_repro_w16_nw2) on the
week-16 10% test sample (input cache results/critics_repro/lab_labels/input_cache, de-normalized to raw values, checked against
the stored predictions); CESNET-QUICEXT-25 source_final (quic_data.SRC_RUN) on every labelled 2024-W41 test row (raw parquet,
checked against infer_source_final). Model loading / normalization / the flight reader / reshape_flight are p18's.

Perturbations (server packets only; DIR < 0), each at +16 / +64 / +144 / +256 B:
  tail   : the server's first flight grows by d bytes. Flight = p18.flight (leading server packets of the first server packet's
           size, then the partial last one), read when the first server packet is >= 1,000 B. The bytes go into the last packet;
           when it overflows the full size, one more full-size packet is inserted before it (flight length mod packet size, as a
           real server would segment it). Flows without a readable flight: the last packet of the first run of server packets
           grows by d, capped at the cap below. Extra condition tail -144 (Google's direction).
  first10: every server packet among the first 10 grows by d, capped at the flow's full size (largest server packet when it is
           >= 1,000 B, else 1,460 B TLS / 1,200 B QUIC), so full-size packets stay full.
  random : one random offset per flow, uniform integer in [-d, +d], added to every server packet among the first 10; clipped
           to [1, cap].
Two input variants: 'consistent' (main) also updates the flow statistics the change implies (BYTES_REV, PACKETS_REV, PPI_LEN,
PHIST_DST_SIZES bins); 'ppi_only' changes the packet sequence only.
Metrics per condition: accuracy, macro-F1 (classes present in the rows), per-app recall, share of flows whose input changed,
share whose prediction changed. Per-app sensitivity = base recall - perturbed recall.
Prediction of later steps (apps eligible in the paper's panels: >= 15 present weeks, plus >= 30 source-week test rows here):
step app = degraded (drop > 0.15) and gated BIC step (p1/anat_common rule). Spearman and AUC (Mann-Whitney) of sensitivity vs
step (all eligible apps), vs step among degraded apps (step vs ramp), Spearman vs drop; controls: the same for 1 - base recall
and for -log(n); partial Spearman of sensitivity vs step given base recall. Variants without the co-timed clusters
(TLS: 22 June 2022 artifact steps, A9; QUIC: 2025-W08 Google steps).
Output: results/anatomy/paper/p22_padding_robustness.json
Control (--client): the same first10 / random changes on client packets (consistent variant), to tell server-size brittleness
from size noise in general; merged into the same JSON.
Run: sbatch -J p22 scripts/anatomy/slurm/anat_gpu.slurm scripts/anatomy/p22_padding_robustness.py  (job 1205485)
     sbatch -J p22c scripts/anatomy/slurm/anat_gpu.slurm scripts/anatomy/p22_padding_robustness.py --client
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as SS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quic_data as Q  # noqa: E402
import p18_google_input as P18  # noqa: E402
from anat_common import ROOT, GATE, exposed_apps, fit_all, gate_steps, jdump  # noqa: E402
from a3_anatomy_robustness import from_cache  # noqa: E402
import b1_anatomy as B  # noqa: E402

OUTJ = f'{ROOT}/results/anatomy/paper/p22_padding_robustness.json'
TLS_DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
TLS_SRC = f'{ROOT}/exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16'
TLS_IC = f'{ROOT}/results/critics_repro/lab_labels/input_cache'
TLS_STATIC = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla/WEEK-2022-16.npz'
QUIC_TEST = f'{P18.WD}/{Q.SRC_WEEK}/test.parquet'
DELTAS = (16, 64, 144, 256)
SCHEMES = ('tail', 'first10', 'random')
GCAP = {'TLS': 1460, 'QUIC': 1200}
THR, MIN_N = 0.15, 30
FS = dict(BYTES_REV=1, PACKETS_REV=3, PPI_LEN=5, PHIST_DST=slice(16, 24))
FS_CLIENT = dict(BYTES=0, PHIST_SRC=slice(8, 16))   # client-side control


# ------------------------------------------------------------------ models + rows
class TLSModel:
    def __init__(self):
        import torch
        from temporal_generalization import load_model_from_checkpoint
        from pathlib import Path
        self.torch = torch
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.st = dict(np.load(f'{TLS_DS}/normalization_stats_clipmask.npz', allow_pickle=True))
        self.m = load_model_from_checkpoint(Path(f'{TLS_SRC}/weights/best_model.pth'), f'{TLS_SRC}/config.json', 180, self.dev).eval()

    def __call__(self, ppi, fs):
        out = []
        with self.torch.no_grad():
            for s in range(0, len(fs), 16384):
                p, f = Q.normalize(ppi[s:s + 16384], fs[s:s + 16384], self.st)
                o = self.m((self.torch.from_numpy(p).to(self.dev), self.torch.from_numpy(f).to(self.dev)))['class_preds']
                out.append(o.argmax(1).cpu().numpy())
        return np.concatenate(out)


def load_tls(nmax=None):
    """Week-16 10% test sample, raw values recovered from the normalized cache (sizes rounded to integers)."""
    st = np.load(f'{TLS_DS}/normalization_stats_clipmask.npz', allow_pickle=True)
    ppi = np.load(f'{TLS_IC}/WEEK-2022-16_ppi.npy', mmap_mode='r')
    fs = np.load(f'{TLS_IC}/WEEK-2022-16_fs.npy', mmap_mode='r')
    y = np.load(f'{TLS_IC}/WEEK-2022-16_lab.npy')
    z = np.load(TLS_STATIC)
    n = len(y) if nmax is None else nmax
    ppi, fs, y, pstore = np.array(ppi[:n]), np.array(fs[:n]), y[:n], z['pred_labels'][:n]
    assert np.array_equal(y, z['true_labels'][:n])
    pad = ppi[:, 1] == 0
    raw = ppi * st['ppi_std'][None] + st['ppi_mean'][None]
    raw[:, 1] = ppi[:, 1]
    raw[:, 2] = np.rint(raw[:, 2])
    raw = np.where(pad[:, None], 0.0, raw).astype(np.float32)
    fsr = (fs * (st['flowstats_std'] + 1e-8) + st['flowstats_mean']).astype(np.float32)
    lm = json.load(open(f'{TLS_DS}/label_mapping.json'))
    names = [k for k, _ in sorted(lm.items(), key=lambda kv: kv[1])]
    return dict(ppi=raw, fs=fsr, y=y.astype(int), stored=pstore.astype(int), classes=names)


def load_quic(nmax=None):
    import pyarrow.parquet as pq
    if nmax is None:
        d = Q.load_split(QUIC_TEST, meta=True)
    else:   # smoke test: first row group, first nmax rows
        import tempfile
        t = pq.ParquetFile(QUIC_TEST).read_row_group(0).slice(0, nmax)
        tmp = tempfile.NamedTemporaryFile(suffix='.parquet', delete=False).name
        pq.write_table(t, tmp)
        d = Q.load_split(tmp, meta=True)
        os.unlink(tmp)
    cl = P18.classes()
    lab = pd.read_parquet(f'{P18.DS}/labels_v2_bare1/{Q.SRC_WEEK}.parquet')
    lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    app = pd.Series(d['ROWKEY']).map(lab)
    keep = app.isin(cl).to_numpy()
    c2i = {c: i for i, c in enumerate(cl)}
    z = np.load(f'{ROOT}/results/anatomy/quic/infer_{Q.SRC_RUN}/{Q.SRC_WEEK}.npz')
    s = pd.Series(z['pred'].astype(int), index=z['rowkey'])
    s = s[~s.index.duplicated()]
    rk = d['ROWKEY'][keep]
    return dict(ppi=d['ppi'][keep], fs=d['fs'][keep], y=app[keep].map(c2i).to_numpy().astype(int),
                stored=s.reindex(rk).to_numpy(), classes=cl)


# ------------------------------------------------------------------ perturbations (raw inputs)
def size_bin(v):
    return np.clip(np.floor(np.log2(np.maximum(v, 1))) - 3, 0, 7).astype(int)


def caps(ppi, ds, side='server'):
    srv = ppi[:, 1] < 0 if side == 'server' else ppi[:, 1] > 0
    mxall = np.where(srv, ppi[:, 2], 0).max(1)
    return np.where(mxall >= 1000, mxall, GCAP[ds])


def first_run_last(ppi):
    """index of the last packet of the first run of consecutive server packets (-1 if no server packet)."""
    srv = ppi[:, 1] < 0
    has = srv.any(1)
    f0 = np.argmax(srv, 1)
    pos = np.arange(30)[None]
    after = (pos >= f0[:, None]) & ~srv
    end = np.where(after.any(1), np.argmax(after, 1), 30) - 1
    return np.where(has, end, -1)


def perturb(ppi, fs, ds, scheme, d, rng, consistent, side='server'):
    """returns new (ppi, fs), share of flows whose packet sequence changed, extra info. side='client': the same change on
    client packets (control; first10 / random only)."""
    assert side == 'server' or scheme != 'tail'
    S0 = ppi[:, 2]
    srv = ppi[:, 1] < 0 if side == 'server' else ppi[:, 1] > 0
    cap = caps(ppi, ds, side)
    S1 = S0.copy()
    info = {}
    ins_rows, ins_dn, ins_mx = np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    if scheme in ('first10', 'random'):
        m = srv.copy()
        m[:, 10:] = False
        off = np.full(len(ppi), d, float) if scheme == 'first10' else rng.randint(-d, d + 1, len(ppi)).astype(float)
        S1 = np.where(m, np.clip(S0 + off[:, None], 1, np.maximum(cap[:, None], S0)), S0)
    else:   # tail
        fl = P18.flight(ppi)
        ok = fl['ok']
        H = fl['mx'] * fl['nfull'] + fl['tail'] + d
        nf2 = np.where(ok, H // np.maximum(fl['mx'], 1), fl['nfull'])
        t2 = np.where(ok, H - nf2 * fl['mx'], fl['tail'])
        z = ok & (t2 <= 0)
        nf2, t2 = np.where(z, nf2 - 1, nf2), np.where(z, t2 + fl['mx'], t2)
        r = np.arange(len(ppi))
        S1[r[ok], fl['tpos'][ok]] = t2[ok]
        # flows without a readable flight: last packet of the first server run
        L = first_run_last(ppi)
        nr = ~ok & (L >= 0)
        S1[r[nr], L[nr]] = np.clip(S0[r[nr], L[nr]] + d, 1, np.maximum(cap[nr], S0[r[nr], L[nr]]))
        dn = np.where(ok, nf2 - fl['nfull'], 0)
        ins = np.where(dn != 0)[0]
        ins_rows, ins_dn, ins_mx = ins, dn[ins], fl['mx'][ins].astype(float)
        info = dict(flight_readable=float(ok.mean()), packets_added_or_removed=float((dn != 0).mean()))
        tl = dict(nfull=nf2, tail=t2)
    new = ppi.copy()
    new[:, 2] = S1
    if len(ins_rows):
        fi = P18.flight(ppi[ins_rows])
        sub = dict(ppi=ppi[ins_rows], nfull=fi['nfull'], tpos=fi['tpos'])
        new[ins_rows] = P18.reshape_flight(sub, new_nfull=tl['nfull'][ins_rows], new_tail=tl['tail'][ins_rows])
    changed = (np.abs(S1 - S0).sum(1) > 0)
    changed[ins_rows] = True
    fs2 = fs
    if consistent and side == 'client':
        fs2 = fs.copy()
        dS = np.where(srv, S1 - S0, 0)
        fs2[:, FS_CLIENT['BYTES']] = np.maximum(fs2[:, FS_CLIENT['BYTES']] + dS.sum(1), 0)
        rr, cc = np.where(dS != 0)
        h = fs2[:, FS_CLIENT['PHIST_SRC']]
        np.add.at(h, (rr, size_bin(S0[rr, cc])), -1)
        np.add.at(h, (rr, size_bin(S1[rr, cc])), 1)
        fs2[:, FS_CLIENT['PHIST_SRC']] = np.maximum(h, 0)
    elif consistent:
        fs2 = fs.copy()
        dS = np.where(srv, S1 - S0, 0)
        fs2[:, FS['BYTES_REV']] += dS.sum(1)
        rr, cc = np.where(dS != 0)
        h = fs2[:, FS['PHIST_DST']]
        ob, nb = size_bin(S0[rr, cc]), size_bin(S1[rr, cc])
        np.add.at(h, (rr, ob), -1)
        np.add.at(h, (rr, nb), 1)
        if len(ins_rows):
            fs2[ins_rows, FS['BYTES_REV']] += ins_dn * ins_mx
            fs2[ins_rows, FS['PACKETS_REV']] += ins_dn
            fs2[ins_rows, FS['PPI_LEN']] = np.minimum(30, fs2[ins_rows, FS['PPI_LEN']] + ins_dn)
            np.add.at(h, (ins_rows, size_bin(ins_mx)), ins_dn)
        fs2[:, FS['PHIST_DST']] = np.maximum(h, 0)
        fs2[:, FS['BYTES_REV']] = np.maximum(fs2[:, FS['BYTES_REV']], 0)
    info['share_flows_changed'] = float(changed.mean())
    return new, fs2, info


# ------------------------------------------------------------------ metrics
def metrics(y, p, C):
    tp = np.bincount(y[p == y], minlength=C)
    npred = np.bincount(p, minlength=C)
    nt = np.bincount(y, minlength=C)
    f1 = np.where(nt > 0, 2 * tp / np.maximum(nt + npred, 1), np.nan)
    rec = np.where(nt > 0, tp / np.maximum(nt, 1), np.nan)
    return dict(acc=float((p == y).mean()), macro_f1=float(np.nanmean(f1)), recall=rec, f1=f1, n=nt)


def run_ds(ds, nmax=None):
    rng = np.random.RandomState(0)
    d = load_tls(nmax) if ds == 'TLS' else load_quic(nmax)
    model = TLSModel() if ds == 'TLS' else P18.Model()
    C = len(d['classes'])
    y = d['y']
    p0 = model(d['ppi'], d['fs'])
    out = dict(n_rows=int(len(y)), check_base_equals_stored=float((p0 == d['stored']).mean()))
    print(ds, 'rows', len(y), 'check', out['check_base_equals_stored'], flush=True)
    b = metrics(y, p0, C)
    out['base'] = dict(acc=b['acc'], macro_f1=b['macro_f1'])
    per_app = dict(n=b['n'].tolist(), base_recall=b['recall'].tolist(), base_f1=b['f1'].tolist())
    conds = [(s, dd) for s in SCHEMES for dd in DELTAS] + [('tail', -144)]
    res = {}
    for variant in ('consistent', 'ppi_only'):
        for s, dd in conds:
            ppi2, fs2, info = perturb(d['ppi'], d['fs'], ds, s, dd, rng, variant == 'consistent')
            p = model(ppi2, fs2)
            m = metrics(y, p, C)
            key = f'{variant}/{s}/{dd:+d}'
            res[key] = dict(acc=m['acc'], macro_f1=m['macro_f1'], macro_f1_drop=b['macro_f1'] - m['macro_f1'],
                            acc_drop=b['acc'] - m['acc'], share_pred_changed=float((p != p0).mean()), **info)
            per_app[key] = m['recall'].tolist()
            print(ds, key, {k: round(v, 4) for k, v in res[key].items()}, flush=True)
    out['conditions'] = res
    out['per_app_recall'] = per_app
    out['classes'] = d['classes']
    return out


def run_client(ds, R):
    """control: the same first10 / random changes on CLIENT packets (consistent variant); merged into R."""
    rng = np.random.RandomState(1)
    d = load_tls() if ds == 'TLS' else load_quic()
    model = TLSModel() if ds == 'TLS' else P18.Model()
    C, y = len(d['classes']), d['y']
    p0 = model(d['ppi'], d['fs'])
    b = metrics(y, p0, C)
    assert abs(b['macro_f1'] - R['base']['macro_f1']) < 1e-3
    for s in ('first10', 'random'):
        for dd in DELTAS:
            ppi2, fs2, info = perturb(d['ppi'], d['fs'], ds, s, dd, rng, True, side='client')
            p = model(ppi2, fs2)
            m = metrics(y, p, C)
            key = f'client/{s}/{dd:+d}'
            R['conditions'][key] = dict(acc=m['acc'], macro_f1=m['macro_f1'], macro_f1_drop=b['macro_f1'] - m['macro_f1'],
                                        acc_drop=b['acc'] - m['acc'], share_pred_changed=float((p != p0).mean()), **info)
            R['per_app_recall'][key] = m['recall'].tolist()
            print(ds, key, {k: round(v, 4) for k, v in R['conditions'][key].items()}, flush=True)


# ------------------------------------------------------------------ steps vs sensitivity
def step_outcomes(ds):
    if ds == 'TLS':
        W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
        fits = gate_steps(fit_all(W, F1, N, ref))
        ex = exposed_apps()
        cluster = {c for c, r in fits.items() if r['drop'] > THR and r['step_wins'] and r['step_week'] in (25, 26) and c in ex}
    else:
        weeks, Cc, classes = B.panel(Q.SRC_RUN)
        assert list(classes) == P18.classes()
        idx = {w: i for i, w in enumerate(weeks)}
        ref = np.where(Cc[idx[Q.SRC_WEEK]][3] > 0, B.f1(Cc[idx[Q.SRC_WEEK]]), np.nan)
        fwd = [w for w in weeks if w > Q.SRC_WEEK and w not in B.EXCL]
        fits = gate_steps(fit_all(np.array([idx[w] for w in fwd], float), np.stack([B.f1(Cc[idx[w]]) for w in fwd]),
                                  np.stack([Cc[idx[w]][3] for w in fwd]), ref))
        cluster = {c for c, r in fits.items() if r['drop'] > THR and r['step_wins'] and weeks[int(r['step_week'])] == '2025-W08'}
    return {c: dict(drop=r['drop'], degraded=r['drop'] > THR, step=bool(r['drop'] > THR and r['step_wins']),
                    step_loss=r['step_pre'] - r['step_post']) for c, r in fits.items()}, cluster


def auc(score, lab):
    pos, neg = score[lab], score[~lab]
    if len(pos) == 0 or len(neg) == 0:
        return None
    u, p = SS.mannwhitneyu(pos, neg, alternative='two-sided')
    return dict(auc=float(u / (len(pos) * len(neg))), p=float(p), n_pos=int(len(pos)), n_neg=int(len(neg)))


def partial_spearman(x, y, z):
    rx, ry, rz = (SS.rankdata(v) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)  # noqa: E731
    r, p = SS.pearsonr(res(rx), res(ry))
    return dict(rho=float(r), p=float(p))


def predict_steps(ds, R):
    outc, cluster = step_outcomes(ds)
    pa = R['per_app_recall']
    n = np.array(pa['n'])
    base = np.array(pa['base_recall'], float)
    keys = [k for k in pa if '/' in k]
    sens = {k: base - np.array(pa[k], float) for k in keys}
    for v in ('consistent', 'ppi_only', 'client'):
        sch = [s for s in SCHEMES if f'{v}/{s}/+16' in sens]
        for s in sch:
            sens[f'{v}/{s}/mean+'] = np.mean([sens[f'{v}/{s}/{dd:+d}'] for dd in DELTAS], 0)
        if sch:
            sens[f'{v}/all/mean+'] = np.mean([sens[f'{v}/{s}/mean+'] for s in sch], 0)
    ctrl = {'control: 1 - base recall': 1 - base, 'control: -log n': -np.log(np.maximum(n, 1))}
    out = dict(n_cluster_apps=len(cluster))
    for tag, drop_cluster in (('all', False), ('wo_cluster', True)):
        apps = np.array(sorted(c for c in outc if n[c] >= MIN_N and np.isfinite(base[c]) and not (drop_cluster and c in cluster)))
        st = np.array([outc[c]['step'] for c in apps])
        dg = np.array([outc[c]['degraded'] for c in apps])
        dr = np.array([outc[c]['drop'] for c in apps])
        rec = dict(n_apps=int(len(apps)), n_step=int(st.sum()), n_degraded=int(dg.sum()), scores={})
        for k, v in list(sens.items()) + list(ctrl.items()):
            x = v[apps]
            r = dict(auc_step_vs_rest=auc(x, st), auc_step_vs_ramp=auc(x[dg], st[dg]),
                     spearman_step=dict(zip(('rho', 'p'), map(float, SS.spearmanr(x, st)))),
                     spearman_drop=dict(zip(('rho', 'p'), map(float, SS.spearmanr(x, dr)))))
            if not k.startswith('control'):
                r['partial_spearman_step_given_base_recall'] = partial_spearman(x, st.astype(float), base[apps])
                r['median_sens_step'] = float(np.median(x[st])) if st.any() else None
                r['median_sens_nonstep'] = float(np.median(x[~st]))
            rec['scores'][k] = r
        out[tag] = rec
    # most sensitive apps (consistent variant, +144 first10 and +144 tail)
    cl = R['classes']
    elig = [c for c in outc if n[c] >= MIN_N and np.isfinite(base[c])]
    out['top_sensitive'] = {}
    for k in ('consistent/first10/+144', 'consistent/tail/+144', 'consistent/random/+144', 'consistent/tail/-144', 'consistent/all/mean+'):
        o = sorted(elig, key=lambda c: -sens[k][c])[:12]
        out['top_sensitive'][k] = [dict(app=cl[c], n=int(n[c]), base_recall=round(float(base[c]), 3), drop=round(float(sens[k][c]), 3),
                                        step=outc[c]['step'], cluster=c in cluster) for c in o]
    # the co-timed cluster apps (QUIC: Google 2025-W08, last datagram -144 B; TLS: 22 June artifact): synthetic recall loss on the
    # source week vs the observed F1 loss at the step
    cc = sorted(c for c in cluster if n[c] >= MIN_N)
    if cc:
        obs = np.array([outc[c]['step_loss'] for c in cc])
        out['cluster_apps'] = dict(n=len(cc), observed_step_loss_median=float(np.median(obs)), **{
            k: dict(median_recall_drop=float(np.median(sens[k][cc])), n_apps_drop_ge_0_10=int((sens[k][cc] >= 0.10).sum()),
                    spearman_vs_observed=float(SS.spearmanr(sens[k][cc], obs)[0]))
            for k in ('consistent/tail/-144', 'consistent/tail/+144', 'consistent/first10/+144', 'consistent/random/+144')})
    # distribution of per-app sensitivity
    out['per_app_sens_quantiles'] = {k: {q: round(float(np.quantile(sens[k][elig], q)), 4) for q in (0.5, 0.75, 0.9, 1.0)}
                                     for k in sens if k.startswith('consistent')}
    out['share_apps_recall_drop_ge_0.10'] = {k: float(np.mean(sens[k][elig] >= 0.10)) for k in sens if k.startswith('consistent')}
    out['named_apps'] = {cl[c]: dict(step=outc[c]['step'], cluster=c in cluster,
                                     **{k: round(float(sens[k][c]), 3) for k in ('consistent/tail/+144', 'consistent/tail/-144',
                                                                                  'consistent/first10/+144', 'consistent/random/+144')})
                         for c in elig if cl[c] in ('docker-registry', 'adobe-updater', 'firefox-settings', 'chrome-remotedesktop',
                                                    'google-calendar', 'google-ads', 'google-pay', 'google-www', 'openx')}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', type=int, default=0, help='rows per dataset for a CPU smoke test (no output written)')
    ap.add_argument('--ds', default='TLS,QUIC')
    ap.add_argument('--analyze_only', action='store_true', help='recompute predict_steps from the stored JSON (CPU)')
    ap.add_argument('--client', action='store_true', help='add the client-side control to the stored JSON (GPU), then re-analyze')
    a = ap.parse_args()
    res = dict(source=dict(TLS='static week-16 model (cesnet_mm_repro_w16_nw2), week-16 10% test sample',
                           QUIC=f'{Q.SRC_RUN}, {Q.SRC_WEEK} test, every labelled row'),
               deltas=DELTAS, schemes=SCHEMES, step_rule=f'degraded (drop > {THR}) and BIC step with fitted loss >= {GATE}',
               min_n_source_rows=MIN_N)
    if a.analyze_only or a.client:
        res = json.load(open(OUTJ))
    for ds in a.ds.split(','):
        if a.analyze_only:
            R = res[ds]
        elif a.client:
            R = res[ds]
            run_client(ds, R)
            jdump(res, OUTJ)
        else:
            R = run_ds(ds, a.smoke or None)
            res[ds] = R
            if not a.smoke:
                jdump(res, OUTJ)
        R['predict_steps'] = predict_steps(ds, R)
        res[ds] = R
        ps = R['predict_steps']
        for tag in ('all', 'wo_cluster'):
            for k in ('consistent/all/mean+', 'consistent/tail/+144', 'consistent/first10/+144', 'control: 1 - base recall'):
                print(ds, tag, k, ps[tag]['n_step'], '/', ps[tag]['n_apps'], ps[tag]['scores'][k]['auc_step_vs_rest'],
                      ps[tag]['scores'][k]['spearman_step'], flush=True)
        if not a.smoke:
            jdump(res, OUTJ)
    print('done', flush=True)


if __name__ == '__main__':
    main()
