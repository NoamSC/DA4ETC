#!/usr/bin/env python
"""IMC27 (N31; reviewer item a5): which input of the post-step flows makes the static CESNET-TLS-Year22 model lose them, for the
step applications in Sec. 5's "same clients and servers" class. Generalizes the CESNET-QUICEXT-25 input swap (p18_google_input,
NUMBERS A3c) to TLS.

Rows and model: the paper's evaluation rows (10% test sample, results/critics_repro/lab_labels/meta_full) and the static week-16
model (exps/cesnet_mm_repro_w16_nw2, the model behind results/inference/cesnet_mm_repro_w16_vanilla). Inputs are rebuilt from
test.parquet with a6_june22_inputs' loader and normalization (clip + mask); predictions on unmodified rows are checked against the
stored ones.
Apps: the A2 class "same client and endpoint" (a2_taxonomy class 'server'), TLS without the 22 June artifact steps: the 25 apps of
NUMBERS A2x, with p17's stored windows (pre = 3 weeks before the step, post = 3 weeks from it) and p17's dev / confirm halves.
Donor matching: each recipient flow gets one donor flow of the same app, same SNI and same JA3, else same SNI, else same app.
Swaps (one input group of the recipient replaced by the donor's, the rest kept; a flow = direction pattern + server size sequence +
client size sequence + inter-packet times, plus flow statistics and histograms):
  SRV   : the recipient's k-th server packet (direction -1) gets the donor's k-th server packet size (k < both counts);
  CLI   : the same for client packets (direction +1);
  DIR   : the donor's direction pattern on the positions both flows have; the recipient's own server / client sizes are laid on
          it in order (donor sizes fill where the recipient runs out; share reported);
  IPT   : the donor's inter-packet times on the positions both flows have;
  FLOWSTATS: the 8 flow statistics + 4 end-reason flags; PHIST: the 4 packet histograms (sizes, times);
  SIZES = SRV + CLI; SRV+ = server sizes + BYTES_REV + PACKETS_REV + PHIST_DST_SIZES (every size-derived server input);
  CLI+ = the same for the client (BYTES, PACKETS, PHIST_SRC_SIZES); SIZES+STATS = everything except DIR and IPT;
  ALL = the donor's whole input; ALL-g = the donor's whole input except group g (g in SRV, CLI, IPT, FLOWSTATS, PHIST, SRV+,
  CLI+), which is the recipient's (necessity check).
Share restored = (R_swap - R_none) / (R_all - R_none) (R = recall of the app on the recipient rows; p18's definition), for apps with
R_all - R_none >= 0.05; also share of the window's recall loss (R_pre - R_post). 3 donor draws, averaged.
Pairs: forward POST <- PRE (main); inject PRE <- POST (share of the loss the group reproduces); swap-artifact baseline
POST <- POST (other post flows); within-pre controls (recall change in units of the app's loss): one random half of the pre flows
<- the other half, and last pre week <- first two pre weeks (kept only where the last pre week has not started to drop);
no-step control: 3 random non-degraded apps (A2 fits, drop <= 0.15, >= 100 rows each side) per step app, same windows, forward swap.
Pooled: sum over apps of (R_g - R_none) / sum of (R_all - R_none); app-bootstrap 95% CI (2,000); median per-app share; dominant
single group per app. Also pooled on recipients matched at level 1 (same SNI + JA3) only.
Stages: --stage extract (CPU; cache results/anatomy/p27_cache/W<ww>.npz), --stage analyze (GPU) -> one output
results/anatomy/paper/p27_tls_input_swap.json.
Run: sbatch -J p27x -c 4 --mem=64G scripts/anatomy/slurm/anat_cpu.slurm scripts/anatomy/p27_tls_input_swap.py --stage extract
     sbatch -J p27 scripts/anatomy/slurm/anat_gpu.slurm scripts/anatomy/p27_tls_input_swap.py --stage analyze
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
import a2_jump_taxonomy as A  # noqa: E402
import a6_june22_inputs as A6  # noqa: E402
from anat_common import ROOT, NCLS, exposed_apps, jdump  # noqa: E402

CACHE = f'{ROOT}/results/anatomy/p27_cache'
OUT = f'{ROOT}/results/anatomy/paper/p27_tls_input_swap.json'
P17 = f'{ROOT}/results/anatomy/paper/p17_alt_causes.json'
KEYS = ('ipt', 'dir', 'size', 'fs8', 'phs', 'phi', 'er')
SINGLE = ['SRV', 'CLI', 'DIR', 'IPT', 'FLOWSTATS', 'PHIST']
BLOCKS = ['SIZES', 'SRV+', 'CLI+', 'SIZES+STATS']
GROUPS = ['NONE', 'ALL'] + SINGLE + BLOCKS + ['ALL-SRV', 'ALL-CLI', 'ALL-IPT', 'ALL-FLOWSTATS', 'ALL-PHIST', 'ALL-SRV+', 'ALL-CLI+']
FS_SRV, FS_CLI = [1, 3], [0, 2]           # fs8 = BYTES, BYTES_REV, PACKETS, PACKETS_REV, DURATION, PPI_LEN, PPI_DURATION, RTTS
PH_SRV, PH_CLI = slice(8, 16), slice(0, 8)  # phs = PHIST_SRC_SIZES (client) | PHIST_DST_SIZES (server)
NDRAW = 3
NCTRL = 3
CAP = 4000        # recipients / donors kept per app and window (random), applies to large control apps


def setup():
    r = json.load(open(P17))['tls']
    expo = exposed_apps()
    W = [w for w in r['windows'] if w['kind'] == 'step' and w['old_class'] == 'server'
         and not (w['post_w'][0] in (25, 26) and w['c'] in expo)]
    assert len(W) == 25, len(W)
    dev = set(r['halves']['dev'])
    steps = [dict(c=w['c'], app=w['app'], pre_w=w['pre_w'], post_w=w['post_w'], dF1=w['dF1'], L_R=w['L_R'], p17_cls=w['cls'],
                  half='dev' if w['app'] in dev else 'confirm') for w in sorted(W, key=lambda w: -w['dF1'])]
    _, fits = A.static_fits()
    nondeg = sorted(c for c, f in fits.items() if f['drop'] <= 0.15)
    weeks = sorted({x for s in steps for x in s['pre_w'] + s['post_w']})
    lab = {w: np.load(f'{A.META}/WEEK-2022-{w:02d}.npz')['label'] for w in weeks}
    cnt = {w: np.bincount(lab[w], minlength=NCLS) for w in weeks}
    rng = np.random.default_rng(0)
    for s in steps:
        ok = [c for c in nondeg if c != s['c'] and sum(cnt[w][c] for w in s['pre_w']) >= 100
              and sum(cnt[w][c] for w in s['post_w']) >= 100]
        s['ctrl'] = [int(c) for c in rng.choice(ok, min(NCTRL, len(ok)), replace=False)]
    return steps, weeks


# ------------------------------------------------------------------ extract
def extract_week(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    w, want = args
    op = f'{CACHE}/W{w:02d}.npz'
    if os.path.exists(op):
        return f'W{w}: cached'
    from p17_alt_causes import h64
    m = np.load(f'{A.META}/WEEK-2022-{w:02d}.npz')
    sel = np.where(np.isin(m['label'], list(want)))[0]
    ids = m['id'][sel]
    tbl = pq.read_table(A6.DATASET / f'WEEK-2022-{w:02d}' / 'test.parquet', columns=A6.COLS + ['TLS_SNI'])
    pid = tbl['ID'].to_numpy()
    order = np.argsort(pid)
    pos = order[np.searchsorted(pid[order], ids)]
    assert (pid[pos] == ids).all(), 'ID join failed'
    sub = tbl.take(pa.array(pos))
    del tbl
    d = A6.raw_block(sub)
    d['sni'] = h64(sub['TLS_SNI'].to_numpy(zero_copy_only=False))
    d['ja3'] = A.ja3_code(m['tls_ja3'][sel])
    d['cls'] = m['label'][sel]
    d['stored_pred'] = np.load(f'{A6.INF}/WEEK-2022-{w:02d}.npz')['pred_labels'][sel]
    d['week'] = np.full(len(sel), w, np.int16)
    del d['flags'], d['APP']
    os.makedirs(CACHE, exist_ok=True)
    np.savez(op, **d)
    return f'W{w}: {len(sel)} rows'


def extract(nproc):
    steps, weeks = setup()
    want = {w: set() for w in weeks}
    for s in steps:
        for w in s['pre_w'] + s['post_w']:
            want[w] |= {s['c']} | set(s['ctrl'])
    with Pool(nproc) as pl:
        for msg in pl.imap_unordered(extract_week, [(w, want[w]) for w in weeks]):
            print(msg, flush=True)


# ------------------------------------------------------------------ analyze
class Model:
    def __init__(self):
        import torch
        sys.path.insert(0, f'{ROOT}/scripts/analysis')
        from temporal_generalization import load_model_from_checkpoint
        self.torch = torch
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.m = load_model_from_checkpoint(A6.CKPT, A6.CFG, NCLS, device=self.dev)
        self.m.eval()
        self.stats = np.load(A6.DATASET / 'normalization_stats_clipmask.npz', allow_pickle=True)

    def __call__(self, d, bs=16384):
        n = len(d['size'])
        out = []
        with self.torch.no_grad():
            for s in range(0, n, bs):
                p, f = A6.norm_inputs(d, np.arange(s, min(n, s + bs)), self.stats)
                o = self.m((p.to(self.dev), f.to(self.dev)))['class_preds']
                out.append(o.argmax(1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, int)


def take(d, i):
    return {k: v[i] for k, v in d.items()}


def concat(ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def match(rec, don, rng):
    """one donor per recipient: same app is given; same SNI + JA3 (level 1), else SNI (2), else any (3)."""
    n, nd = len(rec['cls']), len(don['cls'])
    out, lev = np.full(n, -1), np.zeros(n, int)
    for L, keys in enumerate((('sni', 'ja3'), ('sni',))):
        dk = pd.Series(list(zip(*[don[k] for k in keys])))
        groups = {k: v.to_numpy() for k, v in pd.Series(np.arange(nd)).groupby(dk.values)}
        rk = list(zip(*[rec[k] for k in keys]))
        for j in np.where(out < 0)[0]:
            g = groups.get(rk[j])
            if g is not None:
                out[j], lev[j] = g[rng.integers(len(g))], L + 1
    m = out < 0
    out[m], lev[m] = rng.integers(0, nd, m.sum()), 3
    return out, lev


def role_seq(dirs, sizes, sign):
    """sizes of the packets of one direction in their order; count per flow"""
    isr = dirs == sign
    order = np.argsort(~isr, axis=1, kind='stable')
    return np.take_along_axis(sizes, order, 1), isr.sum(1), order


def swap_role(R, D, sign):
    """R's k-th packet of direction `sign` gets D's k-th packet size of that direction (k < both counts)"""
    sd, nd, _ = role_seq(D['dir'], D['size'], sign)
    _, nr, orr = role_seq(R['dir'], R['size'], sign)
    k = np.minimum(nr, nd)
    new = R['size'].copy()
    rows = np.arange(len(k))
    for j in range(30):
        m = j < k
        new[rows[m], orr[m, j]] = sd[m, j]
    return new


def swap_dir(R, D):
    """D's direction pattern on the positions both have; R's own server / client sizes laid on it in order"""
    Lr, Ld = (R['dir'] != 0).sum(1), (D['dir'] != 0).sum(1)
    pos = np.arange(30)[None, :]
    both = pos < np.minimum(Lr, Ld)[:, None]
    nd = np.where(both, D['dir'], R['dir'])
    size = np.zeros_like(R['size'])
    fill = 0
    for sign in (-1, 1):
        sr, nr, _ = role_seq(R['dir'], R['size'], sign)
        isn = nd == sign
        rank = np.cumsum(isn, 1) - 1
        have = isn & (rank < nr[:, None])
        v = np.take_along_axis(sr, np.clip(rank, 0, 29), 1)
        size = np.where(have, v, size)
        lack = isn & ~have
        size = np.where(lack, D['size'], size)
        fill += int(lack.sum())
    return nd, size, fill / max(1, int((nd != 0).sum()))


def build(R, D, g):
    """input dict for group g (R = recipient rows, D = donor rows aligned to R)"""
    if g == 'NONE':
        return R, 0.0
    if g == 'ALL':
        return D, 0.0
    if g.startswith('ALL-'):   # donor input, recipient's own group g
        X, _ = build(D, R, g[4:])
        return X, 0.0
    S = dict(R)
    fill = 0.0
    if g in ('SRV', 'SIZES', 'SRV+', 'SIZES+STATS'):
        S['size'] = swap_role(R, D, -1)
    if g in ('CLI', 'SIZES', 'CLI+', 'SIZES+STATS'):
        S['size'] = swap_role(dict(R, size=S['size']), D, 1)
    for blk, fsc, phc in (('SRV+', FS_SRV, PH_SRV), ('CLI+', FS_CLI, PH_CLI)):
        if g == blk:   # the side's sizes + its byte / packet counts + its size histogram
            S['fs8'], S['phs'] = R['fs8'].copy(), R['phs'].copy()
            S['fs8'][:, fsc] = D['fs8'][:, fsc]
            S['phs'][:, phc] = D['phs'][:, phc]
    if g == 'SIZES+STATS':
        S['fs8'], S['er'], S['phs'], S['phi'] = D['fs8'], D['er'], D['phs'], D['phi']
    if g == 'DIR':
        S['dir'], S['size'], fill = swap_dir(R, D)
    if g == 'IPT':
        Lr, Ld = (R['dir'] != 0).sum(1), (D['dir'] != 0).sum(1)
        both = np.arange(30)[None, :] < np.minimum(Lr, Ld)[:, None]
        S['ipt'] = np.where(both, D['ipt'], R['ipt'])
    if g == 'FLOWSTATS':
        S['fs8'], S['er'] = D['fs8'], D['er']
    if g == 'PHIST':
        S['phs'], S['phi'] = D['phs'], D['phi']
    return S, fill


def run_pair(model, rec, don, c, seed, groups=GROUPS):
    """mean recall of class c on rec rows over NDRAW donor draws per group; level-1 subset too"""
    acc = {g: [] for g in groups}
    acc1 = {g: [] for g in groups}
    fills, levs = [], []
    for k in range(NDRAW):
        rng = np.random.default_rng(seed + k)
        j, lev = match(rec, don, rng)
        D = take(don, j)
        levs.append(lev)
        for g in groups:
            X, fill = build(rec, D, g)
            ok = model(X) == c
            acc[g].append(ok.mean())
            acc1[g].append(ok[lev == 1].mean() if (lev == 1).sum() >= 30 else np.nan)
            if g == 'DIR':
                fills.append(fill)
    lev = levs[0]
    return dict(n=int(len(lev)), lev1=float((lev == 1).mean()), lev2=float((lev == 2).mean()), lev3=float((lev == 3).mean()),
                n_lev1=int((lev == 1).sum()), R={g: float(np.mean(v)) for g, v in acc.items()},
                R_lev1={g: (float(np.nanmean(v)) if np.isfinite(v).any() else None) for g, v in acc1.items()},
                dir_filler_share=float(np.mean(fills)) if fills else None)


def shares(R, loss, key='R'):
    r = R[key]
    if r['NONE'] is None:
        return None
    gap = r['ALL'] - r['NONE']
    out = dict(gap=gap, loss=loss)
    out['share_of_gap'] = {g: (r[g] - r['NONE']) / gap for g in r if g not in ('NONE', 'ALL')} if gap >= 0.05 else None
    out['share_of_loss'] = {g: (r[g] - r['NONE']) / loss for g in r if g not in ('NONE', 'ALL')} if loss >= 0.05 else None
    return out


def pooled(recs, key='R', B=2000):
    recs = [r for r in recs if r['fwd'][key]['NONE'] is not None and r['fwd'][key]['ALL'] - r['fwd'][key]['NONE'] >= 0.05]
    if not recs:
        return None
    gs = [g for g in GROUPS if g not in ('NONE', 'ALL')]
    gain = np.array([[r['fwd'][key][g] - r['fwd'][key]['NONE'] for g in gs] for r in recs])
    gap = np.array([r['fwd'][key]['ALL'] - r['fwd'][key]['NONE'] for r in recs])
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(recs), len(recs))
        bs.append(gain[i].sum(0) / gap[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    per = gain / gap[:, None]
    dom = [SINGLE[int(np.argmax(per[i, [gs.index(g) for g in SINGLE]]))] for i in range(len(recs))]
    return dict(n_apps=len(recs), apps=[r['app'] for r in recs],
                pooled_share={g: float(gain[:, k].sum() / gap.sum()) for k, g in enumerate(gs)},
                ci95={g: [float(lo[k]), float(hi[k])] for k, g in enumerate(gs)},
                median_share={g: float(np.median(per[:, k])) for k, g in enumerate(gs)},
                n_apps_share_ge_0p5={g: int((per[:, k] >= 0.5).sum()) for k, g in enumerate(gs)},
                dominant_single_group=pd.Series(dom).value_counts().to_dict())


def analyze():
    steps, weeks = setup()
    model = Model()
    data = {w: dict(np.load(f'{CACHE}/W{w:02d}.npz', allow_pickle=True)) for w in weeks}
    agree = []
    for w, d in data.items():
        for k in KEYS:
            d[k] = d[k].astype(np.float64)
        d['pred'] = model(d)
        agree.append(((d['pred'] == d['stored_pred']).sum(), len(d['pred'])))
    res = dict(model='exps/cesnet_mm_repro_w16_nw2 (static week-16; stored preds results/inference/cesnet_mm_repro_w16_vanilla)',
               rows='10% evaluation sample (meta_full)', groups=GROUPS, ndraw=NDRAW,
               pred_agreement_with_stored=float(sum(a for a, _ in agree) / sum(n for _, n in agree)),
               definitions=dict(share_of_gap='(R_swap - R_none) / (R_all - R_none), recipients = post-step flows of the app',
                                share_of_loss='(R_swap - R_none) / (R_pre - R_post) on the same rows',
                                pooled='sum over apps (R_swap - R_none) / sum (R_all - R_none), apps with gap >= 0.05'))
    print('agreement', res['pred_agreement_with_stored'], flush=True)
    rng = np.random.default_rng(0)

    def rows(c, wk, cap=CAP):
        X = concat([take(data[w], data[w]['cls'] == c) for w in wk])
        if len(X['cls']) > cap:
            X = take(X, np.sort(rng.choice(len(X['cls']), cap, replace=False)))
        return X

    apps = []
    part = OUT.replace('.json', '_partial.json')
    done = {a['app']: a for a in json.load(open(part))} if os.path.exists(part) else {}
    for i, s in enumerate(steps):
        if s['app'] in done:
            apps.append(done[s['app']])
            continue
        c = s['c']
        P, Q = rows(c, s['pre_w']), rows(c, s['post_w'])
        Rpre, Rpost = float((P['pred'] == c).mean()), float((Q['pred'] == c).mean())
        a = dict(s, n_pre=len(P['cls']), n_post=len(Q['cls']), R_pre=Rpre, R_post=Rpost, loss=Rpre - Rpost)
        a['fwd'] = run_pair(model, Q, P, c, 100 * i)
        a['fwd_shares'] = shares(a['fwd'], Rpre - Rpost)
        a['fwd_shares_lev1'] = shares(a['fwd'], Rpre - Rpost, 'R_lev1')
        a['inject'] = run_pair(model, P, Q, c, 100 * i + 10, ['NONE', 'ALL'] + SINGLE + BLOCKS)
        r = a['inject']['R']
        a['inject_share'] = ({g: (r['NONE'] - r[g]) / (r['NONE'] - r['ALL']) for g in r if g not in ('NONE', 'ALL')}
                             if r['NONE'] - r['ALL'] >= 0.05 else None)
        sw = run_pair(model, Q, Q, c, 100 * i + 20, ['NONE', 'ALL'] + SINGLE)
        a['post_post_change_in_loss_units'] = {g: (sw['R'][g] - sw['R']['NONE']) / max(Rpre - Rpost, 1e-9) for g in sw['R']}
        # within-pre controls: (a) halves = random half of the pre flows <- the other half (no change by construction);
        # (b) temporal = last pre week <- first two pre weeks; valid only when the last pre week has not started to drop
        # (R_first2 - R_last < 0.2 x loss), since some steps begin inside the last pre week
        h = np.random.default_rng(100 * i + 29).permutation(len(P['cls']))
        Ph1, Ph2 = take(P, np.sort(h[:len(h) // 2])), take(P, np.sort(h[len(h) // 2:]))
        nl = run_pair(model, Ph2, Ph1, c, 100 * i + 29, ['NONE', 'ALL'] + SINGLE + BLOCKS)
        a['pre_null_halves'] = dict(n=nl['n'], R=nl['R'],
                                    change_in_loss_units={g: (nl['R'][g] - nl['R']['NONE']) / max(Rpre - Rpost, 1e-9) for g in nl['R']})
        Pa, Pb = rows(c, s['pre_w'][:2]), rows(c, s['pre_w'][2:])
        if len(Pa['cls']) >= 30 and len(Pb['cls']) >= 30:
            ra, rb = float((Pa['pred'] == c).mean()), float((Pb['pred'] == c).mean())
            nl = run_pair(model, Pb, Pa, c, 100 * i + 30, ['NONE', 'ALL'] + SINGLE + BLOCKS)
            a['pre_null'] = dict(n=nl['n'], R=nl['R'], R_first2=ra, R_last=rb, valid=bool(ra - rb < 0.2 * (Rpre - Rpost)),
                                 change_in_loss_units={g: (nl['R'][g] - nl['R']['NONE']) / max(Rpre - Rpost, 1e-9) for g in nl['R']})
        a['ctrl'] = []
        for k, cc in enumerate(s['ctrl']):
            Pc, Qc = rows(cc, s['pre_w']), rows(cc, s['post_w'])
            rc = run_pair(model, Qc, Pc, cc, 100 * i + 40 + k, ['NONE', 'ALL'] + SINGLE + BLOCKS)
            a['ctrl'].append(dict(c=cc, app=A6.A_NAMES.get(cc, str(cc)) if A6.A_NAMES else str(cc), n=rc['n'],
                                  R_pre=float((Pc['pred'] == cc).mean()), R_post=float((Qc['pred'] == cc).mean()), R=rc['R'],
                                  change={g: rc['R'][g] - rc['R']['NONE'] for g in rc['R']}))
        apps.append(a)
        jdump(apps, part)
        sh = a['fwd_shares']['share_of_gap']
        print(s['app'], s['half'], f"loss {a['loss']:.3f} gap {a['fwd_shares']['gap']:.3f} lev1 {a['fwd']['lev1']:.2f}",
              {g: round(v, 2) for g, v in sh.items()} if sh else None, flush=True)
    res['apps'] = apps
    res['pooled'] = {h: pooled([a for a in apps if h == 'all' or a['half'] == h]) for h in ('all', 'dev', 'confirm')}
    res['pooled_lev1'] = pooled(apps, 'R_lev1')
    res['pooled_by_p17_cls'] = {k: pooled([a for a in apps if (a['p17_cls'] == 'prefix') == (k == 'prefix')])
                                for k in ('prefix', 'not_prefix')}

    def ctrl_summary(vals):
        v = np.array(vals)
        return dict(n=len(v), mean=float(v.mean()), median=float(np.median(v)), mean_abs=float(np.abs(v).mean()))
    res['controls'] = dict(
        pre_null_halves_change_in_loss_units={g: ctrl_summary([a['pre_null_halves']['change_in_loss_units'][g] for a in apps])
                                              for g in ['ALL'] + SINGLE + BLOCKS},
        pre_null_temporal_change_in_loss_units={g: ctrl_summary([a['pre_null']['change_in_loss_units'][g] for a in apps
                                                                 if a.get('pre_null', {}).get('valid')])
                                                for g in ['ALL'] + SINGLE + BLOCKS},
        pre_null_temporal_invalid_apps=[a['app'] for a in apps if not a.get('pre_null', {}).get('valid')],
        post_post_change_in_loss_units={g: ctrl_summary([a['post_post_change_in_loss_units'][g] for a in apps])
                                        for g in ['ALL'] + SINGLE},
        nonstep_apps_recall_change={g: ctrl_summary([x['change'][g] for a in apps for x in a['ctrl']]) for g in ['ALL'] + SINGLE + BLOCKS},
        nonstep_apps_R_pre_minus_R_post=ctrl_summary([x['R_pre'] - x['R_post'] for a in apps for x in a['ctrl']]))
    jdump(res, OUT)
    print('wrote', OUT, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['extract', 'analyze'], required=True)
    ap.add_argument('--nproc', type=int, default=4)
    a = ap.parse_args()
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(A6.DATASET)
    A6.A_NAMES.update({v: k for k, v in n2i.items()})
    if a.stage == 'extract':
        extract(a.nproc)
    else:
        analyze()


if __name__ == '__main__':
    main()
