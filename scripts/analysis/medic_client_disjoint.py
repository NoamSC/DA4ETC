#!/usr/bin/env python
"""Client-disjoint MEDIC evaluation (TLS; reviewer item b1 / threat d3, N10_reviewers.md).

The emulated lab records sessions of real users of the same network, and those users' other flows are also scored. Here
every MEDIC number is re-scored on the evaluation rows whose client never appears in any recording that the week's
checkpoint was trained on, next to the same checkpoint on all evaluation rows, and next to the static model and the
weekly-retraining anchor on the SAME rows (gap closed on matched rows).

Client = lab_labels.WeekMeta client (SRC_IP; JA3 when SRC_IP is missing), the key the lab sessions are built on.
Masks for eval week w (eval rows = lab_labels_grid.eidx_dense(w), the rows of every R1 number):
  rec       client not in the recordings of the week-w bank (recording weeks <= w - lag)            [primary, the brief]
  rec_src   also not among the 150/app week-16 source rows of the bank
  rec_year  not in any recording of weeks 17-52 of that point (any checkpoint of the run)
Checkpoints are not stored by lab_labels_nettrain.py, so each (method, point, week) is retrained exactly as
lab_labels_nettrain.run does (same bank, seed, HP, source checkpoint; reuses its functions) and its eval-row predictions
are stored; the all-rows FQ of the retrain is checked against the stored points_net JSON.
Static = week-16 model (cesnet_mm_repro_w16_vanilla preds, raw argmax); anchor = corrected weekly retrain (anchor_prior
eval softmax, raw argmax); MEDIC = frozen week-16 prior (the R1 head prior). Macro-F1 = jr.macro_f1_all over 180 apps
(absent = 0, as R1); gap closed = (MEDIC - static) / (anchor - static) on FQ means (weeks 41-52) of the same rows.
Under absent = 0 every model's macro-F1 on a row set scales by n_present/180, so the gap closed is the same with a
present-apps macro. CI: paired client-cluster bootstrap (clients resampled within week, B=200, one draw shared by
every model, seed and row set), basic 95% intervals for the gap and for (row set - all rows).
Placebo split of the rec rows: seen (client in the bank) vs future_only (client recorded only in weeks >= w, so a
lab-type client the checkpoint never saw) vs rec_year (client never recorded).

RUN:  python scripts/analysis/medic_client_disjoint.py --tasks            (write the task list)
      python scripts/analysis/medic_client_disjoint.py --task i --stride n | --range a:b  (GPU; or SLURM_ARRAY_TASK_ID)
      python scripts/analysis/medic_client_disjoint.py --summary
OUT:  results/critics_repro/lab_labels/client_disjoint/medic_client_disjoint.json
      (cache: client_disjoint/preds/<tag>__<pid>__w<w>.npz, client_disjoint/tasks.json)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import lab_labels_grid as G                                    # noqa: E402 (sets env + paths)
import numpy as np                                             # noqa: E402

OUTD = G.BASE / 'client_disjoint'
PRED = OUTD / 'preds'
TASKS = OUTD / 'tasks.json'
OUT = OUTD / 'medic_client_disjoint.json'
N = G.N
PID = 'all_equal_K{K}_S{S}_I1_L1_client-asn-day_none_shipped_gnone_mp_s{s}'
# (label, method, epoch_mult, K, S, seeds): R1 rows
POINTS = [('ft16_K5_S1', 'ft', 2.0, 5, 1, (0, 1, 2)),           # full fine-tune 16 ep, ~900 labels/wk (R1 0.782)
          ('ft8_K5_S1', 'ft', 1.0, 5, 1, (0, 1, 2)),            # full fine-tune 8 ep (R6 MEDIC 0.785)
          ('scratch_K1000_S4', 'scratch', 1.0, 1000, 4, (0, 1, 2))]   # headline 88% (R1 0.8802)
ANCHOR = G.BASE / 'anchor_prior'
STATIC = ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'


def tag_of(method, em):
    import lab_labels_nettrain as NT
    return NT.run_tag(method, em)


def all_tasks():
    t = []
    for _, method, em, K, S, seeds in POINTS:
        for s in seeds:
            for w in G.FQ_WEEKS:
                t.append([method, em, PID.format(K=K, S=S, s=s), w])
    return t


# ----------------------------------------------------------------------------- GPU: retrain one week, store preds
_CTX = {}


def ctx_sel(pid):
    if pid not in _CTX:
        _CTX.clear()
        ctx = G.Ctx(pool='dense')
        entry = G.build_grid()[pid]
        rec, wlog = G.select(ctx, entry['cfg'], entry['seed'], G.ALL_WEEKS)
        _CTX[pid] = (ctx, entry, rec, wlog)
    return _CTX[pid]


def run_task(method, em, pid, w, device):
    import torch
    import lab_labels_nettrain as NT
    tag = tag_of(method, em)
    out = PRED / f'{tag}__{pid}__w{w}.npz'
    if out.exists():
        print('exists', out); return
    ctx, entry, rec, _ = ctx_sel(pid)
    cfg, seed = entry['cfg'], entry['seed']
    NT.HP[method] = dict(NT.BASE_HP[method], epochs=int(round(NT.BASE_HP[method]['epochs'] * em)))
    t0 = time.time()
    e16 = G.eidx_dense(G.REF)
    spec, held = G.bank_spec(ctx, cfg, rec, w)
    parts = [(u, e16[r] if l is None else r) for u, r, l in spec]
    ppi, fs, y = NT.gather(parts)
    model = NT.fresh_model(device, seed) if method == 'scratch' else NT.load_source(device)
    model = model.to(device)
    hist = NT.train(model, method, ppi, fs, y, device, seed)
    ev = G.eidx_dense(w)
    ev = ev[~np.isin(ev, held)]
    ep, ef, ey = NT.gather([(w, ev)])
    lg = NT.logits_of(model, ep, ef, device)
    ls = torch.log_softmax(torch.from_numpy(lg), 1).numpy()
    pis = (np.bincount(y, minlength=N) + 1e-6) / (len(y) + N * 1e-6)
    p16 = np.bincount(G.lab(G.REF), minlength=N).astype(float); p16 /= p16.sum()
    p_none = ls.argmax(1)
    p_frz = (ls + np.log(np.clip(p16, 1e-12, None)) - np.log(pis)).argmax(1)
    import joint_repair_allflagged as jr
    f1 = {'none': float(jr.macro_f1_all(ey, p_none, np.arange(N))),
          'w16_frozen': float(jr.macro_f1_all(ey, p_frz, np.arange(N)))}
    PRED.mkdir(parents=True, exist_ok=True)
    tmp = PRED / f'.{out.stem}.tmp.npz'
    np.savez_compressed(tmp, ev=ev, y=ey, pred_none=p_none.astype(np.int16), pred_w16_frozen=p_frz.astype(np.int16),
                        stats=json.dumps(dict(bank=int(len(y)), epochs=len(hist), f1=f1, hp=NT.HP[method],
                                              sec=round(time.time() - t0, 1), hist=hist)))
    os.replace(tmp, out)
    print(f'[{tag} {pid[:40]} w{w}] bank={len(y)} F1 frozen={f1["w16_frozen"]:.4f} none={f1["none"]:.4f} '
          f'({time.time() - t0:.0f}s)', flush=True)
    del model
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- summary
def counts(y, p, wt=None):
    """tp, fp, fn per class (weighted)."""
    wt = np.ones(len(y)) if wt is None else wt
    tp = np.bincount(y[p == y], weights=wt[p == y], minlength=N)
    pc = np.bincount(p, weights=wt, minlength=N)
    tc = np.bincount(y, weights=wt, minlength=N)
    return tp, pc - tp, tc - tp


def mf1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return float(np.mean(np.where(tp > 0, 2 * tp / np.where(d > 0, d, 1), 0.0)))


def week_masks(ctx, cfg, rec, w, ev, year_clients):
    m = ctx.meta[w]
    cl = m.client_str[ev]
    spec, _ = G.bank_spec(ctx, cfg, rec, w)
    rc, sc = set(), set()
    e16 = G.eidx_dense(G.REF)
    for u, r, l in spec:
        if l is None:
            sc.update(ctx.meta[G.REF].client_str[e16[r]].tolist())
        else:
            rc.update(ctx.meta[u].client_str[r].tolist())
    in_rec = np.isin(cl, np.array(sorted(rc))) if rc else np.zeros(len(cl), bool)
    in_src = np.isin(cl, np.array(sorted(sc))) if sc else np.zeros(len(cl), bool)
    in_year = np.isin(cl, year_clients)
    return dict(all=np.ones(len(ev), bool), rec=~in_rec, rec_src=~(in_rec | in_src), rec_year=~in_year), cl, \
        dict(n_rec_clients=len(rc), n_src_clients=len(sc))


def summary(B=200):
    import torch                                          # noqa: F401 (lab_labels_nettrain import chain)
    res = dict(points={}, protocol=__doc__.split('RUN:')[0].strip())
    p16_static = {}
    anchor = {}
    for w in G.FQ_WEEKS:
        st = np.load(STATIC / f'WEEK-2022-{w:02d}.npz')
        ev = st['embedding_indices']
        assert np.array_equal(ev, G.eidx_dense(w))
        p16_static[w] = st['pred_labels'][ev].astype(np.int64)
        a = np.load(ANCHOR / f'WEEK-2022-{w:02d}_evalsoftmax.npz')
        assert np.array_equal(a['true_labels'], st['true_labels'][ev])
        anchor[w] = a['softmax'].astype(np.float32).argmax(1)
    ctx = None
    for label, method, em, K, S, seeds in POINTS:
        tag = tag_of(method, em)
        P = {}
        for s in seeds:
            pid = PID.format(K=K, S=S, s=s)
            files = [PRED / f'{tag}__{pid}__w{w}.npz' for w in G.FQ_WEEKS]
            have = [f.exists() for f in files]
            if ctx is None:
                ctx = G.Ctx(pool='dense')
            entry = G.build_grid()[pid]
            rec, wlog = G.select(ctx, entry['cfg'], entry['seed'], G.ALL_WEEKS)
            year_cl = np.array(sorted(set().union(*[set(ctx.meta[u].client_str[r].tolist())
                                                     for u, (r, l) in rec.items() if len(r)])))
            stored = json.load(open(G.BASE / 'points_net' / f'{tag}__{pid}.json'))
            per = {}
            for w, f in zip(G.FQ_WEEKS, files):
                ev = G.eidx_dense(w)
                y = G.lab_dense(w)[ev]
                masks, cl, nc = week_masks(ctx, entry['cfg'], rec, w, ev, year_cl)
                d = dict(y=y, cl=cl, masks=masks, nc=nc, static=p16_static[w], anchor=anchor[w])
                if f.exists():
                    z = np.load(f)
                    assert np.array_equal(z['ev'], ev) and np.array_equal(z['y'], y)
                    d['medic'] = z['pred_w16_frozen'].astype(np.int64)
                    d['stats'] = json.loads(str(z['stats']))
                    d['stored_f1'] = stored['per_week_by_prior'][str(w)]['w16_frozen']
                per[w] = d
            rw = [u for u in rec if len(rec[u][0])]
            lab_stats = dict(
                sessions_no_client_limit_share=float(sum(wlog[u]['widened_l2'] for u in rw) /
                                                     max(1, sum(wlog[u]['sessions'] for u in rw))),
                recorded_share_of_week_pool=float(np.mean([len(rec[u][0]) / len(ctx.meta[u].labels) for u in rw])),
                recorded_clients_per_week=float(np.mean([len(np.unique(ctx.meta[u].client[rec[u][0]])) for u in rw])),
                pool_clients_per_week=float(np.mean([len(ctx.meta[u].client_vocab) for u in rw])))
            P[s] = dict(per=per, complete=all(have), n_weeks=int(sum(have)), lab_stats=lab_stats,
                        stored_fq=stored['fq_by_prior']['w16_frozen'],
                        labels_per_week=stored['labels_per_week'])
        res['points'][label] = score_point(P, B)
        res['points'][label].update(method=tag, K=K, S=S, seeds=list(seeds))
        print(label, json.dumps({k: v for k, v in res['points'][label].items() if k != 'per_seed'}, indent=1), flush=True)
    OUTD.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(str(OUT) + '.tmp', 'w'), indent=1)
    os.replace(str(OUT) + '.tmp', OUT)
    print('->', OUT)


MASKS = ('all', 'rec', 'rec_src', 'rec_year', 'seen', 'future_only')


def score_point(P, B):
    """Per seed: FQ of static / anchor / MEDIC and gap closed on each row set. Seed mean + paired client-cluster
    bootstrap: clients of week w resampled once per draw (eval rows and clients are the same for every seed), so every
    model, seed and row set shares the draw; basic (bias-corrected) 95% intervals for the gap and for row set - all."""
    seeds = sorted(P)
    done = [s for s in seeds if P[s]['complete']]
    out = dict(seeds_complete=done, per_seed={})
    for s in seeds:
        per = P[s]['per']
        for w in G.FQ_WEEKS:                                   # placebo split of the client-disjoint rows
            m = per[w]['masks']
            m['seen'] = ~m['rec']                              # client in the week-w bank's recordings
            m['future_only'] = m['rec'] & ~m['rec_year']       # recorded only in weeks >= w (unseen, lab-type client)
        r = dict(stored_fq_all=P[s]['stored_fq'], labels_per_week=P[s]['labels_per_week'], weeks_done=P[s]['n_weeks'],
                 lab=P[s]['lab_stats'])
        for mk in MASKS:
            n = [int(per[w]['masks'][mk].sum()) for w in G.FQ_WEEKS]
            row = dict(n_rows_per_week_mean=float(np.mean(n)), n_rows_total=int(np.sum(n)),
                       share_rows=float(np.sum(n) / sum(len(per[w]['y']) for w in G.FQ_WEEKS)),
                       n_clients_total=int(sum(len(np.unique(per[w]['cl'][per[w]['masks'][mk]])) for w in G.FQ_WEEKS)),
                       n_apps_present_mean=float(np.mean([len(np.unique(per[w]['y'][per[w]['masks'][mk]]))
                                                          for w in G.FQ_WEEKS])))
            for mod in ('static', 'anchor', 'medic'):
                if mod == 'medic' and not P[s]['complete']:
                    continue
                f = [mf1(*counts(per[w]['y'][per[w]['masks'][mk]], per[w][mod][per[w]['masks'][mk]]))
                     for w in G.FQ_WEEKS]
                row[f'fq_{mod}'] = float(np.mean(f))
            if 'fq_medic' in row:
                row['gap_closed'] = (row['fq_medic'] - row['fq_static']) / (row['fq_anchor'] - row['fq_static'])
            r[mk] = row
        if P[s]['complete']:
            r['retrain_fq_all_vs_stored'] = [r['all']['fq_medic'], P[s]['stored_fq']]
        r['n_rec_clients_mean'] = float(np.mean([per[w]['nc']['n_rec_clients'] for w in G.FQ_WEEKS]))
        out['per_seed'][str(s)] = r
    if not done:
        return out
    for mk in MASKS:
        vals = {k: float(np.mean([out['per_seed'][str(s)][mk][k] for s in done]))
                for k in ('fq_static', 'fq_anchor', 'fq_medic', 'n_rows_total', 'share_rows', 'n_apps_present_mean')}
        vals['gap_closed'] = (vals['fq_medic'] - vals['fq_static']) / (vals['fq_anchor'] - vals['fq_static'])
        vals['gap_closed_per_seed'] = [out['per_seed'][str(s)][mk]['gap_closed'] for s in done]
        out[mk] = vals
    rng = np.random.default_rng(0)
    inv = {w: np.unique(P[done[0]]['per'][w]['cl'], return_inverse=True) for w in G.FQ_WEEKS}
    draws = {mk: [] for mk in MASKS}
    for _ in range(B):
        acc = {mk: {'static': [], 'anchor': [], 'medic': []} for mk in MASKS}
        for w in G.FQ_WEEKS:
            u, iv = inv[w]
            wt = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[iv].astype(float)
            for s in done:
                d = P[s]['per'][w]
                for mk in MASKS:
                    msk = d['masks'][mk]
                    for mod in ('static', 'anchor', 'medic'):
                        acc[mk][mod].append(mf1(*counts(d['y'][msk], d[mod][msk], wt[msk])))
        for mk in MASKS:
            S_, A_, M_ = (np.mean(acc[mk][k]) for k in ('static', 'anchor', 'medic'))
            draws[mk].append((M_ - S_) / (A_ - S_))
    ga = np.array(draws['all'])
    for mk in MASKS:
        g, th = np.array(draws[mk]), out[mk]['gap_closed']
        out[mk]['gap_closed_ci95_basic'] = [float(2 * th - np.percentile(g, 97.5)), float(2 * th - np.percentile(g, 2.5))]
        out[mk]['gap_closed_boot_mean'] = float(g.mean())
        d, thd = g - ga, th - out['all']['gap_closed']
        out[mk]['minus_all'] = float(thd)
        out[mk]['minus_all_ci95_basic'] = [float(2 * thd - np.percentile(d, 97.5)), float(2 * thd - np.percentile(d, 2.5))]
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', action='store_true')
    ap.add_argument('--task', type=int, default=None)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--range', help='a:b, run tasks a..b-1 (one process keeps one Ctx + selection per point)')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--B', type=int, default=200)
    a = ap.parse_args()
    if a.tasks:
        OUTD.mkdir(parents=True, exist_ok=True)
        json.dump(all_tasks(), open(TASKS, 'w'), indent=0)
        print(len(all_tasks()), 'tasks ->', TASKS)
    elif a.summary:
        summary(a.B)
    else:
        import torch
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        tl = json.load(open(TASKS))
        if a.range:
            lo, hi = (int(x) for x in a.range.split(':'))
            todo = tl[lo:hi]
        else:
            i = a.task if a.task is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
            todo = tl[i::a.stride]
        for method, em, pid, w in todo:
            run_task(method, em, pid, w, dev)
