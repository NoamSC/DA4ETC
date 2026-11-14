#!/usr/bin/env python
"""IMC27 review 2026-11-03: is BBSE better than the frozen source prior once its validation rows are held out?

The shipped repairs estimate BBSE's confusion matrix on source-week rows that are largely in the head's training bank
(TLS: the 10% source sample has <= 150 rows for 125 of 179 apps, so the 150-row bank takes all of them and the 80 BBSE
rows are training rows; QUIC: 40% overlap). An in-sample confusion matrix is near-diagonal, so BBSE collapses towards the
head's predicted target marginal. This script re-scores the same comparison with held-out BBSE rows.

TLS (--part tls; GPU): the R1 refit points (all apps, equal split, lab sessions client x ASN x day, dense pool, GPU head,
lag 1; K = 5 / 100 / 1000, S = 1; seeds 0-2 as R1) are refit exactly as lab_labels_grid.run_point does (same selection,
bank and head; checked against the stored per-week values). Held-out BBSE rows: 80 per app (rng 7) from the week-16 rows of
the 10% test sample that are NOT in the standard sample (the bank and the shipped BBSE rows are standard rows; no recording
comes from week 16). Their embeddings come from the dense cache (float16; predictions identical to the standard cache).
QUIC (--part quic; CPU): b1_repair's refit head (balanced LR) with a disjoint source split of the 2024-W41 pool: BBSE rows
first (80 per app, at most a third of the app's rows; rng 7), bank 150 per app from the rest. The head is refit (so it
differs slightly from R4's); every prior is scored on that same head, incl. BBSE with the shipped validation draw.
Priors (target prior pi_t, source prior pi_s): none; frozen source prior; BBSE as shipped (in-sample rows); BBSE held out;
BBSE corrected ('bbse_fixed', held-out rows; review 2026-11-05): the shipped estimators multiply the solution of C q = mu by the
validation class mix and clip it at 0, which deletes apps; the corrected one uses q directly, floored at 1e-3; oracle true target
prior (diagnostic only). Network rows (--part net) predate the correction and carry the shipped/held-out variants only. pi_s = bank counts (TLS convention) and uniform (QUIC convention, R4).

TLS network heads (--part net; GPU, one SLURM array task per method x K x seed x FQ week): the R1 network rows (full fine-tune
16 epochs = lab_labels_nettrain 'ft' x2, retrain from scratch 30 epochs) retrained as lab_labels_nettrain.run does (no saved
weights exist), then scored with the shipped and the held-out BBSE rows on the same model (paired; retraining is not bit-exact,
so the shipped values are reproduced only approximately: 'check').

Output: results/anatomy/paper/p7_bbse_heldout.json (one key per part x K), p7_bbse_heldout_net.json (one key per network task),
figs/anatomy/paper/tab_bbse_heldout.md (both).
Run: python scripts/anatomy/p7_bbse_heldout.py --part tls | --part quic --K 5 | --part quic --K 1000000
     sbatch --array=0-71 anat_gpu.slurm scripts/anatomy/p7_bbse_heldout.py --part net   (task id from SLURM_ARRAY_TASK_ID)
"""
import argparse
import fcntl
import json
import os
import sys
import time

import numpy as np

# GPU nodes here do not cgroup-isolate devices: use only the allocated one (as slurm_files/lab_labels/gpu_*.slurm)
if not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('SLURM_JOB_GPUS'):
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['SLURM_JOB_GPUS']

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
sys.path.insert(0, f'{ROOT}/scripts/analysis')
sys.path.insert(0, ROOT)
OUTJ = f'{ROOT}/results/anatomy/paper/p7_bbse_heldout.json'
OUTJ_NET = f'{ROOT}/results/anatomy/paper/p7_bbse_heldout_net.json'   # network tasks (array jobs) write here
OUTT = f'{ROOT}/figs/anatomy/paper/tab_bbse_heldout.md'
NVAL = 80
N_TLS = 180


def save(key, rec, path=OUTJ):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(OUTJ + '.lock', 'w') as lk:                   # one lock for both files and the table
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.load(open(path)) if os.path.exists(path) else {}
        res[key] = rec
        tmp = path + '.tmp'
        json.dump(res, open(tmp, 'w'), indent=1)
        os.replace(tmp, path)
        allr = {}
        for f in (OUTJ, OUTJ_NET):
            if os.path.exists(f):
                allr.update(json.load(open(f)))
        table(allr)


def summarize(per_week):
    keys = next(iter(per_week.values()))['f1'].keys()
    return {k: float(np.mean([v['f1'][k] for v in per_week.values()])) for k in keys}


def bbse_fixed(pv, yv, pt, N, floor=1e-3):
    """BBSE with the conditional confusion matrix C[k, j] = P(pred = k | y = j) on the validation rows and the target prediction
    marginal mu: C q = mu gives the target prior q itself. A class without validation rows gets an identity column. q is
    clipped at `floor` (not 0, which would remove the class from every prediction) and renormalized."""
    C = np.zeros((N, N))
    np.add.at(C, (pv, yv), 1.0)
    col = C.sum(0)
    C[:, col > 0] /= col[col > 0]
    C[np.flatnonzero(col == 0), np.flatnonzero(col == 0)] = 1.0
    mu = np.bincount(pt, minlength=N)[:N] / max(len(pt), 1)
    q = np.clip(np.linalg.lstsq(C, mu, rcond=None)[0], floor, None)
    return q / q.sum()


# ----------------------------------------------------------------------------- TLS
def heldout_rows(G):
    """80 per app (rng 7) of the week-16 dense-pool rows outside the standard sample (bank + shipped BBSE rows are standard)."""
    yd = G.lab_dense(G.REF)
    free = np.ones(len(yd), bool)
    free[G.eidx_dense(G.REF)] = False
    rng = np.random.default_rng(7)
    hv = []
    for c in np.unique(yd):
        ii = np.flatnonzero(free & (yd == c))
        hv.append(ii[rng.choice(len(ii), min(NVAL, len(ii)), replace=False)])
    return np.sort(np.concatenate(hv))


def tls(seeds, Ks):
    import lab_labels_grid as G
    import labelprior_repair as LP
    from sklearn.linear_model import LogisticRegression
    pts = G.build_grid()
    ctx = G.Ctx(pool='dense')
    hv = heldout_rows(G)
    Xh, yh = np.asarray(G.emb_dense(G.REF)[hv], np.float64), G.lab_dense(G.REF)[hv]
    Xin, yin = np.asarray(G.emb(G.REF)[ctx.val_rows], np.float64), G.lab(G.REF)[ctx.val_rows]
    p16 = np.bincount(G.lab(G.REF), minlength=G.N).astype(float)
    p16 /= p16.sum()
    uni = np.full(G.N, 1.0 / G.N)
    print('held-out BBSE rows', len(hv), 'apps', len(np.unique(yh)), '; shipped rows', len(yin), flush=True)
    for K in Ks:
        per_seed = {}
        for s in seeds:
            pid = f'all_equal_K{K}_S1_I1_L1_client-asn-day_none_shipped_gnone_mp_s{s}'
            orig = json.load(open(f'{G.BASE}/points_dense_gpu/{pid}.json'))
            cfg, seed = pts[pid]['cfg'], pts[pid]['seed']
            rec, _ = G.select(ctx, cfg, seed, orig['weeks'])
            assert G.REF not in rec, 'a week-16 recording would overlap the held-out rows'
            pw, t0 = {}, time.time()
            for w in orig['weeks']:
                spec, held = G.bank_spec(ctx, cfg, rec, w)
                r = G.fit_week(w, spec, held, G.head_of(cfg), ctx.val_rows, G.N, 'gpu', ctx.pool,
                               cfg.get('maxit', G.MAXIT), return_clf=True)
                cls, coef, icpt = r[7]
                clf = LogisticRegression(C=1.0, class_weight='balanced', solver='lbfgs')
                clf.classes_, clf.coef_, clf.intercept_, clf.n_features_in_ = cls, coef, icpt, coef.shape[1]
                yb = np.concatenate([G.lab(u)[np.sort(rr)] if l is None else l for u, rr, l in spec])
                em = np.ones(len(G.lab(w)), bool)                   # eval rows exactly as fit_week (dense pool)
                em[np.isin(G.eidx_dense(w), held)] = False
                ev = np.flatnonzero(em)
                Xe, ye = np.asarray(G.emb(w)[ev], np.float64), G.lab(w)[ev]
                pis = LP._prior_from_counts(np.bincount(yb, minlength=G.N), eps=1e-6)
                ci = cls.astype(int)
                b_in = LP.bbse_target_prior(clf, Xin, yin, Xe, ci)
                b_ho = LP.bbse_target_prior(clf, Xh, yh, Xe, ci)
                b_fx = bbse_fixed(clf.predict(Xh).astype(int), yh, clf.predict(Xe).astype(int), G.N)
                tt = np.bincount(ye, minlength=G.N).astype(float)
                f = {'none': LP.eval_with_prior(clf, Xe, ye)}
                for sname, ps in (('', pis), ('_unif_s', uni)):
                    for pname, pt in (('frozen', p16), ('bbse_shipped', b_in), ('bbse_heldout', b_ho), ('bbse_fixed', b_fx),
                                      ('oracle', tt / tt.sum())):
                        f[pname + sname] = LP.eval_with_prior(clf, Xe, ye, pi_t=pt, pi_s=ps)
                ref = orig['per_week_by_prior'][str(w)]
                pw[str(w)] = dict(f1=f, check=dict(frozen=f['frozen'] - ref['w16_frozen'], bbse=f['bbse_shipped'] - ref['bbse'],
                                                   in_run=f['bbse_shipped'] - r[6]['bbse']))
            mx = max(abs(v['check'][k]) for v in pw.values() for k in v['check'])
            per_seed[s] = dict(fq=summarize(pw), max_abs_check=mx, per_week=pw, sec=round(time.time() - t0))
            print(f'TLS K{K} s{s}', {k: round(v, 4) for k, v in per_seed[s]['fq'].items()}, 'check', mx, flush=True)
        fq = {k: float(np.mean([per_seed[s]['fq'][k] for s in seeds])) for k in per_seed[seeds[0]]['fq']}
        save(f'tls_K{K}', dict(dataset='TLS', K=K, seeds=list(seeds), labels_per_week=orig['labels_per_week'],
                               primary_pi_s='bank counts', n_heldout_rows=int(len(hv)), fq=fq,
                               fq_seed_std={k: float(np.std([per_seed[s]['fq'][k] for s in seeds])) for k in fq},
                               per_seed=per_seed))


# ----------------------------------------------------------------------------- TLS network heads
NET_METHODS = [('ft', 2.0, 'ft_ep16'), ('scratch', 1.0, 'scratch')]      # (nettrain method, epoch_mult, stored tag)


def net_tasks(seeds=(0,)):
    import lab_labels_grid as G
    return [(m, em, tag, K, s, w) for m, em, tag in NET_METHODS for K in (5, 100, 1000) for s in seeds for w in G.FQ_WEEKS]


def net(task):
    import torch
    import lab_labels_grid as G
    import lab_labels_nettrain as NT
    import joint_repair_allflagged as jr
    method, em, tag, K, seed, w = net_tasks()[task]
    key = f'net_{tag}_K{K}_s{seed}_w{w}'
    if os.path.exists(OUTJ_NET) and key in json.load(open(OUTJ_NET)):
        print('exists', key); return
    pid = f'all_equal_K{K}_S1_I1_L1_client-asn-day_none_shipped_gnone_mp_s{seed}'
    cfg, sd = G.build_grid()[pid]['cfg'], G.build_grid()[pid]['seed']
    NT.HP[method] = dict(NT.BASE_HP[method], epochs=int(round(NT.BASE_HP[method]['epochs'] * em)))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    ctx = G.Ctx(pool='dense')
    rec, _ = G.select(ctx, cfg, sd, G.ALL_WEEKS)                           # as NT.run
    assert G.REF not in rec
    e16 = G.eidx_dense(G.REF)
    vp, vf, vy = NT.gather([(G.REF, e16[ctx.val_rows])])                  # shipped BBSE rows
    hp_, hf_, hy_ = NT.gather([(G.REF, heldout_rows(G))])                 # held-out BBSE rows
    spec, held = G.bank_spec(ctx, cfg, rec, w)
    ppi, fs, y = NT.gather([(u, e16[r] if l is None else r) for u, r, l in spec])
    model = (NT.fresh_model(dev, sd) if method == 'scratch' else NT.load_source(dev)).to(dev)
    hist = NT.train(model, method, ppi, fs, y, dev, sd)
    ev = G.eidx_dense(w)
    ev = ev[~np.isin(ev, held)]
    ep, ef, ey = NT.gather([(w, ev)])
    lg = NT.logits_of(model, ep, ef, dev)
    f = NT.f1_priors(lg, ey, y, NT.logits_of(model, vp, vf, dev), vy)
    fh = NT.f1_priors(lg, ey, y, NT.logits_of(model, hp_, hf_, dev), hy_)
    ls = torch.log_softmax(torch.from_numpy(lg), 1).numpy()
    tt = np.bincount(ey, minlength=N_TLS).astype(float)
    pis = (np.bincount(y, minlength=N_TLS) + 1e-6) / (len(y) + N_TLS * 1e-6)
    lt = np.log(np.clip(tt / tt.sum(), 1e-12, None))
    rename = {'w16_frozen': 'frozen', 'bbse': 'bbse_shipped', 'w16_frozen_unif_s': 'frozen_unif_s', 'bbse_unif_s': 'bbse_shipped_unif_s'}
    out = {rename.get(k, k): v for k, v in f.items()}
    out.update(bbse_heldout=fh['bbse'], bbse_heldout_unif_s=fh['bbse_unif_s'],
               oracle=float(jr.macro_f1_all(ey, (ls + lt - np.log(pis)).argmax(1), np.arange(N_TLS))),
               oracle_unif_s=float(jr.macro_f1_all(ey, (ls + lt).argmax(1), np.arange(N_TLS))))
    ref = json.load(open(f'{G.BASE}/points_net/{tag}__{pid}.json'))['per_week_by_prior'][str(w)]
    save(key, path=OUTJ_NET, rec=dict(dataset='TLS-net', method=tag, K=K, seed=seed, week=w, f1=out, bank=int(len(y)), epochs=len(hist),
                   check_vs_stored=dict(frozen=out['frozen'] - ref['w16_frozen'], bbse=out['bbse_shipped'] - ref['bbse']),
                   sec=round(time.time() - t0)))
    print(key, {k: round(v, 4) for k, v in out.items()}, flush=True)


# ----------------------------------------------------------------------------- QUIC
def quic(K, seeds, n_jobs):
    from joblib import Parallel, delayed
    import b1_repair as R
    classes, fwd, fq = R.meta_info()
    N = len(classes)
    src = R.load_pool(R.SRC)
    rng = np.random.default_rng(7)
    val_rows, bank_rows = [], []
    for c in np.unique(src['lab']):
        ii = np.flatnonzero(src['lab'] == c)
        ii = ii[rng.permutation(len(ii))]
        nv = min(NVAL, len(ii) // 3)
        val_rows.append(ii[:nv])
        bank_rows.append(ii[nv:nv + 150])
    val_rows, bank_rows = np.concatenate(val_rows), np.concatenate(bank_rows)
    assert not np.intersect1d(val_rows, bank_rows).size
    ship_val = R.src_val_rows(src['lab'], N)[1]                 # the shipped BBSE draw (overlaps the bank)
    p_src = np.bincount(src['lab'], minlength=N)[:N] / len(src['lab'])
    Xv = {'heldout': src['emb'][val_rows].astype(np.float64), 'shipped': src['emb'][ship_val].astype(np.float64)}
    yv = {'heldout': src['lab'][val_rows], 'shipped': src['lab'][ship_val]}
    pools = {w: R.load_pool(w) for w in fwd}

    def week(w, X, y, ev):
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=200, C=1.0, class_weight='balanced', solver='lbfgs', n_jobs=1).fit(X, y)
        cls = clf.classes_.astype(int)

        def logp(A):
            lp = np.full((len(A), N), -1e9)
            lp[:, cls] = clf.predict_log_proba(A)
            return lp
        lpe = logp(ev['X'])
        pt = lpe.argmax(1)
        tt = np.bincount(ev['y'], minlength=N)[:N].astype(float)
        pri = {'frozen': p_src, 'oracle': tt / tt.sum()}
        for v in ('shipped', 'heldout'):
            pri['bbse_' + v] = R.bbse_prior(logp(Xv[v]).argmax(1), yv[v], pt, N)
        pri['bbse_fixed'] = bbse_fixed(logp(Xv['heldout']).argmax(1), yv['heldout'], pt, N)
        pis = np.bincount(y, minlength=N)[:N] + 1e-6
        f = {'none': R.macro_f1(ev['y'], pt, N)}
        for sname, ps in (('', pis / pis.sum()), ('_unif_s', np.full(N, 1.0 / N))):
            for pname, p in pri.items():
                adj = lpe + np.log(np.clip(p, 1e-12, None))[None, :] - np.log(np.clip(ps, 1e-12, None))[None, :]
                f[pname + sname] = R.macro_f1(ev['y'], adj.argmax(1), N)
        return w, dict(f1=f, bank=int(len(y)))

    per_seed = {}
    for seed in seeds:
        rec, log = R.record(fwd, N, K, 1, seed)
        jobs = []
        for w in fq:
            k = fwd.index(w)
            X = np.vstack([src['emb'][bank_rows]] + [pools[u]['emb'][rec[u]] for u in fwd[:k] if len(rec[u])]).astype(np.float64)
            y = np.concatenate([src['lab'][bank_rows]] + [pools[u]['lab'][rec[u]] for u in fwd[:k] if len(rec[u])])
            jobs.append((w, X, y, dict(X=pools[w]['emb'].astype(np.float64), y=pools[w]['lab'])))
        t0 = time.time()
        res = Parallel(n_jobs=n_jobs)(delayed(week)(*j) for j in jobs)
        pw = {w: r for w, r in res}
        per_seed[seed] = dict(fq=summarize(pw), per_week=pw, sec=round(time.time() - t0),
                              labels_per_week=float(np.mean([v['obtained'] for v in log.values()])))
        print(f'QUIC K{K} seed{seed}', {k: round(v, 4) for k, v in per_seed[seed]['fq'].items()}, flush=True)
    fqm = {k: float(np.mean([per_seed[s]['fq'][k] for s in seeds])) for k in per_seed[seeds[0]]['fq']}
    save(f'quic_K{K}', dict(dataset='QUIC', K=K, seeds=list(seeds), labels_per_week=per_seed[seeds[0]]['labels_per_week'],
                            primary_pi_s='uniform (class-balanced head, R4)', n_heldout_rows=int(len(val_rows)),
                            n_bank_source_rows=int(len(bank_rows)), fq=fqm,
                            fq_seed_std={k: float(np.std([per_seed[s]['fq'][k] for s in seeds])) for k in fqm},
                            per_seed=per_seed))


def table(res):
    L = ['# BBSE with held-out validation rows vs the frozen source prior (auto-generated by scripts/anatomy/p7_bbse_heldout.py)', '',
         'FQ macro-F1 (TLS weeks 41-52; QUIC last 12 used weeks), mean over seeds. "shipped" = BBSE rows as in the repair runs',
         '(largely inside the training bank); "held out" = BBSE rows disjoint from the bank. Oracle = true target prior (not deployable).',
         'TLS rows use the shipped heads (pi_s = bank counts, as R1); QUIC rows refit the head on a disjoint split (pi_s uniform, as R4).', '',
         'BBSE corrected = held-out rows, q = C^-1 mu used directly, floored at 1e-3 (the shipped estimator clips at 0 and deletes apps).', '',
         '| dataset | K (labels/wk) | seeds | none | frozen source prior | BBSE shipped | BBSE held out | BBSE corrected | corrected - frozen | oracle |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for key in sorted((k for k in res if not k.startswith('net_')), key=lambda k: (k.split('_')[0], int(k.split('K')[1]))):
        r = res[key]
        s = '' if r['dataset'] == 'TLS' else '_unif_s'
        f = r['fq']
        fx = f.get('bbse_fixed' + s)
        fx_s, dx_s = ('–', '–') if fx is None else (f'{fx:.4f}', f"{fx - f['frozen' + s]:+.4f}")
        L.append(f"| {r['dataset']} | {r['K']} ({r['labels_per_week']:,.0f}) | {len(r['seeds'])} | {f['none']:.4f} | {f['frozen' + s]:.4f} | "
                 f"{f['bbse_shipped' + s]:.4f} | {f['bbse_heldout' + s]:.4f} | {fx_s} | {dx_s} | {f['oracle' + s]:.4f} |")
    grp = {}
    for k, r in res.items():
        if k.startswith('net_'):
            grp.setdefault((r['method'], r['K']), {}).setdefault(r['seed'], {})[r['week']] = r['f1']
    if grp:
        L += ['', 'TLS network heads (retrained; pi_s = bank counts, as R1). Rows only for seeds with all 12 FQ weeks done.', '',
              '| head | K | seeds | none | frozen source prior | BBSE shipped | BBSE held out | held out - frozen | oracle |',
              '|---|---|---|---|---|---|---|---|---|']
        for (m, K), bys in sorted(grp.items()):
            full = [s for s, wk in bys.items() if len(wk) == 12]
            if not full:
                L.append(f'| {m} | {K} | 0 (weeks done: {max(len(wk) for wk in bys.values())}/12) | | | | | | |')
                continue
            f = {p: float(np.mean([np.mean([bys[s][w][p] for w in bys[s]]) for s in full]))
                 for p in ('none', 'frozen', 'bbse_shipped', 'bbse_heldout', 'oracle')}
            L.append(f"| {m} | {K} | {len(full)} | {f['none']:.4f} | {f['frozen']:.4f} | {f['bbse_shipped']:.4f} | "
                     f"{f['bbse_heldout']:.4f} | {f['bbse_heldout'] - f['frozen']:+.4f} | {f['oracle']:.4f} |")
    os.makedirs(os.path.dirname(OUTT), exist_ok=True)
    open(OUTT, 'w').write('\n'.join(L) + '\n')
    from anat_common import md_to_tex
    open(OUTT.replace('.md', '.tex'), 'w').write(md_to_tex(L, 'scripts/anatomy/p7_bbse_heldout.py'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['tls', 'quic', 'net'])
    ap.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', -1)))
    ap.add_argument('--K', type=int, nargs='+', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=None)
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 2)))
    a = ap.parse_args()
    if a.part == 'tls':
        tls(a.seeds or [0, 1, 2], a.K or [5, 100, 1000])
    elif a.part == 'net':
        net(a.task)
    else:
        for K in (a.K or [5]):
            quic(K, a.seeds or ([0, 1, 2] if K == 5 else [0]), a.n_jobs)


if __name__ == '__main__':
    main()
