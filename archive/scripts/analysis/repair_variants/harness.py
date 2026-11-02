#!/usr/bin/env python
"""
Pluggable few-shot REPAIR bake-off harness (retraining-free).
=============================================================

Holds the repair PROTOCOL fixed and swaps only the per-class classifier, so every
variant is measured identically. Protocol (mirrors joint_repair_allflagged):
  * panel = the isolation cache (frozen per-class F1_true, R_corr monitor score, support).
  * class c is REPAIRED at eval week w iff present & degraded (f1_ref-F1_true>0.15) &
    flagged (R_corr>thr).
  * support pool = class-c embeddings from EARLIER flagged-degraded weeks (<w) -- the
    post-drift cloud, no leakage from w.
  * draw K labeled shots (seeded), build a class-c decision via the VARIANT, make a
    global call against the frozen SOURCE-week stable prototypes of the other classes.
  * record per (class,week): after_ncm_recall/f1 (mean over seeds), before_recall (frozen
    head on the embedded subsample), is_false_alarm=False. Schema matches
    joint_repair_allflagged so `hybrid_compare.py --repair <out>` scores it directly.

A VARIANT is a python file exposing:
    def repair(shots, stable_protos, stable_idx, query_emb, ctx) -> np.ndarray(bool)  # is-class-c per query
  shots [K,D] labeled class-c embeddings; stable_protos [S,D] source prototypes of the
  OTHER present classes; stable_idx [S]; query_emb [N,D] the eval week's (unlabeled)
  embedded samples; ctx = dict(c, K, seed, support, D, stable_min). ctx['stable_min'] is
  the PRECOMPUTED nearest-stable squared-Euclidean distance per query (use it for the
  global call when your variant keeps the stable side Euclidean -- the common case --
  to avoid recomputing the matmul). Transductive variants may use query_emb; feature
  space is set by --inf_dir (stable prototypes come from that inference dir too).

    python scripts/analysis/repair_variants/harness.py --regime week16 \
        --variant scripts/analysis/repair_variants/variant_ncm.py \
        --K 10 --seeds 1 42 --out results/repair/var_ncm/metrics.json
"""
import argparse, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np

DELTA_DEG = 0.15
N_MIN = 30
MIN_SHOTS = 3
LABEL_MAP = '/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json'
REG = {
    'week16': dict(cache='figs/isolation_w16/isolation_scores_cache.npz', ref=16,
                   thr=0.21595234348064105, inf='results/inference_auditfix/week_16_vanilla_bs64'),
    'week1': dict(cache='figs/isolation/isolation_scores_cache.npz', ref=1,
                  thr=0.3536258632788629, inf='results/inference_auditfix/week_1_vanilla_bs64'),
}


def sqdist(A, B):
    return (A * A).sum(1)[:, None] - 2.0 * A @ B.T + (B * B).sum(1)[None, :]


def load_variant(path):
    spec = importlib.util.spec_from_file_location('variant', path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.repair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--regime', choices=list(REG), required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 42])
    ap.add_argument('--inf_dir', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    cfg = REG[args.regime]
    inf = args.inf_dir or cfg['inf']
    repair = load_variant(args.variant)
    name2idx = json.load(open(LABEL_MAP)); idx2name = {v: k for k, v in name2idx.items()}

    z = np.load(cfg['cache'], allow_pickle=True)
    wn = z['week_nums']; fwd = wn > cfg['ref']; wnf = [int(w) for w in wn[fwd]]
    F1t = z['F1_true'][fwd]; Nt = z['Ntrue'][fwd]; f1ref = z['f1_ref']; Rc = z['R_corr'][fwd]
    present = (Nt >= N_MIN) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    deg = present & (f1ref[None, :] - F1t > DELTA_DEG)
    flagged_deg = deg & (Rc > cfg['thr'])

    _cache = {}
    def load(w):
        if w not in _cache:
            d = np.load(Path(inf) / f'WEEK-2022-{int(w):02d}.npz')
            ei = d['embedding_indices']
            _cache[w] = (d['embeddings'].astype(np.float32),
                         d['true_labels'][ei].astype(np.int32),
                         d['pred_labels'][ei].astype(np.int32))
        return _cache[w]

    eref, lref, _ = load(cfg['ref'])
    D = eref.shape[1]
    protos = np.full((180, D), np.nan, np.float32)
    for c in np.unique(lref):
        protos[c] = eref[lref == c].mean(0)
    valid = np.isfinite(protos).all(1)

    # precompute, per eval week, the squared dist from every query to every source proto
    vidx = np.where(valid)[0]
    Pv = protos[vidx]
    Dsrc = {}
    for w in wnf:
        emb, _, _ = load(w)
        Dsrc[w] = sqdist(emb, Pv).astype(np.float32)   # [N, |valid|]

    hist = {}; t0 = time.time(); done = 0
    deg_classes = [c for c in range(180) if flagged_deg[:, c].any()]
    for c in deg_classes:
        wk_idx = [t for t in range(len(wnf)) if flagged_deg[t, c]]
        # cumulative support: class-c embeddings from each flagged-deg week
        per_week_c = {wnf[t]: load(wnf[t])[0][load(wnf[t])[1] == c] for t in wk_idx}
        col_not_c = np.where(vidx != c)[0]
        entries = []
        for t in wk_idx:
            w = wnf[t]
            emb_w, true_w, pred_w = load(w)
            tc = true_w == c
            if tc.sum() < 5:
                continue
            before = float((pred_w[tc] == c).mean())
            earlier = [per_week_c[wnf[tp]] for tp in wk_idx if wnf[tp] < w]
            pool = np.concatenate(earlier, 0) if earlier else np.zeros((0, D), np.float32)
            if pool.shape[0] < MIN_SHOTS:
                continue
            stable_min = Dsrc[w][:, col_not_c].min(1)
            sp = protos[vidx[col_not_c]]; sidx = vidx[col_not_c]
            recs, f1s = [], []
            for seed in args.seeds:
                rng = np.random.RandomState(seed)
                k = min(args.K, pool.shape[0])
                shots = pool[rng.choice(pool.shape[0], k, replace=False)]
                ctx = dict(c=c, K=k, seed=seed, support=pool, D=D, stable_min=stable_min,
                           protos=protos, valid=valid, ref_emb=eref, ref_lab=lref)
                isc = np.asarray(repair(shots, sp, sidx, emb_w, ctx)).astype(bool)
                tp = int((isc & tc).sum()); fp = int((isc & ~tc).sum()); fn = int((~isc & tc).sum())
                r = tp / (tp + fn) if tp + fn else 0.0
                p = tp / (tp + fp) if tp + fp else 0.0
                recs.append(r); f1s.append(0.0 if (p + r) == 0 else 2 * p * r / (p + r))
            entries.append(dict(week=int(w), before_recall=before, is_false_alarm=False,
                                after_ncm_recall={'mean': float(np.mean(recs)), 'std': float(np.std(recs))},
                                after_ncm_f1={'mean': float(np.mean(f1s)), 'std': float(np.std(f1s))}))
        if entries:
            hist[idx2name.get(c, str(c))] = entries
        done += 1
        if done % 20 == 0:
            print(f"  {done}/{len(deg_classes)} classes ({time.time()-t0:.0f}s)", flush=True)

    nrep = sum(len(v) for v in hist.values())
    db = np.mean([e['before_recall'] for v in hist.values() for e in v]) if nrep else 0
    da = np.mean([e['after_ncm_recall']['mean'] for v in hist.values() for e in v]) if nrep else 0
    out = dict(experiment=f'repair_variant:{Path(args.variant).stem}', regime=args.regime,
               K=args.K, seeds=args.seeds, inf_dir=inf, n_classes=len(hist),
               year_mean={'repaired_classweeks': nrep, 'mean_before_recall': float(db),
                          'mean_after_recall': float(da), 'mean_recall_lift': float(da - db)},
               repaired_class_history=hist)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w'))
    print(f"[{Path(args.variant).stem}] {args.regime}: {nrep} repaired class-weeks / {len(hist)} classes | "
          f"before {db:.3f} -> after {da:.3f} (lift {da-db:+.3f})  [{time.time()-t0:.0f}s]")
    print(f"  score: hybrid_compare.py --regime {args.regime} --repair {args.out}")


if __name__ == '__main__':
    main()
