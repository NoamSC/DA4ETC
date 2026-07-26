#!/usr/bin/env python
"""Collision vs open-space: where do drifted flows land in the embedding space?

THE decisive geometry test behind the ArcFace direction. For every degraded
application-week, each drifted flow (a flow whose TRUE application degraded and
whose deployed prediction is NOT its true application) is classified by WHERE it
sits relative to the frozen source-week per-application class means:

  COLLISION   : its nearest source class mean is a DIFFERENT application than the
                true one, AND it sits INSIDE that other application's density
                (within the p95 radius of that application's own source cloud,
                measured in the same metric used for the nearest-mean decision).
                This is what defeats open-set recognition: the flow looks like a
                perfectly ordinary member of another known application.
  OPEN SPACE  : it is FAR from ALL class means (outside the p95 radius of every
                application's source cloud). This is the margin gap OSR can catch.
  (near-true) : nearest mean is the true application (residual correct-ish mass);
                not counted as either, reported separately.

Hypothesis: the ArcFace angular margin pushes drifted flows OUT of other
applications' regions into open space, so the COLLISION fraction drops vs the CE
~56%. If it stays about the same, ArcFace alone does not rescue OSR.

Parameterised by --inference_dir / --arcface so CE and ArcFace are measured with
the IDENTICAL procedure (ArcFace uses L2-normalised / hypersphere embeddings and
a cosine-radius density, the geometry the margin was trained on).

Outputs (suffix-tagged):
  results/critics/collision_openspace<suffix>.json
"""
import argparse, json, sys, re
from pathlib import Path
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
from data_utils.cesnet_labels import load_label_mapping

DEGRADE_THRESH = 0.15
MIN_FLOWS = 30
MIN_EMB = 25
SEED = 42


def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inference_dir',
                    default='results/inference_auditfix/week_16_arcface_bs64')
    ap.add_argument('--reference_week', type=int, default=16)
    ap.add_argument('--arcface', action='store_true')
    ap.add_argument('--suffix', default='_w16arc')
    ap.add_argument('--pctile', type=float, default=95.0,
                    help='inside-density radius percentile of a class source cloud')
    args = ap.parse_args()

    infdir = Path(args.inference_dir)
    name2idx, NCLS = load_label_mapping(Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2'))
    idx2name = {v: k for k, v in name2idx.items()}

    def wk(w):
        return infdir / f'WEEK-2022-{w:02d}.npz'

    REF = args.reference_week
    FWD = [w for w in range(REF + 1, 53) if wk(w).exists()]

    # ----- degraded set + onset from the shared isolation cache (CE-derived F1;
    #       ground-truth degradation is a property of the true labels, identical
    #       subsample, so it is the correct common ground truth for both embedders)
    C = np.load('figs/isolation_w16/isolation_scores_cache.npz', allow_pickle=True)
    wn = C['week_nums']; F1t = C['F1_true']; f1ref = C['f1_ref']; Ntrue = C['Ntrue']
    wk_row = {int(w): r for r, w in enumerate(wn)}

    def present(app, w):
        r = wk_row[w]
        return (Ntrue[r, app] >= MIN_FLOWS) and np.isfinite(f1ref[app]) and f1ref[app] > 0

    def onset(app):
        for w in FWD:
            if w in wk_row and present(app, w) and (f1ref[app] - F1t[wk_row[w], app]) > DEGRADE_THRESH:
                return w
        return None

    ea = json.load(open('results/critics/error_anatomy_data.json'))
    deg_names = list(ea['degraded_apps'])
    deg_apps = [name2idx[n] for n in deg_names if n in name2idx]

    # ----- source-week class means + inside-density radius per application ------
    d = np.load(wk(REF))
    ei = d['embedding_indices']
    emb = d['embeddings'].astype(np.float64)
    if args.arcface:
        emb = l2norm(emb)
    true_emb = d['true_labels'][ei]

    means = np.full((NCLS, emb.shape[1]), np.nan)
    radius = np.full(NCLS, np.nan)   # p95 distance-to-own-mean of the source cloud
    valid = np.zeros(NCLS, bool)
    for c in range(NCLS):
        m = true_emb == c
        if int(m.sum()) < MIN_EMB:
            continue
        Xc = emb[m]
        mu = Xc.mean(0)
        means[c] = mu
        valid[c] = True
        dc = np.linalg.norm(Xc - mu, axis=1)
        radius[c] = np.percentile(dc, args.pctile)
    vi = np.where(valid)[0]
    Mu = means[vi]

    def nearest(emb_q):
        # Euclidean nearest valid mean (on the hypersphere for ArcFace this is
        # monotone in angular/cosine distance). Returns (class, dist_to_that_mean).
        pp = (Mu * Mu).sum(1)
        d2 = (emb_q * emb_q).sum(1)[:, None] - 2 * emb_q @ Mu.T + pp[None, :]
        d2 = np.maximum(d2, 0)
        j = d2.argmin(1)
        return vi[j], np.sqrt(d2[np.arange(len(emb_q)), j])

    def all_outside(emb_q):
        # True if the flow is outside the p95 radius of EVERY valid class cloud.
        pp = (Mu * Mu).sum(1)
        d2 = (emb_q * emb_q).sum(1)[:, None] - 2 * emb_q @ Mu.T + pp[None, :]
        d2 = np.maximum(d2, 0)
        dist = np.sqrt(d2)
        rad = radius[vi][None, :]
        return (dist > rad).all(1)

    # ----- sweep degraded application-weeks -----------------------------------
    n_coll = n_open = n_neartrue = n_total = 0
    # misroute over ALL of a degraded application's flows (matches the CE 0.562
    # "fraction predicted as a different application" headline in openmax_failfast)
    n_misroute_all = n_all = 0
    per_app = {}
    emb_cache = {}

    def load(w):
        if w not in emb_cache:
            dd = np.load(wk(w))
            e = dd['embeddings'].astype(np.float64)
            if args.arcface:
                e = l2norm(e)
            emb_cache[w] = (e, dd['true_labels'][dd['embedding_indices']])
        return emb_cache[w]

    for app in deg_apps:
        on = onset(app)
        if on is None:
            continue
        coll = op = nt = tot = 0
        for w in range(on, 53):
            if w not in FWD:
                continue
            e, t = load(w)
            # drifted flows of this application = true==app whose nearest mean
            # is NOT app (the deployed head can differ; nearest-mean is the
            # geometry-native routing this test is about).
            m = t == app
            if not m.any():
                continue
            eq = e[m]
            near_c, _ = nearest(eq)
            outside = all_outside(eq)
            drifted = near_c != app
            n_all += len(eq); n_misroute_all += int(drifted.sum())
            for is_drift, out, nc in zip(drifted, outside, near_c):
                if not is_drift:
                    nt += 1
                    continue
                tot += 1
                if out:
                    op += 1
                else:
                    coll += 1
        if tot >= 10:
            per_app[idx2name.get(app, str(app))] = dict(
                collision=int(coll), open_space=int(op), n_drifted=int(tot),
                collision_frac=coll / tot, open_frac=op / tot,
                near_true=int(nt))
            n_coll += coll; n_open += op; n_neartrue += nt; n_total += tot

    coll_frac = n_coll / n_total if n_total else float('nan')
    open_frac = n_open / n_total if n_total else float('nan')
    # per-application (macro) averages so a few huge applications do not dominate
    macro_coll = float(np.mean([v['collision_frac'] for v in per_app.values()]))
    macro_open = float(np.mean([v['open_frac'] for v in per_app.values()]))

    out = dict(
        config=dict(inference_dir=str(infdir), arcface=args.arcface,
                    reference_week=REF, pctile=args.pctile,
                    n_degraded_apps=len(per_app), n_drifted_flows=int(n_total)),
        micro=dict(collision_frac=coll_frac, open_frac=open_frac,
                   n_collision=int(n_coll), n_open=int(n_open),
                   n_drifted=int(n_total), n_near_true=int(n_neartrue)),
        misroute_all_flows=dict(
            frac=(n_misroute_all / n_all) if n_all else float('nan'),
            n_misrouted=int(n_misroute_all), n_all=int(n_all),
            note='fraction of ALL degraded-app flows whose nearest source mean '
                 'is a different application; matches CE 0.562 headline denominator'),
        macro=dict(collision_frac=macro_coll, open_frac=macro_open),
        per_app=per_app,
        ce_reference=dict(collision_frac=0.562, source='openmax_failfast.md'),
    )
    outp = Path(f'results/critics/collision_openspace{args.suffix}.json')
    json.dump(out, open(outp, 'w'), indent=2)
    print(f'[collision] {"ArcFace" if args.arcface else "CE"}: '
          f'micro collision {coll_frac:.3f}  open {open_frac:.3f}  '
          f'(macro coll {macro_coll:.3f} open {macro_open:.3f})  '
          f'over {len(per_app)} apps / {n_total} drifted flows')
    print(f'[collision] -> {outp}')


if __name__ == '__main__':
    main()
