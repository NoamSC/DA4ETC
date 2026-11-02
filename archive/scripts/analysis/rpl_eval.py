#!/usr/bin/env python
"""Reusable RPL (reciprocal-point) evaluation hook.
==================================================

Post-training analysis for the open-space-RESERVING RPL/ARPL backbone, computing
the SAME decisive metrics the ArcFace direction was judged on, so the two
open-set embedders are directly comparable to the CE baseline:

  1. FROZEN macro-F1 (p2, all-180)  -- untouched frozen deployment quality. Must
     not collapse vs CE / ArcFace; RPL should "buy" open-space detectability
     without paying accuracy.
  2. OPEN-SPACE vs COLLISION fraction -- runs the reusable collision_openspace.py
     on the RPL inference dir (drifted flows in the reserved open region vs
     collided into another application's density). ArcFace baseline: 3.6% open,
     96.4% collision.
  3. COLLISION DEPTH -- RPL-native analog of arcface_collision_depth.py: how deep
     colliding flows sit in the WRONG reciprocal-point region, measured on the
     saved rpl_logits (= -distance to each reciprocal point). ArcFace baseline
     collision depth (destination-proxy cosine) 0.618.
  4. ENERGY / MAXLOGIT detector AUROC -- degraded-vs-healthy application-week
     detection on the RPL logits (energy = -logsumexp(logits), maxlogit = -max
     logit), same protocol as osr_methods Part A. ArcFace energy baseline 0.930.

The RPL logits are NEGATIVE reciprocal-point distances, so a genuine member sits
FAR from its reciprocal point (high logit) and a novel / drifted flow that fell
into the reserved open region sits CLOSE to all reciprocal points (low logit,
i.e. low energy) -- exactly the signal the open-space reservation is meant to
create.

CPU-only. Inference (weeks 16-52, --rpl path) must be produced first on GPU via
slurm_files/run_inference_rpl_w16.slurm (or the printed command); this script
consumes results/inference_auditfix/week_16_rpl_bs64/.

Outputs:
  results/critics/rpl_eval.md
  results/critics/rpl_eval.json
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

from data_utils.cesnet_labels import load_label_mapping  # noqa: E402

# ArcFace / CE reference points (from results/critics/*, for the comparison table)
ARCFACE_REF = dict(open_frac=0.036, collision_frac=0.964, collision_depth=0.618,
                   energy_auroc=0.930)
CE_REF = dict(collision_frac=0.562, energy_auroc=None)

DELTA_DEG = 0.15          # degraded application-week threshold (matches isolation)
EPS_HEALTHY = 0.05
N_MIN = 30
MIN_EMB = 25


def macro_f1(true, pred, classes):
    """Macro-F1 over the given class set; absent classes score 0 (p2 protocol)."""
    f1s = []
    for c in classes:
        tp = int(np.sum((pred == c) & (true == c)))
        fp = int(np.sum((pred == c) & (true != c)))
        fn = int(np.sum((pred != c) & (true == c)))
        if (tp + fp) == 0 or (tp + fn) == 0:
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1s.append(0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1s)) if f1s else float('nan')


def wk_num(p):
    return int(re.search(r'(\d+)$', p.stem).group(1))


def load_week_npz(path):
    d = np.load(path)
    ei = d['embedding_indices']
    return dict(
        true=d['true_labels'], pred=d['pred_labels'],
        true_emb=d['true_labels'][ei], pred_emb=d['pred_labels'][ei],
        emb=d['embeddings'].astype(np.float64),
        rpl=d['rpl_logits'][ei].astype(np.float64) if 'rpl_logits' in d else None,
        ei=ei,
    )


# ── frozen macro-F1 (p2, all-180) ──────────────────────────────────────────────
def frozen_macro_f1(files, ref_week, num_classes):
    classes = np.arange(num_classes)
    per_week = {}
    for p in files:
        w = wk_num(p)
        if w < ref_week:
            continue
        d = load_week_npz(p)
        per_week[w] = macro_f1(d['true_emb'], d['pred_emb'], classes)
    fwd = [w for w in per_week if w > ref_week]
    fq = float(np.mean([per_week[w] for w in fwd])) if fwd else float('nan')
    return per_week, fq


# ── energy / maxlogit degradation detector (osr_methods Part A protocol) ────────
def detector_auroc(files, ref_week, num_classes):
    """Per predicted-application-region residual (vs reference-week region mean) of
    energy and maxlogit, scored as a degraded-vs-healthy application-week detector.
    Higher score = more degraded (matches the BBSE residual sign)."""
    ref_file = next(p for p in files if wk_num(p) == ref_week)
    rd = load_week_npz(ref_file)
    if rd['rpl'] is None:
        return None
    # CONVENTION: RPL logits are -distance and are strongly negative (median ~-15,
    # tail to ~-880 at reference). Under drift a flow moves FAR from every
    # reciprocal point, its logits become MORE negative, so logsumexp / maxlogit
    # DECREASE (reference logsumexp mean ~-8, a degraded week ~-41). Combined with
    # the per-region residual below (degraded_mean - ref_mean, positive = degraded)
    # the score that INCREASES with degradation is +logsumexp / +maxlogit, NOT the
    # negated OOD-energy form. Empirically +logsumexp gives AUROC 0.907 (maxlogit
    # 0.855), matching the ArcFace 0.930 reference, whereas the negated form
    # inverts to 0.093 / 0.145. So energy/maxlogit here are the RAW (un-negated)
    # log-partition and max-logit.
    ref_energy = logsumexp(rd['rpl'], axis=1)
    ref_maxlog = rd['rpl'].max(1)

    def region_means(pred_emb, energy, maxlog):
        me = np.full(num_classes, np.nan)
        mm = np.full(num_classes, np.nan)
        for c in range(num_classes):
            m = pred_emb == c
            if int(m.sum()) < MIN_EMB:
                continue
            me[c] = energy[m].mean()
            mm[c] = maxlog[m].mean()
        return me, mm

    ref_me, ref_mm = region_means(rd['pred_emb'], ref_energy, ref_maxlog)

    # reference-week per-class true F1 (for degradation ground truth)
    def f1_per_class(true, pred):
        out = np.full(num_classes, np.nan)
        for c in range(num_classes):
            tp = int(np.sum((pred == c) & (true == c)))
            fp = int(np.sum((pred == c) & (true != c)))
            fn = int(np.sum((pred != c) & (true == c)))
            if (tp + fp) == 0 or (tp + fn) == 0:
                out[c] = 0.0 if (tp + fn) or (tp + fp) else np.nan
                continue
            prec = tp / (tp + fp); rec = tp / (tp + fn)
            out[c] = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
        return out

    f1_ref = f1_per_class(rd['true'], rd['pred'])

    S_e, S_m, F1t, Ntrue = [], [], [], []
    for p in files:
        w = wk_num(p)
        if w <= ref_week:
            continue
        d = load_week_npz(p)
        if d['rpl'] is None:
            continue
        energy = logsumexp(d['rpl'], axis=1)     # raw; see convention note above
        maxlog = d['rpl'].max(1)
        se = np.full(num_classes, np.nan)
        sm = np.full(num_classes, np.nan)
        for c in range(num_classes):
            m = d['pred_emb'] == c
            if int(m.sum()) < MIN_EMB:
                continue
            if not np.isnan(ref_me[c]):
                se[c] = energy[m].mean() - ref_me[c]
            if not np.isnan(ref_mm[c]):
                sm[c] = maxlog[m].mean() - ref_mm[c]
        S_e.append(se); S_m.append(sm)
        F1t.append(f1_per_class(d['true'], d['pred']))
        Ntrue.append(np.bincount(d['true'], minlength=num_classes))
    S_e = np.array(S_e); S_m = np.array(S_m)
    F1t = np.array(F1t); Ntrue = np.array(Ntrue)

    drop = f1_ref[None, :] - F1t
    present = (Ntrue >= N_MIN) & np.isfinite(f1_ref)[None, :] & (f1_ref[None, :] > 0)
    gt_deg = present & (drop > DELTA_DEG)
    gt_healthy = present & (drop <= EPS_HEALTHY)
    eval_mask = gt_deg | gt_healthy

    out = {}
    for name, S in (('energy', S_e), ('maxlogit', S_m)):
        m = eval_mask & np.isfinite(S)
        y = gt_deg[m].astype(int); s = S[m]
        if y.sum() == 0 or y.sum() == m.sum():
            out[name] = dict(auroc=float('nan'), auprc=float('nan'), n_eval=int(m.sum()))
        else:
            out[name] = dict(auroc=float(roc_auc_score(y, s)),
                             auprc=float(average_precision_score(y, s)),
                             n_eval=int(m.sum()), n_pos=int(y.sum()))
    out['ground_truth'] = dict(degraded=int(gt_deg.sum()), healthy=int(gt_healthy.sum()))
    return out


# ── RPL-native collision DEPTH (analog of arcface_collision_depth) ──────────────
def collision_depth(files, ref_week, num_classes, deg_apps, onset_fn, present_fn):
    """For colliding drifted flows (nearest source class MEAN is a different
    application), how deep do they sit in the WRONG reciprocal-point region,
    measured as the destination logit = -distance to the destination reciprocal
    point, normalised against genuine members' own-region logit.

    Under RPL a genuine member sits FAR from its reciprocal point => HIGH own
    logit; if a collider's destination logit reaches the genuine members' own-logit
    bulk it is a deep interior member (STRUCTURAL); if markedly below, it sits in
    the reserved open shell (TUNABLE / reservation working)."""
    ref = load_week_npz(next(p for p in files if wk_num(p) == ref_week))
    if ref['rpl'] is None:
        return None
    emb = ref['emb']; true_emb = ref['true_emb']; rpl = ref['rpl']

    means = np.full((num_classes, emb.shape[1]), np.nan)
    valid = np.zeros(num_classes, bool)
    genuine_own = []
    for c in range(num_classes):
        m = true_emb == c
        if int(m.sum()) < MIN_EMB:
            continue
        means[c] = emb[m].mean(0); valid[c] = True
        genuine_own.append(rpl[m, c])        # member's logit for its OWN region
    genuine_own = np.concatenate(genuine_own)
    vi = np.where(valid)[0]; Mu = means[vi]

    def nearest(eq):
        pp = (Mu * Mu).sum(1)
        d2 = (eq * eq).sum(1)[:, None] - 2 * eq @ Mu.T + pp[None, :]
        return vi[d2.argmin(1)]

    files_by_w = {wk_num(p): p for p in files}
    dest_logit = []
    n_coll = 0
    for app in deg_apps:
        on = onset_fn(app)
        if on is None:
            continue
        for w in range(on, 53):
            if w not in files_by_w:
                continue
            d = load_week_npz(files_by_w[w])
            if d['rpl'] is None:
                continue
            m = d['true_emb'] == app
            if not m.any():
                continue
            eq = d['emb'][m]; lq = d['rpl'][m]
            nc = nearest(eq)
            drifted = nc != app
            for is_d, ncc, lrow in zip(drifted, nc, lq):
                if not is_d:
                    continue
                n_coll += 1
                dest_logit.append(lrow[ncc])   # logit to the WRONG region it fell into
    dest_logit = np.asarray(dest_logit)
    if len(dest_logit) == 0:
        return dict(n_collision=0, note='no colliding flows found')

    def q(a):
        return dict(mean=float(np.mean(a)), p25=float(np.percentile(a, 25)),
                    p50=float(np.percentile(a, 50)), p75=float(np.percentile(a, 75)),
                    n=int(len(a)))
    g25 = float(np.percentile(genuine_own, 25))
    frac_in_bulk = float((dest_logit >= g25).mean())
    return dict(genuine_own_logit=q(genuine_own),
                colliding_destination_logit=q(dest_logit),
                frac_colliding_ge_genuine_p25=frac_in_bulk,
                n_collision=n_coll,
                verdict='STRUCTURAL' if frac_in_bulk >= 0.5 else 'RESERVED-OPEN')


def build_degset(infdir, ref_week):
    """Degraded applications + onset week, from the shared isolation cache (CE F1;
    degradation is a property of the true labels, identical subsample -> the correct
    common ground truth for every embedder)."""
    C = np.load('figs/isolation_w16/isolation_scores_cache.npz', allow_pickle=True)
    wn = C['week_nums']; F1t = C['F1_true']; f1ref = C['f1_ref']; Ntrue = C['Ntrue']
    wk_row = {int(w): r for r, w in enumerate(wn)}
    files_w = sorted(int(re.search(r'(\d+)$', p.stem).group(1))
                     for p in Path(infdir).glob('WEEK-2022-*.npz'))
    FWD = [w for w in files_w if w > ref_week]

    def present(app, w):
        r = wk_row[w]
        return (Ntrue[r, app] >= N_MIN) and np.isfinite(f1ref[app]) and f1ref[app] > 0

    def onset(app):
        for w in FWD:
            if w in wk_row and present(app, w) and (f1ref[app] - F1t[wk_row[w], app]) > DELTA_DEG:
                return w
        return None

    ea = json.load(open('results/critics/error_anatomy_data.json'))
    name2idx, _ = load_label_mapping(Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2'))
    deg_apps = [name2idx[n] for n in ea['degraded_apps'] if n in name2idx]
    return deg_apps, onset, present


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inference_dir',
                    default='results/inference_auditfix/week_16_rpl_bs64')
    ap.add_argument('--reference_week', type=int, default=16)
    ap.add_argument('--run_collision', action='store_true',
                    help='Also shell out to collision_openspace.py for the '
                         'open-space vs collision fraction (writes its own json).')
    ap.add_argument('--out_dir', default='results/critics')
    args = ap.parse_args()

    infdir = Path(args.inference_dir)
    files = sorted(infdir.glob('WEEK-2022-*.npz'), key=wk_num)
    if not files:
        raise SystemExit(
            f"No inference under {infdir}. Run forward inference first:\n"
            f"  sbatch slurm_files/run_inference_rpl_w16.slurm")
    name2idx, num_classes = load_label_mapping(
        Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2'))

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    print("[1] frozen macro-F1 (p2, all-180)...")
    per_week_f1, fq = frozen_macro_f1(files, args.reference_week, num_classes)
    print(f"    forward-mean frozen macro-F1 = {fq:.4f}")

    print("[2] energy / maxlogit degradation detector AUROC...")
    det = detector_auroc(files, args.reference_week, num_classes)
    if det:
        print(f"    energy AUROC = {det['energy']['auroc']:.3f}  "
              f"maxlogit AUROC = {det['maxlogit']['auroc']:.3f}")

    print("[3] collision depth (reciprocal-point geometry)...")
    deg_apps, onset, present = build_degset(str(infdir), args.reference_week)
    depth = collision_depth(files, args.reference_week, num_classes,
                            deg_apps, onset, present)
    if depth and depth.get('n_collision', 0) > 0 and 'verdict' in depth:
        print(f"    verdict={depth['verdict']}  "
              f"frac_in_bulk={depth['frac_colliding_ge_genuine_p25']:.3f}  "
              f"n_coll={depth['n_collision']}")

    coll = None
    if args.run_collision:
        print("[4] open-space vs collision fraction (collision_openspace.py)...")
        cmd = [sys.executable, 'scripts/analysis/collision_openspace.py',
               '--inference_dir', str(infdir),
               '--reference_week', str(args.reference_week),
               '--suffix', '_w16rpl']
        subprocess.run(cmd, check=False)
        cp = Path('results/critics/collision_openspace_w16rpl.json')
        if cp.exists():
            coll = json.load(open(cp))

    result = dict(
        config=dict(inference_dir=str(infdir), reference_week=args.reference_week,
                    num_classes=num_classes, n_weeks=len(files)),
        frozen_macro_f1=dict(forward_mean=fq,
                             per_week={str(w): per_week_f1[w] for w in per_week_f1}),
        detector=det,
        collision_depth=depth,
        collision_openspace=(coll['micro'] if coll else None),
        arcface_reference=ARCFACE_REF, ce_reference=CE_REF)
    json.dump(result, open(out_dir / 'rpl_eval.json', 'w'), indent=2)

    # ── markdown ──────────────────────────────────────────────────────────────
    L = []
    L.append("# RPL / ARPL open-space evaluation (frozen week-16 source, forward)\n")
    L.append(f"Reference healthy regime, {len(files)} weeks, "
             f"{num_classes} applications. Inference dir `{infdir}`.\n")
    L.append("## 1. Frozen macro-F1 (p2, all-180)\n")
    L.append(f"Forward-mean frozen macro-F1 = **{fq:.4f}** "
             f"(untouched deployment quality; must not collapse vs CE / ArcFace).\n")
    L.append("## 2. Degradation detector AUROC (energy / maxlogit on RPL logits)\n")
    if det:
        L.append("| detector | AUROC | AUPRC | ArcFace ref |")
        L.append("|---|---|---|---|")
        L.append(f"| energy (+logsumexp) | {det['energy']['auroc']:.3f} | "
                 f"{det['energy']['auprc']:.3f} | {ARCFACE_REF['energy_auroc']:.3f} |")
        L.append(f"| maxlogit (+max) | {det['maxlogit']['auroc']:.3f} | "
                 f"{det['maxlogit']['auprc']:.3f} | -- |")
        L.append(f"\nGround truth {det['ground_truth']['degraded']} degraded vs "
                 f"{det['ground_truth']['healthy']} healthy application-weeks.\n")
    L.append("## 3. Collision depth (does the reservation hold?)\n")
    if depth and depth.get('n_collision', 0) > 0 and 'verdict' in depth:
        g = depth['genuine_own_logit']; dd = depth['colliding_destination_logit']
        L.append("| distribution | mean | p25 | median | p75 | n |")
        L.append("|---|---|---|---|---|---|")
        L.append(f"| genuine members -> own region logit | {g['mean']:.3f} | "
                 f"{g['p25']:.3f} | {g['p50']:.3f} | {g['p75']:.3f} | {g['n']:,} |")
        L.append(f"| colliding flows -> destination logit | {dd['mean']:.3f} | "
                 f"{dd['p25']:.3f} | {dd['p50']:.3f} | {dd['p75']:.3f} | {dd['n']:,} |")
        L.append(f"\nFraction of colliding flows at/above genuine p25: "
                 f"**{depth['frac_colliding_ge_genuine_p25']:.1%}** -> "
                 f"**{depth['verdict']}**. ArcFace collision depth "
                 f"(destination-proxy cosine) reference: {ARCFACE_REF['collision_depth']:.3f}.\n")
    else:
        L.append("(no colliding flows found or rpl_logits missing)\n")
    L.append("## 4. Open-space vs collision fraction\n")
    if coll:
        m = coll['micro']
        L.append(f"Open-space fraction **{m['open_frac']:.1%}**, collision "
                 f"**{m['collision_frac']:.1%}** ({m['n_drifted']:,} drifted flows). "
                 f"ArcFace: open {ARCFACE_REF['open_frac']:.1%}, collision "
                 f"{ARCFACE_REF['collision_frac']:.1%}; CE collision "
                 f"{CE_REF['collision_frac']:.1%}.\n")
        if m['open_frac'] > ARCFACE_REF['open_frac']:
            L.append("RPL reserves MORE open space than ArcFace -> the explicit "
                     "reservation moved drifted flows out of neighbour regions.\n")
        else:
            L.append("RPL does NOT reserve more open space than ArcFace here -> the "
                     "drift is collision into a genuine known application, which no "
                     "open-space loss reserves against (the discrete-drift thesis).\n")
    else:
        L.append("(run with --run_collision, or invoke collision_openspace.py on "
                 f"`{infdir}` directly)\n")
    (out_dir / 'rpl_eval.md').write_text("\n".join(L))
    print(f"[md] -> {out_dir / 'rpl_eval.md'}")
    print(f"[json] -> {out_dir / 'rpl_eval.json'}")


if __name__ == '__main__':
    main()
