#!/usr/bin/env python
"""ArcFace margin/scale sweep evaluator (one trained exp dir -> one sweep row).

Given a TRAINED ArcFace exp dir, run the full decisive evaluation and append a
row to results/critics/arcface_margin_sweep.{json,md}. Reusable: the orchestrator
calls it once per model as each finishes training.

What it measures, and why each number decides the sweep
-------------------------------------------------------
The baseline ArcFace (m=0.5, s=30) did NOT open the space: 96.4% of drifted flows
still collide into another application's cone, only 3.6% land in open space. BUT
the collisions are SHALLOW, not deep -- colliders sit at cosine ~0.618 to the
wrong proxy versus ~0.908 for genuine members. Because they are shallow (not
maxed against the margin), a LARGER angular margin MIGHT push them further toward
truly-open space. This evaluator tests that per (m, s) point on four axes:

  1. open-space vs collision fraction        (baseline 3.6% open / 96.4% collide)
     A bigger margin OPENS the space if open_frac rises well above 3.6%.
  2. collision DEPTH: median cosine of colliding flows to the wrong proxy
                                              (baseline 0.618; LOWER = pushed out)
     plus the genuine-member own-proxy cosine (baseline 0.908) for contrast.
     Even if the open/collide binary barely moves, a drop in collision depth
     means the margin widened the magnitude gap the energy detector rides on.
  3. energy + maxlogit detector AUROC         (baseline energy 0.930)
     The operational payoff: does a bigger margin sharpen degradation detection?
  4. untouched frozen all-180 macro-F1 (p2)   (guardrail)
     A bigger margin must NOT wreck closed-set accuracy to be worth adopting.

Pipeline
--------
  * Forward inference weeks 16-52 in canonical .npz format via run_inference.py
    --arcface. The s used for the s-scaled softmax is read from the model's OWN
    config.json (ARCFACE_S), so the saved softmax/energy are calibrated to the
    scale that model was trained at.
  * Geometry (open-space, collision depth) is computed inline, VECTORIZED over the
    cosine_logits / embedding arrays (the baseline per-flow depth loop was too
    slow). Uses the exact degraded-application set + onset the collision test uses.
  * energy / maxlogit detector AUROC is delegated to osr_methods.py --arcface
    (Part A), whose logits are 30*cosine reconstructed from the .npz -- reused
    verbatim so the number is directly comparable to the CE/baseline rows.
  * Frozen all-180 macro-F1 reuses the P2 protocol (all 180 applications,
    absent -> 0, per-week on the full prediction arrays, mean over weeks 16-52).

Usage
-----
  python scripts/analysis/arcface_margin_sweep_eval.py \
      --exp_dir exps/cesnet_multimodal_arcface_m09_s30_w16_v01/week_16
  # m and s are read from config.json; pass --m/--s only to override the label.

Outputs (appended, not overwritten)
  results/critics/arcface_margin_sweep.json   (one object per (m,s) point)
  results/critics/arcface_margin_sweep.md     (rebuilt table from the json)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

from data_utils.cesnet_labels import load_label_mapping  # noqa: E402

PY = '/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python'
DATASET_ROOT = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
REF_WEEK = 16
DEGRADE_THRESH = 0.15
MIN_FLOWS = 30
MIN_EMB = 25

# baselines (m=0.5, s=30) for the comparison columns
BASE = dict(open_frac=0.036, collision_frac=0.964,
            collision_depth_p50=0.618, genuine_own_p50=0.908,
            energy_auroc=0.930, maxlogit_auroc=0.930)

SWEEP_JSON = ROOT / 'results/critics/arcface_margin_sweep.json'
SWEEP_MD = ROOT / 'results/critics/arcface_margin_sweep.md'


def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


# ── read the model's own scale ────────────────────────────────────────────────
def read_ms(exp_dir):
    cfg = json.load(open(exp_dir / 'config.json'))
    assert cfg.get('ARCFACE', False), f'{exp_dir} config is not an ArcFace run'
    return float(cfg['ARCFACE_M']), float(cfg['ARCFACE_S'])


# ── step 1: forward inference weeks 16-52 (canonical .npz) ─────────────────────
def run_inference(exp_dir, s, inf_dir):
    """Frozen forward-eval of this swept model over weeks 16-52, s-scaled softmax
    at the model's OWN scale. Skips if all weeks already present (run_inference is
    itself skip-existing per week)."""
    exp_dir = Path(exp_dir)
    experiment_dir = exp_dir.parent          # .../<exp>_v01
    train_week = exp_dir.name                 # week_16
    inf_dir.mkdir(parents=True, exist_ok=True)
    have = sorted(inf_dir.glob('WEEK-2022-*.npz'))
    want = [w for w in range(REF_WEEK, 53)]
    if len(have) >= len(want):
        print(f'[inf] {inf_dir} already has {len(have)} weeks; skip')
        return
    cmd = [PY, str(ROOT / 'scripts/inference/run_inference.py'),
           '--method', 'vanilla', '--arcface',
           '--arcface_s', str(s),
           '--experiment_dir', str(experiment_dir),
           '--train_week', train_week,
           '--dataset_root', DATASET_ROOT,
           '--output_dir', str(inf_dir),
           '--batch_size', '64',
           '--min_week_index', str(REF_WEEK)]
    print('[inf] ' + ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))


# ── shared degraded-application set + onset (identical to collision test) ──────
def degraded_apps_and_onset(name2idx, fwd_weeks):
    C = np.load(ROOT / 'figs/isolation_w16/isolation_scores_cache.npz',
                allow_pickle=True)
    wn = C['week_nums']; F1t = C['F1_true']; f1ref = C['f1_ref']; Ntrue = C['Ntrue']
    wk_row = {int(w): r for r, w in enumerate(wn)}

    def present(app, w):
        r = wk_row[w]
        return (Ntrue[r, app] >= MIN_FLOWS) and np.isfinite(f1ref[app]) and f1ref[app] > 0

    def onset(app):
        for w in fwd_weeks:
            if w in wk_row and present(app, w) and (f1ref[app] - F1t[wk_row[w], app]) > DEGRADE_THRESH:
                return w
        return None

    ea = json.load(open(ROOT / 'results/critics/error_anatomy_data.json'))
    deg_names = list(ea['degraded_apps'])
    deg_apps = [name2idx[n] for n in deg_names if n in name2idx]
    return deg_apps, onset


# ── steps: open-space / collision fraction + collision DEPTH (vectorized) ──────
def geometry(inf_dir, name2idx, NCLS, pctile=95.0):
    """Vectorized open-space vs collision + collision depth on the hypersphere.

    open-space   : drifted flow outside the p95 radius of EVERY source cloud.
    collision    : drifted flow inside some OTHER application's p95 density.
    depth        : cosine of a colliding flow to its DESTINATION (wrong) proxy,
                   read from cosine_logits (no per-flow python loop).
    """
    def wk(w):
        return inf_dir / f'WEEK-2022-{w:02d}.npz'

    fwd = [w for w in range(REF_WEEK + 1, 53) if wk(w).exists()]
    deg_apps, onset = degraded_apps_and_onset(name2idx, fwd)

    # source-week class means + p95 radius on L2-normalised embeddings
    d = np.load(wk(REF_WEEK))
    ei = d['embedding_indices']
    emb = l2norm(d['embeddings'].astype(np.float64))
    true_emb = d['true_labels'][ei]
    cos_ref = d['cosine_logits'][ei]                       # aligned to emb rows

    means = np.full((NCLS, emb.shape[1]), np.nan)
    radius = np.full(NCLS, np.nan)
    valid = np.zeros(NCLS, bool)
    for c in range(NCLS):
        m = true_emb == c
        if int(m.sum()) < MIN_EMB:
            continue
        Xc = emb[m]
        mu = Xc.mean(0)
        means[c] = mu; valid[c] = True
        radius[c] = np.percentile(np.linalg.norm(Xc - mu, axis=1), pctile)
    vi = np.where(valid)[0]
    Mu = means[vi]
    pp = (Mu * Mu).sum(1)
    rad_v = radius[vi]

    # genuine members' own-proxy cosine (reference healthy depth)
    genuine = np.concatenate([cos_ref[true_emb == c, c]
                              for c in range(NCLS) if valid[c]])

    def nearest_and_outside(eq):
        d2 = (eq * eq).sum(1)[:, None] - 2 * eq @ Mu.T + pp[None, :]
        d2 = np.maximum(d2, 0)
        dist = np.sqrt(d2)
        near_j = d2.argmin(1)
        near_c = vi[near_j]
        outside_all = (dist > rad_v[None, :]).all(1)
        return near_c, outside_all

    # onset per degraded application; keep only those that ever degrade
    onsets = {app: onset(app) for app in deg_apps}
    onsets = {a: o for a, o in onsets.items() if o is not None}

    # SINGLE pass over weeks (each npz loaded once, not once per application) --
    # the baseline collision loop reloaded every week per app, which is what made
    # it slow. Per week we handle every degraded application active that week.
    acc = {app: dict(coll=0, op=0, tot=0) for app in onsets}
    dest_cos = []                                          # depth of colliders
    for w in fwd:
        active = [app for app, on in onsets.items() if on <= w]
        if not active:
            continue
        dd = np.load(wk(w))
        e = l2norm(dd['embeddings'].astype(np.float64))
        t = dd['true_labels'][dd['embedding_indices']]
        cos = dd['cosine_logits'][dd['embedding_indices']]
        for app in active:
            m = t == app
            if not m.any():
                continue
            eq = e[m]; cq = cos[m]
            near_c, outside = nearest_and_outside(eq)
            di = np.where(near_c != app)[0]                # drifted flows
            acc[app]['tot'] += len(di)
            op_mask = outside[di]
            acc[app]['op'] += int(op_mask.sum())
            coll_idx = di[~op_mask]
            acc[app]['coll'] += len(coll_idx)
            if len(coll_idx):
                # destination proxy = nearest-mean class for each collider
                dcls = near_c[coll_idx]
                dest_cos.append(cq[coll_idx, dcls])

    n_coll = n_open = n_total = 0
    per_app = {}
    for app, a in acc.items():
        if a['tot'] >= 10:
            per_app[app] = dict(collision=a['coll'], open_space=a['op'],
                                n_drifted=a['tot'],
                                collision_frac=a['coll'] / a['tot'],
                                open_frac=a['op'] / a['tot'])
            n_coll += a['coll']; n_open += a['op']; n_total += a['tot']

    dest_cos = np.concatenate(dest_cos) if dest_cos else np.array([])
    micro_open = n_open / n_total if n_total else float('nan')
    micro_coll = n_coll / n_total if n_total else float('nan')
    macro_open = float(np.mean([v['open_frac'] for v in per_app.values()])) if per_app else float('nan')
    macro_coll = float(np.mean([v['collision_frac'] for v in per_app.values()])) if per_app else float('nan')

    def pct(a, q):
        return float(np.percentile(a, q)) if len(a) else float('nan')

    return dict(
        n_degraded_apps=len(per_app), n_drifted=int(n_total),
        micro_open_frac=micro_open, micro_collision_frac=micro_coll,
        macro_open_frac=macro_open, macro_collision_frac=macro_coll,
        collision_depth_p25=pct(dest_cos, 25),
        collision_depth_p50=pct(dest_cos, 50),
        collision_depth_p75=pct(dest_cos, 75),
        collision_depth_mean=float(dest_cos.mean()) if len(dest_cos) else float('nan'),
        genuine_own_p50=float(np.percentile(genuine, 50)),
        genuine_own_mean=float(genuine.mean()),
        n_collision=int(n_coll), n_open=int(n_open),
    )


# ── energy + maxlogit detector AUROC via osr_methods Part A ────────────────────
def detector_auroc(inf_dir, checkpoint, suffix):
    """Delegate to osr_methods.py Part A (--arcface): logits = 30*cosine from the
    .npz, per-region energy/maxlogit residual vs the reference-week mean, AUROC
    over degraded-vs-healthy application-weeks. Same protocol as the baseline
    0.930, so directly comparable. Returns energy & maxlogit AUROC."""
    cmd = [PY, str(ROOT / 'scripts/analysis/osr_methods.py'),
           '--inference_dir', str(inf_dir),
           '--checkpoint', str(checkpoint),
           '--reference_week', str(REF_WEEK),
           '--part', 'A', '--arcface',
           '--suffix', suffix, '--recompute']
    print('[osr] ' + ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    pa = json.load(open(ROOT / f'results/critics/osr_methods_partA{suffix}.json'))
    det = pa['detection']
    return (float(det['energy']['auroc']), float(det['maxlogit']['auroc']),
            pa['ground_truth'])


# ── frozen all-180 macro-F1 (P2 protocol) ─────────────────────────────────────
def frozen_macro_f1(inf_dir, N=180):
    """P2: macro-F1 over all 180 applications (absent -> 0), per week on the full
    prediction arrays, mean over weeks 16-52. Same protocol as fig_maintenance_p2.
    Guardrail: a bigger margin must not wreck closed-set accuracy."""
    def p2(true, pred):
        f1 = np.zeros(N)
        for c in range(N):
            tm, pm = true == c, pred == c
            tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
            den = 2 * tp + fp + fn
            f1[c] = 2 * tp / den if den > 0 else 0.0
        return float(np.mean(f1))

    vals = []
    for w in range(REF_WEEK, 53):
        p = inf_dir / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        d = np.load(p)
        vals.append(p2(d['true_labels'], d['pred_labels']))
    return float(np.mean(vals)) if vals else float('nan')


# ── append + rebuild markdown ─────────────────────────────────────────────────
def append_row(row):
    SWEEP_JSON.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if SWEEP_JSON.exists():
        rows = json.load(open(SWEEP_JSON))
    # replace an existing row for the same (m,s), else append
    rows = [r for r in rows if not (abs(r['m'] - row['m']) < 1e-6
                                    and abs(r['s'] - row['s']) < 1e-6)]
    rows.append(row)
    rows.sort(key=lambda r: (r['m'], r['s']))
    json.dump(rows, open(SWEEP_JSON, 'w'), indent=2)
    write_md(rows)


GRID_TABLE = """
## Grid and fail-fast rationale

The array trains five (m, s) points. The baseline m=0.5/s=30 already exists
(exps/cesnet_multimodal_arcface_w16_v01/week_16) and is NOT retrained. Points are
ordered highest-margin-first, so the setting most likely to open the space is
evaluated first and a null result kills the direction early:

| array idx | m | s | exp dir |
|---|---|---|---|
| 0 | 0.9 | 30 | exps/cesnet_multimodal_arcface_m09_s30_w16_v01/week_16 |
| 1 | 0.7 | 30 | exps/cesnet_multimodal_arcface_m07_s30_w16_v01/week_16 |
| 2 | 0.9 | 48 | exps/cesnet_multimodal_arcface_m09_s48_w16_v01/week_16 |
| 3 | 0.7 | 16 | exps/cesnet_multimodal_arcface_m07_s16_w16_v01/week_16 |
| 4 | 0.5 | 16 | exps/cesnet_multimodal_arcface_m05_s16_w16_v01/week_16 |

Training recipe is identical to the baseline arcface run except for the swept m/s
and --num_epochs 60. Sixty epochs is plenty: the baseline best landed at epoch 92
(val 77.04%) but val was already flat from about epoch 17 near 76%, so the extra
epochs bought nothing and only burned GPU. best_model.pth stays val-selected on
val_week 40. Array on killable, one GPU per task, batch 64, dataset
CESNET-TLS-Year22_v2.

## Analysis command (run per model, after it finishes training)

    PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
    $PY scripts/analysis/arcface_margin_sweep_eval.py \\
        --exp_dir exps/cesnet_multimodal_arcface_m09_s30_w16_v01/week_16

m and s are read from the model's own config.json; the evaluator appends one row
to arcface_margin_sweep.json/.md.
"""


def write_md(rows):
    L = []
    L.append('# ArcFace margin/scale sweep: does a bigger margin open the space?\n')
    L.append('Question: the baseline ArcFace (m=0.5, s=30) did NOT open the space '
             '(3.6% of drifted flows open, 96.4% still collide), BUT the collisions '
             'are SHALLOW not deep -- colliders sit at cosine 0.618 to the wrong '
             'proxy versus 0.908 for genuine members. A larger angular margin might '
             'push those shallow colliders further toward truly-open space. This '
             'sweep tests each (m, s) point on open-space fraction, collision depth, '
             'the energy/maxlogit detector AUROC, and (guardrail) untouched frozen '
             'all-180 macro-F1.\n')
    L.append(GRID_TABLE)
    L.append('## Results\n')
    L.append('Reference regime week (healthy source), forward eval to the end of '
             'the year. Baseline row (m=0.5, s=30) shown for comparison; higher '
             'open_frac and LOWER collision depth mean the margin opened the space.\n')
    L.append('| m | s | open frac (micro) | collision frac | collision depth p50 '
             '| genuine own p50 | energy AUROC | maxlogit AUROC | frozen macro-F1 | n drifted |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    L.append(f"| 0.5 | 30 | {BASE['open_frac']:.3f} | {BASE['collision_frac']:.3f} "
             f"| {BASE['collision_depth_p50']:.3f} | {BASE['genuine_own_p50']:.3f} "
             f"| {BASE['energy_auroc']:.3f} | {BASE['maxlogit_auroc']:.3f} | (baseline) | (baseline) |")
    for r in rows:
        L.append(f"| {r['m']:.1f} | {r['s']:.0f} | {r['micro_open_frac']:.3f} "
                 f"| {r['micro_collision_frac']:.3f} | {r['collision_depth_p50']:.3f} "
                 f"| {r['genuine_own_p50']:.3f} | {r['energy_auroc']:.3f} "
                 f"| {r['maxlogit_auroc']:.3f} | {r['frozen_macro_f1']:.3f} "
                 f"| {r['n_drifted']:,} |")
    L.append('')
    L.append('## Reading the sweep\n')
    L.append('- **open frac** up vs the 0.036 baseline: the margin opened the space '
             '(drifted flows evicted from other applications into empty region).')
    L.append('- **collision depth p50** down vs the 0.618 baseline: even where '
             'flows still collide, the margin pushed them shallower (further out), '
             'widening the magnitude gap the energy detector rides.')
    L.append('- **energy / maxlogit AUROC** up vs the 0.930 baseline: sharper '
             'degradation detection -- the operational payoff.')
    L.append('- **frozen macro-F1** must stay near the baseline: a bigger margin '
             'that opens the space but wrecks closed-set accuracy is not adoptable.')
    L.append('')
    SWEEP_MD.write_text('\n'.join(L))
    print(f'[md] -> {SWEEP_MD}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_dir', required=True,
                    help='trained ArcFace exp dir, e.g. '
                         'exps/cesnet_multimodal_arcface_m09_s30_w16_v01/week_16')
    ap.add_argument('--m', type=float, default=None,
                    help='override m label (default: read ARCFACE_M from config)')
    ap.add_argument('--s', type=float, default=None,
                    help='override s label (default: read ARCFACE_S from config)')
    ap.add_argument('--skip_inference', action='store_true',
                    help='assume the forward .npz already exist')
    args = ap.parse_args()

    exp_dir = (ROOT / args.exp_dir) if not Path(args.exp_dir).is_absolute() else Path(args.exp_dir)
    ckpt = exp_dir / 'weights' / 'best_model.pth'
    assert ckpt.exists(), f'no best_model.pth in {exp_dir}/weights (model not trained yet?)'

    cfg_m, cfg_s = read_ms(exp_dir)
    m = args.m if args.m is not None else cfg_m
    s = args.s if args.s is not None else cfg_s
    mtag = f'm{m:.1f}'.replace('.', '')            # m0.9 -> m09
    stag = f's{s:.0f}'
    inf_dir = ROOT / f'results/inference_auditfix/week_16_arcface_{mtag}_{stag}_bs64'
    suffix = f'_w16arc_{mtag}_{stag}'

    print(f'== ArcFace sweep eval  m={m}  s={s}  ==')
    print(f'   exp_dir  {exp_dir}')
    print(f'   inf_dir  {inf_dir}')

    t0 = time.time()
    if not args.skip_inference:
        run_inference(exp_dir, s, inf_dir)

    name2idx, NCLS = load_label_mapping(Path(DATASET_ROOT))

    geo = geometry(inf_dir, name2idx, NCLS)
    print(f"[geo] open {geo['micro_open_frac']:.3f}  collide "
          f"{geo['micro_collision_frac']:.3f}  depth p50 "
          f"{geo['collision_depth_p50']:.3f}  (genuine {geo['genuine_own_p50']:.3f})")

    en_auroc, ml_auroc, gt = detector_auroc(inf_dir, ckpt, suffix)
    print(f"[det] energy AUROC {en_auroc:.3f}  maxlogit AUROC {ml_auroc:.3f}")

    macf1 = frozen_macro_f1(inf_dir)
    print(f"[f1 ] frozen all-180 macro-F1 {macf1:.3f}")

    row = dict(m=m, s=s, exp_dir=str(exp_dir),
               inference_dir=str(inf_dir),
               energy_auroc=en_auroc, maxlogit_auroc=ml_auroc,
               frozen_macro_f1=macf1,
               ground_truth=gt,
               eval_seconds=round(time.time() - t0, 1),
               **geo)
    append_row(row)
    print(f'[done] appended (m={m}, s={s}) to {SWEEP_JSON} in '
          f'{row["eval_seconds"]:.0f}s')


if __name__ == '__main__':
    main()
