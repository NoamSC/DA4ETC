#!/usr/bin/env python
"""
Soft-windowing (EMA / exponential recency) bank-management repair arms.
====================================================================================
Sibling of scripts/analysis/bank_management_repair.py -- reuses the shared P2
machinery in repair_core (build_context, eval_split, source cap, MAHA_SHRINK/
MAHA_MIN_ROWS geometry, macro_f1_all via jr) and ADDS exponential recency
weighting as a SMOOTH alternative to the hard 5-week drift-triggered window.

HYPOTHESIS
  A hard 5-week window either KEEPS a stale regime (accumulate) or FORGETS it in one
  cliff. An EMA-weighted class prototype instead lets old regimes FADE continuously
  while the current regime dominates -- fixing the "smeared centroid" that made
  ArcFace+Maha collapse after multiple jumps (app-36 dropped -0.329 after its 2nd
  jump). Prediction: EMA helps the Maha CENTROID (a weighted mean) more than the LR
  head (which already re-weights internally), and may accumulate toward flat (0.727).

RECENCY WEIGHT
  A bank sample collected at week t, evaluated at query week w, gets
      weight = 0.5 ** ((w - t) / H)          (half-life H weeks)
  So a sample H weeks old counts half; 2H weeks old a quarter; etc.
  SOURCE-WEEK (t = REF_WEEK = 16) rows: the formula would decay them to ~0 by the FQ
  (w=41..52 => 0.5**(25/H) ~ 1e-4 at H=2). We instead FLOOR the source weight at a
  small constant prior SRC_FLOOR = 0.05 (state-of-record choice): source acts as a
  faint "old labels for non-degraded apps" prior that never fully vanishes, matching
  the role source plays in every hard-window arm (source is always in the bank,
  capped 150/app). Non-source fresh rows use the pure exponential (no floor).
  Covariance is NOT EMA-weighted -- only the class MEAN is recency-weighted; the tied
  shrinkage covariance is computed exactly as osr.fit_class_gaussians (centered on the
  weighted mean) so the geometry stays comparable to the CE/ArcFace Maha anchors.

ARMS  (--arm; JSON written incrementally)
  ema_maha : tied-cov Gaussian head, class mean = recency-weighted mean of bank rows.
             Runs on BOTH --embedder ce (controlled vs CE Maha anchors) and
             --embedder arcface (the prototype direction where collapse was worst).
             Sweep --half_life in {2,4,8}.
  ema_lr   : multinomial LogisticRegression, sample_weight = the same recency decay.
             CE embedder. Sweep --half_life in {2,4,8}.
  The bank ROWS entering each arm are the SAME accumulating paid bank as
  medic_*_accumulate (source cap 150 + K shots per previously-flagged (class,week) +
  current-week held shots); only the WEIGHTING of those rows differs. Same eval_split
  as all bank_management arms => only bank-weighting changes.

ANCHORS (references, not recomputed)
  flat 0.727 | CE+MEDIC (LR accumulate) 0.670 | CE+Maha (accumulate) 0.631 (FQ;
  the honest converged number -- 0.672 was a mid-year window, do NOT use it).

OUTPUTS
  results/critics/ema_bank_repair.{json,md}
  figs/critics/fig_ema_bank_repair.png

RUN (CPU-only, slurm cpu-killable, NO gpu gres)
  python scripts/analysis/ema_bank_repair.py --arm ema_maha --embedder ce --half_life 4
  python scripts/analysis/ema_bank_repair.py --arm all           # ce+arcface x {2,4,8}
  python scripts/analysis/ema_bank_repair.py --quick
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

# Embedder directory is selected per-arm via REPAIR_INF_DIR BEFORE importing the
# repair modules (they bind INF_DIR at import). We therefore set it here from argv
# so a single process runs a single embedder; the slurm array runs one embedder per
# task. Default = CE vanilla (the MEDIC/flat backbone the anchors are defined on).
_CE_DIR = str(ROOT / 'results/inference_auditfix/week_16_vanilla_bs64')
_ARCFACE_DIR = str(ROOT / 'results/inference_auditfix/week_16_arcface_bs64')


def _select_embedder(argv):
    emb = 'ce'
    for i, a in enumerate(argv):
        if a == '--embedder' and i + 1 < len(argv):
            emb = argv[i + 1]
        elif a.startswith('--embedder='):
            emb = a.split('=', 1)[1]
    d = _ARCFACE_DIR if emb == 'arcface' else _CE_DIR
    os.environ['REPAIR_INF_DIR'] = d
    os.environ.setdefault('JR_REF_WEEK', '16')
    return emb, d


_EMBEDDER, INF_DIR = _select_embedder(sys.argv)

# Import AFTER REPAIR_INF_DIR is fixed so jr.load_week resolves the right dir.
import repair_core as rc                            # noqa: E402  (shared primitives)
import joint_repair_allflagged as jr              # noqa: E402
import osr_methods as osr                         # noqa: E402  (maha_min_dist)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from joblib import Parallel, delayed              # noqa: E402


def load_existing(path):
    if path.exists():
        try:
            return json.load(open(path))
        except Exception:
            pass
    return None

REF_WEEK = jr.REF_WEEK
FQ_START = rc.FQ_START
N_CLASSES = rc.N_CLASSES
SRC_FLOOR = 0.05          # floored prior weight for source-week rows (see docstring)

# reference anchors printed in the table (not recomputed)
ANCHORS = {
    'flat':               ('CE flat',                 0.727),
    'medic_lr':           ('CE MEDIC (LR accumulate)', 0.670),
    'maha_accumulate_ce': ('CE Maha accumulate',      0.631),
}


# --------------------------------------------------------------------------- #
# Recency weights. `weeks_of_rows` is the collection week t per bank row; `w` is the
# query week. Source rows (t == REF_WEEK) are floored at SRC_FLOOR.
# --------------------------------------------------------------------------- #
def recency_weights(weeks_of_rows, w, H):
    t = np.asarray(weeks_of_rows, dtype=np.float64)
    wt = 0.5 ** ((w - t) / float(H))
    wt[t == REF_WEEK] = np.maximum(wt[t == REF_WEEK], SRC_FLOOR)
    return wt


# --------------------------------------------------------------------------- #
# Weighted tied-covariance Gaussian: recency-weighted per-class MEAN, tied shrinkage
# covariance computed exactly like osr.fit_class_gaussians (unweighted scatter about
# the weighted mean; covariance NOT EMA-weighted). Prediction via osr.maha_min_dist
# so the distance geometry is identical to the Maha anchors.
# --------------------------------------------------------------------------- #
def fit_class_gaussians_weighted(emb, lab, sw, num_classes, shrink=rc.MAHA_SHRINK):
    """Recency-weighted per-class MEAN + tied shrinkage covariance. BUG-2 fix
    (consistent with repair_core.maha_predict): a class with any positive weight
    gets a centroid (so K-shot repaired classes don't vanish); only classes with
    >= rc.MAHA_MIN_ROWS rows contribute to the shared covariance."""
    D = emb.shape[1]
    means = np.full((num_classes, D), np.nan)
    valid = np.zeros(num_classes, bool)
    acc = np.zeros((D, D))
    n_tot = 0
    ncov = 0
    for c in range(num_classes):
        m = lab == c
        nc = int(m.sum())
        if nc == 0:
            continue
        Xc = emb[m]
        wc = sw[m]
        sw_sum = wc.sum()
        if sw_sum <= 0:
            continue
        mu = (Xc * wc[:, None]).sum(0) / sw_sum        # recency-weighted mean
        means[c] = mu
        valid[c] = True                                # centroid for EVERY present class
        if nc >= rc.MAHA_MIN_ROWS:                     # need >=2 rows for scatter
            Xd = Xc - mu                               # scatter about weighted mean
            acc += Xd.T @ Xd                           # covariance NOT reweighted
            n_tot += nc
            ncov += 1
    cov = acc / max(n_tot - ncov, 1)
    cov = (1 - shrink) * cov + shrink * np.eye(D) * np.trace(cov) / D
    prec = np.linalg.pinv(cov)
    return means, prec, valid


# --------------------------------------------------------------------------- #
# Bank assembly: the SAME accumulating paid bank as medic_accumulate, but carrying
# the collection week per row so we can weight. Mirrors rc.prep_targeted but
# returns (Xb, yb, wk_of_row) instead of an unweighted finalize.
# --------------------------------------------------------------------------- #
def prep_ema_bank(w, panel, bank_f, bank_idx, src_by_class, bank_w,
                  K, head_cap, seed):
    flagged_weeks = panel['flagged_weeks']
    emb_e, lab_e, held, repairable, shots = rc.eval_split(panel, w, K, seed)
    rng = np.random.default_rng(seed)
    Xb, yb, wk = [], [], []
    # source (capped) -- carry REF_WEEK as collection week
    for cc, ii in src_by_class.items():
        jj = ii[rng.choice(len(ii), min(head_cap, len(ii)), replace=False)]
        Xb.append(bank_f[jj]); yb.append(np.full(len(jj), cc))
        wk.append(np.full(len(jj), REF_WEEK))
    # accumulating paid shots for every previously-flagged (class, week)
    for cc in range(N_CLASSES):
        for u in flagged_weeks[cc]:
            if u >= w:
                break
            ii = bank_idx.get((u, cc))
            if ii is None or len(ii) == 0:
                continue
            r2 = np.random.RandomState((cc * 1000 + u) % (2**31))
            r = ii[r2.choice(len(ii), min(K, len(ii)), replace=False)]
            Xb.append(bank_f[r]); yb.append(np.full(len(r), cc))
            wk.append(np.full(len(r), u))
    # current-week fresh shots (held out of eval), collection week = w
    for c, sidx in shots.items():
        Xb.append(emb_e[sidx].astype(np.float32)); yb.append(np.full(len(sidx), c))
        wk.append(np.full(len(sidx), w))
    Xb = np.vstack(Xb).astype(np.float64)
    yb = np.concatenate(yb)
    wk = np.concatenate(wk)
    em = ~held
    return (w, Xb, yb, wk, emb_e[em].astype(np.float64), lab_e[em],
            len(repairable))


# --------------------------------------------------------------------------- #
# Per-week fit+eval workers (joblib). H = half-life.
# --------------------------------------------------------------------------- #
def _fit_eval_ema_maha(payload, H, shrink=1e-2):
    w, Xb, yb, wk, X_eval, y_eval, extra = payload
    sw = recency_weights(wk, w, H)
    means, prec, valid = fit_class_gaussians_weighted(Xb, yb, sw, N_CLASSES,
                                                      shrink=shrink)
    _, pred = osr.maha_min_dist(X_eval, means, prec, valid)
    return w, jr.macro_f1_all(y_eval, pred, np.arange(N_CLASSES)), extra


def _fit_eval_ema_lr(payload, H, head_max_iter):
    w, Xb, yb, wk, X_eval, y_eval, extra = payload
    sw = recency_weights(wk, w, H)
    clf = LogisticRegression(max_iter=head_max_iter, C=1.0,
                             class_weight='balanced', solver='lbfgs',
                             n_jobs=1).fit(Xb, yb, sample_weight=sw)
    pred = clf.predict(X_eval)
    return w, jr.macro_f1_all(y_eval, pred, np.arange(N_CLASSES)), extra


def run_ema(kind, H, weeks, ctx, args):
    """kind in {'ema_maha','ema_lr'}. Build EMA payloads then fit heads (joblib)."""
    panel = ctx['panel']; bank_f = ctx['bank_f']; bank_idx = ctx['bank_idx']
    sbc = ctx['src_by_class']; bank_w = ctx['bank_w']
    K, cap, seed = args.K, args.head_cap, args.sel_seed
    t0 = time.time()
    payloads = [prep_ema_bank(w, panel, bank_f, bank_idx, sbc, bank_w, K, cap, seed)
                for w in weeks]
    n_rep = {p[0]: p[6] for p in payloads}
    if kind == 'ema_maha':
        res = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(_fit_eval_ema_maha)(p, H) for p in payloads)
    else:
        res = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(_fit_eval_ema_lr)(p, H, args.head_max_iter) for p in payloads)
    curve = {w: v for w, v, _ in res}
    fq = np.mean([curve[w] for w in weeks if w >= FQ_START])
    print(f'[{kind} H={H} {_EMBEDDER}] {len(weeks)}wk {time.time()-t0:.0f}s '
          f'FQ={fq:.4f}', flush=True)
    return curve, n_rep


def build_ctx(args):
    """Shared bank via repair_core, plus bank_w exposed so each row's collection
    week is available for recency weighting."""
    print('[bank] assembling historical bank (via repair_core) ...', flush=True)
    c = rc.build_context(quick=False)
    panel = c['panel']
    flagged_weeks = panel['flagged_weeks']
    bank_f = c['bank_f']; bank_w = c['bank_w']
    bank_idx = c['bank_idx']; src_by_class = c['src_by_class']
    src_emb, src_lab = c['src_emb'], c['src_lab']
    print(f'[bank] {bank_f.shape[0]} samples, dim {bank_f.shape[1]} '
          f'({_EMBEDDER}); indexed {len(bank_idx)} (week,class) cells', flush=True)
    return dict(panel=panel, flagged_weeks=flagged_weeks,
                bank_f=bank_f, bank_idx=bank_idx,
                src_by_class=src_by_class, bank_w=bank_w)


def _key(kind, H, emb):
    return f'{kind}_H{H}_{emb}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='all',
                    help="'all' or comma-list of: ema_maha, ema_lr")
    ap.add_argument('--embedder', default='ce', choices=['ce', 'arcface'],
                    help='ce (default) or arcface. ema_lr always uses ce.')
    ap.add_argument('--half_life', default='2,4,8',
                    help="comma list of half-lives (weeks), e.g. '4' or '2,4,8'")
    ap.add_argument('--quick', action='store_true',
                    help='smoke test: weeks 30,36,42,48 only')
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--head_cap', type=int, default=150)
    ap.add_argument('--sel_seed', type=int, default=42)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--out_json', default='results/critics/ema_bank_repair.json')
    ap.add_argument('--out_md', default='results/critics/ema_bank_repair.md')
    ap.add_argument('--fig', default='figs/critics/fig_ema_bank_repair.png')
    ap.add_argument('--no_fig', action='store_true')
    args = ap.parse_args()

    weeks = [30, 36, 42, 48] if args.quick else list(range(17, 53))
    arms = (['ema_maha', 'ema_lr'] if args.arm == 'all'
            else [a.strip() for a in args.arm.split(',')])
    for a in arms:
        assert a in ('ema_maha', 'ema_lr'), f'unknown arm {a}'
    Hs = [int(h) for h in args.half_life.split(',')]
    # ema_lr is CE-only by construction; if arcface requested, LR still uses CE dir.
    emb_tag = _EMBEDDER

    ctx = build_ctx(args)

    out_path = ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing(out_path)
    if existing and not args.quick and existing.get('config', {}).get('quick') is False:
        out = existing
    else:
        out = dict(config=dict(reference_week=REF_WEEK, K=args.K,
                               head_cap=args.head_cap, sel_seed=args.sel_seed,
                               head_max_iter=args.head_max_iter,
                               src_floor=SRC_FLOOR, quick=args.quick,
                               weight='0.5**((w-t)/H), source floored at src_floor',
                               protocol='p2 all-180 macro-F1, week16 subsample, '
                                        'buys excluded, fwd 17..52, FQ 41..52, '
                                        'BBSE monitor PANEL flags; only bank '
                                        'weighting differs'),
                   per_week={}, n_repairable={}, summary={})
    out.setdefault('per_week', {}); out.setdefault('n_repairable', {})
    out.setdefault('summary', {})

    def fq(cur):
        v = [cur[w] for w in weeks if w >= FQ_START]
        return float(np.mean(v)) if v else float('nan')

    def whole(cur):
        return float(np.mean([cur[w] for w in weeks]))

    for arm in arms:
        this_emb = 'ce' if arm == 'ema_lr' else emb_tag
        for H in Hs:
            key = _key(arm, H, this_emb)
            print(f'\n=== {key} ===', flush=True)
            curve, n_rep = run_ema(arm, H, weeks, ctx, args)
            out['per_week'][key] = {str(w): curve[w] for w in weeks}
            out['n_repairable'][key] = {str(w): n_rep[w] for w in weeks}
            out['summary'][key] = dict(arm=arm, half_life=H, embedder=this_emb,
                                       final_quarter=fq(curve), whole=whole(curve))
            json.dump(out, open(out_path, 'w'), indent=2)   # incremental-safe
            print(f'[json] -> {args.out_json} ({key} saved)', flush=True)

    write_md(out, weeks, args)
    if not args.no_fig:
        try:
            make_figure(out, weeks, args)
        except Exception as e:
            print(f'[fig] skipped: {e}', flush=True)

    print('\n==== FQ (41-52) macro-F1 ====')
    for key, s in sorted(out['summary'].items()):
        print(f"{key:26s} FQ {s['final_quarter']:.4f}  whole {s['whole']:.4f}")
    print('anchors: flat 0.727 | CE+MEDIC(LR acc) 0.670 | CE+Maha(acc) 0.631')


def _verdict(out):
    S = out['summary']
    lines = []
    flat = ANCHORS['flat'][1]
    medic = ANCHORS['medic_lr'][1]
    maha_acc = ANCHORS['maha_accumulate_ce'][1]

    def best_of(arm, emb):
        cand = {k: v for k, v in S.items()
                if v['arm'] == arm and v['embedder'] == emb}
        if not cand:
            return None
        k = max(cand, key=lambda kk: cand[kk]['final_quarter'])
        return k, cand[k]['final_quarter'], cand[k]['half_life']

    b_maha_ce = best_of('ema_maha', 'ce')
    b_maha_af = best_of('ema_maha', 'arcface')
    b_lr = best_of('ema_lr', 'ce')

    if b_maha_ce:
        k, v, H = b_maha_ce
        lines.append(f"Best EMA-Maha (CE): H={H} FQ {v:.4f} "
                     f"(vs CE+Maha accumulate {maha_acc:.3f}, Δ {v-maha_acc:+.3f}; "
                     f"vs flat {flat:.3f}, Δ {v-flat:+.3f}).")
    if b_maha_af:
        k, v, H = b_maha_af
        lines.append(f"Best EMA-Maha (ArcFace): H={H} FQ {v:.4f} "
                     f"(vs flat {flat:.3f}, Δ {v-flat:+.3f}).")
    if b_lr:
        k, v, H = b_lr
        lines.append(f"Best EMA-LR (CE): H={H} FQ {v:.4f} "
                     f"(vs CE+MEDIC accumulate {medic:.3f}, Δ {v-medic:+.3f}; "
                     f"vs flat {flat:.3f}, Δ {v-flat:+.3f}).")

    # does EMA help Maha more than LR? (the smeared-mean prediction)
    if b_maha_ce and b_lr:
        maha_lift = b_maha_ce[1] - maha_acc
        lr_lift = b_lr[1] - medic
        if maha_lift > lr_lift + 0.005:
            lines.append(f"EMA helps the Maha CENTROID more than the LR head "
                         f"(+{maha_lift:.3f} vs +{lr_lift:.3f} over accumulate): "
                         f"supports the smeared-mean prediction.")
        else:
            lines.append(f"EMA does NOT help Maha more than LR "
                         f"(Maha +{maha_lift:.3f} vs LR +{lr_lift:.3f}): "
                         f"smeared-mean prediction not confirmed.")

    reaches_flat = [k for k, v in S.items() if v['final_quarter'] >= flat - 0.005]
    if reaches_flat:
        lines.append("Reaches flat (within 0.005): " + ', '.join(sorted(reaches_flat)))
    else:
        lines.append(f"No EMA config reaches flat ({flat:.3f}); soft-windowing does "
                     f"not close the gap at this budget/K.")
    return lines


def write_md(out, weeks, args):
    S = out['summary']
    lines = ['# Soft-windowing (EMA recency) bank-management repair\n']
    lines.append('Protocol P2: all-180 macro-F1 (absent app -> 0), week-16 subsample '
                 '(vanilla for CE arms, arcface dir for arcface arms), buys excluded, '
                 f'forward weeks {weeks[0]}..{weeks[-1]}, FQ = weeks {FQ_START}-52, '
                 'cold per-week head refit, source cap 150/app, K=10, BBSE monitor '
                 'PANEL flags. Recency weight = 0.5**((w-t)/H); source-week rows '
                 f'floored at {SRC_FLOOR}. Same accumulating paid bank + same '
                 'eval_split as MEDIC-accumulate; only row WEIGHTING differs. '
                 'Covariance is NOT EMA-weighted (mean only).\n')
    lines.append('## Final-quarter (weeks 41-52) macro-F1\n')
    lines.append('| Arm | Embedder | Half-life | FQ macro-F1 | Whole-year |')
    lines.append('|---|---|---|---|---|')
    for key in sorted(S):
        s = S[key]
        lines.append(f"| {s['arm']} | {s['embedder']} | {s['half_life']} | "
                     f"{s['final_quarter']:.4f} | {s['whole']:.4f} |")
    lines.append('')
    lines.append('Reference anchors (not recomputed): CE flat 0.727, '
                 'CE+MEDIC (LR accumulate) 0.670, CE+Maha (accumulate) 0.631.\n')
    lines.append('## Verdict\n')
    for l in _verdict(out):
        lines.append('- ' + l)
    lines.append('')
    (ROOT / args.out_md).write_text('\n'.join(lines))
    print(f'[md] -> {args.out_md}', flush=True)


def make_figure(out, weeks, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    S = out['summary']

    series = {
        ('ema_maha', 'ce'):      ('EMA-Maha (CE)',      '#c0392b', 'o'),
        ('ema_maha', 'arcface'): ('EMA-Maha (ArcFace)', '#8e44ad', 's'),
        ('ema_lr', 'ce'):        ('EMA-LR (CE)',        '#16a085', '^'),
    }
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for (arm, emb), (label, col, mk) in series.items():
        pts = sorted((s['half_life'], s['final_quarter']) for s in S.values()
                     if s['arm'] == arm and s['embedder'] == emb)
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker=mk, color=col, lw=1.8, label=label)
        for x, y in pts:
            ax.text(x, y + 0.003, f'{y:.3f}', ha='center', fontsize=7.5, color=col)
    for name, val, ls, c in [('flat (0.727)', 0.727, '--', '#d35400'),
                             ('CE+MEDIC acc (0.670)', 0.670, ':', '#2471a3'),
                             ('CE+Maha acc (0.631)', 0.631, '-.', '#7f8c8d')]:
        ax.axhline(val, ls=ls, color=c, lw=1.4, label=name)
    ax.set_xlabel('EMA half-life H (weeks)')
    ax.set_ylabel('FQ (weeks 41-52) macro-$F_1$')
    ax.set_title('Soft-windowing: FQ macro-F1 vs EMA half-life')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='best')
    plt.tight_layout()
    (ROOT / args.fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / args.fig, dpi=200)
    plt.close(fig)
    print(f'[fig] -> {args.fig}', flush=True)


if __name__ == '__main__':
    main()
