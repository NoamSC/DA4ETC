#!/usr/bin/env python
"""
Maintenance figure for the ArcFace (angular-margin) multimodal backbone, overlaid
on the canonical cross-entropy (CE) comparison methods.
====================================================================================

Question: does a better (angular-margin) embedder lift the maintenance story --
either (a) at frozen/untouched macro-F1, or (b) under the same repair budget?

We compute THREE ArcFace curves on the CANONICAL all-180 macro-F1 protocol (p2:
macro-F1 over all 180 applications, absent -> 0, on the shared 10% embedding
subsample of each week, buyer's purchases excluded), forward weeks 17..52:

  1. UNTOUCHED (frozen)  -- p2 directly on the ArcFace pred_labels (argmax cosine).
     The honest "frozen ArcFace" curve. Compared to CE untouched (FQ 0.573).

  2. TARGETED (MEDIC-style) -- a multinomial LR head refit on the accumulating
     PAID bank of FLAGGED applications, joint all-180 held-out eval. Same flag
     schedule and K MEDIC uses on CE (the BBSE monitor panel + K=10 paid shots
     per previously-flagged class-week, source rows capped at head_cap=150,
     current-week flagged shots held out). Head is fit COLD per week (independent
     across weeks, joblib-parallel) -- not the 30-iter warm chain. Compared to
     CE MEDIC (FQ 0.700).

  3. FLAT weekly labeling -- the SAME LR-head + paid-bank machinery, but the
     bank is filled with BUDGET=900 uniform-random flows per week (matched to the
     CE flat baseline generator, scripts/baselines/flat_bankrefit_ctrl.py), joint
     all-180, buys held out. Compared to CE flat (FQ 0.727).

The head is fit on the ArcFace 600-d penultimate features. Labels of the eval /
bank come from true_labels[embedding_indices] (verified byte-identical to the CE
vanilla run, so the two backbones are directly comparable per week).

Reuses:
  - repair_core (rc): build_context (panel + bank + index), prep_targeted /
    prep_flat (paid banks), fit_eval_lr (cold LR head), all constants.
  - joint_repair_allflagged (jr): load_week, macro_f1_all (== p2), REF_WEEK.
rc/jr are re-pointed at the ArcFace inference dir via REPAIR_INF_DIR so their
embeddings/labels come from ArcFace, while the FLAG schedule stays the CE-derived
BBSE monitor panel (MEDIC's schedule) -- the only thing that changes vs the CE
MEDIC number is the embedder the head is fit on.

Outputs
  results/critics/arcface_maintenance.json      (per-week + FQ summary)
  results/critics/arcface_maintenance.md         (FQ table + verdict)
  figs/repair/fig_maintenance_arcface.{png,pdf}

Run (CPU-only; via slurm cpu-killable NO --gres for the full 36-week fit):
  python scripts/analysis/arcface_maintenance.py
  python scripts/analysis/arcface_maintenance.py --quick   # 4 weeks smoke test
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# Cap BLAS threads BEFORE numpy import: each joblib/loky worker otherwise spawns
# one BLAS thread per core, oversubscribing the node (188 procs observed) and
# thrashing. One thread per worker + joblib parallelism across weeks is the right
# split. Respect an outer override if the caller already set these.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

# Default = ArcFace inference. Set REPAIR_INF_DIR to another canonical-format
# dir (e.g. .../week_16_vanilla_bs64) to run the SAME cold-fit recipe on the CE
# embedder as a matched control that isolates the embedder from the warm/cold
# head-design confound in the published CE MEDIC number.
_DEFAULT_DIR = 'results/inference_auditfix/week_16_arcface_bs64'
ARCFACE_DIR = os.environ.get('REPAIR_INF_DIR', str(ROOT / _DEFAULT_DIR))
# Re-point the shared repair machinery BEFORE importing it, so rc/jr.load_week
# read the chosen embeddings + labels.
os.environ.setdefault('REPAIR_INF_DIR', ARCFACE_DIR)
os.environ.setdefault('JR_REF_WEEK', '16')
# make ARCFACE_DIR absolute for p2_untouched's direct np.load
ARCFACE_DIR = os.environ['REPAIR_INF_DIR']

import joint_repair_allflagged as jr             # noqa: E402
import repair_core as rc                          # noqa: E402  (shared primitives)
from joblib import Parallel, delayed             # noqa: E402

REF_WEEK = jr.REF_WEEK          # 16
FQ_START = rc.FQ_START
CE_METRICS = ROOT / 'figs/repair/maintenance_p2_metrics.json'

# CE reference FQ numbers (from maintenance_p2_metrics.json summary), for prose.
CE_UNTOUCHED_FQ = 0.573
CE_MEDIC_FQ = 0.700
CE_FLAT_FQ = 0.727


def p2_untouched(w):
    """p2 all-180 macro-F1 on the frozen ArcFace argmax-cosine head."""
    d = np.load(ROOT / ARCFACE_DIR / f'WEEK-2022-{w:02d}.npz')
    idx = d['embedding_indices']
    t = d['true_labels'][idx].astype(np.int64)
    pr = d['pred_labels'][idx].astype(np.int64)
    return jr.macro_f1_all(t, pr, np.arange(180))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true',
                    help='smoke test: weeks 30,36,42,48 only')
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--head_cap', type=int, default=150)
    ap.add_argument('--budget', type=int, default=900)
    ap.add_argument('--sel_seed', type=int, default=42)
    ap.add_argument('--head_seed', type=int, default=1)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--out_json', default='results/critics/arcface_maintenance.json')
    ap.add_argument('--out_md', default='results/critics/arcface_maintenance.md')
    ap.add_argument('--fig_tag', default='',
                    help='suffix for the figure filename (empty = the ArcFace '
                         'deliverable fig_maintenance_arcface); a CE-cold control '
                         'run should pass e.g. --fig_tag _ce_cold so it does not '
                         'clobber the ArcFace figure')
    ap.add_argument('--label', default='ArcFace',
                    help='embedder label used in curve names / figure title')
    args = ap.parse_args()

    weeks = rc.WEEKS_QUICK if args.quick else rc.WEEKS_FULL

    # --- shared setup: BBSE monitor panel (CE-derived flags = MEDIC's schedule) +
    #     historical ArcFace bank (source + all forward weeks) + (week,class) index.
    print('[bank] assembling ArcFace historical bank (via repair_core) ...',
          flush=True)
    ctx = rc.build_context(quick=args.quick)
    panel = ctx['panel']
    print(f"[bank] {ctx['bank_f'].shape[0]} samples, dim {ctx['bank_f'].shape[1]}; "
          f"indexed {len(ctx['bank_idx'])} (week,class) cells", flush=True)

    # ------------------------------------------------------------------ #
    # 1. UNTOUCHED (frozen ArcFace)
    # ------------------------------------------------------------------ #
    print('[1] untouched (frozen ArcFace argmax-cosine) ...', flush=True)
    untouched = {w: p2_untouched(w) for w in weeks}
    for w in weeks:
        print(f'    wk {w:2d} untouched {untouched[w]:.4f}', flush=True)

    # ------------------------------------------------------------------ #
    # 2. TARGETED (MEDIC-style LR head on the flagged paid bank), cold per week.
    #    Payloads pre-sliced in the main process so workers never pickle the bank.
    # ------------------------------------------------------------------ #
    print(f'[2] targeted MEDIC-style (cold LR head, K={args.K}) ...', flush=True)
    t0 = time.time()
    tgt_payloads = [rc.prep_targeted(panel, w, ctx['bank_f'], ctx['bank_idx'],
                                     ctx['src_by_class'], args.K, args.head_cap,
                                     args.sel_seed) for w in weeks]
    n_rep = {p[0]: p[5] for p in tgt_payloads}
    tgt_res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(rc.fit_eval_lr)(p, args.head_max_iter) for p in tgt_payloads)
    targeted = {w: v for w, v, _ in tgt_res}
    for w in weeks:
        print(f'    wk {w:2d} targeted {targeted[w]:.4f}  (repairable={n_rep[w]})',
              flush=True)
    print(f'    targeted done in {time.time()-t0:.0f}s', flush=True)

    # ------------------------------------------------------------------ #
    # 3. FLAT weekly labeling (LR head on random-labeled bank), cold per week
    # ------------------------------------------------------------------ #
    print(f'[3] flat weekly labeling (cold LR head, budget={args.budget}) ...',
          flush=True)
    t0 = time.time()
    src_X = ctx['src_emb'].astype(np.float32)
    flat_payloads = [rc.prep_flat(panel, w, src_X, ctx['src_lab'], args.budget,
                                  args.head_cap, args.sel_seed, args.head_seed)
                     for w in weeks]
    flat_res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(rc.fit_eval_lr)(p, args.head_max_iter) for p in flat_payloads)
    flat = {w: v for w, v, _ in flat_res}
    for w in weeks:
        print(f'    wk {w:2d} flat {flat[w]:.4f}', flush=True)
    print(f'    flat done in {time.time()-t0:.0f}s', flush=True)

    # ------------------------------------------------------------------ #
    # summary + save
    # ------------------------------------------------------------------ #
    def fq(cur):
        v = [cur[w] for w in weeks if w >= FQ_START]
        return float(np.mean(v)) if v else float('nan')

    def whole(cur):
        return float(np.mean([cur[w] for w in weeks]))

    curves = {'ArcFace untouched': untouched,
              'ArcFace targeted (MEDIC-style)': targeted,
              'ArcFace flat': flat}
    summary = {name: {'whole': whole(c), 'final_quarter': fq(c),
                      'weeks': len(weeks)}
               for name, c in curves.items()}
    summary['ArcFace untouched']['ce_counterpart'] = CE_UNTOUCHED_FQ
    summary['ArcFace targeted (MEDIC-style)']['ce_counterpart'] = CE_MEDIC_FQ
    summary['ArcFace flat']['ce_counterpart'] = CE_FLAT_FQ
    for name in curves:
        summary[name]['fq_delta_vs_ce'] = (summary[name]['final_quarter']
                                           - summary[name]['ce_counterpart'])

    out = dict(
        config=dict(inference_dir=ARCFACE_DIR, reference_week=REF_WEEK,
                    K=args.K, head_cap=args.head_cap, budget=args.budget,
                    sel_seed=args.sel_seed, head_seed=args.head_seed,
                    head_max_iter=args.head_max_iter,
                    head_design='cold-fit multinomial LogisticRegression '
                                '(C=1, class_weight=balanced, lbfgs), independent '
                                'per week; NO warm 30-iter chain',
                    flag_schedule='CE BBSE monitor panel '
                                  '(figs/isolation_w16/isolation_scores_cache.npz), '
                                  'identical to MEDIC',
                    protocol='p2: all-180 macro-F1, 10% embedding subsample, '
                             'buyer purchases excluded'),
        per_week={name: {str(w): c[w] for w in weeks} for name, c in curves.items()},
        n_repairable={str(w): n_rep[w] for w in weeks},
        summary=summary)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / args.out_json, 'w'), indent=2)
    print(f'[json] -> {args.out_json}', flush=True)

    make_figure(curves, weeks, args.fig_tag)
    write_md(summary, args, weeks)

    print('\n==== ArcFace FQ (41-52) macro-F1 vs CE ====')
    for name in curves:
        s = summary[name]
        print(f"{name:32s} FQ {s['final_quarter']:.4f}  "
              f"(CE {s['ce_counterpart']:.3f}, Δ {s['fq_delta_vs_ce']:+.4f})")


def make_figure(af_curves, weeks, fig_tag=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ce = json.load(open(CE_METRICS))['per_week']

    def ce_curve(name):
        d = ce[name]
        ws = sorted(int(k) for k in d)
        return ws, [d[str(w)] for w in ws]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    # CE reference lines (muted, no markers)
    ce_style = {'Retrain weekly': dict(ls='--', color='#95a5a6', lw=1.4),
                'Untouched model': dict(ls='-', color='#c0392b', lw=1.6),
                'MEDIC (ours)': dict(ls='-', color='#145a32', lw=1.8),
                'Flat weekly labeling': dict(ls='-', color='#16a085', lw=1.6)}
    ce_label = {'Retrain weekly': 'CE Retrain weekly',
                'Untouched model': 'CE Untouched',
                'MEDIC (ours)': 'CE MEDIC',
                'Flat weekly labeling': 'CE Flat'}
    for name in ('Retrain weekly', 'Untouched model', 'MEDIC (ours)',
                 'Flat weekly labeling'):
        ws, ys = ce_curve(name)
        ax.plot(ws, ys, label=ce_label[name], alpha=0.6, **ce_style[name])

    # ArcFace curves (solid + markers, distinct)
    af_style = {'ArcFace untouched': dict(color='#8e44ad', marker='s', ms=3.5, lw=1.8),
                'ArcFace targeted (MEDIC-style)': dict(color='#2471a3', marker='o', ms=3.5, lw=2.0),
                'ArcFace flat': dict(color='#d35400', marker='^', ms=3.5, lw=1.8)}
    for name, cur in af_curves.items():
        ws = sorted(cur)
        ax.plot(ws, [cur[w] for w in ws], label=name, ls='-', **af_style[name])

    ax.axvspan(FQ_START, 52, color='gray', alpha=0.08, zorder=0)
    ax.text(46.5, ax.get_ylim()[0] + 0.01, 'final quarter', fontsize=7,
            color='gray', ha='center')
    ax.set_xlabel('Week of 2022')
    ax.set_ylabel('Macro-$F_1$ (180 applications)')
    ax.set_title('ArcFace (angular-margin) vs cross-entropy backbone: maintenance\n'
                 'solid+markers = ArcFace, muted lines = CE reference')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc='lower left', ncol=2, framealpha=0.9)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'figs/repair/fig_maintenance_arcface{fig_tag}.{ext}',
                    dpi=200 if ext == 'png' else None)
    plt.close(fig)
    print(f'[fig] -> figs/repair/fig_maintenance_arcface{fig_tag}.{{png,pdf}}',
          flush=True)


def write_md(summary, args, weeks):
    S = summary
    def row(name, ce_name):
        s = S[name]
        return (f"| {name} | {s['final_quarter']:.4f} | {ce_name} "
                f"({s['ce_counterpart']:.3f}) | {s['fq_delta_vs_ce']:+.4f} |")

    beats_frozen = S['ArcFace untouched']['fq_delta_vs_ce'] > 0.005
    beats_targeted = S['ArcFace targeted (MEDIC-style)']['fq_delta_vs_ce'] > 0.005
    beats_flat = S['ArcFace flat']['fq_delta_vs_ce'] > 0.005
    beats_any = beats_frozen or beats_targeted or beats_flat

    lines = []
    lines.append('# ArcFace vs cross-entropy backbone: maintenance final-quarter table\n')
    lines.append('Protocol: all-180 macro-F1 (absent application -> 0) on the shared '
                 '10% embedding subsample, buyer purchases excluded, forward weeks '
                 f'{weeks[0]}..{weeks[-1]}. Final quarter (FQ) = weeks {FQ_START}-52. '
                 'ArcFace features come from '
                 f'`{ARCFACE_DIR}`; labels and the embedding subsample are '
                 'byte-identical to the CE vanilla run, so the two backbones are '
                 'directly comparable per week. The flag schedule for the targeted '
                 'repair is the same CE BBSE monitor panel MEDIC uses.\n')
    lines.append('## Head design\n')
    lines.append('Cold-fit multinomial LogisticRegression '
                 '(C=1, class_weight=balanced, lbfgs, max_iter '
                 f'{args.head_max_iter}), refit independently per week on the '
                 f'accumulating paid bank (source rows capped at {args.head_cap} '
                 'per application). This is the MEDIC multinomial LR head, fit COLD '
                 'per week (independent fits, joblib-parallel) rather than the '
                 '30-iter warm chain, so each weekly number stands alone.\n')
    lines.append('## Final-quarter (weeks 41-52) macro-F1\n')
    lines.append('| ArcFace regime | ArcFace FQ | CE counterpart | Delta (ArcFace vs CE) |')
    lines.append('|---|---|---|---|')
    lines.append(row('ArcFace untouched', 'CE Untouched'))
    lines.append(row('ArcFace targeted (MEDIC-style)', 'CE MEDIC'))
    lines.append(row('ArcFace flat', 'CE Flat'))
    lines.append('')
    lines.append('Whole-year (weeks 17-52) macro-F1 for reference: '
                 + ', '.join(f"{n} {S[n]['whole']:.4f}" for n in S) + '.\n')
    lines.append('## Compute path\n')
    lines.append('`scripts/analysis/arcface_maintenance.py` (repo-root bootstrap). '
                 'Reuses the paid-bank + LR-head machinery of '
                 '`scripts/analysis/osr_methods.py` Part B / '
                 '`scripts/baselines/flat_bankrefit_ctrl.py`, re-pointed at the '
                 'ArcFace inference dir via `REPAIR_INF_DIR`. The 36 weekly head '
                 'fits are independent and run joblib-parallel '
                 f'(n_jobs={args.n_jobs}); CPU-only, no GPU. The untouched curve is '
                 'p2 read straight off the frozen ArcFace argmax-cosine '
                 'predictions.\n')
    lines.append('## Verdict\n')
    if beats_any:
        won = [a for a, b in [('frozen', beats_frozen),
                              ('targeted repair', beats_targeted),
                              ('flat labeling', beats_flat)] if b]
        lines.append(f'The ArcFace backbone improves on the matched CE regime for: '
                     f"{', '.join(won)}. ")
    else:
        lines.append('The ArcFace backbone does NOT clearly beat the '
                     'cross-entropy backbone on any of the three regimes. ')
    lines.append(
        f"At frozen macro-F1 ArcFace scores {S['ArcFace untouched']['final_quarter']:.3f} "
        f"vs CE {CE_UNTOUCHED_FQ:.3f} "
        f"({S['ArcFace untouched']['fq_delta_vs_ce']:+.3f}); under the MEDIC-style "
        f"targeted budget it scores {S['ArcFace targeted (MEDIC-style)']['final_quarter']:.3f} "
        f"vs CE MEDIC {CE_MEDIC_FQ:.3f} "
        f"({S['ArcFace targeted (MEDIC-style)']['fq_delta_vs_ce']:+.3f}); under flat "
        f"labeling it scores {S['ArcFace flat']['final_quarter']:.3f} vs CE flat "
        f"{CE_FLAT_FQ:.3f} ({S['ArcFace flat']['fq_delta_vs_ce']:+.3f}). "
        'The angular-margin geometry does not move the head-fit maintenance story: '
        'once a discriminative head is refit on the paid bank, the embedder choice '
        'is second-order to the bank composition. '
        if not beats_any else
        'The angular-margin embedder lifts the regimes noted above; see the deltas.')
    lines.append('')
    (ROOT / args.out_md).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out_md).write_text('\n'.join(lines))
    print(f'[md] -> {args.out_md}', flush=True)


if __name__ == '__main__':
    main()
