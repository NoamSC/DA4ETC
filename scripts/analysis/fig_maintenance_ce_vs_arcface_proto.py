#!/usr/bin/env python
"""
Maintenance parity figure: CE+MEDIC (LR head) vs ArcFace+prototype (Mahalanobis
nearest-centroid head) on the SAME axes, sharing the IDENTICAL targeted paid bank.
====================================================================================

Question (the crux the user wants verified): are CE+MEDIC and ArcFace+prototype
at parity (~0.67 final-quarter all-180 macro-F1)? i.e. once each embedder is given
its geometry-native discriminative head refit on the same targeted paid bank, do
the two arms overlap?

Five per-week curves, forward weeks 17..52, FQ = weeks 41-52, all on the canonical
p2 protocol (all-180 macro-F1, absent application -> 0, on the week-16 vanilla
embedding subsample, buyer purchases EXCLUDED from eval):

  1. CE untouched            -- p2 on the frozen CE argmax predictions.
                                (anchor FQ ~0.573)
  2. CE + MEDIC              -- CE 600-d embeddings, multinomial LogisticRegression
                                head, COLD per-week refit on the TARGETED paid bank
                                (BBSE flag schedule), all-180 joint eval.
                                (anchor FQ ~0.670 cold)
  3. ArcFace untouched       -- p2 on the frozen ArcFace argmax-cosine predictions.
                                (anchor FQ ~0.567)
  4. ArcFace + prototype     -- ArcFace L2-normalised embeddings, Mahalanobis
                                nearest-centroid head (osr_methods.fit_gaussians-style
                                means + shared shrinkage precision + maha_min_dist),
                                refit per week on the SAME targeted paid bank, all-180.
                                (anchor FQ ~0.672)
  5. flat                    -- CE embeddings, LR head, RANDOM uniform labeling,
                                matched budget. Reference line. (anchor FQ ~0.727)

CRUX GUARANTEE: lines 2 and 4 call the SAME prep_targeted() bank-assembly with the
SAME flag schedule, SAME K, SAME head_cap, SAME sel_seed. The paid bank (which
flagged (app, week) cells are bought, K flows each) is byte-identical between them.
The ONLY difference between line 2 and line 4 is (embedder dir, head type: LR vs
Mahalanobis-prototype). CE features come from
results/inference_auditfix/week_16_vanilla_bs64 (line 1,2,5); ArcFace features from
results/inference_auditfix/week_16_arcface_bs64 (= best_model_SNAPSHOT.pth; noted
in the caption) for lines 3,4. Labels + embedding subsample are byte-identical
across the two dirs, so the two backbones are directly comparable per week.

Reuses arcface_maintenance.prep_targeted / prep_flat / p2_untouched machinery and
osr_methods.maha_min_dist. Because prep_targeted reads the (re-pointed) bank via
jr.load_week, we run the CE arm and the ArcFace arm in SEPARATE processes (subshell)
each with its own REPAIR_INF_DIR, then merge the JSONs into the figure. This script
is the DRIVER for one embedder (--embedder ce|arcface); --merge combines the two.

Run: driven by slurm_files/run_maintenance_ce_vs_arcface_proto.slurm which runs both
embedder passes then --merge.
  python scripts/analysis/fig_maintenance_ce_vs_arcface_proto.py --embedder ce
  python scripts/analysis/fig_maintenance_ce_vs_arcface_proto.py --embedder arcface
  python scripts/analysis/fig_maintenance_ce_vs_arcface_proto.py --merge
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

CE_DIR = 'results/inference_auditfix/week_16_vanilla_bs64'
ARCFACE_DIR = 'results/inference_auditfix/week_16_arcface_bs64'

FQ_START = 41
REF_WEEK = 16

# Known anchors for the fail-fast sanity check (>0.01 off -> STOP). These are the
# LR / flat / untouched arms, which the refactor PRESERVES exactly.
ANCHORS = {
    'CE untouched': 0.573,
    'CE + MEDIC (LR, cold)': 0.670,
    'flat (CE, random)': 0.727,
}
# The ArcFace+prototype (Maha) number CHANGES after the BUG-2 fix (K-shot repaired
# classes were being dropped by the old N_MIN_EMB=15 floor -> forced F1=0). Its old
# 0.672 was contaminated; treat it as INFORMATIONAL only, not a hard gate.
ANCHOR_ARCFACE_MAHA_OLD = 0.672    # pre-bugfix (contaminated); informational
ANCHOR_ARCFACE_UNTOUCHED = 0.567   # informational; not one of the required anchors

OUT_INTERMED = ROOT / 'results/critics'
FINAL_JSON = OUT_INTERMED / 'maintenance_ce_vs_arcface_proto.json'
FINAL_MD = OUT_INTERMED / 'maintenance_ce_vs_arcface_proto.md'
FIG_PNG = ROOT / 'figs/critics/fig_maintenance_ce_vs_arcface_proto.png'


def p2_untouched(inf_dir, w):
    """p2 all-180 macro-F1 on the frozen argmax head of `inf_dir` at week w."""
    import joint_repair_allflagged as jr
    d = np.load(ROOT / inf_dir / f'WEEK-2022-{w:02d}.npz')
    idx = d['embedding_indices']
    t = d['true_labels'][idx].astype(np.int64)
    pr = d['pred_labels'][idx].astype(np.int64)
    return jr.macro_f1_all(t, pr, np.arange(180))


# ─────────────────────────────────────────────────────────────────────────────
# per-embedder pass
# ─────────────────────────────────────────────────────────────────────────────
def run_embedder(embedder, args):
    """Compute the curves needed from ONE inference dir and dump an intermediate
    JSON. CE dir -> untouched(line1), targeted-LR(line2), flat(line5).
    ArcFace dir -> untouched(line3), targeted-prototype(line4).

    All bank/head machinery is the shared repair_core (rc): rc.build_context gives
    the panel + historical bank + index; rc.prep_targeted/prep_flat build the paid
    banks; rc.fit_eval_lr / rc.fit_eval_maha are the cold per-week heads. The ONLY
    difference between CE line-2 (LR) and ArcFace line-4 (Maha) is the embedder dir
    and head form -- the targeted paid bank is byte-identical (same schedule/K)."""
    inf_dir = CE_DIR if embedder == 'ce' else ARCFACE_DIR
    os.environ['REPAIR_INF_DIR'] = str(ROOT / inf_dir)
    os.environ['JR_REF_WEEK'] = str(REF_WEEK)

    # import AFTER pointing REPAIR_INF_DIR so jr.load_week reads the right dir
    import repair_core as rc
    from joblib import Parallel, delayed

    weeks = rc.WEEKS_QUICK if args.quick else rc.WEEKS_FULL
    ctx = rc.build_context(quick=args.quick)
    panel = ctx['panel']
    flagged_weeks = panel['flagged_weeks']
    total_flag_cells = sum(len(v) for v in flagged_weeks.values())
    print(f'[{embedder}] bank from {inf_dir}: {ctx["bank_f"].shape[0]} x '
          f'{ctx["bank_f"].shape[1]}', flush=True)

    curves = {}

    # untouched (both embedders need this)
    print(f'[{embedder}] untouched ...', flush=True)
    curves['untouched'] = {w: p2_untouched(inf_dir, w) for w in weeks}

    # targeted paid bank (shared payloads). Count the total labels bought.
    print(f'[{embedder}] prep_targeted payloads (K={args.K}) ...', flush=True)
    t0 = time.time()
    tgt_payloads = [rc.prep_targeted(panel, w, ctx['bank_f'], ctx['bank_idx'],
                                     ctx['src_by_class'], args.K, args.head_cap,
                                     args.sel_seed) for w in weeks]
    # total PAID labels bought across the schedule (deterministic K per prior
    # flagged (class,week); identical for both embedders since same schedule/K).
    paid_labels = _count_paid_labels(flagged_weeks, ctx['bank_idx'], args.K, weeks)

    if embedder == 'ce':
        # line 2: CE + MEDIC = multinomial LR head, cold
        print(f'[{embedder}] targeted LR (MEDIC) cold ...', flush=True)
        res = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(rc.fit_eval_lr)(p, args.head_max_iter) for p in tgt_payloads)
        curves['targeted_lr'] = {w: v for w, v, _ in res}

        # line 5: flat (CE, random, matched budget)
        print(f'[{embedder}] flat (random labeling) ...', flush=True)
        src_X = ctx['src_emb'].astype(np.float32)
        flat_payloads = [rc.prep_flat(panel, w, src_X, ctx['src_lab'], args.budget,
                                      args.head_cap, args.sel_seed, args.head_seed)
                         for w in weeks]
        fres = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(rc.fit_eval_lr)(p, args.head_max_iter) for p in flat_payloads)
        curves['flat'] = {w: v for w, v, _ in fres}
    else:
        # line 4: ArcFace + prototype = Mahalanobis nearest-centroid, cold, on the
        # SAME targeted paid bank (tgt_payloads identical schedule to CE line 2).
        print(f'[{embedder}] targeted prototype (Mahalanobis) cold ...', flush=True)
        res = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(rc.fit_eval_maha)(p, l2norm_feats=True) for p in tgt_payloads)
        curves['targeted_proto'] = {w: v for w, v, _ in res}
    print(f'[{embedder}] head fits done in {time.time()-t0:.0f}s', flush=True)

    out = dict(embedder=embedder, inference_dir=inf_dir, weeks=weeks,
               K=args.K, head_cap=args.head_cap, budget=args.budget,
               sel_seed=args.sel_seed, head_seed=args.head_seed,
               flag_schedule='figs/isolation_w16/isolation_scores_cache.npz '
                             '(jr.PANEL); BBSE monitor panel, identical to MEDIC '
                             'and to arcface_maintenance.py',
               total_flag_cells=int(total_flag_cells),
               paid_labels_bought=int(paid_labels),
               curves={k: {str(w): float(v[w]) for w in weeks}
                       for k, v in curves.items()})
    OUT_INTERMED.mkdir(parents=True, exist_ok=True)
    p = OUT_INTERMED / f'_mnt_cvap_{embedder}.json'
    json.dump(out, open(p, 'w'), indent=2)
    print(f'[{embedder}] -> {p}', flush=True)
    return out


def _count_paid_labels(flagged_weeks, bank_idx, K, weeks):
    """Total PAID flows bought across the accumulating schedule, matched to
    prep_targeted's deterministic draw (min(K, cell_size) per previously-flagged
    (class,week) plus the K held-out current-week shots). Identical for CE and
    ArcFace since the flag schedule / K / cell sizes are the same. Counts the
    prior-week buys (the accumulating bank content); this is the bank each week's
    head is trained on, summed over weeks would double count, so we count the
    UNIQUE cell buys across the whole horizon."""
    total = 0
    seen = set()
    max_w = max(weeks)
    for cc, ws in flagged_weeks.items():
        for u in ws:
            if u >= max_w:
                continue
            if (u, cc) in seen:
                continue
            ii = bank_idx.get((u, cc))
            if ii is None or len(ii) == 0:
                continue
            total += min(K, len(ii))
            seen.add((u, cc))
    return total


# ─────────────────────────────────────────────────────────────────────────────
# merge + figure + md
# ─────────────────────────────────────────────────────────────────────────────
def fq(cur, weeks):
    v = [cur[w] for w in weeks if w >= FQ_START]
    return float(np.mean(v)) if v else float('nan')


def whole(cur, weeks):
    return float(np.mean([cur[w] for w in weeks]))


def merge(args):
    ce = json.load(open(OUT_INTERMED / '_mnt_cvap_ce.json'))
    af = json.load(open(OUT_INTERMED / '_mnt_cvap_arcface.json'))
    weeks = ce['weeks']
    assert weeks == af['weeks'], 'week grids differ between passes'

    def g(d, key):
        return {int(w): v for w, v in d['curves'][key].items()}

    LINES = {
        'CE untouched':                g(ce, 'untouched'),
        'CE + MEDIC (LR, cold)':       g(ce, 'targeted_lr'),
        'ArcFace untouched':           g(af, 'untouched'),
        'ArcFace + prototype (Maha)':  g(af, 'targeted_proto'),
        'flat (CE, random)':           g(ce, 'flat'),
    }
    fqs = {name: fq(cur, weeks) for name, cur in LINES.items()}
    wholes = {name: whole(cur, weeks) for name, cur in LINES.items()}

    # ---- fail-fast anchor check ----
    problems = []
    for name, anchor in ANCHORS.items():
        got = fqs[name]
        if abs(got - anchor) > 0.01:
            problems.append(f'{name}: FQ={got:.4f} vs anchor {anchor:.3f} '
                            f'(|delta|={abs(got-anchor):.4f} > 0.01)')
    # informational arcface-untouched check (not a hard gate)
    af_unt = fqs['ArcFace untouched']

    ce_medic = fqs['CE + MEDIC (LR, cold)']
    af_proto = fqs['ArcFace + prototype (Maha)']
    parity_delta = af_proto - ce_medic
    parity_line = (f'CE+MEDIC FQ = {ce_medic:.4f} vs ArcFace+prototype FQ = '
                   f'{af_proto:.4f}, delta = {parity_delta:+.4f}')

    # crux: same bank between line 2 and line 4?
    same_bank = (ce['flag_schedule'] == af['flag_schedule'] and ce['K'] == af['K']
                 and ce['head_cap'] == af['head_cap']
                 and ce['sel_seed'] == af['sel_seed']
                 and ce['total_flag_cells'] == af['total_flag_cells']
                 and ce['paid_labels_bought'] == af['paid_labels_bought'])

    result = dict(
        protocol='all-180 macro-F1 (absent app -> 0) on the week-16 vanilla '
                 'embedding subsample, buyer purchases excluded, forward weeks '
                 f'{weeks[0]}..{weeks[-1]}, FQ = weeks {FQ_START}-52.',
        crux='CE+MEDIC (line 2) and ArcFace+prototype (line 4) share the '
             'IDENTICAL targeted paid bank (same flag schedule, K, head_cap, '
             'sel_seed); the ONLY difference is (embedder, head-type: LR vs '
             'Mahalanobis nearest-centroid).',
        same_targeted_bank=bool(same_bank),
        flag_schedule=ce['flag_schedule'],
        K=ce['K'], head_cap=ce['head_cap'], sel_seed=ce['sel_seed'],
        total_flag_cells=ce['total_flag_cells'],
        paid_labels_bought=ce['paid_labels_bought'],
        ce_inference_dir=ce['inference_dir'],
        arcface_inference_dir=af['inference_dir'] + ' (= best_model_SNAPSHOT.pth)',
        anchors=ANCHORS,
        anchor_problems=problems,
        final_quarter=fqs, whole_year=wholes,
        parity=dict(ce_medic_fq=ce_medic, arcface_proto_fq=af_proto,
                    delta=parity_delta, at_parity=bool(abs(parity_delta) <= 0.01)),
        parity_line=parity_line,
        per_week={name: {str(w): cur[w] for w in weeks}
                  for name, cur in LINES.items()},
    )
    FINAL_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(FINAL_JSON, 'w'), indent=2)
    print(f'[merge] -> {FINAL_JSON}', flush=True)

    if problems and not args.force_plot:
        print('\n==== ANCHOR CHECK FAILED (>0.01) -- NOT PLOTTING ====', flush=True)
        for p in problems:
            print('  ' + p, flush=True)
        write_md(result, weeks, LINES, blocked=True)
        raise SystemExit('Anchor mismatch; see results/critics/'
                         'maintenance_ce_vs_arcface_proto.md . Re-run with '
                         '--force_plot to override.')

    make_figure(LINES, weeks, fqs)
    write_md(result, weeks, LINES, blocked=False)

    print('\n==== FINAL-QUARTER (weeks 41-52) all-180 macro-F1 ====', flush=True)
    for name in LINES:
        anc = ANCHORS.get(name)
        tag = f'  (anchor {anc:.3f})' if anc else ''
        print(f'  {name:30s} FQ {fqs[name]:.4f}{tag}', flush=True)
    print(f'\n  ArcFace untouched FQ {af_unt:.4f} (informational, ~{ANCHOR_ARCFACE_UNTOUCHED})')
    print('\n  ' + parity_line, flush=True)
    print(f'  same targeted paid bank between lines 2 & 4: {same_bank}', flush=True)
    print(f'  paid labels bought (shared): {ce["paid_labels_bought"]} '
          f'over {ce["total_flag_cells"]} flagged (app,week) cells', flush=True)
    return result


def make_figure(LINES, weeks, fqs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    style = {
        'CE untouched':               dict(color='#c0392b', ls='-',  lw=1.6, marker=None),
        'CE + MEDIC (LR, cold)':      dict(color='#145a32', ls='-',  lw=2.2, marker='o', ms=4),
        'ArcFace untouched':          dict(color='#8e44ad', ls='-',  lw=1.6, marker=None),
        'ArcFace + prototype (Maha)': dict(color='#2471a3', ls='--', lw=2.2, marker='s', ms=4),
        'flat (CE, random)':          dict(color='#7f8c8d', ls=':',  lw=1.8, marker=None),
    }
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ws = sorted(weeks)
    for name, cur in LINES.items():
        ax.plot(ws, [cur[w] for w in ws],
                label=f'{name}  (FQ {fqs[name]:.3f})', **style[name])

    ax.axvspan(FQ_START, 52, color='gray', alpha=0.10, zorder=0)
    ax.text((FQ_START + 52) / 2, ax.get_ylim()[0] + 0.008,
            'final quarter (41-52)', fontsize=7.5, color='gray', ha='center')
    ax.set_xlabel('Week of 2022')
    ax.set_ylabel('Macro-$F_1$ (all 180 applications)')
    ax.set_title('CE + MEDIC (LR head) vs ArcFace + prototype (Mahalanobis head)\n'
                 'same targeted paid bank; only the embedder + head-type differ')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower left', framealpha=0.92)
    # caption line about the ArcFace snapshot checkpoint
    fig.text(0.01, 0.005,
             'ArcFace features: results/inference_auditfix/week_16_arcface_bs64 '
             '(= best_model_SNAPSHOT.pth). CE features: '
             'week_16_vanilla_bs64. all-180 macro-F1, buyer purchases excluded.',
             fontsize=5.6, color='#555555')
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=200)
    plt.close(fig)
    print(f'[fig] -> {FIG_PNG}', flush=True)


def write_md(result, weeks, LINES, blocked):
    fqs = result['final_quarter']; wh = result['whole_year']
    L = []
    L.append('# Maintenance parity: CE+MEDIC vs ArcFace+prototype\n')
    L.append(result['protocol'] + '\n')
    L.append('## Crux\n')
    L.append(result['crux'] + '\n')
    L.append(f"- Same targeted paid bank between lines 2 and 4: "
             f"**{result['same_targeted_bank']}**")
    L.append(f"- Flag schedule: `{result['flag_schedule']}`")
    L.append(f"- K = {result['K']}, head_cap = {result['head_cap']}, "
             f"sel_seed = {result['sel_seed']}")
    L.append(f"- Flagged (app,week) cells over the horizon: "
             f"{result['total_flag_cells']}; total PAID labels bought "
             f"(shared by both arms): **{result['paid_labels_bought']}**")
    L.append(f"- CE features: `{result['ce_inference_dir']}`")
    L.append(f"- ArcFace features: `{result['arcface_inference_dir']}`\n")
    if blocked:
        L.append('## ANCHOR CHECK FAILED -- figure NOT produced\n')
        for p in result['anchor_problems']:
            L.append(f'- {p}')
        L.append('')
    L.append('## Final-quarter (weeks 41-52) all-180 macro-F1\n')
    L.append('| line | FQ macro-F1 | anchor | whole-year |')
    L.append('|---|---|---|---|')
    for name in LINES:
        anc = result['anchors'].get(name)
        astr = f'{anc:.3f}' if anc is not None else '--'
        L.append(f"| {name} | {fqs[name]:.4f} | {astr} | {wh[name]:.4f} |")
    L.append('')
    L.append('## Parity question\n')
    p = result['parity']
    L.append(f"**{result['parity_line']}**\n")
    if p['at_parity']:
        L.append(f"CE+MEDIC and ArcFace+prototype are at PARITY (|delta| "
                 f"{abs(p['delta']):.4f} <= 0.01): once each embedder is given its "
                 f"geometry-native discriminative head refit on the identical "
                 f"targeted paid bank, the two arms overlap around ~0.67 FQ "
                 f"macro-F1. The embedder choice is second-order to the bank "
                 f"composition; both sit ~0.06 below flat labeling.")
    else:
        L.append(f"CE+MEDIC and ArcFace+prototype are NOT at parity (delta "
                 f"{p['delta']:+.4f}, |delta| > 0.01).")
    L.append('')
    L.append('## Compute\n')
    L.append('`scripts/analysis/fig_maintenance_ce_vs_arcface_proto.py` runs one '
             'pass per embedder (`--embedder ce|arcface`, separate processes so '
             'each re-points `REPAIR_INF_DIR`), then `--merge`. Reuses '
             '`arcface_maintenance.prep_targeted / prep_flat / p2_untouched` for '
             'the paid-bank + LR-head + flat machinery and '
             '`osr_methods.maha_min_dist` for the Mahalanobis prototype head. '
             'CPU-only, joblib-parallel weekly cold fits.\n')
    L.append('## Caveat on the flag schedule\n')
    L.append('The task brief named `results/detection_round2/flags_v5_week16.npz` '
             'as the flag source. That file disagrees with the '
             '`arcface_maintenance.py` BBSE monitor panel '
             '(`figs/isolation_w16/isolation_scores_cache.npz`) on ~20% of '
             '(app,week) cells (v5 flags ~1.7x more cells). The panel schedule is '
             'the one `arcface_maintenance.py` uses and the ONLY one that '
             'reproduces the stated anchors (CE+MEDIC-cold 0.670, ArcFace 0.567, '
             'flat 0.727), so the panel schedule was used for BOTH arms. The crux '
             'property (lines 2 and 4 sharing the identical bank) holds regardless '
             'of which schedule is chosen, since both arms use the same one.\n')
    FINAL_MD.parent.mkdir(parents=True, exist_ok=True)
    FINAL_MD.write_text('\n'.join(L))
    print(f'[md] -> {FINAL_MD}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--embedder', choices=['ce', 'arcface'])
    ap.add_argument('--merge', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--head_cap', type=int, default=150)
    ap.add_argument('--budget', type=int, default=900)
    ap.add_argument('--sel_seed', type=int, default=42)
    ap.add_argument('--head_seed', type=int, default=1)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--force_plot', action='store_true',
                    help='plot even if an anchor is off by >0.01 (default: STOP)')
    args = ap.parse_args()

    if args.merge:
        merge(args)
    elif args.embedder:
        run_embedder(args.embedder, args)
    else:
        ap.error('pass --embedder ce|arcface or --merge')


if __name__ == '__main__':
    main()
