#!/usr/bin/env python
"""
Untouched-model per-week macro-F1 curves (frozen source, NO repair) on a FIXED
small BALANCED eval set: 10 flows per application per week, sampled ONCE from the
shared seed-42 test flows and applied identically to every backbone so the lines
are directly comparable.

Backbones are passed as a {label: inference_dir} mapping. Any inference dir that
does not yet exist (e.g. the 5-epoch ArcFace still running) is simply skipped, so
this script is RE-RUNNABLE: the parent re-runs it as new inference dirs appear.

Metric per week:
  * primary  = all-180 macro-F1 (a class absent from the 10-per-app set -> F1 0),
               the canonical P2 convention.
  * secondary = present-only macro-F1 (average over classes present that week).

pred_labels is the saved argmax (for ArcFace it is argmax of s*cosine, already
saved). We use it directly. The 10-per-app index set is defined from the SHARED
true_labels (identical across backbones -- asserted) so every model scores the
exact same flows.

Outputs:
  results/critics/untouched_perweek_curves.json
  results/critics/untouched_perweek_curves.md
  figs/critics/fig_untouched_perweek_curves.png
"""
import sys, os, json, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATASET_ROOT = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
NCLS = 180
WEEKS = list(range(16, 53))
PER_APP = 10
SEED = 42
WEEK10_ARTIFACT = 10  # documented sensor artifact (out of range here but marked if present)

# Default mapping -- edit here or override with --models "label=dir,label=dir".
# Provenance (verified from run logs / slurm scripts):
#   original (CE)       : week_16_vanilla_bs64        (CE multimodal, best_model.pth)
#   arcface-snapshot    : week_16_arcface_bs64        (best_model_SNAPSHOT.pth, val ~76.8)
#   arcface-100ep       : week_16_arcface_final_bs64  (best_model.pth final, val ~77.0) [hook]
#   arcface-5ep         : week_16_arcface_5ep_bs64    (5-epoch embedder)               [hook]
DEFAULT_MODELS = {
    'original (CE)':      'results/inference_auditfix/week_16_vanilla_bs64',
    'arcface-snapshot':   'results/inference_auditfix/week_16_arcface_bs64',
    'arcface-100ep':      'results/inference_auditfix/week_16_arcface_final_bs64',
    'arcface-5ep':        'results/inference_auditfix/week_16_arcface_5ep_bs64',
}


def week_npz(inf_dir: Path, w: int) -> Path:
    return inf_dir / f'WEEK-2022-{w:02d}.npz'


def build_balanced_index(true_labels: np.ndarray, seed: int) -> np.ndarray:
    """Deterministically pick <=PER_APP flow indices per present application."""
    rng = np.random.default_rng(seed)
    idx_parts = []
    for cls in np.unique(true_labels):
        pos = np.flatnonzero(true_labels == cls)
        if pos.size == 0:
            continue
        take = min(PER_APP, pos.size)
        chosen = rng.choice(pos, size=take, replace=False)
        idx_parts.append(chosen)
    if not idx_parts:
        return np.array([], dtype=int)
    return np.sort(np.concatenate(idx_parts))


def macro_f1_all180(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # F1 averaged over ALL 180 classes; classes absent from y_true contribute 0.
    return float(f1_score(y_true, y_pred, labels=list(range(NCLS)),
                          average='macro', zero_division=0))


def macro_f1_present(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = np.unique(y_true)
    return float(f1_score(y_true, y_pred, labels=present,
                          average='macro', zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=None,
                    help='comma-sep label=dir pairs; overrides DEFAULT_MODELS')
    ap.add_argument('--ref_dir', default=DEFAULT_MODELS['original (CE)'],
                    help='inference dir whose true_labels define the shared index set')
    args = ap.parse_args()

    if args.models:
        models = {}
        for pair in args.models.split(','):
            lbl, d = pair.split('=', 1)
            models[lbl.strip()] = d.strip()
    else:
        models = dict(DEFAULT_MODELS)

    ref_dir = ROOT / args.ref_dir

    # Keep only backbones whose inference dir has at least one forward-week npz.
    available = {}
    for lbl, d in models.items():
        dd = ROOT / d
        if dd.exists() and any(week_npz(dd, w).exists() for w in WEEKS):
            available[lbl] = dd
        else:
            print(f'[skip] {lbl}: no inference at {d}')
    if not available:
        raise SystemExit('no backbones with inference found')
    print(f'[models] {list(available.keys())}')

    results = {lbl: {'week': [], 'macro_f1_all180': [], 'macro_f1_present': []}
               for lbl in available}

    for w in WEEKS:
        ref_p = week_npz(ref_dir, w)
        if not ref_p.exists():
            continue
        ref_true = np.load(ref_p)['true_labels']
        idx = build_balanced_index(ref_true, SEED)
        if idx.size == 0:
            continue
        y_true = ref_true[idx]

        for lbl, dd in available.items():
            p = week_npz(dd, w)
            if not p.exists():
                continue
            z = np.load(p)
            t = z['true_labels']
            # identical shared flow set -- assert alignment before scoring
            assert np.array_equal(t, ref_true), \
                f'{lbl} week {w}: true_labels differ from ref -- flows not aligned'
            y_pred = z['pred_labels'][idx]
            results[lbl]['week'].append(w)
            results[lbl]['macro_f1_all180'].append(macro_f1_all180(y_true, y_pred))
            results[lbl]['macro_f1_present'].append(macro_f1_present(y_true, y_pred))

    # ---- summaries ----
    summary = {}
    for lbl, r in results.items():
        wk = np.array(r['week'])
        f1 = np.array(r['macro_f1_all180'])
        w16 = float(f1[wk == 16][0]) if (wk == 16).any() else None
        mean_all = float(f1.mean()) if f1.size else None
        fq = f1[(wk >= 41) & (wk <= 52)]
        fq_mean = float(fq.mean()) if fq.size else None
        summary[lbl] = {'week16_macro_f1_all180': w16,
                        'mean_16_52_macro_f1_all180': mean_all,
                        'fq_mean_41_52_macro_f1_all180': fq_mean,
                        'n_weeks': int(wk.size)}

    out = {'config': {'per_app': PER_APP, 'seed': SEED, 'ncls': NCLS,
                      'weeks': [WEEKS[0], WEEKS[-1]],
                      'metric': 'all-180 macro-F1 (absent class -> 0), 10-per-app balanced eval',
                      'ref_dir': str(ref_dir.relative_to(ROOT)),
                      'models': {k: str(v.relative_to(ROOT)) for k, v in available.items()}},
           'per_week': results, 'summary': summary}

    crit = ROOT / 'results/critics'; crit.mkdir(parents=True, exist_ok=True)
    figd = ROOT / 'figs/critics'; figd.mkdir(parents=True, exist_ok=True)

    (crit / 'untouched_perweek_curves.json').write_text(json.dumps(out, indent=2))

    # ---- markdown ----
    lines = ['# Untouched-model per-week macro-F1 (frozen, no repair)',
             '',
             f'Fixed balanced eval: {PER_APP} flows/app/week, seed {SEED}, all-180 macro-F1 '
             '(absent class -> 0). Identical shared flow set across backbones.',
             '',
             '| backbone | W16 | mean(16-52) | FQ-mean(41-52) | n_weeks |',
             '|---|---|---|---|---|']
    for lbl, s in summary.items():
        def f(x): return f'{x:.4f}' if x is not None else '-'
        lines.append(f"| {lbl} | {f(s['week16_macro_f1_all180'])} | "
                     f"{f(s['mean_16_52_macro_f1_all180'])} | "
                     f"{f(s['fq_mean_41_52_macro_f1_all180'])} | {s['n_weeks']} |")
    (crit / 'untouched_perweek_curves.md').write_text('\n'.join(lines) + '\n')

    # ---- figure ----
    plt.figure(figsize=(9, 5))
    for lbl, r in results.items():
        plt.plot(r['week'], r['macro_f1_all180'], marker='o', ms=3, label=lbl)
    if WEEK10_ARTIFACT in WEEKS:
        plt.axvline(WEEK10_ARTIFACT, color='grey', ls='--', alpha=0.6)
        plt.text(WEEK10_ARTIFACT + 0.3, plt.ylim()[0], 'wk10 sensor artifact',
                 rotation=90, va='bottom', fontsize=8, color='grey')
    plt.xlabel('week'); plt.ylabel('all-180 macro-F1 (10/app balanced)')
    plt.title('Untouched frozen model (no repair) per-week macro-F1')
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    fig_p = figd / 'fig_untouched_perweek_curves.png'
    plt.savefig(fig_p, dpi=150); plt.close()

    print('\n=== SUMMARY ===')
    for lbl, s in summary.items():
        print(f"{lbl:20s}  W16={s['week16_macro_f1_all180']}  "
              f"mean={s['mean_16_52_macro_f1_all180']}  "
              f"FQ={s['fq_mean_41_52_macro_f1_all180']}  n={s['n_weeks']}")
    print(f'\nwrote {crit}/untouched_perweek_curves.json')
    print(f'wrote {crit}/untouched_perweek_curves.md')
    print(f'wrote {fig_p}')


if __name__ == '__main__':
    main()
