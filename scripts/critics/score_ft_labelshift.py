#!/usr/bin/env python
"""
Score the label-shift-injected full-net FT variants (P2 macro-F1) on the FQ subset.
===================================================================================
FQ subset = {41,44,47,50,52} (matched subset used elsewhere). P2 = per-class F1 mean
over 180, computed on the WEEK-16 vanilla embedding subsample (row alignment via
results/inference_auditfix/week_16_vanilla_bs64), argmax (prior injected via
TRAINING, so raw argmax is the prediction -- NO post-hoc correction).

UNIFORM is pulled from the pre-existing balanced run
results/critics/budget_matched_finetune_bal/ for the SAME weeks (matched).
estimated_bbse / estimated_rlls / real from results/critics/budget_ft_shift/<v>/.

OUT: results/critics/ft_labelshift_compare.json + a printed table.

RUN (CPU-only, slurm cpu-killable NO gres):
  python scripts/critics/score_ft_labelshift.py
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
VAN = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
N = 180
FQ = [41, 44, 47, 50, 52]

BAL_DIR = ROOT / 'results/critics/budget_matched_finetune_bal'
SHIFT_DIR = ROOT / 'results/critics/budget_ft_shift'

# reference numbers (from the maintenance protocol) for the delivered table.
REF = {'MEDIC-narrow': 0.718, 'MEDIC-wide': 0.729, 'deployed': 0.573, 'oracle': 0.806}


def p2(true, pred):
    f1 = np.zeros(N)
    for cc in range(N):
        tm, pm = true == cc, pred == cc
        tp = int((tm & pm).sum()); fp = int((~tm & pm).sum()); fn = int((tm & ~pm).sum())
        d = 2 * tp + fp + fn
        f1[cc] = 2 * tp / d if d > 0 else 0.0
    return float(f1.mean())


def score_dir(d):
    """Per-week P2 on the vanilla subsample for weeks in FQ that exist under dir d."""
    out = {}
    for w in FQ:
        p = d / f'WEEK-2022-{w:02d}.npz'
        vp = VAN / f'WEEK-2022-{w:02d}.npz'
        if not p.exists() or not vp.exists():
            continue
        v = np.load(vp); sub = v['embedding_indices']; tv = v['true_labels']
        z = np.load(p); t, pr = z['true_labels'], z['pred_labels']
        if len(t) == len(tv) and np.array_equal(t, tv):
            t, pr = t[sub], pr[sub]
        else:
            print(f"  WARN week {w}: misalign under {d.name}", file=sys.stderr)
            continue
        out[w] = p2(t, pr)
    return out


def main():
    variants = {
        'FT-UNIFORM': BAL_DIR,
        'FT-ESTIMATED-BBSE': SHIFT_DIR / 'estimated_bbse',
        'FT-ESTIMATED-RLLS': SHIFT_DIR / 'estimated_rlls',
        'FT-REAL': SHIFT_DIR / 'real',
    }
    per_week = {name: score_dir(d) for name, d in variants.items()}
    fq_mean = {}
    for name, pw in per_week.items():
        vals = [pw[w] for w in FQ if w in pw]
        fq_mean[name] = float(np.mean(vals)) if vals else None

    # Common-subset means: only weeks present for ALL variants (fair when a week is
    # still pending). Reported alongside the full FQ5 so RLLS is comparable.
    common = [w for w in FQ if all(w in per_week[n] for n in variants)]
    fq_common = {}
    for name, pw in per_week.items():
        vals = [pw[w] for w in common]
        fq_common[name] = float(np.mean(vals)) if vals else None

    out = {
        'fq_weeks': FQ,
        'protocol': 'P2 all-180 macro-F1 on week-16 vanilla subsample; argmax '
                    '(prior injected via training, no post-hoc correction); '
                    'budget=900 wide operating point',
        'per_week': {n: {str(w): pw[w] for w in pw} for n, pw in per_week.items()},
        'fq_mean': fq_mean,
        'common_weeks': common,
        'fq_mean_common': fq_common,
        'reference': REF,
        'source_dirs': {n: str(d) for n, d in variants.items()},
    }
    outp = ROOT / 'results/critics/ft_labelshift_compare.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    print(f"\n==== FT label-shift injection -- FQ macro-F1 on weeks {FQ} ====")
    for name in variants:
        m = fq_mean[name]
        pw = per_week[name]
        have = ','.join(str(w) for w in FQ if w in pw)
        ms = f"{m:.4f}" if m is not None else "  n/a"
        print(f"  {name:20s} FQ={ms}  (weeks present: {have})")
    print(f"  --- common-subset means (weeks {common}) ---")
    for name in variants:
        c = fq_common[name]
        cs = f"{c:.4f}" if c is not None else "  n/a"
        print(f"  {name:20s} FQ_common={cs}")
    print("  --- reference ---")
    for k, v in REF.items():
        print(f"  {k:20s}    {v:.3f}")
    print(f"\n[json] -> {outp}")


if __name__ == '__main__':
    main()
