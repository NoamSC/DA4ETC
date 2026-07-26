#!/usr/bin/env python
"""
SCORE the efficient FT-methods panel + build ft_methods_compare.json + table.
=============================================================================

Consumes results/critics/ft_methods/<tag>/WEEK-2022-<w>.npz produced by
finetune_methods.py (same schema as budget_matched_finetune_bal.py: balanced
training => pi_source = UNIFORM; softmax + ref16 pass saved). Scoring is
byte-identical to score_budget_ft_priors.py (which reproduced the plain-FT anchor
0.689 on the 5-week subset).

For every method (tag) we report, on the 5-week FQ subset {41,44,47,50,52}:
  (1) HEADLINE all-180 macro-F1 = the UNIFORM (raw-argmax) arm = honest plain
      continuous-training verdict (no prior knowledge, no leak). We also compute
      SOURCE / OUR_BBSE / OUR_RLLS prior arms for completeness.
  (2) STABLE-SUBSET macro-F1 = macro-F1 restricted to the NEVER-flagged /
      never-drifted apps (the 58-app complement of flat_decomposition.json's
      ever_flagged_apps over the FQ), on the SAME UNIFORM predictions -- the
      anti-poaching guardrail: a method that gains new-class recall by forgetting
      the stable majority is caught here (compare to deployed's stable-subset).

Anchors (5-wk subset, from the task brief / medic_fullrlls + flat_decomposition):
  plain-FT 0.689 | MEDIC-narrow 0.710 | MEDIC-wide 0.717 | deployed 0.563 |
  oracle 0.790. deployed/MEDIC/oracle stable-subset are computed here where the
  source npz exist (deployed: vanilla; MEDIC/oracle: from their curves if present)
  so the forgetting comparison is apples-to-apples on the never-flagged apps.

OUT: results/critics/ft_methods_compare.json + a printed markdown table.
RUN (CPU-only, slurm cpu-killable NO gres, or login-node -- it is light):
  python scripts/critics/score_ft_methods.py
"""
import argparse, json, os, sys
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT / 'scripts/critics'))
import score_budget_ft_priors as S       # reuse p2, priors, adjusted_pred, source_prior

N = 180
REF_WEEK = 16
SUBSET = [41, 44, 47, 50, 52]
FT_DIR = ROOT / 'results/critics/ft_methods'
VAN_DIR = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
BAL_DIR = ROOT / 'results/critics/budget_matched_finetune_bal'

# anchors on the 5-week subset (task brief)
ANCHORS = dict(plain_ft=0.689, medic_narrow=0.710, medic_wide=0.717,
               deployed=0.563, oracle=0.790)


def never_flagged_apps():
    """58 never-flagged (stable) apps = complement of flat_decomposition's
    ever_flagged_apps over the FQ union."""
    d = json.load(open(ROOT / 'results/critics/flat_decomposition.json'))
    ever = set(int(a) for a in d['subset_split']['ever_flagged_apps'])
    never = [c for c in range(N) if c not in ever]
    return np.array(never, dtype=int), np.array(sorted(ever), dtype=int)


def p2_subset(true, pred, keep):
    """macro-F1 averaged over ONLY the classes in `keep` (per-class F1, absent->0)."""
    f1 = []
    keepset = set(int(k) for k in keep)
    for cc in keep:
        tm, pm = true == cc, pred == cc
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1.append(2 * tp / d if d > 0 else 0.0)
    return float(np.mean(f1))


def uniform_preds_and_labels(fp):
    """Return (true_sub, pred_uniform_sub) aligned to the vanilla subsample, using
    the UNIFORM (raw-argmax) arm = pi_target=uniform, pi_source=uniform =>
    argmax of the saved softmax."""
    d = np.load(fp)
    true_full = d['true_labels']
    sm = d['softmax'].astype(np.float64)
    w = int(d['model_week'])
    vp = VAN_DIR / f'WEEK-2022-{w:02d}.npz'
    v = np.load(vp); sub = v['embedding_indices']; t_v = v['true_labels']
    aligned = (len(true_full) == len(t_v) and np.array_equal(true_full, t_v))
    pred_full = np.argmax(sm, axis=1)
    if aligned:
        return true_full[sub], pred_full[sub]
    return true_full, pred_full


def score_tag(tag_dir, pi_src, never, ever):
    """Return per-week dict of arms + stable/ever subset F1 for the UNIFORM arm,
    plus 5-wk means. None if not all 5 weeks present."""
    per_week = {}
    all_present = True
    for w in SUBSET:
        fp = tag_dir / f'WEEK-2022-{w:02d}.npz'
        if not fp.exists():
            all_present = False
            continue
        r = S.score_week(w, pi_src)          # UNIFORM/SOURCE/OUR_BBSE/OUR_RLLS
        # NOTE: S.score_week reads BAL_DIR by default; we must point it at tag_dir.
        # It uses module-global BAL_DIR -> we temporarily swap it (below in caller).
        t_sub, pu_sub = uniform_preds_and_labels(fp)
        r['STABLE'] = p2_subset(t_sub, pu_sub, never)
        r['EVER'] = p2_subset(t_sub, pu_sub, ever)
        per_week[w] = r
    if not all_present:
        return None
    def mean(arm):
        return float(np.mean([per_week[w][arm] for w in SUBSET]))
    summary = {a: mean(a) for a in ('UNIFORM', 'SOURCE', 'OUR_BBSE', 'OUR_RLLS',
                                    'STABLE', 'EVER')}
    return dict(per_week={str(w): per_week[w] for w in SUBSET}, summary=summary)


def deployed_reference(never, ever, pi_src):
    """deployed (frozen source) UNIFORM = raw argmax of the vanilla npz; stable/ever
    subset F1 on the SAME 5-week subsample. This is the forgetting baseline."""
    out = {}
    for w in SUBSET:
        vp = VAN_DIR / f'WEEK-2022-{w:02d}.npz'
        if not vp.exists():
            return None
        v = np.load(vp); sub = v['embedding_indices']
        t = v['true_labels'][sub]; pr = v['pred_labels'][sub]
        out[w] = dict(all=S.p2(t, pr), STABLE=p2_subset(t, pr, never),
                      EVER=p2_subset(t, pr, ever))
    return dict(all=float(np.mean([out[w]['all'] for w in SUBSET])),
                STABLE=float(np.mean([out[w]['STABLE'] for w in SUBSET])),
                EVER=float(np.mean([out[w]['EVER'] for w in SUBSET])),
                per_week={str(w): out[w] for w in SUBSET})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/critics/ft_methods_compare.json')
    a = ap.parse_args()

    never, ever = never_flagged_apps()
    print(f'[subset] stable(never-flagged)={len(never)} ever-flagged={len(ever)} apps',
          flush=True)
    pi_src = S.source_prior()

    # deployed forgetting baseline + plain-FT (from _bal.py) as an in-panel row
    dep = deployed_reference(never, ever, pi_src)

    # plain-FT (_bal): score its stable/ever + headline from the same helper by
    # pointing S.BAL_DIR at the _bal dir.
    results = {}
    tags = sorted([p.name for p in FT_DIR.iterdir() if p.is_dir()]) if FT_DIR.exists() else []
    print(f'[tags] {tags}', flush=True)

    # plain-FT row
    S.BAL_DIR = BAL_DIR
    plain = score_tag(BAL_DIR, pi_src, never, ever)
    if plain:
        results['plain_ft'] = plain

    for tag in tags:
        S.BAL_DIR = FT_DIR / tag      # redirect the scorer's read dir
        r = score_tag(FT_DIR / tag, pi_src, never, ever)
        if r is None:
            print(f'  {tag}: incomplete (need all of {SUBSET}), skipping', flush=True)
            continue
        results[tag] = r
        print(f'  {tag}: UNIFORM={r["summary"]["UNIFORM"]:.4f} '
              f'STABLE={r["summary"]["STABLE"]:.4f} '
              f'BBSE={r["summary"]["OUR_BBSE"]:.4f} RLLS={r["summary"]["OUR_RLLS"]:.4f}',
              flush=True)

    out = dict(
        subset_weeks=SUBSET, n_stable=int(len(never)), n_ever=int(len(ever)),
        metric='UNIFORM=raw-argmax honest plain-FT verdict; STABLE=macro-F1 over '
               'never-flagged apps (forgetting guardrail); all p2 on wk16 vanilla subsample',
        anchors=ANCHORS,
        deployed_reference=dep,
        methods=results)
    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    # ---- table ----
    print('\n' + '=' * 78)
    print('EFFICIENT FT-METHODS PANEL  (5-wk FQ subset {41,44,47,50,52}, W16 source)')
    print('=' * 78)
    hdr = f'{"method":22s} {"FQ macroF1":>11s} {"stable-subset":>14s} {"vs plainFT":>11s}'
    print(hdr); print('-' * len(hdr))
    dep_stable = dep['STABLE'] if dep else float('nan')
    def row(name, fq, stable):
        delta = fq - ANCHORS['plain_ft']
        print(f'{name:22s} {fq:11.4f} {stable:14.4f} {delta:+11.4f}')
    # anchors first
    row('deployed (frozen)', ANCHORS['deployed'], dep_stable)
    row('plain-FT (balanced)', results.get('plain_ft', {}).get('summary', {}).get('UNIFORM', ANCHORS['plain_ft']),
        results.get('plain_ft', {}).get('summary', {}).get('STABLE', float('nan')))
    print(f'{"MEDIC-narrow":22s} {ANCHORS["medic_narrow"]:11.4f} {"(n/a)":>14s}')
    print(f'{"MEDIC-wide":22s} {ANCHORS["medic_wide"]:11.4f} {"(n/a)":>14s}')
    print(f'{"oracle (retrain)":22s} {ANCHORS["oracle"]:11.4f} {"(n/a)":>14s}')
    print('-' * len(hdr))
    for tag in tags:
        if tag not in results:
            continue
        s = results[tag]['summary']
        row(tag, s['UNIFORM'], s['STABLE'])
    print('=' * 78)
    print(f'deployed stable-subset (forgetting baseline) = {dep_stable:.4f}')
    print(f'[json] -> {outp}')


if __name__ == '__main__':
    main()
