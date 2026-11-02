#!/usr/bin/env python
"""TLS weekly-retrain anchor under the frozen source-prior correction (user 2026-11-01: same rule as agent 2's QUIC anchor).

The corrected TLS anchor (exps/repro/weekly_retrain_valtrain/WEEK-2022-NN, checkpoint on a 5% train split, 0.9161 FQ on eval
rows) was trained with natural sampling (no class balancing) on week NN's training split. Its softmax was never stored, so this
re-runs its inference on CPU (same loader as every TLS number: 10% sample, seed 42, clip+mask stats) and scores, on the eval rows
(the standard embedding rows used by every lab-labels FQ) and on all rows:
  raw          argmax softmax                                                     (must reproduce corrected_anchor.json)
  reweighted   argmax log softmax + log pi_w16 - log pi_train(week)               (Bayes correction for a model trained under
                                                                                   its own week's prior; QUIC: "unbalanced
                                                                                   retrain re-weighted to the frozen source prior")
  uniform_s    argmax log softmax + log pi_w16                                     (assumes a uniform training prior; QUIC's
                                                                                   like-for-like anchor = class-balanced retrain
                                                                                   + frozen source prior)
pi_w16 = label distribution of the week-16 standard rows (the frozen prior every lab-labels head uses). pi_train = labels of
the anchor's actual training rows (train.parquet, APP in mapping, train_week_valfromtrain split: 95%, seed 12345).

RUN (CPU):  CESNET_NORM_STATS=normalization_stats_clipmask.npz python scripts/analysis/lab_labels_anchor_prior.py --week 41
            python scripts/analysis/lab_labels_anchor_prior.py --report
OUT: results/critics_repro/lab_labels/anchor_prior/WEEK-2022-NN.json (+ _evalsoftmax.npz), docs/results/LAB_LABELS_ANCHOR_PRIOR.md
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/critics_repro/lab_labels/anchor_prior'
EXP = ROOT / 'exps/repro/weekly_retrain_valtrain'
STATIC = ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'
DATA = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
FQ = list(range(41, 53))
VAL_FRAC, VAL_SEED = 0.05, 12345            # train_week_valfromtrain.py defaults (used for the corrected anchor)


def macro_f1_all(y, p, n=180):
    f = []
    for c in range(n):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def train_prior(week, lm):
    import pyarrow.parquet as pq
    df = pq.read_table(DATA / f'WEEK-2022-{week:02d}' / 'train.parquet', columns=['APP']).to_pandas()
    df = df[df['APP'].isin(lm)]
    file_seed = int(np.random.RandomState(42).randint(0, 2**31 - 1))
    df = df.sample(frac=1.0, random_state=file_seed).reset_index(drop=True)
    lab = df['APP'].map(lm).to_numpy(np.int64)
    perm = np.random.RandomState(VAL_SEED).permutation(len(lab))
    tr = np.sort(perm[int(round(VAL_FRAC * len(lab))):])
    return np.bincount(lab[tr], minlength=len(lm)).astype(np.float64), len(tr)


def score_week(week):
    sys.path.insert(0, str(ROOT / 'scripts/inference'))
    sys.path.insert(0, str(ROOT / 'scripts/analysis'))
    import run_inference as RI
    import lab_labels_grid as G
    import torch
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    assert os.environ.get('CESNET_NORM_STATS') == 'normalization_stats_clipmask.npz'
    out = OUT / f'WEEK-2022-{week:02d}.json'
    if out.exists():
        print('exists', out); return
    lm, nc = RI.load_label_mapping(DATA)
    mdir = EXP / f'WEEK-2022-{week:02d}'
    model = RI.load_model_from_checkpoint(mdir / 'weights' / 'best_model.pth', mdir / 'config.json', nc, 'cpu')
    loader = RI.create_week_loader(DATA / f'WEEK-2022-{week:02d}', lm, batch_size=512, num_workers=2,
                                   data_sample_frac=0.1, seed=42, use_multimodal=True)
    y, pred, soft, _ = RI.run_vanilla(model, loader, 'cpu')
    st = np.load(STATIC / f'WEEK-2022-{week:02d}.npz')
    assert np.array_equal(y, st['true_labels']), 'row order differs from the static npz'
    ev = st['embedding_indices']
    p16 = np.bincount(G.lab(G.REF), minlength=nc).astype(np.float64); p16 /= p16.sum()
    ptr, ntr = train_prior(week, lm)
    ptr_n = (ptr + 1.0) / (ptr.sum() + nc)                     # Laplace-smoothed (some apps may be absent)
    ls = np.log(np.clip(soft.astype(np.float64), 1e-12, None))
    preds = {'raw': ls.argmax(1),
             'reweighted': (ls + np.log(p16 + 1e-12) - np.log(ptr_n)).argmax(1),
             'uniform_s': (ls + np.log(p16 + 1e-12)).argmax(1)}
    res = dict(week=week, n_rows=int(len(y)), n_eval_rows=int(len(ev)), n_train_rows=int(ntr),
               raw_pred_agree_npzfree=float((preds['raw'] == pred).mean()),
               f1_eval={k: macro_f1_all(y[ev], v[ev], nc) for k, v in preds.items()},
               f1_all={k: macro_f1_all(y, v, nc) for k, v in preds.items()},
               train_prior_l1_vs_w16=float(np.abs(ptr_n - p16).sum()))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f'WEEK-2022-{week:02d}_evalsoftmax.npz', softmax=soft[ev].astype(np.float16),
                        true_labels=y[ev], train_counts=ptr)
    json.dump(res, open(str(out) + '.tmp', 'w'), indent=1)
    os.replace(str(out) + '.tmp', out)
    print(json.dumps(res), flush=True)


def report():
    ref = json.load(open(ROOT / 'results/critics_repro/lab_labels/corrected_anchor.json'))
    W = [json.load(open(OUT / f'WEEK-2022-{w:02d}.json')) for w in FQ]
    fq = {k: float(np.mean([r['f1_eval'][k] for r in W])) for k in ('raw', 'reweighted', 'uniform_s')}
    fqa = {k: float(np.mean([r['f1_all'][k] for r in W])) for k in ('raw', 'reweighted', 'uniform_s')}
    print(json.dumps(dict(fq_eval=fq, fq_all=fqa, published_eval=ref['corrected_eval_rows'], published_all=ref['corrected_all'])))
    return fq, fqa, ref


def write_doc():
    """docs/results/LAB_LABELS_ANCHOR_PRIOR.md: the three anchor versions + gap closed of every Phase 3 head at the five
    paper budgets (frozen week-16 prior, the headline) against each."""
    sys.path.insert(0, str(ROOT / 'scripts/analysis'))
    import lab_labels_phase3_table as P3
    fq, fqa, ref = report()
    S0 = 0.6246
    L = ['# TLS weekly-retrain anchor under the frozen source-prior rule (user 2026-11-01; same rule as the QUIC anchor)', '',
         'Anchor = corrected weekly retrain (checkpoint on a 5% train split), weeks 41-52, natural (not class-balanced) sampling. '
         'Its softmax was recomputed on CPU with the benchmark loader; the raw version reproduces the published per-week values '
         'exactly (asserted). Corrections: re-weighted = + log pi_w16 - log pi_train(week) (Bayes correction for a model trained '
         'under its own week\'s prior; QUIC: "unbalanced retrain re-weighted to the frozen source prior"); uniform-source = '
         '+ log pi_w16 (assumes a uniform training prior; QUIC\'s like-for-like anchor applies it to a class-balanced retrain).', '',
         '| anchor version | FQ, eval rows | FQ, all rows |', '|---|---|---|',
         f"| raw (current) | {fq['raw']:.4f} | {fqa['raw']:.4f} |",
         f"| re-weighted to the frozen source prior | {fq['reweighted']:.4f} | {fqa['reweighted']:.4f} |",
         f"| uniform-source frozen prior | {fq['uniform_s']:.4f} | {fqa['uniform_s']:.4f} |", '',
         'Both corrections LOWER the TLS anchor: it already predicts under its own week\'s prior, which matches the same week\'s '
         'test rows (same 70/30 split). Same as QUIC\'s unbalanced anchor (0.654 -> 0.648). The QUIC like-for-like anchor (0.770) '
         'is a class-balanced retrain; TLS has no class-balanced retrain, so there is no exact TLS twin of it.', '',
         'Gap closed = (FQ - 0.6246) / (anchor - 0.6246), static on the same eval rows. Heads: frozen week-16 prior (headline), '
         '3 seeds; full fine-tune 16 epochs.', '',
         '| labels/wk | head | FQ | gap vs raw | vs re-weighted | vs uniform-source |', '|---|---|---|---|---|---|']
    for name, K, S in P3.BUDGETS:
        for h, t in P3.HEADS:
            R, _ = P3.runs(h, K, S, {'ft': 16})
            v = float(np.mean([r['fq_by_prior']['w16_frozen'] for r in R]))
            g = [100 * (v - S0) / (fq[k] - S0) for k in ('raw', 'reweighted', 'uniform_s')]
            L.append(f'| {name} | {t} | {v:.3f} | {g[0]:.0f}% | {g[1]:.0f}% | {g[2]:.0f}% |')
    (ROOT / 'docs/results/LAB_LABELS_ANCHOR_PRIOR.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', type=int)
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--doc', action='store_true')
    a = ap.parse_args()
    if a.week:
        score_week(a.week)
    if a.report:
        report()
    if a.doc:
        write_doc()
