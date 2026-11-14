"""Feature vs application-mix decomposition of the TLS model's decay, re-derived from the per-week predictions, plus the
synchrony of the week-10 exporter change.

real          week t as observed.
feature-only  week t's per-class confusion rows, at the reference week's class mix (only the traffic changes).
mix-only      reference confusion rows, at week t's class mix (only the mix changes); amplified: mix shift x 1e4 (clipped,
              renormalized).
Synthetic curves are scored on the classes present in both weeks (priors renormalized there) and compared with the reference
week scored on the same classes (amplified: only classes left with traffic after clipping). Metrics: macro-F1, accuracy,
volume-weighted F1.
  w16  week-16 model, weeks 17-52 (paper Sec. decompose); checks the shipped cache behind the old paper figure
       (metrics_cache_ref16_grid9.npz: macro_f1s, corrected_f1s = feature-only, synthetic_f1s = mix-only).
  w1   week-1 model, weeks 2-52 (appendix week 10): the decomposition across the event (weeks 10-12 minus 7-9) and, at every
       week boundary, the share of apps whose mean F1 over the 3 weeks after is >= GATE below the 3 weeks before (apps with
       >= 30 flows in all 6 weeks), against the boundaries whose 6-week window does not contain week 10 (b < 8 or b > 12).
  quic CESNET-QUICEXT-25, source 2024-W41, its 30 forward weeks (final quarter = results/anatomy/quic/fq_weeks.json), 50 apps;
       labels joined from labels_v2_bare1 (test split) as in b1_anatomy.panel.
Output: results/anatomy/paper/p11_decomp.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import GATE  # noqa: E402
import b1_anatomy as B  # noqa: E402

OUT = Path('results/anatomy/paper/p11_decomp.json')
NC, AMP, WIN, NMIN = 180, 1e4, 3, 30
METRICS = ('macro_f1', 'acc', 'vol_f1')
CURVES = ('real', 'ref_same_cls', 'feature_only', 'mix_only', 'mix_amplified', 'ref_amp_cls')


def joint_quic(w):
    import pandas as pd
    z = np.load(f'results/anatomy/quic/infer_{B.Q.SRC_RUN}/{w}.npz')
    c2i = {c: i for i, c in enumerate(z['classes'])}
    lab = pd.read_parquet(f'{B.BASE}/labels_v2_bare1/{w}.parquet')
    lab = lab[lab['SPLIT'] == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    app = pd.Series(z['rowkey']).map(lab)
    keep = app.isin(c2i).to_numpy()
    t, p, n = app[keep].map(c2i).to_numpy().astype(np.int64), z['pred'][keep].astype(np.int64), len(c2i)
    return np.bincount(t * n + p, minlength=n * n).reshape(n, n).astype(float)


def joint(inf, w):
    z = np.load(inf / f'WEEK-2022-{w:02d}.npz')
    t, p = z['true_labels'].astype(np.int64), z['pred_labels'].astype(np.int64)
    return np.bincount(t * NC + p, minlength=NC * NC).reshape(NC, NC).astype(float)


def f1_per_class(J):
    tp = np.diag(J)
    return 2 * tp / np.maximum(J.sum(0) + J.sum(1), 1e-300)


def score(J, cls):
    J = J / J.sum()
    f1, vol = f1_per_class(J), J.sum(1)[cls]
    return {'macro_f1': float(f1[cls].mean()), 'acc': float(np.diag(J)[cls].sum()), 'vol_f1': float((vol * f1[cls]).sum() / vol.sum())}


def synth(rows, prior, cls):
    q = np.zeros(len(prior))
    q[cls] = prior[cls] / prior[cls].sum()
    return score(q[:, None] * rows, cls)


def rows_of(J):
    return J / np.maximum(J.sum(1, keepdims=True), 1)


def decompose(jfun, ref, weeks):
    J_ref = jfun(ref)
    C_ref, p_ref = rows_of(J_ref), J_ref.sum(1) / J_ref.sum()
    ref_full = score(J_ref, np.flatnonzero(p_ref))
    cur = {k: {m: [] for m in METRICS} for k in CURVES}
    n_cls, n_cls_amp, per_app = [], [], []
    for w in weeks:
        J = jfun(w)
        per_app.append((f1_per_class(J), J.sum(1)))
        p_t = J.sum(1) / J.sum()
        cls = np.flatnonzero((p_t > 0) & (p_ref > 0))
        p_amp = np.clip(p_ref + AMP * (p_t - p_ref), 0, None)
        cls_a = cls[p_amp[cls] > 0]
        n_cls.append(len(cls))
        n_cls_amp.append(len(cls_a))
        for k, s in (('real', score(J, np.flatnonzero(p_t))), ('ref_same_cls', synth(C_ref, p_ref, cls)),
                     ('feature_only', synth(rows_of(J), p_ref, cls)), ('mix_only', synth(C_ref, p_t, cls)),
                     ('mix_amplified', synth(C_ref, p_amp, cls_a)), ('ref_amp_cls', synth(C_ref, p_ref, cls_a))):
            for m in METRICS:
                cur[k][m].append(s[m])
    drops = {}
    for m in METRICS:
        ref_c = np.array(cur['ref_same_cls'][m])
        drops[m] = {'real': ref_full[m] - np.array(cur['real'][m]),
                    'feature_only': ref_c - np.array(cur['feature_only'][m]),
                    'mix_only': ref_c - np.array(cur['mix_only'][m]),
                    'mix_amplified': np.array(cur['ref_amp_cls'][m]) - np.array(cur['mix_amplified'][m])}
    res = {'reference_week': ref, 'weeks': weeks, 'reference': ref_full, 'n_classes_scored': n_cls,
           'n_classes_amplified': n_cls_amp, 'curves': cur}
    return res, drops, per_app


def synchrony(weeks, per_app):
    F, N = np.array([f for f, _ in per_app]), np.array([n for _, n in per_app])
    out = {}
    for i in range(WIN, len(weeks) - WIN + 1):
        pre, post = slice(i - WIN, i), slice(i, i + WIN)
        ok = (N[pre] >= NMIN).all(0) & (N[post] >= NMIN).all(0)
        d = F[pre][:, ok].mean(0) - F[post][:, ok].mean(0)
        out[weeks[i]] = {'apps': int(ok.sum()), 'share_drop_ge_gate': float((d >= GATE).mean()),
                         'share_drop_gt0': float((d > 0).mean()), 'median_drop': float(np.median(d))}
    return out


# week-16 model: the paper's decomposition (final quarter = weeks 41-52)
INF16 = Path('results/inference/cesnet_mm_repro_w16_vanilla')
w16, drops, _ = decompose(lambda w: joint(INF16, w), 16, list(range(17, 53)))
fq = [w16['weeks'].index(w) for w in range(41, 53)]
w16['summary'] = {m: {**{f'{k}_drop_fq_mean': float(d[fq].mean()) for k, d in drops[m].items()},
                      **{f'{k}_drop_max': float(d.max()) for k, d in drops[m].items()},
                      'mix_only_max_abs_dev': float(np.abs(drops[m]['mix_only']).max())} for m in METRICS}
c = np.load(INF16 / 'metrics_cache_ref16_grid9.npz')
cw = list(c['week_nums'])
idx = [cw.index(w) for w in w16['weeks']]
w16['cache_check'] = {f'{key}_vs_{mine}_max_abs_diff': float(np.abs(c[key][idx] - np.array(w16['curves'][mine]['macro_f1'])).max())
                      for key, mine in (('macro_f1s', 'real'), ('corrected_f1s', 'feature_only'), ('synthetic_f1s', 'mix_only'))}

# week-1 model: across the week-10 exporter change
w1, drops, per_app = decompose(lambda w: joint(Path('results/inference_repro/week_1_vanilla'), w), 1, list(range(2, 53)))
pre, post = [w1['weeks'].index(w) for w in (7, 8, 9)], [w1['weeks'].index(w) for w in (10, 11, 12)]
w1['event_drop_10_12_vs_7_9'] = {m: {k: float(d[post].mean() - d[pre].mean()) for k, d in drops[m].items()} for m in METRICS}
sync = synchrony(w1['weeks'], per_app)
others = [v for b, v in sync.items() if not 10 - WIN + 1 <= b <= 10 + WIN - 1]
w1['synchrony'] = {'gate': GATE, 'week10': sync[10], 'n_other_boundaries': len(others),
                   **{f'other_{k}_{n}': float(f([v[k] for v in others])) for k in ('share_drop_ge_gate', 'share_drop_gt0')
                      for n, f in (('max', np.max), ('median', np.median))},
                   'by_boundary': sync}

# QUIC, source 2024-W41
qweeks = sorted(f[:-4] for f in os.listdir(f'results/anatomy/quic/infer_{B.Q.SRC_RUN}') if f.endswith('.npz'))
qfwd = [w for w in qweeks if w > '2024-W41' and w not in B.EXCL]
quic, drops, _ = decompose(joint_quic, '2024-W41', qfwd)
qfq = [qfwd.index(w) for w in json.load(open('results/anatomy/quic/fq_weeks.json'))]
quic['summary'] = {m: {**{f'{k}_drop_fq_mean': float(d[qfq].mean()) for k, d in drops[m].items()},
                       **{f'{k}_drop_max': float(d.max()) for k, d in drops[m].items()},
                       'mix_only_max_abs_dev': float(np.abs(drops[m]['mix_only']).max())} for m in METRICS}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({'w16': w16, 'w1': w1, 'quic': quic}, indent=1))
print(json.dumps({'quic': {k: quic[k] for k in ('reference', 'summary')}, 'w16': {k: w16[k] for k in ('reference', 'summary', 'cache_check')},
                  'w1': {'reference': w1['reference'], 'event': w1['event_drop_10_12_vs_7_9'],
                         'synchrony': {k: v for k, v in w1['synchrony'].items() if k != 'by_boundary'}}}, indent=1))
