"""Shared helpers for the anatomy analyses (scripts/anatomy/*).

Read-only use of existing outputs. Writes only under results/anatomy/.
- per-class confusion counts per week from an inference dir (cached)
- step-vs-ramp fits, reusing the canonical fitting functions of
  scripts/analysis/e4_step_vs_ramp_sweep.py (imported read-only)
"""
import json
import os
import sys

import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, ROOT)
sys.path.insert(0, f'{ROOT}/scripts/analysis')

from e4_step_vs_ramp_sweep import (fit_step, fit_lin, fit_sigmoid, bic,  # noqa: E402
                                   MIN_WEEKS)

NCLS = 180
N_PRESENT = 30          # class-week is "present" if Ntrue >= 30 (panel rule)
CACHE_DIR = f'{ROOT}/results/anatomy/cache'
FQ_WEEKS = range(41, 53)      # paper final-quarter convention (12 weeks)


def week_npz(d, w):
    return f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz'


def counts_from_labels(t, p, ncls=NCLS):
    """Per-class tp, fp, fn, ntrue."""
    tp = np.bincount(t[t == p], minlength=ncls)[:ncls]
    npred = np.bincount(p, minlength=ncls)[:ncls]
    ntrue = np.bincount(t, minlength=ncls)[:ncls]
    return np.stack([tp, npred - tp, ntrue - tp, ntrue]).astype(np.int64)


def load_counts(d, weeks, rows='all', ref_dir=None, tag=None):
    """Return dict week -> (4, NCLS) counts [tp, fp, fn, ntrue].

    rows='all'  : every row of the npz.
    rows='emb'  : only the embedding subsample rows (npz 'embedding_indices'
                  of ref_dir), used to score a reference on the rows a
                  subset-only method (DroidEvolver++) predicts.
    Cached in results/anatomy/cache/<tag>.npz (safe to re-run).
    """
    tag = tag or d.replace('/', '__')
    os.makedirs(CACHE_DIR, exist_ok=True)
    cp = f'{CACHE_DIR}/{tag}.npz'
    if os.path.exists(cp):
        z = np.load(cp)
        out = {int(w): z[f'w{w}'] for w in z['weeks']}
        if all(w in out for w in weeks if os.path.exists(week_npz(d, w))):
            return out
    out = {}
    for w in weeks:
        f = week_npz(d, w)
        if not os.path.exists(f):
            continue
        z = np.load(f)
        t = z['true_labels']
        p = z['pred_labels']
        if rows == 'emb':
            ei = np.load(week_npz(ref_dir, w))['embedding_indices']
            t, p = t[ei], p[ei]
        out[w] = counts_from_labels(t.astype(np.int64), p.astype(np.int64))
    np.savez(cp, weeks=np.array(sorted(out)),
             **{f'w{w}': v for w, v in out.items()})
    return out


def f1_from_counts(c):
    tp, fp, fn, _ = c.astype(float)
    den = 2 * tp + fp + fn
    with np.errstate(invalid='ignore', divide='ignore'):
        f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
        rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), np.nan)
        prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
    return f1, rec, prec


def fit_all(weeks, F1f, Nf, ref, min_weeks=MIN_WEEKS, exclude_weeks=()):
    """Canonical e4 fit for every fittable class.

    weeks: (W,) forward calendar weeks; F1f/Nf: (W, C); ref: (C,).
    Returns dict cls -> fit record (same fields as e4 all_fits).
    """
    keep = ~np.isin(weeks, list(exclude_weeks))
    weeks, F1f, Nf = weeks[keep], F1f[keep], Nf[keep]
    present = (Nf >= N_PRESENT) & np.isfinite(F1f)
    fits = {}
    for c in range(F1f.shape[1]):
        m = present[:, c]
        n = int(m.sum())
        if n < min_weeks or not np.isfinite(ref[c]):
            continue
        x = weeks[m].astype(float)
        y = F1f[m, c]
        drop = float(ref[c] - y.min())
        sse_step, step_week, pre, post = fit_step(x, y)
        sse_lin = fit_lin(x, y)
        sse_sig, w_sig, trans = fit_sigmoid(x, y, step_week, pre, post)
        b_step = bic(sse_step, n, 3)
        b_lin = bic(sse_lin, n, 2)
        fits[c] = dict(cls=c, ref=float(ref[c]), drop=drop, n_weeks=n,
                       step_week=int(step_week), step_pre=float(pre),
                       step_post=float(post), sse_step=float(sse_step),
                       sse_lin=float(sse_lin), sse_sig=sse_sig,
                       bic_step=float(b_step), bic_lin=float(b_lin),
                       sig_width_wd=w_sig, trans_weeks_10_90=trans,
                       step_wins=bool(b_step < b_lin))
    return fits


GATE = 0.10  # paper step rule (user, 2026-11-03): BIC step AND fitted F1 loss at the step >= GATE (= A2 taxonomy gate)


EXPOSURE_THR = 0.10  # TLS apps with exposure >= this carry the 22 June 2022 export/curation artifact (A9, a11_link_artifact.py)


def exposed_apps(thr=EXPOSURE_THR):
    """TLS class ids whose 22 June histogram exact-match share drops by >= thr (~ share of flows on the three links)."""
    lm = json.load(open('/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json'))
    ex = json.load(open(f'{ROOT}/results/anatomy/a11_link_artifact.json'))['exposure']
    return {lm[a] for a, v in ex.items() if v >= thr}


# Week-50 collection change (NUMBERS A9c, N27): the week-50 steps of these TLS apps have a shown collection mechanism
# (p25_w50_anatomy.py MECH; accuweather is kept). Switch: ANAT_NO_W50=1 removes them in addition to the A9 steps; the outputs
# then carry W50_SFX next to the default files. To make the exclusion the default, set EXCL_W50_DEFAULT = True (N30).
W50_MECH = ('facebook-graph', 'instagram', 'whatsapp', 'seznam-search', 'opera-autoupdate', 'github')
EXCL_W50_DEFAULT = True
EXCL_W50 = os.environ.get('ANAT_NO_W50', '1' if EXCL_W50_DEFAULT else '0') == '1'
W50_SFX = '' if EXCL_W50 == EXCL_W50_DEFAULT else ('_no_w50' if EXCL_W50 else '_with_w50')


def w50_steps(fits):
    """TLS class ids removed by the week-50 switch: W50_MECH apps whose step (BIC, drop > 0.15) is at week 50."""
    lm = json.load(open('/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json'))
    ids = {lm[a] for a in W50_MECH}
    return {c for c, r in fits.items() if c in ids and r['step_wins'] and r['step_week'] == 50 and r['drop'] > 0.15}


def gate_steps(fits, gate=GATE):
    """Copy of fits with step_wins restricted to steps that lose >= gate F1 (pre - post)."""
    return {c: dict(r, step_wins=r['step_wins'] and r['step_pre'] - r['step_post'] >= gate) for c, r in fits.items()}


def anatomy_stats(fits, thr):
    """Headline anatomy stats at degradation threshold thr."""
    deg = [r for r in fits.values() if r['drop'] > thr]
    if not deg:
        return dict(threshold=thr, n_eligible=len(fits), n_degraded=0)
    d = np.array([r['drop'] for r in deg])
    s = np.array([r['step_wins'] for r in deg])
    tw = np.array([r['trans_weeks_10_90'] for r in deg], float)
    tws = tw[s]
    return dict(threshold=thr, n_eligible=len(fits), n_degraded=len(deg),
                n_step=int(s.sum()), step_fraction=float(s.mean()),
                lost_mass_share_step=float(d[s].sum() / d.sum()),
                median_width_all=float(np.nanmedian(tw)) if np.isfinite(tw).any() else None,
                median_width_step=float(np.nanmedian(tws)) if np.isfinite(tws).any() else None,
                n_width_finite=int(np.isfinite(tw).sum()))


def md_to_tex(lines, src):
    """Every markdown table in `lines` ('| a | b |' rows; separator rows skipped) -> a booktabs tabular; one string."""
    def esc(x):
        for a, b in (('\\', '\\textbackslash{}'), ('%', '\\%'), ('&', '\\&'), ('_', '\\_'), ('#', '\\#'), ('>=', '$\\geq$'),
                     ('<=', '$\\leq$'), ('->', '$\\to$'), ('→', '$\\to$'), ('~', '$\\sim$'), ('–', '--'), ('±', '$\\pm$'),
                     ('Δ', '$\\Delta$'), ('∝', '$\\propto$'), ('≥', '$\\geq$'), ('≤', '$\\leq$'), ('×', '$\\times$')):
            x = x.replace(a, b)
        return x
    blocks, cur = [], []
    for ln in list(lines) + ['']:
        if ln.lstrip().startswith('|'):
            cur.append(ln)
        elif cur:
            blocks.append(cur)
            cur = []
    out = [f'% auto-generated by {src} (one tabular per table of the .md)']
    for b in blocks:
        rows = [[c.strip() for c in r.strip().strip('|').split('|')] for r in b
                if not set(r.replace('|', '').strip()) <= set('-: ')]
        n = len(rows[0])
        out += ['\\begin{tabular}{l' + 'r' * (n - 1) + '}', '\\toprule', ' & '.join(esc(c) for c in rows[0]) + ' \\\\', '\\midrule']
        out += [' & '.join(esc(c) for c in r) + ' \\\\' for r in rows[1:]]
        out += ['\\bottomrule', '\\end{tabular}', '']
    return '\n'.join(out)


def flatten_png(path):
    """Paper figures as RGB without an alpha channel (some PDF renderers tint RGBA images grey)."""
    from PIL import Image
    Image.open(path).convert('RGB').save(path)


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, default=conv)
