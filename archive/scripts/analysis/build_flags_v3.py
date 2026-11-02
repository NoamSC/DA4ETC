#!/usr/bin/env python
"""
Build the detector-v3 flag matrix (v2 + SWAP-GATED SHAPE rule) for the repair
pipeline.
==============================================================================

v2 / D2 (unchanged, reproduced bit-exactly from build_flags_v2.py):
  D2(c,t) = [R_corr(c,t) > thr]  OR  [dead-region(c,t)],
  then LATCH (release 0.15, NaN holds the latch).
  Week-16: 2437 flag cells, recall 0.826 / bleed 0.083.

v3 (validated by the detection-gap diagnostic, Week-16: recall 0.826 -> 0.871
at bleed 8.3 -> 8.5%):
  flag(c,t) = D2  OR  swap > thr_swap  OR  (margin_drop > thr_margin AND swap > 0)

Signals (label-free, per predicted-class region):
  margin_drop(c,t) = ref_margin[c] - wk_margin[t,c], where *_margin is the
    mean softmax top1-top2 margin over samples predicted c (verified bit-exact
    against results/detection_gap/labelfree_signals_w16.npz).
  swap(c,t): BBSE-corrected volume loss of class c paired with an emergent
    confuser's gain.  The original diagnostic's exact swap array is not
    recoverable from the stored artifacts (generator script lost), so this is
    a CALIBRATED RECONSTRUCTION of the recorded S1b definition:
      qhat_t   = BBSE prior estimate (pinv(C.T, rcond=1e-2) @ mu_t, clip>=0,
                 renormalised; C = reference-week row-stochastic confusion)
      rel_loss = clip((p_ref - qhat_t)/p_ref, 0, 1)          # c's volume loss
      gain_k   = clip(qhat_t - p_ref, 0, None)               # confuser gain
      E(c,t)   = {k != c : wk_msoft[t,c,k] - ref_msoft[c,k] > EPS_EMERGE}
      swap(c,t)= min(rel_loss_c, max_{k in E} gain_k)  if rel_loss_c > TAU_LOSS
                 and E non-empty, else 0.
    Calibration (Week-16 panel, masks present=Ntrue>=30 & f1_ref>0,
    degraded drop>0.15, healthy drop<=0.05): EPS_EMERGE=0.034, TAU_LOSS=0.05,
    thr_swap = q0.995 of healthy-cell swap values reproduces the diagnostic's
    add-on numbers: recall 0.8711 / bleed 0.0849 (target 0.871 / 0.085).

Thresholds:
  week16: thr_margin taken verbatim from
    results/detection_gap/labelfree_robustness_thresholds.json (q0.7 entry,
    0.11631411314010617); thr_swap = healthy-cell q0.995 of the reconstructed
    swap score.
  week1: no stored artifacts -> same healthy-cell-quantile calibration.
    thr_margin uses the effective healthy quantile of the Week-16 stored
    threshold (the quantile q_eff s.t. quantile(healthy_margin_w16, q_eff) =
    0.1163...), transferred to the Week-1 healthy margin distribution;
    thr_swap = healthy-cell q0.995, as in week16.

Output: results/detection_gap/flags_v3_<regime>.npz {flags: [T,180] bool,
weeks: [T]}.  Consumed by joint_repair_discriminative.py --flags.
"""
import argparse
import json
from pathlib import Path

import numpy as np

NUM_CLASSES = 180
MIN_REGION = 20          # dead-region gate (as in v2)
RCOND = 1e-2             # BBSE pseudo-inverse cutoff (repo convention)
EPS_EMERGE = 0.034       # emergent-confuser softmax-mass threshold (calibrated)
TAU_LOSS = 0.05          # min BBSE relative volume loss to consider a swap
SWAP_HQ = 0.995          # healthy-cell quantile for thr_swap

REG = {
    'week16': dict(cache='figs/isolation_w16/isolation_scores_cache.npz', ref=16,
                   thr=0.21595234348064105, release=0.15,
                   inf='results/inference_auditfix/week_16_vanilla_bs64',
                   signals='results/detection_gap/labelfree_signals_w16.npz',
                   refstats='results/detection_gap/ref_cell_margin_w16.npz',
                   thresholds='results/detection_gap/labelfree_robustness_thresholds.json'),
    'week1': dict(cache='figs/isolation/isolation_scores_cache.npz', ref=1,
                  thr=0.3536258632788629, release=0.15,
                  inf='results/inference_auditfix/week_1_vanilla_bs64'),
}


# ── raw-npz signal computation (used for week1; verified bit-exact vs the
#    stored week16 artifacts) ────────────────────────────────────────────────
def week_npz_path(inf, w):
    return Path(inf) / f'WEEK-2022-{int(w):02d}.npz'


def region_stats(path):
    """Per predicted-class region: counts, mean top1-top2 margin, mean softmax."""
    d = np.load(path)
    pred, soft = d['pred_labels'], d['softmax']
    part = np.partition(soft, NUM_CLASSES - 2, axis=1)
    marg = part[:, -1] - part[:, -2]
    pcnt = np.bincount(pred, minlength=NUM_CLASSES)[:NUM_CLASSES]
    wm = np.full(NUM_CLASSES, np.nan)
    ms = np.full((NUM_CLASSES, NUM_CLASSES), np.nan)
    for c in range(NUM_CLASSES):
        m = pred == c
        if m.sum() > 0:
            wm[c] = marg[m].mean()
            ms[c] = soft[m].mean(0)
    return pcnt, wm, ms


def ref_confusion(path):
    """Row-stochastic confusion C[k,c]=P(pred=c|true=k) + true prior p_ref."""
    d = np.load(path)
    true, pred = d['true_labels'], d['pred_labels']
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES))
    np.add.at(cm, (true, pred), 1.0)
    row = cm.sum(1, keepdims=True)
    row[row == 0] = 1
    C = cm / row
    p_ref = np.bincount(true, minlength=NUM_CLASSES).astype(float)
    p_ref /= p_ref.sum()
    return C, p_ref


def load_signals(cfg, weeks):
    """Return (wk_pcnt, wk_margin, wk_msoft, ref_margin, ref_msoft, C, p_ref)."""
    if 'signals' in cfg:                                   # week16: stored
        s = np.load(cfg['signals'])
        r = np.load(cfg['refstats'])
        return (s['wk_pcnt'].astype(float), s['wk_margin'],
                s['wk_msoft'].astype(float), s['ref_margin'],
                s['ref_msoft'].astype(float), r['C'], r['p_ref'])
    T = len(weeks)
    wk_pcnt = np.zeros((T, NUM_CLASSES))
    wk_margin = np.full((T, NUM_CLASSES), np.nan)
    wk_msoft = np.full((T, NUM_CLASSES, NUM_CLASSES), np.nan)
    for t, w in enumerate(weeks):
        wk_pcnt[t], wk_margin[t], wk_msoft[t] = region_stats(week_npz_path(cfg['inf'], w))
    _, ref_margin, ref_msoft = region_stats(week_npz_path(cfg['inf'], cfg['ref']))
    C, p_ref = ref_confusion(week_npz_path(cfg['inf'], cfg['ref']))
    return wk_pcnt, wk_margin, wk_msoft, ref_margin, ref_msoft, C, p_ref


def bbse_priors(wk_pcnt, C):
    mu = wk_pcnt / wk_pcnt.sum(1, keepdims=True)
    Cp = np.linalg.pinv(C.T, rcond=RCOND)
    qh = np.zeros_like(mu)
    for t in range(mu.shape[0]):
        p = np.clip(Cp @ mu[t], 0, None)
        qh[t] = p / p.sum()
    return qh


def swap_score(qh, p_ref, wk_msoft, ref_msoft):
    """Reconstructed S1b: BBSE volume loss of c paired w/ emergent confuser gain."""
    rel_loss = np.clip((p_ref[None, :] - qh) / np.clip(p_ref[None, :], 1e-12, None), 0, 1)
    gain = np.clip(qh - p_ref[None, :], 0, None)
    dm = np.nan_to_num(wk_msoft) - np.nan_to_num(ref_msoft)[None, :, :]
    for c in range(NUM_CLASSES):
        dm[:, c, c] = -9.0
    T = qh.shape[0]
    sw = np.zeros((T, NUM_CLASSES))
    for t in range(T):
        top = np.where(dm[t] > EPS_EMERGE, gain[t][None, :], 0.0).max(1)
        sw[t] = np.where(rel_loss[t] > TAU_LOSS, np.minimum(rel_loss[t], top), 0.0)
    return sw


# ── v2 / D2 core (identical logic to build_flags_v2.py) ─────────────────────
def region_counts(inf, weeks):
    out = np.zeros((len(weeks), NUM_CLASSES), int)
    for t, w in enumerate(weeks):
        p = np.load(week_npz_path(inf, w))['pred_labels']
        out[t] = np.bincount(p, minlength=NUM_CLASSES)[:NUM_CLASSES]
    return out


def d2_flags(cfg, R, present, f1ref, weeks):
    nobs = region_counts(cfg['inf'], weeks)
    dead = present & (nobs < MIN_REGION) & (f1ref[None, :] > 0)
    raw = present & ((R > cfg['thr']) | dead)
    flags = raw.copy()
    for c in range(flags.shape[1]):           # latch per class
        on = False
        for t in range(flags.shape[0]):
            if raw[t, c]:
                on = True
            elif on and np.isfinite(R[t, c]) and R[t, c] < cfg['release']:
                on = False
            flags[t, c] = on and present[t, c]
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--regime', choices=list(REG), required=True)
    args = ap.parse_args()
    cfg = REG[args.regime]

    z = np.load(cfg['cache'], allow_pickle=True)
    wn = z['week_nums']
    fwd = wn > cfg['ref']
    weeks = [int(x) for x in wn[fwd]]
    R = z['R_corr'][fwd]
    Nt = z['Ntrue'][fwd]
    f1ref = z['f1_ref']
    F1 = z['F1_true'][fwd]
    present = (Nt >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    drop = f1ref[None, :] - F1
    degraded = present & (drop > 0.15)
    healthy = present & (drop <= 0.05)

    # 1) D2 (v2 rule) — sanity gate
    D2 = d2_flags(cfg, R, present, f1ref, weeks)
    d2_rec = (D2 & degraded).sum() / degraded.sum()
    d2_bl = (D2 & healthy).sum() / healthy.sum()
    v2_path = Path(f'results/detection_gap/flags_v2_{args.regime}.npz')
    if v2_path.exists():
        v2 = np.load(v2_path)['flags']
        assert np.array_equal(D2, v2), 'D2 does not reproduce flags_v2 output!'
        print(f'[sanity] D2 reproduces {v2_path} bit-exactly '
              f'({int(D2.sum())} cells, recall {d2_rec:.4f}, bleed {d2_bl:.4f})')

    # 2) label-free shape signals
    wk_pcnt, wk_margin, wk_msoft, ref_margin, ref_msoft, C, p_ref = load_signals(cfg, weeks)
    qh = bbse_priors(wk_pcnt, C)
    sw = swap_score(qh, p_ref, wk_msoft, ref_msoft)
    md = ref_margin[None, :] - wk_margin           # margin drop

    # thresholds
    if 'thresholds' in cfg:                        # week16: stored q0.7 margin thr
        th = json.load(open(cfg['thresholds']))
        thr_margin = th['margin']['thr']
        hv = md[healthy]
        hv = hv[np.isfinite(hv)]
        q_eff_margin = float((hv <= thr_margin).mean())
        print(f'[calib] week16 stored thr_margin={thr_margin:.6f} '
              f'(healthy-cell effective quantile {q_eff_margin:.4f})')
    else:                                          # week1: transfer W16 q_eff
        th16 = json.load(open(REG['week16']['thresholds']))
        z16 = np.load(REG['week16']['cache'], allow_pickle=True)
        fwd16 = z16['week_nums'] > 16
        f1r16 = z16['f1_ref']
        pres16 = ((z16['Ntrue'][fwd16] >= 30) & np.isfinite(f1r16)[None, :]
                  & (f1r16[None, :] > 0))
        heal16 = pres16 & ((f1r16[None, :] - z16['F1_true'][fwd16]) <= 0.05)
        s16 = np.load(REG['week16']['signals'])
        md16 = (s16['ref_margin'][None, :] - s16['wk_margin'])[heal16]
        md16 = md16[np.isfinite(md16)]
        q_eff_margin = float((md16 <= th16['margin']['thr']).mean())
        hv = md[healthy]
        hv = hv[np.isfinite(hv)]
        thr_margin = float(np.quantile(hv, q_eff_margin))
        print(f'[calib] week1 thr_margin={thr_margin:.6f} '
              f'(healthy-cell quantile {q_eff_margin:.4f} transferred from week16)')
    thr_swap = float(np.quantile(sw[healthy], SWAP_HQ))
    print(f'[calib] thr_swap={thr_swap:.6f} (healthy-cell q{SWAP_HQ})')

    # 3) v3 = D2 OR swap>thr OR (margin-drop>thr AND swap>0)
    margin_fire = np.nan_to_num(md, nan=-np.inf) > thr_margin
    v3 = (D2 | (sw > thr_swap) | (margin_fire & (sw > 0))) & present

    rec = (v3 & degraded).sum() / degraded.sum()
    bl = (v3 & healthy).sum() / healthy.sum()
    out = f'results/detection_gap/flags_v3_{args.regime}.npz'
    np.savez(out, flags=v3, weeks=np.array(weeks))
    print(f'{args.regime}: D2 {int(D2.sum())} cells -> v3 {int(v3.sum())} cells '
          f'over {len(weeks)} wk x present {int(present.sum())} -> {out}')
    print(f'{args.regime}: D2 recall {d2_rec:.4f} / bleed {d2_bl:.4f}  ||  '
          f'v3 recall {rec:.4f} / bleed {bl:.4f}'
          + ('  (diagnostic target 0.871 / 0.085)' if args.regime == 'week16' else ''))


if __name__ == '__main__':
    main()
