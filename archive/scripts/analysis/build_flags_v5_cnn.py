#!/usr/bin/env python
"""
Build the detector-v5 flag matrices for the CNN (flowpic) backbone, both regimes.

Faithful port of the CESNET multimodal chain (same recipe allot_flags_v5.py used
to port the detector to Allot -- the thresholds are absolute scores calibrated on
the MULTIMODAL week-16 model, so they do not carry to a different backbone; what
transfers is their EFFECTIVE HEALTHY-CELL QUANTILE):

  v2 : R_corr > thr_R  OR  dead-region (pcnt < 20, f1_ref > 0), per-class LATCH
       (release thr, NaN holds the latch)
  v3 : v2 | swap>thr_swap | (margin_drop>thr_margin & swap>0)
       swap = reconstructed S1b (EPS_EMERGE=0.034, TAU_LOSS=0.05 verbatim;
       thr_swap = healthy-cell q0.995 of this backbone's own swap scores)
  v4 : v3 | latch(msoft_tv>hq0.995 AND adj_tv>hq0.9), hq on the first 12 forward
       CAL weeks' healthy cells; latch release 0.5*thr on msoft_tv
  v5 : v4 | (present & R_corr > thr5)   -- recall-tuned add-on

Signals are computed OFFLINE from the frozen CNN inference npz (full softmax is
saved, unlike Allot): pcnt / wk_margin / wk_msoft per forward week, and the
reference-week stats (C, p_ref, ref_margin, ref_msoft, cell_S, cell_M).
R_corr / Ntrue / F1_true / f1_ref come from the CNN isolation caches built by
precision_isolation_ablation.py (identical recipe to the multimodal caches).

Usage:
    python scripts/analysis/build_flags_v5_cnn.py --regime week16
    python scripts/analysis/build_flags_v5_cnn.py --regime week1

Output: results/detection_round2/flags_v5_{regime}_cnn.npz  {flags, weeks}
        results/detection_round2/flags_{regime}_cnn_thresholds.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

MIN_REGION = 20
EPS_EMERGE = 0.034
TAU_LOSS = 0.05
SWAP_HQ = 0.995
CAL_WEEKS = 12
RCOND = 1e-2

REG = {
    'week16': dict(cache='figs/isolation_w16_cnn/isolation_scores_cache.npz', ref=16,
                   inf='results/inference/cesnet-tls-year22/cnn/train_week_16'),
    'week1':  dict(cache='figs/isolation_cnn/isolation_scores_cache.npz', ref=1,
                   inf='results/inference/cesnet-tls-year22/cnn/train_week_01'),
}

# CESNET multimodal week-16 absolute thresholds whose healthy quantile we transfer
W16 = dict(cache='figs/isolation_w16/isolation_scores_cache.npz', ref=16,
           thr=0.21595234348064105, release=0.15, v5_thr=0.10,
           signals='results/detection_gap/labelfree_signals_w16.npz',
           thresholds='results/detection_gap/labelfree_robustness_thresholds.json')


def w16_q_effs():
    z = np.load(ROOT / W16['cache'], allow_pickle=True)
    fwd = z['week_nums'] > W16['ref']
    R = z['R_corr'][fwd]
    Nt = z['Ntrue'][fwd]
    f1r = z['f1_ref']
    pres = (Nt >= 30) & np.isfinite(f1r)[None, :] & (f1r[None, :] > 0)
    heal = pres & ((f1r[None, :] - z['F1_true'][fwd]) <= 0.05)
    hv = R[heal]
    hv = hv[np.isfinite(hv)]
    q_thr = float((hv <= W16['thr']).mean())
    q_rel = float((hv <= W16['release']).mean())
    q_v5 = float((hv <= W16['v5_thr']).mean())
    th16 = json.load(open(ROOT / W16['thresholds']))
    s16 = np.load(ROOT / W16['signals'])
    md16 = (s16['ref_margin'][None, :] - s16['wk_margin'])[heal]
    md16 = md16[np.isfinite(md16)]
    q_margin = float((md16 <= th16['margin']['thr']).mean())
    return q_thr, q_rel, q_v5, q_margin


def hquant(score, mask, q):
    v = score[mask]
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q))


def latch(raw, score, thr_release, present):
    T, K = raw.shape
    out = np.zeros_like(raw)
    for c in range(K):
        on = False
        for t in range(T):
            if raw[t, c]:
                on = True
            elif on and np.isfinite(score[t, c]) and score[t, c] < thr_release:
                on = False
            out[t, c] = on and present[t, c]
    return out


def region_signals(pred, soft, K):
    """pcnt, mean top1-top2 margin per predicted region, KxK mean softmax per region."""
    part = np.partition(soft, K - 2, axis=1)
    marg = part[:, -1] - part[:, -2]
    pcnt = np.bincount(pred, minlength=K)[:K]
    wm = np.full(K, np.nan)
    ms = np.full((K, K), np.nan, dtype=np.float32)
    for c in range(K):
        m = pred == c
        if m.sum() > 0:
            wm[c] = marg[m].mean()
            ms[c] = soft[m].mean(0)
    return pcnt, wm, ms, marg


def build_ref_stats(true, pred, soft, K):
    cm = np.zeros((K, K))
    np.add.at(cm, (true, pred), 1.0)
    row = cm.sum(1, keepdims=True)
    row[row == 0] = 1
    C = cm / row
    p_ref = np.bincount(true, minlength=K).astype(float)
    p_ref /= p_ref.sum()
    part = np.partition(soft, K - 2, axis=1)
    marg = part[:, -1] - part[:, -2]
    ref_margin = np.full(K, np.nan)
    ref_msoft = np.full((K, K), np.nan, dtype=np.float32)
    for c in range(K):
        m = pred == c
        if m.sum() > 0:
            ref_margin[c] = marg[m].mean()
            ref_msoft[c] = soft[m].mean(0)
    cell_M = np.full((K, K), np.nan)
    cell_S = np.full((K, K, K), np.nan, dtype=np.float32)
    pairs = np.unique(np.stack([true, pred], 1), axis=0)
    for k, c in pairs:
        m = (true == k) & (pred == c)
        cell_M[k, c] = marg[m].mean()
        cell_S[k, c] = soft[m].mean(0)
    return C, p_ref, ref_margin, ref_msoft, cell_M, cell_S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--regime', choices=list(REG), required=True)
    ap.add_argument('--out_dir', default='results/detection_round2')
    args = ap.parse_args()
    cfg = REG[args.regime]

    z = np.load(ROOT / cfg['cache'], allow_pickle=True)
    wn = z['week_nums']
    fwd = wn > cfg['ref']
    weeks = [int(w) for w in wn[fwd]]
    R = z['R_corr'][fwd]
    Nt = z['Ntrue'][fwd]
    F1 = z['F1_true'][fwd]
    f1ref = z['f1_ref']
    K = len(f1ref)
    T = len(weeks)

    inf_dir = ROOT / cfg['inf']
    d = np.load(inf_dir / f"WEEK-2022-{cfg['ref']:02d}.npz")
    C, p_ref, ref_margin, ref_msoft_raw, cell_M, cell_S = build_ref_stats(
        d['true_labels'], d['pred_labels'], d['softmax'], K)
    ref_msoft = np.nan_to_num(ref_msoft_raw.astype(np.float64))
    cell_S_f = np.nan_to_num(cell_S.astype(np.float64))

    pcnt = np.zeros((T, K))
    md = np.full((T, K), np.nan)
    msoft = np.full((T, K, K), np.nan, dtype=np.float32)
    for t, w in enumerate(weeks):
        dz = np.load(inf_dir / f'WEEK-2022-{w:02d}.npz')
        pc, wm, ms, _ = region_signals(dz['pred_labels'], dz['softmax'], K)
        pcnt[t] = pc
        md[t] = ref_margin - wm
        msoft[t] = ms
        print(f'  signals wk {w:02d}: predicted regions {int((pc > 0).sum())}')

    present = (Nt >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    drop = f1ref[None, :] - F1
    degraded = present & (drop > 0.15)
    healthy = present & (drop <= 0.05)
    cal = np.zeros(T, bool)
    cal[:CAL_WEEKS] = True
    cal_heal = cal[:, None] & healthy

    q_thr, q_rel, q_v5, q_margin = w16_q_effs()
    thr_R = hquant(R, healthy, q_thr)
    rel_R = hquant(R, healthy, q_rel)
    thr5 = hquant(R, healthy, q_v5)
    thr_margin = hquant(md, healthy, q_margin)
    print(f'[calib] transferred q_effs: thr_R q{q_thr:.4f}->{thr_R:.4f}, '
          f'release q{q_rel:.4f}->{rel_R:.4f}, v5 q{q_v5:.4f}->{thr5:.4f}, '
          f'margin q{q_margin:.4f}->{thr_margin:.4f}')

    # ---- v2 ----
    dead = present & (pcnt < MIN_REGION) & (f1ref[None, :] > 0)
    raw2 = present & ((np.nan_to_num(R, nan=-np.inf) > thr_R) | dead)
    v2 = latch(raw2, R, rel_R, present)

    # ---- v3: swap + margin rules ----
    mu = pcnt / np.clip(pcnt.sum(1, keepdims=True), 1, None)
    Cp = np.linalg.pinv(C.T, rcond=RCOND)
    qh = np.zeros((T, K))
    for t in range(T):
        p = np.clip(Cp @ mu[t], 0, None)
        qh[t] = p / max(p.sum(), 1e-12)
    rel_loss = np.clip((p_ref[None, :] - qh) / np.clip(p_ref[None, :], 1e-12, None), 0, 1)
    gain = np.clip(qh - p_ref[None, :], 0, None)
    dm = np.nan_to_num(msoft.astype(np.float64)) - ref_msoft[None]
    for c in range(K):
        dm[:, c, c] = -9.0
    sw = np.zeros((T, K))
    for t in range(T):
        top = np.where(dm[t] > EPS_EMERGE, gain[t][None, :], 0.0).max(1)
        sw[t] = np.where(rel_loss[t] > TAU_LOSS, np.minimum(rel_loss[t], top), 0.0)
    thr_swap = hquant(sw, healthy, SWAP_HQ)
    margin_fire = np.nan_to_num(md, nan=-np.inf) > thr_margin
    v3 = (v2 | (sw > thr_swap) | (margin_fire & (sw > 0))) & present

    # ---- v4: gated msoft_tv & adj_tv (cal-window healthy quantiles) ----
    msoft_tv = 0.5 * np.abs(np.nan_to_num(msoft.astype(np.float64)) - ref_msoft[None]).sum(2)
    cell_ok = np.isfinite(cell_M) & (C > 0)
    adj_tv = np.full((T, K), np.nan)
    for t in range(T):
        wgt = qh[t][:, None] * C * cell_ok
        den = wgt.sum(0)
        for c in range(K):
            if den[c] <= 0:
                continue
            wc = wgt[:, c] / den[c]
            adj_tv[t, c] = 0.5 * np.abs(np.nan_to_num(msoft[t, c].astype(np.float64))
                                        - wc @ cell_S_f[:, c, :]).sum()
    thr1 = hquant(msoft_tv, cal_heal, 0.995)
    thr2 = hquant(adj_tv, cal_heal, 0.9)
    raw4 = (np.nan_to_num(msoft_tv, nan=-np.inf) > thr1) & \
           (np.nan_to_num(adj_tv, nan=-np.inf) > thr2)
    g4 = latch(raw4, msoft_tv, 0.5 * thr1, present)
    v4 = (v3 | g4) & present

    # ---- v5 ----
    v5 = (v4 | (present & (np.nan_to_num(R, nan=-np.inf) > thr5))) & present

    def rb(F):
        return ((F & degraded).sum() / max(degraded.sum(), 1),
                (F & healthy).sum() / max(healthy.sum(), 1), int(F.sum()))

    stats = {}
    for name, Fm in [('v2', v2), ('v3', v3), ('v4', v4), ('v5', v5)]:
        rec, bl, n = rb(Fm)
        stats[name] = dict(recall=float(rec), bleed=float(bl), cells=n)
        print(f'{args.regime} {name}: recall {rec:.4f} bleed {bl:.4f} cells {n} '
              f'(present {int(present.sum())}, degraded {int(degraded.sum())}, '
              f'healthy {int(healthy.sum())})')

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f'flags_v5_{args.regime}_cnn.npz'
    np.savez(out_npz, flags=v5, weeks=np.array(weeks))
    with open(out_dir / f'flags_{args.regime}_cnn_thresholds.json', 'w') as f:
        json.dump(dict(thr_R=thr_R, release_R=rel_R, thr_v5=thr5,
                       thr_margin=thr_margin, thr_swap=thr_swap,
                       thr_msoft_tv=thr1, thr_adj_tv=thr2,
                       q_effs=dict(thr_R=q_thr, release=q_rel, v5=q_v5,
                                   margin=q_margin),
                       stats=stats), f, indent=2)
    print(f'saved -> {out_npz}')


if __name__ == '__main__':
    main()
