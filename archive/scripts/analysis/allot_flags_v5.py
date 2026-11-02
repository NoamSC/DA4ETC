"""
Build the detector-v5 flag matrix for the Allot panels (from pass-A signals).

Faithful port of the CESNET chain:
  v2 (build_flags_v2.py) : R_corr > thr_R  OR  dead-region (<20 predicted
                           samples, f1_ref>0), then per-class LATCH
                           (release thr, NaN holds the latch).
  v3 (build_flags_v3.py) : v2 | swap>thr_swap | (margin_drop>thr_margin & swap>0)
                           swap = reconstructed S1b (EPS_EMERGE=0.034,
                           TAU_LOSS=0.05 kept verbatim; thr_swap = healthy-cell
                           q0.995).
  v4 (detection_round2)  : v3 | latch(msoft_tv>hq0.995 AND adj_tv>hq0.9)
                           (hq = healthy-cell quantile on the first 12 forward
                           CAL windows; latch release 0.5*thr on msoft_tv).
  v5 (build_flags_v5)    : v4 | (present & R_corr > thr5)  -- recall-tuned.

Threshold transfer: the CESNET absolute thresholds (thr_R=0.21595 / release
0.15 for week16, and the v5 add-on 0.10, margin q0.7 thr) do not carry across
datasets, so we transfer their EFFECTIVE HEALTHY-CELL QUANTILE, exactly the
mechanism build_flags_v3.py used to port week16 -> week1: q_eff = fraction of
CESNET-w16 healthy cells below the threshold; the Allot threshold is that
quantile of Allot's own healthy cells. Healthy/degraded cell labels use true F1
(drop<=0.05 / >0.15), the same supervision the CESNET calibration used.

Output: results/allot_maintenance/flags/<panel>_flags.npz
        {flags_v2, flags_v3, flags_v4, flags_v5, windows} + thresholds json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PANEL_REF = {'early_eq': 1, 'quarter_eq': 13}
MIN_REGION = 20
EPS_EMERGE = 0.034
TAU_LOSS = 0.05
SWAP_HQ = 0.995
CAL_WINDOWS = 12
RCOND = 1e-2

# CESNET week-16 absolute thresholds whose healthy quantile we transfer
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
    # margin threshold: stored q0.7 entry -> its effective healthy quantile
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', choices=list(PANEL_REF), required=True)
    ap.add_argument('--signals-root', default='results/allot_maintenance/signals')
    ap.add_argument('--out-root', default='results/allot_maintenance/flags')
    args = ap.parse_args()
    ref = PANEL_REF[args.panel]

    sig_dir = ROOT / args.signals_root / args.panel
    rz = np.load(sig_dir / 'ref_stats.npz', allow_pickle=True)
    C = rz['C']
    p_ref = rz['p_ref']
    f1ref = rz['f1_ref']
    ref_margin = rz['ref_margin']
    ref_msoft = np.nan_to_num(rz['ref_msoft'].astype(np.float64))
    cell_S = np.nan_to_num(rz['cell_S'].astype(np.float64))
    cell_M = rz['cell_M']
    K = len(f1ref)

    wins = sorted(int(p.name[7:9]) for p in sig_dir.glob('window_*.npz'))
    wins = [w for w in wins if w > ref]
    T = len(wins)
    R = np.full((T, K), np.nan)
    Nt = np.zeros((T, K), int)
    F1 = np.full((T, K), np.nan)
    pcnt = np.zeros((T, K))
    md = np.full((T, K), np.nan)
    msoft = np.full((T, K, K), np.nan)
    for t, w in enumerate(wins):
        z = np.load(sig_dir / f'window_{w:02d}.npz', allow_pickle=True)
        R[t] = z['R_corr']
        Nt[t] = z['Ntrue']
        F1[t] = z['F1_true']
        pcnt[t] = z['pcnt']
        md[t] = ref_margin - z['wk_margin']
        msoft[t] = z['wk_msoft']

    present = (Nt >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    drop = f1ref[None, :] - F1
    degraded = present & (drop > 0.15)
    healthy = present & (drop <= 0.05)
    cal = np.zeros(T, bool)
    cal[:CAL_WINDOWS] = True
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
    dm = np.nan_to_num(msoft) - ref_msoft[None]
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
    msoft_tv = 0.5 * np.abs(np.nan_to_num(msoft) - ref_msoft[None]).sum(2)
    cell_ok = np.isfinite(cell_M) & (C > 0)
    adj_tv = np.full((T, K), np.nan)
    for t in range(T):
        wgt = qh[t][:, None] * C * cell_ok
        den = wgt.sum(0)
        for c in range(K):
            if den[c] <= 0:
                continue
            wc = wgt[:, c] / den[c]
            adj_tv[t, c] = 0.5 * np.abs(np.nan_to_num(msoft[t, c]) - wc @ cell_S[:, c, :]).sum()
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
    for name, F in [('v2', v2), ('v3', v3), ('v4', v4), ('v5', v5)]:
        rec, bl, n = rb(F)
        stats[name] = dict(recall=float(rec), bleed=float(bl), cells=n)
        print(f'{args.panel} {name}: recall {rec:.4f} bleed {bl:.4f} cells {n} '
              f'(present {int(present.sum())}, degraded {int(degraded.sum())}, '
              f'healthy {int(healthy.sum())})')

    out_dir = ROOT / args.out_root
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f'{args.panel}_flags.npz', flags_v2=v2, flags_v3=v3,
             flags_v4=v4, flags_v5=v5, flags=v5, windows=np.array(wins),
             present=present)
    with open(out_dir / f'{args.panel}_thresholds.json', 'w') as f:
        json.dump(dict(thr_R=thr_R, release_R=rel_R, thr_v5=thr5,
                       thr_margin=thr_margin, thr_swap=thr_swap,
                       thr_msoft_tv=thr1, thr_adj_tv=thr2,
                       q_effs=dict(thr_R=q_thr, release=q_rel, v5=q_v5,
                                   margin=q_margin),
                       stats=stats), f, indent=2)
    print(f'saved -> {out_dir / (args.panel + "_flags.npz")}')


if __name__ == '__main__':
    main()
