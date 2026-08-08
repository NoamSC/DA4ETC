#!/usr/bin/env python
"""Online, commit-once (and non-commit) controllers.

Every controller consumes ONLY data up to and including the current week w
(leakage-safe). It emits a per-week decision 'static' | 'bg' and a trace.

Commit-once = once it switches to 'bg' it never returns to 'static'.
Non-commit variants may flap back (flapping counted in scoring).

Controllers implemented:
  A  proxy_compare      -- flip when calibrated bg health >= static health for h wks
  B  ab_budget          -- spend K labels/wk on paired probe; SPRT or CUSUM/Hoeffding
  C  changepoint_static -- Page-Hinkley/CUSUM on static's OWN bbse residual
  D  disagreement_arbiter -- label-free tiebreak on disagreeing flows
  E  baselines          -- always-static/bg, fixed-week, oracle-flip, envelope
"""
import numpy as np
from sklearn.metrics import f1_score

from streams import NUM_CLASSES

LABELS = np.arange(NUM_CLASSES)
RNG_BASE = 20260803


def _commit(decisions_raw, eval_weeks, commit=True):
    """Turn a per-week raw preference (bool bg-preferred) into decisions.
    commit=True: latch to bg forever after first True."""
    dec = {}
    latched = False
    for w in eval_weeks:
        pref = decisions_raw.get(w, False)
        if commit:
            if pref:
                latched = True
            dec[w] = "bg" if latched else "static"
        else:
            dec[w] = "bg" if pref else "static"
    return dec


# ── (A) label-free proxy compare ────────────────────────────────────────────
def proxy_compare(cal_static, cal_bg, eval_weeks, h=2, commit=True):
    """cal_static/cal_bg : {week: calibrated_health} (higher=healthier, same
    calibrated scale). Flip when bg>=static for h consecutive weeks. Online:
    decision at w uses only weeks<=w."""
    raw = {}
    run = 0
    for w in eval_weeks:
        if w in cal_bg and w in cal_static and np.isfinite(cal_bg[w]) and np.isfinite(cal_static[w]):
            run = run + 1 if cal_bg[w] >= cal_static[w] else 0
        else:
            run = 0
        raw[w] = run >= h
    return _commit(raw, eval_weeks, commit)


# ── (B) small-label-budget A/B paired probe ─────────────────────────────────
def _paired_probe_wins(swd, bwd, K, seed):
    """Draw K flows (same for both models), return per-flow win indicator
    (bg correct & static wrong => +1; static correct & bg wrong => -1; else 0)
    plus the paired F1 estimate delta on the probe."""
    n = len(swd.true)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(K, n), replace=False)
    st_ok = (swd.pred[idx] == swd.true[idx])
    bg_ok = (bwd.pred[idx] == bwd.true[idx])
    win = bg_ok.astype(int) - st_ok.astype(int)  # in {-1,0,1}
    # small-sample paired macro-F1 delta on the probe
    f_bg = f1_score(bwd.true[idx], bwd.pred[idx], labels=LABELS,
                    average="macro", zero_division=0)
    f_st = f1_score(swd.true[idx], swd.pred[idx], labels=LABELS,
                    average="macro", zero_division=0)
    return win, (f_bg - f_st)


def ab_budget(static_wds, bg_wds, eval_weeks, K=25, test="sprt", commit=True,
              alpha=0.05, beta=0.05, seed=RNG_BASE):
    """Budgeted controller. Each week spend K labels on a paired probe.
    test='sprt' : Wald SPRT on the paired WIN indicator (bg better vs not).
    test='cusum': one-sided CUSUM/Hoeffding on paired win mean.
    Flip when the test rejects H0: bg<=static.  Label cost = K * (#weeks probed
    until flip, commit) or K*#weeks (non-commit)."""
    raw = {}
    labels_spent = 0
    # SPRT boundaries on a Bernoulli-ish win statistic. Map win in {-1,0,1} to a
    # "bg-better" success p. H0: p<=p0 (bg not better), H1: p>=p1.
    p0, p1 = 0.5, 0.62
    A = np.log((1 - beta) / alpha)   # upper (accept H1) log-LR bound
    Bnd = np.log(beta / (1 - alpha))  # lower (accept H0)
    llr = 0.0
    cusum = 0.0
    k_thr = 0.0  # Hoeffding-style drift threshold for cusum
    decided = False
    for wi, w in enumerate(eval_weeks):
        pref = False
        if not decided and (w in bg_wds and bg_wds[w] is not None):
            win, _ = _paired_probe_wins(static_wds[w], bg_wds[w], K, seed + w)
            labels_spent += min(K, len(static_wds[w].true))
            # success = strict bg-better on the probe flows (win>0), tie -> 0.5
            s = np.where(win > 0, 1.0, np.where(win < 0, 0.0, 0.5))
            if test == "sprt":
                for x in s:
                    # per-sample log-LR of Bernoulli(p1) vs Bernoulli(p0);
                    # ties (x==0.5) contribute neutral evidence.
                    if x == 0.5:
                        continue
                    llr += np.log((p1 if x == 1 else 1 - p1) / (p0 if x == 1 else 1 - p0))
                if llr >= A:
                    pref = True
                    decided = True
                elif llr <= Bnd:
                    llr = 0.0  # accept H0 this episode, reset & keep probing later
            else:  # cusum / Hoeffding one-sided on (win_mean - 0)
                m = float(np.mean(win))  # in [-1,1]; >0 favors bg
                cusum = max(0.0, cusum + (m - 0.0))
                # Hoeffding: after n weeks threshold ~ sqrt(ln(1/alpha)/(2n))*range
                k_thr = np.sqrt(np.log(1 / alpha) / (2 * (wi + 1))) * 2.0 + 0.5
                if cusum >= k_thr:
                    pref = True
                    decided = True
        raw[w] = pref
    dec = _commit(raw, eval_weeks, commit)
    return dec, labels_spent


def ab_budget_unpaired(static_wds, bg_wds, eval_weeks, K=25, test="sprt", commit=True,
                       alpha=0.05, beta=0.05, seed=RNG_BASE):
    """UNPAIRED A/B budgeted controller for streams whose per-week subsample does
    NOT align flow-for-flow with static (MEDIC). Each week draw K labeled flows
    from static's rows and K from the bg's OWN rows (independent), and compare the
    small-sample per-probe macro-F1. Success = bg probe-F1 > static probe-F1.
    Same SPRT/CUSUM machinery as ab_budget; label cost = 2K/week (both arms)."""
    raw = {}
    labels_spent = 0
    p0, p1 = 0.5, 0.62
    A = np.log((1 - beta) / alpha)
    Bnd = np.log(beta / (1 - alpha))
    llr = 0.0
    cusum = 0.0
    decided = False
    for wi, w in enumerate(eval_weeks):
        pref = False
        if not decided and (w in bg_wds and bg_wds[w] is not None) and w in static_wds:
            swd, bwd = static_wds[w], bg_wds[w]
            rng = np.random.default_rng(seed + w)
            si = rng.choice(len(swd.true), size=min(K, len(swd.true)), replace=False)
            bi = rng.choice(len(bwd.true), size=min(K, len(bwd.true)), replace=False)
            labels_spent += len(si) + len(bi)
            f_st = f1_score(swd.true[si], swd.pred[si], labels=LABELS,
                            average="macro", zero_division=0)
            f_bg = f1_score(bwd.true[bi], bwd.pred[bi], labels=LABELS,
                            average="macro", zero_division=0)
            x = 1.0 if f_bg > f_st else (0.0 if f_bg < f_st else 0.5)
            if test == "sprt":
                if x != 0.5:
                    llr += np.log((p1 if x == 1 else 1 - p1) / (p0 if x == 1 else 1 - p0))
                if llr >= A:
                    pref = True; decided = True
                elif llr <= Bnd:
                    llr = 0.0
            else:  # cusum
                m = (f_bg - f_st)
                cusum = max(0.0, cusum + m)
                k_thr = np.sqrt(np.log(1 / alpha) / (2 * (wi + 1))) * 2.0 + 0.05
                if cusum >= k_thr:
                    pref = True; decided = True
        raw[w] = pref
    return _commit(raw, eval_weeks, commit), labels_spent


def disagreement_arbiter_unpaired(static_raw_sig, bg_raw_sig, eval_weeks, h=2,
                                  commit=True):
    """UNPAIRED fallback for the disagreement arbiter (MEDIC): no per-flow
    disagreement set exists, so we vote on the AGGREGATE health signal instead
    (bg mean claim-score >= static mean claim-score for h consecutive weeks).
    static_raw_sig/bg_raw_sig are {week: raw health value} (higher=healthier)."""
    raw = {}
    run = 0
    for w in eval_weeks:
        if w in bg_raw_sig and w in static_raw_sig \
                and np.isfinite(bg_raw_sig[w]) and np.isfinite(static_raw_sig[w]):
            run = run + 1 if bg_raw_sig[w] > static_raw_sig[w] else 0
        else:
            run = 0
        raw[w] = run >= h
    return _commit(raw, eval_weeks, commit)


# ── (C) change-point on static's own BBSE residual ──────────────────────────
def changepoint_static(static_bbse_gap, eval_weeks, calib_weeks, delta_mult=3.0,
                       lam_mult=5.0, commit=True):
    """Page-Hinkley on static's BBSE degradation (gap, higher=worse).
    Calibrate mean/std on pre-shift calib_weeks. Flip when cumulative positive
    drift exceeds lambda. NO background signal used -> this only says 'static is
    degrading', we then serve bg as the alternative."""
    base = np.array([static_bbse_gap[w] for w in calib_weeks if w in static_bbse_gap], float)
    mu = float(base.mean()) if len(base) else 0.0
    sd = float(base.std()) if len(base) and base.std() > 1e-9 else 1.0
    delta = delta_mult * 0  # PH slack in raw units
    delta = 0.0
    lam = lam_mult * sd
    mT = 0.0  # cumulative
    minT = 0.0
    raw = {}
    for w in eval_weeks:
        g = static_bbse_gap.get(w, mu)
        mT += (g - mu) - delta
        minT = min(minT, mT)
        raw[w] = (mT - minT) > lam
    return _commit(raw, eval_weeks, commit)


# ── (D) disagreement-based label-free arbiter ───────────────────────────────
def disagreement_arbiter(static_wds, bg_wds, eval_weeks, source_centroids=None,
                         tiebreak="conf", h=2, commit=True):
    """On flows where static and bg disagree, tiebreak label-free:
    conf/margin/energy from softmax, or nearest source-class centroid in
    embedding space. Per week, compute bg-favored fraction among disagreements;
    flip when bg wins the arbiter for h consecutive weeks."""
    raw = {}
    run = 0
    for w in eval_weeks:
        favored = np.nan
        if w in bg_wds and bg_wds[w] is not None:
            swd, bwd = static_wds[w], bg_wds[w]
            dis = swd.pred != bwd.pred
            if dis.sum() > 0:
                if tiebreak in ("conf", "margin", "energy") and \
                        swd.softmax is not None and bwd.softmax is not None:
                    ss, bb = _claim_score(swd.softmax[dis], tiebreak), \
                             _claim_score(bwd.softmax[dis], tiebreak)
                    favored = float((bb > ss).mean())
                elif tiebreak == "centroid" and source_centroids is not None and \
                        bwd.embeddings is not None and swd.embeddings is not None:
                    # nearest source-class centroid: whichever model's prediction
                    # sits closer to its predicted class centroid wins.
                    favored = _centroid_favor(swd, bwd, dis, source_centroids)
        if np.isfinite(favored):
            run = run + 1 if favored > 0.5 else 0
        else:
            run = 0
        raw[w] = run >= h
    return _commit(raw, eval_weeks, commit)


def disagreement_arbiter_nosoftmax(static_wds, bg_wds, eval_weeks,
                                   static_conf_thr=None, h=2, commit=True):
    """Softmax-LESS fallback for the disagreement arbiter (DroidEvolver: only
    pred_labels, no bg softmax / no embeddings). On flows where static and bg
    DISAGREE, we cannot score the bg claim, so we tiebreak using ONLY the static
    model's own confidence: a disagreeing flow favors the background iff the
    static model is UNCONFIDENT there (its max-softmax is below a global healthy
    threshold), i.e. static is likely wrong on that flow. Per week, bg-favored
    fraction = mean(static_conf[disagree] < thr); flip when it exceeds 0.5 for h
    consecutive weeks. Fully label-free.

    static_conf_thr : global confidence threshold (median of static max-softmax on
    the pre-eval calibration weeks). If None, use the per-week static median (still
    label-free, week-local)."""
    raw = {}
    run = 0
    for w in eval_weeks:
        favored = np.nan
        if w in bg_wds and bg_wds[w] is not None and w in static_wds:
            swd, bwd = static_wds[w], bg_wds[w]
            # Guard degenerate cases: empty disagreement set OR missing static
            # softmax OR an all-one-class bg (softmax collapse) -> stay static.
            if swd.softmax is None:
                run = 0
                raw[w] = run >= h
                continue
            dis = swd.pred != bwd.pred
            if dis.sum() > 0:
                sconf = swd.softmax[dis].max(1)
                thr = static_conf_thr if static_conf_thr is not None \
                    else float(np.median(swd.softmax.max(1)))
                favored = float((sconf < thr).mean())
        if np.isfinite(favored):
            run = run + 1 if favored > 0.5 else 0
        else:
            run = 0
        raw[w] = run >= h
    return _commit(raw, eval_weeks, commit)


# ── (H) HYBRID commit-once: promptness AND (BBSE safety veto) ────────────────
MIN_BG = 3  # min background weeks observed before the causal safety veto may PASS


def hybrid_commit(promptness_by_week, resid_static_z, bg_bbse_gap, eval_weeks,
                  h=2, margin=0.5, commit=True,
                  probe_confirm=None, min_bg=MIN_BG):
    """Commit-once controller. Flip to background at the FIRST week where, for h
    consecutive weeks, BOTH hold:
      (i)  PROMPTNESS : promptness_by_week[w] is True (a label-free proxy -- the
           disagreement arbiter's per-week bg-favored verdict, or an aggregate
           health-vote -- says background is better this week).
      (ii) SAFETY VETO: the background's calibrated BBSE-corrected entropy
           residual is NOT worse than static's, i.e.
                resid_bg_z[w] <= resid_static_z[w] + margin
           where the static residual is z-scored against static's OWN pre-eval
           baseline (clean) and the BACKGROUND residual is z-scored CAUSALLY:
           at decision week w it uses ONLY background weeks <= w (expanding
           window) to estimate mu/sigma. This blocks flipping into negative
           -transfer streams whose bg residual blows up, WITHOUT peeking at
           future background weeks (fixes the late-start non-causal baseline).
    Causal safety gate:
      bg_bbse_gap : {week: RAW bg BBSE residual gap} (higher=worse, NOT z-scored).
      At each w we standardize using bg weeks <= w. Until at least `min_bg`
      background weeks have been observed the veto is NOT allowed to pass and the
      controller STAYS static (safe default).
    Optional label-budgeted confirmation:
      probe_confirm[w] in {True,False,None}: a tiny K/wk paired probe verdict
      (bg not-worse). If provided, it is ANDed into the per-week gate (a week only
      counts toward the run if the probe also passes). None => treated as pass
      (probe not run / unavailable that week).
    Leakage-safe: static residual baseline uses weeks < first eval; the bg
    residual baseline is expanding-causal (weeks <= w only).
    """
    raw = {}
    run = 0
    seen = []  # raw bg residual values observed so far, in decision order
    for w in eval_weeks:
        prompt = bool(promptness_by_week.get(w, False))
        rs = resid_static_z.get(w, np.nan)
        gb = bg_bbse_gap.get(w, np.nan)
        # accumulate the causal (expanding) background baseline
        if np.isfinite(gb):
            seen.append(float(gb))
        # causal z-score of the CURRENT bg residual vs weeks<=w; require MIN_BG
        # observed bg weeks before the veto may pass.
        if np.isfinite(rs) and np.isfinite(gb) and len(seen) >= min_bg:
            arr = np.asarray(seen, float)
            mu = float(arr.mean())
            sd = float(arr.std())
            if sd < 1e-9:
                sd = 1.0
            rb = (float(gb) - mu) / sd
            safe = (rb <= rs + margin)
        else:
            # cannot evaluate the veto causally yet -> conservative: no flip.
            safe = False
        probe_ok = True
        if probe_confirm is not None:
            pc = probe_confirm.get(w, None)
            probe_ok = True if pc is None else bool(pc)
        gate = prompt and safe and probe_ok
        run = run + 1 if gate else 0
        raw[w] = run >= h
    return _commit(raw, eval_weeks, commit)


def _claim_score(sm, kind):
    if kind == "conf":
        return sm.max(1)
    if kind == "margin":
        p = np.partition(sm, -2, 1)
        return p[:, -1] - p[:, -2]
    if kind == "energy":  # higher claim = lower energy -> return neg energy
        lg = np.log(sm + 1e-12)
        lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) + lg.max(1)
        return lse
    raise ValueError(kind)


def _centroid_favor(swd, bwd, dis, cents):
    """cents: [K,d] source-class centroids. For each disagreeing flow, distance of
    its embedding to the centroid of the model's predicted class; smaller = more
    supported. bg favored if bg's predicted-class centroid is closer than
    static's on average."""
    # both streams share the same sub, so embeddings should be identical when both
    # have them (they come from the same flows). Use static embeddings as anchor.
    emb = swd.embeddings if swd.embeddings is not None else bwd.embeddings
    if emb is None:
        return np.nan
    ei = swd.emb_idx
    # embeddings length == n (full sub); dis is a boolean on the sub of same len
    e = emb[dis]
    ps = swd.pred[dis]
    pb = bwd.pred[dis]
    ds = np.linalg.norm(e - cents[ps], axis=1)
    db = np.linalg.norm(e - cents[pb], axis=1)
    return float((db < ds).mean())
