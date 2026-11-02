#!/usr/bin/env python
"""Leakage-safe backtest runner for the flip-controller harness.

For each family (w16, w1) and each background stream vs the family's static:
  * load all weeks aligned to static sub
  * build the model-own-source-week BBSE reference for each model
  * compute label-free signals + calibrations (leakage-safe baseline weeks)
  * run every controller (commit-once + non-commit variants + baselines)
  * score vs oracle envelope, oracle-commit-flip, and always-background
  * mirror-validate each label-free signal against the true F1 crossover

Outputs
  results/critics_repro/flip/results_matrix.json
  results/critics_repro/flip/mirror_validation.json
  results/critics_repro/flip/traces/<family>__<bg>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))  # scripts/analysis on path if needed

import streams as S
import signals as SIG
import scoring as SC
import controllers as C

OUT = S.REPO / "results/critics_repro/flip"
(OUT / "traces").mkdir(parents=True, exist_ok=True)


def load_all(spec, static_ref, weeks):
    out = {}
    is_medic = spec.name in S.MEDIC_STREAMS
    for w in weeks:
        try:
            if is_medic:
                wd = S.load_medic_week(spec.name, w)
            else:
                wd = S.load_week(spec, w, static_ref)
        except Exception as e:
            print(f"  ! {spec.name} wk{w}: {e}")
            wd = None
        if wd is not None:
            out[w] = wd
    return out


def source_bbse_ref(spec, static_ref):
    """Build BBSE ref on the model's OWN source week. If the stream has no source
    week file (DANN-w16, ST, DroidEvolver start after source), fall back to the
    earliest available week as a stand-in reference and flag it."""
    if spec.name in S.MEDIC_STREAMS:
        # MEDIC has no source-week file; build BBSE ref on its earliest eval week.
        rel, prefix = S.MEDIC_STREAMS[spec.name]
        z = np.load(S.REPO / rel)
        avail = sorted(int(k.rsplit("_", 1)[1]) for k in z.files
                       if k.startswith(f"{prefix}_true_"))
        if not avail:
            return None, None
        sw = avail[0]
        wd = S.load_medic_week(spec.name, sw)
        if wd is None or wd.softmax is None:
            return None, sw
        ref = SIG.build_bbse_ref(wd.true, wd.pred, wd.softmax)
        return ref, sw
    sw = spec.source_week
    fp = S.week_file(S.REPO / spec.directory, sw)
    fallback = False
    if not fp.exists():
        avail = spec.available_weeks()
        if not avail:
            return None, None
        sw = avail[0]
        fallback = True
    wd = S.load_week(spec, sw, static_ref)
    if wd is None or wd.softmax is None:
        return None, sw if fallback else None
    ref = SIG.build_bbse_ref(wd.true, wd.pred, wd.softmax)
    return ref, (sw if fallback else None)


def build_source_centroids(static_spec, static_ref):
    """Source-class centroids in embedding space from the static model's source
    week (label-free at deploy time: centroids are a property of the source)."""
    sw = static_spec.source_week
    wd = S.load_week(static_spec, sw, static_ref)
    if wd is None or wd.embeddings is None:
        return None
    K = S.NUM_CLASSES
    d = wd.embeddings.shape[1]
    cents = np.zeros((K, d), np.float32)
    for c in range(K):
        m = wd.true == c
        if m.sum() > 0:
            cents[c] = wd.embeddings[m].mean(0)
        else:
            cents[c] = 1e6  # unreachable centroid for empty classes
    return cents


def run_family(fam_key):
    fam = S.FAMILIES[fam_key]
    static_spec = S.STREAMS[fam["static"]]
    static_ref = S.StaticReference(static_spec)
    eval_weeks = fam["eval_weeks"]
    source_week = fam["source_week"]
    # calibration/baseline weeks: strictly before the first eval week.
    first_eval = eval_weeks[0]
    calib_weeks = [w for w in range(0, first_eval)]  # e.g. 0..16 for w16

    print(f"== family {fam_key}: static={static_spec.name} eval {eval_weeks[0]}-{eval_weeks[-1]}")
    static_wds = load_all(static_spec, static_ref, list(range(0, 53)))
    static_bbse, _ = source_bbse_ref(static_spec, static_ref)
    cents = build_source_centroids(static_spec, static_ref)

    # static label-free raw signals across all weeks (for calibration baselines
    # we need the static model on its OWN early weeks -> present for static)
    static_raw = {sig: {} for sig in SIG.LABELFREE_SIGNALS}
    static_bbse_gap = {}
    for w, wd in static_wds.items():
        sv = SIG.week_signals(wd.softmax, wd.pred, static_bbse)
        for sig in SIG.LABELFREE_SIGNALS:
            if sig in sv:
                static_raw[sig][w] = sv[sig]
        if static_bbse is not None and wd.softmax is not None:
            static_bbse_gap[w] = SIG.bbse_gap(wd.softmax, wd.pred, static_bbse)

    results = {}
    mirror = {}

    for bg_name in fam["backgrounds"]:
        bg_spec = S.STREAMS[bg_name]
        unpaired = bg_name in S.UNPAIRED_STREAMS  # MEDIC: own subsample, no per-flow pairing
        bg_wds = load_all(bg_spec, static_ref, eval_weeks)
        if not bg_wds:
            print(f"  -- {bg_name}: no weeks, skip")
            continue
        bg_bbse, bg_fallback = source_bbse_ref(bg_spec, static_ref)

        # bg calibration baseline: strictly before first eval week is impossible
        # for streams that start AT first_eval (ST/DE/DANN). Use the bg's own
        # earliest few eval weeks as the healthy baseline (leakage note below).
        bg_avail = sorted(bg_wds.keys())
        bg_base_weeks = [w for w in calib_weeks if w in bg_wds]
        used_early_bg_baseline = False
        if not bg_base_weeks:
            bg_base_weeks = bg_avail[:3]  # earliest 3 eval weeks as healthy ref
            used_early_bg_baseline = True

        # bg raw signals
        bg_raw = {sig: {} for sig in SIG.LABELFREE_SIGNALS}
        bg_bbse_gap = {}
        for w, wd in bg_wds.items():
            sv = SIG.week_signals(wd.softmax, wd.pred, bg_bbse)
            for sig in SIG.LABELFREE_SIGNALS:
                if sig in sv:
                    bg_raw[sig][w] = sv[sig]
            if bg_bbse is not None and wd.softmax is not None:
                bg_bbse_gap[w] = SIG.bbse_gap(wd.softmax, wd.pred, bg_bbse)

        has_softmax = bg_spec.has_softmax and any(bg_raw["conf"])

        # ── hindsight scoring ground truth ─────────────────────────────────
        f1s = SC.true_f1_series(static_wds, bg_wds)
        env = SC.envelope(f1s, eval_weeks)
        env_sum = SC.summarize(env, eval_weeks)
        oc_week, oc_series = SC.oracle_commit_flip(f1s, eval_weeks)
        oc_sum = SC.summarize(oc_series, eval_weeks)
        xover = SC.true_crossover_week(f1s, eval_weeks)
        always_bg = SC.served_f1(f1s, {w: "bg" for w in eval_weeks}, eval_weeks)
        always_bg_sum = SC.summarize(always_bg, eval_weeks)
        always_st = SC.served_f1(f1s, {w: "static" for w in eval_weeks}, eval_weeks)
        always_st_sum = SC.summarize(always_st, eval_weeks)

        # ── calibrated signals (leakage-safe) ──────────────────────────────
        cal_static, cal_bg = {}, {}
        for sig in SIG.LABELFREE_SIGNALS:
            cs, _, _ = SIG.zscore_series(static_raw[sig], calib_weeks) \
                if static_raw[sig] else ({}, 0, 1)
            cb, _, _ = SIG.zscore_series(bg_raw[sig], bg_base_weeks) \
                if bg_raw[sig] else ({}, 0, 1)
            cal_static[sig] = cs
            cal_bg[sig] = cb

        # ── mirror validation (per signal) ─────────────────────────────────
        mkey = f"{fam_key}::{bg_name}"
        mirror[mkey] = {}
        weeks_with_bg = [w for w in eval_weeks if f1s.get(w, (None, None))[1] is not None]
        true_gap = np.array([f1s[w][1] - f1s[w][0] for w in weeks_with_bg])
        for sig in SIG.LABELFREE_SIGNALS:
            if not (has_softmax and bg_raw[sig] and static_raw[sig]):
                continue
            sig_gap = np.array([cal_bg[sig].get(w, np.nan) - cal_static[sig].get(w, np.nan)
                                for w in weeks_with_bg])
            ok = np.isfinite(sig_gap) & np.isfinite(true_gap)
            if ok.sum() < 4:
                continue
            rho, p = spearmanr(sig_gap[ok], true_gap[ok])
            sign_agree = float(np.mean(np.sign(sig_gap[ok]) == np.sign(true_gap[ok])))
            # lead/lag: first week signal_gap>0 vs true crossover
            sig_cross = next((w for w in weeks_with_bg
                              if np.isfinite(cal_bg[sig].get(w, np.nan) - cal_static[sig].get(w, np.nan))
                              and (cal_bg[sig][w] - cal_static[sig][w]) > 0), None)
            lead = (xover - sig_cross) if (xover is not None and sig_cross is not None) else None
            mirror[mkey][sig] = dict(spearman=_f(rho), spearman_p=_f(p),
                                     sign_agree=sign_agree,
                                     signal_crossover=sig_cross,
                                     true_crossover=xover, lead=lead)
        # paired-agreement mirror stat (scale-free) for conf/margin/energy.
        # UNPAIRED (MEDIC): no per-flow pairing -> skip; aggregate signals above
        # already cover MEDIC.
        for key in ["conf", "margin", "energy"]:
            if not has_softmax or unpaired:
                continue
            frac = {w: SIG.paired_claim_fraction(static_wds[w], bg_wds[w], key)
                    for w in weeks_with_bg if w in static_wds and w in bg_wds}
            gap = np.array([frac.get(w, np.nan) - 0.5 for w in weeks_with_bg])
            ok = np.isfinite(gap) & np.isfinite(true_gap)
            if ok.sum() >= 4:
                rho, p = spearmanr(gap[ok], true_gap[ok])
                mirror[mkey][f"paired_{key}"] = dict(
                    spearman=_f(rho), spearman_p=_f(p),
                    sign_agree=_f(np.mean(np.sign(gap[ok]) == np.sign(true_gap[ok]))))

        # ── controllers ────────────────────────────────────────────────────
        ctrl_decisions = {}

        # (E) baselines
        ctrl_decisions["always_static"] = {w: "static" for w in eval_weeks}
        ctrl_decisions["always_bg"] = {w: "bg" for w in eval_weeks}
        ctrl_decisions["oracle_commit_flip"] = _decmap_from_flip(oc_week, eval_weeks)
        # fixed-week sweep: pick best fixed flip week in hindsight is oracle; we
        # log a few representative fixed weeks as non-adaptive references
        for fw in [eval_weeks[0], eval_weeks[len(eval_weeks)//2], eval_weeks[-1]]:
            ctrl_decisions[f"fixed_w{fw}"] = _decmap_from_flip(fw, eval_weeks)

        # (A) proxy_compare on each calibrated signal + h in {1,2,3}
        if has_softmax:
            for sig in SIG.LABELFREE_SIGNALS:
                if not (cal_bg[sig] and cal_static[sig]):
                    continue
                for h in (1, 2, 3):
                    ctrl_decisions[f"A_proxy_{sig}_h{h}"] = C.proxy_compare(
                        cal_static[sig], cal_bg[sig], eval_weeks, h=h, commit=True)
                # one non-commit variant (h=2)
                ctrl_decisions[f"A_proxy_{sig}_h2_nocommit"] = C.proxy_compare(
                    cal_static[sig], cal_bg[sig], eval_weeks, h=2, commit=False)

        # (B) ab_budget, sweep K and test. PAIRED probe for aligned streams;
        # UNPAIRED probe (independent K/arm) for MEDIC.
        ab_costs = {}
        for K in (5, 10, 25, 50, 100):
            for test in ("sprt", "cusum"):
                if unpaired:
                    dec, cost = C.ab_budget_unpaired(static_wds, bg_wds, eval_weeks,
                                                     K=K, test=test)
                else:
                    dec, cost = C.ab_budget(static_wds, bg_wds, eval_weeks, K=K, test=test)
                name = f"B_ab_{test}_K{K}"
                ctrl_decisions[name] = dec
                ab_costs[name] = cost

        # (C) changepoint on static's own bbse
        if static_bbse_gap:
            for lam in (3.0, 5.0, 8.0):
                ctrl_decisions[f"C_changepoint_lam{lam}"] = C.changepoint_static(
                    static_bbse_gap, eval_weeks, calib_weeks, lam_mult=lam)

        # (D) disagreement arbiter. PAIRED (per-flow disagreement vote) for aligned
        # streams; UNPAIRED (aggregate raw-signal vote) fallback for MEDIC.
        if has_softmax and not unpaired:
            for tb in ("conf", "margin", "energy"):
                ctrl_decisions[f"D_arb_{tb}_h2"] = C.disagreement_arbiter(
                    static_wds, bg_wds, eval_weeks, tiebreak=tb, h=2)
            if cents is not None:
                # centroid arbiter needs bg embeddings; only some streams carry them
                if any(bg_wds[w].embeddings is not None for w in bg_wds):
                    ctrl_decisions["D_arb_centroid_h2"] = C.disagreement_arbiter(
                        static_wds, bg_wds, eval_weeks, source_centroids=cents,
                        tiebreak="centroid", h=2)
        elif has_softmax and unpaired:
            # aggregate raw-signal arbiter (uncalibrated): conf/margin/neg_energy
            for tb, sig in (("conf", "conf"), ("margin", "margin"),
                            ("energy", "neg_energy")):
                if bg_raw.get(sig) and static_raw.get(sig):
                    ctrl_decisions[f"D_arb_{tb}_h2"] = C.disagreement_arbiter_unpaired(
                        static_raw[sig], bg_raw[sig], eval_weeks, h=2)

        # ── score every controller ─────────────────────────────────────────
        results[mkey] = dict(
            _meta=dict(bg_label=bg_spec.label, has_softmax=bool(has_softmax),
                       bg_bbse_fallback_week=bg_fallback,
                       used_early_bg_baseline=used_early_bg_baseline,
                       unpaired=bool(unpaired),
                       unpaired_note=("MEDIC: own per-week subsample (~42.8k) != "
                                      "static (~43.7k); paired controllers (B,D) use "
                                      "UNPAIRED fallback, paired-claim mirror skipped."
                                      if unpaired else None),
                       n_eval_weeks=len(weeks_with_bg),
                       true_crossover=xover,
                       oracle_commit_flip_week=oc_week),
            _references=dict(
                oracle_envelope=env_sum, oracle_commit_flip=oc_sum,
                always_static=always_st_sum, always_bg=always_bg_sum),
            controllers={})

        for cname, dec in ctrl_decisions.items():
            served = SC.served_f1(f1s, dec, eval_weeks)
            summ = SC.summarize(served, eval_weeks)
            flip_w = _flip_week(dec, eval_weeks)
            flaps = _flap_count(dec, eval_weeks)
            rec = dict(
                area=summ["area"], fq_mean=summ["fq_mean"],
                flip_week=flip_w,
                flip_err_vs_crossover=(flip_w - xover) if (flip_w is not None and xover is not None) else None,
                flapping=flaps,
                regret_vs_envelope=_f(env_sum["area"] - summ["area"]),
                regret_vs_oracle_commit=_f(oc_sum["area"] - summ["area"]),
                regret_vs_always_bg=_f(always_bg_sum["area"] - summ["area"]),
                label_cost=ab_costs.get(cname, 0),
                stayed_static=(flip_w is None),
            )
            results[mkey]["controllers"][cname] = rec

        # trace
        with open(OUT / "traces" / f"{fam_key}__{bg_name}.json", "w") as fh:
            json.dump(dict(
                f1_static={int(w): _f(f1s[w][0]) for w in weeks_with_bg},
                f1_bg={int(w): _f(f1s[w][1]) for w in weeks_with_bg},
                decisions={c: {int(w): d[w] for w in eval_weeks if w in d}
                           for c, d in ctrl_decisions.items()}),
                fh, indent=1)
        print(f"  ok {bg_name}: xover={xover} oc_flip={oc_week} "
              f"n={len(weeks_with_bg)} softmax={has_softmax}")

    return results, mirror


def _decmap_from_flip(flip_week, eval_weeks):
    if flip_week is None:
        return {w: "static" for w in eval_weeks}
    return {w: ("bg" if w >= flip_week else "static") for w in eval_weeks}


def _flip_week(dec, eval_weeks):
    for w in eval_weeks:
        if dec.get(w) == "bg":
            return w
    return None


def _flap_count(dec, eval_weeks):
    seq = [dec.get(w) for w in eval_weeks if w in dec]
    return int(sum(1 for a, b in zip(seq, seq[1:]) if a != b))


def _f(x):
    if x is None:
        return None
    x = float(x)
    return None if (np.isnan(x) or np.isinf(x)) else round(x, 6)


def main():
    all_results, all_mirror = {}, {}
    for fam in ("w16", "w1"):
        r, m = run_family(fam)
        all_results.update(r)
        all_mirror.update(m)
    with open(OUT / "results_matrix.json", "w") as fh:
        json.dump(all_results, fh, indent=1)
    with open(OUT / "mirror_validation.json", "w") as fh:
        json.dump(all_mirror, fh, indent=1)
    print(f"\nwrote {OUT}/results_matrix.json + mirror_validation.json + traces/")


if __name__ == "__main__":
    main()
