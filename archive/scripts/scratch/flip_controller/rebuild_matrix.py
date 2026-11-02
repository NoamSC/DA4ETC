#!/usr/bin/env python
"""Rebuild results_matrix.json (compact schema) + mirror_validation.json for the
w16 flip-controller family, ADDING:
  * fixed DroidEvolver D-arbiter cells (softmax-less arbiter)
  * HYBRID commit-once controllers (promptness AND BBSE safety veto), with a
    small (h, margin) grid + a label-budgeted variant
  * full mirror_validation for every label-free signal

Compact matrix cell schema (matches the on-disk results_matrix.json):
  area, fq, flip_week, flip_err, flaps, regret_vs_oracle,
  gain_vs_always_bg, gain_vs_always_static
Meta: oracle_env_area, always_static_area, always_bg_area, true_crossover,
      fq_static, fq_bg  (+ our added: hybrid_recommended, droid_fix_note)

Leakage-safe: week w uses only <= w; source-week baselines use weeks < first eval.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import streams as S
import signals as SIG
import scoring as SC
import controllers as C

OUT = S.REPO / "results/critics_repro/flip"
(OUT / "traces").mkdir(parents=True, exist_ok=True)

# Output filenames are env-overridable so the repro driver can write
# results_matrix_repro.json WITHOUT clobbering the legacy results_matrix.json.
import os as _os
MATRIX_NAME = _os.environ.get("FLIP_MATRIX_NAME", "results_matrix.json")
MIRROR_NAME = _os.environ.get("FLIP_MIRROR_NAME", "mirror_validation.json")
TRACE_SUFFIX = _os.environ.get("FLIP_TRACE_SUFFIX", "")

FAM = "w16"
# short stream key (matrix/trace) <- full StreamSpec name
STREAM_KEYS = {
    "cotta": "w16_cotta", "dann": "w16_dann", "droidevolver": "w16_droidevolver",
    "eager_K1": "w16_eager_K1", "eager_K2": "w16_eager_K2",
    "eager_K3": "w16_eager_K3", "eager_K5": "w16_eager_K5",
    "medic_narrow": "w16_medic_narrow", "medic_wide": "w16_medic_wide",
    "splice30": "w16_splice30", "st": "w16_st", "tent": "w16_tent",
    "unialign": "w16_unialign",
}
# streams the task calls "true-crossover" (should be prompt) vs negative-transfer
TRUE_XOVER = {"medic_narrow", "medic_wide", "eager_K1", "eager_K2", "eager_K3",
              "eager_K5", "splice30", "dann"}
NEG_TRANSFER = {"cotta", "tent", "st", "droidevolver", "unialign"}

# hybrid grid
H_GRID = [1, 2, 3]
MARGIN_GRID = [0.25, 0.5, 1.0]
PROBE_K = 10  # label-budgeted confirmation


def _f(x):
    if x is None:
        return None
    x = float(x)
    return None if (np.isnan(x) or np.isinf(x)) else round(x, 6)


def load_stream(name, static_ref, weeks):
    spec = S.STREAMS[name]
    is_medic = name in S.MEDIC_STREAMS
    out = {}
    for w in weeks:
        try:
            wd = S.load_medic_week(name, w) if is_medic else S.load_week(spec, w, static_ref)
        except Exception as e:
            print(f"  ! {name} wk{w}: {e}")
            wd = None
        if wd is not None:
            out[w] = wd
    return out


def source_bbse_ref(name, static_ref):
    spec = S.STREAMS[name]
    if name in S.MEDIC_STREAMS:
        rel, prefix = S.MEDIC_STREAMS[name]
        z = S._medic_npz(rel)  # cached handle (avoids re-opening the >1GB npz)
        avail = sorted(int(k.rsplit("_", 1)[1]) for k in z.files
                       if k.startswith(f"{prefix}_true_"))
        if not avail:
            return None
        wd = S.load_medic_week(name, avail[0])
        if wd is None or wd.softmax is None:
            return None
        return SIG.build_bbse_ref(wd.true, wd.pred, wd.softmax)
    sw = spec.source_week
    fp = S.week_file(S.REPO / spec.directory, sw)
    if not fp.exists():
        avail = spec.available_weeks()
        if not avail:
            return None
        sw = avail[0]
    wd = S.load_week(spec, sw, static_ref)
    if wd is None or wd.softmax is None:
        return None
    return SIG.build_bbse_ref(wd.true, wd.pred, wd.softmax)


def build_source_centroids(static_spec, static_ref):
    sw = static_spec.source_week
    wd = S.load_week(static_spec, sw, static_ref)
    if wd is None or wd.embeddings is None:
        return None
    K = S.NUM_CLASSES
    cents = np.full((K, wd.embeddings.shape[1]), 1e6, np.float32)
    for c in range(K):
        m = wd.true == c
        if m.sum() > 0:
            cents[c] = wd.embeddings[m].mean(0)
    return cents


def flip_week(dec, eval_weeks):
    for w in eval_weeks:
        if dec.get(w) == "bg":
            return w
    return None


def flap_count(dec, eval_weeks):
    seq = [dec.get(w) for w in eval_weeks if w in dec]
    return int(sum(1 for a, b in zip(seq, seq[1:]) if a != b))


def score_cell(dec, f1s, eval_weeks, env_area, oc_area, abg_area, ast_area, xover):
    served = SC.served_f1(f1s, dec, eval_weeks)
    summ = SC.summarize(served, eval_weeks)
    fw = flip_week(dec, eval_weeks)
    return dict(
        area=_f(summ["area"]), fq=_f(summ["fq_mean"]),
        flip_week=fw,
        flip_err=(fw - xover) if (fw is not None and xover is not None) else None,
        flaps=flap_count(dec, eval_weeks),
        regret_vs_oracle=_f(env_area - summ["area"]),
        gain_vs_always_bg=_f(summ["area"] - abg_area),
        gain_vs_always_static=_f(summ["area"] - ast_area),
    )


def paired_probe_not_worse(static_wds, bg_wds, eval_weeks, K, seed=20260803):
    """Per-week label-budgeted confirmation: draw K paired flows, verdict = bg is
    NOT worse (bg wins >= static wins on the probe). UNPAIRED streams fall back to
    independent K/arm F1 compare. Returns {week: bool}. Leakage note: uses true
    labels only on the K PAID probe flows (that is the budget)."""
    out = {}
    unpaired = any(bn in S.MEDIC_STREAMS for bn in [])  # decided per-call below
    for w in eval_weeks:
        if w not in bg_wds or bg_wds[w] is None or w not in static_wds:
            out[w] = None
            continue
        swd, bwd = static_wds[w], bg_wds[w]
        rng = np.random.default_rng(seed + w)
        if len(swd.true) == len(bwd.true) and np.array_equal(swd.true, bwd.true):
            idx = rng.choice(len(swd.true), size=min(K, len(swd.true)), replace=False)
            st_ok = (swd.pred[idx] == swd.true[idx]).sum()
            bg_ok = (bwd.pred[idx] == bwd.true[idx]).sum()
            out[w] = bool(bg_ok >= st_ok)
        else:  # unpaired
            si = rng.choice(len(swd.true), size=min(K, len(swd.true)), replace=False)
            bi = rng.choice(len(bwd.true), size=min(K, len(bwd.true)), replace=False)
            st_acc = (swd.pred[si] == swd.true[si]).mean()
            bg_acc = (bwd.pred[bi] == bwd.true[bi]).mean()
            out[w] = bool(bg_acc >= st_acc)
    return out


def run():
    fam = S.FAMILIES[FAM]
    static_spec = S.STREAMS[fam["static"]]
    static_ref = S.StaticReference(static_spec)
    eval_weeks = fam["eval_weeks"]
    calib_weeks = [w for w in range(0, eval_weeks[0])]  # 0..16

    print(f"== {FAM}: static={static_spec.name} eval {eval_weeks[0]}-{eval_weeks[-1]}")
    static_wds = load_stream(fam["static"], static_ref, list(range(0, 53)))
    static_bbse = source_bbse_ref(fam["static"], static_ref)
    cents = build_source_centroids(static_spec, static_ref)

    # static raw signals + bbse residual + z-scored residual vs OWN source baseline
    static_raw = {sig: {} for sig in SIG.LABELFREE_SIGNALS}
    static_bbse_gap = {}
    for w, wd in static_wds.items():
        sv = SIG.week_signals(wd.softmax, wd.pred, static_bbse)
        for sig in SIG.LABELFREE_SIGNALS:
            if sig in sv:
                static_raw[sig][w] = sv[sig]
        if static_bbse is not None and wd.softmax is not None:
            static_bbse_gap[w] = SIG.bbse_gap(wd.softmax, wd.pred, static_bbse)
    # z-score static residual vs its own pre-eval calibration baseline (leakage-safe)
    static_resid_z, s_mu, s_sd = SIG.zscore_series(static_bbse_gap, calib_weeks)
    # static global healthy confidence threshold (median over calib weeks)
    st_conf_vals = []
    for w in calib_weeks:
        if w in static_wds and static_wds[w].softmax is not None:
            st_conf_vals.append(np.median(static_wds[w].softmax.max(1)))
    static_conf_thr = float(np.median(st_conf_vals)) if st_conf_vals else None

    results = {}
    mirror = {}
    hybrid_summary = {}  # (h,margin,variant) -> per-stream verdicts for picking best

    for skey, sname in STREAM_KEYS.items():
        spec = S.STREAMS[sname]
        unpaired = sname in S.UNPAIRED_STREAMS
        bg_wds = load_stream(sname, static_ref, eval_weeks)
        if not bg_wds:
            print(f"  -- {skey}: no weeks"); continue
        bg_bbse = source_bbse_ref(sname, static_ref)
        bg_avail = sorted(bg_wds.keys())
        bg_base_weeks = [w for w in calib_weeks if w in bg_wds] or bg_avail[:3]

        bg_raw = {sig: {} for sig in SIG.LABELFREE_SIGNALS}
        bg_bbse_gap = {}
        for w, wd in bg_wds.items():
            sv = SIG.week_signals(wd.softmax, wd.pred, bg_bbse)
            for sig in SIG.LABELFREE_SIGNALS:
                if sig in sv:
                    bg_raw[sig][w] = sv[sig]
            if bg_bbse is not None and wd.softmax is not None:
                bg_bbse_gap[w] = SIG.bbse_gap(wd.softmax, wd.pred, bg_bbse)
        has_softmax = spec.has_softmax and any(bg_raw["conf"])
        # NOTE: the hybrid safety veto standardizes bg_bbse_gap CAUSALLY inside
        # hybrid_commit (expanding weeks<=w, MIN_BG gate), so we no longer pre-bake
        # a full-series bg z-score here (that baseline was non-causal for late-start
        # streams whose first eval weeks fall inside the eval window).

        # ── hindsight ground truth ─────────────────────────────────────────
        f1s = SC.true_f1_series(static_wds, bg_wds)
        weeks_with_bg = [w for w in eval_weeks if f1s.get(w, (None, None))[1] is not None]
        env = SC.envelope(f1s, eval_weeks); env_area = SC.summarize(env, eval_weeks)["area"]
        oc_week, oc_series = SC.oracle_commit_flip(f1s, eval_weeks)
        oc_area = SC.summarize(oc_series, eval_weeks)["area"]
        abg = SC.served_f1(f1s, {w: "bg" for w in eval_weeks}, eval_weeks)
        abg_s = SC.summarize(abg, eval_weeks); abg_area = abg_s["area"]
        ast = SC.served_f1(f1s, {w: "static" for w in eval_weeks}, eval_weeks)
        ast_s = SC.summarize(ast, eval_weeks); ast_area = ast_s["area"]
        xover = SC.true_crossover_week(f1s, eval_weeks)

        # ── calibrated signals (leakage-safe) ─────────────────────────────
        cal_static, cal_bg = {}, {}
        for sig in SIG.LABELFREE_SIGNALS:
            cs, _, _ = (SIG.zscore_series(static_raw[sig], calib_weeks)
                        if static_raw[sig] else ({}, 0, 1))
            cb, _, _ = (SIG.zscore_series(bg_raw[sig], bg_base_weeks)
                        if bg_raw[sig] else ({}, 0, 1))
            cal_static[sig], cal_bg[sig] = cs, cb

        # ── controllers dict ──────────────────────────────────────────────
        cd = {}
        cd["always_static"] = {w: "static" for w in eval_weeks}
        cd["always_bg"] = {w: "bg" for w in eval_weeks}
        cd["oracle_commit_flip"] = ({w: "static" for w in eval_weeks} if oc_week is None
                                    else {w: ("bg" if w >= oc_week else "static") for w in eval_weeks})
        for fw in [eval_weeks[0], eval_weeks[len(eval_weeks)//2], eval_weeks[-1]]:
            cd[f"fixed_w{fw}"] = {w: ("bg" if w >= fw else "static") for w in eval_weeks}

        # (A) proxy compare
        if has_softmax:
            for sig in SIG.LABELFREE_SIGNALS:
                if not (cal_bg[sig] and cal_static[sig]):
                    continue
                for h in (1, 2, 3):
                    cd[f"A_proxy_{sig}_h{h}"] = C.proxy_compare(
                        cal_static[sig], cal_bg[sig], eval_weeks, h=h, commit=True)
                cd[f"A_proxy_{sig}_h2_nocommit"] = C.proxy_compare(
                    cal_static[sig], cal_bg[sig], eval_weeks, h=2, commit=False)

        # (B) ab_budget
        for K in (5, 10, 25, 50, 100):
            for test in ("sprt", "cusum"):
                if unpaired:
                    dec, _ = C.ab_budget_unpaired(static_wds, bg_wds, eval_weeks, K=K, test=test)
                else:
                    dec, _ = C.ab_budget(static_wds, bg_wds, eval_weeks, K=K, test=test)
                cd[f"B_ab_{test}_K{K}"] = dec

        # (C) changepoint on static bbse
        if static_bbse_gap:
            for lam in (3.0, 5.0, 8.0):
                cd[f"C_changepoint_lam{lam}"] = C.changepoint_static(
                    static_bbse_gap, eval_weeks, calib_weeks, lam_mult=lam)

        # (D) disagreement arbiter -- paired / unpaired / NOSOFTMAX (droidevolver fix)
        droid_fix_note = None
        if has_softmax and not unpaired:
            for tb in ("conf", "margin", "energy"):
                cd[f"D_arb_{tb}_h2"] = C.disagreement_arbiter(
                    static_wds, bg_wds, eval_weeks, tiebreak=tb, h=2)
            if cents is not None and any(bg_wds[w].embeddings is not None for w in bg_wds):
                cd["D_arb_centroid_h2"] = C.disagreement_arbiter(
                    static_wds, bg_wds, eval_weeks, source_centroids=cents,
                    tiebreak="centroid", h=2)
        elif has_softmax and unpaired:
            for tb, sig in (("conf", "conf"), ("margin", "margin"), ("energy", "neg_energy")):
                if bg_raw.get(sig) and static_raw.get(sig):
                    cd[f"D_arb_{tb}_h2"] = C.disagreement_arbiter_unpaired(
                        static_raw[sig], bg_raw[sig], eval_weeks, h=2)
        else:
            # NO bg softmax (droidevolver): softmax-less arbiter on static conf over
            # the disagreement set. Emit the same D_arb_* cell names so downstream
            # (summarize/report) finds droidevolver D cells.
            for tb in ("conf", "margin", "energy"):
                cd[f"D_arb_{tb}_h2"] = C.disagreement_arbiter_nosoftmax(
                    static_wds, bg_wds, eval_weeks,
                    static_conf_thr=static_conf_thr, h=2)
            droid_fix_note = ("no bg softmax/embeddings -> softmax-less arbiter: on "
                              "static/bg disagreements, favor bg iff static is "
                              "unconfident (max-softmax < calib median); degenerate "
                              "empty-disagreement weeks stay static.")

        # ── promptness proxy for HYBRID ────────────────────────────────────
        # Per-week bg-favored verdict (label-free). Prefer the disagreement arbiter
        # margin-tiebreak verdict; for softmax-less streams use the nosoftmax
        # arbiter; for unpaired use aggregate margin vote.
        prompt = {}
        for w in eval_weeks:
            v = np.nan
            if w in bg_wds and bg_wds[w] is not None and w in static_wds:
                swd, bwd = static_wds[w], bg_wds[w]
                if has_softmax and not unpaired and swd.softmax is not None and bwd.softmax is not None:
                    dis = swd.pred != bwd.pred
                    if dis.sum() > 0:
                        ss = C._claim_score(swd.softmax[dis], "margin")
                        bb = C._claim_score(bwd.softmax[dis], "margin")
                        v = float((bb > ss).mean())
                elif has_softmax and unpaired:
                    # aggregate margin vote (uncalibrated raw)
                    if w in bg_raw["margin"] and w in static_raw["margin"]:
                        v = 1.0 if bg_raw["margin"][w] > static_raw["margin"][w] else 0.0
                elif swd.softmax is not None:  # droidevolver
                    dis = swd.pred != bwd.pred
                    if dis.sum() > 0:
                        sconf = swd.softmax[dis].max(1)
                        thr = static_conf_thr if static_conf_thr is not None \
                            else float(np.median(swd.softmax.max(1)))
                        v = float((sconf < thr).mean())
            prompt[w] = bool(np.isfinite(v) and v > 0.5)

        # label-budgeted probe (K=10/wk) for the budgeted hybrid variant
        probe = paired_probe_not_worse(static_wds, bg_wds, eval_weeks, PROBE_K)

        # ── HYBRID controllers: grid over (h, margin), label-free + budgeted ──
        for h in H_GRID:
            for m in MARGIN_GRID:
                cd[f"H_hybrid_h{h}_m{m}"] = C.hybrid_commit(
                    prompt, static_resid_z, bg_bbse_gap, eval_weeks,
                    h=h, margin=m, commit=True, probe_confirm=None)
                cd[f"H_hybrid_budget_h{h}_m{m}"] = C.hybrid_commit(
                    prompt, static_resid_z, bg_bbse_gap, eval_weeks,
                    h=h, margin=m, commit=True, probe_confirm=probe)

        # ── score all cells ────────────────────────────────────────────────
        cells = {}
        for cname, dec in cd.items():
            cells[cname] = score_cell(dec, f1s, eval_weeks, env_area, oc_area,
                                      abg_area, ast_area, xover)

        results[skey] = dict(
            _meta=dict(
                oracle_env_area=_f(env_area), always_static_area=_f(ast_area),
                always_bg_area=_f(abg_area), true_crossover=xover,
                fq_static=_f(ast_s["fq_mean"]), fq_bg=_f(abg_s["fq_mean"]),
                oracle_commit_flip_week=oc_week,
                has_softmax=bool(has_softmax), unpaired=bool(unpaired),
                droid_fix_note=droid_fix_note,
            ),
            controllers=cells,
        )

        # collect hybrid verdicts for picking best config
        for h in H_GRID:
            for m in MARGIN_GRID:
                for variant in ("H_hybrid", "H_hybrid_budget"):
                    cn = f"{variant}_h{h}_m{m}"
                    cell = cells[cn]
                    key = (variant, h, m)
                    hybrid_summary.setdefault(key, {})[skey] = dict(
                        flip_week=cell["flip_week"], regret=cell["regret_vs_oracle"],
                        gain_bg=cell["gain_vs_always_bg"], xover=xover,
                        flip_err=cell["flip_err"])

        # ── mirror validation ──────────────────────────────────────────────
        mirror[skey] = {}
        true_gap = np.array([f1s[w][1] - f1s[w][0] for w in weeks_with_bg])
        # (a) softmax label-free signals (calibrated gap)
        for sig in SIG.LABELFREE_SIGNALS:
            if not (bg_raw[sig] and static_raw[sig]):
                continue
            sig_gap = np.array([cal_bg[sig].get(w, np.nan) - cal_static[sig].get(w, np.nan)
                                for w in weeks_with_bg])
            ok = np.isfinite(sig_gap) & np.isfinite(true_gap)
            if ok.sum() < 4:
                continue
            rho, p = spearmanr(sig_gap[ok], true_gap[ok])
            sign_agree = float(np.mean(np.sign(sig_gap[ok]) == np.sign(true_gap[ok])))
            sig_cross = next((w for w in weeks_with_bg
                              if np.isfinite(cal_bg[sig].get(w, np.nan) - cal_static[sig].get(w, np.nan))
                              and (cal_bg[sig][w] - cal_static[sig][w]) > 0), None)
            lead = (xover - sig_cross) if (xover is not None and sig_cross is not None) else None
            mirror[skey][sig] = dict(spearman=_f(rho), spearman_p=_f(p),
                                     sign_agree=_f(sign_agree),
                                     signal_crossover=sig_cross,
                                     true_crossover=xover, lead=lead)
        # (b) disagreement-rate signal (relational, label-free), oriented bg-better
        # = fraction of disagreements where bg claims stronger (margin). For softmax
        # -less bg use static-unconfident fraction. For unpaired use aggregate.
        dr_gap = []
        for w in weeks_with_bg:
            val = np.nan
            swd, bwd = static_wds.get(w), bg_wds.get(w)
            if swd is not None and bwd is not None:
                if has_softmax and not unpaired and swd.softmax is not None and bwd.softmax is not None:
                    dis = swd.pred != bwd.pred
                    if dis.sum() > 0:
                        ss = C._claim_score(swd.softmax[dis], "margin")
                        bb = C._claim_score(bwd.softmax[dis], "margin")
                        val = float((bb > ss).mean()) - 0.5
                elif swd.softmax is not None and not unpaired:  # droidevolver
                    dis = swd.pred != bwd.pred
                    if dis.sum() > 0:
                        thr = static_conf_thr or float(np.median(swd.softmax.max(1)))
                        val = float((swd.softmax[dis].max(1) < thr).mean()) - 0.5
            dr_gap.append(val)
        dr_gap = np.array(dr_gap, float)
        ok = np.isfinite(dr_gap) & np.isfinite(true_gap)
        if ok.sum() >= 4:
            rho, p = spearmanr(dr_gap[ok], true_gap[ok])
            sig_cross = next((w for w, g in zip(weeks_with_bg, dr_gap)
                              if np.isfinite(g) and g > 0), None)
            lead = (xover - sig_cross) if (xover is not None and sig_cross is not None) else None
            mirror[skey]["disagreement_rate"] = dict(
                spearman=_f(rho), spearman_p=_f(p),
                sign_agree=_f(np.mean(np.sign(dr_gap[ok]) == np.sign(true_gap[ok]))),
                signal_crossover=sig_cross, true_crossover=xover, lead=lead)

        # ── trace ──────────────────────────────────────────────────────────
        with open(OUT / "traces" / f"{FAM}__{sname}{TRACE_SUFFIX}.json", "w") as fh:
            json.dump(dict(
                f1_static={int(w): _f(f1s[w][0]) for w in weeks_with_bg},
                f1_bg={int(w): _f(f1s[w][1]) for w in weeks_with_bg},
                decisions={c: {int(w): d[w] for w in eval_weeks if w in d}
                           for c, d in cd.items()}),
                fh, indent=1)
        print(f"  ok {skey}: xover={xover} oc_flip={oc_week} softmax={has_softmax} "
              f"unpaired={unpaired} nctrl={len(cells)}")

    # ── pick RECOMMENDED hybrid config ─────────────────────────────────────
    def config_score(per_stream):
        """Reward: promptness on TRUE_XOVER (low regret) + safety on NEG_TRANSFER
        (stay static => high gain_vs_always_bg, ~0 regret). Penalize flipping into
        neg-transfer. Score = mean regret on xover streams + safety violations*BIG."""
        reg_xover, safety_viol, gain_neg = [], 0, []
        for skey, v in per_stream.items():
            if skey in TRUE_XOVER:
                reg_xover.append(v["regret"] if v["regret"] is not None else 1.0)
            if skey in NEG_TRANSFER:
                if v["flip_week"] is not None:
                    safety_viol += 1
                gain_neg.append(v["gain_bg"] if v["gain_bg"] is not None else 0.0)
        mean_reg = float(np.mean(reg_xover)) if reg_xover else 1.0
        # primary: no safety violations; secondary: low xover regret; tertiary: high neg gain
        return (safety_viol, mean_reg, -float(np.mean(gain_neg)) if gain_neg else 0.0)

    ranked = sorted(hybrid_summary.items(), key=lambda kv: config_score(kv[1]))
    best_key = ranked[0][0]
    best_variant, best_h, best_m = best_key
    print(f"\nRECOMMENDED hybrid: {best_variant} h={best_h} margin={best_m} "
          f"score(viol,reg,neg)={config_score(hybrid_summary[best_key])}")
    # also report best label-free (non-budget) config for reference
    ranked_free = sorted([(k, v) for k, v in hybrid_summary.items() if k[0] == "H_hybrid"],
                         key=lambda kv: config_score(kv[1]))
    best_free = ranked_free[0][0]
    print(f"RECOMMENDED label-free hybrid: {best_free} "
          f"score={config_score(hybrid_summary[best_free])}")

    # tag recommended in matrix meta (global)
    rec_cell = f"{best_variant}_h{best_h}_m{best_m}"
    rec_free_cell = f"{best_free[0]}_h{best_free[1]}_m{best_free[2]}"
    for skey in results:
        results[skey]["_meta"]["hybrid_recommended"] = rec_cell
        results[skey]["_meta"]["hybrid_recommended_labelfree"] = rec_free_cell

    with open(OUT / MATRIX_NAME, "w") as fh:
        json.dump(results, fh, indent=1)
    with open(OUT / MIRROR_NAME, "w") as fh:
        json.dump(mirror, fh, indent=1)
    print(f"\nwrote {OUT}/{MATRIX_NAME} + {MIRROR_NAME} + traces/")

    # ── final hybrid table for the recommended config ──────────────────────
    print("\n=== RECOMMENDED HYBRID per-stream ===")
    print(f"{'stream':14s} {'xover':>6s} {'flipwk':>6s} {'flip_err':>8s} "
          f"{'regret':>8s} {'gain_bg':>8s}")
    for skey in STREAM_KEYS:
        if skey not in results:
            continue
        c = results[skey]["controllers"][rec_cell]
        print(f"{skey:14s} {str(results[skey]['_meta']['true_crossover']):>6s} "
              f"{str(c['flip_week']):>6s} {str(c['flip_err']):>8s} "
              f"{str(c['regret_vs_oracle']):>8s} {str(c['gain_vs_always_bg']):>8s}")
    return best_key, best_free


if __name__ == "__main__":
    run()
