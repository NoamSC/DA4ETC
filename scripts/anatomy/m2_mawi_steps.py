"""m2_mawi_steps: label-free steps-vs-ramps test on MAWI samplepoint-F, operator-level traffic groups.

Purpose : do per-flow traffic features of day-invariant operator groups change in steps or ramps?
          One 14:00 JST trace per week (Wednesdays 2 Oct 2024 - 25 Jun 2025, 39 weeks, first 2 GiB =
          first ~4 min each). Crypto-PAn keys change per trace, so groups use only traits that mean
          the same every day: QUIC server CID length (8 / 20 / other) x IP version, TCP/443 x IP
          version. Features per flow: server handshake flight, server bytes in the first 10 packets,
          client packets before the first server reply, first client packet size, largest server
          packet, handshake class (QUIC: full / token / 0-RTT), signed first-10 packet sizes.
          Per (group, feature): weekly histogram distance (TVD; robustness W1) to a pooled reference
          (weeks 1-3; robustness weeks 1-5; reference weeks scored leave-one-out), debiased by the
          flow-resampling null median (noise floor at the week's n); fits use the non-reference weeks.
          A series changes materially if the shuffled-week null (1000 perms, stat = BIC_const -
          min(BIC_step, BIC_ramp)) gives p < 0.01 AND the fitted step or ramp size >= gate, gate =
          max(3 x robust week-to-week SD, 99th-pct spread of the iid-flow null). Paper rule on changed
          series: step (piecewise constant, k=3) if it beats the OLS ramp (k=2) by BIC and the step
          size >= gate, else ramp. Validation: synthetic step/ramp injection, shuffled
          null, prefix vs rest of 3 full traces, alternative metric / reference, holiday week.
Inputs  : /home/anatbr/dataset/mawi/samplepoint-F/flows/<day>[_full]_{udp,tcp}.parquet (m1_mawi_flows)
Outputs : results/anatomy/mawi/m2_mawi_steps.{json,md}; figs/anatomy/mawi/fig_m2_{counts,series,
          injection,prefix_full}.png
Run     : python scripts/anatomy/m2_mawi_steps.py
"""
import datetime as dt
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import fit_step, fit_lin, bic  # noqa: E402  (canonical paper fits)

FLOWS = "/home/anatbr/dataset/mawi/samplepoint-F/flows"
OUT = "results/anatomy/mawi/m2_mawi_steps"
FIG = "figs/anatomy/mawi/fig_m2_{}.png"
WEEKS = [(dt.date(2024, 10, 2) + dt.timedelta(7 * i)).strftime("%Y%m%d") for i in range(39)]
FULL = ["20241113", "20250219", "20250521"]
HOLIDAYS = ["20250101"]          # New Year's Day (Wed); year-end closures
REF, REF_ALT = [0, 1, 2], [0, 1, 2, 3, 4]
CAP = 20000                      # flows per (group, week), uniform subsample
S_NULL, N_PERM, ALPHA, MIN_N = 200, 1000, 0.01, 100
RNG = np.random.default_rng(7)
PRE_EVENT = "weeks before the main step event"  # analysis variant, not a robustness check

# feature -> (column, binning) ; binning returns int bins (-1 = not applicable)
def _b(v, lo, w, nb):
    return np.clip((np.asarray(v, float) - lo) // w, 0, nb - 1).astype(int)


QF = {"hs_flight": (lambda d: np.where(d.hs_complete, _b(d.fl1, 0, 100, 151), -1), 151, 100, 0),
      "win10": (lambda d: _b(d.flight, 0, 100, 151), 151, 100, 0),
      "c_init": (lambda d: _b(d.c_before, 0, 1, 5), 5, 1, 0),
      "c_first_len": (lambda d: _b(d.c_first_len, 1190, 10, 33), 33, 10, 1190),
      "s_max_len": (lambda d: _b(d.s_max_len, 1190, 10, 33), 33, 10, 1190),
      "hs_class": (lambda d: np.where(d.zero_rtt, 2, np.where(d.c_tok > 0, 1, 0)), 3, 1, 0),
      "pk10": (lambda d: np.where(d[[f"p{k}" for k in range(10)]].values != 0,
                                  _b(d[[f"p{k}" for k in range(10)]].values, -1500, 50, 60), -1), 60, 50, -1500)}
TF = {"hs_flight": (lambda d: np.where(d.hs_complete, _b(d.fl1, 0, 100, 151), -1), 151, 100, 0),
      "win10": (lambda d: _b(d.flight, 0, 200, 151), 151, 200, 0),
      "c_init": (lambda d: _b(d.c_before, 0, 1, 4), 4, 1, 0),
      "c_first_len": (lambda d: _b(d.c_first_len, 0, 100, 31), 31, 100, 0),
      "s_max_len": (lambda d: _b(d.s_max_len, 0, 500, 41), 41, 500, 0),
      "pk10": (lambda d: np.where(d[[f"p{k}" for k in range(10)]].values != 0,
                                  _b(d[[f"p{k}" for k in range(10)]].values, -3000, 100, 60), -1), 60, 100, -3000)}
INJ_DELTA = {"hs_flight": 1200, "win10": 1200, "c_init": 1}  # injected per-flow shift


def groups_from(u, t):
    """Per-group feature bins (QUIC v1 flows with a server Initial reply; TCP flows with server data)."""
    u = u[(u.n_s2c > 0) & (u.c_ver == 1) & (u.s_typ == 0)]
    t = t[t.synack & (t.n_s2c > 0)]
    cid = np.where(u.s_scil == 8, "CID8", np.where(u.s_scil == 20, "CID20", "CIDoth"))
    out, raw = {}, {}
    for name, d, spec in [(f"QUIC {c} v{v}", u[(cid == c) & (u.ipver == v)], QF) for c in ("CID8", "CID20", "CIDoth") for v in (4, 6)] + \
                         [(f"TCP v{v}", t[t.ipver == v], TF) for v in (4, 6)]:
        n_all = len(d)
        if len(d) > CAP:
            d = d.iloc[np.sort(RNG.choice(len(d), CAP, replace=False))]
        out[name] = {"n": n_all, "f": {f: fn(d) for f, (fn, *_r) in spec.items()}}
        raw[name] = {"hs_flight": np.where(d.hs_complete, d.fl1, np.nan), "win10": d.flight.values.astype(float),
                     "c_init": d.c_before.values.astype(float)}
    return out, raw


def read(day):
    return pd.read_parquet(f"{FLOWS}/{day}_udp.parquet"), pd.read_parquet(f"{FLOWS}/{day}_tcp.parquet")


def hist(a, nb):
    a = a[a >= 0]
    return np.bincount(a, minlength=nb).astype(float)


def dist(h, r, metric):
    p, q = h / np.maximum(h.sum(-1, keepdims=True), 1), r / np.maximum(r.sum(-1, keepdims=True), 1)
    if metric == "tvd":
        return 0.5 * np.abs(p - q).sum(-1)
    return np.abs(np.cumsum(p, -1) - np.cumsum(q, -1)).sum(-1)  # W1 in bin units


def series(H, ref, metric):
    """H: (..., T, nb) weekly histograms -> distance of each week to the pooled reference (LOO)."""
    R = H[..., ref, :].sum(-2)
    d = dist(H, R[..., None, :], metric)
    for r in ref:
        d[..., r] = dist(H[..., r, :], R - H[..., r, :], metric)
    return d


def vfits(Y):
    """Vectorised twin of the canonical fit_step / fit_lin (same SSEs) for many series at once."""
    Y = np.atleast_2d(Y)
    m, n = Y.shape
    S1, S2 = np.cumsum(Y, 1), np.cumsum(Y ** 2, 1)
    i = np.arange(2, n - 2)
    l1, l2 = S1[:, i - 1], S2[:, i - 1]
    sse = (l2 - l1 ** 2 / i) + ((S2[:, -1:] - l2) - (S1[:, -1:] - l1) ** 2 / (n - i))
    j = sse.argmin(1)
    r = np.arange(m)
    pre, post = l1[r, j] / i[j], (S1[:, -1] - l1[r, j]) / (n - i[j])
    xc = np.arange(n) - (n - 1) / 2
    yc = Y - Y.mean(1, keepdims=True)
    sse_c = (yc ** 2).sum(1)
    sse_l = sse_c - (yc @ xc) ** 2 / (xc @ xc)
    slope = (yc @ xc) / (xc @ xc)
    b = lambda s, k: n * np.log(np.maximum(s, 1e-12) / n) + k * np.log(n)  # noqa: E731
    return {"sse_step": sse[r, j], "step_idx": i[j], "pre": pre, "post": post, "sse_lin": sse_l,
            "bic_step": b(sse[r, j], 3), "bic_lin": b(sse_l, 2), "bic_const": b(sse_c, 1), "slope": slope}


def null_sims(H, n_t, metric, refs, S=S_NULL):
    """Flow-resampling null: every week drawn from the pooled distribution with its own n."""
    p = H.sum(0) / H.sum()
    Hs = np.stack([RNG.multinomial(int(n), p, size=S) for n in n_t], 1)  # (S, T, nb)
    return {k: series(Hs, ref, metric) for k, ref in refs.items()}


def classify(d, null, ref):
    """Paper rule on one distance series, fitted on the non-reference weeks. null: (S, T) iid-flow
    resampling null of the same series: its median debiases the noise floor at each week's n and its
    spread sets the sampling floor of the gate. Real weeks vary more than iid flows (overdispersion),
    so significance comes from the shuffled-week null and the gate = max(3 x robust week-to-week SD,
    flow-null 99th-pct spread)."""
    med = np.median(null, 0)
    fit = np.array([i for i in range(len(d)) if i not in ref])
    y = (d - med)[fit]
    o = vfits(y)
    fp = vfits(np.stack([RNG.permutation(y) for _ in range(N_PERM)]))
    stat = lambda q: q["bic_const"] - np.minimum(q["bic_step"], q["bic_lin"])  # noqa: E731
    p = float((1 + (stat(fp) >= stat(o)[0]).sum()) / (1 + N_PERM))
    n = len(y)
    step, span = float(o["post"][0] - o["pre"][0]), float(o["slope"][0] * (n - 1))
    sd_week = float(1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2))
    gate = max(3 * sd_week, float(np.median(np.percentile(null, 99, 0) - med)))
    material = p < ALPHA and max(abs(step), abs(span)) >= gate
    is_step = bool(o["bic_step"][0] < o["bic_lin"][0] and abs(step) >= gate)
    call = "none" if not material else "step" if is_step else "ramp"
    return {"call": call, "p_shuffle": p, "gate": gate, "sd_week": sd_week, "step_idx": int(fit[o["step_idx"][0]]),
            "step_size": step, "ramp_span": span, "bic_step": float(o["bic_step"][0]), "bic_lin": float(o["bic_lin"][0]),
            "overdispersion": float(np.median(d) / max(np.median(med), 1e-12)), "y": d - med, "y_fit": y}


def check_canonical(y):
    """Assert the vectorised fits equal the paper's fit_step / fit_lin / bic on this series."""
    x = np.arange(len(y), dtype=float)
    sse_s, wk, pre, post = fit_step(x, y)
    sse_l = fit_lin(x, y)
    v = vfits(y)
    assert abs(sse_s - v["sse_step"][0]) < 1e-9 and int(wk) == v["step_idx"][0] and abs(sse_l - v["sse_lin"][0]) < 1e-9
    assert abs(bic(sse_s, len(y), 3) - v["bic_step"][0]) < 1e-9 and abs(bic(sse_l, len(y), 2) - v["bic_lin"][0]) < 1e-9


def mode_val(h, spec):
    _, _, w, lo = spec
    return float(lo + w * int(np.argmax(h)))


def run_series(W, groups, feats_of, metric="tvd", ref=REF, drop=()):
    keep = [i for i in range(len(WEEKS)) if WEEKS[i] not in drop]
    res = {}
    for g in groups:
        for f, spec in feats_of(g).items():
            H = np.stack([hist(W[WEEKS[i]][g]["f"][f], spec[1]) for i in keep])
            n_t = H.sum(1)
            if np.median(n_t) < MIN_N:
                continue
            d = series(H, ref, metric)
            r = classify(d, null_sims(H, n_t, metric, {"r": ref})["r"], ref)
            r["wk_dist"] = float(np.median(dist(H[1:], H[:-1], metric)))  # typical week-to-week distance
            check_canonical(r["y_fit"])
            late = list(range(r["step_idx"], len(keep))) if r["call"] == "step" else list(range(len(keep) - 6, len(keep)))
            r.update(group=g, feature=f, n_median=float(np.median([len(W[WEEKS[i]][g]["f"][f]) for i in keep])), d=d,
                     mode_ref=mode_val(H[ref].sum(0), spec), mode_late=mode_val(H[late].sum(0), spec),
                     change_week=WEEKS[keep[r["step_idx"]]] if r["call"] == "step" else None)
            res[(g, f)] = r
    return res


def injection(W, bases, reps=100, sizes=(0.05, 0.1, 0.2, 0.3, 0.5)):
    """Inject known steps / ramps into week-shuffled real samples (equal n per week) of series the
    primary run calls unchanged, and re-classify. size = fraction of flows shifted by INJ_DELTA."""
    out = []
    for g, f in bases:
        spec = (QF if g.startswith("QUIC") else TF)[f]
        vals = [W["raw"][w][g][f] for w in WEEKS]
        vals = [v[np.isfinite(v)] for v in vals]
        n_eq = int(min(len(v) for v in vals))
        binf = lambda v: _b(v, spec[3], spec[2], spec[1]) if f != "c_init" else _b(v, 0, 1, spec[1])  # noqa: E731
        H0 = np.stack([hist(binf(RNG.choice(v, n_eq, replace=False)), spec[1]) for v in vals])
        null = null_sims(H0, np.full(len(WEEKS), n_eq), "tvd", {"r": REF})["r"]
        for kind in ("none", "step", "ramp39", "ramp20"):
            for size in ((0.0,) if kind == "none" else sizes):
                calls, ps, gates = [], [], []
                for _ in range(reps):
                    order = RNG.permutation(len(WEEKS))
                    w0 = int(RNG.integers(6, 33)) if kind == "step" else int(RNG.integers(6, 19))
                    H = []
                    for t, i in enumerate(order):
                        v = RNG.choice(vals[i], n_eq, replace=False).astype(float)
                        phi = {"none": 0.0, "step": size * (t >= w0), "ramp39": size * t / (len(WEEKS) - 1),
                               "ramp20": size * np.clip((t - w0) / 20, 0, 1)}[kind]
                        m = RNG.random(n_eq) < phi
                        v[m] += INJ_DELTA[f]
                        H.append(hist(binf(v), spec[1]))
                    c_ = classify(series(np.stack(H), REF, "tvd"), null, REF)
                    calls.append(c_["call"])
                    ps.append(c_["p_shuffle"])
                    gates.append(c_["gate"])
                c = pd.Series(calls).value_counts(normalize=True)
                v = np.concatenate(vals).astype(float)
                vs = v + INJ_DELTA[f] * (RNG.random(len(v)) < size)
                eff = float(dist(hist(binf(vs), spec[1]), hist(binf(v), spec[1]), "tvd"))  # TVD at full size
                clear = eff >= 2 * np.array(gates)  # replicates whose injected change is >= 2 x their own gate
                cc = pd.Series(np.array(calls)[clear]).value_counts()
                out.append({"group": g, "feature": f, "kind": kind, "size": size, "n_eq": n_eq, "tvd_full_size": eff,
                            "gate_median": float(np.median(gates)), "p_below_alpha": float(np.mean(np.array(ps) < ALPHA)),
                            "n_rep": reps, "n_clear": int(clear.sum()), **{f"{k}_clear": int(cc.get(k, 0)) for k in ("step", "ramp", "none")},
                            **{k: float(c.get(k, 0.0)) for k in ("step", "ramp", "none")}})
    return out


def prefix_vs_full(W, groups, feats_of):
    """Prefix (first 2 GiB) vs the rest of the same full trace (flows starting after the prefix ends):
    group shares and per-feature TVD against the two-sample resampling null 99th pct."""
    out = []
    for day in FULL:
        tcut = max(float(x.ts.max()) for x in read(day))
        u, t = read(f"{day}_full")
        rest, _ = groups_from(u[u.ts > tcut + 1], t[t.ts > tcut + 1])
        pre = W[day]
        tot_p, tot_r = sum(pre[g]["n"] for g in groups), sum(rest[g]["n"] for g in groups)
        for g in groups:
            rec = {"day": day, "group": g, "share_prefix": pre[g]["n"] / tot_p, "share_rest": rest[g]["n"] / tot_r, "feat": {}}
            for f, spec in feats_of(g).items():
                hp, hr = hist(pre[g]["f"][f], spec[1]), hist(rest[g]["f"][f], spec[1])
                if hp.sum() < 50 or hr.sum() < 50:
                    continue
                pool = (hp + hr) / (hp + hr).sum()
                sp = RNG.multinomial(int(hp.sum()), pool, size=S_NULL)
                sr = RNG.multinomial(int(hr.sum()), pool, size=S_NULL)
                rec["feat"][f] = {"tvd": float(dist(hp, hr, "tvd")), "null99": float(np.percentile(dist(sp, sr, "tvd"), 99))}
            out.append(rec)
    return out


def main():
    W = {"raw": {}}
    for w in WEEKS:
        W[w], W["raw"][w] = groups_from(*read(w))
        print("loaded", w, flush=True)
    groups = list(W[WEEKS[0]].keys())
    feats_of = lambda g: QF if g.startswith("QUIC") else TF  # noqa: E731
    counts = {g: [W[w][g]["n"] for w in WEEKS] for g in groups}
    prim = run_series(W, groups, feats_of)
    print("primary done", flush=True)
    variants = {"W1 metric": run_series(W, groups, feats_of, metric="w1"),
                "reference weeks 1-5": run_series(W, groups, feats_of, ref=REF_ALT),
                "holiday week dropped": run_series(W, groups, feats_of, drop=HOLIDAYS)}
    # largest step event (most series) cut off: what do the series do before it?
    ev = pd.Series([r["change_week"] for r in prim.values() if r["call"] == "step"]).mode()
    if len(ev):
        variants[PRE_EVENT] = run_series(W, groups, feats_of, drop=[w for w in WEEKS if w >= ev.iat[0]])
    print("variants done", flush=True)
    cand = sorted((r for r in prim.values() if r["call"] == "none" and r["feature"] in INJ_DELTA), key=lambda r: -r["n_median"])
    bases = [(r["group"], r["feature"]) for proto in ("QUIC", "TCP") for r in [c for c in cand if c["group"].startswith(proto)][:2]]
    inj = injection(W, bases)
    print("injection done", flush=True)
    pf = prefix_vs_full(W, groups, feats_of)
    # full-trace sample swapped in for the 3 weeks: do the calls survive?
    Wf = dict(W)
    for day in FULL:
        Wf[day], _ = groups_from(*read(f"{day}_full"))
    swap = run_series(Wf, groups, feats_of)
    h = WEEKS.index(HOLIDAYS[0])
    hol = {"flows_total": {w: int(sum(W[w][g]["n"] for g in groups)) for w in WEEKS},
           "series_holiday_top3_week": int(sum(h in np.argsort(-r["y"])[:3] for r in prim.values())),
           "series_holiday_is_max_week": int(sum(int(np.argmax(r["y"])) == h for r in prim.values()))}
    write(prim, variants, inj, pf, swap, hol, counts, groups)


def agree(a, b):
    return float(np.mean([a[k]["call"] == b[k]["call"] for k in a if k in b]))


def write(prim, variants, inj, pf, swap, hol, counts, groups):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in prim.values()]
    inj_df = pd.DataFrame(inj)
    pf_rows = [(x["day"], x["group"], f, v["tvd"], v["null99"], prim[(x["group"], f)]["wk_dist"])
               for x in pf for f, v in x["feat"].items() if (x["group"], f) in prim]
    events = {}
    for r in prim.values():
        if r["call"] == "step":
            events.setdefault(r["change_week"], []).append(f"{r['group']}/{r['feature']}")
    ev_counts = {}
    for w in events:
        i = WEEKS.index(w)
        ev_counts[w] = {g: float(np.median(counts[g][i:i + 4]) / max(np.median(counts[g][max(i - 4, 0):i]), 1))
                        for g in sorted({e.split("/")[0] for e in events[w]})}
    big = inj_df[inj_df.kind != "none"]
    frac = lambda d, col: float(d[col].sum() / d.n_clear.sum()) if d.n_clear.sum() else None  # noqa: E731
    V = {"injection_false_change": float(1 - inj_df[inj_df.kind == "none"].none.mean()),
         "injection_clear_replicates": int(big.n_clear.sum()),
         "injection_clear_detect": 1 - frac(big, "none_clear"),
         "injection_clear_step_as_step": frac(big[big.kind == "step"], "step_clear"),
         "injection_clear_step_false_ramp": frac(big[big.kind == "step"], "ramp_clear"),
         "injection_clear_ramp39_as_ramp": frac(big[big.kind == "ramp39"], "ramp_clear"),
         "injection_clear_ramp_false_step": frac(big[big.kind != "step"], "step_clear"),
         "shuffle_null_p_below_alpha_on_none": float(inj_df[inj_df.kind == "none"].p_below_alpha.mean()),
         "prefix_share_max_dev": float(max(abs(x["share_prefix"] - x["share_rest"]) for x in pf)),
         "prefix_tvd_below_week_to_week": float(np.mean([t <= w for *_x, t, n, w in pf_rows])),
         "prefix_tvd_below_iid_null": float(np.mean([t <= n for *_x, t, n, w in pf_rows])),
         "swap_full_agreement": agree(prim, swap),
         "swap_full_dev_over_sd_week": float(np.median([abs(swap[k]["y"][i] - prim[k]["y"][i]) / max(prim[k]["sd_week"], 1e-9)
                                                       for k in prim if k in swap for i in map(WEEKS.index, FULL)])),
         "variant_agreement": {k: agree(prim, v) for k, v in variants.items()},
         "variant_calls_count": {k: pd.Series([r["call"] for r in v.values()]).value_counts().to_dict() for k, v in variants.items()}}
    res = {"weeks": WEEKS, "groups": groups, "weekly_flow_counts": counts,
           "calls": pd.Series([r["call"] for r in prim.values()]).value_counts().to_dict(), "step_events": events,
           "step_event_flow_ratio": ev_counts, "validation": V, "series": rows, "injection": inj, "prefix_vs_full": pf,
           "variant_calls": {k: {f"{g}/{f}": v[(g, f)]["call"] for (g, f) in v} for k, v in variants.items()},
           "holiday": hol, "params": {"cap": CAP, "S_null": S_NULL, "n_perm": N_PERM, "alpha": ALPHA, "min_n": MIN_N,
                                      "ref": REF, "ref_alt": REF_ALT}}
    with open(OUT + ".json", "w") as fo:
        json.dump(res, fo, indent=1, default=float)
    md(res, prim, inj_df)
    figs(res, prim, inj_df, pf, counts)


def md(res, prim, inj_df):
    ch = [r for r in prim.values() if r["call"] != "none"]
    st = [r for r in ch if r["call"] == "step"]
    V, ev = res["validation"], res["step_events"]
    pf = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    ev_txt = "; ".join(f"{w}: {len(v)} series ({', '.join(sorted({e.split('/')[0] for e in v}))}; flows after/before "
                       + ", ".join(f"{x:.2f}" for x in res["step_event_flow_ratio"][w].values()) + ")"
                       for w, v in sorted(ev.items(), key=lambda kv: -len(kv[1])))
    L = ["# MAWI weekly steps vs ramps, operator-level groups (m2_mawi_steps.py)", "",
         f"**Main finding.** Of {len(prim)} (group, feature) series (median >= {MIN_N} flows/week) over 39 weekly MAWI traces "
         f"(2 Oct 2024 - 25 Jun 2025), {len(ch)} change materially: {len(st)} steps and {len(ch) - len(st)} ramps under the paper "
         f"rule. The steps fall on {len(ev)} weeks: {ev_txt}."
         + (f" Before the main step week ({max(ev, key=lambda w: len(ev[w]))}; series fitted on the weeks before it): "
            f"calls {res_calls(V, PRE_EVENT)}." if PRE_EVENT in V["variant_calls_count"] else ""), "",
         "Distance = TVD of the week's histogram to pooled weeks 1-3 (2/9/16 Oct 2024), debiased by the iid-flow resampling "
         f"null median; fitted on weeks 4-39. Changed = shuffled-week p < {ALPHA} (1000 perms) and fitted step or ramp size >= gate "
         "(max of 3 x robust week-to-week SD and the iid-flow null spread). Step = BIC step (k=3) beats OLS ramp (k=2) and step "
         "size >= gate. Step size = fitted level change, ramp size = fitted change over weeks 4-39 (TVD). Modes in feature units.", "",
         "| group | feature | call | change week | step size | ramp size | gate | shuffle p | mode ref -> late | median n/wk |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    order = {"step": 0, "ramp": 1, "none": 2}
    for r in sorted(prim.values(), key=lambda r: (order[r["call"]], r["group"], r["feature"])):
        L.append(f"| {r['group']} | {r['feature']} | {r['call']} | {r['change_week'] or '-'} | {r['step_size']:+.3f} | "
                 f"{r['ramp_span']:+.3f} | {r['gate']:.3f} | {r['p_shuffle']:.3f} | {r['mode_ref']:.0f} -> {r['mode_late']:.0f} | {r['n_median']:.0f} |")
    L += ["", "## Validation", "",
          f"1. Injection (bases = the 2 largest unchanged QUIC and TCP series "
          f"({', '.join(sorted(set(inj_df.group + '/' + inj_df.feature)))}), weeks shuffled, equal n/week, {int(inj_df.n_rep.iat[0])} "
          f"replicates per cell): false change on no injection {V['injection_false_change']:.3f}; on clearly material injections "
          f"(injected TVD >= 2 x the replicate's gate, {V['injection_clear_replicates']} replicates) detected {V['injection_clear_detect']:.2f}, "
          f"steps called step {V['injection_clear_step_as_step']:.2f} (false ramp {V['injection_clear_step_false_ramp']:.2f}), 39-week ramps "
          f"called ramp {V['injection_clear_ramp39_as_ramp']:.2f}, false-step rate on ramps (39- and 20-week) "
          f"{V['injection_clear_ramp_false_step']:.2f}. "
          + pf(V['injection_false_change'] <= 0.05 and V['injection_clear_detect'] >= 0.8 and V['injection_clear_step_as_step'] >= 0.7
               and V['injection_clear_ramp39_as_ramp'] >= 0.7) + " (criteria: false change <= 0.05; detect >= 0.8; correct type >= 0.7). "
          "Called step/ramp/none by injected size (fraction of flows shifted), mean over bases:"] + \
         [f"   - {k}: " + "; ".join(f"{sz:.2f}: {x.step:.2f}/{x.ramp:.2f}/{x.none:.2f}" for sz, x in
                               inj_df[inj_df.kind == k].groupby("size")[["step", "ramp", "none"]].mean().iterrows())
          for k in ("step", "ramp39", "ramp20")] + [
          f"2. Shuffled-week null: share of no-injection replicates with p < {ALPHA} = {V['shuffle_null_p_below_alpha_on_none']:.3f} "
          f"(nominal {ALPHA}). " + pf(V['shuffle_null_p_below_alpha_on_none'] <= 3 * ALPHA) + f" (criterion <= {3 * ALPHA}). "
          "Per-series p in the table.",
          f"3. Prefix vs rest of full trace ({', '.join(FULL)}): max group-share deviation {V['prefix_share_max_dev']:.3f}; "
          f"TVD(prefix, rest) <= the series' median week-to-week TVD for {V['prefix_tvd_below_week_to_week']:.2f} of (day, group, "
          f"feature) (<= iid-flow null 99th pct only {V['prefix_tvd_below_iid_null']:.2f}: flows are not iid within a trace); "
          f"full-trace sample swapped in moves the weekly distance a median {V['swap_full_dev_over_sd_week']:.2f} week-to-week SDs "
          f"and calls agree {V['swap_full_agreement']:.2f}. "
          + pf(V['prefix_share_max_dev'] <= 0.02 and V['prefix_tvd_below_week_to_week'] >= 0.9 and V['swap_full_agreement'] >= 0.9)
          + " (criteria: share dev <= 0.02; >= 0.9 within week-to-week TVD; call agreement >= 0.9).",
          "4. Robustness: " + "; ".join(f"{k} agreement {v:.2f} (calls {res_calls(V, k)})" for k, v in V["variant_agreement"].items()
                                        if k not in ("holiday week dropped", PRE_EVENT)) + ". "
          + pf(all(v >= 0.8 for k, v in V["variant_agreement"].items() if k not in ("holiday week dropped", PRE_EVENT)))
          + " (criterion >= 0.8).",
          f"5. Sanity events: New Year week {HOLIDAYS[0]} has {res['holiday']['flows_total'][HOLIDAYS[0]]} flows vs median "
          f"{int(np.median(list(res['holiday']['flows_total'].values())))}, is the max-distance week of "
          f"{res['holiday']['series_holiday_is_max_week']} series (top-3 in {res['holiday']['series_holiday_top3_week']}), no step is "
          f"dated to it, and dropping it keeps {V['variant_agreement']['holiday week dropped']:.2f} of calls. "
          + pf(HOLIDAYS[0] not in ev and V['variant_agreement']['holiday week dropped'] >= 0.9 and res['holiday']['series_holiday_top3_week'] > 0)
          + " (criteria: visible as a one-week transient, no step dated to it, agreement >= 0.9).",
          "", "## Caveats", "",
          "- Operator-level groups only (no SNI/labels; Crypto-PAn keys change per day); CID8 mixes Google, Meta and others, so a "
          "group step can be a routing/composition change (e.g. an operator's traffic leaving the monitored link), not a protocol change.",
          "- One ~4-min sample per week at 14:00 JST; Japanese transit/peering mix; TCP sizes include capture-side segment coalescing.",
          "- Weekly resolution: a ramp shorter than ~2 weeks is indistinguishable from a step.",
          "", "Figures: figs/anatomy/mawi/fig_m2_counts.png (weekly flows per group), fig_m2_series.png (changed series with fits), "
          "fig_m2_injection.png (injection recovery), fig_m2_prefix_full.png (prefix vs rest of full traces)"]
    with open(OUT + ".md", "w") as fo:
        fo.write("\n".join(L) + "\n")


def res_calls(V, k):
    return ", ".join(f"{c} {n}" for c, n in sorted(V["variant_calls_count"][k].items()))


def figs(res, prim, inj_df, pf, counts):
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    x = np.arange(len(WEEKS))
    lab = [w[2:6] if i % 4 == 0 else "" for i, w in enumerate(WEEKS)]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for g, c in counts.items():
        ax.plot(x, c, "o-", ms=3, label=g)
    ax.axvline(WEEKS.index(HOLIDAYS[0]), color="k", ls=":", lw=0.8)
    ax.set_yscale("log"), ax.set_xticks(x, lab), ax.set_ylabel("new flows / weekly sample"), ax.legend(fontsize=6, ncol=4)
    fig.tight_layout(), fig.savefig(FIG.format("counts"), dpi=150), plt.close(fig)
    ch = [r for r in prim.values() if r["call"] != "none"][:16]
    if ch:
        nc = 4
        nr = int(np.ceil(len(ch) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(12, 2.4 * nr), squeeze=False)
        for ax, r in zip(axs.flat, ch):
            y, xf = r["y"], x[len(REF):]
            ax.plot(x, y, "o", ms=3, color="#333333")
            ax.plot(x[:len(REF)], y[:len(REF)], "o", ms=3, color="#bbbbbb")
            i, yf = r["step_idx"], y[len(REF):]
            k = i - len(REF)
            ax.plot(xf, np.r_[np.full(k, yf[:k].mean()), np.full(len(yf) - k, yf[k:].mean())], color="#c0392b", lw=1.2)
            ax.plot(xf, np.polyval(np.polyfit(xf, yf, 1), xf), color="#1f5fbf", lw=1.2, ls="--")
            ax.set_title(f"{r['group']} {r['feature']}: {r['call']} (p={r['p_shuffle']:.3f})", fontsize=8)
            ax.set_xticks(x, lab, fontsize=6)
        for ax in list(axs.flat)[len(ch):]:
            ax.axis("off")
        fig.suptitle("debiased TVD to weeks 1-3 (grey: reference weeks, scored leave-one-out; red: step fit; blue: ramp fit)", fontsize=9)
        fig.tight_layout(), fig.savefig(FIG.format("series"), dpi=150), plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, kind in zip(axs, ("step", "ramp39", "ramp20")):
        z = inj_df[inj_df.kind == kind].groupby("size")[["step", "ramp", "none"]].mean()
        for col, c in (("step", "#c0392b"), ("ramp", "#1f5fbf"), ("none", "#999999")):
            ax.plot(z.index, z[col], "o-", color=c, label=f"called {col}")
        ax.set_title(f"injected {kind}", fontsize=9), ax.set_xlabel("injected size (fraction of flows shifted)")
    axs[0].set_ylabel("fraction of replicates"), axs[0].legend(fontsize=7)
    fig.tight_layout(), fig.savefig(FIG.format("injection"), dpi=150), plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for day, m in zip(FULL, "os^"):
        xs = [x_ for x_ in pf if x_["day"] == day]
        axs[0].plot([v["share_prefix"] for v in xs], [v["share_rest"] for v in xs], m, label=day)
        r = [v["tvd"] / prim[(x_["group"], f)]["wk_dist"] for x_ in xs for f, v in x_["feat"].items() if (x_["group"], f) in prim]
        axs[1].plot(np.sort(r), np.linspace(0, 1, len(r)), label=day)
    axs[0].plot([0, 1], [0, 1], "k:", lw=0.8), axs[0].set_xscale("log"), axs[0].set_yscale("log")
    axs[0].set_xlabel("group share, prefix"), axs[0].set_ylabel("group share, rest of trace"), axs[0].legend(fontsize=7)
    axs[1].axvline(1, color="k", ls=":", lw=0.8)
    axs[1].set_xlabel("TVD(prefix, rest) / median week-to-week TVD"), axs[1].set_ylabel("CDF over (group, feature)"), axs[1].legend(fontsize=7)
    fig.tight_layout(), fig.savefig(FIG.format("prefix_full"), dpi=150), plt.close(fig)


if __name__ == "__main__":
    main()
