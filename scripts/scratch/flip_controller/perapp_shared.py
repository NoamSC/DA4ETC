"""Shared per-application (per-class) harness for the flip-controller experiment.

Decide, PER APP, when to switch served predictions from the frozen STATIC
model to the MEDIC (eager K2 cold-start stand-in) background model.

STATIC starts stronger, degrades. MEDIC starts weaker, holds. Per-app
crossovers are dispersed; ~half of apps never cross.

Weeks 17-52 (36 weeks), 180 classes, week-16 source.

Pairing (verified): for each week
    static_sub_softmax = STATIC.softmax[STATIC.embedding_indices]
aligns 1:1 (same ordered flows) with MEDIC.softmax, and
    STATIC.true_labels[embedding_indices] == MEDIC.true_labels.
So all signals use the paired subsample (`_sub`).

Persists:
    results/critics_repro/flip/perapp/perapp_signals.npz
    results/critics_repro/flip/perapp/baselines.json

Public API:
    load_perapp() -> dict
    score_policy(flip_week_per_app) -> dict
"""
import os
import json
import numpy as np

REPO = "/home/anatbr/students/noamshakedc/da4etc"
STATIC_DIR = os.path.join(REPO, "results/inference/cesnet_mm_repro_w16_vanilla")
MEDIC_DIR = os.path.join(REPO, "results/critics_repro/flip/streams/eager_medic_K2")
OUT_DIR = os.path.join(REPO, "results/critics_repro/flip/perapp")
SIGNALS_NPZ = os.path.join(OUT_DIR, "perapp_signals.npz")
BASELINES_JSON = os.path.join(OUT_DIR, "baselines.json")

WEEKS = list(range(17, 53))          # 36 weeks
N_WEEKS = len(WEEKS)
N_APP = 180
MIN_FLOWS = 20                       # NaN guard: <20 relevant flows -> NaN
FQ_WEEKS = list(range(44, 53))       # final quarter: weeks 44-52
ELIG_MIN_WEEKS = 20                  # present in >=20 of 36 weeks
ELIG_MIN_MEAN_SUPPORT = 1            # >=1 flow/week on average (loose floor)


# --------------------------------------------------------------------------
# building the signal arrays
# --------------------------------------------------------------------------
def _entropy(p, axis=1, eps=1e-12):
    return -np.sum(p * np.log(p + eps), axis=axis)


def _f1_one_vs_rest(pred, true, a):
    """binary one-vs-rest F1 for class a."""
    tp = int(np.sum((pred == a) & (true == a)))
    fp = int(np.sum((pred == a) & (true != a)))
    fn = int(np.sum((pred != a) & (true == a)))
    denom = 2 * tp + fp + fn
    if denom == 0:
        return np.nan
    return 2.0 * tp / denom


def build_signals(verbose=True):
    """Load 36 weeks, compute all [180,36] signal arrays, persist to npz."""
    shape = (N_APP, N_WEEKS)
    # Signal F1 curves (spec NaN-guard: NaN where support < MIN_FLOWS=20).
    static_f1 = np.full(shape, np.nan, np.float64)
    medic_f1 = np.full(shape, np.nan, np.float64)
    # Scoring F1 curves (reference macro-F1 protocol: a class counts whenever
    # it has ANY support that week, F1=0 where undefined; NaN only where no
    # support). These reproduce the established static 0.735 / MEDIC 0.676.
    static_f1_score = np.full(shape, np.nan, np.float64)
    medic_f1_score = np.full(shape, np.nan, np.float64)
    disagree_medic_winrate = np.full(shape, np.nan, np.float64)
    disagree_count = np.full(shape, 0.0, np.float64)
    conf_gap = np.full(shape, np.nan, np.float64)
    entropy_gap = np.full(shape, np.nan, np.float64)
    medic_negentropy = np.full(shape, np.nan, np.float64)
    support = np.full(shape, 0.0, np.float64)

    for wi, w in enumerate(WEEKS):
        s = np.load(os.path.join(STATIC_DIR, f"WEEK-2022-{w:02d}.npz"))
        m = np.load(os.path.join(MEDIC_DIR, f"WEEK-2022-{w:02d}.npz"))
        ei = s["embedding_indices"]
        static_sm = s["softmax"][ei]                 # (M,180) paired
        medic_sm = m["softmax"]                       # (M,180)
        true = m["true_labels"]                       # (M,)
        assert np.array_equal(s["true_labels"][ei], true), f"pairing broke week {w}"

        static_pred = static_sm.argmax(1)
        medic_pred = medic_sm.argmax(1)
        static_max = static_sm.max(1)
        medic_max = medic_sm.max(1)
        static_ent = _entropy(static_sm)
        medic_ent = _entropy(medic_sm)

        disagree = static_pred != medic_pred

        for a in range(N_APP):
            sup = int(np.sum(true == a))
            support[a, wi] = sup

            # scoring F1 (support>=1, zero-fill undefined) -> reference protocol
            if sup >= 1:
                sfv = _f1_one_vs_rest(static_pred, true, a)
                mfv = _f1_one_vs_rest(medic_pred, true, a)
                static_f1_score[a, wi] = 0.0 if np.isnan(sfv) else sfv
                medic_f1_score[a, wi] = 0.0 if np.isnan(mfv) else mfv

            # signal F1 curves: guarded, need enough true==a support
            if sup >= MIN_FLOWS:
                static_f1[a, wi] = _f1_one_vs_rest(static_pred, true, a)
                medic_f1[a, wi] = _f1_one_vs_rest(medic_pred, true, a)

            # label-free: flows predicted as a by EITHER model
            either_a = (static_pred == a) | (medic_pred == a)
            n_either = int(np.sum(either_a))
            if n_either >= MIN_FLOWS:
                conf_gap[a, wi] = (medic_max[either_a].mean()
                                   - static_max[either_a].mean())
                entropy_gap[a, wi] = (static_ent[either_a].mean()
                                      - medic_ent[either_a].mean())

            # medic_negentropy: flows medic predicts as a
            medic_a = medic_pred == a
            if int(np.sum(medic_a)) >= MIN_FLOWS:
                medic_negentropy[a, wi] = -medic_ent[medic_a].mean()

            # disagreement head-to-head involving class a
            dmask = disagree & ((static_pred == a) | (medic_pred == a))
            nd = int(np.sum(dmask))
            disagree_count[a, wi] = nd
            if nd >= MIN_FLOWS:
                # fraction where MEDIC max-softmax > STATIC max-softmax
                disagree_medic_winrate[a, wi] = float(
                    np.mean(medic_max[dmask] > static_max[dmask]))

        if verbose:
            print(f"week {w} (idx {wi}) M={len(ei)} done", flush=True)

    weeks = np.array(WEEKS, dtype=np.int64)
    total_support = support.sum(1)                    # per-app total support

    # eligibility (which apps a controller may ACT on): present most weeks
    # with at least minimal per-week volume. Loose floor so hard low-volume
    # apps still count (they are scored honestly via zero-fill). ~178 apps.
    weeks_present = np.sum(support >= 1, axis=1)       # weeks with any support
    mean_support = support.mean(1)
    eligible = (weeks_present >= ELIG_MIN_WEEKS) & (mean_support >= ELIG_MIN_MEAN_SUPPORT)

    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(
        SIGNALS_NPZ,
        static_f1=static_f1,
        medic_f1=medic_f1,
        static_f1_score=static_f1_score,
        medic_f1_score=medic_f1_score,
        disagree_medic_winrate=disagree_medic_winrate,
        disagree_count=disagree_count,
        conf_gap=conf_gap,
        entropy_gap=entropy_gap,
        medic_negentropy=medic_negentropy,
        support=support,
        weeks=weeks,
        total_support=total_support,
        eligible=eligible,
    )
    if verbose:
        print(f"eligible apps: {int(eligible.sum())} / {N_APP}")
        print(f"saved {SIGNALS_NPZ}")
    return SIGNALS_NPZ


# --------------------------------------------------------------------------
# loading + scoring API
# --------------------------------------------------------------------------
def load_perapp():
    """Load the persisted per-app arrays. Returns dict of arrays + weeks + eligible."""
    if not os.path.exists(SIGNALS_NPZ):
        build_signals(verbose=False)
    d = np.load(SIGNALS_NPZ)
    return {k: d[k] for k in d.files}


def _served_f1_curve(static_f1, medic_f1, flip_week, weeks, support_a=None):
    """Per-app served F1 across weeks given a flip week (or None => never flip).

    Served F1 at week w = static_f1 if w < flip_week else medic_f1.

    NaN handling (matches the established macro-F1 protocol, whose reference
    curve zero-fills undefined-but-present classes so hard low-recall apps are
    NOT silently dropped):
      * If support_a is given (scoring path): a week counts whenever the app
        has any support (support_a[wi] >= 1). If served F1 is NaN there (the
        <20-flow build guard, or an undefined-F1 week), it is filled with 0.0.
        Weeks with no support (support_a[wi] == 0) stay NaN and are excluded
        from the macro (nanmean).
      * If support_a is None (oracle-selection path): NaN served values carry
        the last valid served value forward; if none yet, stay NaN.
    """
    n = len(weeks)
    out = np.full(n, np.nan)
    last = np.nan
    for wi in range(n):
        w = weeks[wi]
        val = static_f1[wi] if (flip_week is None or w < flip_week) else medic_f1[wi]
        if support_a is not None:
            if support_a[wi] >= 1:
                out[wi] = 0.0 if np.isnan(val) else val
            # else leave NaN (no support -> excluded)
            continue
        if np.isnan(val):
            val = last                       # carry last valid served value
        else:
            last = val
        out[wi] = val
    return out


def _macro_area(served_curves, eligible_idx):
    """Mean over weeks of per-app served F1 (nanmean), then macro-avg over apps."""
    per_app = np.array([np.nanmean(served_curves[a]) for a in eligible_idx])
    return float(np.nanmean(per_app))


def _fq_macro(served_curves, eligible_idx, weeks):
    fq_mask = np.array([w in FQ_WEEKS for w in weeks])
    per_app = np.array([np.nanmean(served_curves[a][fq_mask]) for a in eligible_idx])
    return float(np.nanmean(per_app))


def _oracle_flip_week(static_f1_a, medic_f1_a, weeks, smooth=0, support_a=None):
    """Per-app hindsight best commit week (on SCORING curves).

    A "flip at week f" serves static for w<f then medic for w>=f. The best f is
    the one maximizing mean served F1 over weeks. Candidates: each week + None
    (never flip). With smooth>0, F1 curves are smoothed (centered rolling mean,
    ignoring NaN) before choosing, giving the sustained-sign oracle variant.
    Returns (flip_week_or_None).
    """
    sf, mf = static_f1_a, medic_f1_a
    if smooth > 0:
        sf = _smooth(sf, smooth)
        mf = _smooth(mf, smooth)
    n = len(weeks)
    best_score, best_f = -1.0, None
    # candidate: never flip
    served = _served_f1_curve(sf, mf, None, weeks, support_a)
    if not np.all(np.isnan(served)):
        best_score, best_f = np.nanmean(served), None
    for wi in range(n):
        f = weeks[wi]
        served = _served_f1_curve(sf, mf, f, weeks, support_a)
        if np.all(np.isnan(served)):
            continue
        sc = np.nanmean(served)
        if sc > best_score:
            best_score, best_f = sc, f
    return best_f


def _smooth(x, k):
    """Centered rolling mean of width k, ignoring NaN (NaN preserved if window empty)."""
    n = len(x)
    out = np.full(n, np.nan)
    h = k // 2
    for i in range(n):
        lo, hi = max(0, i - h), min(n, i + h + 1)
        win = x[lo:hi]
        if np.any(~np.isnan(win)):
            out[i] = np.nanmean(win)
    return out


def _sustained_sign_flip(sf_a, mf_a, sup_a, weeks, smooth=5, margin=0.02):
    """Smoothed sustained-sign flip week (or None).

    Smooth both F1 curves (width `smooth`), then flip at the FIRST week where
    the smoothed (medic - static) is >= `margin` and STAYS >= margin (over
    valid, supported weeks) through the end of the horizon. Otherwise never
    flip. This is more conservative than hindsight-area-max: it only commits on
    a durable, confirmed MEDIC lead, so more apps stay on static forever.
    """
    s = _smooth(sf_a, smooth)
    m = _smooth(mf_a, smooth)
    diff = m - s
    n = len(diff)
    for wi in range(n):
        if sup_a[wi] < 1 or np.isnan(diff[wi]):
            continue
        tail = diff[wi:]
        tail = tail[~np.isnan(tail)]
        if len(tail) > 0 and np.all(tail >= margin):
            return int(weeks[wi])
    return None


def _perapp_oracle(data, smooth=0):
    """Dict app->flip_week (or None). Only eligible apps considered.

    smooth==0  -> raw hindsight-area-max oracle (upper bound; on SCORING curves).
    smooth>0   -> smoothed sustained-sign oracle (conservative; width `smooth`,
                  confirmation margin 0.02).
    """
    sf, mf, weeks, elig = (data["static_f1_score"], data["medic_f1_score"],
                           data["weeks"], data["eligible"])
    sup = data["support"]
    oracle = {}
    for a in range(N_APP):
        if not elig[a]:
            continue
        if smooth > 0:
            oracle[a] = _sustained_sign_flip(sf[a], mf[a], sup[a], weeks,
                                             smooth=smooth, margin=0.02)
        else:
            oracle[a] = _oracle_flip_week(sf[a], mf[a], weeks, smooth=0,
                                          support_a=sup[a])
    return oracle


# module-level oracle cache (computed lazily against persisted signals)
_ORACLE_RAW = None
_ORACLE_SMOOTH = None


def _get_oracles(data):
    global _ORACLE_RAW, _ORACLE_SMOOTH
    if _ORACLE_RAW is None:
        _ORACLE_RAW = _perapp_oracle(data, smooth=0)
        _ORACLE_SMOOTH = _perapp_oracle(data, smooth=5)
    return _ORACLE_RAW, _ORACLE_SMOOTH


def score_policy(flip_week_per_app, data=None, oracle=None):
    """Score a per-app flip policy.

    flip_week_per_app: dict {app -> week (int in 17..52) or None (never flip)}.
        Missing eligible apps are treated as None (never flip).

    Returns dict with:
        macro_area, fq_macro,
        gain_vs_always_static, gain_vs_always_MEDIC,
        regret_vs_perapp_oracle,
        mean_flip_week_error,        # vs per-app oracle, over apps BOTH flip
        never_flip_precision, never_flip_recall,
        n_flipped, mean_flaps,
        served_curves (per-app np arrays, keyed by app; internal use).
    """
    if data is None:
        data = load_perapp()
    # scoring uses the reference-protocol F1 curves (support>=1, zero-filled)
    sf, mf, weeks, elig, sup = (data["static_f1_score"], data["medic_f1_score"],
                                data["weeks"], data["eligible"], data["support"])
    elig_idx = np.where(elig)[0]

    oracle_raw, _ = _get_oracles(data)
    if oracle is None:
        oracle = oracle_raw

    # normalize policy: fill eligible apps not present with None
    pol = {}
    for a in elig_idx:
        pol[int(a)] = flip_week_per_app.get(int(a), None)

    # served curves under policy (support-aware: zero-fill undefined-but-present)
    served = {}
    for a in elig_idx:
        served[a] = _served_f1_curve(sf[a], mf[a], pol[int(a)], weeks, sup[a])

    macro_area = _macro_area(served, elig_idx)
    fq = _fq_macro(served, elig_idx, weeks)

    # baselines for gains
    served_static = {a: _served_f1_curve(sf[a], mf[a], None, weeks, sup[a]) for a in elig_idx}
    # always MEDIC == flip at first week (17)
    first_w = int(weeks[0])
    served_medic = {a: _served_f1_curve(sf[a], mf[a], first_w, weeks, sup[a]) for a in elig_idx}
    served_oracle = {a: _served_f1_curve(sf[a], mf[a], oracle.get(int(a), None), weeks, sup[a])
                     for a in elig_idx}

    area_static = _macro_area(served_static, elig_idx)
    area_medic = _macro_area(served_medic, elig_idx)
    area_oracle = _macro_area(served_oracle, elig_idx)

    # flip-week error vs oracle, over apps where BOTH policy and oracle flip
    errs = []
    for a in elig_idx:
        pf, of = pol[int(a)], oracle.get(int(a), None)
        if pf is not None and of is not None:
            errs.append(abs(int(pf) - int(of)))
    mean_flip_week_error = float(np.mean(errs)) if errs else np.nan

    # never-flip precision/recall vs oracle "never flips" as ground truth
    policy_never = set(int(a) for a in elig_idx if pol[int(a)] is None)
    oracle_never = set(int(a) for a in elig_idx if oracle.get(int(a), None) is None)
    if policy_never:
        never_prec = len(policy_never & oracle_never) / len(policy_never)
    else:
        never_prec = np.nan
    if oracle_never:
        never_rec = len(policy_never & oracle_never) / len(oracle_never)
    else:
        never_rec = np.nan

    n_flipped = int(sum(1 for a in elig_idx if pol[int(a)] is not None))

    # mean flaps: this API takes a single flip week per app (monotone), so a
    # committed policy has 0 flaps by construction. Kept for API compatibility
    # with controllers that may pass a per-week decision sequence separately.
    mean_flaps = 0.0

    return dict(
        macro_area=macro_area,
        fq_macro=fq,
        gain_vs_always_static=macro_area - area_static,
        gain_vs_always_MEDIC=macro_area - area_medic,
        regret_vs_perapp_oracle=area_oracle - macro_area,
        mean_flip_week_error=mean_flip_week_error,
        never_flip_precision=never_prec,
        never_flip_recall=never_rec,
        n_flipped=n_flipped,
        mean_flaps=mean_flaps,
    )


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------
def _global_best_flip_week(data):
    """Single global flip week maximizing macro-area (all eligible apps flip together)."""
    sf, mf, weeks, elig, sup = (data["static_f1_score"], data["medic_f1_score"],
                                data["weeks"], data["eligible"], data["support"])
    elig_idx = np.where(elig)[0]
    best_area, best_w = -1.0, None
    candidates = [None] + [int(w) for w in weeks]
    for gw in candidates:
        served = {a: _served_f1_curve(sf[a], mf[a], gw, weeks, sup[a]) for a in elig_idx}
        area = _macro_area(served, elig_idx)
        if area > best_area:
            best_area, best_w = area, gw
    return best_w, best_area


def _baseline_entry(policy_dict, data, oracle):
    """Score a full policy and add n_never_flip."""
    r = score_policy(policy_dict, data=data, oracle=oracle)
    elig_idx = np.where(data["eligible"])[0]
    n_never = int(sum(1 for a in elig_idx
                      if policy_dict.get(int(a), None) is None))
    return dict(
        macro_area=r["macro_area"],
        FQ=r["fq_macro"],
        gain_vs_always_static=r["gain_vs_always_static"],
        gain_vs_always_MEDIC=r["gain_vs_always_MEDIC"],
        regret_vs_perapp_oracle=r["regret_vs_perapp_oracle"],
        n_never_flip=n_never,
    )


def build_baselines(data=None, verbose=True):
    if data is None:
        data = load_perapp()
    elig_idx = np.where(data["eligible"])[0]
    first_w = int(data["weeks"][0])
    oracle_raw, oracle_smooth = _get_oracles(data)

    # always static: every app None
    pol_static = {int(a): None for a in elig_idx}
    # always MEDIC: every app flips at first week
    pol_medic = {int(a): first_w for a in elig_idx}
    # global flip
    gw, _ = _global_best_flip_week(data)
    pol_global = {int(a): gw for a in elig_idx}

    out = {}
    out["always_static"] = _baseline_entry(pol_static, data, oracle_raw)
    out["always_MEDIC"] = _baseline_entry(pol_medic, data, oracle_raw)
    out["global_flip"] = _baseline_entry(pol_global, data, oracle_raw)
    out["global_flip"]["flip_week"] = (None if gw is None else int(gw))
    out["per_app_oracle_raw"] = _baseline_entry(oracle_raw, data, oracle_raw)
    out["per_app_oracle_smoothed"] = _baseline_entry(oracle_smooth, data, oracle_raw)

    with open(BASELINES_JSON, "w") as f:
        json.dump(out, f, indent=2)
    if verbose:
        print(json.dumps(out, indent=2))
        print(f"saved {BASELINES_JSON}")
    return out


if __name__ == "__main__":
    build_signals(verbose=True)
    data = load_perapp()
    build_baselines(data=data, verbose=True)
