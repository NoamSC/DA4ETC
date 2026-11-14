#!/usr/bin/env python
"""
wf_prior_sweep_shifted -- WF prior-correction sweep, but with REALISTIC LABEL SHIFT
injected into the forward days, with the shift magnitude taken from CESNET.
================================================================================
WHY: on natural WF the current-day label shift is tiny, so the prior correction is
a no-op (oracle prior buys only +0.001). This asks the counterfactual: *if WF had
CESNET-magnitude label shift, would the RLLS/BBSE prior correction activate?* If
yes, it confirms the WF null result is a low-shift property of the dataset, not a
structural failure of the method -- and it cleanly demonstrates the prior lever is
"activated by label shift."

HOW:
  1. Measure CESNET's label shift: importance weights w(c) = pi_far(c)/pi_ref(c)
     between a CESNET reference week and a far week (true-label distributions from
     the frozen-source inference). w's spread / TV = the realistic shift magnitude.
  2. Map that magnitude onto WF: draw 102 factors from CESNET's w-distribution and
     assign them to WF applications (seeded). Clip to a sane range so no class needs
     up-sampling.
  3. Inject: for each WF forward day, SUBSAMPLE (no replacement -> no leakage) to the
     shifted target distribution pi_shift(c) ∝ pi_natural(c) * factor(c).
  4. Re-run the exact wf_prior_sweep pipeline (BBSE-detect + cold LR head; sweep the
     current-day prior estimator uncorrected/bbse/rlls/oracle) on the shifted days.

Reports per-day + far-day-avg present-class macro-F1 and % oracle-gain recovered,
plus the achieved TV (CESNET vs WF-natural vs WF-shifted) so the injected shift is
verifiably CESNET-realistic.

RUN (CPU-only, slurm cpu-killable NO gres):
  python scripts/analysis/wf_prior_sweep_shifted.py --run wf_day0_vanilla
  python scripts/analysis/wf_prior_sweep_shifted.py --run wf_day0_vanilla --smoke
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import json
import numpy as np

import wf_ours_repair as W          # noqa: E402
import wf_prior_sweep as WPS        # noqa: E402  (reuse run_seed + ARMS)

NUM_CLASSES = W.NUM_CLASSES
N_MIN = W.N_MIN
SEEDS = W.SEEDS
FWD = W.FWD
DAYS = W.DAYS
ARMS = WPS.ARMS

CESNET_INF = _root / "results/inference_auditfix/week_16_vanilla_bs64"
CESNET_N = 180


def _tv(p, q):
    p = p / max(p.sum(), 1e-12); q = q / max(q.sum(), 1e-12)
    return 0.5 * float(np.abs(p - q).sum())


def cesnet_shift_factors(ref_week=16, far_week=52, clip=(0.3, 3.0), seed=0):
    """Realistic label-shift factors: sample WF-many importance weights from
    CESNET's (far vs ref) per-class weight distribution. Returns (factors[102],
    diag) where diag records the CESNET TV and factor spread."""
    dref = np.load(CESNET_INF / f"WEEK-2022-{ref_week:02d}.npz")
    dfar = np.load(CESNET_INF / f"WEEK-2022-{far_week:02d}.npz")
    pr = np.bincount(dref["true_labels"].astype(int), minlength=CESNET_N).astype(float)
    pf = np.bincount(dfar["true_labels"].astype(int), minlength=CESNET_N).astype(float)
    pr /= pr.sum(); pf /= pf.sum()
    ces_tv = _tv(pr, pf)
    both = (pr > 0) & (pf > 0)
    w = (pf[both] / pr[both])                       # CESNET per-class importance weights
    w = np.clip(w, clip[0], clip[1])
    rng = np.random.default_rng(seed)
    factors = rng.choice(w, size=NUM_CLASSES, replace=True)  # transfer magnitude onto WF apps
    diag = dict(cesnet_ref_week=ref_week, cesnet_far_week=far_week,
                cesnet_label_shift_TV=ces_tv,
                cesnet_w_log_std=float(np.std(np.log(w))),
                wf_factor_log_std=float(np.std(np.log(factors))),
                clip=list(clip))
    return factors, diag


def inject_shift_day(tup, factors, seed):
    """Subsample a forward-day tuple (true,pred,soft,emb) WITHOUT replacement to the
    shifted target pi_shift(c) ∝ pi_natural(c) * factor(c). No replacement => a held-
    out paid shot can never also appear in eval (no leakage). Returns shifted tuple
    + achieved TV vs the natural day distribution."""
    true, pred, soft, emb = tup
    rng = np.random.default_rng(seed)
    counts = np.bincount(true, minlength=NUM_CLASSES).astype(float)
    present = np.where(counts > 0)[0]
    tgt = np.zeros(NUM_CLASSES)
    tgt[present] = counts[present] * factors[present]
    tgt = tgt / tgt.sum()
    # limiting total so every n_c <= available (subsample, no up-sampling)
    ratios = counts[present] / (tgt[present] + 1e-12)
    n_total = int(np.floor(ratios.min()))
    n_total = max(min(n_total, len(true)), N_MIN * 4)
    idx = []
    for c in present:
        n_c = int(round(tgt[c] * n_total))
        if n_c <= 0:
            continue
        rows = np.where(true == c)[0]
        n_c = min(n_c, len(rows))
        idx.append(rng.choice(rows, n_c, replace=False))
    idx = np.concatenate(idx); rng.shuffle(idx)
    nat = counts / counts.sum()
    got = np.bincount(true[idx], minlength=NUM_CLASSES).astype(float)
    return (true[idx], pred[idx], soft[idx], emb[idx]), _tv(nat, got), len(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="wf_day0_vanilla")
    ap.add_argument("--tau_z", type=float, default=2.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--far_days", type=int, default=2)
    ap.add_argument("--ref_week", type=int, default=16)
    ap.add_argument("--far_week", type=int, default=52)
    ap.add_argument("--factor_seed", type=int, default=0)
    ap.add_argument("--out", default="results/critics/wf_prior_sweep_shifted.json")
    ap.add_argument("--K", type=int, default=None,
                    help="shots per flagged website (default None keeps W.KVAL=10; "
                         "set 5 to match the paper's CESNET operating point).")
    args = ap.parse_args()

    if args.K is not None:
        WPS.KVAL = args.K   # run_seed reads wf_prior_sweep's module-global KVAL
        print(f"[cfg] KVAL overridden to {WPS.KVAL}", flush=True)

    fwd = ["day14", "day30"] if args.smoke else FWD
    factors, diag = cesnet_shift_factors(args.ref_week, args.far_week, seed=args.factor_seed)
    print(f"[cesnet] label-shift TV(week{args.ref_week},week{args.far_week}) = "
          f"{diag['cesnet_label_shift_TV']:.3f}; factor log-std {diag['wf_factor_log_std']:.3f}",
          flush=True)

    # load; keep train/valid natural (source); inject CESNET-magnitude shift into fwd days
    zc = {s: W.load(args.run, s) for s in ["train", "valid"] + fwd}
    shift_tv = {}
    for i, s in enumerate(fwd):
        zc[s], tv, n = inject_shift_day(zc[s], factors, seed=1000 + i)
        shift_tv[s] = tv
        print(f"[shift] {s}: injected TV vs natural = {tv:.3f}, n_eval={n}", flush=True)

    ref = W.build_reference(*zc["train"][:3])
    r_valid = W.r_corr_scores(zc["valid"][1], zc["valid"][2], *ref)
    fin = r_valid[np.isfinite(r_valid)]
    tau = float(fin.mean() + args.tau_z * fin.std())

    seed_outs = [WPS.run_seed(zc, ref, tau, sd, fwd) for sd in SEEDS]
    per_day = {}
    for s in fwd:
        per_day[s] = dict(day=DAYS[s],
                          budget=int(np.mean([o[s]["budget"] for o in seed_outs])),
                          n_flagged=float(np.mean([o[s]["n_flagged"] for o in seed_outs])),
                          shift_tv=shift_tv[s])
        for a in ARMS:
            per_day[s][a] = float(np.mean([o[s][a] for o in seed_outs]))
        m = per_day[s]
        print(f"{s:7s} shiftTV={m['shift_tv']:.3f} " +
              " ".join(f"{a}={m[a]:.4f}" for a in ARMS), flush=True)

    far = fwd[-args.far_days:]
    final = {a: float(np.mean([per_day[s][a] for s in far])) for a in ARMS}
    base, ora = final["uncorrected"], final["oracle"]
    recov = {a: ((final[a] - base) / (ora - base) * 100 if ora > base else float("nan"))
             for a in ARMS}

    out = dict(run=args.run, tau=tau, smoke=args.smoke, seeds=SEEDS,
               cesnet_shift=diag, injected_shift_tv=shift_tv,
               far_days=[DAYS[s] for s in far], per_day=per_day,
               final=final, recovered_pct=recov)
    outp = _root / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)

    lines = ["# WF prior-correction sweep — with CESNET-magnitude label shift injected\n",
             f"run `{args.run}`, seeds {SEEDS}, present-class macro-F1 (>= {N_MIN} current), "
             f"tau={tau:.4f}\n",
             f"Injected shift magnitude taken from CESNET label shift "
             f"TV(week{args.ref_week},week{args.far_week}) = "
             f"{diag['cesnet_label_shift_TV']:.3f}; per-day injected TV vs natural WF: "
             + ", ".join(f"{DAYS[s]}={shift_tv[s]:.3f}" for s in fwd) + ".\n",
             "| day | shiftTV | " + " | ".join(ARMS) + " | budget | flagged |",
             "|" + "---|" * (len(ARMS) + 4)]
    for s in fwd:
        m = per_day[s]
        lines.append(f"| {m['day']} | {m['shift_tv']:.3f} | " +
                     " | ".join(f"{m[a]:.4f}" for a in ARMS) +
                     f" | {m['budget']} | {m['n_flagged']:.0f} |")
    lines += ["", f"## Final (avg of days {', '.join(str(DAYS[s]) for s in far)})\n",
              "| estimator | final macro-F1 | % oracle gain recovered |", "|---|---|---|"]
    for a in ARMS:
        lines.append(f"| {a} | {final[a]:.4f} | {recov[a]:.0f}% |")
    gain = ora - base
    lines += ["", f"**Oracle prior gain under injected CESNET-shift = {gain:+.4f}** "
              f"(vs ~+0.001 on natural WF). "
              + ("Prior correction ACTIVATES under realistic shift — RLLS recovers "
                 f"{recov['rlls']:.0f}% (BBSE {recov['bbse']:.0f}%)."
                 if gain > 0.01 else
                 "Prior correction still small even under injected shift — see numbers.") + "\n"]
    open(outp.with_suffix(".md"), "w").write("\n".join(lines))
    print(f"\n== FINAL (days {far}) ==")
    for a in ARMS:
        print(f"  {a:12s} {final[a]:.4f}  recovers {recov[a]:5.0f}%", flush=True)
    print(f"oracle prior gain = {gain:+.4f} (natural WF ~ +0.001)", flush=True)
    print(f"saved {outp}", flush=True)


if __name__ == "__main__":
    main()
