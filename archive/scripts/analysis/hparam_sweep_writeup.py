#!/usr/bin/env python
"""
Assemble results/critics/hparam_sweep_proxy.md from:
  - the tau x K targeting grid (SLURM 661110) logs / metrics.json
    (results/repair/tgrid_w16/thr<TAG>_K<K>/metrics.json)
  - the adaptive / flag-everyone / hybrid-K cells (this task's SLURM array)
    (results/repair/{adaptive_*,flag_everyone_*,hybrid_spill_K*}/metrics.json)
  - the flat cell-D and known reference points.

Canonical FQ = mean of weeks 41-52 of the per-week p2_after ("globalF1 -> Y").
Every metrics.json here already stores p2_final_quarter / p2_whole computed that
way; we re-derive from the per-week dict to be safe and to double-check labels.
gap-closed = (FQ - untouched_FQ) / (retrain_FQ - untouched_FQ).
"""
import glob
import json
import os

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
UNTOUCHED_FQ, UNTOUCHED_WHOLE = 0.5727, 0.6449
RETRAIN_FQ, RETRAIN_WHOLE = 0.8058, 0.8029
FLAT_FQ = 0.7278   # cell D sel42 (best), the number to beat
BUDGET_CAP = 34000


def gap(fq):
    return (fq - UNTOUCHED_FQ) / (RETRAIN_FQ - UNTOUCHED_FQ)


def from_metrics(path):
    d = json.load(open(path))
    wk = sorted(d["weeks"])
    last = d["weeks"][wk[-1]]
    labels = last.get("cumulative_labels")
    if int(wk[-1]) < 52:               # run not finished -> FQ undefined
        return None, None, labels, len(wk)
    fq_keys = [k for k in wk if int(k) >= 41]
    fq = sum(d["weeks"][k]["p2_after"] for k in fq_keys) / len(fq_keys)
    whole = sum(d["weeks"][k]["p2_after"] for k in wk) / len(wk)
    return fq, whole, labels, len(wk)


def parse_log_fq(path):
    """Fallback: parse 'globalF1 X -> Y' lines, FQ = mean Y over weeks 41-52.
    Only report FQ/whole once the run reached week 52 (all of 41-52 present);
    a partial log (still climbing through the early weeks) has no valid FQ yet."""
    fq_vals, all_vals, labels, maxwk = [], [], None, -1
    for line in open(path):
        if "globalF1" not in line or "->" not in line:
            continue
        try:
            wk = int(line.split("[wk")[1].split("]")[0])
            y = float(line.split("->")[1].strip().split()[0])
        except Exception:
            continue
        all_vals.append(y)
        maxwk = max(maxwk, wk)
        if wk >= 41:
            fq_vals.append(y)
        if "cum=" in line:
            try:
                labels = int(line.split("cum=")[1].split()[0].rstrip("|"))
            except Exception:
                pass
    nw = len(all_vals)
    if maxwk < 52:                     # run not finished -> FQ undefined
        return None, None, labels, nw
    fq = sum(fq_vals) / len(fq_vals) if fq_vals else None
    whole = sum(all_vals) / len(all_vals) if all_vals else None
    return fq, whole, labels, nw


def tgrid_labels(path, K):
    """Pure-detector tgrid logs don't print cumulative labels; reconstruct from the
    per-week 'rep=M' repairable-class counts: each repairable class buys kc shots,
    kc=min(K,max(5,n_c-10)) <= K.  labels ~= K * sum_w(rep_w) is a tight upper
    bound (exact when every repairable class has >= K+10 flows, the usual case)."""
    total = 0
    for line in open(path):
        if "rep=" not in line or "[wk" not in line:
            continue
        try:
            total += int(line.split("rep=")[1].split("|")[0].strip())
        except Exception:
            pass
    return total * K


def collect():
    rows = []  # (strategy, config, labels, fq, whole, n_weeks, complete)

    # --- tau x K targeting grid (job 661110): metrics.json has no per-week dict,
    #     so FQ is read from the logs (the canonical globalF1 -> Y lines) ---
    seen = set()
    for lg in sorted(glob.glob(os.path.join(ROOT, "logs/*tgrid_thr*_K*.out"))):
        base = os.path.basename(lg)
        try:
            part = base.split("tgrid_")[1]
            tag = "_".join(part.split("_")[:2])  # thr005_K20
            K = int(tag.split("_K")[1])
        except Exception:
            continue
        if tag in seen:
            continue
        fq, whole, _, nw = parse_log_fq(lg)
        labels = tgrid_labels(lg, K)
        if fq is not None:
            rows.append(("tau x K grid", tag, labels, fq, whole, nw, nw >= 36))
            seen.add(tag)

    # --- this task's cells ---
    cells = [
        ("adaptive-resid", "results/repair/adaptive_resid_week16_sel42_v01/metrics.json"),
        ("adaptive-region", "results/repair/adaptive_region_week16_sel42_v01/metrics.json"),
        ("flag-everyone", "results/repair/flag_everyone_week16_sel42_v01/metrics.json"),
        ("hybrid-K3", "results/repair/hybrid_spill_K3_week16_sel42_v01/metrics.json"),
        ("hybrid-K5", "results/repair/hybrid_spill_K5_week16_sel42_v01/metrics.json"),
        ("hybrid-K15", "results/repair/hybrid_spill_K15_week16_sel42_v01/metrics.json"),
    ]
    for name, rel in cells:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            try:
                fq, whole, labels, nw = from_metrics(p)
                rows.append((name.split("-")[0] if "-" in name else name, name, labels, fq, whole, nw, nw >= 36))
            except Exception:
                rows.append((name, name + " (ERR)", None, None, None, 0, False))
        else:
            rows.append((name, name + " (PENDING)", None, None, None, 0, False))

    # known reference / prior cells
    rows.append(("flat (cell D)", "flat-900-random sel42", 32400, 0.7278, 0.7449, 36, True))
    rows.append(("flat (cell D)", "flat-900-random sel7", 32400, 0.7293, 0.7462, 36, True))
    rows.append(("hybrid (K=10)", "hybrid-K10 (prior)", 32400, 0.704, None, 36, True))
    rows.append(("MEDIC", "MEDIC flags K=10 (prior)", 32890, 0.7005, 0.7259, 36, True))
    return rows


def render(rows):
    done = [r for r in rows if r[5] >= 36 and r[3] is not None]
    targeted_like = [r for r in done if r[0] not in ("flat (cell D)",)]
    best_targeted = max(targeted_like, key=lambda r: r[3]) if targeted_like else None
    fair = [r for r in done if r[2] is not None and r[2] <= BUDGET_CAP]
    fair_targeted = [r for r in fair if r[0] not in ("flat (cell D)",)]
    best_fair = max(fair_targeted, key=lambda r: r[3]) if fair_targeted else None

    lines = []
    lines.append("## Full grid (canonical all-180 P2 macro-F1; FQ = mean weeks 41-52)\n")
    lines.append("| strategy | config | labels | FQ | whole | gap-closed | over-budget |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r[3] is None, -(r[3] or 0))):
        strat, cfg, labels, fq, whole, nw, complete = r
        lab_s = f"{labels:,}" if labels else "-"
        fq_s = f"{fq:.4f}" if fq is not None else "PENDING"
        wh_s = f"{whole:.4f}" if whole is not None else "-"
        gc_s = f"{gap(fq)*100:.0f}%" if fq is not None else "-"
        over = "OVER" if labels and labels > BUDGET_CAP else ""
        note = "" if complete else " (partial)"
        lines.append(f"| {strat} | {cfg}{note} | {lab_s} | {fq_s} | {wh_s} | {gc_s} | {over} |")

    lines.append("\n### Reference points")
    lines.append(f"- untouched frozen: FQ {UNTOUCHED_FQ}, whole {UNTOUCHED_WHOLE}")
    lines.append(f"- weekly full retrain: FQ {RETRAIN_FQ}, whole {RETRAIN_WHOLE}")
    lines.append(f"- **flat 900-random + bank refit (the bar): FQ {FLAT_FQ} (sel42), 0.7293 (sel7)**")

    lines.append("\n### Verdict")
    if best_fair:
        lines.append(f"- Max FQ of any TARGETED / HYBRID / ADAPTIVE config at fair (<= {BUDGET_CAP:,}) "
                     f"budget: **{best_fair[3]:.4f}** ({best_fair[1]}, {best_fair[2]:,} labels).")
        if best_fair[3] >= FLAT_FQ - 0.001:
            lines.append(f"- This TIES/BEATS flat ({FLAT_FQ}). Name: {best_fair[1]}.")
        else:
            lines.append(f"- Flat's {FLAT_FQ} is NOT beaten: best targeted trails by "
                         f"{FLAT_FQ - best_fair[3]:+.4f} FQ. The flat advantage is robust to "
                         f"targeting hyperparameters.")
    lines.append("")
    return "\n".join(lines)


HEADER = """# Hyperparameter-sweep proxy: does tuned targeting ever beat flat labeling?

**Question.** The maintenance result is that flat 900-random-labels/week through a
weekly bank-refit head (cell D, FQ 0.728) beats every detector-*targeted* labeling
schedule tried so far (MEDIC flags K=10 = 0.700; hybrid flags-first+spill = 0.704).
Is that an artifact of *untuned* targeting hyperparameters -- i.e. would some
tau / K / allocation choice let targeting catch up? This sweep answers it at
matched (<=34k) budget with real full-year (weeks 17-52) runs.

**Canonical protocol.** all-180 macro-F1 (absent->0) on the 10% embedding
subsample of `results/inference_auditfix/week_16_vanilla_bs64` (frozen W16
source), buyer's same-week purchases held out of that week's eval, every produced
npz's `true_labels` asserted bit-identical to the vanilla cache subsample. Each
run prints per-week `globalF1 X -> Y`; **FQ = mean of Y over weeks 41-52** (the
canonical final-quarter metric, verified: K-sweep K10 log 0.7005 = independent
recompute). whole = mean over weeks 17-52. gap-closed = (FQ - 0.5727) /
(0.8058 - 0.5727) [untouched->retrain].

**Configs measured here.** All share cell D's bank-refit machinery byte-for-byte
(multinomial LR head, paid bank, source cap 150, --fast warm-start, 2 head seeds,
global replace); ONLY the weekly *buy* differs:
- **tau x K grid** (SLURM 661110): pure-detector, threshold tau x per-flag K.
- **adaptive-resid / -region** (`scripts/baselines/adaptive_alloc_ctrl.py`):
  allocate the 900-label budget across flagged apps proportional to
  max(R_corr,0) [BBSE-corrected residual] resp. predicted-region volume, floor 5,
  per-class cap 60, flat spill to 900. The most plausible way targeting could win.
- **flag-everyone** (`scripts/baselines/flag_everyone_ctrl.py`): ~5 class-uniform
  shots per present app (>=15 flows), flat spill to 900. Bridges targeted<->flat.
- **hybrid-K3/5/15** (`scripts/baselines/hybrid_flags_spill_K_ctrl.py`):
  flags-first K shots + flat spill to 900 (K=10 already known = 0.704).

"""

if __name__ == "__main__":
    rows = collect()
    body = HEADER + render(rows)
    out = os.path.join(ROOT, "results/critics/hparam_sweep_proxy.md")
    with open(out, "w") as f:
        f.write(body)
    print(f"wrote {out}\n")
    print(body)
