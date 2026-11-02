# Adversarial science review — closed-world (anonymized) maintenance result

Reviewer: adversarial critic. Scope: detection-transfers claim, feature-level-drift /
retrain-recovers claim, ours≈neutral robustness, K=10 vs K=50, anonymization.
Read-only; all numbers below were recomputed from the stored npz unless noted.
Date: 2026-07-04.

Paired recompute script: `/tmp/paired_check.py` (present-class macro-F1, same mask as
`fig_maintenance_strategies_allot.py`, matched windows only).

---

## Verdict summary
- **Detection transfers** — SUPPORTED, with a caveat on *which* AUROC is quoted.
- **Feature-level drift, only retrain recovers** — SUPPORTED on paired windows; one
  misleading mean-of-means in `curve_means.json`; the "upper-bound" diagnostic is
  contaminated and should be dropped.
- **Ours does no harm** — HOLDS ONLY AS A MEAN, and only at K=50; at the primary K=10
  it does mild real harm on degraded windows, and individual healthy windows lose up
  to −0.055. The headline is internally inconsistent with the curve that is actually
  plotted.
- **K=50 conclusion** — NEEDS-DATA: the K=50 job is still running (early panel has only
  15/28 degraded windows on disk); the "plateaus at neutral at any budget" claim is
  being written from a partial run.
- **Anonymization** — LEAK: the monitor figure literally titles itself "ALLOT".

---

## Findings, ranked by severity

### 1. [HIGH] Anonymization leak in the monitor figure — OVERREACH/ACTION-NEEDED
`scripts/analysis/allot_monitor_auroc.py:393` sets the figure suptitle to
`'ALLOT label-free monitor: ...'`, and subplot titles are `early_eq [clean]` etc.
The output `figs/fig_allot_monitor_auroc.png` therefore renders the real dataset name.
This figure is slated for the paper (`PAPER_SKELETON_V2.md` §6 cites
`fig_allot_monitor_auroc` as the "detection transfers" evidence). The *filename* also
contains `allot`. The maintenance figure IS properly anonymized
(`fig_maintenance_strategies_allot.py:162` → "Closed-world dataset (anonymized)"), so
this one was simply missed. The main-PDF checklist item
(`paper/PAPER_REVISION_TODO.md:35`, "No ... 'Allot' ... in source/PDF") is marked done,
but that predates this figure. **Must re-render with an anonymized title/panel labels
and a neutral filename before it goes paper-bound.** Evidence:
`allot_monitor_auroc.py:333,393` and grep hits above.

### 2. [HIGH] K=50 conclusion is being drawn from a *still-running* partial job — NEEDS-DATA
`squeue`: `639207_0/_1` (allot_ours K=50) are RUNNING (~4 h in). On disk:
`ours_k50/early_eq` = 34/47 windows, **only 15/28 degraded windows** (missing
39–51); `ours_k50/quarter_eq` = 34, 27/28 degraded. STATUS.md ("BUDGET PROBE RESULT")
already concludes "frontier plateaus at NEUTRAL … at any budget" and PAPER_SKELETON_V2
§6 leans on it, but the early panel's late-degraded windows (39–51) are not yet
computed. My paired K=50 numbers (below) are on this partial set and will move. **Do
not finalize the K10-vs-K50 frontier or the "at any budget" wording until 639207
completes both panels.** Cheap recompute (partial):

| panel | K | healthy Δ | degraded Δ | all Δ | worst window |
|---|---|---|---|---|---|
| early   | 10 | +0.0006 (n19) | −0.037 (n28) | −0.022 | −0.059 @ w34 (deg) |
| early   | 50 | −0.0006 (n19) | −0.008 (n15, **partial**) | −0.004 | −0.027 @ w34 |
| quarter | 10 | −0.0084 (n7)  | −0.033 (n28) | −0.028 | −0.065 @ w26 (deg) |
| quarter | 50 | −0.0090 (n7)  | +0.0001 (n27) | −0.002 | −0.055 @ w19 (**heal**) |

Two things this table shows that the write-ups understate:
 (a) **K matters a lot.** Degraded Δ moves from −0.033/−0.037 (K10) to ≈0.000/−0.008
     (K50). So "ours does no harm" is *false at K=10* on degraded windows and only
     becomes true at K=50 — but K=50 "buys 3350–4050 labels/window" (STATUS), which is
     not few-shot and undercuts the label-efficiency framing entirely. There is no
     tested budget where ours is the right choice on this dataset: dominated by
     *deployed* (cheaper, ≥ as good) on healthy windows and by *retrain* on degraded.
 (b) The skeleton picks **K=10 as the plotted "ours"** while claiming "does no harm."
     Those two decisions contradict each other (K10 degraded −0.03..−0.05). Either plot
     K=50 (and drop the "few-shot" adjective) or state plainly that at few-shot budget
     ours does mild harm on degraded and only avoids the *large* CoTTA-style harm.

### 3. [MEDIUM] "IID-store upper bound 0.718 ≈ retrain 0.729" is contaminated — OVERREACH
PAPER_SKELETON_V2 §6 and HEAD_DEFICIT_INVESTIGATION cite an "IID-store upper-bound
diagnostic (0.718)" as evidence that "recovery is possible in principle." STATUS.md
itself (Fix 9 → OUTCOME) admits this number came from a diagnostic where **train and
test were IID draws from the same 60/class store** — i.e. train/test leakage — and that
the diagnostic "was OPTIMISTIC." It is therefore **not an upper bound**; a leaked
in-sample fit can sit anywhere. It is also **unreproducible**: "Diagnostic scripts were
inline python (not saved); numbers above are the record" (STATUS Fix 9). Recommendation:
**delete the 0.718 "upper bound" from any paper-bound text.** The legitimate evidence
that the degraded regime is recoverable is the *retrain* curve (finding 4), which is
saved and paired. Keeping a leaked, unsaved number as a headline "in principle" claim is
the weakest link in the section.

### 4. [MEDIUM] Retrain-recovers: paired claim SUPPORTED; the mean-of-means in curve_means is misleading
`curve_means.json` reports `retrain_sparse` mean 0.684 (n=12) vs `deployed` 0.586
(n=47) — **different window sets** (retrain is every-4th-window sparse; deployed is all
47). That −0.10 mean gap is not a paired comparison and overstates the raw contrast.
The *honest* paired numbers (my recompute, matched windows) do hold up the qualitative
claim:

```
EARLY   retrain−deployed:  healthy +0.019 (n5)   degraded +0.150 (n7)
QUARTER retrain−deployed:  healthy −0.013 (n2)   degraded +0.161 (n7)
per-window degraded gains: +0.085 … +0.207
```

So **retrain genuinely recovers the degraded regime (+0.15 mean, up to +0.21)** while
being ≈neutral on healthy — SUPPORTED, and it matches the +0.10..0.20 the STATUS quotes.
Fairness check: retrain trains on window *w−1* and evals *w* via the panel label mapping
(same eval rows as deployed); w−1 ≠ w so no row leakage, and w−1 is in the *same* Feb/Mar
domain, which is exactly the "relabel-and-retrain" upper bound we want. No artifact found.
**Fix:** in the paper, quote the *paired* degraded gain, not the 0.684-vs-0.586 means; the
sparse-retrain mean averages over only 5 healthy + 7 degraded windows and is not
comparable to the 47-window deployed mean.

### 5. [MEDIUM] "Does no harm on healthy" is a mean; tails reach −0.055 — partial OVERREACH
Routing is supposed to protect healthy windows, and the healthy *mean* is ≈0. But the
worst-single-window harm at K=50 is **−0.055 on quarter window 19, a HEALTHY window**
(w19 is the lowest-F1 healthy window, 0.615, nearest the 0.57 anomaly boundary). So the
detector over-flags near the healthy/degraded boundary and routes a borderline-healthy
window to the weaker head. The "does no harm on healthy" claim should be stated as a mean
with the tail disclosed (individual healthy windows can lose up to ~0.05), not as a
blanket guarantee.

### 6. [SUPPORTED, with caveat] Detection transfers — real, but quote the viral AUROC, not clean
`results/allot_monitor_v01/metrics.json`: the **clean** regime AUROC = 1.000 for *every*
detector including the uncorrected and MFWDD baselines. That is **trivial** — clean
resampling preserves the entropy ordering and degraded windows (23+) simply have lower
F1 / higher entropy, so any monotone entropy statistic separates them perfectly. The
scientifically meaningful number is the **viral** regime (asymmetric label-shift stress),
where BBSE = 0.890 (early) / 0.879 (quarter) vs uncorrected 0.710/0.793 and MFWDD
0.586/0.633. That is a real BBSE advantage (the whole "ignore benign volume shift" story),
but note **FAR@90 = 0.26/0.32** — detection under adversarial label shift is imperfect,
not the 2.8% FAR the CESNET abstract advertises. Two integrity checks pass:
 - **Same degradation as the failed repair?** YES. The monitor's ground truth is
   `window F1 < 0.57` ⇒ windows 23+, which is exactly the degraded set the repair fails
   to fix. And the monitor fires via elevated entropy residual, i.e. it responds to the
   feature-level uncertainty that repair can't fix — consistent, not a different signal.
 - **No leakage:** reference window = healthy (early=1, quarter=13); BBSE C-matrix,
   p_train, h_ref all built from the healthy reference only; degraded windows never seen
   in calibration (`allot_monitor_auroc.py:201-219`).
 Caveats to disclose: (i) the `f1_threshold=0.57` is hand-picked, but the healthy/degraded
 gap is clean ([0.503, 0.609] early; similar quarter) so labels are robust to any
 threshold in ~[0.52,0.60] — not a real problem. (ii) AUROC is computed over
 **resampled pseudo-windows** (clean n=282, viral n=564 built from only ~48 base
 windows), so the effective n is ~48 and the AUROC precision is overstated by
 pseudo-replication (same protocol issue as CESNET). (iii) the top-5→softmax
 reconstruction (`reconstruct_softmax`) spreads more tail mass on uncertain/degraded
 windows, which can inflate degraded entropy; mitigated because `uncorrected_top5`
 (tail-free) is reported as a robustness check and BBSE's advantage is measured against
 uncorrected on the *same* reconstructed entropy.

### 7. [SUPPORTED] "Feature-level drift needs the embedder" is directionally sound
The combination — ours plateaus at ≈neutral even at K=50 (quarter degraded +0.0001)
while retrain gets +0.15 on the same windows — is genuine evidence that a frozen-embedder
linear head cannot represent the post-drift classes, unlike CESNET where the same repair
recovers. The mechanism claim (frozen-head ~0.10 penalty vs end-to-end; routing recovers
the healthy penalty but not the degraded gap) is consistent with the numbers. Caveat:
"cannot recover at ANY budget" is slightly stronger than the evidence — only K=10 and a
*partial* K=50 were tested (see finding 2). "Plateaus at neutral across the budgets we
tested (K=10, K=50)" is the defensible phrasing.

---

## Cheap checks I ran
- `/tmp/paired_check.py`: paired present-class macro-F1, deployed vs retrain_sparse vs
  ours(K10) vs ours(K50), matched windows, healthy/degraded split, worst-window. Results
  in findings 2 and 4.
- `squeue` + on-disk window counts: K=50 job still running, early degraded 15/28 (finding 2).
- grep for `allot`/`ALLOT` in `paper/`, `scripts/analysis/allot_monitor_auroc.py`, and the
  figure suptitle (finding 1).
- Confirmed monitor reference/calibration uses healthy windows only, no degraded leakage
  (finding 6).

## Bottom line for the section as written
The thesis-level claim survives: the **monitor detects** the closed-world degradation
(viral AUROC ~0.88), and it fires on the **same** windows the cheap repair cannot fix, so
"detect label-free; the fix must match the drift type" is honest and well-supported.
Before it is paper-bound, three things must change: (1) anonymize the monitor figure; (2)
finish the K=50 job and reconcile the "does no harm" headline with whichever K is plotted;
(3) drop the leaked 0.718 "upper bound" and replace the misleading retrain mean-of-means
with the paired +0.15 degraded gain.
