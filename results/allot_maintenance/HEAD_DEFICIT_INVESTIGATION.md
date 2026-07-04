# Is something off in the Allot "ours" pipeline? — investigation

*2026-07-04. Triggered by: routing (not replace-everywhere) was needed on Allot,
unlike CESNET. Question: is that a bug/artifact, or a real property?*

## UPDATE 2026-07-04 (later) — CORRECTED: frozen-head repair does NOT recover Allot's
## feature-level degraded regime at K=10 (an interim "wins" call was premature)

This document analyzed the **in-distribution** (zero-drift) linear-probe gap and
correctly concluded routing is needed on healthy windows. On DEGRADED windows the story
took a detour: a mid-investigation claim that fresh-fit made ours recover (+0.07–0.14)
was PREMATURE — it came from an optimistic **IID-store diagnostic**, not the real
end-to-end 10-shot run. The honest state:
- The **BBSE monitor still detects** the Allot degradation correctly (`fig_allot_monitor_auroc`).
- At **K=10 the routed repair does NOT recover** the degraded regime (−0.03 to −0.05);
  it only "does no harm" on healthy windows.
- Interim fixes (decouple recall/precision; evict stale source samples; fresh head refit
  vs `--fast` 30-iter warm-start; paid-bank-off) each helped but NONE made K=10 recover.
- The Allot degradation is **feature-level**: only full network **retrain recovers it
  (+0.10–0.20)**; a frozen linear head has ~0.10 intrinsic penalty. The IID-store upper
  bound (0.718 ≈ retrain 0.729) shows recovery is possible *in principle*, but real
  few-shot generalization does not reach it.
- **K=50 probe pending:** closes gap → budget limit; not → fundamental feature ceiling.
- Contrast CESNET's teleportation drift, which frozen few-shot repair DOES fix.
Reasons a frozen head underperforms: (i) in-distribution linear-probe gap (~0.09) →
routing; (ii) on FEATURE-LEVEL drift, the frozen embedder can't represent the post-drift
class well enough for few-shot recovery → needs retrain. The `--fast` under-convergence
is a separate real gotcha (task 43 CESNET verify) but was NOT the Allot fix.

---

## Verdict (in-distribution analysis — still correct, but see UPDATE above)

**Nothing is bugged, and Allot is not fundamentally different.** The apparent
"Allot needs routing / is different" is fully explained by two facts, neither
Allot-specific:

1. **A refit linear head on frozen embeddings is ~0.09 macro-F1 below the
   deployed model *in-distribution* (zero drift) — and this is UNIVERSAL**, not
   an Allot property. Measured, held-out, both datasets:
   | dataset (ref week, in-distribution) | deployed macro-F1 | refit-head macro-F1 | gap |
   |---|---|---|---|
   | Allot quarter (w13) | 0.716 | 0.631 | −0.085 |
   | CESNET w16 (25/cls) | 0.849 | 0.755 | −0.094 |
   This is the known **linear-probe gap**: a post-hoc linear classifier on frozen
   features underperforms the jointly-trained end-to-end head by a few points,
   even with ample in-distribution data.

2. **CESNET's benchmark starts AFTER its synchronized drift event, so it never
   evaluates in-distribution** → replace-everywhere always wins (the head only
   ever faces drifted/broken deployed predictions, which it beats).
   **Allot's eval timeline INCLUDES the un-drifted early regime** (windows before
   the ~window-23 domain event) → replace-everywhere applies the in-distribution
   linear-probe deficit to healthy classes and loses there → routing (head only
   where flagged) is the correct, thesis-consistent fix.

So routing is not a band-aid over a bug; it is the correct handling of a dataset
whose eval range includes un-drifted windows. The **drift structure is identical**
to CESNET (discrete per-class teleportations — see `fig_drift_onset_allot`,
~85% teleport / ~70% step-like), which is what actually matters for the thesis.

## What was ruled out (each tested, not assumed)

| hypothesis | test | verdict |
|---|---|---|
| Optimizer / didn't converge | reran max_iter 2000, scaled + unscaled | ruled out (converges; same 0.72–0.73) |
| Feature scaling | StandardScaler sweep | ruled out (no change) |
| Head starved of data | bank is 150/cls (CESNET median 58) | ruled out (Allot has MORE) |
| Head needs more data than 150/cls | scaling 5→120/cls: plateaus at 80 (+0.0006 to 120) | ruled out (plateau) |
| Class weighting (balanced vs micro) | balanced ≡ natural (bank already balanced) | ruled out (identical) |
| Micro-vs-macro metric artifact | head below deployed on BOTH micro and macro | ruled out |
| Wrong embedding layer | confirmed embeddings = exact 600-d input to `nn.Linear(600,K)` classifier | ruled out |
| **fp16 storage** (Allot fp16, CESNET fp32) | quantized CESNET fp32→fp16: byte-identical result | ruled out |
| Bank-size asymmetry vs CESNET | CESNET head trains on median 58/cls < Allot's 150 | ruled out (CESNET smaller, still wins) |

## Implication

- **No re-run needed to "fix a bug"** — there is none. The routing "ours" curve
  (638815/638845) is the correct primary result.
- The ~0.09 in-distribution linear-probe gap is inherent to the repair design
  (refit linear head on frozen embeddings) and affects BOTH datasets; it is
  invisible on CESNET only because that benchmark has no un-drifted eval windows.
- Honest paper framing: the maintenance mechanism **transfers** to the closed-world
  dataset; on a timeline that includes un-drifted stretches, the flag correctly
  gates repair (routing) so the linear-probe deficit never touches healthy classes.

Scripts: `scripts/analysis/diag_head_ceiling.py` (fair held-out), `diag_head_scaling.py`
(bank-size plateau), `diag_head_metric.py` (micro vs macro), `diag_fp16.py` (fp16 test).
