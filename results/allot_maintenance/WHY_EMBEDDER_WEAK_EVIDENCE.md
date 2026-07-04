# Why is the frozen embedder weak on the closed-world degraded regime? — evidence

*2026-07-04. Question: is it a DATA problem (fixable) or a fundamental limit? Assembling
evidence for the continuation. Jobs in flight: 639646 (diverse-embedder train) → 639653
(its probe); 639652 (separability-over-time, Allot vs CESNET).*

## The core finding so far (clean, replaces the contaminated 0.718 diagnostic)
A full-supervised, **transductive oracle linear probe** on the frozen embeddings of the
degraded windows (disjoint 60/40 split, converged LR), averaged over degraded windows:

| | linear-probe | deployed | retrain | probe−deployed | probe−retrain |
|---|---|---|---|---|---|
| quarter | 0.616 | 0.564 | 0.669 | **+0.052** | **−0.054** |
| early | 0.631 | 0.578 | 0.672 | **+0.053** | **−0.041** |

Reading: a linear head on the frozen features recovers **~half** the recoverable gap
(+0.05 of the ~+0.10 retrain headroom) but falls ~0.05 short of retrain. So the frozen
features are **partially** informative — not useless, not sufficient. And our K=10
few-shot repair gets −0.03/−0.04, i.e. it captures **none** of the +0.05 linear-head
headroom → a real debuggable gap on the repair side, on top of the embedder limit.

## What the embedder was trained on (CORRECTED — earlier "20–34/class" was an arithmetic error)
- Quarter embedder: **~6.9M rows, ~17,000 labeled samples/class median** — plenty of data.
- BUT from **7 consecutive hourly chunks of ONE day** (Sept 14, 2024, 07:00–13:00);
  early = 6 chunks of Sept 5, 2024. `window_frac=0.02` = 2% of the *timeline* (9 chunks),
  NOT 2% of the flows.
- Degraded windows are **Feb/Mar 2025 (domain_2/3), 5–6 months later.**
- **Zero new classes** in the degraded windows (same apps, shifted features → pure
  feature drift, not out-of-vocabulary).
- 5 days (197 chunks, domain_0+1) of source data existed; the embedder used 7 of them.

⇒ Leading hypothesis: **temporal-DIVERSITY problem, not quantity.** The embedder saw
plenty of data but from a single day, so its features are day-specific and don't track
5–6 months of drift.

## The two decisive tests in flight
1. **Diversity test (639646 → 639653):** retrain a quarter embedder on the SAME ~7M-row
   quantity but spread across ~5 days (window-frac 0.14, all Sept-2024 source, chunks
   130–195 ≤ 197 so NO drift leakage), then oracle-probe the degraded windows.
   - diverse-probe **≫ 0.616** → temporal-diversity DATA problem, FIXABLE (train the
     deployed embedder on diverse data → generalizes through drift). Actionable paper point.
   - diverse-probe **≈ 0.616** → the Sept→Feb/Mar shift is a genuine DOMAIN GAP no
     source-domain data closes; you need target-domain data (retrain). Deeper limit.
2. **Separability-over-time (639652):** transductive oracle probe per forward
   window/week, closed-world panels vs CESNET (W1/W16). The KILLER contrast:
   - If CESNET's frozen embedder KEEPS high oracle-probe across weeks (in-manifold
     teleportation drift) while the closed-world embedder's probe COLLAPSES at the
     domain boundary (window 23) → explains WHY the mechanism works on CESNET and not
     here, and frames it as an embedder-generalization (data) difference.
   - [RESULT PENDING — folded in below when 639652 lands]

## Separability-over-time result — THE SMOKING GUN (639652)
Transductive oracle linear-probe macro-F1 (best a linear head can do on the frozen
features) vs the deployed head, per window/week. The decisive column is **probe −
deployed** = the headroom a refit linear head has to recover:

| dataset | oracle-probe (near→far) | deployed (near→far) | **probe − deployed** |
|---|---|---|---|
| **CESNET W16** | 0.836 → 0.799 (holds!) | 0.804 → 0.621 | **+0.129** |
| **CESNET W1** | 0.796 → 0.759 (holds!) | 0.763 → 0.401 | **+0.296** |
| CW early | 0.683 → 0.644 | 0.734 → 0.590 | **+0.013** |
| CW quarter | 0.719 → 0.639 | 0.754 → 0.568 | **+0.035** |

**This explains everything.** On CESNET the frozen embedder keeps the classes
**linearly separable at ~0.80 across the whole year**, FAR above the decaying deployed
head (+0.13 to +0.30 headroom) — so a refit linear head recovers the drift and the
repair works. On the closed-world set the frozen embedder's oracle separability is only
**~0.64–0.72 and barely above (or even BELOW) its own deployed head** (+0.01 to +0.035)
— **there is almost no headroom for a linear head to recover.** The closed-world latent
space is simply not linearly informative enough; a linear head is no better than the
already-broken deployed head. Note: near-source the CW oracle-probe is even *below*
deployed (early 0.683 vs 0.734) — the frozen features are weaker than what the
end-to-end head extracts, even in-distribution.

## Why is the CESNET embedder strong and the closed-world one weak? — the DATA lead
- **CESNET source model: 7 DAYS of traffic, 100 epochs** (`week_16` train.parquet = a
  full week).
- **Closed-world source model: 7 HOURS of ONE day, 30 epochs** (7 hourly chunks).
- Same architecture. The CESNET embedder saw ~24× more wall-clock time span and 3× more
  epochs → learned a robust, generalizable, linearly-separable representation. The
  closed-world embedder saw a single-day snapshot → a weak, day-specific representation
  that isn't linearly separable enough for a head to exploit.
- This is the **data-diversity hypothesis, now with a concrete mechanism**: it's not the
  *count* of samples (~17k/class either way) but the temporal SPAN and training budget.
- **The diversity test (639646→639653) is the direct confirmation:** if training the
  closed-world embedder on ~5 days (same quantity, more span) lifts its oracle-probe
  toward CESNET-like levels (~0.80, above deployed), then it's a fixable data/training
  problem and the whole cheap monitor+repair should then work here too.

## For the continuation — the decision tree
- diverse-probe ≫ frozen AND CESNET-embedder holds while CW-embedder collapses
  → **data/diversity problem, fixable**: the closed-world deployment embedder was
  under-trained on temporal diversity; a diverse-trained embedder + our monitor +
  few-shot repair should then work like CESNET. Strongest, most actionable outcome.
- diverse-probe ≈ frozen → **domain gap is real**: source-domain data can't span the
  drift; the honest story is "detect label-free, retrain when feature-level" (current
  paper framing). Still valid; the monitor is the contribution.
- Either way, the repair-side gap (K=10 captures 0 of the +0.05 linear headroom) is a
  SEPARATE debuggable issue (stale-bank pollution / few-shot generalization) worth a
  targeted fix regardless.
