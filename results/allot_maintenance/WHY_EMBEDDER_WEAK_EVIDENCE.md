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

## Separability-over-time result
<!-- AUTO-FILLED WHEN 639652 COMPLETES -->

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
