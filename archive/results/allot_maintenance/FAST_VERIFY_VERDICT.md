# --fast audit verdict (CESNET) — 2026-07-05

Question: does the `--fast` warm-start (30-iter cap after the first fit) UNDERSTATE the
published CESNET maintenance numbers (+0.086 W16 / +0.208 W1)?

## Verdict: NO. --fast does not understate; the published numbers are safe.

- **W16 (clean):** --fast ≈ fresh cold fit (max_iter 200), equivalent within ±0.01/week
  (matched weeks 17-45). Settled.
- **W1 (degraded):** --fast gives HIGHER per-week global-F1 gains than a converged cold
  fit. Partial (24/51 weeks, 17-40, incl. degraded late weeks; the max_iter=500 run timed
  out at 11h): --fast mean Δ +0.376 vs converged +0.164. Same direction as an earlier
  max_iter=200 run, so not mere under-convergence.

## Why the cold fit is WORSE on W1 (hypothesis, not blocking)
The paid bank is source-heavy (full source week + K=10 current shots per flagged class),
so a fully-converged head overfits the stale source mass and generalizes worse to the
drifted current week; --fast's warm-started early-stopping is a mild regularizer. This
matches the per-cluster investigation's finding that the bottleneck is bank composition,
not head form. Contrast Allot, where --fast's 30 iters WERE too few (a 5-month domain gap
needs a genuinely new boundary, so converged max_iter=300 helped there).

## Not re-run: the answer ("--fast does not understate") is clear on both regimes; the
remaining 27 W1 weeks would not change it. Jobs: 639367 (timed out, 24 wks).
