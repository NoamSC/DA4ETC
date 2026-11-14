# openx (QUIC), step 2025-W07

**Verdict:** data: solid | cause class (A2 rules): collateral (precision share 0.90) | external: none

Evidence: `results/anatomy/cases/quic_openx.json` (keys in brackets), written by `scripts/anatomy/c1_case_evidence.py`.
Frozen 2024-W41 model; windows 2025-W04..W06 vs W07..W09 (the post window contains the 17 Feb Google change); test split.

- F1 steps 0.68 -> 0.37 at 2025-W07; pooled recall 0.76 -> 0.67, precision 0.63 -> 0.30; recall loss only 0.09.
  [json: step.step_pre, step.step_post, window, a2.L_R, a2.prec_share]
- The W07 step is the app's own volume falling under a flat false-positive count: from W06 to W07 openx flows 2,343 -> 1,050,
  false positives 1,183 -> 1,135, precision 0.61 -> 0.39 (recall 0.77 -> 0.70). [json: weekly]
- Precision eroded earlier too: tiktok flows predicted as openx rise from 45 (W02) to 274 (W03) and 626 (W04) and stay at
  402-684 per week after; spotify contributes 188-714 per week in every week, without a step. [json: collateral.weekly_top_post]
- From W08 google-ads flows land in openx (2 in W07, 290 in W08); false positives reach 1,776 and precision 0.28.
  [json: collateral.weekly_top_post.google-ads, weekly]
- Endpoints unchanged: AS396982 78% -> 79%, AS15169 22% -> 21%. Three emergent fingerprints carry 10% of post flows and
  0.01 of the 0.09 recall loss. [json: keys.asn, a2.post_share_C, a2.contrib, keys.emergent_fingerprints]

![openx](../../figs/anatomy/cases/quic_openx.png)

External: none searched beyond the data (no dated public event checked).

Contradicted earlier claims: none (no earlier case study for this app).

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
