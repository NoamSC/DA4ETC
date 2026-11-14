# google-ads (QUIC), step 2025-W08

**Verdict:** data: solid | cause class (A2 rules): same client and endpoint (precision share 0.46, below the 0.6 collateral cut) | external: none

Evidence: `results/anatomy/cases/quic_google-ads.json` (keys in brackets), written by `scripts/anatomy/c1_case_evidence.py`.
Frozen 2024-W41 model; windows 2025-W05..W07 vs W08..W10; test split.

- F1 steps 0.84 -> 0.46 at 2025-W08; pooled recall 0.86 -> 0.47, precision 0.87 -> 0.51. Daily recall 0.92 / 0.91 on 15 / 16 Feb,
  0.60 on 17 Feb, 0.49 on 18 Feb 2025 (UTC). [json: step.step_pre, step.step_post, window, daily, a2.prec_share]
- Same servers and clients: AS15169 carries 100% of flows in both windows, no emergent fingerprint or ASN, the whole recall loss
  (0.39) is in cell U; 138 matched pairs cover 99.95% of post flows, pre-weighted recall drop 0.30 (5b18a005 0.92 -> 0.17,
  b8cf37c8 0.96 -> 0.64, 7f6c050b 0.66 -> 0.66). [json: a2.contrib, a2.U_matched_drop, pairs.top]
- Full handshakes fail, resumed do not: full recall 0.94 -> 0.42, resumed 0.69 -> 0.75; median server bytes in the first 10
  packets, full 5,875 -> 4,949 B, resumed 2,368 -> 2,378 B. The full-handshake share of flows rises 0.68 -> 0.84.
  [json: handshake.full, handshake.resumed]
- Inputs that moved most on full handshakes: dir7 (SMD +1.95), size6 (-0.97), size7 (-0.93); on all flows dir7 +1.18 against an
  adjacent-week null of -0.12 (null max |SMD| 0.35). [json: handshake.full.smd_top5, inputs.smd_top10, inputs.null_max_abs_smd]
- The precision half: false positives into google-ads rise 36,812 -> 89,199 (youtube 29,619, google-www 10,966,
  google-authentication 10,290). Other tenants on the same ASN (interpretation, not measured: they terminate their own TLS) keep F1: snapchat 0.98 -> 0.98,
  spotify 0.91 -> 0.92. [json: collateral, siblings.top]

![google-ads](../../figs/anatomy/cases/quic_google-ads.png)

External: none found that dates the change (the Google Trust Services alternate-chains page, fetched 2026-11-05, is titled
"March 2025" and does not mention Google's front ends; see c_quic_google-calendar.md).

Contradicted earlier claims: none (no earlier case study for this app).

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
