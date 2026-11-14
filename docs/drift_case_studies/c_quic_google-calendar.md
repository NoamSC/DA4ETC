# google-calendar (QUIC), step 2025-W08

**Verdict:** data: solid | cause class (A2 rules): same client and endpoint | external: none

Evidence: `results/anatomy/cases/quic_google-calendar.json` (keys in brackets), written by `scripts/anatomy/c1_case_evidence.py`.
Frozen 2024-W41 model; windows 2025-W05..W07 vs W08..W10; test split.

- F1 steps 0.87 -> 0.32 at 2025-W08 (BIC step, loss 0.54); pooled recall 0.82 -> 0.21, precision 0.95 -> 0.59.
  Daily recall 0.86 on 16 Feb, 0.38 on 17 Feb, 0.19 on 18 Feb 2025 (UTC). [json: step.step_pre, step.step_post, window, daily]
- Same servers and clients: 100% of flows on AS15169 in both windows, no emergent fingerprint or ASN, the whole recall loss
  (0.61) is in the unchanged cell U; 128 matched (fingerprint, ASN) pairs cover 99.97% of post flows and lose 0.60 recall
  (largest pair 5b18a005: 0.69 -> 0.02). [json: a2.contrib, a2.L_R, a2.U_matched_drop, pairs, keys.emergent_fingerprints]
- The loss is on full handshakes: full (no PSK) recall 0.85 -> 0.21, resumed 0.20 -> 0.19; median server bytes in the first
  10 packets of full handshakes 8,073 -> 6,752 B, resumed 2,075 -> 2,224 B; mean server packets in the first 10: 6.69 -> 6.12.
  [json: handshake.full, handshake.resumed]
- Inputs that moved most: size8 (SMD -1.60), dir10 (+1.55), size10 (-1.30); adjacent-week null (W06 vs W07) max |SMD| 0.17
  over all 134 inputs. In 11 never-degraded apps on AS15169 and 16 on other ASNs the same three inputs moved by median
  |SMD| 0.08 / 0.10 / 0.18 (AS15169) and 0.06 each (other ASNs); none as much as google-calendar (corrected 6 Nov: the json
  stores the median signed SMD). [json: inputs.smd_top10, inputs.null_max_abs_smd, inputs.ctrl_apps]
- Where the flows go: 63% of post flows are predicted google-gstatic. False positives into google-calendar rise 3,502 -> 14,429,
  10,993 of them google-usercontent flows. [json: lost_to.post, collateral]

![google-calendar](../../figs/anatomy/cases/quic_google-calendar.png)

External: fetched https://developers.google.com/public-key-infrastructure/updates/march2025-alternate-chains (2026-11-05):
titled "March 2025 - Alternate Chains Update", "This optional feature may be useful to sites that want to serve a shorter
certificate chain"; it says nothing about Google's own front ends or February 2025, so it does not date this change. Dropped.

Contradicted earlier claims: none (no earlier case study for this app).

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
