# eset-edtd (TLS), step 2022-W26 (negative control candidate)

**Verdict:** data: solid | cause class (A2 rules): same client and endpoint, not collateral (precision share 0.01); the drop
starts on 22 Jun 2022 and is carried by an input that moved on the same ASN in never-degraded apps | external: none

Evidence: `results/anatomy/cases/tls_eset-edtd.json` (keys in brackets), written by `scripts/anatomy/c1_case_evidence.py`.
Frozen week-16 model; windows W23..W25 vs W26..W28; 10% inference sample of the test split.

- F1 steps 0.74 -> 0.12 at W26 (weekly 0.88 in W24, 0.56 in W25, 0.16 in W26, 0.04-0.19 through W52); pooled recall
  0.65 -> 0.08, precision 1.00 -> 0.96. [json: step, weekly, window, a2.prec_share]
- Daily recall 0.77 on 21 Jun, 0.43 on 22 Jun, 0.12 on 23 Jun 2022, the day the dataset-wide flow-size change starts.
  [json: daily; repo: results/anatomy/a4c_day_onset.md]
- The first packets and flow totals do not move: medians of packets 1-9 identical (packet 10: -576 -> -529 B); BYTES 825, BYTES_REV 3,999, PACKETS 8,
  PACKETS_REV 8 in both windows; AS8075 100% (RIPEstat holder "MICROSOFT-CORP-MSN-AS-BLOCK - Microsoft Corporation");
  fingerprint d304da12 74% -> 70%. [json: inputs.by_position_first12, inputs.flow_stats, keys; src: https://stat.ripe.net/data/as-overview/data.json?resource=AS8075, accessed 2026-11-05]
- What moved is the whole-flow server packet-size histogram: phist_dst_size7 mean 1.20 -> 2.01 (SMD +2.72) and phist_dst_ipt0
  (+1.64). Of the two never-degraded apps on AS8075, only microsoft-diagnostic moved the same way (SMD +2.91, +2.58;
  microsoft-defender -0.00, -0.00; verified 6 Nov, the earlier "median of the two" hid this), so the same-ASN control is one app; 34 never-degraded apps on other ASNs did not (+0.06, +0.09). The adjacent-week null (W24 vs W25) is +1.62, since W25
  contains 22 Jun. [json: inputs.smd_top10, inputs.ctrl_apps]
- The A2 packet-feature shift test passes only narrowly: AUC 0.66 vs the 0.65 floor (adjacent-week null 0.54; independent
  check, 6 Nov), so the class rests on a marginal test.
- Lost flows go to eset-ts: 62% of post flows (16% before). [json: lost_to]
- Other apps on AS8075 step at W25-W26: microsoft-settings (W25, 0.98 -> 0.55), teams (W26, 0.91 -> 0.49), microsoft-update
  (W26, 0.98 -> 0.73), teamviewer-client (W26, 0.83 -> 0.05). [json: siblings.top[].fit]

![eset-edtd](../../figs/anatomy/cases/tls_eset-edtd.png)

Contradicted earlier claims (11_eset-edtd.md): (1) "every raw feature is byte-flat ... nothing physical changes / no covariate
shift": a model input (server packet-size histogram) moves by SMD 2.7, and moves on the same ASN in apps that do not degrade.
(2) "the onset is a mixture crossing ... the source model's decision boundary drifting": the model is frozen and recall drops
within one day, 22 Jun. (3) "all in ESET's network (DST_ASN 8075)": AS8075 is registered to Microsoft. (4) Label collision as the
cause (and the pre-registered expectation collateral / unexplained): recall-driven, precision share 0.01.
Earlier claims confirmed: F1 0.885 / 0.557 / 0.161 (W24-W26) and a ~0.1-0.2 band after; Ntrue stable (~1,000-1,250); medians
BYTES 825, BYTES_REV 3,999, PACKETS 8, PPI_LEN 7, DURATION 0.1 s flat; top JA3 d304da12 ~0.72-0.74; flows land in eset-ts (62.6%
in w26; ours 62% pooled); eset-ts and eset-esa slip in the same window (F1 0.94 -> 0.72, 0.97 -> 0.89). Not checkable: the shared
JA3 of eset-edf / eset-ts (sibling fingerprints not computed).

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
