# nvidiagfe-services (TLS), transient dip 2022-W22..W28 (negative control)

**Verdict:** data: solid | cause class (A2 rules at the dip onset, --t 23): collateral (precision share 1.02); not a paper step
(the fitted BIC step is the upward recovery at W29, 0.86 -> 0.96, removed by the gate) | external: none

Evidence: `results/anatomy/cases/tls_nvidiagfe-services_t2022-W23.json` (dip onset, windows W20..W22 vs W23..W25) and
`results/anatomy/cases/tls_nvidiagfe-services.json` (fitted changepoint W29), both written by `scripts/anatomy/c1_case_evidence.py`.
Frozen week-16 model; 10% inference sample of the test split.

- Transient: weekly F1 0.98 (W21), 0.92 (W22), 0.65-0.78 (W23-W27), 0.90 (W28), 0.98 (W29). The protocol fit puts the step at
  the recovery, so the gated rule does not count it. [json: weekly; tls_nvidiagfe-services.json step.gated_step]
- Recall stays 0.99-1.00 in every week W22-W28; precision falls 0.98 (W21) -> 0.48 (W27) and returns to 0.97 (W29). [json: weekly]
- Other apps' flows land in the class: false positives 9 (W21), 65 (W22), 232-273 (W23-W26), 197 (W27), 59 (W28), 8 (W29);
  outlook flows are 61, 231, 245, 271, 239, 195 and 56 of them in W22-W28 (1 in W21, 2 in W29).
  [json: weekly[].FP, collateral.weekly_top_post.outlook]
- The app's own flows do not move: SNI services.gfe.nvidia.com and AS15133 100%, fingerprint a0e9f5d6 52% -> 54%; matched-pair
  recall 0.99 -> 1.00; largest input shift PPI_ROUNDTRIPS SMD +0.47 (null 0.05) with medians unchanged (BYTES 1,029 -> 1,033,
  BYTES_REV 5,390 -> 5,408). RIPEstat holder of AS15133: "EDGECAST - Edgecast Inc.".
  [json: keys, pairs.top, inputs.smd_top10, inputs.flow_stats; src: https://stat.ripe.net/data/as-overview/data.json?resource=AS15133, accessed 2026-11-05]
- Volume does not explain the dip: 423-428 app flows in W22-W23 when F1 starts falling (182 at the W27 trough). [json: weekly[].Ntrue]

![nvidiagfe-services](../../figs/anatomy/cases/tls_nvidiagfe-services_t2022-W23.png)

Contradicted earlier claims (10_nvidiagfe-services.md): (1) "the F1 dip is a measurement artifact of the volume drop ... a
small-sample estimate": recall stays ~1.00 and precision falls because outlook flows (up to 271 per week) are predicted as the app,
starting when volume was still 423-428 per week. (2) "a label-shift / application-usage fluctuation ... the BBSE correction is
designed to absorb": the dip is other apps' flows landing in the class (collateral), not the class's own prior. (3) "hosted in
NVIDIA AS15133": AS15133 is registered to Edgecast Inc.
Earlier claims confirmed: F1 0.981 / 0.649 (W27) / 0.903 / 0.984 (ours 0.98 / 0.65 / 0.90 / 0.98); SNI 100% and JA3 a0e9f5d6
dominant; byte and packet medians flat; full recovery without retraining; the W50 dip (F1 0.524; ours 0.52). Not checkable: the
cause of the volume dip, the W50 BYTES_REV shift.

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
