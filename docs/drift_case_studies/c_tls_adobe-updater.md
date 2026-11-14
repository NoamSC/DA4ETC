# adobe-updater (TLS), step 2022-W35

**Verdict:** data: solid | cause class (A2 rules): same client and endpoint | external: none

Evidence: `results/anatomy/cases/tls_adobe-updater.json` (keys in brackets), written by `scripts/anatomy/c1_case_evidence.py`.
Frozen week-16 model; windows W32..W34 vs W35..W37; 10% inference sample of the test split.

- F1 steps 0.94 -> 0.31 at W35 (weekly 0.94 in W33, 0.78 in W34, 0.32 in W35, 0.22-0.40 through W52). Daily recall 0.92 on
  24 Aug and 0.36 on 25 Aug 2022, so the change starts inside W34. [json: step, weekly, daily]
- Same client and endpoint: SNI armmf.adobe.com 100%; AS16625 90% -> 89% (AS20940 the rest; RIPEstat holder of AS16625
  "AKAMAI-AS - Akamai Technologies, Inc."); fingerprint 28a2c9bd 57% -> 60%; 0.62 of the 0.63 recall loss is in cell U;
  matched-pair drop 0.62; same source-IP codes (108) recall 0.85 -> 0.23.
  [json: keys, a2.contrib, a2.U_matched_drop, inputs.same_source; src: https://stat.ripe.net/data/as-overview/data.json?resource=AS16625, accessed 2026-11-05]
- What moved: the flow end reason, "end of flow" 0.81 -> 0.36 of flows and "idle" 0.19 -> 0.64 (SMD -/+1.03; the adjacent-week
  null, W33 vs W34, is -/+0.32 because W34 already contains the onset); in 37 never-degraded apps on other ASNs the same inputs
  did not move (median SMD 0.00). Median DURATION 20.1 -> 7.1 s (same-source flows 20.1 -> 6.3 s). [json: inputs.smd_top10, inputs.flow_stats, inputs.same_source]
- Handshake and request side unchanged: first three packets 200 / -1,448 / -1,448 B in both windows, client bytes in the first
  10 packets 565 -> 565 B, BYTES 1,918 -> 2,044, PACKETS 23 -> 24; the download grows: BYTES_REV median 23,380 -> 34,691 B,
  PACKETS_REV 29 -> 35. [json: inputs.by_position_first12, inputs.flow_stats]
- Lost flows go to avast (386 of the 602 misclassified post flows) and the-weather-channel (109). [json: lost_to.post]
- microsoft-weather (service.weather.microsoft.com), whose dominant ASN is also AS16625, has its own fitted step in W35
  (0.95 -> 0.45). [json: siblings.top[microsoft-weather].fit]

![adobe-updater](../../figs/anatomy/cases/tls_adobe-updater.png)

Contradicted earlier claims (08_adobe-updater.md): (1) "the only feature that moves is DURATION ... every identity/size feature is
stable": the flow end reason moves most (SMD 1.03) and the download grows (BYTES_REV median +48%, PACKETS_REV 29 -> 35).
(2) "misclassifications scatter broadly ... no clean collision partner": 64% of the misclassified post flows go to avast.
Earlier claims confirmed: F1 0.942 / 0.783 / 0.317 (W33-W35) and a 0.2-0.4 band after; median DURATION ~20.8 -> ~7.0 s; BYTES and
PACKETS flat; JA3 28a2c9bd ~0.57 flat; top DST_ASN 16625 ~0.9; volume does not collapse. Not checkable: the Adobe release dates
(Aug 9, Sep 9 2022), not fetched.

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
