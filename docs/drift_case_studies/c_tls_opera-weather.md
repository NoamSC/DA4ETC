# opera-weather (TLS), change at 2022-W25 (descriptive run, --t 25)

**Verdict:** data: mixed (the request change is clear, but the app is not eligible for the protocol fit: 13 weeks with >= 30
flows, < 15, and it disappears after W26) | cause class (A2 rules at t = W25): same client and endpoint | external: none

Evidence: `results/anatomy/cases/tls_opera-weather_t2022-W25.json` (keys in brackets), written by `scripts/anatomy/c1_case_evidence.py`.
Frozen week-16 model; windows W22..W24 vs W25..W27 (W27 has no flows); 10% inference sample of the test split.

- Weekly F1 0.88 (W24) -> 0.37 (W25) -> 0.06 (W26); app flows 278 -> 252 -> 27, then 0 in W27-W28 and <= 52 per week after.
  [json: weekly, step.eligible, step.n_present_weeks]
- Daily recall 0.71 on 20 Jun, 0.18 on 21 Jun, 0.00 on 22 Jun 2022: the drop starts one day before the dataset-wide change, which
  shows on 22 Jun (p99 packets per flow 269 on 21 Jun, 544 on 22 Jun). [json: daily; repo: results/anatomy/a4c_day_onset.md]
- Same client and endpoint: AS39832 and SNI weather.opera-api.com carry 99.9% / 99.6% of flows (pre / post; one flow on AS21837); fingerprint cd08e314 75% -> 71%; 0.58 of
  the 0.59 recall loss is in cell U; matched pair cd08e314 recall 0.82 -> 0.21. [json: keys, a2.contrib, a2.L_R, pairs.top]
- The request splits: median 5th packet (client) 573 -> 92 B and the 6th packet changes from server -688 B to client +380 B;
  PPI_LEN 8 -> 12, PACKETS 10 -> 13, PACKETS_REV 11 -> 16; BYTES_REV 4,352 -> 4,523 B. [json: inputs.by_position_first12, inputs.flow_stats]
- The Opera siblings on AS39832 move in the same weeks: F1 in W24 -> W25 opera-autoupdate 0.88 -> 0.75, opera-speeddial
  0.92 -> 0.72, opera-sitecheck 0.93 -> 0.72 (sitecheck's fitted step is W25); their flows fall about 2-3x from W25 to W26 (504 -> 157,
  304 -> 113, 261 -> 107). 41% of opera-weather's post flows are predicted opera-autoupdate.
  [json: siblings.top[].weekly, siblings.top[].fit, lost_to.post]

![opera-weather](../../figs/anatomy/cases/tls_opera-weather_t2022-W25.png)

External: the Opera 88 changelog (https://blogs.opera.com/desktop/changelog-for-88/, fetched 2026-11-05) lists stable builds
"88.0.4412.40 - 2022-06-13" and "88.0.4412.53 - 2022-06-23"; its only weather item is "DNA-99427 AccuWeather should be spelled
with capital W". Nothing links a build to the widget's requests, and the 23 Jun build postdates the 21 Jun onset. Dropped.

Contradicted earlier claims (06_opera-weather.md): (1) "Opera 88 rollout ... re-plumbing how the widget talks to its API" as the
external cause: the changelog has no such item and the build nearest the onset ships two days after it.
Earlier claims confirmed: F1 0.880 / 0.373 / 0.059 (W24-W26); F1 falls while volume is still healthy (252 flows in W25); single
~573-B request replaced by ~92 B + ~390 B; PPI_LEN 8 -> 12; DST_ASN 39832 and JA3 cd08e31... stable; server response ~4.4 KB
unchanged; Opera-wide volume dip from W26; release dates 8 / 13 / 23 Jun. Not checkable: per-week PPI_ROUNDTRIPS 3 -> 4 by W26
(27 flows), the 68% / 22% / 5% pattern shares.

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
