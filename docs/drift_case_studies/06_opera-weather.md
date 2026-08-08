## Rank 6 - opera-weather  
**Verdict: RELIABLE core (write-up corrected).**  SNI `weather.opera-api.com`.  Jump: week 25 (2022-06-20..26).

### What it is
`weather.opera-api.com` is the backend for the Opera desktop browser's built-in weather widget (an AccuWeather-backed forecast panel on the browser's start page). Traffic is short TLS flows from Opera clients polling the widget API. It is the 6th-ranked per-class drift event in the CESNET-TLS-Year22 isolation study (class index 122 of 180).

### When & how much
The per-class F1 collapses at **dataset week 25**: 0.880 (w24) -> **0.373 (w25)** -> 0.059 (w26), and stays near zero thereafter.

The load-bearing observation is that **F1 fell while the flow volume was still healthy.** In week 24 there were 7011 opera-weather flows; in week 25 there were 5670 (only -19%), yet F1 had already more than halved. The large volume drop lags by a full week (517 flows in w26). So this is not a volume-collapse-driven metric artifact: the model was already mis-classifying week-25 flows while plenty of them were still present. The subsequent volume decline is a *separate* signal (see caveats) and is not what drives the w25 F1 fall.

![opera-weather](./opera-weather.png)

### Raw evidence
Raw-packet forensics show the endpoint, CDN, and TLS fingerprint are all unchanged across the jump. The only thing that changes is the **shape of the client request**: a single ~573 B client->server request is replaced by a pair of smaller requests (~92 B then ~390 B) plus one extra application round-trip. The server's weather-JSON response size is essentially unchanged.

| Signal | w24 (before) | w25 (transition) | w26 (after) | Changed? |
|---|---|---|---|---|
| Flows (train.parquet) | 7011 | 5670 | 517 | volume drop **lags** to w26 |
| per-class F1 | 0.880 | 0.373 | 0.059 | **falls at w25** |
| Request pattern: single ~573 B | 68% | 22% | 5% | **replaced** |
| Request pattern: 92 B + ~390 B pair | 0% | 50% | 68% | **new pattern adopted** |
| Median PPI_LEN (packets/flow) | 8 | 12 | 13 | +~1 client packet (extra round-trip) |
| Median PPI_ROUNDTRIPS | 3 | 3 | 4 | rises by w26 |
| Server response (median BYTES_REV) | ~4351 | ~4508 | ~4579 | **unchanged** (same AccuWeather JSON) |
| DST_ASN | 39832 | 39832 | 39832 | **stable** (no endpoint/CDN move) |
| TLS_JA3 | cd08e31… | cd08e31… | cd08e31… | **stable** (no TLS/client-lib change) |

(Adoption fractions are recomputed from WEEK-2022-{24,25,26}/train.parquet by classifying each flow's client->server data-packet sequence after the TLS handshake prefix. A residual ~28% "other" bucket, e.g. cached/short flows, is not shown; the single vs pair split among classified flows moves monotonically in the direction above.)

Alongside the size split, the new pattern replaces the long idle gap between the client's single request and the response with back-to-back inter-packet times for the two sequential requests, consistent with one combined call being decomposed into two dependent calls.

### External cause
Opera 88 desktop rollout. The first Opera 88 stable release shipped on **June 8, 2022** (88.0.4412.27), followed by **88.0.4412.40 on June 13** and **88.0.4412.53 on June 23** — all landing inside or immediately before dataset week 25 (2022-06-20..26). Opera's own changelog for 88 (https://blogs.opera.com/desktop/changelog-for-88/) confirms the start-page weather widget is AccuWeather-backed. The timing and the request-only nature of the change (same endpoint, same server response, same TLS fingerprint) are consistent with the 88 rollout re-plumbing how the widget talks to its API.

### Physical nature
The widget's API interaction was re-plumbed from **one combined request into two sequential requests**. Where the old client sent a single ~573 B call and waited for the forecast JSON, the new client sends a small ~92 B request first (plausibly a metadata/handshake/parameter call) and then a ~390 B request (the forecast query), adding one client packet and one application round-trip. The endpoint (ASN 39832), the TLS client fingerprint (JA3 cd08e31…), and the AccuWeather response payload (~4.4 KB) are all identical before and after — only the *request cadence* changed, which is exactly the packet-size/timing structure the flow-level classifier keys on, so its learned representation for this class breaks.

### Reliability & caveats
Three corrections were applied to the original write-up (all critic-flagged):

1. **Release date fix.** The first Opera 88 stable is **June 8, 2022, not June 9.**
2. **Dropped ticket as causal evidence.** Opera ticket DNA-99427 is a cosmetic "spell AccuWeather with a capital W" string fix, **not** an endpoint or protocol change. It is therefore *not* cited as causal evidence for the request-pattern change; at most it is weak corroboration that the widget is AccuWeather-backed.
3. **Volume-dip confound acknowledged.** There is a concurrent Opera-wide / network-wide flow-volume dip around weeks 26-27 (opera-weather drops to ~517 then ~20-40 flows/week). This confounds the *volume* drop, so the volume signal is **not** treated as clean evidence for this drift. The discriminating, clean evidence is the **F1 fall at week 25 while volume was still healthy**, together with the request-pattern split that is visible entirely within the surviving flows.
