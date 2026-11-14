# firefox-settings (TLS), step 2022-W44

**Verdict:** data: solid | cause class (A2 rules): endpoint / CDN move (new ASN carries 100% of the recall loss) | external: none

Evidence: `results/anatomy/cases/tls_firefox-settings.json` (keys in brackets), written by `scripts/anatomy/c1_case_evidence.py`.
Frozen week-16 model; windows W41..W43 vs W44..W46; 10% inference sample of the test split.

- F1 steps 0.86 -> 0.01 at W44 (weekly 0.80 in W42, 0.47 in W43, 0.00 in W44, <= 0.01 through W52). Daily recall 0.88 on
  24 Oct, 0.55 on 25 Oct, 0.00 on 26 Oct 2022. [json: step, weekly, daily]
- The destination ASN changes: AS16509 carries >= 98% of flows in every week W16-W40; AS3766 carries 19% (W41), 60% (W43), 100% (W44-W48).
  RIPEstat holders: AS16509 "AMAZON-02 - Amazon.com, Inc.", AS3766 "SSC-299-Z-3766 - Shared Services Canada" (today's registry
  entry for the 2022 DST_ASN; do not read it as the actual host).
  [json: weekly_keys.asn; src: https://stat.ripe.net/data/as-overview/data.json?resource=AS16509 and ...=AS3766, accessed 2026-11-05]
- Recall follows the ASN inside the same week: W43 flows on AS16509 recall 0.88 (231 flows), on AS3766 0.00 (341); W41
  0.80 vs 0.00. All post flows are in the new-ASN cell E (share 1.00 of the recall loss). [json: weekly_keys.asn, a2.contrib, a2.shares]
- Not a client change: no emergent fingerprint; the three largest post fingerprints (4b0fa736, fb0aa01a, 579ccef3) had W42
  recall 0.77-0.96 and W44 recall 0.00. [json: keys.emergent_fingerprints, weekly_keys.fingerprint]
- The server side of the handshake differs between the ASNs for the same client fingerprint: fb0aa01a, 4th packet median
  -1,036 B and 5,114 B server bytes in the first 10 packets (pre window) vs -621 B and 3,809 B (post); AS3766 flows already show
  -621 B / 3,809 B in the pre window. Flow level: BYTES_REV median 5,410 -> 5,138 B, p90 18,392 -> 35,929 B; PPI_LEN 9 -> 15.
  [json: keys.by_top_key, inputs.flow_stats]
- Lost flows go to snapchat (30% of post flows), mozilla-telemetry (17%), tiktok (16%), spotify (11%). [json: lost_to.post]

![firefox-settings](../../figs/anatomy/cases/tls_firefox-settings.png)

External: Bugzilla 1795710 (fetched 2026-11-05) exists; comment 27 (2022-10-26) says "On Oct 25, Remote Settings saw a spike in
requests for attachments in the security_state/intermediates collection" and attributes it to a client bug (bug 1730026); it does
not mention an endpoint or hosting change. Not used as evidence for the cause.

Contradicted earlier claims (02_firefox-settings.md): (1) "the client TLS_JA3 also flips across w43->44 (concurrent Firefox
client-version change)": no fingerprint is emergent and the same top fingerprints carry the post flows. (2) Bugzilla 1795710 as an
external anchor of the server migration / heavier download tail: the bug attributes the 25 Oct spike to a client bug and names
no endpoint change.
Earlier claims confirmed: weekly F1 0.711 / 0.801 / 0.472 / 0.000 (W41-W44); AS16509 -> AS3766 with W43 split; w43 AWS flows
behave like w42 (recall); request side flat (BYTES 1,454 -> 1,555); download growth in the tail only (median flat, p90 up; our
windows 18.4 -> 35.9 KB, not 13 -> 49 KB). Not checkable: "SSC serves larger CRLite/intermediates blobs", the 140 paired source
IPs in w43, the placebo sweep percentile.

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
