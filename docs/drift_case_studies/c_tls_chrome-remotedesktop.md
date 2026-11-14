# chrome-remotedesktop (TLS), step 2022-W33

**Verdict:** data: solid | cause class (A2 rules): same client and endpoint | external: none

Evidence: `results/anatomy/cases/tls_chrome-remotedesktop.json` (keys in brackets), written by `scripts/anatomy/c1_case_evidence.py`.
Frozen week-16 model; windows W30..W32 vs W33..W35; 10% inference sample of the test split.

- F1 steps 0.94 -> 0.56 at W33 (weekly 0.90 in W32, 0.56 in W33, 0.25 in W34); pooled recall 0.95 -> 0.27, precision
  0.89 -> 0.89. [json: step, weekly, window]
- Same endpoint and fingerprints: AS15169 and SNI remotedesktop-pa.googleapis.com carry 100% of flows in both windows, no
  fingerprint is emergent; flows from source-IP codes seen in both windows (24 codes; 514 / 443 flows) recall 0.96 -> 0.26.
  [json: keys, keys.emergent_fingerprints, inputs.same_source]
- The change is confined to one handshake shape. Fingerprint 59887201 (73% -> 72% of flows): first packets 611 / -212 / 64 B ->
  747 / -342 / 74 B (medians), recall 0.97 -> 0.08; 1b73862e has the same first packets and the same change (recall 1.00 -> 0.10;
  8 / 20 flows). Fingerprint ecdc979f (22% -> 21%), whose first server packets are ~1,430 B, keeps the same sizes and recall
  1.00 -> 1.00. [json: keys.by_top_key.fingerprint, pairs.top]
- Packet counts and duration unchanged (medians): PACKETS 13, PACKETS_REV 12, PPI_LEN 12, PPI_ROUNDTRIPS 3, DURATION 60.3 s; server bytes do rise
  (BYTES_REV median 2,247 -> 2,637 B; independent check, 6 Nov). [json: inputs.flow_stats]
- Partial recovery follows the mix: ecdc979f's share is 0.14-0.28 in W27-W37 and 0.38-0.61 in W38-W52 (recall ~1.00), and F1 is
  0.53-0.75 in W38-W52. [json: weekly_keys.fingerprint.ecdc979f, weekly]
- Lost flows go to google-www (63% of post flows). [json: lost_to.post]

![chrome-remotedesktop](../../figs/anatomy/cases/tls_chrome-remotedesktop.png)

External: none. (The Chrome stable update of 16 Aug 2022 named in the earlier study was fetched; the post announces 104.0.5112.101/102
(verified 6 Nov; an automated fetch misses its JavaScript-rendered body) but has no remoting content, and it is not a cause the data can test. Dropped.)

Contradicted earlier claims (05_chrome-remotedesktop.md): (1) "the client-side TLS ClientHello is byte-identical": the JA3 is
identical but the first client packet grows 611 -> 747 B in the affected fingerprints. (2) "weeks 35-52 remain in the 0.25-0.65
band": F1 reaches 0.75 (W41). (3) The reading as a server-side change for the class: flows of fingerprint ecdc979f on the same
server are unchanged; only the 611 / 212-B handshake shape changes.
Earlier claims confirmed: F1 0.901 / 0.563 / 0.249 (W32-W34); packet deltas +136 / +130 / +10 B on packets 1-3, packets 4-5
unchanged; dominant JA3 598872...; AS15169 100%; flow skeleton identical; volume roughly flat. Not checkable: the 0% / 48% / 79%
adoption of the 342-B second packet (not computed), the protobuf-field mechanism.

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
