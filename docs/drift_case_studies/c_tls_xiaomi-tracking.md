# xiaomi-tracking (TLS), step 2022-W26

**Verdict:** data: solid | cause class (A2 rules): endpoint / CDN move (endpoint share 0.88, client 0.13) | external: none (ASN holders only)

Evidence: `results/anatomy/cases/tls_xiaomi-tracking.json` (keys in brackets), written by `scripts/anatomy/c1_case_evidence.py`.
Frozen week-16 model; windows W23..W25 vs W26..W28; 10% inference sample of the test split.

- F1 steps 0.99 -> 0.01 at W26 (weekly 0.99 in W25, 0.16 in W26, 0.00 in every week W27-W52). Daily recall 1.00 on 26 Jun,
  0.45 on 27 Jun, 0.00 on 28 Jun 2022; recall stays 0.97-1.00 on 20-26 Jun, across the dataset-wide change of 22 Jun.
  [json: step, weekly, daily; repo: results/anatomy/a4c_day_onset.md]
- The destination ASN changes: AS8069 carries 100% of flows in W16-W25, 9% in W26, 0% after; AS20940 91% in W26 and >= 97%
  in W27-W52. RIPEstat holders: AS8069 "MICROSOFT-CORP-MSN-AS-BLOCK - Microsoft Corporation", AS20940 "AKAMAI-ASN1 Akamai
  International B.V.". [json: weekly_keys.asn; src: https://stat.ripe.net/data/as-overview/data.json?resource=AS8069 and ...=AS20940, accessed 2026-11-05]
- Recall follows the ASN: post-window flows still on AS8069 (17) recall 1.00, on AS20940 (440) 0.00. [json: keys.asn.post]
- A new client fingerprint arrives too: c67e9dc2 (emergent, 23% of post flows, recall 0.00); the old fingerprints also fail on
  the new ASN (9b02ebd3 1.00 -> 0.13, d8c87b9b 0.99 -> 0.01). Recall-loss cells: E 0.71, B (both new) 0.24 of 0.95.
  [json: keys.fingerprint, keys.emergent_fingerprints, a2.contrib, a2.L_R]
- Same client fingerprint, different server reply: d8c87b9b 3rd packet median -250 -> -1,200 B, server bytes in the first
  10 packets 2,443 -> 3,835 B; BYTES_REV median 4,189 -> 5,226 B; PPI_ROUNDTRIPS 3 -> 3. [json: keys.by_top_key.fingerprint, inputs.flow_stats]
- The sibling xiaomi-accounts (api.account.xiaomi.com, same pre-window ASN) keeps F1 0.99 -> 1.00. [json: siblings.top]

![xiaomi-tracking](../../figs/anatomy/cases/tls_xiaomi-tracking.png)

Contradicted earlier claims (04_xiaomi-tracking.md): the verdict "mixed server+client co-shift": under the A2 rules the class
is endpoint; the new fingerprint accounts for 0.125 of the recall loss and old fingerprints on the new ASN for the rest. A second
emergent fingerprint (cad0d992, 1% of post flows, recall 0) also appears (independent check, 6 Nov).
Earlier claims confirmed: F1 0.995 / 0.989 / 0.163 / 0.000 pattern (ours 0.99 / 0.99 / 0.16 / 0.00 for W24-W27); AS8069 ->
AS20940 with W26 split 8.4% / 91.6% (ours 9% / 91%); volume halves then recovers with F1 at 0 (Ntrue 394 -> 81 -> 529 in W25 /
W27 / W44); dominant JA3 9b02ebd3 65% -> ~20% (ours 67% -> 24%); new JA3 c67e9dc2 absent before; larger server reply for a fixed
fingerprint (direction); round trips 3 unchanged. Not checkable: paired-IP byte values (4,189 -> 6,408 B), the 1.3 kB mode of
c67e9dc2, first-record shares (56.6% -> 32.8%), the 3-service placebo sweep, "Azure" (the holder is a Microsoft block).

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
