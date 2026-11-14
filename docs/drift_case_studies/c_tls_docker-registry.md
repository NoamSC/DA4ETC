# docker-registry (TLS), step 2022-W27

**Verdict:** data: solid | cause class (A2 rules): same client and endpoint | external: none

Evidence: `results/anatomy/cases/tls_docker-registry.json` (keys in brackets), written by `scripts/anatomy/c1_case_evidence.py`.
Frozen week-16 model; windows W24..W26 vs W27..W29; 10% inference sample of the test split.

- F1 steps 0.99 -> 0.04 at W27; pooled recall 1.00 -> 0.03, precision 1.00 -> 0.89. Daily recall 1.00 on 3 Jul, 0.41 on
  4 Jul, 0.04 on 5 Jul 2022. [json: step, window, daily]
- Same servers and clients: AS14618 and SNI registry-1.docker.io carry 100% of flows in both windows; 0.91 of the 0.97 recall
  loss is in the unchanged cell U; matched pairs (91% of post flows) all fail (8269c5d3: 1.00 -> 0.03); flows from source-IP
  codes seen in both windows (33 codes; 1,655 / 1,887 flows) recall 1.00 -> 0.03. [json: a2.contrib, a2.L_R, pairs, inputs.same_source]
- The server's first reply changed: median 2nd packet -1,448 -> -96 B, 5th packet from client +126 B to server -338 B (server
  share at position 5: 0.16 -> 0.98); server bytes in the first 10 packets 4,600 -> 2,639 B. Largest input shifts phist_dst_size0
  +10.0 and size2 -9.6 SMD against an adjacent-week null max of 0.40. [json: inputs.by_position_first12, inputs.flow_stats, inputs.smd_top10]
- Flow totals: PACKETS 13 -> 16 and PACKETS_REV 11 -> 16 (medians); BYTES 3,536 -> 3,596, BYTES_REV 6,756 -> 6,886,
  DURATION 0.5 s and PPI_ROUNDTRIPS 3 unchanged. [json: inputs.flow_stats]
- Sibling auth host: docker-authentication (auth.docker.io, same AS14618) falls from 424 flows (W26) to 37 (W27) and 1 (W28).
  [json: siblings.top[docker-authentication].weekly]
- Lost flows go to adobe-notifications (55% of post flows) and zotero (42%); zotero, on the same ASN, has its own step in W27
  (fit 0.94 -> 0.67), which A2 classifies as collateral. [json: lost_to.post, siblings.top[zotero].fit; repo: results/anatomy/a2_taxonomy.json]

![docker-registry](../../figs/anatomy/cases/tls_docker-registry.png)

External: docker/hub-feedback #2254 (fetched 2026-11-05, opened 3 Jul 2022) reports "After upgrading a system of mine I get an
empty No Content response from auth.docker.io"; the reporter closed it the same day ("The problem seems to have been resolved
today"), no Docker reply. It does not support a lasting server change on 4 Jul. A web search for a Docker Hub incident in July 2022
found nothing. Dropped.

Contradicted earlier claims (03_docker-registry.md): (1) #2254 "places an auth.docker.io behavior change exactly on the week-27
boundary": it is a single user's issue after a local upgrade, resolved the same day, and our recall is still 1.00 on 3 Jul.
(2) "the number of packets folded into the middle of each flow": the change starts at the server's first reply (packet 2
1,448 -> 96 B), not mid-flow.
Earlier claims confirmed: weekly F1 0.998 -> 0.136 -> 0.020 (ours 1.00 / 0.14 / 0.02); dominant JA3 8269c5d3 in both weeks;
PACKETS / PACKETS_REV up by 3-5, BYTES, BYTES_REV, DURATION, round trips flat; volume flat; same clients fail; docker-authentication
volume collapses the same week. Not checkable: per-IP packet gains (+4 / +5), the auth-token fold mechanism; the "F1 lags one
week" note rests on 1 flow in W28.

Independent re-derivation from raw data (separate code, 6 Nov 2026): claims confirmed; fixes marked "6 Nov" above.
