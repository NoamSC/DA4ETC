## Rank 8 - adobe-updater  
**Verdict: RELIABLE data / WEAK external.**  SNI `armmf.adobe.com`.  Jump: week 35 (2022-08-29..09-04).

### What it is
`adobe-updater` is the Adobe Acrobat/Reader Manager (ARM) update-manifest client. Every flow in the class contacts a single host, `armmf.adobe.com` (Adobe Reader Manager, `armmf` = *A*dobe *R*eader *M*anager *M*ani*f*est), to poll for update descriptors. It is a narrow, machine-generated traffic class: one SNI, one dominant TLS fingerprint, one destination network. That makes it a clean subject for asking *what actually changed* when its classifier accuracy fell.

### When & how much
The per-class F1 is high and stable through summer, then drops at dataset week 35 (calendar 2022-08-29 to 09-04):

| week | F1 |
|------|-----|
| w33  | 0.942 |
| w34  | 0.783 |
| w35  | 0.317 |

After week 35 the class does not recover but also does not go to zero: it settles into a noisy ~0.2-0.4 band for the rest of the year (w36 0.355, w37 0.316, w38 0.281, ...). This is a **partial** degradation, not a total collapse, which already distinguishes it from clean twin-collision cases.

### Raw evidence
The striking finding is that almost nothing about the traffic changes across the onset. Comparing week 33 (pre) to week 35 (post), the **only** feature that moves is the flow **DURATION** - sessions became roughly 3x shorter/faster. Volume actually *rises*, and every identity/size feature is stable:

| feature | w33 (pre) | w34 | w35 (post) | moves? |
|---------|-----------|-----|------------|--------|
| **median DURATION** | **20.78 s** | **13.31 s** | **6.98 s** | **YES - only mover (~3x shorter)** |
| p75 DURATION | 27.93 s | 26.98 s | 14.75 s | yes (same direction) |
| flow volume (n) | 6,807 | 10,812 | 8,715 | no - *rises*, does not collapse |
| median BYTES | 1,914 | 1,865 | 1,939 | no - flat |
| median PACKETS | 22 | 21 | 22 | no - flat |
| top SNI | `armmf.adobe.com` (1.00) | (1.00) | (1.00) | no |
| dominant JA3 (`28a2c9bd...`) | 0.572 | 0.560 | 0.571 | no - flat |
| top DST_ASN (16625) | 0.883 | 0.911 | 0.913 | no |

![adobe-updater](./adobe-updater.png)

### External cause
No public event dates to the week-35 onset. The nearest Adobe Acrobat/Reader DC releases **bracket but miss** the window: the Aug 9 2022 release lands three weeks before, and the Sep 9 2022 release lands after the jump. The September release notes describe application bug fixes only, with no mention of the updater, ARM, the update CDN, or any manifest/endpoint infrastructure change. There is therefore no citable cause tied to the onset.

### Physical nature
This is a **duration-only session change** on an otherwise-unchanged endpoint. The client still talks to the same host over the same TLS fingerprint on the same network, exchanging the same number of packets and bytes - but the connections became markedly shorter (median ~20.8 s -> ~7.0 s), as if the update poll started completing or tearing down faster. It is a real per-class behavioral drift, but a *weaker* and *narrower* one than a hard covariate shift: a single-axis timing shift rather than a wholesale change of what the traffic looks like.

### Reliability & caveats
The **data** signal is reliable: the F1 drop is sharp and reproducible from the isolation cache, and the raw-feature audit cleanly isolates DURATION as the sole moving feature. The **external** attribution is honestly WEAK - the Adobe DC release calendar brackets the onset but nothing is dated to it, and no release note names any updater/manifest/CDN change. Two further caveats temper the case. First, the degradation is only partial (F1 stays ~0.2-0.4, not 0), consistent with a soft timing shift rather than a class becoming unrecognizable. Second, the post-onset misclassifications **scatter broadly** across unrelated apps (twitter, firefox-settings, avast, tiktok, ...) rather than collapsing into one confusable twin, so there is no clean collision partner to point to as the mechanism.
