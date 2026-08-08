## Rank 5 - chrome-remotedesktop  
**Verdict: RELIABLE data / OVERSTATED external.**  SNI `remotedesktop-pa.googleapis.com`.  Jump: week 33 (2022-08-14..21).

### What it is
`chrome-remotedesktop` is Chrome Remote Desktop / Chromoting, Google's browser-based remote-access service (SNI `remotedesktop-pa.googleapis.com`, hosted in Google AS15169). It is the purest example in the study of a discrete, per-class covariate shift: the frozen source model's ability to recognise this class collapses in a single week without any change in flow volume, TLS fingerprint, or endpoint. The entire drift is carried by a two-packet change in the very first application exchange after the TLS handshake.

### When & how much
The per-class F1 of the frozen source model steps down at dataset week 33 and stays down:

| week | 32 | 33 | 34 |
|---|---|---|---|
| per-class F1 | 0.901 | 0.563 | 0.249 |

This is a sustained step (weeks 35-52 remain in the 0.25-0.65 band), not a transient. It is a textbook "teleportation": one class relocates in feature space while the rest of the label set is unaffected.

### Raw evidence
The change is exactly two packets of the first application exchange. The canonical early-packet payload-size vector (recomputed from `WEEK-2022-32/34/train.parquet`, dominant signature within each cohort) moves as:

| packet | direction | old (w32) | new (w34) | delta |
|---|---|---|---|---|
| pkt 1 | client -> server | 611 B | 747 B | **+136** |
| pkt 2 | server -> client | 212 B | 342 B | **+130** |
| pkt 3 | client -> server | 64 B | 74 B | +10 |
| pkt 4 | server -> client | 92 B | 92 B | 0 |
| pkt 5 | client -> server | 586 B | 586 B | 0 |

Everything else that could plausibly define the class is **unchanged**:

- **TLS_JA3** identical (`598872011444709307b861ae817a4b60` dominant in both w32 and w34) - the client-side TLS ClientHello is byte-identical.
- **DST_ASN** = 15169 (Google) for 100% of flows in both weeks.
- **Flow skeleton** identical: median PACKETS 13, PACKETS_REV 12, PPI_LEN 12, PPI_ROUNDTRIPS 3, DURATION ~60 s.
- **Volume** roughly flat (train counts ~3777 / 3417 / 3890 across w32/33/34) - not a data-availability artifact.

The new signature is adopted gradually but decisively: the fraction of flows whose 2nd packet is 342 B (new) goes **0% -> 48% -> 79%** across w32/33/34, while the old 212-B second packet falls from 76% to ~0.1%. The mixture crossing exactly at week 33 is why F1 halves there and then keeps falling as adoption completes.

![chrome-remotedesktop](./chrome-remotedesktop.png)

The headline is that the **TLS handshake is byte-identical and only two payload packets move**. There is no covariate shift in any of the coarse flow statistics the field usually blames for drift; the shift lives entirely inside the encrypted application-layer setup message.

### External cause
Chrome stable 104.0.5112.101 shipped on 16 Aug 2022, inside the week-33 window, so it is a **loose temporal anchor only**. It is not a demonstrated cause: a client-browser upgrade would change the ClientHello and therefore the JA3, and the JA3 here is stable across the jump, which argues *against* a browser-driven explanation and *for* a server-side change. No published Chromoting changelog documents a wire-format change at this date, so the external attribution is a weak coincidence rather than evidence.

### Physical nature
The most consistent physical reading is a server-side Chromoting session-negotiation protocol or version bump. Because the TLS record framing and the flow skeleton are untouched, the extra bytes must sit *inside* the encrypted setup exchange: a widened or newly added protobuf field in the negotiation message - a new capability flag, a longer session token, or an extra parameter - that lengthens both the client's first request (+136 B) and the server's first reply (+130 B), with a small +10 B knock-on on the third packet and no change thereafter. The byte accounting closes at the flow level (BYTES up, BYTES_REV up) with the packet count held constant, consistent with the same messages carrying more payload rather than new messages being added.

### Reliability & caveats
- The data signal is **reliable**: the shift is directly visible in raw packets, reproduces from the parquet files, and is not a sampling or volume artifact. Do **not** quote the literal "4271" volume figure - it is unverifiable; the actual train counts are ~3777 / 3417 / 3890.
- The **external** attribution is **overstated**. Chrome-104 is only a loose temporal anchor; the stable JA3 points to a server-side Chromoting change, and no changelog confirms the wire-format bump. Treat the browser-version link as coincidental, not causal.
