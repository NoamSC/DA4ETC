## Rank 4 - xiaomi-tracking  
**Verdict: RELIABLE, but a MIXED server+client co-shift (not pure server-side).**  SNI `data.mistat.intl.xiaomi.com`.  Jump: week 26->27 (late Jun/early Jul 2022). An externally-verifiable CDN migration (Azure AS8069 -> Akamai AS20940) genuinely reshapes the server->client payload - for a *fixed* client fingerprint the Akamai response is larger (4,189 -> ~6,400 B) - but a **new client TLS fingerprint arrives with the migration** and carries the tight bimodal mode, so the full signature is a server+client co-shift, not the clean server-only teleport that firefox-settings is. Still a real, benign, discrete drift; just not single-cause.

### What it is
Xiaomi MiStat telemetry: the analytics/usage-reporting endpoint contacted by MIUI devices, single-SNI (`data.mistat.intl.xiaomi.com` is 100% of the class's flows in every week examined). This is the 4th-ranked drift case in the CESNET-TLS-Year22 discrete-drift study. The application's request round-trip structure does not change across the jump; what changes is the CDN/edge that terminates the connection **and** a new client TLS fingerprint that arrives alongside it (a mixed server+client co-shift - see the audit below).

### When & how much
The per-class F1 of the frozen source model collapses at week 26->27 and stays there:

| week | 24 | 25 | 26 | 27 | 28 | 40 |
|------|----|----|----|----|----|----|
| F1 (frozen, held-forward) | 0.995 | 0.989 | 0.163 | 0.000 | 0.000 | 0.000 |

The collapse is **permanent** (F1 pinned at 0.000 for the rest of the year). Critically, this is not a volume or label-shift effect: the training volume for the class roughly halves then *recovers* while F1 stays at zero.

| week | 25 | 26 | 27 | 40 |
|------|----|----|----|----|
| train flows | 9,288 | 4,799 | 2,114 | 7,588 |

Volume climbs back to ~7,588 by week 40 with F1 still 0.000, so a scarce-data or prior-shift explanation is ruled out. This is a feature-shape teleport, not a prior/volume effect.

### Raw evidence
The whole feature signature the model learned moved at once, in the same week the CDN was switched. Recomputed from `WEEK-2022-{25,26,27}/train.parquet`:

| property | before (w25, Azure) | after (w27, Akamai) |
|---|---|---|
| DST_ASN | AS8069 Microsoft/Azure, 100.0% | AS20940 Akamai, 99.95% |
| BYTES_REV (server->client) shape | tight unimodal spike, median 4189 B, std 280 | bimodal (~1.3 kB and ~5.3-6 kB), std 2434 |
| first server->client record size | 1448 B (56.6% of flows) | 1448 B down to 32.8%; new 152 B (21.8%) / 270 B (20.6%) leads |
| dominant JA3 | `9b02ebd3` 65.1% | rotated: `9b02ebd3` -> ~20%, new `c67e9dc2` present |
| PPI round-trips (median) | 3 | 3 (unchanged) |

**Split week (w26) = natural experiment.** Week 26 is caught mid-cutover: 8.4% of flows still route to Azure (AS8069) and 91.6% already route to Akamai (AS20940). Conditioning BYTES_REV *within* w26 on ASN separates the two populations cleanly - Azure flows keep the old signature (median 4189 B, the same tight spike as w25) while the Akamai flows already show the new bimodal shape (median 1437 B). The response-size change tracks the fronting infrastructure more than the calendar week - but the audit below shows a new client fingerprint rides along, so the CDN is one of two proximate causes, not the sole one.

![xiaomi-tracking](./xiaomi-tracking.png)

Panel (a): permanent F1 collapse at w26->27. Panel (b): the ASN cutover with w26 as the split week. Panel (c): the response-size distribution goes from a tight ~4189 B Azure spike to the bimodal Akamai shape.

### External cause
The proximate cause is directly observed in the data: hosting for `data.mistat.intl.xiaomi.com` migrated from Microsoft/Azure (AS8069) to Akamai (AS20940) between weeks 26 and 27. External MIUI / CDN-vendor documentation is undated (and an earlier guess of "Akamai -> EdgeNext" was backwards), so it is moot - the ASN cutover does not need external corroboration because it is measured flow-by-flow in the parquet itself.

### Measurement audit (paired-IP + JA3 control + placebo)
The split-week compares Azure vs Akamai flows in w26, but those could differ in client *type* as well
as endpoint. Controlling for both gives a **mixed** verdict:

- **Paired-IP, JA3-controlled endpoint test.** Among the 141 source IPs on both ASNs in w26, the
  aggregate is confounded: the tight ~1,326 B Akamai mode is carried almost entirely by a **new
  client fingerprint**, JA3 `c67e9dc2` (Azure n=0, Akamai n=807), that never appears on Azure - a
  client-side TLS change riding along with the migration, not the old client on a new CDN. Holding the
  *handshake* fixed too (paired IP + the old JA3 `9b02ebd3`), the CDN effect is real but different:
  Azure 4,189 B -> Akamai **6,408 B** (old JA3 `d8c87b9b`: 4,189 -> 5,707). So Akamai genuinely
  returns a *larger* response to an identical client (a real server-side change), while the specific
  tight-spike -> bimodal-1.3kB collapse co-occurs with the new client fingerprint. **Server+client
  co-shift, not pure server-side.**
- **Boundary placebo sweep (w25 vs w27, 173 services).** Only **3 services** changed their dominant
  ASN (`uschovna`, `xiaomi-tracking`, `hicloud-conncheck`), and xiaomi's reverse-payload reshaping is
  a **98th-percentile** outlier - so the migration is per-class, not a network-wide event.

**Bottom line.** The CDN migration is externally verifiable (public ASN ownership; date is in-data,
w26->27) and it does reshape the server response for a fixed client - but xiaomi is a *mixed*
server+client co-shift, not the clean pure-server case firefox-settings is. Both feature families the
model keys on move at once (bigger server responses **and** a new client handshake), which is why the
frozen class teleports.

### Physical nature
Two changes land in the same week and both move the byte-count/packet-size features the model keys on.
(1) **Server side:** the fronting infrastructure moves Azure -> Akamai, and Akamai returns larger,
re-chunked responses to the *same* client (4,189 B -> ~6,400 B for a fixed handshake, JA3 `9b02ebd3`). (2) **Client
side:** a new client TLS fingerprint (JA3 `c67e9dc2`) appears with the migration and carries a tight
~1.3 kB response mode absent from Azure. The request round-trip structure (3 RTs) is preserved, so
the application logic did not change - but the class still teleports because both the server payload
shape and the client handshake shifted at once. This is a benign, discrete co-shift, not a
single-cause server event.

### Reliability & caveats
**RELIABLE phenomenon; MIXED cause.** The ASN cutover, the response reshaping, and the split-week all
reproduce from `WEEK-2022-{25,26,27}` exactly. What the round-1 audit corrected: the earlier
"paired-IP proves pure server-side" claim was too strong. Caveats:
- **The JA3 change is client-side, not "just the terminator."** `c67e9dc2` is a ClientHello
  fingerprint absent from Azure; it carries the 1.3 kB mode, so it is a real, partly-independent
  client co-shift, not a property of the Akamai edge. (This corrects the previous write-up, which
  dismissed the JA3 change - the same over-dismissal that had to be fixed in the gitlab case.)
- **The server-side component is real but smaller than the headline:** for a fixed client the Akamai
  response grows 4,189 -> ~6,400 B; the dramatic tight->bimodal collapse is the new client
  fingerprint, not pure CDN re-chunking.
- **External:** the migration is externally verifiable (public ASN ownership, Azure AS8069 -> Akamai
  AS20940) but undated (no public notice); the date is in-data only (w26->27).
- Single-SNI class, so this does not generalize to multi-endpoint apps where a partial CDN move would
  shift only a fraction of flows.
