## Rank 2 - firefox-settings  
**Verdict: RELIABLE (paper-worthy) - server-side, survives every audit.**  SNI `firefox.settings.services.mozilla.com`.  Jump: week 43->44 (2022-10-24..11-06). A paired-IP endpoint test (same source IPs, AWS vs SSC, same week) and a boundary placebo sweep (firefox is the 99th-pct reverse-tail outlier, the only high-ratio app migrating to SSC) both confirm a genuine **server endpoint migration** (AWS->SSC), not a client-population artifact. This is the positive counterpart to gitlab, where the same audit finds the cause unresolved.

### What it is
`firefox-settings` is Firefox Remote Settings (`firefox.settings.services.mozilla.com`), the endpoint Firefox polls to fetch dynamic configuration and security blocklists, including CRLite certificate-revocation filters and intermediate-certificate attachments. The client side is a small "check for updates" request; the server side returns whatever attachment blobs are current. This is the second-ranked class in the discrete-drift study.

### When & how much
Per-class F1 (frozen source model, from `figs_repro/isolation_scores_cache.npz`, class index 67) is healthy through the fall then teleports to zero:

| week | 41 | 42 | 43 | 44 | 45 | ... | 52 |
|------|----|----|----|----|----|-----|----|
| F1   | 0.711 | **0.801** | **0.472** | **0.000** | 0.010 | ~0 | 0.000 |

The drop is a single-step discrete jump at week 43->44, not a slow ramp, and it is permanent: F1 stays near zero for every week 44-52. Week 43 is the half-collapsed onset week (0.472) - and because both endpoints answer during it, it doubles as a within-week natural experiment that pins the cause (see below).

### Raw evidence
Recomputed directly from `WEEK-2022-{42,43,44}/train.parquet`, `APP == firefox-settings`:

| metric | w42 (before) | w43 (onset, split) | w44 (after) |
|---|---|---|---|
| flows n | 15,394 | 12,386 | 7,925 |
| AS16509 Amazon AWS | 14,642 (95%) | 5,330 (43%) | 11 (~0%) |
| AS3766 Shared Services Canada | 750 (5%) | 7,055 (57%) | 7,914 (100%) |
| BYTES (req, client->server) med / p90 | 1452 / 2766 | 1500 / 2783 | 1575 / 2958 |
| BYTES_REV (dl, server->client) med / p90 | 5428 / 13,188 | 5393 / 30,763 | 5173 / 48,891 |
| PACKETS_REV med / p90 | 11 / 24 | 13 / 38 | 15 / 53 |
| PPI_LEN med / p90 | 8 / 17 | 11 / 30 | 15 / 30 (cap) |

The request side is essentially unchanged (BYTES median 1452->1575). The download side explodes only in the tail: BYTES_REV p90 goes ~13KB -> ~49KB (~3.7x) while its median stays flat (~5.4KB), i.e. the distribution becomes heavier-tailed rather than uniformly bigger. Packet counts and PPI_LEN grow accordingly (PPI_LEN saturates the sequence cap of 30).

![firefox-settings](./firefox-settings.png)

*Figure. (a) firefox-settings per-class F1 across all study weeks; the frozen model collapses in one step at w43->44 and never recovers. (b) The destination ASN mix flips from AS16509 (Amazon AWS) to AS3766 (Shared Services Canada) over the same two weeks. (c) The split-week natural experiment: within week 43 alone, the still-AWS flows keep the old BYTES_REV distribution (p90 ~10.7KB, like w42) while the already-migrated SSC flows carry the new heavy tail (p90 ~35KB, like w44). The signature follows the endpoint, not the calendar.*

**Split-week natural experiment (the causal core).** Week 43 is the only week where both endpoints coexist, so we can partition its flows by hosting and compare like-for-like:

| w43 subset | n | BYTES_REV med / p90 | PACKETS_REV med / p90 | PPI_LEN med / p90 |
|---|---|---|---|---|
| still on AS16509 (AWS) | 5,330 | 5428 / 10,741 | 10 / 23 | 8 / 13 |
| already on AS3766 (SSC) | 7,055 | 5175 / 35,263 | 15 / 46 | 15 / 30 |

The AWS flows in week 43 closely match week 42 (BYTES_REV p90 ~10.7 KB vs ~13 KB); the SSC flows in week 43 already look like week 44. The behavioral signature tracks *which server answered*, not *what calendar week it was* - a within-week controlled comparison that rules out any generic time-correlated confound. The onset-week F1 (0.472) is roughly the still-AWS fraction (43%), consistent with only the migrated SSC flows failing (F1 conflates precision and recall, so this is corroborative, not exact).

**Within-client endpoint test (the decisive control).** 140 source IPs appear on both endpoints
within week 43. For the *same source IP* (same client vantage), switching AWS->SSC changes the download:

| w43, same 140 source IPs | BYTES_REV median | BYTES_REV p90 |
|---|---|---|
| via AS16509 (AWS) | 5,428 | 9,831 |
| via AS3766 (SSC) | 5,175 | 38,214 |

Same IP, same week, different endpoint -> a ~3.9x larger download tail, median flat - a server-side
signature, since the client is held fixed (SSC serves larger CRLite/intermediates blobs). Two
supporting notes: the growth is in the tail, not the median, and its crossover percentile is
client-dependent (some fingerprints separate at p90, others deeper in the tail), which is why the
median holds; and although a per-JA3 AWS-vs-SSC comparison shows the same thing, its per-fingerprint
IP sets are near-disjoint, so the paired-IP test above (identical IPs on both sides) is the
load-bearing one. Unlike xiaomi, here the endpoint effect survives with the *same source IPs*, so it
is not confounded by a co-arriving client fingerprint.

### External cause: a dated server endpoint migration
The trigger is a dated infrastructure migration: Firefox Remote Settings moved off Amazon AWS
(AS16509) onto Shared Services Canada (AS3766). The in-data proof is the split-week experiment
above; the external anchors below date the move:

| date (2022) | event | in data |
|---|---|---|
| **Oct 18** | Firefox **106** ships (new client `TLS_JA3`) | co-symptom - ruled out by the split-week control |
| **Oct 24-30 (w43)** | Remote Settings answered by **both** AWS and SSC | split week: AWS flows = w42, SSC flows = w44 |
| **Oct 25** | **Bugzilla 1795710** - a spike of clients re-downloading CRLite/intermediates attachments | matches the heavier server->client tail |
| **Oct 31-Nov 6 (w44)** | migration completes: **100% AS3766 (SSC)**, AWS ~0% | teleport: BYTES_REV p90 13 KB -> 49 KB; F1 0.801 -> 0.000 permanently |

The SSC endpoint serves larger CRLite/intermediates blobs, so the reverse tail alone grows
(BYTES_REV p90 13 KB -> 49 KB) while the request side stays flat (BYTES med 1452 -> 1575) - a
reverse-only signature. The Oct-25 spike (Bugzilla 1795710) lands inside onset week 43.

**Sources:** Bugzilla 1795710 (Oct 25) <https://bugzilla.mozilla.org/show_bug.cgi?id=1795710>; Firefox 106 release notes (Oct 18) <https://www.mozilla.org/firefox/106.0/releasenotes/>.

**Caveat:** no Mozilla post names the exact cutover date, so the Oct-25 attachment spike is the closest dated anchor; Firefox 107 (Nov 15) postdates the onset, so the concurrent client is a ruled-out co-symptom, not the cause.

### Placebo sweep and failure mode
Two further checks close the case:

- **Placebo sweep (w42 vs w45, all 176 services with >=200 flows).** firefox-settings is the **top
  outlier** in reverse-tail growth (BYTES_REV p90 ratio 2.88, **99th percentile**). Only three
  services have a *majority* of traffic on AS3766 in w45, and firefox-settings is the only one that
  actually migrated there during the window (mcafee-gti and mozilla-telemetry were already
  AS3766-hosted) and the only one with a heavy reverse-tail jump. So
  this is a per-class server migration, **not** a network-wide Firefox-106 client-fleet effect.
- **How the model fails.** The collapse is a pure recall failure: the migrated flows carry a heavy
  reverse-download tail that falls outside the compact AWS fingerprint the frozen model learned, so
  they are absorbed by classes with larger downloads rather than recognized as firefox-settings.
  F1->0 is thus tied to the reverse-tail growth, not merely coincident with it. (The exact confusion
  destinations are not re-derivable here - the per-week prediction files are no longer on disk - so we
  state the mechanism, not a specific mis-label list.)

### Physical nature
Same app, same SNI, same small request - but the SSC endpoint returns substantially larger CRLite/intermediates blobs, so the reverse-direction size and packet-count signature moves out of distribution. The frozen classifier had learned the old AWS download fingerprint (~13 KB p90 reverse), so once every flow is SSC-answered the class collapses to F1 = 0 - a discrete per-class teleportation from a dated infrastructure event, not continuous global drift.

### Reliability & caveats
The client `TLS_JA3` also flips across w43->44 (a concurrent Firefox client-version change riding along with the server move), so JA3 alone would be a confounded, purely correlational signal. The causal proof does not rest on JA3: it is the in-data split-week result - within week 43, AWS flows match w42 and SSC flows match w44. Combined with the externally dated AS16509->AS3766 migration and the Oct-25 Remote Settings attachment-download spike (Bugzilla 1795710, inside onset week 43), this makes the case reliable and paper-worthy - the critic upgraded it from the original WEAK verdict on the strength of the split-week natural experiment.

**The measurement audit that overturned gitlab confirms firefox.** Firefox has its own confounds: the
client population churns week to week (SRC_IP Jaccard 0.06 across w42->44; ~49% of w44 flows are from
new IPs) and the JA3 flips. But the within-client, within-week endpoint test above shows the
reverse-tail growth is **server-side**, not composition - the same client gets a bigger download from
SSC than from AWS in the same week. There is also **no IPv6 confound** (IPv6 share is 0 in every
week). This is the mirror image of gitlab: there the identical audit showed the change was
client-side (a population turnover, server flight unchanged for persistent clients); here it shows
the change is server-side (endpoint migration, tail grows for a fixed client). The contrast is the
point - the audit distinguishes a real external server event from a composition artifact.
