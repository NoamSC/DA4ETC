## Rank 1 - gitlab
**Verdict: phenomenon RELIABLE; external cause UNRESOLVED (multi-factor) - use as a cautionary example, not a showcase.**  SNI `gitlab.fit.cvut.cz` (single CTU-FIT host, `147.32.232.0/24`).  The permanent F1 collapse at week 34->35 is real and, by a placebo sweep, **gitlab-host-specific** (not network-wide/seasonal/shared-infra). But the audit does **not** cleanly identify the cause: at w35 three things change at once - the server handshake flight grows for most client fingerprints (a possible server-side change), the client population turns over almost entirely, and one IPv6 automation host (all the class's IPv6) departs (part observation-side). None singly explains the collapse, and the frozen model fails on *all* post-w35 flows regardless of flight mode, so the discriminative feature is unidentified. The GitLab security patch is temporally coincident but neither confirmed nor excluded. Both the earlier "server upgrade caused it" and the intermediate "pure client turnover, server unchanged" readings were overclaims.

### What it is

The `gitlab` class in CESNET-TLS-Year22 is a **single self-hosted GitLab instance** served under
one SNI, `gitlab.fit.cvut.cz` (the CTU FIT faculty GitLab), on one dual-stack server
(`147.32.232.218` / IPv6 `2001:718:2:2908::218`, ASN 2852 CESNET). All 166,425 flows across the
year carry this one SNI, so the class is unusually clean.

This write-up establishes *that* the class teleports, then - after a measurement-side audit -
attributes it to a change in the **population of flows** under this SNI, not to a server-side change.
Every number is recomputed from a per-flow cache (`_cache/gitlab_allweeks.parquet`), **accounting
for the exporter's PPI semantics**: ipfixprobe (`process/pstats.cpp`) records TCP-payload bytes only
and drops zero-payload packets, so pure ACKs are invisible and packet-slot indices shift whenever a
flight gains a segment. Ignoring that is what produced the earlier (withdrawn) "server upgrade"
reading.

### When & how much

The per-class F1 of the frozen Week-16 source model collapses at the week 34->35 boundary and
never recovers:

| week | 33 | 34 | 35 | 36 | 37 | ... | 52 |
|------|----|----|----|----|----|-----|----|
| F1   | 0.929 | **0.969** | 0.394 | **0.000** | 0.000 | 0.000 | 0.000 |

F1 goes from 0.969 (week 34) to 0.394 (week 35, the transition week) to **exactly 0.000 for every
week 36 through 52** - a permanent step, not a dip. The class does not disappear: it stays at
900-9,700 flows/week after the onset, so this is not a volume/label-shift artifact. The class is
still fully present and is simply **100% misclassified** by the frozen source model.

**Bottom line.** The collapse is real and isolated to this host (placebo sweep), but its cause is
**not resolved**. At w35, concurrently: (i) the server handshake flight grows for most client
fingerprints (~2,690 -> ~4,200 B for 5 of 7 JA3s present on both sides - consistent with a
server-side handshake change, though JA3 is too coarse to be sure); (ii) the client population turns
over almost entirely (SRC_IP Jaccard 0.07, ~60% new IPs); (iii) a few automation hosts, including the
sole IPv6 host, depart (duration 297->5 s, IPv6 36%->0%). Crucially the model fails on *every*
post-w35 flow, including the unchanged-flight fingerprints, so none of these is shown to be the
discriminative cause. Treat the coincident GitLab security patch as unproven, and this case as
cautionary (see Coherence, Placebo sweep).

### Q1. Was it a step in time?

**Yes - a permanent step, and it is distinguishable from a transient wobble.** Two contrasts make
this concrete:

- **The w23 transient.** Nine weeks earlier the class had a one-week F1 dip to 0.506 (w23) that
  **recovered to 0.922 the next week** (w24). That is what a blip looks like. The w35 event is the
  opposite: it drops and stays at 0.000 for 17 consecutive weeks.
- **The per-day onset.** Binning gitlab flows by calendar day pins the change to **Aug 27-28,
  2022**: median DURATION holds at 297.1 s through Aug 26, falls to 214.3 s on Aug 27, 61.0 s on
  Aug 28, and settles at 6-7 s from Aug 29 onward. A clean two-day cliff, not a gradual ramp.

![gitlab step in time](./gitlab_q1_temporal.png)

*(a) Weekly F1 with the permanent w35 step and the contrasting transient w23 dip marked; weeks
0-9 shaded as the pre-week-10 old-exporter regime (an unrelated sensor artifact, not gitlab
drift). (b) Per-day median DURATION over Aug 15-Sep 10 showing the Aug 27-28 cliff, which happens
to fall between the GitLab 15.3.1 (Aug 22) and 15.3.2 (Aug 30) release dates.*

### Q2. Two red herrings: session duration, and "the server started responding"

The obvious explanation - sessions got shorter - is **not** the cause. The frozen model is almost
indifferent to session length and volume. Two dissociations prove it:

1. **A 40x duration excursion the model absorbed.** In weeks 26-34 a handful of automation hosts
   (3 source IPs = 92% of the long flows) drove gitlab into a persistent-session regime: median
   DURATION pinned at **297.1 s** - a ~40x jump over the ~6.8 s source. Yet F1 stayed **healthy at
   0.87-0.97**: the model did not care that a few clients held long sessions.
2. **The collapse happens when duration returns toward source.** At w35 duration dropped back to
   5.5 s - *near the source value* - and F1 collapsed. So the failure cannot be blamed on the
   duration drop; short-duration weeks (source, w10-24) classified fine at F1 ~0.85-0.92.

A subtler red herring is the packet prefix itself. Reading the first four PPI slots suggests the
"4th packet" jumps from ~22 B to ~1,200 B at w35, as if the server began sending a substantive
response. **It did not.** Because PPI drops zero-payload packets, the ~22 B record is a minimal TLS
record (5 B header + 17 B AEAD over empty plaintext), not an ACK; when the server handshake flight
gains one ~MSS segment, every later record shifts one slot and the ~22 B record **persists** (present
in 98% of before-flows and 43% of after-flows) rather than transforming into 1,200 B. The
slot-shift-robust invariant is the **server flight** (the contiguous server->client run after the
ClientHello), dissected in the Coherence section.

![gitlab duration vs prefix](./gitlab_q3_duration_vs_prefix.png)

*Top: median DURATION (log scale) with F1 overlaid - the shaded w26-34 persistent-session
excursion drives duration up 40x while F1 stays ~0.9. Bottom: the PPI slot-4 median jumps at w35 -
but this is the one-slot shift above, not a new server response.*

The duration-regime view (frac of flows in the long-lived >=250 s mode: ~0 at w20, ~0.65 at
w30-34, ~0 at w35+) confirms F1 does not track duration. The "slot-4 size" row below is retained
only to show the slot-shift artifact; it is **not** a driver:

| week | 20 | 30 | 34 | **35** | 40 | 52 |
|---|---|---|---|---|---|---|
| frac DURATION >= 250 s | 0.006 | 0.651 | 0.590 | **0.041** | 0.021 | 0.002 |
| median DURATION (s) | 2.3 | 297 | 297 | **5.5** | 1.2 | 1.1 |
| median PPI slot-4 size (B) *(slot-shift artifact)* | ~32 | ~21 | 22 | **1176** | 1200 | 1322 |
| per-class F1 | 0.891 | 0.922 | 0.969 | **0.394** | 0.000 | 0.000 |

![gitlab duration regimes](./gitlab_q8_ppi_bimodal.png)

### Q3. The JA3 fingerprint turns over - and that turns out to be the point

The client JA3 flips at the collapse (`df669e7...` -> `e4228d1f...`/`26f25487...` across w34->35),
and JA3 churns all year, so on its own it is not a clean drift *alarm*. It is genuine evidence that
**who connects** changed: JA3 is a **client-side** fingerprint (ipfixprobe computes it only on the
ClientHello path; `obtain_tls_data()` returns before hashing a ServerHello), so no server change can
move it. So a client-population turnover is definitely part of the story. It is *not*, however, the
whole story: the server handshake flight also grows for most fixed fingerprints (Coherence), which a
pure turnover would not produce - so JA3 turnover establishes a client change but does not exclude a
concurrent server change.

![gitlab JA3 across the year](./gitlab_q2_ja3_year.png)

### Q4. Did the server move? No - but this host's IPv6 reachability vanished

The destination is one dual-stack host (`147.32.232.218` + IPv6 `...::218`, ASN 2852) for all 52
weeks; there is no server IP or ASN change at w34->35. What *does* change is that the **IPv6 share of
flows to this host drops from ~36% to 0% from w36 on, permanently**. This is specific to
`gitlab.fit.cvut.cz`: the network-wide IPv6 share is flat across the same boundary (0.045 -> 0.044,
see Placebo sweep), so it is not a collection/vantage-wide change - this one host stopped being
reached or served over IPv6, a host/network-side change concurrent with the client turnover.

![gitlab server IP constant](./gitlab_q5_server_ip.png)

### Q5. Routine GitLab upgrades did not turn the population over

GitLab ships a minor version roughly monthly. Mapping the 2022 releases onto dataset weeks:

| release | date | dataset week | F1 that week |
|---|---|---|---|
| GitLab 15.0 | May 22 | w20 | 0.891 (healthy) |
| GitLab 15.1 | Jun 22 | w25 | 0.867 (healthy) |
| GitLab 15.2 | Jul 22 | w29 | 0.938 (healthy) |
| GitLab 15.3.0 | Aug 19 | w34 | 0.969 (healthy) |
| **GitLab 15.3.1 / 15.3.2** | **Aug 22 / Aug 30** | **w34->35 (onset Aug 27-28)** | **0.969 -> 0.394 -> 0.000** |
| GitLab 15.4 | Sep 22 | w38 | 0.000 (already collapsed) |

Four consecutive monthly upgrades - including **15.3.0 itself** - landed with F1 high, so it is not
the *fact* of an upgrade that teleports the class. Only the late-August boundary coincides with the
collapse; but as the Coherence section shows, what coincides in the data is a client-population
turnover, which an upgrade would not obviously cause and which also carries an observation-side
signature (IPv6 -> 0).

![gitlab release control](./gitlab_q4_releases.png)

### Where do the misclassified flows land?

The collapse is not random scatter. Among true `gitlab` flows (frozen-source inference), the
predicted class moves coherently: 96.9% correct at w34, then at w35 splits to 48% **chmi** + 27%
still gitlab + 5.8% **github**, drifting to 63-70% chmi through w36-40 and **56.9% github by w52**.
The new flow population lands in neighbouring *real* regions of feature space (git-over-HTTPS and
short-transactional HTTPS), not in noise - consistent with a genuinely different mix of flows under
the label, which the frozen model reads as other apps.

![gitlab confusion destination](./gitlab_q6_confusion_destination.png)

### Does the paper's detector fire here?

Yes, cleanly, and only where it should. The predictive-entropy residual is flat and low through the
healthy regime (w11-34, ~0.1-0.5 nats), spikes at **w35** (entropy 0.12 -> 1.36, confidence in the
true class 0.96 -> 0.27), and stays high permanently. It also fires on the **w23 transient**
(entropy 1.45) but that recovers the next week, so the detector separates the permanent shift from
the one-week wobble. Note this is agnostic to *cause*: the detector flags that this class's inputs
left the learned region, which is true whether the driver is a server change or a population turnover.

![gitlab detector response](./gitlab_q7_detector_entropy.png)

### Coherence: is it the server, the client mix, or both?

The slot-shift-robust invariant is the **server handshake flight** (contiguous server->client run
after the ClientHello). It is **bimodal** (~2,690 B vs ~4,200 B) and grows across w35 - but is that a
server change or a client-mix change? Testing every JA3 present on both sides of w35 (n>=30) is
**ambiguous**:

| JA3 (same client fingerprint) | flight w30-34 -> w36-40 |
|---|---|
| `df669e7` | 2,669 -> 2,746 (flat) |
| `473cd7` | 2,689 -> 2,747 (flat) |
| `26f25487` | 2,689 -> 4,284 (moved) |
| `579ccef312` | 2,688 -> 4,203 (moved) |
| `773906b0` | 2,688 -> 4,203 (moved) |
| `cd08e31494` | 156 -> 4,203 (moved) |
| `3b5074` | 141 -> 2,602 (moved) |

**5 of 7 fingerprints moved** to the larger flight after w35. If JA3 fixed the client, that means the
*server* sent a bigger handshake to the same clients (a larger cert chain / OCSP staple) - so a
**server-side change is back on the table**. The two flat fingerprints (`df669e7`, `473cd7`) are
exactly the departing automation hosts (counts crash 2,484->118 and 1,399->170), so "persistent
clients keep their flight" is **survivorship**, not proof the server was static.

But JA3 is coarse - it hashes extension *types*, not `signature_algorithms` values or cert selection
- so "same JA3, bigger flight" is *also* consistent with a client-capability turnover (different
sig-algs -> different cert) hiding under one hash. The sig-algs/ALPN and the 2022 cert chain are not
retained, so we **cannot separate a server handshake change from a client turnover**.

**What is certain:** at w35 the flight grows, the client population turns over (below), and the IPv6
automation host leaves. **What is not:** which drives the collapse. Decisively, the model scores
F1 = **0.000** on *all* w36-52 gitlab flows, including the flat-flight (`df669e7`/`473cd7`)
fingerprints, so the flight shift is **not** the load-bearing discriminative feature - the exact
feature the model loses is unidentified. Both the original "server upgrade" story (a PPI slot-shift
artifact) and the intermediate "pure client turnover, server unchanged" story were overclaims.

### Placebo sweep: network-wide, a CESNET family, or gitlab alone?

To locate the cause we compared w34 (Aug 21-28) vs w36 (Sep 4-11, first full week of September)
across all 173 services with >=200 flows in both weeks:

- **Not network-wide / seasonal.** The global IPv6 share is flat (0.045 -> 0.044) and the median
  service barely moves (JA3-distribution Jensen-Shannon 0.037; IPv6 change 0.000). Only 6/173
  services show large JA3 turnover and 3/173 a large IPv6 drop. Whatever hit gitlab did not hit the
  network, so this is **not** the end-of-summer population shift the dataset paper flags at w27/w33.
- **gitlab is an extreme outlier**: JA3 turnover in the 97th percentile, IPv6 drop in the 99th
  (36% -> 0%, permanent), duration median 297 s -> 5 s.
- **Not a co-hosted CESNET family.** The other academic services that also churn
  (`cesnet-perun/login/filesender`) sit on **different /24s** (`78.128.216/218/212`) from gitlab's
  CTU-FIT host (`147.32.232`), and their weekly IPv6 shares are noisy with no clean co-drop - only
  gitlab shows a clean, permanent IPv6 -> 0. (`microsoft-defender`, `edge-ntp`, `bing` also churn,
  but that is Microsoft's auto-updating client fleet, a different mechanism.)

So the change is **gitlab-host-specific** - which, rather than making it a network artifact to retire
(as docker-registry was), makes it a *cleaner* example of isolated per-application drift, with the
cause localized to this one host.

### Who left and who arrived

Source-IP analysis makes the turnover concrete (IPs are prefix-preserving-anonymized, so countable
but not nameable):

- The w26-34 persistent-session regime was **~3 hosts**: `174.76.27.199` (47% of long flows), one
  IPv6 host `6c05:c1ad...` (30%), and `101.113.133.200` (15%) - together 92%. That single IPv6 host
  is essentially the **entire** IPv6 signal for this class.
- At w35 these heavy hosts stop. Duration collapses 297 s -> 5 s and IPv6 -> 0 in one move, because
  both signals *were* those few hosts.
- The after-population (w36+) is **diffuse** (top source IP ~3% of flows) and largely new: SRC_IP
  Jaccard w34->w36 = 0.07, and **58% of w36 flows come from IPs never seen in w34**.

So the gitlab class the model learned was, in late summer, dominated by a few automation clients;
when they left, a different, diffuse population remained (~60% never-before-seen IPs), eliciting the
larger ~4,200 B server flight. This population turnover is real and concurrent with the collapse -
but as the Coherence section shows, a server-side handshake change cannot be excluded, and neither is
shown to be the discriminative cause. Turnover is *part of* the drift, not proven to be all of it.

### External event: what is excluded, and what stays open

- **A network-wide September / end-of-holiday shift - EXCLUDED** by the placebo sweep (global IPv6
  and the median service are flat at w36).
- **A shared CESNET-infrastructure change - EXCLUDED**: the churning academic services are on
  different subnets and do not co-drop.
- **The GitLab security patch - OPEN (coincident, unproven).** A forced-upgrade window did sit on the
  onset: **15.3.1** (Aug 22, fixing **CVE-2022-2884**, CVSS 9.9), **CERT-EU 2022-062** (Aug 25),
  **15.3.2** (Aug 30), with the monthly **15.3.0** (Aug 19) harmless. The flight growing for most
  fixed fingerprints is *consistent* with a server cert/handshake change such an upgrade could bundle,
  but it does not explain the client turnover or the IPv6 departure, cannot be tied to the patch
  specifically, and does not account for the collapse (the model also fails on unchanged-flight
  flows). Neither confirmed nor excluded.

What stays open is *which* of the concurrent changes drives the collapse. The checks that could
settle it are not in this dataset: the 2022 cert chain and per-client `signature_algorithms`/ALPN (to
tell a server handshake change from a client-capability turnover), and DNS AAAA history for
`gitlab.fit.cvut.cz` (~Sep 2022) for the IPv6 withdrawal. Sources: CVE-2022-2884 (NVD)
<https://nvd.nist.gov/vuln/detail/CVE-2022-2884>; CERT-EU 2022-062
<https://cert.europa.eu/publications/security-advisories/2022-062/>.

### Physical nature

A per-class covariate shift the frozen model cannot track: the input distribution under this SNI
moves permanently out of the learned region at w35, while the endpoint and the rest of the label set
stay put. Whether the move is server-driven (a bigger handshake to the same clients) or client-driven
(a wholesale population turnover) is unresolved, and both change at once. Global adaptation cannot fix
one class moving; a per-class monitor catches it - but the monitor is **cause-agnostic**, and this
case is a clean illustration of what it flags yet cannot diagnose.

### Reliability & caveats

**Phenomenon RELIABLE; cause UNRESOLVED.** The permanent F1 collapse, the per-day onset, the constant
server IP, the isolation (placebo sweep), and the coherent confusion destination all reproduce. What
the audit could and could not settle:

- **Two overclaims withdrawn.** (1) The original "server sent a 1,200 B response" was a PPI
  slot-shift artifact (zero-payload packets are dropped). (2) The intermediate "pure client turnover,
  server unchanged" was *also* wrong - 5 of 7 fixed fingerprints moved to the larger flight across
  w35, so a server-side handshake change cannot be excluded; the "flat persistent clients" were the
  departing automation (survivorship).
- **Concurrent, entangled changes:** server-flight growth, near-total client-population turnover
  (SRC_IP Jaccard 0.07), and an IPv6 automation host leaving (part observation-side). The dataset
  cannot separate them.
- **The flight is not the discriminative feature:** F1 = 0.000 on all post-w35 flows regardless of
  flight mode, so the exact feature the model loses is unidentified.
- **Duration is a co-symptom** (Q2): the model absorbed a 40x duration excursion at F1 ~0.9.
- **Recommendation:** use gitlab as a *cautionary* example of what a cause-agnostic per-class monitor
  flags but cannot diagnose - not as a "drift caused by a dated external event" showcase.
  firefox-settings is the positive counterpart. Settling gitlab needs artifacts absent here
  (2022 cert chain, per-client sig-algs/ALPN, DNS AAAA history).
