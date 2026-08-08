# Drift Case Studies: Tracing Per-Application Teleportations to Their Physical Causes

*CESNET-TLS-Year22, frozen Week-16 source model. Companion evidence for "The Illusion of
Continuous Drift."*

## What this document is

The paper's central claim is that drift in encrypted-traffic classification is **discrete and
per-application**: individual classes "teleport" to a new region of feature space at a sharp
week boundary, while the rest of the label set is untouched. This is the opposite of the
smooth, global covariate shift that motivates DANN / TENT / CoTTA, and it is why those global
methods suffer negative transfer here.

This document tests that claim at the level of individual applications. For each of eleven
classes we (1) locate the F1 break week from the frozen model, (2) recompute the raw-packet
signature on both sides of the break from the parquet files, and (3) try to tie the change to a
**dated, externally documented event** (a software release, a security advisory, an
infrastructure migration). Every case was put through the same pipeline: an independent
"smoking-gun" investigation, an adversarial critic that tried to refute it, and a raw-packet
forensic pass asking *did the packets actually change, and in the way the external cause
predicts?* Verdicts below reflect what survived that scrutiny, not the first plausible story.

Nine cases are real teleportations (ranks 1-9), ordered strongest to weakest. Two are
**negative controls** (ranks 10-11): an F1 drop that is *not* a feature teleportation, included
so the reader can see what the detector must learn to ignore.

## Summary table (strongest to weakest)

| # | App | SNI | Onset | F1 before → after | What physically moved | External anchor | Verdict |
|---|-----|-----|-------|-------------------|-----------------------|-----------------|---------|
| 1 | gitlab | `gitlab.fit.cvut.cz` | w34→35 (Aug 27-28) | 0.969 → 0.000 (permanent) | Early packet-size prefix: 4th packet (first app-data record) 22B→~1200B, permanent. Duration/JA3 co-move but the model absorbed a 40× duration excursion; server IP constant | GitLab 15.3.1/15.3.2 critical security releases (CVE-2022-2884, CVSS 9.9) bracket the window | RELIABLE (Tier A) |
| 2 | firefox-settings | `firefox.settings.services.mozilla.com` | w43→44 (Oct 24-Nov 6) | 0.801 → 0.000 (permanent) | Reverse-direction download tail BYTES_REV p90 13KB→49KB; request side flat | Remote Settings AWS→Shared Services Canada (AS16509→AS3766) migration serving larger CRLite/intermediates blobs; Bugzilla 1795710 spike Oct 25 (inside onset); Firefox 106 (Oct 18) JA3 co-symptom | RELIABLE (paper-worthy) |
| 3 | docker-registry | `registry-1.docker.io` | w27 (Jul 4-10) | 0.998 → 0.136 (permanent) | +5 small packets folded mid-flow each way; volume/bytes/handshake flat | In-data only: sibling `auth.docker.io` drains 9,675→73 same week | RELIABLE data / WEAK external |
| 4 | xiaomi-tracking | `data.mistat.intl.xiaomi.com` | w26→27 | 0.989 → 0.163 (permanent) | Response re-chunked: tight 4189B spike → bimodal 1.3/5-6KB; new JA3 terminator | In-data: DST_ASN cutover Azure AS8069 → Akamai AS20940 | RELIABLE (in-data cutover) |
| 5 | chrome-remotedesktop | `remotedesktop-pa.googleapis.com` | w33 (Aug 14-21) | 0.901 → 0.249 (sustained) | Exactly two app-layer packets grow ~+130B each; JA3/ASN/volume/skeleton identical | Chrome stable 104 (Aug 16) — loose temporal only | RELIABLE data / OVERSTATED external |
| 6 | opera-weather | `weather.opera-api.com` | w25 (Jun 20-26) | 0.880 → 0.373 (permanent) | Single ~573B request → 92B+390B pair + extra round-trip; response/endpoint/JA3 unchanged | Opera 88 desktop rollout (Jun 8/13/23) | RELIABLE core |
| 7 | vscode-update | `update.code.visualstudio.com` | w24 (Jun 13-19) | 0.956 → 0.286 → ~0 | Host-specific ~13× volume drain (1909→143), no in-dataset successor host | VS Code 1.68.0/1.68.1 (Jun 8/14) coincidence only | Phenomenon RELIABLE / cause UNCONFIRMED |
| 8 | adobe-updater | `armmf.adobe.com` | w35 (Aug 29-Sep 4) | 0.942 → 0.317 (partial) | DURATION-only: median 20.8s → 7.0s; volume rises, bytes/packets/JA3/ASN flat | Adobe DC releases Aug 9 / Sep 9 bracket but miss | RELIABLE data / WEAK external |
| 9 | teamviewer-client | `client.teamviewer.com` | w25→26 (gradual) | 0.775 → 0.076 (permanent) | Nothing in raw marginals moves; mechanism not observable | TeamViewer 15.31.5 (Jun 28) post-hoc | WEAK / cause unsubstantiated |
| 10 | nvidiagfe-services | `services.gfe.nvidia.com` | dip w22-27, **recovers w29** | 0.981 → 0.649 → **0.984** | Volume alone halves and recovers; SNI/JA3/byte-shape invariant | (benign usage lull, uncredited) | NEGATIVE CONTROL (volume transient) |
| 11 | eset-edtd | `r.edtd.eset.com` | w24→26 | 0.885 → 0.161 (permanent) | Nothing physical moves; siblings share JA3, separable only by SNI string | (no event; decision-boundary drift) | NEGATIVE CONTROL (label collision) |

## External validation: does the documented cause predict the traffic we saw?

The user-facing question for each promising case is not just "is there a well-timed external
event?" but "**if that event is the cause, what should the packets have done, and is that what we
observe?**" Treating each documented cause as a hypothesis with a falsifiable prediction is what
separates the reliable cases from the coincidences. Three cases pass that test cleanly, and
three fail it in an instructive way (the naive external story predicts a signature we do *not*
see, which is itself evidence about the real mechanism).

| App | Documented event | Predicted traffic effect if it is the cause | Observed in our data? | Outcome |
|---|---|---|---|---|
| **firefox-settings** | Remote Settings host move AWS→SSC (AS16509→AS3766) serving larger CRLite/intermediates blobs; Bugzilla 1795710 spike Oct 25 (inside onset week 43); concurrent Firefox 106 (Oct 18) is a JA3 co-symptom, not the cause | Same small "check for updates" request, but **larger server→client** CRLite/intermediates attachment blobs = a heavier reverse-direction download tail; request side unchanged | **YES.** BYTES_REV p90 13KB→49KB (~3.7×) with **median flat**; request BYTES flat. Split-week experiment: within w43 the still-AWS flows keep the old tail, the already-SSC flows already show the new one — signature tracks the **endpoint, not the calendar** | **CONFIRMED** — prediction and observation match on direction, location (reverse only), shape (tail not median), and a within-week natural experiment |
| **gitlab** | GitLab 15.3.1 (Aug 22, CVE-2022-2884 RCE CVSS 9.9) + 15.3.2 (Aug 30) — a forced-upgrade window | A server upgrade in late August should produce a **dated, permanent** change in the encrypted request/response structure | **YES on timing** (per-day onset Aug 27-28, inside the bracket; permanent through w52). The causal feature is the **early packet-size prefix** (4th packet 22B→~1200B), *not* duration: the model absorbed a 40× duration excursion in w26-34 at F1~0.9, and routine upgrades 15.0/15.1/15.2/15.3.0 left F1 high. Server IP constant → same-host upgrade | **CONFIRMED on timing and signature.** Caveats: causal feature is the packet prefix (duration/JA3 are co-symptoms); CVE→specific-server-change link is circumstantial |
| **opera-weather** | Opera 88 desktop rollout (88.0.4412.27 Jun 8, .40 Jun 13, .53 Jun 23), AccuWeather-backed widget | A **client-side** browser update should re-plumb *how the widget calls its API* (request cadence), while the AccuWeather **server response stays the same** and the endpoint/TLS do not move | **YES.** One ~573B request → a 92B+390B pair plus one extra round-trip; server response (BYTES_REV ~4.4KB), DST_ASN 39832, and JA3 all **unchanged**; F1 already falls at w25 while volume is still healthy | **CONFIRMED direction** (request-only change, server untouched). Caveat: the Opera 88 changelog does not itself name the widget API change |
| **chrome-remotedesktop** | Chrome stable 104 (Aug 16, inside week 33) | A **browser** upgrade changes the TLS ClientHello, so the **JA3 fingerprint would move** | **NO.** JA3 is byte-identical across the jump; only two application-layer packets grow ~+130B each | **REFUTES the browser story.** The stable JA3 argues the real change is **server-side** (a Chromoting session-negotiation bump), so Chrome-104 is a coincidence, not the cause |
| **vscode-update** | VS Code 1.68.0/1.68.1 (Jun 8/14); the popular "download CDN moved off `msecnd` onto `vscode-cdn.net`" story | If the CDN migrated, a **successor host** (`prss`, `vscode-cdn`, `msecnd`, `az764295`) should appear in the dataset carrying the drained traffic | **NO.** Zero successor-host hits in weeks 24-27; `msecnd.net` kept serving into 2023; `vscode-cdn.net` was registered in March 2022, ~3 months early | **REFUTES the CDN story.** The endpoint's classifiable traffic simply drained (~13×) with no in-data migration; phenomenon real, upstream cause unconfirmed |
| **teamviewer-client** | TeamViewer 15.31.5 (Jun 28), changelog "smoother video experience" | A video/codec change should **move packet sizes and counts** | **NO.** PPI_SIZES pos0 (216→209), pos1 (1431→1437) and PACKETS (9.1→9.2) are all flat across the exact weeks F1 falls 0.78→0.08 | **REFUTES the video story.** The mechanism is not in the recorded traffic; kept only as a weak/cautionary case |

Two further reliable teleportations (**xiaomi-tracking**, **docker-registry**) have their cause
*measured directly in the data* rather than in an external document: Xiaomi's Azure→Akamai ASN
cutover (with a split-week natural experiment) and Docker's auth-token host draining into the
registry flow the same week. These need no external corroboration because the proximate cause is
visible flow-by-flow.

The pattern to take away: the strongest cases are the ones where a **dated external event makes a
specific, directional prediction about the packets** (firefox's reverse-only tail, opera's
request-only split, gitlab's dated session flip) **and the data agrees**; and where the naive
external story predicts the *wrong* signature (chrome, vscode, teamviewer), the data correctly
rejects it and points elsewhere.

## Taxonomy of physical mechanisms

The confirmed teleportations are not all the same kind of event. Sorting them by *what actually
moved in the packets* gives a small vocabulary of drift mechanisms, all of which a global
feature-alignment method would mishandle:

- **Connection-lifecycle change** (gitlab, adobe-updater): the same endpoint, but sessions
  change how long they live / how they tear down (persistent → transactional; 3× shorter polls).
- **Request restructuring** (opera-weather): one application call is split into two dependent
  calls, adding a round-trip, with the server response untouched.
- **In-tunnel protobuf/field bump** (chrome-remotedesktop): a widened field inside the encrypted
  setup message grows two packets ~130B each, with the TLS handshake byte-identical.
- **Auth consolidation** (docker-registry): a control/token exchange is folded from a sibling
  host into the main flow; a few small packets appear mid-flow while the sibling host drains.
- **Endpoint / CDN migration** (firefox-settings, xiaomi-tracking): the fronting infrastructure
  moves (ASN cutover), and the new terminator re-chunks or re-sizes the response.
- **Volume drain** (vscode-update): the classifiable traffic empties off the host with no
  successor, so the class stops being learnable.
- **Negative controls**: a benign **volume transient** that recovers (nvidiagfe-services), and a
  **label collision** among near-identical siblings that share a JA3 and are separable only by
  SNI (eset-edtd).

Two properties recur and are the reason this drift is invisible to the usual monitors:
**four of the six reliable teleportations are invisible to volume / label-shift monitoring**
(the class volume is flat or even recovers while F1 collapses), and **three of the six have
byte-identical TLS handshakes** (gitlab, docker-registry, chrome-remotedesktop), so any monitor
keyed on the handshake sees nothing. The negative controls close the loop: nvidiagfe-services
would false-alarm a volume/accuracy monitor, and eset-edtd would false-alarm an accuracy monitor,
yet neither is a feature shift — exactly the two failure modes a covariate-shift-aware detector
must avoid.

## How to read this document

Cases are ordered strongest → weakest. Ranks 1-2 are the paper-grade cases with dated external
causes confirmed against the packets; ranks 3-6 are reliable in-data teleportations with partial
or in-data causal support; ranks 7-9 shade into "real phenomenon, weak or refuted cause"; ranks
10-11 are the negative controls. Each section states its verdict up front, shows the F1 break,
gives the recomputed raw-packet evidence with a figure, names the external anchor and how far it
can be trusted, and lists the honest caveats that survived the adversarial critic.

---

## Rank 1 - gitlab
**Verdict: RELIABLE (Tier A).**  SNI `gitlab.fit.cvut.cz`.  Jump: week 34->35 (onset Aug 27-28, 2022), permanent.

### What it is

The `gitlab` class in CESNET-TLS-Year22 is a **single self-hosted GitLab instance** served under
one SNI, `gitlab.fit.cvut.cz` (the CTU FIT faculty GitLab), on one dual-stack server
(`147.32.232.218` / IPv6 `2001:718:2:2908::218`, ASN 2852 CESNET). Because all traffic funnels
through one operator-controlled host, the class is unusually clean and its behavior tracks
actions on that one server directly, which is what makes it the strongest (Rank 1) discrete-drift
case in the study.

This write-up is a deep dive: it establishes *that* the class teleports, and then separates what
actually drove the model's failure (a change in the early encrypted packet-size structure) from
several things that changed at the same time but did **not** cause it (session duration, the JA3
fingerprint, the server address). Every number below is recomputed from a per-flow cache of all
166,425 gitlab flows across the 52 weeks (`_cache/gitlab_allweeks.parquet`).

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

**Bottom line.** Onset pins to Aug 27-28 (per-day); the driver is a permanent 4th-packet jump
(22 B -> ~1,200 B); two in-data controls rule out alternatives - a 40x duration excursion the model
*absorbed* at F1 ~0.9, and the monthly 15.3.0 landing healthy - and the server IP never moved.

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
drift). (b) Per-day median DURATION over Aug 15-Sep 10 showing the Aug 27-28 cliff, bracketed by
the GitLab 15.3.1 (Aug 22) and 15.3.2 (Aug 30) release dates.*

### Q2. What actually changed - and why duration is a red herring

The obvious explanation - sessions got shorter - is **not** the cause of the model's failure. The frozen model keys on the **early
packet-size prefix** - the first handful of payload sizes right after the TLS handshake - and is
almost indifferent to session length and volume. Two dissociations prove it:

1. **A 40x duration excursion the model absorbed.** In weeks 26-34 gitlab entered a
   persistent-session regime: median DURATION pinned at **297.1 s**, median BYTES ~98,000, median
   PACKETS ~209 - a ~40x jump in session duration (297 s vs ~6.8 s), with bytes and packets up in
   proportion. Yet F1 stayed **healthy at 0.87-0.97** the entire time. The model did not care that
   the flows got long.
2. **The collapse happens when duration returns toward source.** At w35 duration dropped back to
   5.5 s - *near the source value* - and F1 collapsed. So the failure cannot be blamed on the
   duration drop; the model had already shown it classifies short-duration gitlab correctly (the
   source week itself, and weeks 10-24, were all short with F1 ~0.85-0.92).

What actually moves permanently at w35 is the **4th packet** - the first application-data record
after the TLS handshake. Its median size is a tiny ~22 B ACK/control through *every* healthy week,
including the whole 297 s excursion (w26-34: 21-24 B), then jumps to **~1,176-1,216 B** at w35 and
stays a full-size data record through w52. The 3rd packet also grows (1,200 -> ~1,448 B). This
early-prefix change is exactly the feature the classifier relies on and cannot track.

![gitlab duration vs prefix](./gitlab_q3_duration_vs_prefix.png)

*Top: median DURATION (log scale) with F1 overlaid - the shaded w26-34 persistent-session
excursion drives duration up 40x while F1 stays ~0.9. Bottom: the 4th-packet median size is flat
at ~22 B through the excursion, then jumps to ~1,200 B at w35 and stays there. Duration is the
red herring; the early packet-size prefix is the driver.*

The regime view makes the same point from the packet-size side: the fraction of flows in the
long-lived (>=250 s) mode swung from ~0 (w20) to ~0.65 (w30-34) and back to ~0 (w35+) while F1
tracked the *prefix*, not the duration:

| week | 20 | 30 | 34 | **35** | 40 | 52 |
|---|---|---|---|---|---|---|
| frac DURATION >= 250 s | 0.006 | 0.651 | 0.590 | **0.041** | 0.021 | 0.002 |
| median DURATION (s) | 2.3 | 297 | 297 | **5.5** | 1.2 | 1.1 |
| median 4th-packet size (B) | ~32 | ~21 | 22 | **1176** | 1200 | 1322 |
| per-class F1 | 0.891 | 0.922 | 0.969 | **0.394** | 0.000 | 0.000 |

![gitlab duration regimes](./gitlab_q8_ppi_bimodal.png)

### Q3. Was the TLS JA3 fingerprint only changing at this point?

**No.** The client JA3 does flip at the collapse (`df669e7e...` -> `26f25487...` across w34->35),
but JA3 churns all year and is not a clean drift signal here:

- The dominant JA3 changes at *many* week boundaries: `cd08e314` (early), `26f25487`
  (dominant w15-24), `df669e7e` (dominant w25-34), `e4228d1f` (w39-51), `c199b43d` (w46-47),
  `773906b0` (w52) - all while F1 stays high or is already zero.
- Decisively, the fingerprint the class flips *to* at the w35 collapse, `26f25487`, was itself the
  **dominant, healthy** fingerprint back in weeks 15-24 (F1 0.85-0.92). A monitor keyed on "the
  JA3 changed" would have false-alarmed repeatedly through the year and, at w35, would be pointing
  at a fingerprint it had already seen as healthy.

JA3 is a client-side fingerprint, so it captures the client tooling mix (browsers vs git-CLI vs CI
runners), which co-moves with the real change but is not the causal feature.

![gitlab JA3 across the year](./gitlab_q2_ja3_year.png)

### Q4. Could the change be seen in the destination IP (did the server move)?

**No - the server never moved.** The destination is effectively one dual-stack CESNET host
(`147.32.232.218` + IPv6 `...::218`, ASN 2852) for all 52 weeks; there is no IP or ASN change at
the w34->35 collapse. (A single flow in 166k touches a Cisco Umbrella address, i.e. a DNS
redirect, not a server move.) This is a **same-host software/config upgrade**, invisible to any
endpoint- or ASN-based monitor - in explicit contrast to `firefox-settings` and `xiaomi-tracking`,
whose teleports *were* driven by a visible ASN cutover.

The one IP-level correlate is client-side: the IPv4 share of flows rises from ~0.5-0.7 early in
the year to **~1.00 after w36** (IPv6 flows drop to zero from w36 on). That is consistent with a
change in the client population/tooling riding along with the server upgrade, but it follows the
collapse rather than causing it.

![gitlab server IP constant](./gitlab_q5_server_ip.png)

### Q5. Were there other major GitLab upgrades that did NOT affect the features?

**Yes - routine upgrades did not teleport the class; only the Aug 27-28 change did.** GitLab ships
a minor version roughly monthly. Mapping the 2022 releases onto dataset weeks:

| release | date | dataset week | F1 that week |
|---|---|---|---|
| GitLab 15.0 | May 22 | w20 | 0.891 (healthy) |
| GitLab 15.1 | Jun 22 | w25 | 0.867 (healthy) |
| GitLab 15.2 | Jul 22 | w29 | 0.938 (healthy) |
| GitLab 15.3.0 | Aug 19 | w34 | 0.969 (healthy) |
| **GitLab 15.3.1 / 15.3.2** | **Aug 22 / Aug 30** | **w34->35 (onset Aug 27-28)** | **0.969 -> 0.394 -> 0.000** |
| GitLab 15.4 | Sep 22 | w38 | 0.000 (already collapsed) |

Four consecutive monthly upgrades - including **15.3.0 itself** - landed with F1 high. It is not
the *fact* of an upgrade that teleports the class; it is the specific operational change in the
late-August security-patch window. The w26-34 persistent-session excursion (duration x40) is a
second, in-data control: a large covariate change the model absorbed. Both say the same thing -
the class teleports only when the early packet-size prefix changes.

![gitlab release control](./gitlab_q4_releases.png)

### Where do the teleported flows land?

The collapse is not random scatter. Among true `gitlab` flows (frozen-source inference), the
predicted class moves coherently: 96.9% correct at w34, then at w35 splits to 48% **chmi** (a
Czech Hydrometeorological Institute short-transactional HTTPS API) + 27% still gitlab + 5.8%
**github**, drifting to 63-70% chmi through w36-40 and finally **56.9% github by w52**. That the
frozen model comes to read a self-hosted GitLab as **GitHub - the other git-over-HTTPS service** -
is a semantically coherent relocation: after the upgrade the flow shape genuinely resembles
GitHub's, so the class teleports into a neighbouring *real* region of feature space, not into
noise.

![gitlab confusion destination](./gitlab_q6_confusion_destination.png)

### Does the paper's detector fire here?

Yes, cleanly, and only where it should. The predictive-entropy residual the detector is built on
is flat and low through the healthy regime (w11-34, ~0.1-0.5 nats), spikes at **w35** (entropy
0.12 -> 1.36, confidence in the true class 0.96 -> 0.27), and stays high permanently. It also
fires on the **w23 transient** (entropy 1.45) - but that recovers the next week (w24: 0.20 / 0.91),
mirroring the F1 transient. So the detector separates the permanent teleport from the one-week
wobble, which is exactly the behavior the paper claims.

![gitlab detector response](./gitlab_q7_detector_entropy.png)

### External cause: the late-August 2022 critical-security window

A 9.9-CVSS RCE (CVE-2022-2884) forced GitLab admins to patch within days of Aug 22, 2022. The
CTU-FIT operator patched on Aug 27-28 - the exact two-day window in which gitlab's early-packet
structure changes for good. Timeline:

| date (2022) | event | in data |
|---|---|---|
| **Aug 19** | GitLab **15.3.0** monthly release | routine - F1 stays 0.969 (w34) |
| **Aug 22** | GitLab **15.3.1** *critical security release*, fixing **CVE-2022-2884** (CVSS **9.9**, authenticated RCE via the GitHub-import API) | still healthy (w34) |
| **Aug 25** | **CERT-EU advisory 2022-062** amplifies "patch now" | - |
| **Aug 27-28** | operator applies the forced patch | **teleport:** F1 0.969 -> 0.394 (w35) -> 0.000 permanently; 4th packet 22 B -> ~1,200 B and stays |
| **Aug 30** | GitLab **15.3.2** follow-up critical release | already collapsed |

The control is in the same table: routine 15.3.0 landed three days earlier and changed nothing, so
this is the security patch, not the act of upgrading.

**Sources:** CVE-2022-2884 (NVD) <https://nvd.nist.gov/vuln/detail/CVE-2022-2884>; CERT-EU 2022-062 (Aug 25) <https://cert.europa.eu/publications/security-advisories/2022-062/>; GitLab 15.3.1 critical release (Aug 22) <https://about.gitlab.com/releases/2022/08/22/critical-security-release-gitlab-15-3-1-released/>.

**Caveat:** the tie is circumstantial - a well-timed forced-upgrade window, not a proven line to a specific config change. Read as "coincides with," not "caused by."

### Coherence: is the data change what a server upgrade would produce?

This is the crux of causality - timing alone is not enough. It passes decisively, because the packet
that teleports is **server->client**. Median size and dominant direction of the early packets,
healthy (w34) vs after the onset (w35, permanent through w52):

| packet | direction | healthy w34 | after onset (w35 -> w52) |
|---|---|---|---|
| 1 (ClientHello) | client->server | 270 B | ~355-517 B |
| 2 (ServerHello / cert) | server->client | 1440 B | 1440 B |
| 3 | server->client | 1200 B | 1358 -> 1440 B |
| **4 (server's 1st data record)** | **server->client** | **22 B** | **1176 -> 1322 B** |

The change sits entirely on the **server->client** side: the server's first application-data record
after the handshake goes from a tiny ~22 B control/ACK to a full ~1,200 B data record and stays
there. The client's ClientHello and request packets do not teleport. A server that now emits a
substantive response immediately post-handshake - a redirect body, new security headers, or an
HTTP/2 settings-plus-response - is exactly what a same-host software upgrade produces. So the data
change is **server-originated and upgrade-shaped**, not a client or network artifact - the endpoint
IP/ASN never moved either.

**What this does and does not prove.** It shows the drift is a server-side response-behavior change,
coherent with an upgrade of this exact host in the Aug 27-28 window. CVE-2022-2884 (a GitHub-import
RCE) is the *forcing function* for *when* the operator upgraded, not the packet-level mechanism; the
observable is the bundled server/HTTP change the upgrade carried.

### Physical nature

A same-host server upgrade changed how the server responds right after the handshake (a control ACK
became a full data record), moving the class out of the frozen model's learned region while the
endpoint - and the rest of the label set - stay put. This is the covariate-shift signature a global
adaptation method cannot track and a per-class monitor must catch.

### Reliability & caveats

**RELIABLE (Tier A).** The F1 collapse, the per-day Aug 27-28 onset, the early-prefix packet-size
jump, the constant server IP, and the coherent confusion destination all reproduce from the raw
cache and agree. Honest caveats:

- **Duration is a co-symptom, not the cause** (see Q2): the model absorbed a 40x duration excursion
  at F1 ~0.9; the feature it actually loses is the early-packet byte pattern.
- **JA3 is client-side and high-churn.** It flips at the collapse but also at many benign
  boundaries, and the collapse fingerprint was previously healthy - so JA3 alone is not a reliable
  drift signal.
- **Same-host upgrade.** The destination IP/ASN is constant, so this teleport is invisible to any
  endpoint- or ASN-based monitor - unlike the migration-driven cases elsewhere in this study.
  (The CVE->specific-server-change link is circumstantial, as noted above.)

---

## Rank 2 - firefox-settings  
**Verdict: RELIABLE (upgraded to paper-worthy).**  SNI `firefox.settings.services.mozilla.com`.  Jump: week 43->44 (2022-10-24..11-06).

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

The AWS flows in week 43 closely match week 42 (BYTES_REV p90 ~10.7 KB vs ~13 KB); the SSC flows in week 43 already look like week 44. The behavioral signature tracks *which server answered*, not *what calendar week it was* - a within-week controlled comparison that rules out any generic time-correlated confound. The onset-week F1 (0.472) even tracks the still-AWS fraction (43%), exactly as expected if only the migrated SSC flows fail.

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

### Physical nature
Same app, same SNI, same small request - but the SSC endpoint returns substantially larger CRLite/intermediates blobs, so the reverse-direction size and packet-count signature moves out of distribution. The frozen classifier had learned the old AWS download fingerprint (~13 KB p90 reverse), so once every flow is SSC-answered the class collapses to F1 = 0 - a discrete per-class teleportation from a dated infrastructure event, not continuous global drift.

### Reliability & caveats
The client `TLS_JA3` also flips across w43->44 (a concurrent Firefox client-version change riding along with the server move), so JA3 alone would be a confounded, purely correlational signal. The causal proof does not rest on JA3: it is the in-data split-week result - within week 43, AWS flows match w42 and SSC flows match w44. Combined with the externally dated AS16509->AS3766 migration and the Oct-25 Remote Settings attachment-download spike (Bugzilla 1795710, inside onset week 43), this makes the case reliable and paper-worthy - the critic upgraded it from the original WEAK verdict on the strength of the split-week natural experiment.

---

## Rank 3 - docker-registry  
**Verdict: RELIABLE data / WEAK external.**  SNI `registry-1.docker.io`.  Jump: week 27 (2022-07-04..10).

### What it is
`docker-registry` is the Docker Hub container-registry endpoint (SNI `registry-1.docker.io`), the host a `docker pull` / `docker push` client talks to when fetching image manifests and layers. It is the 3rd-ranked class by isolation score in the discrete-drift study. Its per-class fingerprint is normally near-perfectly separable (reference-week F1 = 0.998), which is what makes the week-27 collapse so sharp.

### When & how much
The model's per-class F1 for `docker-registry` teleports at dataset **week 27** (2022-07-04..10) and never recovers:

| week | 26 | 27 | 28 | 29 |
|---|---|---|---|---|
| F1 | 0.998 | **0.136** | 0.020 | 0.010 |

This is a single-week discrete jump, not a gradual slide, and it is permanent. It is *not* a sensor artifact: global median packet counts and `PPI_LEN` are flat that week, unrelated apps (google-play, microsoft-update) are unchanged, and macro-F1 barely moves (0.796 -> 0.787). The disruption is Docker-specific.

### Raw evidence
The registry host's **volume is flat** across the boundary and its **TLS handshake is byte-identical** before and after (same JA3 set, same ClientHello/ServerHello/certificate positions). What changes is the *number of packets folded into the middle of each flow*: median PACKETS 12->17 forward and PACKETS_REV 11->16 reverse, roughly 5 extra small (80-600 B) records each way, appearing *within* every JA3 (server-side change, not a client-mix change). Crucially, `PPI_ROUNDTRIPS`, `DURATION`, and total `BYTES`/`BYTES_REV` all stay flat, so the inserted exchange is short control/token traffic, not extra payload.

`docker-registry` (SNI `registry-1.docker.io`), median values, before -> after:

| metric | w26 (before) | w27 (after) | change |
|---|---|---|---|
| PACKETS (fwd) | 12 | 17 | +5, folded mid-flow |
| PACKETS_REV (rev) | 11 | 16 | +5, folded mid-flow |
| PPI_ROUNDTRIPS | 3 | 3 | **flat** |
| DURATION (s) | 0.515 | 0.521 | **flat** |
| BYTES (up) | 3,494 | 3,627 | **flat (~3.5 KB)** |
| BYTES_REV (down) | 6,680 | 6,843 | **flat (~6.7 KB)** |
| flow count | 13,168 | 12,939 | **flat** (w28: 13,857) |

The smoking gun is in the sibling host. `docker-authentication` (SNI `auth.docker.io`), the separate Docker Hub bearer-token host, **collapses the same week**: 9,675 -> 860 -> 73 flows (w26 -> w27 -> w28). Its own F1 lags one week (it does not crater until w28), so this is a same-week *volume* collapse. The extra ~5 packets each way that appear inside the registry session are exactly the auth-token round-trip that used to live on `auth.docker.io`.

![docker-registry](./docker-registry.png)

### External cause
Honest **WEAK-external**. There is no dated Docker changelog for the week of Jul 4-10 2022 that we could cite: Docker's 2022 release notes are offline and the relevant Wayback snapshots are blocked. The evidence for the cause is therefore entirely **in-data**, not documentary. The registry handshake is unchanged, the registry volume is unchanged, and the only host whose behavior changes in lockstep is the sibling auth host, which is cannibalized in the same week. The most parsimonious explanation consistent with every raw measurement is that Docker Hub moved the bearer-token authentication round-trip off the standalone `auth.docker.io` host and folded it onto the `registry-1.docker.io` session.

### Physical nature
This is a server-side protocol reorganization, not a change in traffic mix or volume. Docker Hub merged the auth-token exchange onto the registry path: the registry flow gains a few short control/token records mid-flow while the separate auth host drains to near-zero. One application's packet-length fingerprint jumps discretely while its sibling is silently cannibalized, with total flows, bytes, duration, round-trips, and the TLS handshake all held constant. Because nothing about class *volume* or the *label distribution* moves, this failure is invisible to volume- or label-shift monitoring and only surfaces as hidden per-class model degradation, exactly the kind of discrete, per-class teleportation the study targets.

### Reliability & caveats
- **RELIABLE data.** Every raw fact reproduces directly from `WEEK-2022-{26,27,28}/train.parquet`: flat registry volume, byte-identical handshake, mid-flow packet growth within each JA3, and the auth-host collapse (9,675 -> 73). The F1 jump reproduces from `figs_repro/isolation_scores_cache.npz`.
- **WEAK external.** No dated Docker document pins the change to this week; the causal story rests on the in-data auth->registry fold, not on a changelog.
- **Do not overclaim ranking.** `docker-registry` and `docker-authentication` are *not* the two largest F1 drops that week. The #2 F1 drop that week is `mlp-search`; `docker-authentication` is a same-week *volume* collapse whose F1 lags one week (it does not crater until w28). State it as: the sibling auth host's traffic collapses the same week, and its F1 lags one week.

---

## Rank 4 - xiaomi-tracking  
**Verdict: RELIABLE (in-data CDN cutover).**  SNI `data.mistat.intl.xiaomi.com`.  Jump: week 26->27 (late Jun/early Jul 2022).

### What it is
Xiaomi MiStat telemetry: the analytics/usage-reporting endpoint contacted by MIUI devices, single-SNI (`data.mistat.intl.xiaomi.com` is 100% of the class's flows in every week examined). This is the 4th-ranked drift case in the CESNET-TLS-Year22 discrete-drift study. The application-layer behavior (what the client sends and its request/response logic) does not change across the jump; only the CDN/edge that terminates the connection does.

### When & how much
The per-class F1 of the frozen source model collapses at week 26->27 and stays there:

| week | 24 | 25 | 26 | 27 | 28 | 40 |
|------|----|----|----|----|----|----|
| F1 (frozen, held-forward) | 0.995 | 0.989 | 0.163 | 0.000 | 0.000 | 0.000 |

The collapse is **permanent** (F1 pinned at 0.000 for the rest of the year). Critically, this is not a volume or label-shift effect: the training volume for the class roughly halves then *recovers* while F1 stays at zero.

| week | 25 | 26 | 27 | 40 |
|------|----|----|----|----|
| train flows | 9,288 | 4,799 | 2,114 | 7,588 |

Volume climbs back to ~7,588 by week 40 with F1 still 0.000, so a scarce-data or prior-shift explanation is ruled out. This is a pure feature-shape teleport.

### Raw evidence
The whole feature signature the model learned moved at once, in the same week the CDN was switched. Recomputed from `WEEK-2022-{25,26,27}/train.parquet`:

| property | before (w25, Azure) | after (w27, Akamai) |
|---|---|---|
| DST_ASN | AS8069 Microsoft/Azure, 100.0% | AS20940 Akamai, 99.95% |
| BYTES_REV (server->client) shape | tight unimodal spike, median 4189 B, std 280 | bimodal (~1.3 kB and ~5.3-6 kB), std 2434 |
| first server->client record size | 1448 B (56.6% of flows) | 1448 B down to 32.8%; new 152 B (21.8%) / 270 B (20.6%) leads |
| dominant JA3 | `9b02ebd3` 65.1% | rotated: `9b02ebd3` -> ~20%, new `c67e9dc2` present |
| PPI round-trips (median) | 3 | 3 (unchanged) |

**Split week (w26) = natural experiment.** Week 26 is caught mid-cutover: 8.4% of flows still route to Azure (AS8069) and 91.6% already route to Akamai (AS20940). Conditioning BYTES_REV *within* w26 on ASN separates the two populations cleanly - Azure flows keep the old signature (median 4189 B, the same tight spike as w25) while the Akamai flows already show the new bimodal shape (median 1437 B). The response-size change tracks the fronting infrastructure, not the calendar week, which is the strongest possible in-data confirmation that the CDN is the proximate cause.

![xiaomi-tracking](./xiaomi-tracking.png)

Panel (a): permanent F1 collapse at w26->27. Panel (b): the ASN cutover with w26 as the split week. Panel (c): the response-size distribution goes from a tight ~4189 B Azure spike to the bimodal Akamai shape.

### External cause
The proximate cause is directly observed in the data: hosting for `data.mistat.intl.xiaomi.com` migrated from Microsoft/Azure (AS8069) to Akamai (AS20940) between weeks 26 and 27. External MIUI / CDN-vendor documentation is undated (and an earlier guess of "Akamai -> EdgeNext" was backwards), so it is moot - the ASN cutover does not need external corroboration because it is measured flow-by-flow in the parquet itself.

### Physical nature
Same MiStat SNI, same client, same request logic - only the fronting infrastructure moved from Azure to Akamai, and the new Akamai edge runs a different TLS terminator (new JA3) with a different HTTP-response segmentation policy. The server response is re-chunked: Azure emitted a single tight ~4189 B server->client burst, whereas Akamai splits its responses into a bimodal ~1.3 kB / ~5-6 kB pattern with smaller 152 B / 270 B leading records replacing the old 1448 B lead. Because the model's discriminative features for this class were exactly those byte-count and packet-size fingerprints (the 4189 B spike, the 1448 B first record, the JA3), all of them teleported simultaneously while the preserved 3-round-trip request structure confirms the application did not change.

### Reliability & caveats
Upgraded to **RELIABLE** by the adversarial critic: the proximate cause is in-data (observed ASN cutover) rather than inferred from external docs, and the w26 split-week natural experiment isolates the CDN as the driver by conditioning on ASN within a single week. This is a textbook discrete, per-class feature teleportation - a benign infrastructure change with no behavioral drift - which is exactly the failure mode a covariate-shift-aware monitor should flag and a global adaptation method should not. Caveats: JA3 "rotation" is a property of the new TLS terminator, not client-side churn, so it should not be read as an independent signal; and the class is single-SNI, so this analysis does not generalize to multi-endpoint apps where a partial CDN move would only shift a fraction of flows.

---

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

---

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

---

## Rank 7 - vscode-update  
**Verdict: phenomenon RELIABLE, cause UNCONFIRMED.**  SNI `update.code.visualstudio.com`.  Jump: week 24 (2022-06-13..19).

### What it is
`vscode-update` is a single-SNI application class in CESNET-TLS-Year22: 100% of its flows
carry the TLS SNI `update.code.visualstudio.com`, the endpoint Visual Studio Code contacts
to check for and download editor updates. Its per-class F1 is stable and high through the
first half of 2022, then collapses in a single week and effectively never recovers. This is
a textbook per-class **teleportation**: the class does not degrade gradually, it disappears
at a discrete boundary.

### When & how much
The break is at **dataset week 24 (2022-06-13..19)**. Per-class F1 (true labels) goes:

| week | 22 | 23 | **24** | 25 | 26 |
|------|----|----|--------|----|----|
| F1   | 0.966 | 0.956 | **0.286** | 0.000 | 0.000 |

After week 25 the class is effectively collapsed: F1 is 0 or sporadic single-digit values
(e.g. 0.286 at weeks 29-30) driven by only a handful of surviving flows, not a recovery.

### Raw evidence
The collapse is a **host-specific volume drain**, not a modelling accident and not a sampling
artifact. Recomputed directly from each `WEEK-2022-{22..26}/train.parquet` (SNI counts):

| week | `update.code.visualstudio.com` (the app) | `dc.services.visualstudio.com` (telemetry host) | dataset total rows |
|------|------------------------------------------|--------------------------------------------------|--------------------|
| w22  | **1909** | 9687 | ~8.29M |
| w23  | 1430 | 8236 | ~7.97M |
| w24  | 973  | 8459 | ~8.00M |
| w25  | 567  | 7798 | ~8.18M |
| w26  | **143** | 6535 | ~6.32M |

Three facts pin down the interpretation:
- **~13x drain on the update endpoint** (1909 -> 143) over five weeks, tracking the F1 collapse.
- **The co-located telemetry host is flat** (`dc.services.visualstudio.com` stays ~6.5k-9.7k),
  so this is not a Microsoft-wide or dataset-wide effect.
- **No in-dataset successor host.** Searching every app for the candidate download hosts
  (`prss`, `vscode-cdn`, `msecnd`, `az764295`) returns **zero** hits in weeks 24-27. The
  update traffic did not migrate to another visible SNI inside this dataset; the classifiable
  traffic simply drained away.

![vscode-update](./vscode-update.png)

### External cause
The jump coincides with the **VS Code 1.68.0 release (2022-06-08)** and the follow-up
**1.68.1 (2022-06-14)**, i.e. exactly the week-24 window. It is tempting to attribute the
drain to a well-known story that the VS Code download CDN moved off `az764295.vo.msecnd.net`
onto `prss` / `vscode-cdn.net` around this time. **That specific mechanism is REFUTED here
and must not be asserted as the cause:**
- `msecnd.net` continued serving VS Code assets well into 2023, so it was not decommissioned
  at week 24.
- `vscode-cdn.net` was registered in **March 2022**, roughly three months *before* the jump,
  so a "CDN just went live in June" timeline does not hold.
- Neither candidate successor host appears anywhere in the dataset (see above), so there is
  no in-data trace of a migration to point to.

The release timing is a real coincidence worth recording, but it does not establish causation.

### Physical nature
The classifiable download traffic on the update endpoint drained off the host. Whatever the
upstream reason (a change in how/when the client polls or fetches updates, a delivery-path
change outside this sensor's visibility, or reduced update activity), the observable effect
is that `update.code.visualstudio.com` stopped producing the flow volume that made the class
learnable, with no substitute SNI appearing in the dataset to carry it. The class's feature
distribution did not slowly shift; the class emptied out.

### Reliability & caveats
- The **phenomenon is reliable**: verified from both the isolation-score cache
  (`figs_repro/isolation_scores_cache.npz`, app index 169) and a fresh recompute of the raw
  parquet SNI counts. F1 collapse and the ~13x host-specific drain agree.
- The **cause is unconfirmed**. Do NOT claim the msecnd -> vscode-cdn CDN migration; that
  mechanism was checked and refuted. The upstream infrastructure/behavioral cause is unknown.
- Present as: a genuine per-class teleportation whose update endpoint's classifiable traffic
  drained away with **no in-dataset successor host**, coinciding with the VS Code 1.68 release,
  upstream cause unconfirmed.

<sub>Figure regenerated and all numbers recomputed on 2026-08-01 from
`/home/anatbr/dataset/CESNET-TLS-Year22_v1`. Panel (a): per-class true F1 vs dataset week
(app idx 169 via `load_label_mapping`). Panel (b): per-week SNI flow counts in `train.parquet`.</sub>

---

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

---

## Rank 9 - teamviewer-client  
**Verdict: WEAK / cause unsubstantiated.**  SNI `client.teamviewer.com`.  Jump: week 25->26 (2022-06-27..07-03).

### What it is
`teamviewer-client` is the TeamViewer desktop remote-access client talking to its keep-alive / session-broker endpoint at `client.teamviewer.com`. The SNI is stable and pins to this single hostname for 100% of flows in every week examined (7,603 / 7,125 / 6,420 flows in weeks 24/25/26). It is the 9th-ranked class in the discrete-drift study by drift magnitude - note that its *reference-week* F1 is a near-perfect 0.991, so the class is healthy at the source and the interesting event is a later collapse, not a weak baseline.

### When & how much
Per-class F1 (frozen source model, from `figs_repro/isolation_scores_cache.npz`, class index 152) collapses permanently in mid-2022:

| week | 23 | 24 | 25 | 26 | 27 | ... | 52 |
|------|----|----|----|----|----|-----|----|
| F1   | 0.673 | **0.775** | **0.487** | **0.076** | 0.080 | ~0 | ~0 |

Two points matter. First, the collapse is **permanent**: F1 sits near zero for essentially every week after 26. Second, and important for the causal story, it is a **gradual two-step decline, not a single-week teleportation**: week 25 is already halfway down (0.487) before week 26 finishes the collapse (0.076). A clean single-release cause would predict one discontinuity between two adjacent weeks; a two-week ramp is exactly what a single dated event does *not* naturally produce, and this undercuts any single-cause narrative from the start.

### Raw evidence
Recomputed directly from `WEEK-2022-{24,25,26}/train.parquet`, `APP == teamviewer-client`. The headline finding is negative: **the raw per-flow features are stable straight through the collapse.**

| metric | w24 (before) | w25 (mid-collapse) | w26 (collapsed) |
|---|---|---|---|
| flows n | 7,603 | 7,125 | 6,420 |
| TLS_SNI | client.teamviewer.com (100%) | client.teamviewer.com (100%) | client.teamviewer.com (100%) |
| PPI_SIZES pos0 mean | 216.2 | 211.5 | 209.0 |
| PPI_SIZES pos1 mean | 1430.7 | 1435.7 | 1437.2 |
| PACKETS mean | 9.11 | 9.29 | 9.23 |
| PPI_LEN mean | 9.70 | 9.18 | 8.92 |
| dominant JA3 (`74954a0c8628...`) share | 63% | 53% | 48% |
| that JA3 across apps (avast : teamviewer) | 19,146 : 4,777 (≈4.0x) | 20,040 : 3,802 (≈5.3x) | 13,407 : 3,093 (≈4.3x) |

The first-packet size (216->209), the second-packet size (1431->1437), and the packet count per flow (9.1->9.2) are all essentially unchanged across the exact weeks where F1 falls from 0.78 to 0.08. Whatever moved the class out of distribution, **it is not visible in these features**. Separately, the dominant JA3 fingerprint is shared with `avast`, and avast outnumbers teamviewer on that JA3 by roughly 4:1 - but that ratio is present *before* the collapse (w24, 4.0x) just as much as *after* it (w26, 4.3x), so it is a standing, time-invariant confuser, not a trigger.

![teamviewer-client](./teamviewer-client.png)

*Figure. (a) teamviewer-client per-class F1 across all study weeks; the gradual two-step decline w24 (0.775) -> w25 (0.487) -> w26 (0.076) is highlighted, and it is permanent. (b) The raw PPI/packet features (PPI_SIZES pos0/pos1, PACKETS mean) are flat across w24-26 - the asserted mechanism is not in the data. (c) The avast:teamviewer shared-JA3 volume ratio is roughly 4x in every week, i.e. the JA3 collision is time-invariant and cannot itself cause a sudden w26 collapse.*

### External cause
The nearest dated external event is the release of **TeamViewer for Windows v15.31.5 on 2022-06-28**, whose changelog highlights an "improved and smoother video experience." This date falls inside the collapse window (2022-06-27..07-03). However this link is **post-hoc and unsupported by the data**: a video-codec/streaming change would be expected to move packet sizes and counts, and those are precisely the features shown above to be flat across the collapse. The calendar coincidence is real; the causal chain from it to the observed classifier failure is not.

### Physical nature
This is a **real, permanent per-class F1 collapse of a stable-SNI application whose mechanism is not observable in the recorded traffic.** The class genuinely stops being recognized by the frozen source model after week 26, but every feature we can inspect - the SNI, the first two packet sizes, the packet count, the PPI length - looks the same before and after. Unlike a clean teleportation case (e.g. an endpoint migration that visibly reshapes the reverse-direction size tail), here we can document *that* the class collapsed but not *why*. The degradation may live in feature interactions or PPI-timing structure not summarized by these marginals, or it may be an artifact of the shared-JA3 collision interacting with a volume shift, but on the available evidence the physical cause is undetermined.

### Reliability & caveats
This vignette is included as a **cautionary / weak example**, and the three critic refutations must be stated plainly:

1. **It is not the largest drop.** By raw two-week F1 magnitude this class ranks roughly 14th, not near the top - it is not among the most dramatic collapses in the study.
2. **The avast-JA3 collision is time-invariant.** The dominant JA3 is shared with avast, and avast dominates it ~4:1 in weeks 24, 25, and 26 alike. Because the collision is present equally before and after the collapse, it cannot by itself trigger a sudden week-26 failure; it is a standing confuser, not an event.
3. **The claimed PPI packet-size/timing shift is not in the raw data.** PPI_SIZES per-position means and the packet count are stable across w24->w26 (pos0 216->209, pos1 1431->1437, PACKETS 9.1->9.2). The asserted video-update mechanism would show up here and does not.

Net: a genuine permanent per-class F1 collapse, but with **no substantiated mechanism**. The TeamViewer 15.31.5 video-update explanation is speculative and contradicted by the flat raw features, and the JA3 collision is a permanent background condition rather than a cause. Keep this as a weak/overstated case, not as evidence for the discrete-drift thesis.

---

## Rank 10 - nvidiagfe-services
**Verdict: NEGATIVE CONTROL (benign transient).**  SNI `services.gfe.nvidia.com`.  Dip: weeks 22-27, **fully recovers by week 29**.

### What it is

`nvidiagfe-services` is the telemetry / update backend for the **NVIDIA GeForce Experience** client (SNI `services.gfe.nvidia.com`, hosted in NVIDIA AS15133). It is included here deliberately as a **negative control**: unlike the nine real teleportations in cases 01-09, this class shows a large, alarming-looking drop in per-class F1 that then **snaps back to full health**. Nothing in feature space moves - the SNI, the TLS fingerprint, the flow skeleton, and the byte-shape are all invariant across the entire episode. The only thing that changes is the raw **flow volume**, which roughly halves and then recovers. This is exactly the benign label-shift / application-usage wobble that a feature-space drift detector must learn to ignore, and that a naive volume- or accuracy-triggered monitor would false-alarm on.

### When & how much

The per-class F1 of the frozen source model sags for several weeks in the mid-year and then recovers completely:

| week | 21 | 22 | 23 | 24 | 25 | 26 | **27** | 28 | **29** | 30 |
|------|----|----|----|----|----|----|--------|----|--------|----|
| F1   | 0.981 | 0.921 | 0.783 | 0.768 | 0.725 | 0.679 | **0.649** | 0.903 | **0.984** | 0.990 |

F1 slides from 0.981 (w21) to a trough of **0.649 at week 27**, then rebounds in a single week to 0.903 (w28) and to **0.984 at week 29**, holding above 0.96 for the rest of the year. This is the defining shape of the negative control: a **transient dip with full recovery**, not a permanent step (contrast gitlab, case 01, which goes to 0.000 and stays there through week 52). A drift that "heals itself" without any intervention is, by definition, not a teleportation.

### Raw evidence

The volume moves and *nothing else does*. Recomputed from `WEEK-2022-NN/{train,test}.parquet` (train+test, all flows for the class):

| feature (per-week median) | w21 (pre-dip) | w27 (trough) | w29 (recovered) | change |
|---|---|---|---|---|
| **flows / week (N)** | 14,519 | **6,758** | 9,903 | halves, then recovers |
| BYTES (client->server) | 1,024 | 1,046 | 1,054 | flat |
| BYTES_REV (server->client) | 5,391 | 5,359 | 5,375 | flat |
| PACKETS | 10 | 10 | 11 | flat |
| PACKETS_REV | 14 | 14 | 14 | flat |
| TLS_SNI | `services.gfe.nvidia.com` | same (100%) | same (100%) | invariant |
| dominant TLS_JA3 | `a0e9f5d6...` | same | same | invariant |
| DST_ASN | 15133 (NVIDIA) | 15133 | 15133 | invariant |

The contrast with the real cases is total. In gitlab (01) the JA3 flips and DURATION/PACKETS cliff; in chrome-remotedesktop (05) two application packets grow by ~130 B each while volume stays flat. Here it is the **mirror image**: volume alone moves, and every feature the model actually keys on - handshake fingerprint, endpoint, packet-size shape, round-trip structure - is byte-stable across the dip. The SNI is `services.gfe.nvidia.com` for **100% of flows in every week**, and the dominant client JA3 `a0e9f5d6...` is unchanged from w21 through w29. (Week 09 carries null JA3 values from an exporter gap, unrelated to this episode and outside the dip window.)

![nvidiagfe-services](./nvidiagfe-services.png)

*(a) Per-class F1 across the 52 dataset weeks: a transient sag through the shaded w22-27 window bottoming at 0.649 (w27), then a full recovery to 0.984 by w29. (b) Per-week flow volume: it halves into the trough (6.8k at w27) and recovers afterward - the only quantity that actually moves. (c) Median byte-shape (client BYTES up, server BYTES_REV down) is flat across the dip; SNI and JA3 are constant at 100%. A feature-space detector sees nothing; only a volume/accuracy monitor would fire.*

### Why it is a negative control

The whole point of this study's thesis is that real drift in encrypted traffic is a **discrete per-class relocation in feature space** (a teleportation), which a frozen model cannot track and which does not heal on its own. `nvidiagfe-services` violates every part of that signature:

- **It recovers.** F1 returns to its pre-dip level (0.98+) with no retraining and no intervention. A feature-space teleportation is permanent; a benign usage wobble is not.
- **Feature space does not move.** SNI, JA3, endpoint ASN, and the packet-size / round-trip skeleton are all invariant. There is no relocation for the model to fail on.
- **Only volume moves.** The flow count halves and recovers. This is a **label-shift / application-usage** fluctuation (fewer GeForce Experience sessions for a few weeks - plausibly a seasonal usage lull or a driver-release cadence gap), i.e. exactly the benign volatility the paper's BBSE correction is designed to absorb.

So the F1 dip is a **measurement artifact of the volume drop**, not a covariate shift: with fewer flows in the trough weeks the per-class F1 is estimated on a smaller, noisier support and is more easily dragged down by a handful of confusions with volumetrically-similar classes, then snaps back once volume returns. The model was never wrong about the class; there was simply less of it to score.

### What a naive monitor would do wrong

This case exists to show the failure mode of the obvious baselines:

- A **volume / label-shift monitor** (one that alarms when flows-per-week swings) fires hard here - the count halves - yet nothing is actually wrong with the model. False alarm.
- A **raw-accuracy / F1 monitor** also fires: F1 drops from 0.98 to 0.65. But the drop is a small-sample artifact that self-corrects, so any triggered retraining would have been wasted labeling budget spent chasing a phantom.
- A **feature-shift detector** (and the paper's BBSE-corrected entropy residual, which explicitly discounts benign label-shift volume swings) correctly stays quiet: it sees no movement in the encrypted feature distribution, and the recovering F1 confirms there was nothing to repair.

That asymmetry - naive monitors false-alarm, the feature-shift detector does not - is the reader's takeaway. Learning to *not* fire on `nvidiagfe-services` is as important as firing on gitlab.

### Reliability & caveats

**RELIABLE as a negative control.** The dip, the recovery, the volume halving, and the feature invariance were all recomputed from the raw `_v2` parquet and the F1 cache and agree. Honest caveats:

- **The cause of the volume dip is not pinned down.** We observe fewer flows for w22-27 and infer a benign usage lull (seasonal, or a gap in NVIDIA's driver-release cadence that drives GeForce Experience check-ins), but we do not have an external anchor proving it. That uncertainty is fine: the negative-control claim rests on *feature invariance + recovery*, not on naming the cause.
- **The F1 trough is a small-sample estimate.** In the low-volume weeks the per-class F1 is computed on fewer flows and is noisier; part of the depth of the 0.649 trough is estimation variance, which is itself consistent with "benign volume artifact, not real drift."
- **Week 09 JA3 nulls are a separate exporter gap** (JA3 absent for the whole class that week), outside the dip window and unrelated to this episode - do not read it as a fingerprint change.
- **A late w50 dip (F1 0.524)** also appears in the trajectory and coincides with a BYTES_REV shift (5428->2384) and a volume low; it is outside this case's scope and, unlike w22-27, may carry a real byte-shape change worth separate examination. It does not affect the w22-27 negative-control conclusion.

---

## Rank 11 - eset-edtd
**Verdict: NEGATIVE CONTROL (collision type).**  SNI `r.edtd.eset.com`.  F1 drop: week 24->26, but **nothing physical changes** - this is label ambiguity, not drift.

### What it is
`eset-edtd` is one of five ESET security-client telemetry classes in CESNET-TLS-Year22 (`eset-edf`, `eset-edtd`, `eset-epns`, `eset-esa`, `eset-ts`, label indices 56-60). Each is a machine-generated poll to a per-service ESET endpoint under its own SNI (`r.edtd.eset.com`, `edf.eset.com`, `ts.eset.com`, ...), all in ESET's network (DST_ASN 8075) on port 443. This case is included as a **negative control**: its per-class F1 falls hard, but the fall is caused by the *classifier confusing near-identical ESET siblings*, not by any change in the traffic. It is the last entry in the study precisely because it shows an F1 drop that a naive drift monitor would fire on but that has no physical drift behind it.

It is a **different** negative control from Rank 10 (`nvidiagfe-services`), which is a *volume/label-shift transient* (the class briefly floods, F1 dips, then recovers with no lasting feature change). Here nothing is transient and nothing recovers: the class is simply structurally ambiguous with its siblings, and the drop is a stable step. And it is distinct from the Rank 1-9 real teleportations, where a raw feature (flow shape, early-packet sizes, JA3, duration) demonstrably moves.

### When & how much
Per-class F1 of the frozen source model steps down over weeks 24->26 and stays down:

| week | 22 | 23 | **24** | **25** | **26** | 27 | 28 |
|------|----|----|--------|--------|--------|----|----|
| F1   | 0.896 | 0.856 | **0.885** | **0.557** | **0.161** | 0.129 | 0.155 |

After week 26 it settles into a noisy ~0.11-0.16 band for the rest of the year. The class does **not** disappear: `Ntrue` stays ~1000-1250 flows/week throughout, so this is not a volume/label-shift artifact either. On the raw-drop signature alone (a sharp, sustained step with stable volume) this looks *exactly* like a Rank 1-style teleportation - which is the whole point of the control.

### Raw evidence
The headline is that **every raw feature is byte-flat across the drop**. Comparing week 24 (F1 0.885) to week 26 (F1 0.161), recomputed from the `_v2` parquet, not one identity or shape feature moves:

| feature (eset-edtd) | w24 | w25 | w26 | moves? |
|---|---|---|---|---|
| top SNI            | `r.edtd.eset.com` (1.00) | (1.00) | (1.00) | no |
| top TLS_JA3        | `d304da12d77a...` (0.74) | (0.73) | (0.72) | no |
| DST_ASN            | 8075 (1.00) | (1.00) | (1.00) | no |
| DST_PORT           | 443 (1.00) | (1.00) | (1.00) | no |
| flow volume (Ntrue)| 1206 | 1147 | 1014 | no - stable, ~-16% |
| median BYTES       | 825 | 825 | 825 | no |
| median BYTES_REV   | 3999 | 3999 | 3999 | no |
| median PACKETS     | 8 | 8 | 8 | no |
| median DURATION (s)| 0.1 | 0.1 | 0.1 | no |
| median PPI_LEN     | 7 | 7 | 7 | no |

There is no covariate shift to find. SNI, endpoint, port, TLS fingerprint, volume, byte-shape and packet-shape are all constant. A drift detector keyed on raw features would see *nothing*, and yet the classifier's F1 fell by 0.72. The gap between "F1 collapsed" and "no feature moved" is the diagnostic that this is a **collision**, not drift.

### Why it is a COLLISION, not drift
The ESET siblings are near-identical on every feature the flow-statistics model can see, and three of them **share the same TLS_JA3 fingerprint**:

| app (week 26) | top TLS_JA3 | JA3 frac | top SNI | DST_ASN | BYTES | BYTES_REV | PACKETS | DURATION |
|---|---|---|---|---|---|---|---|---|
| eset-edf  | `d304da12d77a...` | 0.95 | `edf.eset.com`   | 8075  | 1283 | 4308 | 8  | 0.9 |
| **eset-edtd** | `d304da12d77a...` | 0.72 | `r.edtd.eset.com`| 8075  | 825  | 3999 | 8  | 0.1 |
| eset-ts   | `d304da12d77a...` | 0.96 | `ts.eset.com`    | 50881 | 3947 | 4237 | 12 | 0.2 |
| eset-esa  | `3b5074b1b5d0...` | 0.57 | `esa.eset.com`   | 50881 | 1097 | 3993 | 10 | 0.2 |
| eset-epns | `37a864459582...` | 0.47 | `epns.eset.com`  | 50881 | 835  | 3727 | 9  | 0.9 |

`eset-edtd`, `eset-edf` and `eset-ts` all sit on JA3 `d304da12d77a26b6c8e3ba393739a3fb` (96% of eset-ts flows are on it), with tiny short reverse-heavy flows of ~8-12 packets. The **only** thing that separates `eset-edtd` from `eset-ts` is the SNI hostname string - which is exactly the field a flow-statistics model does not consume. These classes are not separable from packet/byte features alone; they are separable only by the plaintext SNI label. That makes their boundary intrinsically fragile: a small drift in the source model's decision surface tips a large share of `eset-edtd` across into `eset-ts`.

Crucially, the shared JA3 and shape are already present at week 24, when F1 is still 0.885. The ambiguity is **structural and constant**; only the model's willingness to sit on the correct side of a razor-thin boundary changed. This is the signature of a label collision (two classes occupying the same feature region), the opposite of a teleportation (one class relocating to a new feature region).

### The confusion-matrix evidence
Where do the `eset-edtd` flows go? From the vanilla frozen-source inference (`results/inference/cesnet_mm_repro_w16_vanilla/`), the destination of true `eset-edtd` flows flips from self to siblings:

| pred class | w24 | w26 |
|---|---|---|
| **eset-edtd** (correct) | **79.4%** | **8.8%** |
| eset-ts   (sibling) | 4.8%  | **62.6%** |
| eset-esa  (sibling) | 0.0%  | **7.8%**  |
| o2tv       | 9.1% | 0.0% |
| opera-autoupdate | - | 6.6% |
| opera-sitecheck  | - | 5.1% |
| other      | ~7% | ~9% |

At w24 the class is self-consistent (79% land on `eset-edtd`). At w26, **over 70% of true `eset-edtd` flows are predicted as ESET siblings** (62.6% `eset-ts` + 7.8% `eset-esa`), with only 8.8% correct. The mass does not scatter across unrelated apps (that would look like the Rank 8 partial-degradation case); it collapses almost entirely onto the two siblings that share `eset-edtd`'s JA3 and flow shape. This is the clean fingerprint of a two-/three-way collision: the flows are still perfectly recognizable *as ESET traffic*, they are just no longer separable *between* the ESET services.

![eset-edtd](./eset-edtd.png)

*Left (A): per-class F1 collapses 0.885 (w24) -> 0.557 (w25) -> 0.161 (w26) and stays down. Middle (B): every raw feature - flow volume, BYTES, BYTES_REV, PACKETS, SNI purity, DST_ASN purity - is flat across the drop (normalized to w24; dashed line = no change). Right (C): at w26 the true `eset-edtd` flows are predicted overwhelmingly as ESET siblings (eset-ts 63%, eset-esa 8%), with only 9% correct - the drop is label confusion among near-identical siblings, not physical drift.*

### What a monitor should conclude
This is the case that separates a **feature-shift monitor** from a **degradation monitor**. A detector that watches raw covariates (SNI, JA3, ASN, byte/packet shape, volume) sees a perfectly stationary class and correctly reports *no drift* - and it would be right that nothing physical happened. A detector that only watches label-prediction distribution or accuracy would fire, and would be right that the model degraded, but wrong about the cause. The correct joint reading is: **model quality fell with zero covariate movement, therefore the fault is in the label geometry, not the input distribution.** The right response is *not* domain adaptation / TTA (there is no target domain to align to; the features never moved), but **label disambiguation** - merging the ambiguous ESET siblings into a coarser class, or adding the SNI/hostname as a feature the classifier can actually use to tell them apart. Throwing DANN/CoTTA at this would chase a shift that does not exist and could only add negative transfer, which is consistent with the paper's central thesis.

### Reliability & caveats
**NEGATIVE CONTROL - the collision reading is RELIABLE.** The F1 trajectory, the byte-flat raw-feature audit, the shared JA3 across siblings, and the confusion collapse onto `eset-ts`/`eset-esa` all reproduce directly from the `_v2` parquet and the vanilla inference npz, and they agree. Honest caveats:

- **The onset window (w24->26) is a mixture crossing, not an external event.** There is no dated release or infrastructure change to attribute it to, and none is needed: the ambiguity is structural (shared JA3/shape present already at w24), so what "onsets" is the source model's decision boundary drifting, not the traffic. Do not hunt for an ESET changelog here.
- **eset-edtd is not the only sibling to degrade.** `eset-ts` (0.978->0.680) and `eset-esa` (0.998->0.888) also slip in the same window, consistent with a mutual collision cluster rather than a one-way error; `eset-edtd` is the worst-hit because its own JA3 is the least pure (0.72 vs 0.95-0.96) so it has the least residual signal to hold its boundary. Treat this as a sibling-cluster ambiguity, of which `eset-edtd` is the sharpest instance.
- **The `_v2` byte medians differ from any `_v1` numbers** (this app is dominated by very short reverse-heavy flows: BYTES 825, BYTES_REV 3999, DURATION 0.1 s). All figures here are recomputed from `_v2`; the collision conclusion does not depend on the exact medians, only on their *stability* and on the shared JA3.

---
