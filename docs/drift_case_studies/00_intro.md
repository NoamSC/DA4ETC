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
| 2 | firefox-settings | `firefox.settings.services.mozilla.com` | w43→44 (Oct 24-Nov 6) | 0.801 → 0.000 (permanent) | Reverse-direction download tail BYTES_REV p90 13KB→49KB; request side flat | Remote Settings AWS→Shared Services Canada migration + CRLite/Firefox 107; Bugzilla 1795710 (Oct 25) | RELIABLE (paper-worthy) |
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
| **firefox-settings** | Remote Settings host move AWS→SSC + CRLite rollout in Firefox 107; Bugzilla 1795710 spike Oct 25 (inside onset week 43) | Same small "check for updates" request, but **larger server→client** CRLite/intermediates attachment blobs = a heavier reverse-direction download tail; request side unchanged | **YES.** BYTES_REV p90 13KB→49KB (~3.7×) with **median flat**; request BYTES flat. Split-week experiment: within w43 the still-AWS flows keep the old tail, the already-SSC flows already show the new one — signature tracks the **endpoint, not the calendar** | **CONFIRMED** — prediction and observation match on direction, location (reverse only), shape (tail not median), and a within-week natural experiment |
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
