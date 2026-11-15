# N21: novelty-claims audit (night run, 15 Nov 2026)

Scope: the three "first" contributions in `paper/sections/B - introduction.tex` (enumerate, last block), the Background gap sentence
(`paper/sections/C - background.tex`, P2 last sentence), and the abstract (`paper/main.tex` l.94-96). Read-only on paper/; every
text below is a proposal (the intro and Background are approved).
Sources: N7 list + new_refs.bib, paper/litrature/SUMMARIES.md, and a new search (WebSearch, arXiv, TMA/IFIP, Research Square,
GitHub). "Read" = abstract plus the relevant method or results section. "Snippet" = only a search excerpt was available. OpenAlex
was rate-limited tonight, so paper-search could not be used.

## Verdicts

| claim | verdict | main threat |
|---|---|---|
| (1) first per-application anatomy of ETC model decay | holds with qualification | luxemburk2023encrypted (TMA'23, already cited as our model source) traced a one-week, per-service drop on QUIC to a Google certificate change |
| Background: "sudden or gradual, why applications change, beyond TLS ... have not been measured" | does not hold as written | the same TMA'23 paper measured a sudden per-service drop, its cause, on QUIC |
| (2) first year-long comparison of unsupervised adaptation for ETC | holds with qualification | chen2025drift (10 months, one self-training method); Proteus (NDSS'26, 270 days, encrypted Tor traffic); two public drafts on the CESNET data (Hegde; CARE) |
| (3) MEDIC, first method that keeps an ETC model accurate without SNI labels | does not hold | label-free methods claim exactly this (chen2025drift, NetTTT, Proteus); retraining on self-recorded traffic is standard in website and app fingerprinting; azizi2026maintaining retrains weekly on lab-testbed labels for two years |

## Claim 1: per-application anatomy

Closest prior work and how ours differs:
- `luxemburk2023encrypted` (TMA'23, Read; cited in Secs. 3-4 as the source of mm-CESNET-v2, not as prior anatomy). On CESNET-QUIC22,
  12 of 27 Google services lost more than 20% recall within one week. The authors traced the drop to a larger Google server
  certificate (CT logs) and confirmed it by zeroing the handshake packets. Ours: one event in four weeks versus a step-or-ramp test
  for every application over a year, and the share of all lost F1 that steps carry. This is the strongest refutation of the
  Background sentence.
- `hynek2024cesnet` (cited): aggregate weekly accuracy on CESNET-TLS-Year22, with named events (peering change in week 6, exporter
  update in week 10). Not per application.
- `jancicka2024noms` (cited): per-class, per-feature distribution changes on Year22 (weekly seasonality, "can happen just on one
  class"). It measures features, not model loss, and does not separate steps from ramps.
- `cesnetdrift2025` (cited; arXiv HTML read): 83 of 159 Year22 classes drift at least once. It attributes the March drift to monitoring
  infrastructure and recurring drifts to certificate changes. It leaves drift types to future work ("the change of concepts may be
  gradual"). It gives drift counts, not a per-class timeline. TLS only.
- `malekghaini2022data` (cited) and its journal version, Malekghaini et al., Computer Networks 225 (2023) 109648 (Read; not in bib):
  per-application top-k accuracy after 2 months and after 2 years of ISP traffic (WhatsApp, Gmail, and Twitter hit hardest), explained
  by protocol mix (ALPN, HTTP/2). These are snapshots, so the shape over time cannot be seen. Cite the journal version if a reviewer
  raises "per-application".
- `chen2025drift` (cited): drift counted per category on 6 apps over 10 months. It separates protocol-header drift from
  protocol-body drift. No test of shape and no cause per event.
- `azizi2026maintaining` (N7; arXiv HTML read): two-year IoT study with weekly windows. Per-class patterns are "persistence, decay,
  restoration", "continuous, heterogeneous ... not necessarily monotonic", plus one abrupt case (Google Nest Mini 0.938 -> 0.446 in
  one window). Causes are named only in general terms (firmware, software). This is device identification, not ETC.
- `chow2023drift` (N7): root causes of drift in malware models (two families). Not traffic.
- `deng2026proteus` (cited): per-website drift varies widely over 270 days of Tor traffic (energy distance). No step test.
- Rezaei et al., "CAPE-Net" (Research Square preprint, 3 Aug 2026; Read; not in bib): CUSUM per-class drift monitors on Year22 over
  10 weeks, and on CESNET-QUICEXT-25 with SNI-transferred labels. It shows that per-class drift monitoring has already been applied to
  both of our datasets, but it gives no anatomy (no shape, no causes).

What stays new and defensible: for every application over a full year, on two protocols, a test of step against ramp (BIC, 0.10
gate, shuffled-week control); the share of all lost F1 that steps carry; and a cause attribution per step (client fingerprint,
endpoint ASN, collateral). No work found does this.

Proposed rewording (intro, item 1 header):
> **A per-application anatomy of ETC model decay over a year of TLS and QUIC traffic.** For every application we test whether its F1
> falls in a step or a ramp, and the gradual decline of a static model decomposes into sudden per-application jumps. ...

(If the author wants to keep "first": "The first year-long test, application by application, of whether ETC model decay is sudden
or gradual". A reviewer cannot point to a counterexample for this wording. "First per-application anatomy" can be challenged with
TMA'23 or Malekghaini'23.)

Proposed rewording (Background P2, last sentence; `C - background.tex`):
> Single sudden drops have been traced to their cause, such as a provider's certificate change that moved many of its services
> within a week \cite{luxemburk2023encrypted}, but no study has tested, application by application over a year, whether decay
> arrives suddenly or gradually, or measured how much of it such causes explain on more than one protocol.

## Claim 2: year-long comparison of unsupervised adaptation

Closest prior work and how ours differs:
- `chen2025drift` (cited): self-training on high-confidence "silver samples" over about 10 months of a private 6-app dataset.
  One method family, no comparison across families; its F1 also falls to about 0.59 on the last samples. Ours: alignment, test-time
  and self-labeling families compared on public year-long data, 2 protocols, about 180 and 50 applications.
- `deng2026proteus` (cited, NDSS'26): unsupervised MMD alignment plus pseudo-labels over 270 days of Tor traffic, compared against 8 WF
  attacks and the adaptation baselines Holmes and UAF. It finds adaptation works. If WF counts as encrypted traffic, this already is a
  near-year comparison of unsupervised methods, so the claim must say application classification on backbone traffic.
- Hegde, "The Hidden Per-Class Cost of Test-Time Adaptation in Encrypted QUIC Traffic Classification" (GitHub nimpravi/tta-quic-repo
  plus Zenodo, manuscript for IEEE Networking Letters, unpublished; README read). It runs BN recalibration and entropy TTA variants
  against delayed-label retraining on CESNET-QUIC22 (W44 -> W45-47). Its finding mirrors ours: a net +3.06 hides +6.87 on
  drifted classes and -2.79 on stable ones, and stale-label retraining does much better. Only 3 weeks. **Risk: a reviewer may know
  it.**
- "CARE: Collapse-Aware Active Repair for ETC" (GitHub xjwjaywen/traffic-drift2, draft paper, no venue; README read): Year22 from an
  April reference to December. "All five TTA methods" (Tent, EATA, SAR, ...) fail to repair "class-level collapse, not global
  distribution shift". This is close to our Sec. 6 message on the same data. It is a draft and not citable as prior work, but it
  could appear on arXiv before review. **Risk.**
- `wang2026unialign`, `liu2026netttt` (cited): no time axis (domains are cipher suites, OS versions, or random splits).
- Jiang et al., "Zero-relabelling mobile-app identification over drifted encrypted network traffic", Computer Networks 228 (2023)
  (Snippet only; not in bib): adapts an app-identification model to drift (app updates, platforms, regions) without relabeling. Its
  successor ("Zero-Recollecting ...", Springer 2026, Snippet) says existing methods "recollect the drifted samples, and then
  minimize the differences between distributions". These are paired domains, not a year-long timeline. Worth one citation in S9-3.
- Not traffic: INSOMNIA (NIDS, cited), DroidEvolver (malware, cited).
- UAF (SecureComm'24) and PAS (WF self-training, 56 days), Snippet: WF only, short horizons.

What stays new: no peer-reviewed or arXiv work compares several unsupervised families over a full year of public backbone traffic of
two protocols. Our matched no-update controls (A5d) separate the alignment effect from the retraining effect.

Proposed rewording (intro, item 2 header):
> **A year-long evaluation of unsupervised adaptation on public backbone traffic of both protocols.** Across alignment,
> test-time and self-labeling methods, none provides more than a small benefit over a static model (Sec.~\ref{sec:adaptation}).

(Keeping "first" needs all of these qualifiers: "the first comparison of unsupervised adaptation methods over a full year of
public backbone ETC traffic". It does not survive without "public backbone" (chen2025drift, Proteus) and "full year" (Hegde).)
Suggested S9-3 addition: add Jiang 2023 (Zero-relabelling) next to `dao2023enhancing` as
label-free adaptation of app identification to drift.

## Claim 3: MEDIC, first method without SNI labels

Why it does not hold: "keeps an ETC model accurate without SNI labels" is true of any label-free method, and prior work already
claims it (chen2025drift: "+9% F1, >8-month lifetime" with no labels; NetTTT; Proteus). Our own Sec. 6 shows these fail, but a
reviewer will read "first" against what the authors claim. Maintaining with traffic the operator records itself is also old:
- Website fingerprinting: attackers re-crawl and retrain (`juarez2014critical`, `wang2016realistically`, `sirinam2019triplet`; all in
  new_refs.bib). David, Shusterman and Oren, "Understanding and Addressing Concept Drift in Website Fingerprinting", Computer Networks
  2025 (Read abstract; not in bib), show that incremental learning on a small amount of fresh traffic keeps accuracy over months.
- App fingerprinting: Taylor et al. (`taylor2018appscanner`, cited) re-identify apps after 6 months and across versions with
  device-recorded traffic. al-Naami et al., ACSAC'16 (Snippet), retrain when accuracy falls. CD-Net, Computers & Security 2024
  (Snippet), retrains on a few new-version app samples.
- `azizi2026maintaining`: retrains weekly for two years on newly labeled traffic from a lab testbed; uniform sampling beats detector
  selection. This is the closest analogue to MEDIC (same no-detector result), but for IoT devices, where the deployment is the lab.
- SNI-labeled maintenance: `mfwdd2024`, `cesnetdrift2025`, CAPE-Net (per-class bias-only repair with SNI labels).

What stays new: a weekly protocol that records every application in a lab and feeds the recordings to a backbone model, evaluated
against a year of real backbone traffic and against the oracle (weekly retraining on all ground-truth labels). It also quantifies
what the lab gap costs: looked-up labels overstate the published allocation by about 0.10 F1 (R2), and the equal split recovers it.
No prior work found measures lab-recorded maintenance against backbone traffic.

Proposed rewording (intro, item 3 header):
> **MEDIC, a maintenance method that replaces SNI labels with weekly lab recordings.** It records every application in a lab
> each week and retrains the model, closing up to 88\% of the gap to weekly retraining on ground-truth labels in a simulation on a
> year of TLS traffic (Secs.~\ref{sec:method},~\ref{sec:results}).

Proposed addition to S9-4 (`09_related.tex`, unapproved): after the WF sentence, add "\ldots and must record again as the sites
change, which incremental updates make cheaper \needcite{David, Shusterman, Oren, Computer Networks 2025}". The block already says
recording is common, so MEDIC's delta should be stated in Sec. 7 as scale (every application, weekly) plus evaluation against
backbone traffic. Novelty of the idea should not be claimed.

## Abstract (`paper/main.tex` l.94-96)
- "Prior work measures this degradation but rarely its causes": safe ("rarely" survives TMA'23, cesnetdrift2025, Malekghaini).
- "the unsupervised DA methods that succeed in vision and NLP fall short in ETC": safe as a finding. Proteus reports success on
  Tor WF, so keep "ETC" and do not widen it to "encrypted traffic".
- No "first" in the abstract: nothing to change.

## Needs the author
1. Drop "first" from all three items, or keep it only on item 1 and item 2 with the full qualifiers above. Item 3 cannot keep it.
2. The Background gap sentence is approved but refutable by a paper we already cite (luxemburk2023encrypted). Use the replacement
   above or a variant.
3. Two public drafts (Hegde TTA-QUIC; CARE on Year22) reach Sec. 6's message on the same datasets. Decide whether to cite them
   if they appear on arXiv before review. Today they are GitHub-only.
4. Possible new bib entries (not added tonight; verify on merge): Malekghaini et al. ComNet 2023 (DOI 10.1016/j.comnet.2023.109648),
   Jiang et al. ComNet 2023 (DOI 10.1016/j.comnet.2023.109728), David-Shusterman-Oren ComNet 2025, CAPE-Net (Research Square, DOI
   10.21203/rs.3.rs-10360175/v1).
