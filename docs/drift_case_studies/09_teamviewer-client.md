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
