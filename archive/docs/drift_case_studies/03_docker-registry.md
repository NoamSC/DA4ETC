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
The registry host's **volume is flat** across the boundary and its **TLS handshake is unchanged** at the boundary (the dominant ClientHello JA3 `8269c5d3` leads in both w26 and w27). What changes is the *number of packets folded into the middle of each flow*: median PACKETS 12->17 forward and PACKETS_REV 11->16 reverse, roughly 5 extra small (80-600 B) records each way. Crucially, `PPI_ROUNDTRIPS`, `DURATION`, and total `BYTES`/`BYTES_REV` all stay flat, so the inserted exchange is short control/token traffic, not extra payload.

**This is server-side, not a client-mix artifact** (the trap that reframed the gitlab case). Two controls earn it: (i) *within a fixed JA3* the fold appears - e.g. JA3 `8269c5d3` jumps 12->16 fwd / 10->16 rev - so it is not new fingerprints arriving; (ii) restricting to the **79 source IPs present in both w26 and w27**, the median per-IP gain is **+4 fwd / +5 rev** (76-87% of these unchanged clients gain >=3 packets, only ~8% shrink). The *same physical clients* grow the fold, so new-client composition is ruled out.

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

The strongest in-data signal is in the sibling host. `docker-authentication` (SNI `auth.docker.io`), the separate Docker Hub bearer-token host, **collapses the same week**: 9,675 -> 860 -> 73 flows (w26 -> w27 -> w28). Its own F1 lags one week (it does not crater until w28), so this is a same-week *volume* collapse. The extra ~5 packets each way that appear inside the registry session are consistent with the auth-token round-trip that used to live on `auth.docker.io`.

![docker-registry](./docker-registry.png)

### External cause
**WEAK-external, but anchored to the boundary date.** No official Docker changelog or blog announces a bearer-token-flow consolidation in the week of Jul 4-10 2022 (Docker's 2022 release notes are offline and the relevant Wayback snapshots are blocked; the Docker Hub API changelog only goes back to 2025). The closest **dated** external artifact is a community bug report, **docker/hub-feedback #2254, filed 3 July 2022** (the day dataset week 27 begins): `docker login` and pulls suddenly received empty "No Content" responses and `Client.Timeout` errors from `auth.docker.io` while the same requests via curl still worked - i.e. a server-side change in how `auth.docker.io` answered the Docker client, landing exactly on the boundary (https://github.com/docker/hub-feedback/issues/2254). It pins the **timing** but not the specific mechanism. The rest rests on in-data evidence: the registry handshake and volume are unchanged, and the only host whose behavior changes in lockstep is the sibling auth host, cannibalized the same week. The most parsimonious explanation consistent with every raw measurement is that Docker Hub moved the bearer-token authentication round-trip off the standalone `auth.docker.io` host and folded it onto the `registry-1.docker.io` session.

### Physical nature
This is a server-side protocol reorganization, not a change in traffic mix or volume. The pattern is consistent with Docker Hub merging the auth-token exchange onto the registry path: the registry flow gains a few short control/token records mid-flow while the separate auth host drains to near-zero. One application's packet-length fingerprint jumps discretely while its sibling is silently cannibalized, with total flows, bytes, duration, round-trips, and the TLS handshake all held constant. Because nothing about class *volume* or the *label distribution* moves, this failure is invisible to volume- or label-shift monitoring and only surfaces as hidden per-class model degradation, exactly the kind of discrete, per-class teleportation the study targets.

### Reliability & caveats
- **RELIABLE data.** Every raw fact reproduces directly from `WEEK-2022-{26,27,28}/train.parquet`: flat registry volume, an unchanged dominant handshake at the boundary, mid-flow packet growth within each JA3, and the auth-host collapse (9,675 -> 73). The F1 jump reproduces from `figs_repro/isolation_scores_cache.npz`.
- **WEAK external, timing-anchored.** No official Docker document pins the change, but a dated community bug report (docker/hub-feedback #2254, 3 Jul 2022) places an `auth.docker.io` behavior change exactly on the week-27 boundary; the mechanism (auth->registry fold) still rests on the in-data evidence, not a changelog.
- **Do not overclaim ranking.** `docker-registry` and `docker-authentication` are *not* the two largest F1 drops that week. The #2 F1 drop that week is `mlp-search`; `docker-authentication` is a same-week *volume* collapse whose F1 lags one week (it does not crater until w28). State it as: the sibling auth host's traffic collapses the same week, and its F1 lags one week.
