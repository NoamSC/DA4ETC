<!-- FORK-SUBMITTED additions for 01_gitlab.md. Parent: fold these in; figures already in this dir. -->

### Where do the teleported flows land? (confusion destination)

The w34->35 collapse is not random scatter. Among true `gitlab` flows (vanilla frozen-source
inference, `cesnet_mm_repro_w16_vanilla`), the predicted class moves coherently:

| pred class | w34 | w35 | w36 | w40 | w52 |
|---|---|---|---|---|---|
| **gitlab** (correct) | **96.9%** | 26.9% | ~0 | ~0 | ~0 |
| **chmi** | - | 48.1% | 62.8% | 70.3% | 23.6% |
| **github** | - | 5.8% | - | - | **56.9%** |
| office365 | - | 5.8% | - | - | 0.6% |
| moodle | - | - | 2.3% | 9.3% | 12.3% |

The teleported class lands overwhelmingly on **chmi** (a Czech Hydrometeorological Institute
API, another CESNET-adjacent short-transactional HTTPS service) and, increasingly by year-end,
on **github** - the *other* git-over-HTTPS service. That the frozen model comes to read a
self-hosted GitLab as GitHub is a semantically coherent relocation: after the upgrade the flow
shape (short transactional git/CI requests) genuinely resembles GitHub's, so the teleport moves
the class into a neighbouring, real region of feature space rather than into noise.

![gitlab confusion destination](./gitlab_q6_confusion_destination.png)

### Does the paper's detector fire here? (entropy / confidence)

Yes - cleanly, and only where it should. Tracking the frozen model on true `gitlab` flows:

| week | 22 | 23 (transient) | 24 | 34 | **35** | 36 | 52 |
|---|---|---|---|---|---|---|---|
| mean predictive entropy (nats) | 0.46 | **1.45** | 0.20 | 0.12 | **1.36** | 2.27 | 0.94 |
| mean softmax prob on true class | 0.82 | 0.45 | 0.91 | **0.96** | **0.27** | 0.004 | ~0 |

The entropy-residual signal the paper's detector is built on is flat and low through the healthy
regime (w11-34, entropy ~0.1-0.5), then spikes at **w35** (entropy 0.12->1.36, confidence in the
true class 0.96->0.27) and stays high permanently. It also fires on the **w23 transient** dip
(entropy 1.45) - but that one *recovers* the next week (w24: entropy 0.20, confidence 0.91),
exactly mirroring the F1 transient. So the detector distinguishes the permanent teleport from the
one-week wobble, which is the behaviour the paper claims. (The elevated entropy in weeks 0-9 is
the pre-week-10 exporter artifact, not drift.)

![gitlab detector response](./gitlab_q7_detector_entropy.png)

### Was the session-length collapse really the cause? (duration regimes over the year)

Partly - and this is a caveat the original write-up overstates. The long-lived "persistent
session" mode (fraction of flows with DURATION >= 250 s) is **not stable before the jump**:

| week | 20 | 30 | 34 | **35** | 40 | 52 |
|---|---|---|---|---|---|---|
| frac DURATION >= 250 s | 0.006 | 0.651 | 0.590 | **0.041** | 0.021 | 0.002 |
| median DURATION (s) | 2.3 | 297 | 297 | **5.5** | 1.2 | 1.1 |
| per-class F1 | 0.891 | 0.922 | 0.969 | **0.394** | 0.000 | 0.000 |

The persistent mode is **absent at w20** (median 2.3 s) yet F1 is a healthy 0.891 there; it
appears by w30-34, then collapses at w35. So the ~300 s -> ~5.5 s duration drop is a real,
co-occurring symptom of the w35 event, but duration on its own does **not** predict the failure
(short-duration weeks existed earlier without collapse). The discriminating change at w35 is in
the **early-packet structure** - the median first-6 PPI payload sizes move from
`[270, 1440, 1200, 22, 158, 51]` (w34) to `[355, 1440, 1360, 1176, 158, 80]` (w35), a large jump
at packet 4 (22 -> 1176 B) - **together with** the client JA3 flip. Recommend softening the
"persistent web sessions -> transactional git/CI *causes* the collapse" claim to "the collapse
co-occurs with a session-length change; the feature the model actually loses is the early-packet
handshake-adjacent byte pattern."

![gitlab duration regimes](./gitlab_q8_ppi_bimodal.png)
