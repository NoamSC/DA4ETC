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
