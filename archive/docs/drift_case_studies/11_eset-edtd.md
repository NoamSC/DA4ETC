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
