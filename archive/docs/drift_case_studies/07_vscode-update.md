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
