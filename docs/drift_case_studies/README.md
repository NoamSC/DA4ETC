# Per-application drift case studies (validated)

Each `c_<dataset>_<app>.md` lists only claims that trace to `results/anatomy/cases/<dataset>_<app>.json` (written by
`scripts/anatomy/c1_case_evidence.py`) or to an external page that was fetched and quoted. Every claim was then re-derived from
the raw data with separate code (independent check, 6 Nov 2026); corrections are marked "6 Nov" in the files.

| case | data | cause class (A2 rules) | step |
|---|---|---|---|
| c_quic_google-calendar | solid | same client and endpoint | 2025-W08 (17 Feb, 09 UTC) |
| c_quic_google-ads | solid | same client and endpoint | 2025-W08 |
| c_quic_openx | solid | collateral | 2025-W07 |
| c_tls_firefox-settings | solid | endpoint move | 2022-W44 |
| c_tls_xiaomi-tracking | solid | endpoint move | 2022-W26 |
| c_tls_docker-registry | solid | same client and endpoint | 2022-W27 (onset 4 Jul) |
| c_tls_chrome-remotedesktop | solid | same client and endpoint | 2022-W33 |
| c_tls_adobe-updater | solid | same client and endpoint | 2022-W35 |
| c_tls_eset-edtd | ARTIFACT (9 Nov: 22 June export/curation change, NUMBERS A9; exposure 1.00) | (same client and endpoint) | 2022-W26 (22 Jun) |
| c_tls_nvidiagfe-services | solid | collateral dip (not a paper step) | W22-W28 dip |
| c_tls_opera-weather | ARTIFACT-coincident (9 Nov: exposure 0.51, NUMBERS A9) | (same client and endpoint) | W25 |

No external source confirms a cause in any case. The earlier, unvalidated write-ups (00-11, compiled PDFs, build scripts) are in
`archive/docs/drift_case_studies/`; many of their claims are contradicted (listed at the end of each `c_*.md`). Do not cite them.
