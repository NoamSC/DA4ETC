# N8: citation audit (night run, 15 Nov 2026)

Scope: every `\cite` in `paper/sections/*.tex`, `paper/main.tex`, `results/reports/workbench/drafts/*.tex` (state at 04:44 UTC,
including N7's rewrite of `09_related.tex` and the 39 entries now in `new_refs.bib`). Bib files were read only, not edited.

Method: parsed both .bib files (67 + 39 = 106 entries) and all cite commands (commented cites tracked separately).
Existence/metadata: DOI entries resolved via Crossref `works/{doi}` (title, full author list, year, venue); entries without
DOI via OpenAlex title search + arXiv API; cross-checked with the 2026-08-18 cache `paper/litrature/.citation_cache.json`.
DBLP was unreachable (bot-check page), so the 2 USENIX entries in new_refs.bib with no DOI (arp2022dos, xie2023rosetta) were checked
by hand against their usenix.org pages/known proceedings, not by script. Claim support: abstracts (OpenAlex/arXiv/NDSS page), the full
CESNET-TLS-Year22 paper (PMC OAI full text), the CESNET-QUICEXT-25 Zenodo record (`/home/anatbr/dataset/CESNET-QUICEXT-25/zenodo_record.json`),
and `paper/litrature/SUMMARIES.md` for body-level numbers.

## Summary
- 106 entries; **0 NOT FOUND; 0 undefined cite keys; 0 duplicate keys or DOIs; 0 wrong years** (key-year mismatches only: lotfollahi2019deeppacket = 2020 print, pesek2022alntc = CCWC 2023; both entries correct).
- Metadata fixes: 4 missing DOIs that exist (deng2026proteus, li2025revisiting, han2023owad, cesnetdrift2025); he2024dream is now CCS '25 (cite the published version);
  kolcun2021revisiting is TMA '21; rescorla2026ech author field malformed; azizi2026maintaining author spelling.
- Claim support: **3 WRONG**, 9 WEAK, rest OK. Fixes below.
- Cited nowhere (8): akbari2021look, amosy2024iteration, amosy2024late (refs_downloaded); alan2016android, dainotti2012issues, luxemburk2025universal, rueth2018first, vanede2020flowprint (new_refs).
- Build risk: the drafts cite 34 keys that exist only in `new_refs.bib`; `main.tex` uses `\bibliography{refs_downloaded}`, so merging the drafts without
  merging new_refs.bib (or `\bibliography{refs_downloaded,new_refs}`) leaves them undefined.

## Findings that need a text change (claim support)
| # | Location | Key | Verdict | Evidence | Proposed fix |
|---|---|---|---|---|---|
| 1 | paper/sections/C - background.tex:17-22 | hynek2024cesnet | WRONG | Year22 paper (Technical Validation) names: week 6 peering link re-established, week 10 ipfixprobe update (skips retransmitted packets), summer/fall holidays. The "certificate change" is the Google TLS-certificate-size drift in **CESNET-QUIC22**, which the Year22 paper mentions as an earlier example. | "...driven by specific events such as a re-established peering link, a flow-exporter update, and holidays \cite{hynek2024cesnet}" |
| 2 | C - background.tex:22-24 | cesnetdrift2025 | WRONG (wording) | Body (SUMMARIES): 83 of 159 classes drift at least once (52%), 54 never (34%). "Concentrates in a minority of applications" is contradicted; "about a third never drift" is right. | "...a third finds drift uneven across applications: about half drift at least once and about a third never do \cite{cesnetdrift2025}." |
| 3 | paper/sections/G - related_work.tex:14-19 | deng2024holmes | WRONG | Holmes abstract: early-stage WF via temporal/spatial distribution analysis and supervised contrastive learning. No per-website drift detection, no per-website refresh. | Delete the HOLMES sentence (09_related draft already uses deng2024holmes only for "attacks train on traffic the attacker records", which is OK). |
| 4 | C - background.tex:17 | malekghaini2022data | WEAK | Abstract gives no numbers. SUMMARIES: 40.75% (TLS-header part) and 33.02% (flow-time-series part) are averages for model *components*, not two models. | Check Table in the PDF; if components, write "state-of-the-art models lost up to about 40\% accuracy over two years of ISP traffic". |
| 5 | drafts/05_why.tex:75 | mucke2025waiting | WEAK (misplaced) | Mücke et al. use only July 2024 and April 2025 data (Zenodo record); they do not date a 17 Feb 2025 change, and the footnote says there is no public record. The cite reads as the source of the dating. | Drop the cite here (the dataset is cited in Sec. 3), or move it to the dataset name: "the CESNET-QUICEXT-25 traffic \cite{mucke2025waiting} itself, measured without the model, dates...". |
| 6 | drafts/11_appendix.tex:25 | hynek2024cesnet | WEAK | The week-10 exporter update is documented in the published paper (9 Mar 2022, skips retransmitted packets; recommends weeks 1-9 and 11-52), not only "described to us". | "The measurement artifact is documented by the authors of CESNET-TLS-Year22 \cite{hynek2024cesnet}." |
| 7 | drafts/12_mandatory_appendices.tex:13 | hynek2024cesnet | WEAK | Paper: approval by the "Committee for Ethics in Research of the Scientific Council of the Czech Technical University in Prague", not the operator's committee. Salted SHA hashing of client IPs is correct. | "...and its publication was approved by the research ethics committee of the Czech Technical University in Prague \cite{hynek2024cesnet}". |
| 8 | paper/main.tex:193; D - MEDIC.tex:96-108 | garg2022atc, jordaney2017transcend | WEAK | ATC estimates OOD accuracy from unlabeled data; it is not a drift detector. Transcend is a security (malware) method, not "general ML". | main.tex: "the drift detectors Transcend and CADE and the accuracy estimator ATC \cite{...}"; D-MEDIC: "drift detectors from security and an accuracy estimator from general ML". |
| 9 | drafts/09_related.tex:32 | andresini2021insomnia | WEAK | INSOMNIA is semi-supervised: active learning plus label estimation, not label-free maintenance. | Move to the label-efficient group at 09_related:42 (`\cite{pesek2022alntc,...,andresini2021insomnia}`). |
| 10 | drafts/03_data.tex:36-37 (= paper 03 - data.tex:33-34) | chen2023continuous | WEAK | Row "AndroZoo malware \cite{chen2023continuous}": the AndroZoo collection is Allix et al., MSR 2016 (not in either bib). Table caption says "Traffic datasets" but the two malware rows are app binaries. | Add `allix2016androzoo` (or `\needcite{AndroZoo}`); caption "Long-horizon labeled datasets by time span and labels". |
| 11 | drafts/09_related.tex:42 | heng2021utmobile | WEAK | UTMobileNet2021 labels traffic by scripted per-app runs, not by a host-side tool tagging each flow with its process (GT, Lumen/razaghpanah, Anderson '19 do). | Move heng2021utmobile next to beltiukov2023netunicorn ("scripted recordings"). |
| 12 | C - background.tex:17 | taylor2018appscanner | OK (body) | Body: 66.4-73.5% within-dataset to 40.5% six months later. The abstract's "up to 96% six months later" is with the reject option; a reviewer reading the abstract may object. | Optional: "...fell from about 70\% to 40\% accuracy over six months without a reject option". |

All other citing sentences checked (intro, background, data, anatomy, why, adaptation, MEDIC, limitations, related work incl. the N7 additions,
appendices, mandatory appendices) are supported at title/abstract level (or body level where noted). In particular the new-related-work claims
for barbero2022transcending, he2024dream, arp2022dos, jacobs2022emperor, apruzzese2023sok, akbari2025onetask, kolcun2021revisiting,
juarez2014critical, wang2016realistically, chow2023drift, xie2023rosetta, li2026colossus, kashaf2020analyzing, holz2020tracking,
zirngibl2021over, wickramasinghe2026mind, dao2023enhancing, bahramali2023realistic, azizi2026maintaining, rescorla2026ech,
mucke2026discovering, merlach2025encrypted, gringoli2009gt, anderson2019tls, razaghpanah2017studying, beltiukov2023netunicorn,
sirinam2019triplet, yin2022netshare, jiang2024netdiffusion, bovenzi2026lightweight are OK. The old LEAF problem ("without tracing the loss")
is gone in N7's rewrite (LEAF is now cited as a study that names the features that moved, which its abstract supports).

## Per-key table
Real?: CONFIRMED = title + first author + year match a registry record (Crossref DOI, OpenAlex, arXiv). Claim: worst verdict over all citing sentences (# = finding above).

### paper/refs_downloaded.bib (67)
| key | real? | metadata fixes | claim | fix |
|---|---|---|---|---|
| lin2022etbert | CONFIRMED | - | OK | - |
| lotfollahi2019deeppacket | CONFIRMED | key says 2019, entry 2020 (online 2019, print 2020); entry right | OK | - |
| holland2021nprint | CONFIRMED | - | OK | - |
| anderson2016identifying | CONFIRMED | - | OK | - |
| luxemburk2023tls | CONFIRMED | - | OK | - |
| hynek2024cesnet | CONFIRMED | - | WRONG (#1), WEAK (#6, #7) | see #1, #6, #7 |
| luxemburk2023quic | CONFIRMED | - | OK | - |
| shamsimukhametov2024ech | CONFIRMED | - | OK | - |
| akbari2021look | CONFIRMED | - | cited nowhere | drop or cite |
| zhao2025sugar | CONFIRMED | - | OK | - |
| pendlebury2019tesseract | CONFIRMED | no DOI (USENIX, none exists) | OK | - |
| mfwdd2024 | CONFIRMED | - | OK (week-10 "March drift" at body level) | - |
| gama2014conceptdrift | CONFIRMED | - | OK | - |
| bovenzi2024cilbench | CONFIRMED | - | OK | - |
| chen2023continuous | CONFIRMED | no DOI (USENIX) | WEAK (#10) | see #10 |
| andresini2021insomnia | CONFIRMED | - | WEAK (#9) | see #9 |
| kumar2022lpft | CONFIRMED | no DOI (ICLR) | OK | - |
| hwang2022lamda | CONFIRMED | - | OK | - |
| greco2025driftlens | CONFIRMED | - | OK | - |
| ganin2016dann | CONFIRMED | no DOI (JMLR) | OK | - |
| li2018adabn | CONFIRMED | - | OK | - |
| wang2021tent | CONFIRMED | no DOI (ICLR 2021; arXiv 2020) | OK | - |
| wang2022cotta | CONFIRMED | - | OK | - |
| scheirer2013openset | CONFIRMED | - | OK | - |
| lipton2018bbse | CONFIRMED | no DOI (ICML/PMLR) | OK | - |
| azizzadenesheli2019rlls | CONFIRMED | no DOI (ICLR) | OK | - |
| saerens2002sld | CONFIRMED | - | OK | - |
| han2026etcsurvey | CONFIRMED | - | OK | - |
| malekghaini2022data | CONFIRMED | - | WEAK (#4) | see #4 |
| taylor2018appscanner | CONFIRMED | (SUMMARIES says 2017; print is 2018, entry right) | OK (#12 note) | optional |
| jancicka2024noms | CONFIRMED | - | OK | - |
| cesnetdrift2025 | CONFIRMED | add `doi = {10.48550/arXiv.2512.23762}` | WRONG wording (#2) | see #2 |
| jordaney2017transcend | CONFIRMED | no DOI (USENIX) | WEAK (#8) | see #8 |
| yang2021cade | CONFIRMED (cache 2026-08-18; USENIX Sec '21 pp. 2327-2344) | no DOI (USENIX) | OK | - |
| liu2023leaf | CONFIRMED | - | OK | - |
| xu2019droidevolver | CONFIRMED | - | OK | - |
| liu2026netttt | CONFIRMED | - | OK | - |
| wang2026unialign | CONFIRMED (arXiv only; no venue version found) | - | OK | - |
| chen2025drift | CONFIRMED (arXiv only; authors match arXiv incl. Xing Luan) | - | OK | - |
| deng2026proteus | CONFIRMED | add `doi = {10.14722/ndss.2026.230059}` | OK (abstract: continuous unsupervised fine-tuning; 102 sites / day 270) | snippet below |
| kan2021investigating | CONFIRMED | - | OK | - |
| rebuffi2017icarl | CONFIRMED | - | OK | - |
| cerasuolo2024memento | CONFIRMED | - | OK | - |
| li2025revisiting | CONFIRMED | add `doi = {10.14722/ndss.2025.240830}` (Crossref lists Iyengar twice: registry error, keep the bib's 4 authors) | OK | snippet below |
| pesek2022alntc | CONFIRMED | key 2022 vs CCWC 2023 (entry right; SUMMARIES wrongly says NetSoft 2022) | OK | - |
| rabanser2019failing | CONFIRMED | no DOI (NeurIPS 2019; arXiv 2018) | OK | - |
| garg2022atc | CONFIRMED | no DOI (ICLR) | WEAK (#8) | see #8 |
| garg2020unified | CONFIRMED | no DOI (NeurIPS) | OK | - |
| han2023owad | CONFIRMED | add `doi = {10.14722/ndss.2023.24830}` | OK | snippet below |
| bai2022online | CONFIRMED | no DOI (NeurIPS; optional Curran DOI 10.52202/068431-2172) | OK | - |
| liu2019fsnet | CONFIRMED | - | OK | - |
| deng2023ares | CONFIRMED | - | OK (abstract: one classifier per website) | - |
| deng2024holmes | CONFIRMED | - | WRONG (#3, paper G only) | see #3 |
| cho2000mawi | CONFIRMED | no DOI (USENIX Freenix) | OK | - |
| rimmer2018awf | CONFIRMED | - | OK | - |
| sivanathan2019iot | CONFIRMED | - | OK (six months = 26 wk) | - |
| draper2016iscxvpn | CONFIRMED | - | OK | - |
| aceto2019mirage | CONFIRMED | - | OK | - |
| heng2021utmobile | CONFIRMED | - | WEAK (#11) | see #11 |
| zhang2020apigraph | CONFIRMED | - | OK | - |
| amosy2022coupled | CONFIRMED | - | OK | - |
| volk2023example | CONFIRMED | - | OK | - |
| amosy2024iteration | CONFIRMED | - | cited nowhere (quantum optimization, off-topic) | drop |
| amosy2024late | CONFIRMED | - | cited nowhere | drop or cite |
| mucke2025waiting | CONFIRMED | - | dataset cite OK (Zenodo record asks to cite it); WEAK at 05_why:75 (#5) | see #5; optionally also cite the dataset DOI (snippet) |
| schwarz1978estimating | CONFIRMED | - | OK | - |
| luxemburk2023encrypted | CONFIRMED | - | OK (cesnet-models docs tie mm_cesnet_v2 to this paper) | - |

### results/reports/workbench/drafts/new_refs.bib (39)
| key | real? | metadata fixes | claim (09_related unless noted) | fix |
|---|---|---|---|---|
| zembruzki2022hosting | CONFIRMED | - | OK | - |
| doan2022consolidation | CONFIRMED | - | OK | - |
| kotzias2018coming | CONFIRMED | - | OK | - |
| frolov2019tls | CONFIRMED | - | OK | - |
| vanede2020flowprint | CONFIRMED | - | cited nowhere | drop or cite |
| kolcun2021revisiting | CONFIRMED | arXiv @misc; published at TMA 2021 (arXiv comment "To appear in TMA 2021") | OK | snippet below (check pages on DBLP) |
| azizi2026maintaining | CONFIRMED (arXiv) | last author "Gharakaheili" (arXiv listing typo) -> "Gharakheili" (same author as sivanathan2019iot) | OK | one-field fix |
| jacobs2022emperor | CONFIRMED | - | OK | - |
| beltiukov2023netunicorn | CONFIRMED | - | OK | - |
| apruzzese2023sok | CONFIRMED | - | OK | - |
| barbero2022transcending | CONFIRMED | - | OK | - |
| chow2023drift | CONFIRMED | - | OK | - |
| he2024dream | CONFIRMED | arXiv @misc; **published CCS '25** (DOI 10.1145/3719027.3744792, pp. 978-992) | OK | snippet below |
| juarez2014critical | CONFIRMED | - | OK | - |
| wang2016realistically | CONFIRMED | - | OK | - |
| sirinam2019triplet | CONFIRMED | - | OK | - |
| bahramali2023realistic | CONFIRMED | - | OK | - |
| li2026colossus | CONFIRMED (arXiv only) | - | OK | - |
| akbari2025onetask | CONFIRMED (arXiv only) | - | OK | - |
| rescorla2026ech | CONFIRMED (RFC 9849, Crossref type report) | `@book` with `institution`; author "A. Wood, C." malformed | OK | snippet below |
| mucke2026discovering | CONFIRMED | - | OK | - |
| merlach2025encrypted | CONFIRMED | - | OK | - |
| gringoli2009gt | CONFIRMED | - | OK | - |
| dainotti2012issues | CONFIRMED | - | cited nowhere | drop or cite |
| razaghpanah2017studying | CONFIRMED | - | OK | - |
| yin2022netshare | CONFIRMED | - | OK | - |
| jiang2024netdiffusion | CONFIRMED | - | OK | - |
| bovenzi2026lightweight | CONFIRMED (arXiv only) | - | OK | - |
| anderson2019tls | CONFIRMED | - | OK | - |
| holz2020tracking | CONFIRMED | - | OK | - |
| kashaf2020analyzing | CONFIRMED | - | OK | - |
| zirngibl2021over | CONFIRMED | - | OK | - |
| rueth2018first | CONFIRMED | - | cited nowhere | drop or cite |
| wickramasinghe2026mind | CONFIRMED | - | OK | - |
| alan2016android | CONFIRMED | - | cited nowhere | drop or cite |
| luxemburk2025universal | CONFIRMED (arXiv only) | - | cited nowhere | drop or cite |
| dao2023enhancing | CONFIRMED | - | OK | - |
| arp2022dos | CONFIRMED (by hand: USENIX Sec '22 pp. 3971-3988; DBLP blocked) | no DOI (USENIX) | OK | - |
| xie2023rosetta | CONFIRMED (by hand: USENIX Sec '23 pp. 625-642; DBLP blocked) | no DOI (USENIX) | OK | - |

Cosmetic (all Crossref-derived entries): `pages` use a Unicode en dash (e.g. `633–642`); harmless with UTF-8 input, `--` is safer.

## Corrected BibTeX (do not paste blindly: keys kept as cited)
```bibtex
@misc{cesnetdrift2025,
  title={Drift-Based Dataset Stability Benchmark},
  author={Dominik Soukup and Richard Pln{\'y} and Daniel Va{\v{s}}ata and Tom{\'a}{\v{s}} {\v{C}}ejka},
  year={2025}, eprint={2512.23762}, archivePrefix={arXiv}, primaryClass={cs.LG},
  doi={10.48550/arXiv.2512.23762}, url={https://arxiv.org/abs/2512.23762} }

@inproceedings{deng2026proteus, title={Enhancing Website Fingerprinting Attacks against Traffic Drift},
  author={Deng, Xinhao and Zhang, Yixiang and Li, Qi and Liu, Zhuotao and Wang, Yabo and Xu, Ke},
  booktitle={Proceedings 2026 Network and Distributed System Security Symposium (NDSS)}, publisher={Internet Society},
  year={2026}, doi={10.14722/ndss.2026.230059} }

@inproceedings{li2025revisiting, title={Revisiting Concept Drift in Windows Malware Detection: Adaptation to Real Drifted Malware with Minimal Samples},
  author={Li, Adrian Shuai and Iyengar, Arun and Kundu, Ashish and Bertino, Elisa},
  booktitle={Proceedings 2025 Network and Distributed System Security Symposium (NDSS)}, publisher={Internet Society},
  year={2025}, doi={10.14722/ndss.2025.240830} }

@inproceedings{han2023owad, title={Anomaly Detection in the Open World: Normality Shift Detection, Explanation, and Adaptation},
  author={Han, Dongqi and Wang, Zhiliang and Chen, Wenqi and Wang, Kai and Yu, Rui and Wang, Su and Zhang, Han and Wang, Zhihua and Jin, Minghui and Yang, Jiahai and Shi, Xingang and Yin, Xia},
  booktitle={Proceedings 2023 Network and Distributed System Security Symposium (NDSS)}, publisher={Internet Society},
  year={2023}, doi={10.14722/ndss.2023.24830} }

% replaces the arXiv @misc he2024dream (keep the key or rename to he2025dream in 09_related.tex:5)
@inproceedings{he2024dream, series={CCS '25}, title={Combating Concept Drift with Explanatory Detection and Adaptation for Android Malware Classification},
  author={He, Yiling and Lei, Junchi and Qin, Zhan and Ren, Kui and Chen, Chun},
  booktitle={Proceedings of the 2025 ACM SIGSAC Conference on Computer and Communications Security}, publisher={ACM},
  year={2025}, pages={978--992}, doi={10.1145/3719027.3744792} }

% published version; pages/DOI not resolvable tonight (DBLP blocked): confirm on dblp conf/tma 2021
@inproceedings{kolcun2021revisiting, title={Revisiting {IoT} Device Identification},
  author={Kolcun, Roman and Popescu, Diana Andreea and Safronov, Vadim and Yadav, Poonam and Mandalari, Anna Maria and Mortier, Richard and Haddadi, Hamed},
  booktitle={Proceedings of the 5th Network Traffic Measurement and Analysis Conference (TMA)}, publisher={IFIP},
  year={2021}, eprint={2107.07818}, archivePrefix={arXiv} }

@techreport{rescorla2026ech, title={{TLS} Encrypted Client Hello}, type={RFC}, number={9849},
  author={Rescorla, Eric and Oku, Kazuho and Sullivan, Nick and Wood, Christopher A.},
  institution={RFC Editor}, year={2026}, month=mar, doi={10.17487/RFC9849} }

% azizi2026maintaining: change only the last author to "Gharakheili, Hassan Habibi"

% optional: cite the dataset itself next to mucke2025waiting
@misc{luxemburk2025quicext, title={{CESNET-QUICEXT-25}: A year-long {QUIC} traffic dataset with {EXT}ended attributes},
  author={Luxemburk, Jan and Hynek, Karel and M{\"u}cke, Jonas}, howpublished={Zenodo}, year={2025},
  doi={10.5281/zenodo.17249078} }
```
