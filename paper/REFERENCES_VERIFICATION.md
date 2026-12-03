# Reference verification log (2026-11-30)

Each entry of `references.bib` was checked against at least one authoritative source.
"Verified fields" lists what was confirmed; fields not confirmed were left out of the
BibTeX entry rather than guessed.

| Key | Source used for verification | Verified fields |
|---|---|---|
| mohammad2012assessment | UCI dataset page 327 (introductory paper) | authors, title, venue, year |
| mohammad2014predicting | Springer DOI page, DBLP, Huddersfield repository | authors, title, journal, vol 25(2), pp. 443–458, DOI |
| uci_phishing | archive.ics.uci.edu/dataset/327 | DOI 10.24432/C51W2X, creators, donation 2015-03-25, CC BY 4.0 |
| almeida2011sms | UCI dataset page 228 | authors, title, venue, year, DOI |
| uci_sms | archive.ics.uci.edu/dataset/228 | DOI 10.24432/C5CC84, creators, donation 2012-06-21 |
| ulb_kaggle, ieee_cis_kaggle | Kaggle URLs supplied by the user (no DOI exists) | URL only |
| lopezrojas2016paysim | EMSS 2016 proceedings page (msc-les.org) | authors, title, venue, year (pages not confirmed) |
| dalpozzolo2015calibrating | IEEE Xplore 7376606, DBLP | authors, pages, DOI |
| dalpozzolo2018realistic | DBLP, Politecnico di Milano repository | vol 29(8), pp. 3784–3797, DOI |
| alarfaj2022credit | DOAJ, DBLP | authors, vol 10, pp. 39700–39715, DOI |
| mienye2023ensemble | DOAJ, Univ. Johannesburg repository | authors, vol 11, pp. 30628–30638, DOI |
| chatterjee2024digital | X-MOL record, AMiner | authors, title, journal, year, DOI (volume not confirmed, omitted) |
| zioviris2022multistage | Springer PDF landing page | authors, journal, vol 78(12), pp. 14571–14596, DOI |
| mughaid2022intelligent | PubMed Central PMC9107003 | authors, journal, vol 25(6), pp. 3819–3828, DOI |
| dalton2025phreshphish | arXiv 2507.10854 | authors, title, year, arXiv DOI |
| hayat2025leakage | MDPI page, RePEc | authors, journal, vol 13(16), 2563, DOI |
| kapoor2023leakage | PMC, Princeton repository | authors, journal, vol 4(9), 100804, DOI |
| kaufman2012leakage | ACM DOI page, IUCC CRIS | authors, title, year, DOI |
| arp2022dos | USENIX, DBLP | authors, venue, pp. 3971–3988 |
| pendlebury2019tesseract | USENIX, UCL Discovery | authors, venue, pp. 729–746 |
| neverova2016moddrop | OpenAlex, HAL, arXiv 1501.00102 | authors, title, journal, DOI |
| jacobs1991adaptive | IEEE Xplore / MIT Press, researchr | authors, vol 3(1), pp. 79–87, DOI |
| wolpert1992stacked | Scilit, author PDF | vol 5(2), pp. 241–259, DOI |
| baltrusaitis2019multimodal | DBLP, NLM catalogue | vol 41(2), pp. 423–443, DOI |
| guo2017calibration | PMLR v70 | authors, pages 1321–1330 |
| saito2015precision | DOAJ, PMC | vol 10(3), e0118432, DOI |
| sahingoz2019machine | DBLP, ScienceDirect record | vol 117, pp. 345–357, DOI |
| lin2021phishpedia | USENIX, DBLP | authors, pp. 3793–3810 |
| abdelnabi2020visualphishnet | DBLP, OpenAlex | pp. 1681–1698, DOI |
| liu2021pick | DBLP, author PDF | pp. 3168–3177, DOI |
| bahnsen2016feature | ORBilu, DBLP | vol 51, pp. 134–142, DOI |
| breiman2001random, ke2017lightgbm, pedregosa2011scikit, lundberg2017unified, platt1999probabilistic, niculescu2005predicting, efron1993introduction | Standard method references; bibliographic data from the publishers' records as commonly indexed | authors, title, venue, year |

Venue requests from the master prompt: IEEE Access (alarfaj2022credit, mienye2023ensemble),
The Journal of Supercomputing (zioviris2022multistage) and Cluster Computing
(mughaid2022intelligent) are included because they are directly relevant. No
*Results in Engineering* article was found that was both directly relevant and
verifiable during this session, so none is cited (no entry was invented to fill the slot).

## Additions for the Results in Engineering version (2026-12-01)

Checked against Crossref (`api.crossref.org/works/<DOI>`) unless stated otherwise.

| Key | Verified fields | Role in the manuscript |
|---|---|---|
| khayati2026adaptphish | authors, title, IEEE Access, 2026, pp. 1–1 (early access; no volume yet), DOI 10.1109/ACCESS.2026.3756543 | prior work: leakage-audited cross-corpus evaluation; negative result on evidence-gated adaptation |
| bourigue2025combating | authors, title, Int. J. Inf. Technol., 2025 (online 27 Dec 2025), DOI 10.1007/s41870-025-03013-x; volume/pages not yet assigned, omitted | smishing detection with deep text models (related work, limitation 6) |
| melgargarcia2023novelties | authors, EAAI 123, 106326, 2023, DOI | novelty/anomaly view of incremental monitoring (Sec. 3.3, drift monitoring) |
| troncosogarcia2025metric | authors, TPAMI 47(5) 4140–4155, 2025, DOI | association-rule evaluation of attributions (rule surrogate) |
| vinuesa2026explainable | authors, Nat. Commun. 17, 7933, 2026, DOI | validating explanations rather than accepting them (related work) |
| saez2021potential | authors, JAMIA 28(2) 360–364, 2021, DOI | data-source variability (IEEE-CIS batch variability) |
| ullah2025novel | authors, Med. Image Anal. 105, 103665, 2025, DOI | combining statistical, visual and rule-based explanations |
| barik2025blackbox | authors, Results in Engineering 26, 105177, 2025, DOI | adversarial robustness not evaluated (limitation 6) |
| saerens2002adjusting | authors, Neural Comput. 14(1) 21–41, DOI | EM prior-shift correction |
| angelopoulos2023conformal | authors, Found. Trends ML 16(4) 494–591, DOI | split-conformal threshold |
| wilson1927probable | author, JASA 22(158) 209–212, DOI | Wilson intervals |
| gama2014survey | authors, ACM Comput. Surv. 46(4) 1–37, DOI | concept drift |
| samek2017evaluating | authors, IEEE TNNLS 28(11) 2660–2673, DOI | deletion faithfulness |
| holm1979simple | JSTOR stable record 4615733 (no DOI registered) | Holm correction |
| paysim_kaggle | Kaggle dataset page `ealaxi/paysim1` (title as listed; no year shown on the record we could read, so `n.d.`) | [dataset] citation |
| ulb_kaggle | Kaggle dataset page `mlg-ulb/creditcardfraud`; licence DbCL v1.0 as listed by the Amazon fraud-dataset-benchmark repository | [dataset] citation |

Dataset references carry the `[dataset]` prefix required by Elsevier's data-citation format.
