# DS Project — Gap Research Log

Read this first when resuming. It records what was searched, what was read, and what was decided.

## Project constraints (from course brief)
- Group of 2-3, unique topic, research paper (PDF, IEEE citations) + code + dataset link + slides
- Must have: problem definition, real dataset, preprocessing (missing values, scaling, feature engineering), EDA, >=4 ML models + hyperparameter tuning, proper metrics, comparative analysis
- Bonus +3: GEE + ML in UHI / climate / drought / water / sustainability / remote sensing / digital twin, with clear novelty
- Deadline: ~7-8 days from 2026-11-24

## How to search efficiently (learnings)
- arXiv has almost no GEE-applied papers; most live in MDPI Remote Sensing, Urban Climate, Sustainable Cities & Society, JSTARS.
- Semantic Scholar API rate-limits without a key (HTTP 429). OpenAlex works: use `filter=title.search:...` (NOT `search=`, which does fulltext and returns junk).
- Abstracts: `https://api.openalex.org/works/doi:<doi>?select=title,abstract_inverted_index` (rebuild text from inverted index).
- MDPI full text: `https://www.mdpi.com/<path>/htm` → read "Discussion / Limitations / Future Research / Conclusions".
- IEEE Xplore renders blank in the built-in browser; use OpenAlex abstract instead.

## Papers read (round 1, 2026-11-24)
| Year | Venue | Title | DOI | Method | Result | Limitation / future work |
|---|---|---|---|---|---|---|
| 2022 | Remote Sensing | Combining Landsat 8 and Sentinel-2 in GEE to derive higher-res LST maps in urban environment | 10.3390/rs14164076 | MLR on NDVI/NDBI/NDWI, 30m→10m | R²=0.642, Kosice | clear-sky only, one date, weak validation, rivers overestimated; test other indices and other climates |
| 2025 | Remote Sensing | Downscaling of urban LST using geospatial ML with Landsat 8/9 + Sentinel-2 | 10.3390/rs17142392 | RF + kriging (GeoML) vs HUTS | r=0.85, RMSE 2.7°C, Perth | gain over HUTS modest, 2.5x slower; future: DL with spatial features, building density, DEM, ET |
| 2025 | IEEE JSTARS | Multi-index assessment and ML integration for drought monitoring using GEE | 10.1109/jstars.2025.3580652 | RF + multi-sensor fusion | r=0.56-0.59 vs soil moisture | (abstract only) 2 years of data, RF only |

## Round 2 (in progress): 5 parallel tracks
1. Novelty check — DL LST downscaling + building morphology + South Asia
2. UHI beyond downscaling (SUHI prediction, LCZ, SHAP, Pakistan cities)
3. Drought (index forecasting, flash drought, Pakistan)
4. Water resources (water quality, reservoirs, GRACE, floods, glacial lakes)
5. Modern tech in GEE (AlphaEarth Satellite Embeddings, geospatial foundation models, tabular transformers)

Results → see sections below once filled.

### Track 5 — Modern tech (AlphaEarth embeddings etc.) — DONE
- AlphaEarth (AEF, `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`) is crowded (~790 works). AEF→LST already done: US 26 cities (uclim 2026.103058), 7 cities (cli14110242, interannual r=0.096), NYC (arXiv 2611.24243), Dubai/Gulf (GitHub UIGS-MDX). **No South Asia.**
- Open method weaknesses: (a) AEF ingests Landsat B10 → circular when predicting Landsat LST; (b) annual embeddings miss interannual/sub-annual signal; (c) post-event leakage (landslide paper 10.31223/x5rb93).
- Counter-evidence that indices can win: Andes biomass (10.31223/x58x7v), Ma et al. 2026 review (arXiv 2611.13612), Jordan ET (AEF made temporal MAE worse).
- Ranked gaps: (1) leakage-aware AEF vs indices for LST/SUHI in Pakistani cities with prior-year AEF, spatial/temporal/city CV, TabPFN; (2) do annual embeddings help sub-annual drought prediction in Pakistan; (3) transformer forecasting of Pakistani reservoir area/SPEI; (4) pre- vs event-year AEF leakage audit for 2022 floods.
- Don't (track 5): fine-tune Prithvi/Clay (heavy, doesn't reliably beat UNet); water/air quality in Pakistan (no labels).

### Track 1 — LST downscaling novelty — DONE
- Core "Landsat→10 m with S2 using ML/DL" is **saturated** (Warsaw 2026 RF+SAR R²=0.90, Dhaka 2026 RF, Varanasi 2025 tuned ML, Da Nang 2026, Brazil 2026 CatBoost, WGAST 2026 GAN daily 10 m, AutoKeras B&E 2024).
- Building morphology used only with local 3D data (Beijing 10.3390/rs14102390, Nanjing 10.3390/rs14133038, B&E 2024, ISPRS 2026). Global open layers (GHSL height, GlobalBuildingAtlas) not used as predictors.
- No peer-reviewed Lahore/Karachi Landsat→10 m downscaling (only a GitHub repo, Sentinel-3 based).
- WGAST: performance drops in arid climates (Cairo). GCMCNN: random CV over-optimistic; most GEE papers use random 70/30.
- **Google Open Buildings (incl. 2.5D temporal) does NOT cover Pakistan.** Use `JRC/GHSL/P2023A/GHS_BUILT_H` (100 m), `GHS_BUILT_S_10m`, or GlobalBuildingAtlas (sat-io community catalog).
- Refined gaps: G1 global building-morphology layers as predictors in hot-arid megacity + 4 model families; G2 DL vs tuned trees under block CV at 30→10 m; G3 station-free validation (aggregate consistency + Wald degrade test + ECOSTRESS from AppEEARS).
- Novelty risk: medium-high as originally framed; medium for G1/G2 narrow framing.

### Track 4 — Water resources — DONE
- Rank 1: ML glacial-lake mapping in Pakistan Karakoram/Hindu Kush + 2020→2024/25 update. Lesi 2022 ESSD (10.5194/essd-14-5489-2022) used manual NDWI, says QA "time- and cost-prohibitive", asks for GEE + SAR/optical, 5-yearly update. UIB 2025 (10.3390/glacies2040013) SAR threshold only, one date. Labels: Lesi 2020 polygons (check license) or Hi-MAG (zenodo 4275164). Novelty risk moderate (DL exists in India/Bhutan/Tibet).
- Rank 2: Tuned ML on Sentinel-1 for 2022 Pakistan floods, stratified by cropland. Roth 2023 NHESS (10.5194/nhess-23-3305-2023): Bayes not ML, validated on 3 areas only, crops challenging. Labels: Sen1Floods11 (has Pakistan chips) for train, CEMS EMSR629/631 for validation. Searches found no ML study of this event. Novelty risk low-moderate.
- Rank 3: Tarbela/Mangla area forecasting; baseline is MLR 2019 (weak citation base).
- Rank 4: GLORIA-trained Chl-a/TSS on Sindh lakes — no Pakistan labels, medium feasibility.
- Avoid: GRACE downscaling Indus (saturated), ET (no flux towers).

### Track 3 — Drought — DONE
- Rank 1: irrigation-aware, year-held-out wheat/rice yield-anomaly prediction from growth-stage drought features (VCI/TCI/ESI-proxy/SMCI) for Punjab districts. Sci Rep 2025 (10.1038/s41598-025-06095-6) linear only, asks for ML/DL + irrigation-robust indices; AWM 2026 (10.1016/j.agwat.2026.110904) VHI fails for wheat, canals reduce skill; arXiv 2610.07059 random split R²=0.99 → year-held-out −0.20. Labels: CRS Punjab district yields (manual PDF collection ~1 day = main risk).
- Rank 2: leakage-free re-test of wavelet-ML VHI forecasting, Sindh (AWM 2025 10.1016/j.agwat.2025.109922 claims R²=0.964). Replication, incremental.
- Rank 3: weekly flash-drought forecasting Pakistan (ERA5-Land). Diagnostic-only prior (CEE 2024 10.1038/s43247-024-01390-y). Low novelty risk, harder.
- Avoid: SPEI forecasting (saturated), SMAP/GRACE downscaling, ML composite index (GBMDI 2024 exists).
- PDFs in scratchpad/pdfs.

### Track 2 — UHI beyond downscaling — DONE
- Pakistani UHI work is methodologically old: MLC/RF classification, CA-Markov/MOLUSCE, correlation/linear, LSTM on 3 inputs (Karachi IJGI 2021 10.3390/ijgi10080539, Lahore Sust 2022 10.3390/su141911873 — MAE 0.27 K suspicious). Anees 2025 Ecol Inform (10.1016/j.ecoinf.2024.102986) six cities linear, weak Lahore fit. Karachi RS 2022 (10.3390/rs14092164) NDBI–LST r=0.14–0.18.
- International XAI papers (Heliyon 2023 Imola, IJERPH 2022 Seoul, Morocco 2023, Sci Rep 2025 China) all list missing day/night (diurnal) analysis as limitation. SCS 2025 review (10.1016/j.scs.2025.106943): nighttime is "a significant hurdle", poor cross-city transfer, ML should go beyond prediction to interventions/digital twins.
- Rank 1: day vs night SUHII drivers across 5 Pakistani cities, gradient boosting + SHAP + 3D morphology, spatial-block + leave-one-city-out CV, what-if greening module. Must differentiate from Khan & Shahid 2024 TAAC (10.1007/s00704-024-04959-x), MODIS day/night 5 cities, appears statistical.
- Rank 2: AlphaEarth vs indices for SUHI + cross-city transfer in South Asia (merge with Rank 1).
- Rank 3: redo CA-Markov LST projections with validated direct ML forecasting. Rank 4: park cooling. Rank 5: LCZ mapping (labels too costly).
- CONFLICT to verify: Open Buildings Temporal coverage of Pakistan (track 1 says no, track 2 says South Asia yes).

## Verification (done by me, 2026-11-24)
- Open Buildings 2.5D Temporal: Pakistan NOT in the official country list (India, Bangladesh, Nepal, Sri Lanka are). Use GHSL.
- Khan & Shahid 2024 abstract (Springer page): MODIS day/night, 5 cities, 2001–2022, correlation with population density only (night r = 0.68–0.84). Night UHI 4.1–5.0 °C > day 2.9–4.1 °C. No ML. → our baseline to modernise.
- Lahore Frontiers 2026 (10.3389/fenvs.2026.1734724): Landsat, correlation R² only. Supports the gap.
- France 2026 RSASE (10.1016/j.rsase.2026.101904): RF + SHAP day/night, 137 French cities → cite as closest method; not Pakistan.
- Crossref searches ("Pakistan SHAP LST", "nighttime SUHI Pakistan ML", "Lahore XGBoost LST", "Karachi explainable ML heat", "day night SUHI Pakistan RF"): no Pakistan ML day/night driver study found.
- Not checked: SSRN 6556813 "Cooling the Metropolis … Lahore" (Cloudflare bot-check). Check it by hand.

## Class topic sheet check (2026-11-24, 16 groups)
- 6 of 16 groups do UHI: G1 Karachi hotspots (Landsat), G4 UHI predictive+prescriptive "microclimate simulator", G5 Faisalabad UHI, G6 Karachi UHI digital twin (SHAP, spatial CV, cooling scenarios), G9 UHI intensity + drivers with **MODIS LST + SHAP + digital-twin simulation**, G12 Karachi UHI.
- Our day/night UHI topic is not an exact copy, but overlaps strongly with G9 and G6 (SHAP drivers + what-if). Only day-vs-night and 5-city transfer are unique → HIGH risk of failing "unique topic".
- Other groups: G2 solar, G7 district temperature forecast, G8 forest fire Margalla, G10 snow cover UIB, G11 climate twin, G13 Karachi surface water/reservoir, G14 drought Sindh/Balochistan, G15 Karachi urban flood risk + routing, G16 wildfire spread (Kaggle).
- Backup (2022 floods, Sentinel-1 ML inundation mapping in Sindh) — nearest is G15 (Karachi flood *susceptibility* + routing), a different task. Glacial lakes — no overlap (G10 is snow cover).
- SSRN 6556813 still behind bot-check in the browser.

## Round 3 — deep dive on final 3 ideas

### Glacial lakes (Backup 2) — DONE
- Plain "ML glacial-lake mapping in GB with S1+S2+DEM, multiple models" is NOT novel: J Env Manag 2024 Passu–Batura (10.1016/j.jenvman.2024.122490; ANN/SVM/LR/RF/KNN, random 70/30, one glacier, supraglacial only); Hunza S1 RF/KNN preprint 2021; Ghizer JSTARS 2025 RF; ITU IGARSS 2023 DL on PlanetScope.
- Open gaps: (1) cross-range transfer Karakoram→Hindu Kush with leave-one-basin-out CV (all Pakistan studies random split, one basin); (2) tuned XGB/LGBM never used here; (3) failure analysis by lake size/type (Sci Rep 2026 10.1038/s41598-026-35446-0: 25% detection <5,400 m²); (4) automated 2016→2025 update (Lesi 2022 asks).
- Labels: **HKH-PK-2020** Zenodo 10.5281/zenodo.15476013 (8,808 lakes, PlanetScope Sep 2020, CC BY 4.0 on Zenodo; lab site says academic-only). Hi-MAG (30 m, too coarse to train). HMA 2026 inventory zenodo 17948783 (comparison only). HMA GLOF DB zenodo 7271187.
- VERIFIED by me via Zenodo API: HKH-PK-2020 open access, CC BY 4.0, 4.55 MB zip, 8,808 lakes, PlanetScope Sep 2020, authors Basit & Siddique (ITU), 2025-05-20.
- GLOF susceptibility ML: crowded + weak labels → descriptive only.
- Unread: SSRN CKNP 2025, SSRN GB 2024, J Mtn Sci 2026 Hunza.

### 2022 floods (Backup 1) — DONE
- NOT safely "first ML": Kuro Siwo (NeurIPS 2024, arXiv 2311.12056) trained DL on event EMSR1111009_Pakistan (Larkana, Sindh, ref 2022-09-10). VERIFIED by me: folder exists in Orion-AI-Lab/KuroSiwo-annotations.
- Others non-ML: Roth 2023 NHESS (Bayes GFM, 3 AOIs, multi-temporal not evaluated, vegetation untested), Chen 2024 RSE (pixel method, OA>0.83), Qamer 2023 Sci Rep (threshold), Ghouri 2024, Tauqeer 2025 ("submerged >3 months" not quantified), Wang 2023.
- Open: tuned multi-classifier comparison + land-cover-stratified accuracy + **persistence/recession mapping Aug 2022–Jan 2023** validated vs UNOSAT snapshots (Oct–Jan) + duration-based cropland/population impact (Nazir 2025 Water: duration drives crop loss).
- Data: Kuro Siwo polygons (MIT per agent; license not shown on repo page — verify), CEMS EMSR629 (Larkana/Shikarpur/Jacobabad, 30 Aug) and EMSR631 (Sanghar/Khipro) public vectors, TU Wien flood maps 10.48436/zvvmh-nan78 (CC BY 4.0), UNOSAT HDX (FL20220808PAK, FL20221121PAK), 46 S1 scenes Aug 2022–Jan 2023.
- Correction: Sen1Floods11 Pakistan chips are 2017 Punjab/KP, only 28 hand-labelled, none in Sindh.
- Differs from G15 (Karachi susceptibility + routing) and G13 (Hub Dam reservoir).

### UHI refined — DONE
- New unique angle: **heatwave-conditioned SUHI**. Target ΔSUHII = SUHII on heatwave days − on normal summer days, day and night, 5 cities. Heatwave defined from ERA5-Land Tmax (not LST). Plus conformal prediction intervals (UQ "still underdeveloped": Snaiki 2025) and LOCO transfer; optional wealth/exposure analysis.
- Template: Li & Biljecki 2025 SCS Singapore (10.1016/j.scs.2025.107000). Global CLM 2026 Sci Rep (10.1038/s41598-026-37372-7): strongest night synergy over northern India. KL 2026, China, 561 cities 2023. Arid cities may show a cool island under heatwaves.
- VERIFIED by me (Crossref): heatwave–UHI interaction studied in China, KL, Singapore, Paris; none for Pakistan.
- Risks: EGU26-16140 does Lahore day/night by LCZ (plain day vs night is weaker); heatwave days are few, so ΔSUHII is noisy; G6/G9 also use MODIS+SHAP, so the framing must lead with heatwaves + UQ.
- Avoid: air-temperature/heat-stress at 1 km (circular products), 20–50 cities (too few rows), AlphaEarth as core (leakage).

### Scoring (1–5, higher = better)
| Criterion | A: Heatwave UHI | B: Flood persistence 2022 | C: Glacial lakes transfer |
|---|---|---|---|
| Unique in class | 2 (7th UHI topic) | 5 (G15 differs) | 4 (G13 loosely similar) |
| Literature gap strength | 4 | 4 | 4 |
| Data ready & simple | 5 (GEE only) | 3 (Kuro Siwo + CEMS + UNOSAT, date mismatches) | 4 (one CC BY label set) |
| Beginner feasibility, 8 days | 5 | 3 (46-scene time series, SAR noise) | 4 (clouds/shadow in mountains) |
| Bonus fit | 5 | 5 | 4 |
| Real-world story | 4 | 5 | 4 |
| **Total** | **25** | **25** | **24** |

## Decision
**LOCKED 2026-11-24: Glacial-lake mapping in northern Pakistan.** Karakoram→Hindu Kush transfer test of 4 tuned classic ML models plus a U-Net, using HKH-PK-2020 labels, plus a 2016→2025 change update. Team brief: https://claude.ai/artifact/7odVM8JhAzxjDMJHedTgi7 (PDF: DS-Project/Glacial_Lake_Team_Brief.pdf). Instructor email draft: DS-Project/INSTRUCTOR_EMAIL.md.

Earlier proposal, now superseded by Round 3: **Day vs night explainable ML of SUHI drivers across 5 Pakistani cities on GEE** (+ AlphaEarth ablation + what-if greening). Backup: ML flood mapping, 2022 Pakistan floods. Full plan in TOPIC_BRIEF.md.
