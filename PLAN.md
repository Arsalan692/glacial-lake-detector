# Work Plan: two people in parallel

**Team:** Ibad (Person A) and Arsalan (Person B)
**Start:** Sat 28 Nov 2026. **Target submit:** Tue 1 Dec night. Wed 2 Dec is buffer only.
**Topic:** Do glacial-lake classifiers trained in the Karakoram still work in the Hindu Kush? Full background: [docs/Glacial_Lake_Team_Brief.pdf](docs/Glacial_Lake_Team_Brief.pdf), sources: [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md).

---

## 1. The split in one picture

| | **Person A: Ibad** | **Person B: Arsalan** |
|---|---|---|
| Owns | GEE feature stack, pixel table, EDA, 4 classic ML models + 2 baselines, SHAP, 2017/19→2025 change maps | Image tiles, U-Net, the shared evaluation notebook, failure analysis by lake size |
| Paper sections | Data, Preprocessing, EDA, Classic-model method, Change results | Introduction, Related Work, U-Net method, Model comparison results |
| Slides | Data + classic models + change | Problem + U-Net + comparison |
| Together | Day 1 setup, Discussion, Conclusion, final proofread | |

**Rule that keeps us from blocking each other:** both people use the *same* inputs (`src/config.py` and `src/features.py`) and every model writes its predictions in the *same* format (section 3). Then one notebook scores all models fairly.

**Rule that keeps Git clean:** each person edits only the files they own (section 4). Always `git pull` before you start and before you push.

---

## 2. The one dependency, and how we avoid waiting

Arsalan's tiles need the feature stack that Ibad builds in `src/features.py`. So:

1. Day 1 morning, Ibad writes `src/features.py` first (about 2–3 hours) and pushes it.
2. Until then, Arsalan does work that needs no satellite data: Colab GPU setup, U-Net code tested on random fake tiles, the evaluation notebook skeleton, and the Introduction + Related Work draft.

After that push, nobody waits on anybody until Day 3 evening.

---

## 3. Shared contracts (agree on Day 1, then do not change without telling the other person)

### 3.1 Settings: `src/config.py`
Study areas, dates, bands, scale, projection, block size, random seed. Already started; Ibad fills the study-area polygons on Day 1.

### 3.2 Features (same for every model)
| Group | Features |
|---|---|
| Optical (Sentinel-2) | B2, B3, B4, B8, B11, B12, NDWI, MNDWI, NDVI |
| Elevation (Copernicus DEM 30 m) | elevation, slope, hillshade (shadow clue) |
| Radar (Sentinel-1) | VV, VH (dB) |

Ablation sets: `optical`, `optical+dem`, `optical+dem+radar` (names fixed in config).

### 3.3 Test areas (the "two exams")
- **Train area:** Hunza + Gilgit (Karakoram), split into 5 km blocks, 5 folds (fixed seed).
- **Exam A (same range):** spatial-block cross-validation inside Hunza + Gilgit, plus Shigar (Karakoram, never trained on).
- **Exam B (new range):** Chitral (Hindu Kush, never trained on).
- Random pixel splits are **not** allowed anywhere, including inside hyperparameter tuning.

### 3.4 Prediction format (so one notebook can score everything)
Every model saves, for every test tile, a 0/1 lake mask:
`outputs/predictions/<model>/<area>/<tile_id>.tif` (same size and projection as the tile).
Model names: `logreg`, `otsu`, `rf`, `xgb`, `lgbm`, `svm`, `unet`.
Classic models predict pixel-by-pixel on the same tiles Arsalan exports, so the U-Net and the tree models are scored on exactly the same ground.

### 3.5 Data never goes to GitHub
Labels (HKH-PK-2020) must not be re-uploaded publicly. All data lives in a shared Google Drive folder `glacial-lake-data/`. The repo holds code, notebooks, small result tables and figures only (`.gitignore` already blocks `data/` and `*.tif`).

---

## 4. Files and owners

| File | Owner | What it does |
|---|---|---|
| `src/config.py` | A (B reviews) | All shared settings |
| `src/features.py` | A | Builds the GEE feature stack for any area and date range |
| `notebooks/01_study_areas_and_features.ipynb` | A | Draws areas, checks images, visual check of features |
| `notebooks/02_pixel_sampling.ipynb` | A | ~30,000 balanced pixels incl. hard negatives → CSV |
| `notebooks/03_tile_export.ipynb` | B | 256×256 tiles + lake masks for all 4 areas → Drive |
| `notebooks/04_eda_preprocessing.ipynb` | A | Missing values, outliers, scaling, distributions, correlations |
| `notebooks/05_classic_models.ipynb` | A | Tune + train LogReg, Otsu, RF, XGB, LGBM, SVM; predict on tiles; SHAP |
| `notebooks/06_unet.ipynb` | B | Train + tune U-Net (ResNet-18 encoder); predict on tiles |
| `notebooks/07_evaluate_compare.ipynb` | B | Scores all models: F1, IoU, precision, recall, transfer gap, size bins, McNemar |
| `notebooks/08_lake_change.ipynb` | A | Best model on old year vs 2025; lakes gained, area growth, GLOF watch list |
| `paper/` | both, by section | Paper source (format to confirm with instructor) |
| `slides/` | both | Final slides |

---

## 5. Day-by-day

### Day 1: Sat 28 Nov
| Time | Ibad (A) | Arsalan (B) |
|---|---|---|
| First hour, together | Both: Earth Engine sign-up + a Google Cloud project; create shared Drive folder; download labels from Zenodo; A uploads labels to GEE as an asset and shares it with B | |
| Morning | Fill study areas in `config.py`; write `src/features.py`; **push** | Colab GPU notebook; U-Net code on random fake 256×256 tiles; evaluation notebook skeleton that reads section 3.4 format |
| Afternoon | **Check image availability:** count Sentinel-2 SR images for Aug–Oct 2016, 2017, 2018, 2019 in Hunza (see risk 1). Notebook 01: visual check of features vs lake labels | Notebook 03: export tiles for Hunza + Gilgit first (uses `features.py`) |
| Evening | Start notebook 02 (pixel sampling) | Paper: Introduction + Related Work draft |

### Day 2: Sun 29 Nov
| Ibad (A) | Arsalan (B) |
|---|---|
| Notebook 02: export pixel CSV for all 4 areas | Finish tile exports (Shigar, Chitral) |
| Notebook 04: EDA + preprocessing + plots | Notebook 06: first U-Net training, Exam A folds |
| Notebook 05: baselines + RF working end-to-end | Paper: U-Net method section |

### Day 3: Mon 30 Nov
| Ibad (A) | Arsalan (B) |
|---|---|
| Tune RF, XGB, LGBM, SVM with block-CV; ablation (3 feature sets) | Tune U-Net (learning rate, batch, epochs); Exam A + Exam B predictions |
| Predict all classic models on test tiles (section 3.4 format); **push by evening** | Notebook 07: score U-Net; plug in classic predictions as they arrive |
| SHAP charts | Failure breakdown by lake size |

### Day 4: Tue 1 Dec (submit tonight)
| Ibad (A) | Arsalan (B) |
|---|---|
| Notebook 08: change map + numbers, compare with 2022–24 inventory, GLOF watch list | Final comparison table + transfer chart + McNemar |
| Paper: Data, Preprocessing, EDA, Classic method, Change results | Paper: Results (comparison) |
| **Together, evening:** Discussion, Conclusion, abstract, IEEE references, slides, README dataset links, proofread, submit | |

### Day 5: Wed 2 Dec: buffer only. If the deadline is really the 1st, there is no buffer, so cut using section 7 early.

---

## 6. Known risks

1. **Sentinel-2 surface reflectance may be missing for 2016.** GEE's `S2_SR_HARMONIZED` starts in 2017 and is patchy in Asia before 2019. If Hunza has few images for Aug–Oct 2016/2017, the change study becomes **2019 → 2025** (still useful, and the 2022–24 inventory still works as a check). Decide on Day 1 afternoon.
2. **Clouds/snow:** use Aug–Oct median composites with the s2cloudless mask.
3. **Shadows look like water:** slope, hillshade and radar features; hard-negative sampling.
4. **Exports are slow:** start GEE exports early and let them run while writing.
5. **Someone publishes the same idea:** re-check the literature on Day 4 (RESEARCH_LOG has the search method).

## 7. If time runs short, cut in this order
1. SVM tuning range (SVM is slowest; use a smaller sample).
2. McNemar test.
3. U-Net ablation (keep U-Net on the full feature set only).
4. Change study shrinks to Hunza only.

Never cut: 4 tuned classic models, Exam A vs Exam B, the metrics table, EDA + preprocessing.

---

## 8. Course requirements checklist

| Requirement | Where it is covered | Owner |
|---|---|---|
| Problem definition | Paper intro, brief | B |
| Real dataset + link | HKH-PK-2020 (Zenodo) + Sentinel/DEM in GEE; README links | A |
| Missing values | Notebook 04 (cloud gaps, radar gaps) | A |
| Scaling | Notebook 04 (StandardScaler fit on train only) | A |
| Feature engineering | `features.py`: NDWI, MNDWI, NDVI, slope, hillshade, dB radar | A |
| EDA | Notebook 04 | A |
| ≥ 4 ML models | RF, XGBoost, LightGBM, SVM (+ LogReg, Otsu baselines, + U-Net) | A, B |
| Hyperparameter tuning | Notebooks 05, 06 (Optuna / RandomizedSearchCV, block CV) | A, B |
| Proper metrics | F1, IoU, precision, recall, transfer gap | B |
| Comparative analysis | Notebook 07, Results section | B |
| Research paper, IEEE citations | `paper/` | both |
| Code | this repo | both |
| Slides | `slides/` | both |
| Bonus: GEE + ML, climate/water/remote sensing, novelty | Whole project; novelty = cross-range test | both |

**Still unknown (ask the instructor):** exact deadline date and time, paper template and page limit, presentation length, how to submit, and whether the topic is approved.
