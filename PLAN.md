# Work Plan: two people in parallel

**Team:** Ibad (Person A, data) and Arsalan (Person B, models)
**Start:** Sat 28 Nov 2026. **Target submit:** Tue 1 Dec night. Wed 2 Dec is buffer only.
**Topic (approved):** Do glacial-lake classifiers trained in the Karakoram still work in the Hindu Kush? Full background: [docs/Glacial_Lake_Team_Brief.pdf](docs/Glacial_Lake_Team_Brief.pdf), sources: [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md).

> **Deep learning (U-Net) is NOT in this plan.** It is an extra, not a course requirement. We do it only after everything below is finished. See section 9. (The team brief PDF still mentions the U-Net; this plan replaces it for now.)

---

## 1. The split in one picture

| | **Person A: Ibad (data)** | **Person B: Arsalan (models)** |
|---|---|---|
| Owns | GEE feature stack, pixel table (CSV), test-area tiles, 2019/2016→2025 lake-change maps | EDA + preprocessing, 4 tuned classic models + 2 baselines, feature ablation, SHAP, the evaluation notebook (all metrics) |
| Paper sections | Introduction, Related Work, Data and Study Area, Change results | Preprocessing + EDA, Models and Tuning, Evaluation method, Model comparison results |
| Slides | Problem, data, change maps | EDA, models, results |
| Together | Day 1 setup, Discussion, Conclusion, abstract, final proofread | |

**Rule that keeps us from blocking each other:** both people use the *same* settings (`src/config.py`) and the *same* data format (section 3). Arsalan can write and test all model code on a small fake CSV with the agreed columns before the real CSV arrives.

**Rule that keeps Git clean:** each person edits only the files they own (section 4). Always `git pull` before you start and before you push.

---

## 2. The dependencies, and how we avoid waiting

| Arsalan needs | From Ibad | When | Until then, Arsalan does |
|---|---|---|---|
| Pixel CSV | notebook 02 | Day 2 midday | Model + tuning code on a fake CSV with the same columns; Methods outline for the paper |
| Test-area tiles (Shigar, Chitral) | notebook 03 | Day 2 evening | Tuning on the CSV; evaluation code on fake tiles |

| Ibad needs | From Arsalan | When | Until then, Ibad does |
|---|---|---|---|
| Best trained model (`.pkl` on Drive) | notebook 05 | Day 3 evening | Builds and exports the old-year and 2025 feature stacks so they are ready to predict on |

---

## 3. Shared contracts (agree on Day 1, then do not change without telling the other person)

### 3.1 Settings: `src/config.py`
Study areas, dates, bands, scale, projection, block size, random seed, model names. Ibad fills the study-area polygons on Day 1.

### 3.2 Features (same for every model)
| Group | Features |
|---|---|
| Optical (Sentinel-2) | B2, B3, B4, B8, B11, B12, NDWI, MNDWI, NDVI |
| Elevation (Copernicus DEM 30 m) | elevation, slope, hillshade (shadow clue) |
| Radar (Sentinel-1) | VV, VH (dB) |

Ablation sets: `optical`, `optical+dem`, `optical+dem+radar` (names fixed in config).

### 3.3 Pixel CSV columns (Ibad writes, Arsalan reads)
`area, block_id, fold, x, y, <the 14 features in config order>, label, sample_type`
- `label`: 1 = lake, 0 = not lake
- `sample_type`: `lake`, `shadow`, `ice_snow`, `river`, `other` (so we can report errors by type)
- `fold`: 0–4 for Hunza + Gilgit; `-1` for Shigar and Chitral (test only)

### 3.4 Test areas (the "two exams")
- **Train area:** Hunza + Gilgit (Karakoram), split into 5 km blocks, 5 folds (fixed seed).
- **Exam A (same range):** spatial-block cross-validation inside Hunza + Gilgit, plus Shigar (Karakoram, never trained on).
- **Exam B (new range):** Chitral (Hindu Kush, never trained on).
- Random pixel splits are **not** allowed anywhere, including inside hyperparameter tuning.

### 3.5 Why we also need tiles
The pixel CSV is balanced (half lake), but real mountains are ~95% not-lake. Scoring only on the balanced CSV would make precision look too good, and it cannot tell us which whole lakes were missed. So Ibad exports full 256×256 tiles (features + true lake mask) for Shigar and Chitral, and Arsalan's models predict every pixel in them. Predictions are saved as:
`outputs/predictions/<model>/<area>/<tile_id>.tif`
Model names: `logreg`, `otsu`, `rf`, `xgb`, `lgbm`, `svm`. (These tiles will also be reused if we add the U-Net later.)

### 3.6 Data never goes to GitHub
Labels (HKH-PK-2020) must not be re-uploaded publicly. All data and trained models live in a shared Google Drive folder `glacial-lake-data/`. The repo holds code, notebooks, small result tables and figures only (`.gitignore` already blocks `data/`, `*.tif`, `*.pkl`).

---

## 4. Files and owners

| File | Owner | What it does |
|---|---|---|
| `src/config.py` | Ibad (Arsalan reviews) | All shared settings |
| `src/features.py` | Ibad | Builds the GEE feature stack for any area and date range |
| `notebooks/01_study_areas_and_features.ipynb` | Ibad | Draws areas, counts images, visual check of features vs labels |
| `notebooks/02_pixel_sampling.ipynb` | Ibad | ~30,000 balanced pixels incl. hard negatives → CSV (section 3.3) |
| `notebooks/03_test_tiles.ipynb` | Ibad | 256×256 tiles + lake masks for Shigar and Chitral → Drive |
| `notebooks/04_eda_preprocessing.ipynb` | Arsalan | Missing values, outliers, scaling, distributions, correlations, maps |
| `notebooks/05_classic_models.ipynb` | Arsalan | Tune + train LogReg, Otsu, RF, XGB, LGBM, SVM; ablation; SHAP; save best model |
| `notebooks/06_predict_tiles.ipynb` | Arsalan | Every model predicts every test tile (section 3.5 format) |
| `notebooks/07_evaluate_compare.ipynb` | Arsalan | F1, IoU, precision, recall, transfer gap, detection by lake size and type, McNemar |
| `notebooks/08_lake_change.ipynb` | Ibad | Best model on old year vs 2025; lakes gained, area growth, GLOF watch list |
| `paper/` | both, by section | Paper source |
| `slides/` | both | Final slides |

---

## 5. Day-by-day

### Day 1: Sat 28 Nov
| Time | Ibad (data) | Arsalan (models) |
|---|---|---|
| First hour, together | Both: Earth Engine sign-up + a Google Cloud project; create shared Drive folder; download labels from Zenodo; Ibad uploads labels to GEE as an asset and shares it | |
| Morning | Fill study areas in `config.py`; write `src/features.py`; **push** | Make a fake CSV with the section 3.3 columns; write notebook 05 skeleton (block-CV, Optuna, 6 models) and run it on the fake data |
| Afternoon | **Check image availability** for Aug–Oct 2016/2017/2018/2019 in Hunza (risk 1). Notebook 01: visual check | Notebook 04 skeleton (EDA plots, scaling inside the CV pipeline); notebook 07 skeleton on fake tiles |
| Evening | Start notebook 02 (pixel sampling) | Paper: Methods outline (preprocessing, models, tuning, metrics) |

### Day 2: Sun 29 Nov
| Ibad (data) | Arsalan (models) |
|---|---|
| Notebook 02: export pixel CSV for all 4 areas → Drive (**by midday**) | Notebook 04 on the real CSV: EDA + preprocessing |
| Notebook 03: export Shigar + Chitral test tiles → Drive (**by evening**) | Notebook 05: baselines + Random Forest end-to-end; start tuning XGB, LGBM |
| Paper: Introduction + Related Work | |

### Day 3: Mon 30 Nov
| Ibad (data) | Arsalan (models) |
|---|---|
| Build + export old-year and 2025 feature stacks for notebook 08 | Finish tuning RF, XGB, LGBM, SVM; ablation (3 feature sets); SHAP |
| Paper: Data and Study Area section, data figures and maps | Notebook 06: predict all test tiles; notebook 07: all metrics, transfer gap, size bins |
| | **Evening:** best model `.pkl` → Drive |

### Day 4: Tue 1 Dec (submit tonight)
| Ibad (data) | Arsalan (models) |
|---|---|
| Notebook 08: change map + numbers, compare with the 2022–24 inventory, GLOF watch list | McNemar test; final comparison table + transfer chart |
| Paper: Change results; README dataset links | Paper: Results (model comparison) |
| **Together, evening:** Discussion, Conclusion, abstract, IEEE references, slides, proofread, submit | |

### Day 5: Wed 2 Dec: buffer. If time is left, start the U-Net (section 9).

---

## 6. Known risks

1. **Sentinel-2 surface reflectance may be missing for 2016.** GEE's `S2_SR_HARMONIZED` starts in 2017 and is patchy in Asia before 2019. If Hunza has few images for Aug–Oct 2016/2017, the change study becomes **2019 → 2025**. Decide on Day 1 afternoon.
2. **Clouds/snow:** Aug–Oct median composites with the s2cloudless mask.
3. **Shadows look like water:** slope, hillshade and radar features; hard-negative sampling.
4. **Exports are slow:** start GEE exports early and let them run while writing.
5. **Someone publishes the same idea:** re-check the literature on Day 4 (RESEARCH_LOG has the search method).

## 7. If time runs short, cut in this order
1. SVM tuning range (SVM is slowest; tune on a smaller sample).
2. McNemar test.
3. Change study shrinks to Hunza only.

Never cut: 4 tuned classic models, Exam A vs Exam B, the metrics table, EDA + preprocessing.

---

## 8. Course requirements checklist

| Requirement | Where it is covered | Owner |
|---|---|---|
| Problem definition | Paper intro, brief | Ibad |
| Real dataset + link | HKH-PK-2020 (Zenodo) + Sentinel/DEM in GEE; README links | Ibad |
| Missing values | Notebook 04 (cloud gaps, radar gaps) | Arsalan |
| Scaling | Notebook 04/05 (scaler fit on training folds only) | Arsalan |
| Feature engineering | `features.py`: NDWI, MNDWI, NDVI, slope, hillshade, dB radar | Ibad |
| EDA | Notebook 04 | Arsalan |
| ≥ 4 ML models | RF, XGBoost, LightGBM, SVM (+ LogReg and Otsu baselines) | Arsalan |
| Hyperparameter tuning | Notebook 05 (Optuna / RandomizedSearchCV, block CV) | Arsalan |
| Proper metrics | F1, IoU, precision, recall, transfer gap | Arsalan |
| Comparative analysis | Notebook 07, Results section | Arsalan |
| Research paper, IEEE citations | `paper/` | both |
| Code | this repo | both |
| Slides | `slides/` | both |
| Bonus: GEE + ML, climate/water/remote sensing, novelty | Whole project; novelty = cross-range test | both |

**Still unknown (ask the instructor):** exact deadline date and time, paper template and page limit, presentation length, how to submit.

---

## 9. Later: deep-learning extension (U-Net), only after sections 5–8 are done

Not required by the course; it makes the paper stronger. When we start it:
- Export 256×256 tiles for Hunza + Gilgit too (same notebook 03, same format).
- Train a U-Net with a pretrained ResNet-18 encoder on Colab's free GPU; flips/rotations, early stopping.
- Same exams (A and B), same prediction format, scored by the same notebook 07, so it slots straight into the comparison table.
- Add `unet` to `MODELS` in `config.py` (it is waiting in `MODELS_LATER`).
