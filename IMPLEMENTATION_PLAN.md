# Project Implementation Plan

**Project:** Do glacial-lake classifiers trained in the Karakoram still work in the Hindu Kush? (topic approved)
**Team:** Ibad (Machine-Learning track) and Arsalan (Deep-Learning track)
**Dates:** start Sat 28 Nov 2026 · submit Tue 1 Dec night · Wed 2 Dec = buffer only
**Background:** [docs/Glacial_Lake_Team_Brief.pdf](docs/Glacial_Lake_Team_Brief.pdf) · sources: [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md)

---

## 0. The whole project in 30 seconds

1. Earth Engine builds one image per area with 14 "clues" per 10 m pixel (colour bands, water indices, height, slope, shadow, radar) plus the true lake outline. **Done: `src/features.py`.**
2. **Ibad (ML track)** turns that into a table of pixels, trains 4 classic models (Random Forest, XGBoost, LightGBM, SVM) plus 2 simple baselines.
3. **Arsalan (DL track)** turns it into 256×256 image tiles and trains a U-Net.
4. Every model is trained on **Hunza + east Gilgit** (Karakoram and its western margin) and tested on the same exams:
   - **Exam A, Shigar:** same mountain range, valley never seen.
   - **Exam B, Chitral:** different mountain range (Hindu Kush).
   - **Middle test, west Gilgit:** next door to the training area, but a different range (Hindu Raj). Optional, run last. It separates "new range" from "far away".
   - **Transfer gap = score on Shigar − score on Chitral,** reported for F1 *and* for scores that do not depend on how many lakes an area has (recall, lake detection rate by size, false alarms per km²; section 3.8). This is our headline result.
5. One shared scoring notebook scores every model on exactly the same test tiles.
6. The best model maps lakes in an older year and 2025 → lake growth per valley.

```
                      src/features.py (GEE, done)
                     /                         \
     Ibad: pixel CSV (02)                Arsalan: tiles for all 4 areas (03)
     EDA + preprocessing (04)                     |
     tune 6 models (05)                  U-Net train + tune (07)
     predict test tiles (06) <-- uses Shigar/Chitral tiles
               \                                  /
                 shared scoring notebook (08, Arsalan)
                                  |
                 lake change 2019 -> 2025 (09, Ibad)
```

---

## 1. Who owns what

| | **Ibad: ML track** | **Arsalan: DL track** |
|---|---|---|
| Data | `features.py` (done), pixel CSV | Tile grid + tile export (all 4 areas, later the change years) |
| Models | Logistic regression, Otsu threshold, RF, XGBoost, LightGBM, SVM | U-Net (ResNet-18 encoder) |
| Analysis | EDA, preprocessing, feature ablation, SHAP | Shared scoring (all models), failure analysis by lake size/type, McNemar |
| Application | Lake-change maps + GLOF watch list | Runs the U-Net on the change tiles if the U-Net wins |
| Paper | Introduction, Related Work, Data & Study Area, ML Methods, ML Results, Change Results | DL Method, Evaluation Method, Model Comparison, Failure Analysis |
| Slides | Problem, data, EDA, ML models, change maps | U-Net, comparison, failures |
| Together | Day 1 setup (1 hour), Abstract, Discussion, Conclusion, references, final proofread | |

**Git rules**
- Edit only the files you own (section 4). If you need a change in someone else's file, ask them.
- `git pull` before you start and before you push.
- Never commit data (labels, CSVs, tiles, models). They live on Google Drive (section 3.5).

---

## 2. Day 1 setup, together (about 1 hour)

| # | Step | Who |
|---|---|---|
| 1 | Both sign up for Earth Engine (code.earthengine.google.com), create a Google Cloud project, enable the Earth Engine API, register it as non-commercial/academic. | both |
| 2 | Create the shared Drive folder (section 3.5) and share it with each other. | Ibad |
| 3 | Download HKH-PK-2020 from Zenodo (10.5281/zenodo.15476013). Upload the shapefile to GEE: *Assets → New → Shape files*. Share the asset with Arsalan (Reader). Look at its columns: if it has a lake-type column (e.g. supraglacial / moraine-dammed), tell Arsalan. | Ibad |
| 4 | ✅ Study areas defined as named HydroSHEDS basins (section 3.2); no drawing or assets needed. Reviewed by the senior-ds-guide agent on 28 Nov. | Ibad |
| 5 | ✅ `LABELS_ASSET` and `AREAS` filled in `src/config.py`; `GEE_PROJECT` is set per person in Colab. | Ibad |
| 6 | Colab: clone the repo, `pip install earthengine-api`, run `features.init()` and `features.count_images("hunza", *features.season_dates(2020))` to prove it works for both. | both |

After step 6 nobody waits on anybody until Day 2 evening.

---

## 3. Shared rules (contracts)

Change these only after telling the other person: they keep the comparison fair.

### 3.1 Settings: `src/config.py`
Areas, dates, 14 features (fixed order), 10 m pixels, projection `EPSG:32643`, tile size 256, block size 20,480 m, border gap 5,120 m, glacier-zone buffer 2 km, seed 42, model names, lake-size bins.

### 3.2 Study areas (LOCKED 29 Nov; whole river basins from HydroSHEDS)
| Area (`config` name) | Range | Role | What it is | Lakes (area) | Lakes scored after border gap |
|---|---|---|---|---|---|
| Hunza (`hunza`) | Karakoram | **train** | Whole Hunza basin | 1,717 (13,748 km²) | — |
| East Gilgit (`gilgit_east`) | Karakoram's western margin | **train** | Ishkoman valley + lower Gilgit (Gahkuch → Gilgit) | 401 (5,377 km²) | — |
| Shigar (`shigar`) | Karakoram | **Exam A** | Whole Shigar basin | 1,726 (7,040 km²) | 1,711 (6,521 km²) |
| Chitral (`chitral`) | Hindu Kush | **Exam B** | Chitral basin above Chitral town | 532 (13,356 km²) | 526 (13,066 km²) |
| West Gilgit (`gilgit_west`) | Hindu Raj | **middle test** (optional, run last) | Ghizer above Gupis: Yasin, Phander, Shandur | 546 (7,406 km²) | 479 (6,809 km²) |

Training total: **2,118 lakes**. All counts were checked in GEE on 29 Nov from the exact IDs in `config.py`, with each lake counted once by its centre point. Chitral touches east Gilgit at its north-east corner (Karambar/Broghil), so the border gap trims Chitral as well. Arsalan's earlier figure of "~1,050 lakes on the Hindu Kush side" is Chitral (532) + west Gilgit (546).

- Areas are lists of HydroSHEDS basin IDs in `config.AREAS`; `features.get_region(name)` builds them. Each lake belongs to exactly one area (counted by its centre point).
- **Why west Gilgit is not trained on:** it borders Chitral and belongs to a different range, so training on it would make the Chitral exam easier and the "Karakoram-trained" claim false. As a test it is valuable: if its score ≈ Shigar, the drop is about distance/climate; if ≈ Chitral, it is about the range.
- **Border gap:** test areas lose a 5,120 m strip next to the training areas (`features.scoring_region`), so no test pixel or tile sits right beside training land. Each tile belongs to the area that contains its centre.
- **Glacier zone:** we only sample pixels and make tiles within 2 km of a GLIMS glacier (`features.glacier_zone`), the same rule in every area. It does not use the lake labels. The paper says "scored within the glacierised zone".
- **Zone width stays 2 km (agreed 29 Nov).** It keeps `pixels_2020.csv` valid. Share of labelled lakes inside the zone (Arsalan's check): Hunza 99 %, Shigar 99 %, Chitral 89 %, west Gilgit 80 %, east Gilgit 59 % (a 5 km zone would give Chitral 99 %, west Gilgit 98 %, east Gilgit 73 %). **The paper states these coverage numbers.** Lakes outside the zone (e.g. Attabad Lake) are neither trained on nor scored.
- **Paper wording:** "trained on the Karakoram and its western margin (Ishkoman)"; "the score drops from Shigar to Chitral", not "models fail in the Hindu Kush" (one basin per condition).

### 3.3 Features (same 14 for every model, this order)
`B2 B3 B4 B8 B11 B12 NDWI MNDWI NDVI | elevation slope hillshade | VV VH`
Ablation sets: `optical`, `optical+dem`, `optical+dem+radar`.
Dates: Aug 1 – Oct 31 2020 (labels are from Sep 2020). In code: `season_dates(2020)` = 2020-08-01 to 2020-11-01, because Earth Engine's end date is exclusive.

### 3.4 Honest testing
- Train only on Hunza + east Gilgit. **Never** use Shigar, Chitral or west Gilgit for training, tuning, scaling or picking thresholds.
- Hyperparameter tuning uses **spatial-block cross-validation** inside the training areas: 20,480 m blocks (= 8×8 tiles), 5 folds, given by `features.assign_folds()`. Big blocks so neighbouring land rarely ends up in different folds. Never random pixels.
- **Balanced folds (29 Nov, version 3):** all 69 training blocks are listed in `src/block_folds.csv` (frozen), balanced on the number of labelled lakes **inside the 2 km glacier zone** (the only lakes we train and score on): 523 / 352 / 353 / 353 / 352 (1,933 of the 2,118 training lakes are in the zone). Fold 0 is one block (Batura/Passu, 523 in-zone lakes, more than the average fold), which cannot be split; folds 1–4 are within 1 lake of each other. **Never tune on a single fold; report CV scores per fold.** `assign_folds()` reads this table. **Both tracks must use `assign_folds()`**, and the notebooks must **re-assign the `fold` column of `pixels_2020.csv` with `F.assign_folds(df.block_id)` when loading it** (the column stored on Drive is from an earlier version).
- Final model of each type = best settings, retrained on all training areas.

### 3.5 Data on Google Drive (never on GitHub)
The folder lives in Ibad's Gmail Drive and is shared as Editor with the team. Each person adds a shortcut to it in **My Drive** (right-click → Organize → Add shortcut), so in Colab it is always at `config.DRIVE_ROOT` = `/content/drive/MyDrive/glacial-lake-data`. **All code builds data paths from `config.DRIVE_ROOT`** (`LABELS_DIR`, `CSV_DIR`, `TILES_DIR`, `MODELS_DIR`, `STATS_DIR`, `PRED_DIR`); never type a Drive path by hand.
```
glacial-lake-data/
  labels/                  HKH-PK-2020 zip (as downloaded)
  csv/pixels_2020.csv      Ibad, notebook 02
  tiles/2020/<area>/       Arsalan, notebook 03  (<area>_<col>_<row>.tif)
  tiles/2020/index.csv     Arsalan, notebook 03
  tiles/<year>/<area>/     change-year tiles (no labels), notebook 03
  models/                  <model>.pkl (Ibad), unet_best.pt (Arsalan)
  predictions/<model>/<area>/<tile_id>.tif   both
  stats/norm_stats.json    channel mean/std from train tiles (Arsalan)
```

### 3.6 Pixel CSV (Ibad writes; used for ML training and EDA)
Columns: `area, block_id, fold, x, y, <14 features>, label, sample_type`
- `label`: 1 lake, 0 not lake. `sample_type`: 0 other, 1 lake, 2 shadow, 3 ice_snow, 4 river.
- `fold`: 0–4 for the training areas (Hunza, east Gilgit), −1 for all test areas. **Always recompute it on load** with `F.assign_folds(df.block_id)` for training rows (the fold table can change before tuning starts; the stored column may be out of date).
- Empty cells are allowed (cloudy or no radar). They are handled in notebook 04, not deleted in GEE.

### 3.7 Tiles (Arsalan writes; used by both)
- GeoTIFF, 256×256 pixels, 10 m, `EPSG:32643`, **17 bands in this order:** 14 features, `label`, `sample_type`, `block_id`. Change-year tiles have only the 14 features.
- Name: `<area>_<col>_<row>.tif`, where col = floor(x / 2560), row = floor(y / 2560).
- `index.csv`: `tile_id, area, col, row, block_id, fold, n_valid, n_lake`.
- Which tiles: grid cells whose **centre** lies in the area's `scoring_region` (so each cell belongs to one area, and test areas keep the border gap) and that touch the glacier zone (`glacier_zone`, within 2 km of a GLIMS glacier). The rule does **not** use the lake labels. Test tiles are **never** filtered further, so the lake / not-lake mix stays realistic.
- **Score only inside the zone (`tiles.SCORE_ONLY_IN_ZONE = True`, agreed 29 Nov):** in every tile, `label` and `sample_type` are empty (NaN) outside the glacier zone, so those pixels are neither used in the U-Net loss nor scored. The 14 features are kept, so the U-Net still sees the surroundings. This matches the pixel table, which was sampled inside the zone only, so ML and DL are trained and scored on the same land.
- **Cost (Arsalan's test, 29 Nov):** 20 Shigar tiles used 99 EECU-seconds (~5 s per tile), so all tiles ≈ 20–25 EECU-hours, well inside the 150-hour Community quota. No recipe change needed. Check Earth Engine's usage page after the first full area.
- **Export order (agreed 29 Nov):** training tiles (Hunza, east Gilgit) first — needed for the U-Net and the cut-off sample — then Shigar and Chitral, then west Gilgit if time allows.
- Storage is not a constraint: the Drive has 5 TB. Still keep the 20-tile pilot to check the tiles by eye.

### 3.8 Predictions (both write; scoring notebook reads)
`predictions/<model>/<area>/<tile_id>.tif`: same grid as the tile, 1 band `uint8`, 1 = lake, 0 = not lake, 255 = no data.
Models: `logreg otsu rf xgb lgbm svm unet`.

**Decision threshold (important):** the ML models learn from a 50/50 pixel sample, but real tiles are ~95 % not-lake, so a 0.5 cut-off would call too many pixels "lake". Each model's threshold is therefore chosen on **out-of-fold predictions** for training-area tiles: for each block fold, the model trained on the other folds predicts a **fixed random sample of 120 tiles from the held-out fold** (`results/threshold_tiles.csv`, drawn once with seed 42, the same sample for all 7 models; using every training tile would not finish on free Colab). The samples are pooled, and the cut-off with the best F1 wins. This way the threshold is never picked on tiles the model learned from, and never on Shigar or Chitral. The U-Net does exactly the same with its cross-validation models. Record every threshold in `results/thresholds.csv`. *(Agreed with Arsalan, 28 Nov.)*

**Wrong labels (agreed 30 Nov):** HKH-PK-2020 polygon 564 in Chitral is a snow-covered slope, not a lake (median slope 37°, ~500 m height range, NDWI > 0.2 on 1 % of its pixels). Its outline is in `src/label_exclusions.json`; pixels inside it are **ignored everywhere** — dropped from the pixel table by `preprocess.load_pixels` (445 Chitral lake pixels), masked in the U-Net loss by `dataset.py`, and not scored by `metrics.load_area`. Rule: an outline is excluded only if it breaks what any lake must be (level water on near-flat ground), never because a model disagrees. The paper reports Chitral both ways. Evidence: `results/label_check_poly564.txt`.
**Extended 30 Nov (both agreed, before any tile score was looked at):** Arsalan scanned every labelled outline in the tiles (>= 5,400 m², checked on the image) and found more outlines with no water (NDWI > 0.2 on < 2 % of pixels). The ones in the **test areas** are excluded too, so both exams are treated alike: Shigar 4232, 4246, 4247, 4248, 5538 · Chitral 564, 701 · west Gilgit 7075 (0-based index). Chitral 557 (unsure) is kept. Wrong outlines in the **training areas** (Hunza 5733, 5734, 5735, 5737, 5950; east Gilgit 2043, 6887; ~0.8 % of training lake pixels) are left as they are: every model was trained on them, so nobody retrains. Steep slope alone is NOT a safe rule (7 steep outlines are real lakes). Every tile score is reported with and without the exclusions. Limits for the paper: outlines under 54 pixels could not be checked, and an NDWI-based rule slightly favours models that use NDWI.

**Non-glacial water (agreed 28 Nov):** our labels only mark *glacial* lakes, so other water (e.g. Attabad Lake, rivers) is `label = 0` and tagged `sample_type = 4` (river). It stays a hard negative for training, but every score is reported **twice**: with all pixels (strict) and with `sample_type = 4` pixels left out (fair). The paper shows both. To stop real lake edges from being called "river", only JRC water more than 50 m from a labelled lake is tagged river (`config.LAKE_EDGE_BUFFER_M`).

**Scores that do not depend on lake density (reviewer must-fix, 29 Nov):** Chitral has about 6× fewer lakes per km² than Shigar, and F1 drops when lakes are rare even if a model is just as good. So every table reports, next to precision / F1 / IoU:
- **recall** and the **lake detection rate by size bin** (how many real lakes were found);
- **false alarms per km²** of scored area (how much non-lake was called lake).

The transfer gap is reported in these terms too. The paper's headline uses detection rate and false alarms per km², with F1 alongside.

---

## 4. Files

| File | Owner | Purpose | Done when |
|---|---|---|---|
| `src/config.py` | Ibad | Shared settings | ✅ areas, labels, Drive paths filled |
| `src/features.py` | Ibad | GEE feature stack, areas, border gap, glacier zone | ✅ written and reviewed; first real run in notebook 01 |
| `src/tiles.py` | Arsalan | Tile grid, download one tile, write `index.csv` | One tile opens with 17 correct bands |
| `src/dataset.py` | Arsalan | PyTorch dataset: read tile, normalise, augment | A batch loads with shape (B,14,256,256) |
| `src/metrics.py` | Arsalan | Pixel and lake-level scores from masks | Tested on a hand-made 2-lake example |
| `src/ml_predict.py` | Ibad | Apply a saved sklearn model to a tile → mask | Mask matches tile grid |
| `notebooks/01_setup_check.ipynb` | Ibad | Areas, lake counts by centre, image counts per year, map of features vs labels | Old year confirmed (2019 expected) |
| `notebooks/02_pixel_sampling.ipynb` | Ibad | Stratified sample → `pixels_2020.csv` | CSV on Drive, ~30,000 rows |
| `notebooks/03_tile_export.ipynb` | Arsalan | Export tiles 2020 (4 areas) and change years | Tiles + index on Drive |
| `notebooks/04_eda_preprocessing.ipynb` | Ibad | Missing values, outliers, scaling, plots | Figures saved to `figures/` |
| `notebooks/05_ml_models.ipynb` | Ibad | Tune 6 models, ablation, SHAP, final models | `models/*.pkl` + `results/ml_cv.csv` |
| `notebooks/06_ml_predict_tiles.ipynb` | Ibad | Predict test tiles (Shigar, Chitral, then west Gilgit) for 6 models | Predictions on Drive |
| `notebooks/07_unet.ipynb` | Arsalan | Train, tune, predict U-Net | `unet_best.pt` + predictions |
| `notebooks/08_evaluate_compare.ipynb` | Arsalan | Score every model, gap, size bins, McNemar | `results/comparison.csv` + figures |
| `notebooks/09_lake_change.ipynb` | Ibad | Change numbers, maps, GLOF watch list | `results/lake_change.csv` + maps |
| `results/`, `figures/` | both | Small CSVs and PNGs (these **are** committed) | |
| `paper/`, `slides/` | both | Paper and slides | |

---

## 5. Ibad: ML track, step by step

### 5.1 Notebook 01: setup check (Day 1)
1. `features.init()`; draw the 5 areas (`get_region`) and their `scoring_region` on a map; recount lakes per area by centre point → table for the paper's Study Area section.
2. For each area, `count_images(area, *season_dates(y))` for y = 2016…2020 and 2025. Run this **before** any feature stack: the feature functions fail with unclear errors when a year has no images.
3. **Confirm the old year:** `config.CHANGE_YEARS` is already (2019, 2025). Switch to 2016/2017 only if Hunza has at least ~5 usable Sentinel-2 SR images *and* cloud-probability images for Aug–Oct of that year.
4. Visual check with `geemap`: false-colour image, MNDWI, hillshade, glacier zone, and lake outlines on top. Check that lakes look like lakes and shadows look like shadows. Known limitation for the paper: s2cloudless masks clouds but not cloud shadows; the Aug–Oct median mostly hides them.

### 5.2 Notebook 02: pixel sampling (Day 1 evening → Day 2 midday)
```python
img = F.feature_stack(area, *F.season_dates(2020))          # test areas: border gap already removed
img = img.updateMask(F.glacier_zone(area))                  # same zone as the tiles
sample = img.stratifiedSample(
    numPoints=0, classBand="sample_type", region=F.scoring_region(area),
    scale=10, projection=config.CRS, seed=config.SEED,
    classValues=[1, 2, 3, 4, 0], classPoints=[...],   # per area, see below
    dropNulls=False, geometries=False, tileScale=4)
ee.batch.Export.table.toDrive(sample, ...).start()
```
- Pixels per area: Hunza 14,000 · east Gilgit 6,000 · Shigar 5,000 · Chitral 5,000 · west Gilgit 3,000 (EDA only).
- Mix in each area: lake 50 % · shadow 12.5 % · ice/snow 12.5 % · river 5 % · other 20 %.
- Merge the CSVs; add `fold` with `F.assign_folds(df.block_id)` for the training areas, −1 for the rest. Save `pixels_2020.csv`.
- `updateMask(glacier_zone)` makes pixels outside the zone empty in *all* bands, which `dropNulls=False` would still return; drop rows whose `sample_type` is empty after export (those are outside the zone, not "missing values").
- If an export fails with "too many pixels", raise `tileScale` to 8 or 16.

### 5.3 Notebook 04: EDA + preprocessing (Day 2)
- **EDA:** class counts per area and type; histograms of every feature by lake/not lake; correlation heatmap; boxplots per area (how different Chitral looks from Hunza = "distribution shift"); a map of sample points.
- **Missing values:** % empty per feature and per area. Fix inside the model pipeline: `SimpleImputer(strategy="median", add_indicator=True)`.
- **Outliers:** clip each feature to its 1st–99th percentile, learned from training data only.
- **Scaling:** `StandardScaler` (needed by Logistic Regression and SVM; harmless for trees).
- All three steps go inside one sklearn `Pipeline`, so they are fitted only on training folds. This avoids leakage.

### 5.4 Notebook 05: models + tuning (Day 2 → Day 3)
- CV: `PredefinedSplit(test_fold=df.fold)` on training-area rows. Score = mean F1 over the 5 block folds.
- Tuning: Optuna, 40 trials per model (20 for SVM).

| Model | Library | Search ranges |
|---|---|---|
| Logistic regression | sklearn | `C` 1e-3–100 (log) |
| Otsu threshold | skimage `threshold_otsu` on MNDWI of the **threshold-sample training tiles** (realistic lake share; the 50/50 pixel table would set a cut-off for 50/50 data) | no tuning (the threshold is "learned") |
| Random Forest | sklearn | `n_estimators` 100–500, `max_depth` 5–30, `min_samples_leaf` 1–20, `max_features` sqrt/log2/0.5 |
| XGBoost | xgboost | `learning_rate` 0.01–0.3 (log), `max_depth` 3–10, `n_estimators` 100–800, `subsample` 0.6–1, `colsample_bytree` 0.6–1, `min_child_weight` 1–10 |
| LightGBM | lightgbm | `learning_rate` 0.01–0.3 (log), `num_leaves` 15–255, `n_estimators` 100–800, `subsample` 0.6–1, `colsample_bytree` 0.6–1, `min_child_samples` 5–100 |
| SVM (RBF, approximated) | sklearn `Nystroem(kernel="rbf", n_components=500)` + `SGDClassifier(loss="log_loss")` | `gamma` 1e-4–1 (log), `alpha` 1e-6–1e-2 (log). A plain `SVC` cannot predict millions of tile pixels on free Colab; the Nystroem version is the same RBF idea and predicts as fast as a linear model. Say so in the paper. |

- **Ablation:** for RF, XGB, LGBM and SVM, rerun CV with the best settings on `optical`, `optical+dem` and `optical+dem+radar` → `results/ml_ablation.csv`.
- **SHAP:** `shap.TreeExplainer` on XGB and LGBM (and RF on a 2,000-row sample) → bar chart + beeswarm in `figures/`.
- **Fold models:** in the last CV run with the best settings, save the 5 models (one per held-out fold) → `models/cv/<name>_fold<k>.pkl`. They are needed for the out-of-fold thresholds (5.5).
- **Final models:** retrain each with its best settings on all training-area rows → `models/<name>.pkl` (`joblib`). Save CV scores → `results/ml_cv.csv`.
- **Day 3 midday hand-over:** tell Arsalan that the models and predictions are ready.

### 5.5 Notebook 06: predict test tiles (Day 3)
`src/ml_predict.py`: open the tile with `rasterio`, take bands 1–14, reshape to (65,536 × 14), `predict_proba`, apply the model's threshold (section 3.8), write the mask with the tile's profile (`uint8`, nodata 255 where all features are empty).
1. **Thresholds (out-of-fold, section 3.8):** keep the 5 fold models from the CV in notebook 05 (`models/cv/<model>_fold<k>.pkl`). Each fold model predicts the **threshold-sample tiles** of its held-out fold (`results/threshold_tiles.csv`). Pool the probabilities, pick the cut-off with the best F1 → `results/thresholds.csv`.
2. Then the **final** models predict Shigar and Chitral (then west Gilgit, last) with those thresholds → `predictions/<model>/<area>/`.
3. **Timing check first:** predict 50 tiles with RF and time it. If the full run would take more than ~1 hour per model, lower `n_estimators`/`max_depth` for the final RF or predict in a second Colab session.

### 5.6 Notebook 09: lake change (Day 3 evening → Day 4)
1. Wait for Arsalan's comparison (Day 3 evening): use the model with the best Chitral F1.
2. Predict on the old-year and 2025 tiles (`ml_predict.py`, or Arsalan runs the U-Net if it wins).
3. Lakes = connected components ≥ 3 pixels (≥ 300 m²). Per area: number of lakes, total area, new lakes, % growth.
4. Check against the independent 2022–24 inventory (Zenodo 17948783): do our 2025 totals match theirs in the same areas?
5. **Watch list:** the 10 fastest-growing lakes within 10 km of a past outburst in the HMA GLOF database. Map plus table.

---

## 6. Arsalan: DL track, step by step

### 6.1 `src/tiles.py` + notebook 03: tile export (Day 1 → Day 2 evening)
1. Grid: `region.coveringGrid(ee.Projection(config.CRS).atScale(2560))`. Each cell = 256 × 256 pixels at 10 m.
2. Keep a cell only if its **centre** is inside `F.scoring_region(area)` and it touches `F.glacier_zone(area)` (section 3.7). No lake labels in this rule.
3. Download each cell directly (faster than Export tasks for small images), 8 at a time with a thread pool:
   ```python
   # .toFloat(): a GeoTIFF download needs all bands in one data type
   url = stack.select(BANDS_17).toFloat().getDownloadURL(
       {"region": cell, "scale": 10, "crs": config.CRS, "format": "GEO_TIFF"})
   ```
   Then save to `tiles/2020/<area>/<tile_id>.tif`. Retry failed tiles. Check each file is 256 × 256.
4. Write `index.csv` (section 3.7): `fold` from `F.assign_folds(block_id)` for the training areas, −1 otherwise. Also draw `results/threshold_tiles.csv` (120 tiles per fold, seed 42, section 3.8).
5. **Pilot first (agreed 28 Nov):** export 20 tiles per area, check them by eye, and count the kept cells per area. Storage is fine (5 TB Drive); the pilot is about correctness and download speed.
6. **Order:** Shigar + Chitral first (Ibad needs them Day 2 evening), then Hunza + east Gilgit, and west Gilgit **last** (after the change-year tiles; first thing to cut).
7. If a training area gives more than ~2,500 tiles, drop some tiles with no lakes (**training areas only**).
8. Day 3: same notebook with `with_labels=False` for the old year and 2025 (14 bands) → `tiles/<year>/`.

### 6.2 `src/dataset.py`
- Reads bands 1–14 as input and band 15 (`label`) as the target.
- Normalise each channel with mean/std from **training tiles only** → `stats/norm_stats.json`. Empty pixels (NaN) → 0 after normalising.
- Augment (training only): random horizontal/vertical flips and 90° rotations.

### 6.3 Notebook 07: U-Net (Day 2 → Day 3)
```python
import segmentation_models_pytorch as smp
model = smp.Unet("resnet18", encoder_weights="imagenet", in_channels=14, classes=1)
```
- Loss: BCE + Dice (lakes are few pixels; Dice helps). Optimiser: AdamW. Colab GPU (T4).
- Early stopping on validation IoU, patience 5, at most 40 epochs. **Copy the tiles from Drive to the local `/content` disk** before training (reading from Drive every epoch is very slow).
- **Tuning (cut to fit free Colab, reviewer 29 Nov):** learning rate {1e-4, 3e-4, 1e-3} with batch size 16 = **3 runs**, validating on **two folds together** (e.g. folds 1 + 3), never a single fold (folds are clustered, see 3.4). Pick the best by validation F1.
- **CV score:** **3 folds** with the best settings (folds grouped from the 5 block folds; say so in the paper). These 3 models also give the out-of-fold threshold (section 3.8).
- **Final model:** best settings on all training tiles, epochs = average best epoch from CV → `models/unet_best.pt`. Total: 3 + 3 + 1 = 7 training runs.
- **Predict** Shigar + Chitral tiles (then west Gilgit) → `predictions/unet/<area>/`.
- **Optional if time:** U-Net ablation with 9 (optical) and 12 (optical+dem) input channels.
- Figure: 6 example tiles (image | truth | U-Net | best tree model), including right and wrong cases.

### 6.4 `src/metrics.py` + notebook 08: scoring everything (Day 2 skeleton → Day 4)
- **Pixel scores per model × area:** add up TP, FP, FN over all tiles, then precision, recall, F1, IoU. Ignore nodata pixels. Report each score twice: **strict** (all pixels) and **fair** (river / non-glacial water pixels, `sample_type = 4`, left out). See section 3.8.
- **Density-independent scores (section 3.8):** recall, lake detection rate per size bin, and false alarms per km² of scored area, for every model × area.
- **Transfer gap:** Shigar − Chitral per model, for F1 *and* for detection rate and false alarms per km². Main table + bar chart. Add west Gilgit as a third bar when it exists.
- **Lake-level detection:** mosaic the tiles of an area back on their col/row grid first, so a lake cut by a tile edge is still one lake. True lakes = connected components in `label`; each lake belongs to the area containing its centre. A lake counts as found if ≥ 50 % of its pixels are predicted lake. Detection rate per size bin (`config.LAKE_SIZE_BINS_M2`: tiny < 5,400 m², small, medium, large).
- **False alarms by type:** share of `shadow`, `ice_snow` and `river` pixels wrongly called lake (from the `sample_type` band).
- **By lake type:** only if the label file has a type column.
- **McNemar:** best tree model vs U-Net on lake-level found / not found in Chitral (`statsmodels`). Pixel-level McNemar is meaningless with millions of pixels.
- **Confidence intervals:** bootstrap over whole blocks (1,000 resamples) for F1 and detection rate, if time.
- Build the notebook on Day 2 with fake masks, so on Day 3 it just runs.

---

## 7. Timeline

| Day | Ibad (ML) | Arsalan (DL) | Hand-over |
|---|---|---|---|
| **Sat 28 Nov** | ✅ Setup (section 2) · ✅ study areas locked + reviewed | Setup · `tiles.py` · test on 1 tile · `metrics.py` + notebook 08 skeleton on fake masks | ✅ Ibad → config with areas + label asset |
| **Sun 29 Nov** | Notebook 01 · 02 done (**CSV by evening**) · start 04 EDA · paper: Intro + Related Work | 03: pilot, then Shigar + Chitral tiles (**by evening**), then Hunza + east Gilgit · `dataset.py` · first U-Net run | Arsalan → test tiles |
| **Mon 30 Nov** | 05: tune XGB, LGBM, SVM, ablation, SHAP · 06: predict tiles (**by evening**) · paper: Data, ML Methods | 07: tune + CV + final U-Net, predict (**by evening**) · 03: change-year tiles · paper: DL Method | Both → predictions; Arsalan → comparison numbers |
| **Tue 1 Dec** | 09: lake change + watch list · paper: ML Results, Change Results · README links | 08: final tables, size bins, McNemar, figures · paper: Comparison, Failure Analysis | **Evening together:** Abstract, Discussion, Conclusion, references, slides, proofread, **submit** |
| Wed 2 Dec | buffer | buffer | |

---

## 8. If time runs short, cut in this order
1. West Gilgit middle test (tiles and predictions).
2. U-Net ablation (already optional).
3. Bootstrap confidence intervals.
4. SVM tuning down to 10 trials.
5. Change study for Hunza only.

**Never cut:** 4 tuned ML models, the U-Net on both exams, the shared scoring table with the transfer gap and the density-independent scores, EDA + preprocessing.

---

## 9. Known risks
| Risk | What we do |
|---|---|
| Sentinel-2 surface reflectance thin before 2019 | Day 1 image count decides 2016 vs 2019 (5.1) |
| Clouds and snow | Aug–Oct median, s2cloudless mask |
| Shadows look like water | Slope, hillshade, radar; shadow pixels sampled on purpose |
| GEE downloads slow or failing | Start early, 8 threads, retry; smaller polygons |
| Colab GPU disconnects | Save a checkpoint every epoch to Drive |
| U-Net overfits (few lakes) | Pretrained encoder, augmentation, early stopping |
| Same idea gets published | Re-check literature on Day 4 (RESEARCH_LOG method) |

---

## 10. Course requirements checklist

| Requirement | Where | Owner |
|---|---|---|
| Problem definition | Paper introduction | Ibad |
| Real dataset + link | HKH-PK-2020 (Zenodo) + Sentinel/DEM in GEE; README | Ibad |
| Missing values | Notebook 04 (imputer + indicator), tiles NaN → 0 | Ibad / Arsalan |
| Scaling | Notebook 04 (`StandardScaler`), tile normalisation | Ibad / Arsalan |
| Feature engineering | `features.py`: NDWI, MNDWI, NDVI, slope, hillshade, radar dB | Ibad |
| EDA | Notebook 04 | Ibad |
| ≥ 4 ML models | RF, XGBoost, LightGBM, SVM (+ 2 baselines) | Ibad |
| Deep learning | U-Net | Arsalan |
| Hyperparameter tuning | Notebooks 05 (Optuna) and 07 (grid) | both |
| Proper metrics | F1, IoU, precision, recall, transfer gap, lake-level detection | Arsalan |
| Comparative analysis | Notebook 08, Results section | Arsalan |
| Research paper, IEEE citations | `paper/` | both |
| Code + dataset link + slides | this repo, README, `slides/` | both |
| Bonus: GEE + ML, climate/water/remote sensing, novelty | Whole project; novelty = cross-range transfer test | both |

**Still to ask the instructor:** exact deadline time, paper template and page limit, presentation length, how to submit.
