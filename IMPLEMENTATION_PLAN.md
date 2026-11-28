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
4. Every model is trained on **Hunza + Gilgit** (Karakoram) and tested on the same two exams:
   - **Exam A, Shigar:** same mountain range, area never seen.
   - **Exam B, Chitral:** different mountain range (Hindu Kush).
   - **Transfer gap = F1 on Shigar − F1 on Chitral.** This is our headline result.
5. One shared scoring notebook scores every model on exactly the same Shigar and Chitral tiles.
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
                 lake change 2019/2016 -> 2025 (09, Ibad)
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
| 4 | Draw the 4 study areas in the GEE Code Editor (section 3.2) and save each as an asset. Share them. | Ibad |
| 5 | Fill `GEE_PROJECT`, `LABELS_ASSET` and `AREAS` in `src/config.py`; push. | Ibad |
| 6 | Colab: clone the repo, `pip install earthengine-api`, run `features.init()` and `features.count_images("hunza", *features.season_dates(2020))` to prove it works for both. | both |

After step 6 nobody waits on anybody until Day 2 evening.

---

## 3. Shared rules (contracts)

Change these only after telling the other person: they keep the comparison fair.

### 3.1 Settings: `src/config.py`
Areas, dates, 14 features (fixed order), 10 m pixels, projection `EPSG:32643`, tile size 256, block size 5,120 m, seed 42, model names, lake-size bins.

### 3.2 Study areas
| Area | Range | Role | How to draw |
|---|---|---|---|
| Hunza | Karakoram | train | Polygon around the Hunza valley's glaciated part |
| Gilgit | Karakoram | train | Gilgit/Bagrot/Naltar glaciated parts |
| Shigar | Karakoram | **Exam A** (never trained on) | Shigar valley glaciated part |
| Chitral | Hindu Kush | **Exam B** (never trained on) | Upper Chitral glaciated part |

Keep each polygon to the high, glaciated part (roughly above 2,500 m). Smaller areas mean faster exports. Check that the labelled lakes fall inside.

### 3.3 Features (same 14 for every model, this order)
`B2 B3 B4 B8 B11 B12 NDWI MNDWI NDVI | elevation slope hillshade | VV VH`
Ablation sets: `optical`, `optical+dem`, `optical+dem+radar`.
Dates: Aug 1 – Oct 31 2020 (labels are from Sep 2020).

### 3.4 Honest testing
- Train only on Hunza + Gilgit. **Never** use Shigar or Chitral for training, tuning, scaling or picking thresholds.
- Hyperparameter tuning uses **spatial-block cross-validation** inside Hunza + Gilgit: 5,120 m blocks (= 2×2 tiles), 5 folds, given by `features.assign_folds()`. Never random pixels.
- Final model of each type = best settings, retrained on all of Hunza + Gilgit.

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
- `fold`: 0–4 for Hunza + Gilgit, −1 for Shigar and Chitral.
- Empty cells are allowed (cloudy or no radar). They are handled in notebook 04, not deleted in GEE.

### 3.7 Tiles (Arsalan writes; used by both)
- GeoTIFF, 256×256 pixels, 10 m, `EPSG:32643`, **17 bands in this order:** 14 features, `label`, `sample_type`, `block_id`. Change-year tiles have only the 14 features.
- Name: `<area>_<col>_<row>.tif`, where col = floor(x / 2560), row = floor(y / 2560).
- `index.csv`: `tile_id, area, col, row, block_id, fold, n_valid, n_lake`.
- Which tiles: grid cells inside the area that lie within 2 km of a GLIMS glacier or a labelled lake. Test tiles are **never** filtered further, so the lake / not-lake mix stays realistic.

### 3.8 Predictions (both write; scoring notebook reads)
`predictions/<model>/<area>/<tile_id>.tif`: same grid as the tile, 1 band `uint8`, 1 = lake, 0 = not lake, 255 = no data.
Models: `logreg otsu rf xgb lgbm svm unet`.

**Decision threshold (important):** the ML models learn from a 50/50 pixel sample, but real tiles are ~95 % not-lake, so a 0.5 cut-off would call too many pixels "lake". Each model's threshold is therefore chosen on **out-of-fold predictions** for the Hunza + Gilgit tiles: for each of the 5 block folds, the model trained on the other 4 folds predicts the tiles of the held-out fold. All 5 sets are pooled, and the cut-off with the best F1 wins. This way the threshold is never picked on tiles the model learned from, and never on Shigar or Chitral. The U-Net does exactly the same with its cross-validation models. Record every threshold in `results/thresholds.csv`. *(Agreed with Arsalan, 28 Nov.)*

**Non-glacial water (agreed 28 Nov):** our labels only mark *glacial* lakes, so other water (e.g. Attabad Lake, rivers) is `label = 0` and tagged `sample_type = 4` (river). It stays a hard negative for training, but every score is reported **twice**: with all pixels (strict) and with `sample_type = 4` pixels left out (fair). The paper shows both.

---

## 4. Files

| File | Owner | Purpose | Done when |
|---|---|---|---|
| `src/config.py` | Ibad | Shared settings | Areas + assets filled, both can import |
| `src/features.py` | Ibad | GEE feature stack | ✅ written; first real run in notebook 01 |
| `src/tiles.py` | Arsalan | Tile grid, download one tile, write `index.csv` | One tile opens with 17 correct bands |
| `src/dataset.py` | Arsalan | PyTorch dataset: read tile, normalise, augment | A batch loads with shape (B,14,256,256) |
| `src/metrics.py` | Arsalan | Pixel and lake-level scores from masks | Tested on a hand-made 2-lake example |
| `src/ml_predict.py` | Ibad | Apply a saved sklearn model to a tile → mask | Mask matches tile grid |
| `notebooks/01_setup_check.ipynb` | Ibad | Areas, image counts per year, map of features vs labels | Decided: 2016 or 2019 as the old year |
| `notebooks/02_pixel_sampling.ipynb` | Ibad | Stratified sample → `pixels_2020.csv` | CSV on Drive, ~30,000 rows |
| `notebooks/03_tile_export.ipynb` | Arsalan | Export tiles 2020 (4 areas) and change years | Tiles + index on Drive |
| `notebooks/04_eda_preprocessing.ipynb` | Ibad | Missing values, outliers, scaling, plots | Figures saved to `figures/` |
| `notebooks/05_ml_models.ipynb` | Ibad | Tune 6 models, ablation, SHAP, final models | `models/*.pkl` + `results/ml_cv.csv` |
| `notebooks/06_ml_predict_tiles.ipynb` | Ibad | Predict Shigar + Chitral tiles for 6 models | Predictions on Drive |
| `notebooks/07_unet.ipynb` | Arsalan | Train, tune, predict U-Net | `unet_best.pt` + predictions |
| `notebooks/08_evaluate_compare.ipynb` | Arsalan | Score every model, gap, size bins, McNemar | `results/comparison.csv` + figures |
| `notebooks/09_lake_change.ipynb` | Ibad | Change numbers, maps, GLOF watch list | `results/lake_change.csv` + maps |
| `results/`, `figures/` | both | Small CSVs and PNGs (these **are** committed) | |
| `paper/`, `slides/` | both | Paper and slides | |

---

## 5. Ibad: ML track, step by step

### 5.1 Notebook 01: setup check (Day 1)
1. `features.init()`; for each area, `count_images(area, *season_dates(y))` for y = 2016…2020 and 2025 → small table.
2. **Decide the old year:** use 2016 only if Hunza has at least ~5 usable Sentinel-2 images *and* cloud-probability images for Aug–Oct 2016. Otherwise use 2019. Write the decision into `config.CHANGE_YEARS`.
3. Visual check with `geemap`: false-colour image, MNDWI, hillshade, and lake outlines on top. Check that lakes look like lakes and shadows look like shadows.

### 5.2 Notebook 02: pixel sampling (Day 1 evening → Day 2 midday)
```python
img = F.feature_stack(area, *F.season_dates(2020))
sample = img.stratifiedSample(
    numPoints=0, classBand="sample_type", region=F.get_region(area),
    scale=10, projection=config.CRS, seed=config.SEED,
    classValues=[1, 2, 3, 4, 0], classPoints=[...],   # per area, see below
    dropNulls=False, geometries=False, tileScale=4)
ee.batch.Export.table.toDrive(sample, ...).start()
```
- Pixels per area: Hunza 10,000 · Gilgit 10,000 · Shigar 5,000 · Chitral 5,000.
- Mix in each area: lake 50 % · shadow 12.5 % · ice/snow 12.5 % · river 5 % · other 20 %.
- Merge the 4 CSVs; add `fold` with `F.assign_folds(df.block_id)` for Hunza + Gilgit, −1 for the rest. Save `pixels_2020.csv`.
- If an export fails with "too many pixels", raise `tileScale` to 8 or 16.

### 5.3 Notebook 04: EDA + preprocessing (Day 2)
- **EDA:** class counts per area and type; histograms of every feature by lake/not lake; correlation heatmap; boxplots per area (how different Chitral looks from Hunza = "distribution shift"); a map of sample points.
- **Missing values:** % empty per feature and per area. Fix inside the model pipeline: `SimpleImputer(strategy="median", add_indicator=True)`.
- **Outliers:** clip each feature to its 1st–99th percentile, learned from training data only.
- **Scaling:** `StandardScaler` (needed by Logistic Regression and SVM; harmless for trees).
- All three steps go inside one sklearn `Pipeline`, so they are fitted only on training folds. This avoids leakage.

### 5.4 Notebook 05: models + tuning (Day 2 → Day 3)
- CV: `PredefinedSplit(test_fold=df.fold)` on Hunza + Gilgit rows. Score = mean F1 over the 5 block folds.
- Tuning: Optuna, 40 trials per model (20 for SVM).

| Model | Library | Search ranges |
|---|---|---|
| Logistic regression | sklearn | `C` 1e-3–100 (log) |
| Otsu threshold | skimage `threshold_otsu` on MNDWI of training pixels | no tuning (the threshold is "learned") |
| Random Forest | sklearn | `n_estimators` 100–500, `max_depth` 5–30, `min_samples_leaf` 1–20, `max_features` sqrt/log2/0.5 |
| XGBoost | xgboost | `learning_rate` 0.01–0.3 (log), `max_depth` 3–10, `n_estimators` 100–800, `subsample` 0.6–1, `colsample_bytree` 0.6–1, `min_child_weight` 1–10 |
| LightGBM | lightgbm | `learning_rate` 0.01–0.3 (log), `num_leaves` 15–255, `n_estimators` 100–800, `subsample` 0.6–1, `colsample_bytree` 0.6–1, `min_child_samples` 5–100 |
| SVM (RBF) | sklearn `SVC(probability=True)` | `C` 0.1–100 (log), `gamma` 1e-4–1 (log); train on a 6,000-row subsample (SVM is slow) |

- **Ablation:** for RF, XGB, LGBM and SVM, rerun CV with the best settings on `optical`, `optical+dem` and `optical+dem+radar` → `results/ml_ablation.csv`.
- **SHAP:** `shap.TreeExplainer` on XGB and LGBM (and RF on a 2,000-row sample) → bar chart + beeswarm in `figures/`.
- **Fold models:** in the last CV run with the best settings, save the 5 models (one per held-out fold) → `models/cv/<name>_fold<k>.pkl`. They are needed for the out-of-fold thresholds (5.5).
- **Final models:** retrain each with its best settings on all Hunza + Gilgit rows → `models/<name>.pkl` (`joblib`). Save CV scores → `results/ml_cv.csv`.
- **Day 3 midday hand-over:** tell Arsalan that the models and predictions are ready.

### 5.5 Notebook 06: predict test tiles (Day 3)
`src/ml_predict.py`: open the tile with `rasterio`, take bands 1–14, reshape to (65,536 × 14), `predict_proba`, apply the model's threshold (section 3.8), write the mask with the tile's profile (`uint8`, nodata 255 where all features are empty).
1. **Thresholds (out-of-fold, section 3.8):** keep the 5 fold models from the CV in notebook 05 (`models/cv/<model>_fold<k>.pkl`). Each fold model predicts the Hunza + Gilgit tiles of its held-out fold (`fold` column in `index.csv`). Pool the probabilities, pick the cut-off with the best F1 → `results/thresholds.csv`.
2. Then the **final** models predict Shigar + Chitral with those thresholds → `predictions/<model>/<area>/`.
3. Extra time: step 1 means 5 × predictions on the training tiles. Trees are fast; SVM is slow, so run it last, in a separate Colab session, or on a sample of training tiles.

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
2. Keep cells within 2 km of a GLIMS glacier or a labelled lake (`filterBounds` on buffered features).
3. Download each cell directly (faster than Export tasks for small images), 8 at a time with a thread pool:
   ```python
   # .toFloat(): a GeoTIFF download needs all bands in one data type
   url = stack.select(BANDS_17).toFloat().getDownloadURL(
       {"region": cell, "scale": 10, "crs": config.CRS, "format": "GEO_TIFF"})
   ```
   Then save to `tiles/2020/<area>/<tile_id>.tif`. Retry failed tiles. Check each file is 256 × 256.
4. Write `index.csv` (section 3.7): `fold` from `F.assign_folds(block_id)` for Hunza + Gilgit, −1 otherwise.
5. **Pilot first (agreed 28 Nov):** export 20 tiles per area, check them by eye, and measure the size of one compressed tile. Count all kept cells per area × tile size = **storage estimate**. Agree the tile budget with Ibad before the full export; if it is too big, shrink the 2 km buffer or the polygons first.
6. **Order:** Shigar + Chitral first (Ibad needs them Day 2 evening), then Hunza + Gilgit.
7. If an area gives more than ~2,500 tiles, shrink its polygon, or for **training areas only** drop some tiles with no lakes.
7. Day 3: same notebook with `with_labels=False` for the old year and 2025 (14 bands) → `tiles/<year>/`.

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
- Early stopping on validation IoU, patience 5, at most 40 epochs.
- **Tuning** (on fold 0 of Hunza + Gilgit as validation): learning rate {1e-4, 3e-4, 1e-3} × batch size {8, 16} = 6 runs. Pick the best by validation F1.
- **CV score** (to compare with the ML CV table): 5 folds with the best settings. If short on time, use 3 folds and say so in the paper.
- **Final model:** best settings on all Hunza + Gilgit tiles, epochs = average best epoch from CV → `models/unet_best.pt`.
- **Predict** Shigar + Chitral tiles → `predictions/unet/<area>/` (threshold on the sigmoid output, chosen on the validation fold, see section 3.8).
- **Optional if time:** U-Net ablation with 9 (optical) and 12 (optical+dem) input channels.
- Figure: 6 example tiles (image | truth | U-Net | best tree model), including right and wrong cases.

### 6.4 `src/metrics.py` + notebook 08: scoring everything (Day 2 skeleton → Day 4)
- **Pixel scores per model × area:** add up TP, FP, FN over all tiles, then precision, recall, F1, IoU. Ignore nodata pixels. Report each score twice: **strict** (all pixels) and **fair** (river / non-glacial water pixels, `sample_type = 4`, left out). See section 3.8.
- **Transfer gap:** F1(Shigar) − F1(Chitral) per model. Main table + bar chart.
- **Lake-level detection:** true lakes = connected components in `label`. A lake counts as found if ≥ 50 % of its pixels are predicted lake. Detection rate per size bin (`config.LAKE_SIZE_BINS_M2`: tiny < 5,400 m², small, medium, large).
- **False alarms by type:** share of `shadow`, `ice_snow` and `river` pixels wrongly called lake (from the `sample_type` band).
- **By lake type:** only if the label file has a type column.
- **McNemar:** best tree model vs U-Net on lake-level found / not found in Chitral (`statsmodels`). Pixel-level McNemar is meaningless with millions of pixels.
- **Confidence intervals:** bootstrap over tiles (1,000 resamples) for F1, if time.
- Build the notebook on Day 2 with fake masks, so on Day 3 it just runs.

---

## 7. Timeline

| Day | Ibad (ML) | Arsalan (DL) | Hand-over |
|---|---|---|---|
| **Sat 28 Nov** | Setup (section 2) · notebook 01 · start 02 | Setup · `tiles.py` · test on 1 tile · `metrics.py` + notebook 08 skeleton on fake masks | Ibad → config with areas + label asset |
| **Sun 29 Nov** | 02 done (**CSV by midday**) · 04 EDA + preprocessing · 05 baselines + RF · paper: Intro + Related Work | 03: Shigar + Chitral tiles (**by evening**), then Hunza + Gilgit · `dataset.py` · first U-Net run | Arsalan → test tiles |
| **Mon 30 Nov** | 05: tune XGB, LGBM, SVM, ablation, SHAP · 06: predict tiles (**by evening**) · paper: Data, ML Methods | 07: tune + CV + final U-Net, predict (**by evening**) · 03: change-year tiles · paper: DL Method | Both → predictions; Arsalan → comparison numbers |
| **Tue 1 Dec** | 09: lake change + watch list · paper: ML Results, Change Results · README links | 08: final tables, size bins, McNemar, figures · paper: Comparison, Failure Analysis | **Evening together:** Abstract, Discussion, Conclusion, references, slides, proofread, **submit** |
| Wed 2 Dec | buffer | buffer | |

---

## 8. If time runs short, cut in this order
1. U-Net ablation (already optional).
2. Bootstrap confidence intervals.
3. U-Net CV down to 3 folds.
4. SVM tuning down to 10 trials.
5. Change study for Hunza only.

**Never cut:** 4 tuned ML models, the U-Net on both exams, the shared scoring table with the transfer gap, EDA + preprocessing.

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
