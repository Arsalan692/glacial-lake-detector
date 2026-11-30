# Glacial Lake Detector

**Do glacial-lake classifiers trained in the Karakoram still work in the Hindu Kush?**

Northern Pakistan has about 8,800 mapped glacial lakes. Some can burst and flood the valleys below (glacial lake outburst floods, GLOFs), yet they are still mapped largely by hand. We train six machine-learning models and a U-Net on satellite data from one mountain region, then test them in valleys and mountain ranges they never saw.

> **Status (30 Nov 2026):** data, training and cut-off selection are done, and the models are predicting the test areas. Test scores will be added once notebook 08 has run.

![Map of the study basins and the labelled lakes](docs/journal/img/basins_overview.jpg)

*Red: Hunza. Orange: Gilgit (later split into east Gilgit for training and west Gilgit for testing). Green: Shigar. Purple: Chitral. Blue: labelled lakes.*

## How it works

```mermaid
flowchart LR
    A["Google Earth Engine<br/>Sentinel-1, Sentinel-2, DEM<br/>14 features at 10 m"] --> B["Pixel table<br/>32,384 pixels"]
    A --> C["5,391 image tiles<br/>256 x 256 px"]
    B --> D["6 ML models"]
    C --> E["U-Net"]
    D --> F["Predictions on the<br/>same test tiles"]
    E --> F
    F --> G["One shared scorer<br/>for all 7 models"]
    G --> H["Transfer gap:<br/>Shigar vs Chitral"]
```

## Study areas

Each area is a union of HydroSHEDS river basins (IDs in [`src/config.py`](src/config.py)). Training and scoring use only land within 2 km of a mapped glacier.

| Area | Mountain range | Role | Area (km²) | Labelled lakes | Tiles |
|---|---|---|---:|---:|---:|
| Hunza | Karakoram | training | 13,748 | 1,717 | 1,899 |
| East Gilgit | western margin of the Karakoram | training | 5,377 | 401 | 546 |
| **Shigar** | Karakoram | **Exam A:** same range, unseen valley | 6,521 | 1,711 | 885 |
| **Chitral** | Hindu Kush | **Exam B:** new range | 13,066 | 526 | 1,271 |
| West Gilgit | Hindu Raj | middle test: new range, next to the training area | 6,809 | 479 | 790 |

Areas and lake counts are for whole basins, not only the 2 km zone. In the test areas, a 5,120 m strip next to the training areas is already removed.

## Data

| Data | Source | Used for |
|---|---|---|
| **Lake labels** | HKH-PK-2020: A. Basit and M. A. Siddique, Zenodo, 2025, [10.5281/zenodo.15476013](https://doi.org/10.5281/zenodo.15476013) (CC BY 4.0), 8,808 lakes | training and scoring |
| Sentinel-2 | `COPERNICUS/S2_SR_HARMONIZED`, cloud-masked median, August to October | 6 bands, NDWI, MNDWI, NDVI |
| Sentinel-1 | `COPERNICUS/S1_GRD` | radar VV and VH |
| Elevation | `COPERNICUS/DEM/GLO30` | elevation, slope, hillshade |
| Glaciers | `GLIMS/current` | the 2 km zone |
| Surface water | `JRC/GSW1_4/GlobalSurfaceWater` | finding river pixels (hard negatives) |

Labels, tiles, models and predictions are **not** in this repository. They are on a shared Google Drive and can be rebuilt from the public sources above.

## Models

| Model | Type | Input |
|---|---|---|
| Logistic regression, Otsu threshold on MNDWI | simple baselines | pixel |
| Random Forest, XGBoost, LightGBM, SVM (approximated RBF kernel) | tuned ML models | pixel |
| U-Net (ResNet-18 encoder) | deep learning | 256 × 256 tile |

## What keeps the test honest

- **Whole valleys are held out.** Shigar, Chitral and west Gilgit are not used for training or for choosing any setting.
- **Spatial cross-validation.** Folds are made of 20.48 km blocks, never random pixels, and are balanced by number of lakes.
- **Cut-offs come from training land only:** out-of-fold predictions on one fixed sample of 600 training tiles, the same for all 7 models.
- **Same pixels for everyone.** One scorer ([`src/evaluate.py`](src/evaluate.py)) is used for every model. A model with missing predictions is left out, not half-scored.
- **More than F1.** Lakes cover only 0.03 to 0.30 % of the scored land, so we also report recall, lakes found by size, and false alarms per km².
- **Wrong labels are reported openly.** Eight outlines in the test areas show no water and are ignored ([list and reasons](src/label_exclusions.json)). This was decided before any test score on tiles was seen, and scores are given with and without them.
- **Uncertainty is shown:** bootstrap intervals over blocks, and a McNemar test on lakes.

## Results so far (training land only)

Best F1 of each model on the 600 training tiles, predicted by models that never saw those tiles. The cut-off is chosen on the same tiles, so these values are a little optimistic. **They are not test results.**

| Model | U-Net | Logistic reg. | SVM | LightGBM | Random Forest | XGBoost | Otsu |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1 | 0.880 | 0.817 | 0.800 | 0.779 | 0.752 | 0.576 | 0.037 |
| Cut-off | 0.770 | 0.990 | 0.940 | 0.9998 | 0.955 | 0.9965 | 1.000* |

\* Otsu's cut-off is at the end of the search range. Snow has an even higher MNDWI than lakes, so one threshold cannot separate them on whole tiles.

The tuning and cross-validation results of the ML models are in [`results/ml_results_summary.txt`](results/ml_results_summary.txt). They use a pixel table that is half lake and half not lake, so they rank the ML models but cannot be compared with scores on whole tiles.

## Notebooks

| # | Notebook | What it does | Owner | Status |
|---|---|---|---|---|
| 01 | [Setup check](notebooks/01_setup_check.ipynb) | areas, lake counts, image counts | Ibad | ✅ |
| 02 | [Pixel sampling](notebooks/02_pixel_sampling.ipynb) | balanced pixel table | Ibad | ✅ |
| 03 | [Tile export](notebooks/03_tile_export.ipynb) | 5,391 tiles of 2020 | Arsalan | ✅ |
| 03b | [Change tiles](notebooks/03b_change_tiles.ipynb) | the same tiles for 2019 and 2025 | Arsalan | ✅ |
| 04 | [EDA and preprocessing](notebooks/04_eda_preprocessing.ipynb) | missing values, distributions, scaling | Ibad | ✅ |
| 05 | [ML models](notebooks/05_ml_models.ipynb) | tuning, cross-validation, ablation, SHAP | Ibad | ✅ |
| 06 | [ML predictions](notebooks/06_ml_predict_tiles.ipynb) | cut-offs and test-tile maps of 6 models | Ibad | 🟡 running |
| 07 | [U-Net](notebooks/07_unet.ipynb) | tuning, cross-validation, training, prediction | Arsalan | ✅ |
| 08 | [Evaluation](notebooks/08_evaluate_compare.ipynb) | scores all models, transfer gap, figures | Arsalan | 🟡 waits for 06 |
| 09 | Lake change 2019 to 2025 | lake growth | Ibad | ⬜ planned |

## Run it

1. **Accounts:** a Google account (Colab and Drive) and your own Earth Engine project.
2. **Data folder:** a folder, or a shortcut to the shared one, named `glacial-lake-data` in *My Drive*. For another place, set the environment variable `DRIVE_ROOT`.
3. **Labels:** upload HKH-PK-2020 as an Earth Engine asset and set `LABELS_ASSET` in [`src/config.py`](src/config.py).
4. **Notebooks:** open them in Colab in order. Set `GEE_PROJECT` in 01, 02, 03 and 03b, the ones that use Earth Engine. Only 07 needs a GPU. The long ones (03, 03b, 06, 07) continue where they stopped if Colab disconnects.

**Tests** run on a laptop, on made-up data, without Earth Engine:

```bash
git clone https://github.com/Arsalan692/glacial-lake-detector.git
cd glacial-lake-detector
pip install numpy pandas scipy scikit-learn rasterio matplotlib torch segmentation-models-pytorch xgboost lightgbm joblib pytest
python -m pytest tests -q
```

## Repository

```
notebooks/            the steps, in order
src/
  config.py           areas, dates, features, paths
  features.py         Earth Engine image stack (14 features + label)
  tiles.py            tile grid, download, checks
  preprocess.py       cleaning for the ML models
  models.py           the six ML models
  predict_ml.py       ML cut-offs and predictions on whole tiles
  dataset.py          tiles for PyTorch
  unet.py             U-Net training, cut-off and prediction
  metrics.py          pixel and lake scores
  evaluate.py         scores all models the same way
  block_folds.csv     the cross-validation blocks
tests/                laptop tests
results/              small result tables
docs/                 plans, journal, literature log
```

## Read more

- [Project journal](docs/PROJECT_JOURNAL.md): what we did and why, in plain words
- [Implementation plan](IMPLEMENTATION_PLAN.md) and [deep-learning track plan](docs/DL_TRACK_PLAN.md)
- [Team brief (PDF)](docs/Glacial_Lake_Team_Brief.pdf) and [literature log](docs/RESEARCH_LOG.md)

## Team

Group 17, Data Science (BCS-7A), FAST-NUCES. Instructor: Dr. Rabia Tabassum.

| Member | Part |
|---|---|
| Muhammad Yousuf | group leader |
| Ibad Ur Rehman | machine-learning track: pixel table, EDA, six ML models |
| Arsalan Ahmed | deep-learning track: tiles, U-Net, shared scoring |

The lake labels belong to their authors (CC BY 4.0). Please cite them if you reuse this work.
