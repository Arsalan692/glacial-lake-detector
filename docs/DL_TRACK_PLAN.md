# DL Track Plan — Arsalan (with Claude)

This is the detailed "how" for Arsalan's part of the team plan ([IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md), sections 6–7). It does not change any shared rule in the team plan; points we need to agree with Ibad are listed in section 6.

**Our part in three lines**
1. Cut the Earth Engine feature image into 256 × 256 **tiles** for all 4 areas (everyone's exam paper).
2. Train a **U-Net** on Hunza + Gilgit tiles and predict Shigar + Chitral.
3. Build the **shared scorer** that grades all 7 models the same way and produces the comparison tables and figures.

---

## 1. Who does what

| Claude | Arsalan |
|---|---|
| Writes all code: `src/tiles.py`, `src/dataset.py`, `src/unet.py`, `src/metrics.py`, notebooks 03 / 07 / 08, unit tests | Earth Engine access (done: project `glacial-lake-detector`) |
| Runs the unit tests locally and fixes bugs | Runs the notebooks in Colab (GPU, Google Drive) and pastes back errors or outputs |
| Reads your outputs (tile checks, training curves, scores) and decides the next step with you | Looks at tiles and predictions with your own eyes (sanity checks) |
| Drafts the paper sections and slides for our part | Reviews, edits and presents them; coordinates with Ibad |
| Prepares commits; pushes only when you say so | Says "push" (or pushes yourself) |

Why Colab: tiles must land on the shared Google Drive for Ibad, and the U-Net needs a GPU (this laptop has none). Local Python is only for tests.

---

## 2. Our files (from the team plan, section 4)

| File | What it does | Done when |
|---|---|---|
| `src/tiles.py` | Tile grid, keep cells near glaciers/lakes, download each tile as a 17-band GeoTIFF, build `index.csv` | One tile opens with 17 correct bands, exactly 256 × 256, in the right place on the map |
| `src/dataset.py` | PyTorch dataset: read tile → normalise → augment | A batch loads with shape (B, 14, 256, 256) |
| `src/unet.py` | Model, loss, training loop, early stopping, checkpointing, prediction → mask GeoTIFF | 10-tile overfit test reaches near-perfect IoU |
| `src/metrics.py` | Pixel scores, lake-level detection, size bins, false alarms by type, McNemar, bootstrap | Unit tests pass on a hand-made 2-lake example |
| `tests/test_metrics.py`, `tests/test_tiles.py` | Small tests that run on the laptop without GEE | `pytest` green |
| `notebooks/03_tile_export.ipynb` | Runs the tile export (2020 + change years) | Tiles + `index.csv` on Drive |
| `notebooks/07_unet.ipynb` | Tune, cross-validate, final model, predict | `unet_best.pt` + predictions on Drive |
| `notebooks/08_evaluate_compare.ipynb` | Scores every model, makes tables and figures | `results/comparison.csv` + figures |

---

## 3. Work packages, step by step

### WP1 — Access (Sat)
1. ✅ Earth Engine project `glacial-lake-detector` registered (non-commercial, Community tier). In code: `F.init("glacial-lake-detector")`.
2. ✅ HKH-PK-2020 labels uploaded as `projects/glacial-lake-detector/assets/hkh_pk_2020_lakes` (8,808 lakes, checksum-verified) and shared with Ibad (Writer).
   - No lake-type column → failure analysis is by **size** only.
   - 68 % of lakes < 5,400 m² and 35 % < 1,000 m² → expect low recall on small lakes.
   - ~1,050 lakes on the Chitral / Hindu Kush side.
3. ⏳ From Ibad: the 4 study-area polygons (shared with Arsalan) and the shared Drive folder `glacial-lake-data/`.
4. In Colab: clone the repo, `pip install earthengine-api`, run `F.init("glacial-lake-detector")` and `F.count_images("hunza", *F.season_dates(2020))`.

### WP2 — `src/tiles.py` (Sat, Claude)
- **Grid:** `region.coveringGrid(ee.Projection(CRS).atScale(2560))`. Cells line up with the projection's origin, so `col = floor(x_min / 2560)`, `row = floor(y_min / 2560)`, and `tile_id = f"{area}_{col}_{row}"`.
- **Keep only cells near ice or lakes:** a cell is kept if any GLIMS glacier or labelled lake lies within 2 km (server-side count per cell).
- **Exact 256 × 256 every time:** download with `crs_transform = [10, 0, x_min, 0, -10, y_max]` and `dimensions = "256x256"` instead of `region + scale` (region + scale can give 255 or 257 pixels at cell edges).
- **Bands:** the 17 contract bands only (14 features, `label`, `sample_type`, `block_id`), `.toFloat()`. The feature stack also has `x`, `y`; we drop them.
- **Robust downloads:** 8 threads, retries with back-off, **skip tiles that already exist** (so a Colab disconnect just resumes), verify shape + band count after each download.
- **Save space:** re-save each tile with DEFLATE compression (`predictor=3`) before writing to Drive.
- **`index.csv`:** `tile_id, area, col, row, block_id, fold, n_valid, n_lake`. `block_id` is computed from col/row **and** checked against the `block_id` band (catches any grid mismatch). `fold = assign_folds(block_id)` for Hunza + Gilgit, −1 for Shigar + Chitral.
- **Change years:** same function with `with_labels=False` → 14 bands, `tiles/<year>/`.

### WP3 — Pilot (Sat evening, Arsalan runs, Claude checks)
1. Export **20 tiles per area**.
2. Check: shape, band order, value ranges (reflectance 0–1, elevation 2,500–7,000 m, VV around −10 to −25 dB), share of empty pixels.
3. Plot 3 tiles: false colour, MNDWI, hillshade, label outline on top. Lakes should sit on the outlines.
4. **Storage estimate:** count all kept cells per area × MB per compressed tile. If the total is above what the Drive can hold, shrink the 2 km buffer or the area polygons **before** the full export.

### WP4 — Full export (Sun, Arsalan runs)
Order: **Shigar → Chitral → Hunza → Gilgit** (Ibad needs the test tiles Sunday evening). Notebook prints progress and failed tiles; rerunning only fetches what's missing. Monday: change-year tiles (old year and 2025).

### WP5 — `src/metrics.py` + notebook 08 skeleton (Sat → Sun, Claude)
- **Pixel scores per model × area:** sum TP, FP, FN over all tiles (ignore nodata 255), then precision, recall, F1, IoU.
- **Mosaic per area before counting lakes:** tiles are placed back on their col/row grid into one array per area, so a lake cut by a tile edge is still counted as one lake.
- **Lake-level detection:** true lakes = connected components of `label` (8-connected). Found if ≥ 50 % of its pixels are predicted lake. Detection rate per size bin (`config.LAKE_SIZE_BINS_M2`; 1 pixel = 100 m²).
- **False alarms by type:** share of shadow / ice_snow / river pixels called lake (from `sample_type`).
- **Transfer gap:** F1(Shigar) − F1(Chitral) per model.
- **McNemar:** best tree model vs U-Net on lake-level found / not found in Chitral.
- **Bootstrap CIs:** resample whole blocks, 1,000 times, for F1.
- **Test first on fake predictions** (labels with random noise and shifted edges) so on Monday it just runs on the real ones.

### WP6 — `src/dataset.py` + `src/unet.py` (Sun, Claude writes; Arsalan runs first training)
- **Normalisation:** per-channel mean/std from **training tiles only** → `stats/norm_stats.json`; empty pixels (NaN) → 0 after normalising.
- **Loss mask:** pixels with no data (outside the area, all features empty) are excluded from the loss.
- **Imbalance:** most tiles have no lake → sample tiles with lakes more often (about half of each batch).
- **Augmentation (training only):** random flips and 90° rotations.
- **Model:** `smp.Unet("resnet18", encoder_weights="imagenet", in_channels=14, classes=1)`.
- **Loss / optimiser:** BCE + Dice, AdamW; early stopping on validation IoU (patience 5, max 40 epochs).
- **Checkpoint every epoch to Drive** (Colab can disconnect).
- **Sanity check first:** overfit 10 tiles. If it can't, there is a bug, not a tuning problem.

### WP7 — U-Net experiments (Mon, Arsalan runs in Colab)
1. **Tune** on fold 0 as validation: learning rate {1e-4, 3e-4, 1e-3} × batch size {8, 16} = 6 runs.
2. **Cross-validate** the best setting on 5 block folds (3 if short on time — say so in the paper). Save out-of-fold predictions.
3. **Threshold:** pick the sigmoid cut-off with the best F1 on the out-of-fold predictions (never on Shigar/Chitral) → `results/thresholds.csv`.
4. **Final model** on all Hunza + Gilgit tiles, epochs = average best epoch from CV → `models/unet_best.pt`.
5. **Predict** Shigar + Chitral → `predictions/unet/<area>/<tile_id>.tif` (`uint8`: 1 lake, 0 not lake, 255 no data).
6. Optional: U-Net ablation with 9 (optical) and 12 (optical + DEM) channels.

### WP8 — Scoring, figures, paper (Tue)
- Run notebook 08 on all 7 models → `results/comparison.csv`, `results/lake_detection.csv`.
- Figures: comparison table, transfer-gap bar chart, detection by lake size, false alarms by type, 6-tile gallery (image | truth | U-Net | best tree model).
- Paper (our sections): DL Method, Evaluation Method, Model Comparison, Failure Analysis. Slides: U-Net, comparison, failures.

---

## 4. Timeline (matches the team plan)

| Day | Claude | Arsalan | Hand-over |
|---|---|---|---|
| **Sat 28 Nov** | `tiles.py`, `metrics.py` + tests, notebook 03, notebook 08 skeleton | WP1 access · run pilot (WP3) | ← Ibad: config filled (project, labels, areas) |
| **Sun 29 Nov** | `dataset.py`, `unet.py`, notebook 07; fix export issues | Full export (WP4) · first U-Net run · overfit test | → Ibad: Shigar + Chitral tiles by evening, then Hunza + Gilgit |
| **Mon 30 Nov** | Review training curves; draft DL Method + Evaluation Method | U-Net tune + CV + final + predict (WP7) · change-year tiles | ← Ibad: ML predictions by evening |
| **Tue 1 Dec** | Final scoring, figures, draft Comparison + Failure Analysis, slides | Run notebook 08 · review paper and slides · submit with Ibad | Together: Abstract, Discussion, Conclusion |

## 5. Dependencies
- **We wait on Ibad for:** `GEE_PROJECT`, `LABELS_ASSET`, `AREAS` in `config.py`; access to his project and assets; the shared Drive folder; ML predictions (Mon evening).
- **Ibad waits on us for:** test tiles (Sun evening), the scoring results (Mon evening / Tue), change-year tiles (Mon).

## 6. Points to agree with Ibad (before Sunday)
1. **Non-glacial water (e.g. Attabad Lake, in Hunza):** `features.py` marks it `river` with `label = 0`, so models are punished for finding real water. Proposal: keep it as a hard negative for training, but in scoring report F1 **with and without** river pixels.
2. **Thresholds for the ML models** are chosen on Hunza + Gilgit tiles the models were trained on, which makes them optimistic. Proposal: use out-of-fold predictions, as for the U-Net.
3. **Prediction folder:** `config.PRED_DIR = "outputs/predictions"` but the plan puts predictions on Drive. Proposal: add `DRIVE_ROOT` to `config.py` and build all data paths from it.
4. **Storage:** agree on the tile budget after the pilot (WP3, step 4).

## 7. Risks and what we do

| Risk | What we do |
|---|---|
| Downloads slow or failing | 8 threads, retries, resume; smaller polygons |
| Too many tiles for Drive | Compression; smaller buffer; for training areas only, drop some tiles without lakes |
| Colab disconnects during training | Checkpoint every epoch; resume from the last checkpoint |
| U-Net overfits (few lakes) | Pretrained encoder, augmentation, early stopping, lake-tile oversampling |
| U-Net doesn't learn at all | Overfit test finds bugs early; worst case report it honestly — the 4 ML models still meet the course rules |
| Labels don't line up with the image | Pilot visual check on Saturday, before the full export |

## 8. What Arsalan should be able to explain (presentation)
- What a tile is and why the U-Net needs tiles while the tree models use pixels.
- What a U-Net does: shrinks the image to understand context, then expands it back to draw a lake mask.
- Why we split by blocks, not random pixels.
- Precision, recall, F1, IoU — and why not accuracy (95 % of pixels are not lake).
- Transfer gap: what it means if the U-Net drops less (or more) than the tree models.
