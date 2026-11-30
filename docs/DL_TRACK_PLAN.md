# DL Track Plan — Arsalan (with Claude)

The step-by-step plan for Arsalan's part of the team plan ([IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md), sections 3.7, 3.8, 6 and 7). It follows every shared rule in the team plan and does not change any of them.

**Our part in three lines**
1. Cut the Earth Engine feature image into 256 × 256 **tiles** for every study area (everyone's exam paper).
2. Train a **U-Net** on the training tiles (Hunza + east Gilgit) and predict the test areas (Shigar, Chitral, then west Gilgit).
3. Build the **shared scorer** that grades all 7 models the same way and makes the comparison tables and figures.

**Status legend:** ✅ done · 🟡 in progress · ⬜ not started · 🔒 waiting on someone else

---

## Status at a glance (last updated 30 Nov, evening)

| Phase | What | Who runs it | Status |
|---|---|---|---|
| 0 | Setup and access | Arsalan + Claude | ✅ done |
| 1 | Shared scorer `src/metrics.py` | Claude | ✅ done (notebook 08 written 30 Nov) |
| 2 | Tile code `src/tiles.py` | Claude | ✅ done (real tiles tested 29 Nov) |
| 3 | Pilot: 20 tiles per area | Arsalan (Colab) | ✅ done (30 Nov) |
| 4 | Full 2020 tile export | Arsalan (Colab) | ✅ 5,391 of 5,391 tiles (30 Nov); Ibad to confirm he can read them |
| 5 | U-Net code `src/dataset.py`, `src/unet.py` | Claude | ✅ done (30 Nov, laptop only; GPU first used in Phase 6) |
| 6 | U-Net experiments (7 runs) | Arsalan (Colab GPU) | ✅ done (30 Nov) |
| 7 | Change-year tiles (2019, 2025) | Arsalan (Colab) | ✅ 10,782 of 10,782 tiles (30 Nov) |
| 8 | Score every model, figures | Arsalan + Claude | ✅ done (30 Nov): all 7 models scored, results in `results/`, see `HANDOVER.md` |
| 9 | Paper sections and slides | Claude drafts, Arsalan edits | ⬜ |

**Order of work:** 0 → 1 → 2 → 3 → 4 (Ibad needs the test tiles) → 5 → 6 → 7 → 8 → 9. Phase 5 can be written while phase 4 downloads.

---

## Who does what

| Claude | Arsalan |
|---|---|
| Writes all code: `src/tiles.py`, `src/dataset.py`, `src/unet.py`, `src/metrics.py`, notebooks 03 / 07 / 08, unit tests | Runs the notebooks in Colab (GPU, Google Drive) and pastes back errors or outputs |
| Runs the unit tests on the laptop and fixes bugs | Looks at tiles and predictions with his own eyes (sanity checks) |
| Reads the outputs (tile checks, training curves, scores) and decides the next step with Arsalan | Coordinates with Ibad |
| Drafts our paper sections and slides | Reviews, edits and presents them |
| Prepares commits; pushes only when Arsalan says so | Says "push" |

Why Colab: tiles must land on the shared Google Drive for Ibad, and the U-Net needs a GPU (the laptop has none). The laptop is only for writing code and running tests.

---

## Phase 0 — Setup and access ✅ DONE

**Goal:** every account, dataset and folder we need exists and is shared.

- [x] Earth Engine project `glacial-lake-detector` registered (non-commercial, Community tier). In Colab: `os.environ["GEE_PROJECT"] = "glacial-lake-detector"`.
- [x] HKH-PK-2020 labels downloaded from Zenodo (checksum verified) and uploaded to Earth Engine as `projects/glacial-lake-detector/assets/hkh_pk_2020_lakes` (8,808 lakes); shared with Ibad as Writer.
- [x] Labels zip copied to Drive: `glacial-lake-data/labels/HKH-PK.zip`.
- [x] Drive: Ibad's `glacial-lake-data` folder shared with `akumafallen17@gmail.com` (Editor); shortcut added to My Drive, so `config.DRIVE_ROOT` works in Colab.
- [x] Repo cloned locally, folder skeleton pushed, `senior-ds-guide` reviewer agent pushed.
- [x] Laptop Python environment (`.venv`) for tests.
- [x] Study areas locked by Ibad (29 Nov): 5 HydroSHEDS areas, border gap, glacier zone (team plan 3.2).

**What we learned from the labels (for the paper):**
- No lake-type column → failure analysis is by **size** only.
- 68 % of lakes are < 5,400 m² and 35 % < 1,000 m² → expect low recall on small lakes.
- Lakes per area: Hunza 1,717 · east Gilgit 401 (training total 2,118) · Shigar 1,726 · Chitral 532 · west Gilgit 546. Chitral has about 6× fewer lakes per km² than Shigar.

---

## Phase 1 — Shared scorer `src/metrics.py` 🟡 IN PROGRESS

**Goal:** one function that scores any model's predictions in the same way, tested before real predictions exist.

- [x] Pixel scores (precision, recall, F1, IoU), summed over all tiles, no-data pixels ignored.
- [x] Every score twice: **strict** (all pixels) and **fair** (river / non-glacial water, `sample_type = 4`, left out).
- [x] **Density-independent scores** (reviewer must-fix): recall, detection rate by size, **false alarms per km²** of scored land.
- [x] Tiles put back on their grid (`mosaic`) so a lake cut by a tile edge is one lake.
- [x] Lake-level detection (found if ≥ 50 % of its pixels are predicted lake), by size bin.
- [x] False alarms by type (shadow, ice/snow, river).
- [x] `ThresholdSearch`: best-F1 cut-off from pooled out-of-fold probabilities (both tracks use it).
- [x] McNemar test on lakes found / not found; bootstrap confidence intervals over whole blocks (F1 and detection rate).
- [x] File helpers `load_area` + `score_tiles` (read tiles and predictions from Drive).
- [x] 23 unit tests pass (`.venv\Scripts\python -m pytest tests -q`).
- [x] Commit and push.
- [ ] `notebooks/08_evaluate_compare.ipynb` skeleton that runs on **fake** predictions (labels with noise), so it just works when the real ones arrive.

**Done when:** pushed, and notebook 08 produces a comparison table from fake predictions.

---

## Phase 2 — Tile code `src/tiles.py` ✅ DONE (29 Nov)

**Goal:** code that turns an area into 256 × 256 GeoTIFF tiles on Drive, exactly as the contract in team plan 3.7 says.

- [x] **Grid:** `region.coveringGrid(ee.Projection(CRS).atScale(2560))`. `col = floor(x_min / 2560)`, `row = floor(y_min / 2560)`, `tile_id = f"{area}_{col}_{row}"`.
- [x] **Which cells:** keep a cell only if its **centre** is inside `F.scoring_region(area)` (test areas lose a 5,120 m border gap) **and** it touches `F.glacier_zone(area)` (within 2 km of a GLIMS glacier). No lake labels in this rule.
- [x] **Exactly 256 × 256:** download with `crs_transform = [10, 0, x_min, 0, -10, y_max]` and `dimensions = "256x256"` (region + scale can give 255 or 257 pixels).
- [x] **Bands:** the 17 contract bands only (14 features, `label`, `sample_type`, `block_id`) as float.
- [x] **Robust downloads:** 8 threads, retries, skip tiles that already exist (a Colab disconnect just resumes), check shape and band count after each download; compress (DEFLATE).
- [x] **`index.csv`:** `tile_id, area, col, row, block_id, fold, n_valid, n_lake`. `block_id` from col/row (20,480 m blocks = 8 × 8 tiles) and checked against the `block_id` band. `fold` from `F.assign_folds` for training areas, −1 for test areas.
- [x] **`results/threshold_tiles.csv`:** 120 training tiles per fold, seed 42 (team plan 3.8).
- [x] **Change years:** same code with `with_labels=False` → 14 bands into `tiles/<year>/`.
- [x] Laptop tests (`tests/test_tiles.py`) for the grid maths, tile ids, block ids and the index; one real tile from Earth Engine on a tiny area.

**Result (29 Nov):** 3 real Shigar tiles downloaded and checked (`shigar_229_1551`: 17 bands, 256 × 256, on the grid, values sensible, lake outlines sit on the ponds). 16 laptop tests in `tests/test_tiles.py`.

**Speed / quota fix found on the way:** rebuilding the area outline (merge basins, 5 km buffer, cut the gap) and the glacier zone inside *every* tile request made one tile hang for 14+ minutes. `prepare_area()` now computes both **once per area** (outline as coordinates, zone as a small 100 m map, both cached on Drive in `tiles/areas/`). A tile then takes **~3 s**. Same definitions as `features.py`, so tiles still match Ibad's pixel table.

**Glacier-zone check (29 Nov, share of labelled lakes inside the zone):** 2 km zone: Hunza 99 %, Shigar 99 %, Chitral 89 %, west Gilgit 80 %, east Gilgit 59 %. A 5 km zone: Chitral 99 %, west Gilgit 98 %, east Gilgit 73 %. Attabad Lake (3.9 km², labelled as a lake) is outside the zone. Decision on the zone width is Ibad's (`config.ZONE_BUFFER_M`).

**Scoring only inside the zone:** `SCORE_ONLY_IN_ZONE = True` in `tiles.py` sets `label` and `sample_type` to empty outside the glacier zone, so models are scored (and the U-Net trained) on the same land as Ibad's pixel table; the 14 features stay, so the U-Net still sees the surroundings. To be confirmed with Ibad.

**Laptop setup:** Earth Engine login done (`arsalanshafiq692@gmail.com`); a certificate fix in `.venv` (Windows certificate store via `truststore`) because antivirus HTTPS scanning blocked Python.
**Done when (✅ met):** one real tile opens with 17 correct bands, exactly 256 × 256, in the right place on the map.

---

## Phase 3 — Pilot: 20 tiles per area ✅ DONE (30 Nov)

**Goal:** catch mistakes before the big download (agreed with Ibad, 28 Nov), and **measure the Earth Engine cost per tile** so we know whether the full export fits the free quota (Ibad's project used its whole monthly quota on the pixel table on 29 Nov).

- [x] `notebooks/03_tile_export.ipynb`: export **20 tiles per area**.
- [x] Check shape, band order and value ranges (reflectance 0–1, elevation ~2,500–7,000 m, VV about −10 to −25 dB) and the share of empty pixels.
- [x] Plot 3 tiles per area: false colour, MNDWI, hillshade, lake outlines on top. Lakes must sit on the outlines.
- [x] Count the kept cells per area and time one download → how long the full export will take.

**Done when:** the tiles look right by eye and we know the tile count and download time per area.

**Laptop test of notebook 03 (30 Nov, 4 tiles per area):** all 9 checks pass.
- **Tile counts:** Hunza 1,899 · east Gilgit 546 · Shigar 885 · Chitral 1,271 · west Gilgit 790 = **5,391**.
- **Match with `pixels_2020.csv`:** 2,922 spots, all 14 clues equal, grid not shifted, same zone; labels equal except 1 lake-edge pixel.
- **Speed:** about 2 s per tile, so about 3 hours for all 2020 tiles.
- [x] Run in Colab (30 Nov): all 9 checks pass, 3,226 spots compared with the pixel table, 14 clues equal in every area; estimate 54 minutes for all 5,391 tiles.
- [x] Pictures looked at: outlines sit on the water in Hunza, east Gilgit, Shigar and west Gilgit. Two label remarks: the wrong Chitral polygon (below), and the big lake in `hunza_163_1566`, where part of the water on its west side is not inside the outline.

**Corrections to Phase 2:**
- The zone was *not* exactly the same as the pixel table's: the 2 km circle was measured on 100 m pixels, which left 247 of 32,384 table pixels (0.76 %) outside. It is now measured on 10 m pixels from a glacier map: 0 outside.
- The slow part of a tile request was `glacier_zone()` at 10 m, not the area outline: with exact outlines a tile takes ~3 s, and adding the zone band makes it time out. That makes the zone a likely cause of notebook 02's cost too (not measured).
- The glacier map is fetched in pieces: Hunza took 475 s in one request, about 20 s in pieces.

**Wrong label found in Chitral — DECIDED 30 Nov: ignored everywhere** (outline in `src/label_exclusions.json`, used by `dataset.py`, `metrics.load_area` and `preprocess.load_pixels`; Ibad's check: exactly 445 table pixels inside, see `results/label_check_poly564.txt`): HKH-PK-2020 polygon index 564 (`Shape_Area` 596,582 m², 11 points, around x 209,700 / y 4,006,300, EPSG:32643) lies on a snow-covered mountainside: slope median 37°, 506 m between its lowest and highest pixel, NDWI > 0.2 on 1 % of its pixels. It is 11 % of the labelled lake area in Chitral's tiles and **445 of the 2,500 Chitral lake pixels (17.8 %) in `pixels_2020.csv`**, so the Chitral recalls of notebook 05 are affected. The tiles keep the original labels, so any decision can be applied later without downloading again.

---

## Phase 4 — Full 2020 tile export ✅ EXPORTED (30 Nov)

**Goal:** all 2020 tiles on Drive, test areas first.

- [x] Shigar → Chitral (**hand over to Ibad**: he predicts these).
- [x] Hunza → east Gilgit (training tiles).
- [x] West Gilgit (optional middle test; first thing to cut if time is short).
- [x] `tiles/2020/index.csv` and `results/threshold_tiles.csv` written.
- [ ] If a **training** area gives more than ~2,500 tiles, drop some tiles with no lakes (training areas only; test tiles are never filtered).

**Done when:** every kept cell has a valid tile on Drive and Ibad has confirmed he can read the Shigar and Chitral tiles.

**Checked (30 Nov):** `index.csv` has exactly the 5,391 planned tiles (none missing, none twice), blocks and folds right, all 600 cut-off tiles present.

| Area | Tiles | Tiles with a lake | Scored km² | Lake pixels | Lake share |
|---|---|---|---|---|---|
| Hunza | 1,899 | 161 | 10,983 | 31,476 | 0.03 % |
| east Gilgit | 546 | 111 | 2,713 | 81,009 | 0.30 % |
| Shigar | 885 | 158 | 5,234 | 38,735 | 0.07 % |
| Chitral | 1,271 | 126 | 6,537 | 32,682 | 0.05 % |
| west Gilgit | 790 | 165 | 3,698 | 105,200 | 0.28 % |

- Lakes are **0.03–0.30 %** of the scored land, not the ~5 % the brief and plan assume.
- Only **272 training tiles** contain a lake; east Gilgit holds 72 % of the training lake pixels, and one tile (`gilgit_east_150_1594`) holds 53 % of fold 1's.
- The wrong Chitral polygon is 18.3 % of Chitral's lake pixels.
- Earth Engine usage after the training tiles: 6.83 % of 150 h, all tests included.

---

## Phase 5 — U-Net code `src/dataset.py`, `src/unet.py` ✅ DONE (30 Nov)

**Goal:** a U-Net pipeline that is known to work before the real experiments. Can be written while phase 4 downloads.

- [x] **Dataset:** reads bands 1–14 as input and band 15 (`label`) as target; per-channel mean/std from **training tiles only** → `stats/norm_stats.json`; empty pixels → 0 after normalising; excluded from the loss.
- [x] **Imbalance:** sample tiles with lakes more often (about half of each batch).
- [x] **Augmentation (training only):** random flips and 90° rotations.
- [x] **Model:** `smp.Unet("resnet18", encoder_weights="imagenet", in_channels=14, classes=1)`.
- [x] **Training:** BCE + Dice loss, AdamW, early stopping on validation IoU (patience 5, max 40 epochs), checkpoint every epoch to Drive; tiles copied from Drive to the local `/content` disk first (much faster).
- [x] **Prediction:** writes `uint8` masks (1 lake, 0 not lake, 255 no data) on the tile's grid.
- [x] **Sanity check:** overfit 10 tiles. If it can't, there is a bug, not a tuning problem.

**Done when:** a batch loads with shape (B, 14, 256, 256) and the 10-tile overfit test reaches near-perfect IoU.

**Overfit test on 10 real training tiles (laptop CPU, no pretrained weights, goal IoU > 0.95):**
1. Whole tiles, constant learning rate, 15 min: best 0.886, last 0.685 (unsteady). Not passed.
2. Whole tiles, learning rate falling (cosine), 160 passes: 0.898, steady, still rising slowly. Not passed.
3. The same tiles cut to their 128 × 128 window with most lake (4x faster), cosine, 237 passes: **0.995**. 24 wrong pixels of 4,571, all at lake edges; moving the prediction by one pixel in any direction drops it to 0.75-0.79, so image and label are aligned. So runs 1 and 2 stopped too early; there is no sign of a bug.

**Changes from the plan above:** tiles are read once into a local cache (16-bit) instead of being copied; validation uses the best F1 over all cut-offs; CV groups are folds {1}, {0, 3}, {2, 4} (33 / 36 / 31 % of the training lake pixels). Excluding wrong labels (`src/label_exclusions.json`) is ON since 30 Nov: test-area outlines Shigar 4232 4246 4247 4248 5538, Chitral 564 701, west Gilgit 7075 (training labels unchanged). 63 tests pass.

**Not tested yet:** GPU / mixed precision and the pretrained encoder (both first used in Phase 6: do a one-epoch trial first).

---

## Phase 6 — U-Net experiments (7 runs) ✅ DONE (30 Nov)

**Goal:** a tuned U-Net and its predictions, chosen as honestly as the ML models (team plan 6.3).

- [x] **Tune (3 runs):** learning rate {1e-4, 3e-4, 1e-3}, batch size 16, validating on **two folds together** (e.g. folds 1 + 3), never a single fold — the balanced folds are clustered (team plan 3.4, 29 Nov). Pick the best by validation F1.
- [x] **Cross-validate (3 runs):** best setting on 3 folds (grouped from the 5 balanced block folds in `src/block_folds.csv`; report scores per fold; say so in the paper).
- [x] **Threshold:** the 3 CV models predict their held-out threshold-sample tiles; pooled; best-F1 cut-off with `metrics.ThresholdSearch` → `results/thresholds.csv`. Never chosen on test areas.
- [x] **Final model (1 run):** all training tiles, epochs = average best epoch from CV → `models/unet_best.pt`.
- [x] **Predict** Shigar and Chitral (then west Gilgit) → `predictions/unet/<area>/<tile_id>.tif`.
- [ ] Optional: U-Net ablation with 9 (optical) and 12 (optical + DEM) channels.

**Done when:** `unet_best.pt`, the threshold and the test-area predictions are on Drive.

**Decided before any real score was seen (30 Nov):**
- **Learning rate** falls along a cosine over 40 epochs in every run (the overfit test was unsteady with a constant rate).
- **Training uses the original labels** (`build_cache(..., exclusions=[])`), like the ML models. Wrong labels are handled in scoring only.
- The notebook checks that the 2,445 tiles' lake pixels equal `index.csv`, and does a short trial round before training.

**Label scan (30 Nov, proposal to Ibad, not applied yet):** 23 labels of at least 5,400 m² are steeper than 20° in our tiles. On the images 7 are real lakes (Hunza 3798, 3858, 3890, 3897, 3950, 3960; Shigar 4446), 15 show no water (Shigar 4232, 4246, 4247, 4248, 5538; Chitral 564, 701; west Gilgit 7075; Hunza 5733, 5734, 5735, 5737, 5950; east Gilgit 2043, 6887) and Chitral 557 is unsure. So slope alone is not a safe rule. Only Chitral 564 is excluded so far; correcting Chitral but not Shigar would be one-sided.

**Results (Colab T4, 30 Nov; validation on unseen training land, real land mix):**

| Learning rate | Val F1 (folds 1 + 3) | IoU | Best epoch |
|---|---|---|---|
| 1e-4 | 0.877 | 0.782 | 16 |
| **3e-4 (chosen)** | 0.898 | 0.814 | 11 |
| 1e-3 | 0.897 | 0.813 | 13 |

| Held-out folds | F1 | IoU | Best epoch |
|---|---|---|---|
| 1 | 0.919 | 0.850 | 10 |
| 0 + 3 | 0.808 | 0.678 | 10 |
| 2 + 4 | 0.722 | 0.565 | 17 |
| **mean ± sd** | **0.816 ± 0.099** | | |

- 3e-4 and 1e-3 are tied; 3e-4 kept because "highest validation F1" was fixed beforehand. Validation still jumps at times (3e-4: F1 0.19 at epoch 8), also with the cosine.
- These scores are each at their own best cut-off and best epoch, so a little optimistic. Fold 1 is easy: one lake is 53 % of its lake pixels.
- **Cut-off 0.77** (out-of-fold F1 0.880 on the 600-tile sample: 42,229 lake pixels of 33,207,373).
- **Final model:** 12 epochs on all training tiles, loss 1.455 to 0.327.
- **Safety check** (pass mark fixed before: F1 >= 0.850 on the 600 training tiles at the cut-off): F1 0.873, precision 0.933, recall 0.821. Passed. In-sample, so not a result to report.
- **Predictions:** Shigar 885, Chitral 1,271, west Gilgit 790, all made by this model with this cut-off. Not scored yet.

---

## Phase 7 — Change-year tiles (2019, 2025) ✅ DONE (30 Nov, 10,782 of 10,782 tiles, `notebooks/03b_change_tiles.ipynb`)

**Goal:** tiles for Ibad's lake-change maps.

- [x] Same tile code with `with_labels=False` (14 bands) for 2019 and 2025 → `tiles/2019/`, `tiles/2025/`.
- [ ] If the U-Net is the best model in Chitral, run it on these tiles for Ibad.

**Done when:** both years' tiles are on Drive and Ibad can read them.

---

## Phase 8 — Score every model, figures ✅ DONE (30 Nov)

**Goal:** the comparison that answers the research question.

- [x] Run notebook 08 for all 7 models × test areas → `results/comparison.csv`, `results/lake_detection.csv`.
- [x] Tables: strict and fair scores; recall, detection by size, false alarms per km² next to F1.
- [x] Transfer gap (Shigar − Chitral) for F1, detection rate and false alarms per km²; west Gilgit as a third bar if it exists.
- [x] McNemar: XGBoost (main) and LightGBM (second) vs U-Net; bootstrap confidence intervals over blocks.
- [x] Figures: comparison (F1, lakes found, false alarms), detection by lake size, false alarms by type, 6-tile gallery. The transfer gap is a table (`results/transfer_gap.csv`).

**Done when:** the results CSVs and figures are in `results/` and `figures/` and pushed.

**Built 30 Nov:** `src/evaluate.py`, `notebooks/08_evaluate_compare.ipynb`, tested on fake predictions only. **Fixed before any tile score was seen:**
- Two label versions are always reported: original and agreed (`label_exclusions.json`, 8 outlines in the test areas; Ibad agreed 30 Nov).
- **Cut-off search extended (30 Nov):** the search could not choose a cut-off above 0.995; XGBoost and LightGBM were stuck there (F1 0.56 and 0.50 on the 600 training tiles). It now also tries 80 finer cut-offs above 0.995. Cut-offs are chosen on training tiles only. Notebook 06 was changed to write everything of this second run under `_v2` names; the first run is not used.
- All models are scored on the same pixels (an empty prediction counts as "not lake"); incomplete models are left out, never scored partly.
- U-Net is compared with XGBoost (best tree model in notebook 05's cross-validation) and, added on 30 Nov after the cut-offs and before any test score, with LightGBM (best tree model on the 600 training tiles).
- Example tiles are picked by a fixed rule (most lake pixels, median lake pixels).

---

## Phase 9 — Paper sections and slides ⬜ NOT STARTED

- [ ] Our paper sections: DL Method, Evaluation Method, Model Comparison, Failure Analysis.
- [ ] Our slides: U-Net, comparison, failures.
- [ ] Together with Ibad: Abstract, Discussion, Conclusion, references, proofread, submit.

**Paper wording rules (team plan 3.2):** "trained on the Karakoram and its western margin"; "the score drops from Shigar to Chitral", not "models fail in the Hindu Kush"; "scored within the glacierised zone".

---

## Timeline

| Day | Phases | Hand-over |
|---|---|---|
| **Sat 28 Nov** | ✅ 0 · 🟡 1 | ✅ Ibad → areas, labels, Drive paths in config |
| **Sun 29 Nov** | finish 1 · 2 · 3 · 4 (test areas first) · start 5 | → Ibad: Shigar + Chitral tiles by evening |
| **Mon 30 Nov** | 5 · 6 · 7 | ← Ibad: ML predictions by evening |
| **Tue 1 Dec** | 8 · 9 · submit | Together: Abstract, Discussion, Conclusion |

---

## Rules agreed with Ibad (28–29 Nov)
1. ✅ **Non-glacial water** (e.g. Attabad Lake): hard negative for training; every score reported strict and fair. Only JRC water > 50 m from a labelled lake is tagged river.
2. ✅ **Thresholds** from out-of-fold predictions on a fixed sample of 120 training tiles per fold; never on test areas.
3. ✅ **Paths** built from `config.DRIVE_ROOT`; predictions live on Drive.
4. ✅ **Pilot** of 20 tiles per area before the full export (storage is not a constraint: 5 TB).
5. ✅ **Density-independent scores** (recall, detection by size, false alarms per km²) next to F1.

## Risks and what we do

| Risk | What we do |
|---|---|
| Downloads slow or failing | 8 threads, retries, resume; pilot measures speed first |
| Labels don't line up with the image | Pilot visual check before the full export |
| Colab disconnects during training | Checkpoint every epoch; resume from the last checkpoint |
| U-Net overfits (few lakes) | Pretrained encoder, augmentation, early stopping, lake-tile oversampling |
| U-Net doesn't learn at all | The overfit test finds bugs early; worst case report it honestly — the 4 ML models still meet the course rules |
| Time runs short | Cut in this order: west Gilgit, U-Net ablation, bootstrap intervals (team plan 8) |

## What Arsalan should be able to explain (presentation)
- What a tile is, and why the U-Net needs tiles while the tree models use single pixels.
- What a U-Net does: shrinks the image to understand context, then expands it back to draw a lake mask.
- Why we split by blocks, not random pixels, and why test areas have a border gap.
- Precision, recall, F1, IoU — why not accuracy (95 % of pixels are not lake), and why we also report false alarms per km² (Chitral has far fewer lakes).
- Transfer gap: what it means if the U-Net drops less (or more) than the tree models.
