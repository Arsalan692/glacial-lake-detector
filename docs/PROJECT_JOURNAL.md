# Project Journal

A running diary of the project in plain English: **what** we did, **how**, and **why**.
Newest entries go at the bottom. Each entry ends with a one-line **"Say it in the presentation"** version.

Use it to:
- understand each step while we work,
- prepare the slides and the talk,
- answer "why did you do it this way?" questions.

---

## Words you will hear a lot

| Word | Meaning |
|---|---|
| **Glacial lake** | A lake made by melting glacier ice, often held back by loose rock and ice. |
| **GLOF** | Glacial Lake Outburst Flood: the lake's wall breaks and the whole lake floods the valley (e.g. Shishper 2022, Hassanabad bridge). |
| **Pixel** | One square of a satellite image. Ours are 10 m × 10 m of ground. |
| **Feature / clue** | A number per pixel that a model learns from (a colour band, a water index, slope, radar). |
| **Label / answer key** | The 8,808 hand-drawn lake outlines (HKH-PK-2020) that tell the model the right answer. |
| **Google Earth Engine (GEE)** | Google's free online platform with decades of satellite images and the computers to process them. |
| **Sentinel-2 / Sentinel-1** | European satellites: Sentinel-2 takes colour + infrared photos, Sentinel-1 is radar (sees through clouds). |
| **DEM** | Digital Elevation Model: a map of ground height. Gives height, slope and shadows. |
| **Training area** | Where the models learn (Hunza + east Gilgit). |
| **Test area / exam** | Where we check the models on land they have never seen (Shigar, Chitral, west Gilgit). |
| **Transfer gap** | How much a model's score drops from the "same range" exam to the "new range" exam. Our main result. |
| **Leakage** | When information from the test area sneaks into training, making scores look better than they really are. We work hard to avoid it. |

---

## 24 Nov: choosing the topic

**What:** We picked "Do glacial-lake classifiers trained in the Karakoram still work in the Hindu Kush?"

**How:** We searched the research literature in five directions (urban heat, drought, water, glacial lakes, new AI satellite data) and logged everything in `docs/RESEARCH_LOG.md`. We then scored our three best ideas on novelty, data, feasibility and fit with the course bonus.

**Why:**
- 6 of the 16 groups in our class were already doing urban heat islands, so that topic would not be "unique".
- Glacial lakes matter for Pakistan (about 8,800 lakes, outburst floods like Shishper 2022), and no other group works on them.
- The **gap**: every machine-learning study of glacial lakes in Pakistan trains and tests inside one valley with a random split. Nobody has tested whether a model works in a *different* mountain range.
- A free, high-quality answer key appeared in 2025 (HKH-PK-2020, 8,808 lakes), which makes this test possible now.

**Say it in the presentation:** "Existing studies test their lake detectors in the same valley they trained on; we test them on a different mountain range, which is what a real early-warning tool would need."

---

## 28 Nov: the team plan (two people in parallel)

**What:** We wrote `IMPLEMENTATION_PLAN.md`: who does what, how, in which files, and on which day.

**How:** The work is split into two tracks that can run at the same time:
- **Ibad, machine-learning track:** builds the pixel table, does the EDA and preprocessing, and trains 4 classic models (Random Forest, XGBoost, LightGBM, SVM) plus 2 simple baselines.
- **Arsalan, deep-learning track:** cuts the images into 256 × 256 tiles, trains a U-Net, and builds the one notebook that scores every model.

We share one settings file (`src/config.py`) and one feature builder (`src/features.py`), so both tracks use exactly the same data.

**Why:**
- With only about 4 days, two people must work in parallel without waiting on each other.
- Sharing the same settings and data makes the comparison between classic ML and deep learning **fair**.
- The course requires at least 4 ML models; the U-Net is our extra.

**Say it in the presentation:** "Both model families see exactly the same data and are scored by the same code, so the comparison is fair."

---

## 28 Nov: setting up the tools

**What:**
- Each of us has our own Earth Engine project (Ibad: `glacial-lake-ibad`, Arsalan: `glacial-lake-detector`), registered as free non-commercial use.
- Arsalan uploaded the 8,808 lake outlines to Earth Engine and shared them with Ibad.
- We made a shared Google Drive folder `glacial-lake-data` (on Ibad's Gmail, 5 TB of space), shared as Editor with the team.

**How:** Through the Google Cloud and Earth Engine websites. We checked access by counting the lakes from Ibad's project (8,808, correct).

**Why:**
- Earth Engine holds all the satellite data we need for free; we only upload the answer key.
- The data files (pixel tables, tiles, models) are too big for GitHub, and the label licence asks us not to re-publish the labels. So **data lives on Drive, code lives on GitHub**.

**Say it in the presentation:** "All satellite data comes from Google Earth Engine; our code is on GitHub and our data on a shared Drive."

---

## 28 Nov: the 14 clues per pixel (`src/features.py`)

**What:** One function, `feature_stack()`, builds an image where every 10 m pixel has 14 clues, the answer (lake or not), and a few helper bands.

**How:**

| Clue | From | Why it helps |
|---|---|---|
| B2, B3, B4, B8, B11, B12 | Sentinel-2 | Colour and infrared light; water absorbs infrared, so it looks dark there. |
| NDWI, MNDWI | Sentinel-2 | Water indices: formulas that make water stand out. MNDWI also handles murky water. |
| NDVI | Sentinel-2 | Vegetation index; helps rule out green fields. |
| Elevation, slope | DEM | Lakes sit on flat ground; steep slopes are not lakes. |
| Hillshade | DEM + sun angle | Mountain shadows look like water in photos; this clue marks where shadows fall. |
| VV, VH | Sentinel-1 radar | Calm water is very dark on radar, even under clouds. |

Clouds are removed with Google's cloud-probability layer. For each pixel we then take the **median** over August–October 2020, which gives one clean picture. That is the same season as the hand-drawn labels.

**Why:**
- Each clue answers one question a human expert would ask: is it watery, is it flat, is it a shadow, is it dark on radar?
- **Missing values are kept on purpose:** a pixel that was cloudy on every date stays empty. The course asks us to handle missing values, so we do that openly in the EDA notebook instead of hiding it.

**Say it in the presentation:** "For every pixel we give the model 14 clues, the same ones an expert uses: how watery, how flat, how shadowed, and how dark on radar."

---

## 28 Nov: rules for honest testing

**What:** A set of rules so that our scores are honest.

**How:**
1. **Never random pixels.** We split the land into big square **blocks** (20 km) and keep whole blocks together, so neighbouring pixels do not end up on both sides of the train/test split.
2. **Test areas are never used for learning or tuning.** Nothing from Shigar, Chitral or west Gilgit is used to train, tune, scale the data or pick cut-offs.
3. **The cut-off is chosen honestly.** A model gives a probability, and we pick the cut-off ("above this = lake") on training-area tiles that the model did not learn from ("out-of-fold").
4. **Two versions of every score.** The labels only mark *glacial* lakes, so other water (like Attabad Lake or rivers) counts as "not lake". Every score is reported **strict** (all pixels) and **fair** (river water left out).

**Why:** A random split is like a student practising on last year's paper and then being tested on the same paper. The score looks great but means little. These rules make our numbers trustworthy.

**Say it in the presentation:** "We split by whole areas, never by random pixels, so the test really is on land the model has never seen."

---

## 28–29 Nov: choosing the study areas

**What:** Five areas, each made of whole river basins from **HydroSHEDS** (a world map of river catchments):

| Area | Role | Lakes |
|---|---|---|
| Hunza | **train** | 1,717 |
| East Gilgit (Ishkoman + lower Gilgit) | **train** | 401 |
| Shigar | **Exam A**: same range, valley never seen | 1,726 (1,711 scored) |
| Chitral | **Exam B**: different range (Hindu Kush) | 532 (526 scored) |
| West Gilgit (Yasin, Phander, Shandur) | **middle test**: next door, but a different range (Hindu Raj) | 546 (479 scored) |

That is **2,118 training lakes** in total.

**How:**
- In Earth Engine we found the basin outlines for each valley and counted the lakes in each (each lake once, by its centre point).
- The original plan said "train on Hunza + Gilgit". The map showed that the western part of the Gilgit basin (Yasin, Ghizer) is the **Hindu Raj** range and touches Chitral directly.
- So we split Gilgit along its valleys: the east side (Ishkoman, next to Hunza) is used for training, and the west side (next to Chitral) is used only as a test.
- Test areas lose a **5 km strip** next to the training areas (the "border gap").
- We only work within 2 km of a glacier (the "glacier zone"), with the same rule in every area.

**Why:**
- **Named basins** follow the real mountain ridges, and anyone can rebuild them exactly. Hand-drawn shapes could look like we picked them to get good results.
- Training on west Gilgit would have made the Chitral exam easier and made "trained in the Karakoram" untrue.
- West Gilgit is useful as a **middle test**: it is close to the training area like Shigar, but in a different range like Chitral. If its score looks like Shigar's, the drop is about distance; if it looks like Chitral's, it is about the mountain range.
- The border gap stops test pixels from sitting right next to training pixels.

**Say it in the presentation:** "We train on Hunza and eastern Gilgit, then test on Shigar (same range), Chitral (new range) and western Gilgit (in between), using whole river basins so the borders are natural and reproducible."

---

## 29 Nov: an independent review (senior-ds-guide agent)

**What:** Arsalan set up a "senior data scientist" reviewer (an AI review agent that Arsalan added to the repo). We asked it to check everything so far. Its verdict was **"Agree with changes"**, and we applied its fixes.

**How:** It read our plan and code, then listed must-fix problems. We checked each claim against the actual files before changing anything.

**Main fixes and why:**
1. **Scores that don't depend on how many lakes there are.** Chitral has about 6× fewer lakes per km² than Shigar. The F1 score drops when lakes are rare even if a model is just as good. So next to F1 we also report how many real lakes were found (by size) and false alarms per km².
2. **A bug in our "river" tag.** The 30 m river map drew a ring of "river" around every real lake. The "fair" score would then have hidden the models' mistakes at lake edges. Now only water more than 50 m from a labelled lake counts as river.
3. **Fit the free computers.** A plain SVM cannot predict millions of pixels on free Colab, so we use a fast approximation of the same idea (Nystroem + linear model). We also cut the U-Net from 12 to 7 training runs, and choose cut-offs on a fixed sample of 120 tiles per fold.
4. **Smaller fixes:** the date range now includes 31 October; the slope layer is smoother; glacier outlines are loaded only for our area; blocks are 20 km instead of 5 km.

**Say it in the presentation:** "We had our design reviewed independently; the main change was to report lake detection and false alarms per km², because F1 alone is unfair to areas with few lakes."

---

## 29 Nov: notebook 01, the setup check (run on 29 Nov)

**What:** `notebooks/01_setup_check.ipynb`, the first notebook. It runs in Google Colab.

**How (5 steps):**
1. Connect Google Drive, download the latest code from GitHub, and log in to Earth Engine.
2. Draw the 5 study areas on a map and recount the lakes per area.
3. Count the satellite images for August–October of 2016–2020 and 2025.
4. Look at the 2020 data with the lake outlines on top: false colour, water index, shadows, radar. Then a number check that lake pixels really are wetter, flatter and darker on radar than other pixels.
5. Save small result tables to Drive.

**Why:**
- If the areas, the labels or the images do not line up, every model afterwards would learn the wrong thing. It is cheaper to find that out in 20 minutes now.
- Step 3 decides the start year of the change study. Sentinel-2's cleaned images are thin over Pakistan before 2019, so we expect **2019 → 2025**. This check confirms it with real counts.

**Results** (tables saved in `results/`):

1. **Everything connects.** Earth Engine reads all **8,808** lakes from our project.

2. **The study areas are exactly as planned.** The Python code builds the same areas and lake counts we found by hand (`results/study_areas.csv`):

   | Area | Lakes | Lakes scored (after border gap) |
   |---|---|---|
   | Hunza (train) | 1,717 | 1,717 |
   | East Gilgit (train) | 401 | 401 |
   | Shigar (Exam A) | 1,726 | 1,711 |
   | Chitral (Exam B) | 532 | 526 |
   | West Gilgit (middle test) | 546 | 479 |

3. **Images per year** (usable Sentinel-2 photos for Aug–Oct, `results/image_counts_s2.csv`):

   | Area | 2016 | 2017 | 2018 | 2019 | 2020 | 2025 |
   |---|---|---|---|---|---|---|
   | Chitral | 17 | 31 | 25 | 186 | 179 | 240 |
   | East Gilgit | 8 | 3 | 8 | 51 | 57 | 72 |
   | West Gilgit | 10 | 12 | 14 | 122 | 120 | 152 |
   | Hunza | 11 | 14 | 19 | 149 | 138 | 196 |
   | Shigar | 8 | 12 | 11 | 115 | 104 | 150 |

   From 2019 there are about **10× more images** than before. 2016 and 2018 pass our minimum of 5 images, but only just (2017 fails in east Gilgit with 3). A thin year gives a patchy picture with leftover cloud and snow, so changes measured against 2025 could be partly caused by the data, not by real lake growth. **Decision: keep 2019 → 2025** as the change study.

4. **The answer key lines up with the images.** Zoomed in near Passu, the lake outlines sit on the dark water.

5. **Lakes look different from other land** (number check near Passu, `results/lake_vs_not_lake_check.csv`):

   | | Water index (MNDWI) | Radar VV | Slope |
   |---|---|---|---|
   | Not lake | −0.02 | −8.3 dB | 34° |
   | Lake | 0.06 | −11.2 dB | 8° |

   Lakes are **much flatter** (8° vs 34°) and **darker on radar** (about 3 dB lower), as expected. The water index differs only a little. Snow and ice also score high on that index, which pulls the "not lake" average up, and some lakes may be murky, frozen or only partly covered by a 10 m pixel (a guess at this point; checked on the full pixel table later, see "the water-index check"). This is exactly why we give the models radar and slope as well, and not only colour.

**Small fixes after the run:** lake outlines are now drawn in yellow (red was hard to see, because plants also show up red in the false-colour image), and the notebook's expectations for the water index were corrected.

**Say it in the presentation:** "Before training anything, we checked that the lake outlines line up with the satellite images, that enough images exist (which is why our change study starts in 2019), and that lakes really differ from other land: they are flat and dark on radar, while colour alone is less clear."

---

## 29 Nov: notebook 02, the pixel table (run on 29 Nov)

**What:** `notebooks/02_pixel_sampling.ipynb` makes `glacial-lake-data/csv/pixels_2020.csv`: about **33,000 sample pixels**, one row each. Every row holds the 14 clues, the answer (lake or not), the kind of pixel, its 20 km block, and its cross-validation fold.

**How:**
1. Earth Engine builds the 2020 feature image for each area, keeping only the glacier zone (and, for test areas, leaving out the border gap).
2. It picks pixels with a **stratified sample**: a fixed share of each kind. Half are lake pixels; the other half deliberately include the tricky look-alikes:

   | Kind | Share |
   |---|---|
   | Lake | 50 % |
   | Shadow | 12.5 % |
   | Ice / snow | 12.5 % |
   | River / other water | 5 % |
   | Other land | 20 % |

3. Pixels per area: Hunza 14,000, east Gilgit 6,000, Shigar 5,000, Chitral 5,000, west Gilgit 3,000.
4. Each area is saved by an **export**, a background job on Google's computers, and then the five files are joined.
5. Training pixels get a **fold** (0–4) from their 20 km block, so whole blocks stay together in cross-validation. Test pixels get fold −1 and are never used for training.

**Why:**
- The classic ML models learn from a table of numbers, not from images.
- **Not random:** lakes are a tiny share of the land. A random sample would be almost all "not lake", and a model could look accurate just by always saying "no lake".
- **Hard negatives** (shadows, snow, rivers) teach the models the cases that fool simple methods.
- **Missing values are kept** (cloudy pixels have empty cells), so the EDA can handle them openly, as the course asks.

**Result:** `glacial-lake-data/csv/pixels_2020.csv` with **32,384 pixels** (`results/pixel_table_counts.csv`):

| Area | Lake | Shadow | Ice/snow | River | Other | Total |
|---|---|---|---|---|---|---|
| Hunza | 7,000 | 1,750 | 1,750 | 700 | 2,800 | 14,000 |
| East Gilgit | 3,000 | **134** | 750 | 300 | 1,200 | 5,384 |
| Shigar | 2,500 | 625 | 625 | 250 | 1,000 | 5,000 |
| Chitral | 2,500 | 625 | 625 | 250 | 1,000 | 5,000 |
| West Gilgit | 1,500 | 375 | 375 | 150 | 600 | 3,000 |

- Every area got exactly the planned mix, except east Gilgit, which has only 134 deep-shadow pixels inside its glacier zone (we asked for 750). It is the smallest area, so this is likely a real shortage, not an error (the shadow rule uses one average sun angle, so it is approximate).
- Half of each area is lake (east Gilgit 56 %), as planned.
- **Missing values are tiny:** only 0.06 % of rows lack the optical clues (pixels cloudy all season); radar and height are never missing.
- **The folds are uneven:** the training pixels per fold are 2,077 / 3,114 / 8,310 / 3,834 / 2,049. Lakes cluster in a few 20 km blocks, so one fold got 43 % of the pixels. This should be balanced before tuning the models (notebook 05).

**Two lessons learned:**
1. **Earth Engine quota.** Sampling computed all 14 clues for every 10 m pixel of all five basins (about 46,000 km²; each area has 100+ photos in the season). The five exports used about **1,450 hours** of computing, almost **10 times** the free tier's monthly allowance of 150 hours, so Ibad's project is in "restricted mode" until it resets on 1 Dec. The next steps (EDA, models) do not need Earth Engine. Before Arsalan exports tiles, the processing must be made much cheaper (only clear photos, one radar direction, one big export per area cut into tiles locally, and a small cost test first). Masking to the glacier zone alone does not reduce the cost, because Earth Engine still computes the whole area underneath.
2. **Scattered files.** The five exports started together and Earth Engine created four folders all called `gee_exports`, scattering the files. We moved them into `glacial-lake-data/csv` by hand and fixed the notebook: each area now exports to its own folder (`gee_exports_<area>`).

**Say it in the presentation:** "We sampled about 33,000 pixels: half lakes, half look-alikes such as shadows, snow and rivers, so the models learn the hard cases, not just the easy ones."

---

## 29 Nov: balancing the cross-validation folds (done twice)

**Background:** to pick each model's best settings, we practise inside the training land: it is cut into 20 km squares ("blocks"), the blocks are put into 5 groups ("folds"), and each fold takes a turn as the practice test. Whole blocks always stay together, so the practice test is on land the model did not learn from.

**First try (pixel-based):** random grouping put 43 % of the training pixels in one fold, so we re-balanced the blocks on the number of **lake pixels**. That looked perfect (about 2,000 lake pixels per fold), but the independent review showed a flaw: a big lake has many pixels and a small lake few, so one block with big lakes made up **83 %** of one fold. That fold was really one valley.

**Second try (lake-based, final):**
1. In Colab we took the centre point of each of the 2,118 hand-drawn training lakes and worked out which 20 km block it is in.
2. We listed every block that touches the training land (69 blocks, also those without lakes).
3. Blocks were handed out largest first (by **number of lakes**), each to the fold with the fewest lakes so far. Blocks without lakes were spread so each fold has about the same number of blocks.
4. Saved in `src/block_folds.csv` (frozen) and used by `features.assign_folds()`; `pixels_2020.csv` on Drive was rewritten with these folds. `src/make_block_folds.py` rebuilds it from `results/training_block_lakes.json`.

| Fold | Lakes | Blocks | Biggest block's share | Training pixels |
|---|---|---|---|---|
| 0 | 523 | 14 | 100 % | 3,542 |
| 1 | 399 | 14 | 81 % | 3,480 |
| 2 | 398 | 14 | 68 % | 3,837 |
| 3 | 399 | 14 | 52 % | 4,518 |
| 4 | 399 | 13 | 32 % | 4,007 |

**An honest finding:** glacial lakes are strongly clustered. Just **4 blocks hold 62 %** of all training lakes (523, 322, 270 and 207 lakes; the biggest is around Batura/Passu). One block alone (523 lakes) is more than a fair share for a fold, so that fold is that block. We tested smaller 10 km blocks: the densest 10 km block still has 359 lakes, so smaller blocks do not fix it and would weaken the protection against "peeking".

**What we do about it:** no model is ever tuned on a single fold (the U-Net validates on two folds together), and cross-validation scores are reported per fold.

**Why:** every lake counts once, big or small, so no fold is just "a few big lakes". The folds are fair in the number of lakes, and we say openly where the data itself is clustered.

**Say it in the presentation:** "We kept whole 20 km blocks together and spread them so every fold has about 400 lakes. Lakes cluster strongly — four blocks hold 62 % of them — so we never tune on a single fold."

---

## 29 Nov: the water-index check

**Background:** the water index (MNDWI) is a number from −1 to +1 per pixel. Clear water usually scores above +0.2. Near Passu, lake pixels averaged only 0.06, which looked suspicious.

**How:** we looked at all 16,500 lake pixels in `pixels_2020.csv`, area by area (`results/water_index_check.csv`).

| Area | Median water index of lake pixels |
|---|---|
| Chitral | 0.63 |
| East Gilgit | 0.32 |
| West Gilgit | 0.20 |
| Hunza | 0.12 |
| Shigar | 0.11 |

| Kind of pixel | Water index | Near-infrared (B8) | Radar VV |
|---|---|---|---|
| Lake | 0.21 | 0.08 | −13.5 dB |
| Ice / snow | **0.81** | 0.51 | −9.1 dB |
| Shadow | 0.14 | 0.15 | **−14.3 dB** |
| Other land | −0.17 | 0.19 | −7.7 dB |

**What it means:**
- The labels are not broken: lake pixels are very dark in near-infrared (0.08), as water should be, in every area.
- Lakes look **different in different mountain ranges**: Chitral's lakes look like clear water (0.63), while Hunza's and Shigar's look much less watery (0.11–0.12). Likely reasons (not yet verified): many Karakoram lakes are small, murky ponds on debris-covered glaciers, and some freeze in October. This is itself a reason why a detector trained in the Karakoram may behave differently in the Hindu Kush — the question of our project.
- **No single clue is enough:** snow scores *higher* than lakes on the water index, and shadows are as dark as lakes on radar. Only the combination (water index + near-infrared + radar + slope) separates them — which is why the models get all 14 clues.
- About 30 % of lake pixels have a water index below 0. Possible causes: frozen or murky lakes, half-water edge pixels, tiny ponds. A check by month (August vs October) is planned together with the cheaper Earth Engine recipe.

**Say it in the presentation:** "Lakes don't look the same in every range — Chitral's lakes look like clear water, Hunza's much less — and no single clue separates lakes from snow and shadow, so the models use all 14."

---

## 29 Nov: second independent review and a scoring bug fix

**What:** before committing, we asked the AI reviewer to check everything again and to think independently.

**Main points and what we did:**
1. **Folds** were balanced on the wrong measure → redone by number of lakes (above).
2. **Earth Engine cost:** the pixel table used ~1,450 hours, ~10× the allowance; the tile plan as written would cost about 7× Arsalan's allowance → the recipe must be made cheaper before any tile export, with a small cost test first (to agree with Arsalan).
3. **Water index:** our earlier explanation was a guess → checked properly (above).
4. **A bug in the shared scorer** (`src/metrics.py`): when choosing each model's cut-off, empty pixels (no value) were dropped only in one case; in the other, they were counted as "100 % sure: lake". **Fixed** (empty pixels are now always dropped) and a test added; all 24 scorer tests pass.
5. **Journal corrections:** the cost figure, the "100+ photos" wording and two guesses written as facts were corrected.

**Say it in the presentation:** "We had our work reviewed twice by an independent reviewer and fixed what it found: fairer folds, an honest cost figure, and a bug in the scoring code."

---

## 29 Nov: decisions with Arsalan on tiles, and the folds (version 3)

**Arsalan's tile cost test:** 20 real Shigar tiles used 99 EECU-seconds (about 5 seconds of computing per tile), so all tiles ≈ 20–25 hours — well inside his free 150 hours. Making tiles only near glaciers is far cheaper than sampling pixels over whole valleys. **No recipe change and no paid tier needed**, and `pixels_2020.csv` stays valid.

**Decisions (29 Nov):**
1. **The glacier zone stays 2 km.** It covers 99 % of lakes in Hunza and Shigar, 89 % in Chitral, 80 % in west Gilgit and 59 % in east Gilgit. The paper states these numbers. (5 km would cover more, but would mean redoing the pixel table before Tuesday.)
2. **Score only inside the zone.** In every tile, pixels outside the zone keep their 14 clues (the U-Net sees the surroundings) but have no answer, so they are neither trained on nor graded — exactly like the pixel table.
3. **Export order:** training tiles first (needed for the U-Net and for choosing cut-offs), then Shigar and Chitral.

**The folds, version 3:** Arsalan pointed out that the folds were balanced on *all* lakes, but only lakes inside the zone count. We checked each of the 2,118 training lakes in Earth Engine: **1,933 (91 %) are inside the zone**; most of the rest are in a few east Gilgit blocks (one block has 129 lakes, only 18 in the zone). Counted that way, one fold had only 256 usable lakes (−34 %). We rebuilt the folds on **in-zone lakes**:

| Fold | In-zone lakes | Difference from average |
|---|---|---|
| 0 | 523 | +35 % |
| 1 | 352 | −9 % |
| 2 | 353 | −9 % |
| 3 | 353 | −9 % |
| 4 | 352 | −9 % |

Fold 0 is the single Batura/Passu block, which alone has more in-zone lakes than an average fold, and a block cannot be split. Folds 1–4 are within one lake of each other. The notebooks recompute the folds from `src/block_folds.csv` whenever they load the pixel table.

**Why:** the folds must be fair in what the models actually see. Balancing on lakes that are never trained on or graded would only look fair.

**Say it in the presentation:** "We only train and grade inside 2 km of glaciers, which covers 89–99 % of the lakes in our main areas, and we balanced our practice folds on exactly those lakes."

---

## 29 Nov: notebook 04, EDA and preprocessing (run on 29 Nov)

**What:** before training any model, we looked at the pixel table with charts (EDA = Exploratory Data Analysis) and built the cleaning recipe all models use (`src/preprocess.py`). Charts are in `glacial-lake-data/figures/04_*.png`, tables in `results/eda_*.csv`.

**How:** ten steps — overview, missing values, lake vs not-lake, the look-alikes, distribution shift by area, correlation, outliers, and the cleaning pipeline.

**Results:**

1. **Missing values are rare:** only the optical clues are ever missing — 0.36 % of Shigar's pixels and 0.02 % of Chitral's (cloudy all season); none in the training areas; radar and height never missing.

2. **Lakes look different in different areas** (typical value of lake pixels):

   | Area | Water index (MNDWI) | Radar VV | Slope | Height |
   |---|---|---|---|---|
   | Hunza (train) | 0.12 | −9.3 dB | 6.7° | 3,836 m |
   | East Gilgit (train) | 0.32 | −19.8 dB | 0.8° | 4,287 m |
   | Shigar (Exam A) | 0.11 | −10.5 dB | 7.7° | 4,083 m |
   | Chitral (Exam B) | **0.63** | −15.1 dB | 6.1° | 4,484 m |
   | West Gilgit (middle) | 0.20 | −18.8 dB | 1.7° | 4,421 m |

   - **Hunza and Shigar lakes look alike:** murky (low water index), not very dark on radar, on slightly sloping ground. These are probably many small ponds on debris-covered glaciers (likely, not verified).
   - **East and west Gilgit lakes look alike:** flat ground, very dark on radar — like classic lakes dammed in valleys.
   - **Chitral lakes look like clear water** and are the highest.

3. **How far each area's lakes are from the training lakes** (average over the 14 clues; 0 = same, 1 = one "training spread" apart): Hunza 0.31, **Shigar 0.31**, **Chitral 0.50**, west Gilgit 0.74, east Gilgit 0.77.
   - Shigar's lakes are as close to the training lakes as Hunza's own — so Exam A really is the "same kind of lakes" exam.
   - Chitral's lakes are clearly further away — the Hindu Kush exam is harder, as the project expects.
   - The training area itself mixes two very different kinds of lakes (Hunza-type and Gilgit-type), which should help the models generalise.

4. **Near-duplicate clues:** B11–B12 (0.99), B2–B3 (0.98), B3–B4 (0.97), VV–VH (0.94). Not an error, but in the SHAP charts a model may use one clue and ignore its "twin".

5. **The cleaning recipe** (one pipeline, learned from the training part only): cut extreme values at the 1st/99th percentile → fill missing values with the median plus a "was missing" column → put every clue on the same scale.

**Why it matters:** the EDA shows, before any model, that the test areas really differ from the training land in the way our research question assumes — and that lakes are not "one thing": murky glacier ponds and clear valley lakes look very different from space.

**Say it in the presentation:** "Before training, we checked the data: Shigar's lakes look like the training lakes, Chitral's look clearly different — much clearer water."

> **Correction (30 Nov):** one wrong label (a snowy slope marked as a lake, see the 30 Nov entry) was inside Chitral's numbers. Without it, Chitral's lakes are at 4,260 m (not 4,484 m), slope 4.3° (not 6.1°), radar −16.0 dB, water index 0.62; their difference from the training lakes is 0.54 and now comes mostly from the **clearer water**, not from height (height difference 0.48 instead of 0.90).

---

## 29 Nov: notebook 05, training and tuning the six ML models (run on 29 Nov)

**What:** we trained six models on the training pixels (Hunza + east Gilgit), tuned five of them, and took a first look at how they do in the test areas. All numbers are in `results/ml_results_summary.txt`; models are saved on Drive (`models/`).

**How:** Optuna tried 5–25 settings per model; each setting was scored with block cross-validation (train on 4 folds of whole 20 km blocks, test on the 5th). Then we checked the test areas' sampled pixels, removed clue groups one at a time, and used SHAP to see which clues each model relies on. Took about 35 minutes on free Colab (CPU).

**Results:**

1. **Ranking on the training land (F1, average of 5 folds):** SVM 0.902, XGBoost 0.898, logistic regression 0.897, LightGBM 0.894, Random Forest 0.886 — all within a few points of each other (fold-to-fold spread is ±0.04–0.06). The old manual method (Otsu water-index cut-off) only gets **0.444**. So learning from many clues beats a single water-index rule by a wide margin.

2. **First transfer test — share of lake pixels found (recall):**

   | Model | Shigar (Exam A) | West Gilgit (middle) | Chitral (Exam B) |
   |---|---|---|---|
   | XGBoost | 0.85 | 0.97 | 0.78 |
   | LightGBM | 0.84 | 0.97 | 0.78 |
   | Random Forest | 0.85 | 0.96 | 0.77 |
   | SVM | 0.83 | 0.96 | 0.77 |
   | Logistic regression | 0.87 | 0.95 | 0.77 |
   | Otsu | 0.38 | 0.46 | 0.71 |

   - Every ML model finds **fewer Chitral lakes than Shigar lakes: a drop of 6–10 points**. The Hindu Kush is harder, as expected, but the drop is moderate.
   - **West Gilgit is the easiest**, even though its lakes were "far" from the training lakes on average in the EDA. Its lakes are the flat, radar-dark kind that east Gilgit (training) also has. So what matters is whether the model has seen *that kind of lake*, not which mountain range it is in.

3. **What fools the models (share of each look-alike wrongly called lake):**
   - **Shadows: almost never** (0–0.5 %). Otsu: 22–47 %.
   - **Ice and snow: 1–13 %.** Otsu: 81–93 %.
   - **Rivers: the big problem — 17–64 %.** Rivers are water too, so this is expected; it is why we also report the "fair" score without rivers.

4. **Which clue groups help (ablation, tree models):**
   - Adding the terrain clues (height, slope, hillshade) to the optical clues helps most: Shigar recall rises from ~0.76 to ~0.85.
   - Adding radar adds only a little (+0.01 Chitral recall).
   - **Removing elevation makes the models better** (CV F1 0.89–0.90 → 0.91–0.92, Chitral recall +0.01). So elevation was slightly harmful: it lets the model learn "lakes are at this height here" instead of "this looks like water".

5. **SHAP (what the models rely on):** slope, the visible colours, the water indices and short-wave infrared matter most. Elevation is only ~6–7 % of the decision, and **not more** for Chitral lakes than for training lakes, so the shortcut is small — but removing it still helps.

**Why it matters:** this is the project's first answer: models trained in the Karakoram do still find most Hindu Kush lakes (~77 %), but fewer than in a new Karakoram valley (~85 %). The type of lake matters more than the mountain range. The final, honest numbers (with precision and lake sizes) come from the tiles in notebooks 06 and 08.

**Say it in the presentation:** (replaced on 30 Nov, see the next entry)

> **Correction (30 Nov):** the Chitral numbers above included one wrong label. Without it, the models find **93–94 %** of Chitral's lake pixels (Otsu 73 %), so Chitral is *easier* than Shigar, not harder. All training scores, the false alarms and the elevation finding are unchanged.

---

## 30 Nov: a wrong label in the answer key (Chitral polygon 564)

**What:** Arsalan's checks of the tiles found that one "lake" in our Chitral labels (HKH-PK-2020 polygon 564, about 0.6 km²) is really a **snow-covered mountainside**. We confirmed it on the pixel table and decided, together, to ignore it everywhere.

**How we checked** (details in `results/label_check_poly564.txt`):
- Exactly **445 of the 2,500 Chitral lake pixels (18 %)** lie inside this outline.
- A lake surface is level and lies on flat ground. This "lake" has a **median slope of 37°** (real Chitral lakes: 4°) and **about 500 m** between its lowest and highest pixel.
- Only **1 %** of its pixels look like water on NDWI (real Chitral lakes: 75 %), and it is very bright in green light — that is snow. (Snow also scores high on MNDWI, which is why the EDA did not catch it.)
- Our models had already called these pixels "not lake" (0–2 %): the answer key was wrong, not the models.

**What we changed:**
- `src/label_exclusions.json` holds the outline and the reason. Every part of the project reads this one file: the pixel table (`preprocess.load_pixels` drops the 445 pixels), the U-Net training (`dataset.py` ignores them) and the tile scores (`metrics.load_area` does not score them). So ML and U-Net are graded on exactly the same land.
- **Our rule:** a label is removed only if it breaks what any lake must be (level water on near-flat ground) — never because a model disagrees with it.
- Notebooks 04 and 05 were re-run (tuning was reused: it uses only the training areas, which did not change; the training scores came out identical).

**Results — share of lake pixels found:**

| Model | Shigar (Exam A) | Chitral before | **Chitral after** |
|---|---|---|---|
| XGBoost | 0.85 | 0.78 | **0.94** |
| LightGBM | 0.84 | 0.78 | **0.94** |
| Random Forest | 0.85 | 0.77 | **0.93** |
| SVM | 0.83 | 0.77 | **0.93** |
| Logistic regression | 0.87 | 0.77 | **0.93** |
| Otsu | 0.38 | 0.71 | 0.73 |

**Why it matters:** this flips our first answer. **Chitral is not harder — it is easier**: its lakes are clear water, which is easy to see, while Shigar's are murky glacier ponds. So *the type of lake matters more than the mountain range*. Whether the Hindu Kush is harder in other ways (false alarms, precision, small lakes) is now a question for the tiles (notebooks 06 and 08). A second, smaller possible bad patch in Hunza (about 86 pixels) has been sent to Arsalan to check.

**Extended the same day:** Arsalan then checked every labelled outline in the tiles on the image. He found more "lakes" with no water: 5 in Shigar, 1 more in Chitral, 1 in west Gilgit (and 7 in the training areas). We agreed — before looking at any tile score — to ignore the wrong ones in **all three test areas**, so Shigar and Chitral are treated alike, and to leave the training labels as they are (the models were trained on them; they are under 1 % of training lake pixels). Every tile score is reported with and without this. A steep slope alone is not proof: 7 steep outlines turned out to be real lakes.

**Say it in the presentation:** "We found a wrong label in a published dataset: a snowy slope marked as a lake. Checking the answer key changed a result: in Chitral the U-Net's F1 is 0.675 with the published labels and 0.746 with the corrected ones — it is first either way."

> **Important (30 Nov, after the final scoring):** the 93–94 % above is recall on the **balanced pixel table** (half lake, half not lake, cut-off 0.5). It is *not* the result of the final system. On whole tiles, with the final cut-offs, recall in Chitral is **0.53–0.80** (agreed labels, all models but Otsu), and the U-Net finds 41 % of Chitral's lakes. The final scores are in `HANDOVER.md` and `results/comparison.csv`.

---

## 30 Nov: the paper draft (IEEE, LaTeX) and a journal correction

**What:** all experiments were finished by 30 Nov evening (see `HANDOVER.md`). We dropped notebook 09 (lake change) as future work and wrote the first full draft of the paper in `paper/` (IEEE conference format, for Overleaf).

**How:** every table in the paper is made by `paper/make_tables.py` straight from `results/*.csv`, so no number is typed by hand. The references were checked against Crossref (the official DOI registry). `paper/check_tex.py` checks the LaTeX structure, citations and figure files.

**Correction:** earlier entries said the models find 93–94 % of Chitral's lake pixels. That was recall on the balanced pixel table, not the final result. On whole tiles with the final cut-offs, recall in Chitral is 0.53–0.80 and the U-Net finds 41 % of Chitral's lakes.

**Say it in the presentation:** "Every number in the paper comes from the result files by a script, and both label versions are reported."

---

## 30 Nov: language pass on the paper

**What:** we rewrote the wording of `paper/main.tex` so it reads more naturally. Only the language changed: every number, citation, table, figure and section is the same.

**How:** we went through the paper sentence by sentence and fixed stiff or formulaic phrasing (for example "it's not X, it's Y" contrasts and inflated words like "essential"), split very long sentences, and replaced dash ranges such as "0.886--0.902" with "between 0.886 and 0.902" or "0.886 to 0.902". A script compared the old and new file: the list of numbers, citations, references and labels is identical, and `paper/check_tex.py` still passes.

**Why:** a plainer text is easier for the reader and the examiner to follow, and it does not change any result.

---

## 30 Nov: the presentation slides

**What:** two versions of the PowerPoint deck for the talk, both kept so the team can choose: `slides/glacial_lakes_talk_v1.pptx` (15 slides, full-sentence titles) and `slides/glacial_lakes_talk_v2.pptx` (16 slides, short titles, an outline slide, less text on each slide; the details are in the speaker notes). PDF copies sit next to them. They are built by `slides/build_deck_v1.js` and `slides/build_deck_v2.js`, which read the numbers for every chart from `results/*.csv`. **The team chose version 1 for the presentation.**

**How:** before designing, we looked at what university guides (MIT, Harvard) recommend for research talks and at what makes slides look machine-made. Each slide title is one sentence that states the slide's message, with the evidence (a chart, a map or our own satellite tiles) below it. One typeface (Franklin Gothic), white content slides, dark title and closing slides, and colours taken from the lakes themselves (glacial turquoise, sediment ochre, slate). No decorative bars or labels. Every slide was rendered with PowerPoint and checked by eye; speaker notes are on every slide.

**Say it in the presentation:** "Every number on these slides is read from the same result files as the paper."

---

## 30 Nov: tidier appendix layout in the paper

**What:** the appendix pages of the paper (pages 8 and 9) now read in normal two columns. Each table sits right after the paragraph that discusses it, instead of all tables coming after all the text. The table with the published-label scores is now one column wide: the three test areas are stacked as row groups (Model, F1, Recall, Lakes found) instead of ten side-by-side columns. The example-tiles figure is one column wide, the same size as before.

**How:** the table layout was changed in `paper/make_tables.py`, which regenerated `paper/tables/results_original.tex`; no number changed. The paper still compiles to 10 pages with no errors. Page numbers are left off, as in the IEEE conference template.

**Why:** a table next to its text is easier to read, and a page that switches between full-width and two-column blocks looked messy.
