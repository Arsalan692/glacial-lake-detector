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

   Lakes are **much flatter** (8° vs 34°) and **darker on radar** (about 3 dB lower), as expected. The water index differs only a little. Snow and ice also score high on that index, which pulls the "not lake" average up, and many lakes here are murky or partly frozen. This is exactly why we give the models radar and slope as well, and not only colour.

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

- Every area got exactly the planned mix, except east Gilgit, which has only 134 deep-shadow pixels inside its glacier zone (we asked for 750). It is the smallest area, so that is a real shortage, not an error.
- Half of each area is lake (east Gilgit 56 %), as planned.
- **Missing values are tiny:** only 0.06 % of rows lack the optical clues (pixels cloudy all season); radar and height are never missing.
- **The folds are uneven:** the training pixels per fold are 2,077 / 3,114 / 8,310 / 3,834 / 2,049. Lakes cluster in a few 20 km blocks, so one fold got 43 % of the pixels. This should be balanced before tuning the models (notebook 05).

**Two lessons learned:**
1. **Earth Engine quota.** Sampling computed all 14 clues for every 10 m pixel of all five basins (about 46,000 km², each pixel combining 100+ photos). That used up the free tier's monthly computing (150 hours), so Ibad's project is in "restricted mode" until it resets on 1 Dec. The next steps (EDA, models) do not need Earth Engine. Before Arsalan exports tiles, the processing must be made much cheaper (fewer photos per picture, compute only in the glacier zone).
2. **Scattered files.** The five exports started together and Earth Engine created four folders all called `gee_exports`, scattering the files. We moved them into `glacial-lake-data/csv` by hand and fixed the notebook: each area now exports to its own folder (`gee_exports_<area>`).

**Say it in the presentation:** "We sampled about 33,000 pixels: half lakes, half look-alikes such as shadows, snow and rivers, so the models learn the hard cases, not just the easy ones."
