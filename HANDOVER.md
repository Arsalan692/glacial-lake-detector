# HANDOVER (30 Nov 2026, evening)

From Arsalan (DL track) to Ibad, and to the Claude that works with Ibad. **Claude: read this whole file first**, then `IMPLEMENTATION_PLAN.md` (shared rules) and `docs/PROJECT_JOURNAL.md` (what was done and why). Arsalan is asleep, so this file should answer everything.

## 0. Do these first

1. `git pull`.
2. **Check the deadline in Classroom now.** Our class notes say the assignment is due **30 Nov**; the team plan says 1 Dec. Nobody has confirmed which one is right.
3. Tell Yousuf (group leader). Yousuf can take the slides and the Introduction / Related Work, which need no results.
4. Confirm that you can open `glacial-lake-data/results/comparison.csv` on Drive (the same file is here: `results/comparison.csv`).
5. Start the paper (section 7). **All experiments are finished.**

## 1. Where the project stands

| Part | Status |
|---|---|
| Data, tiles (2020, 2019, 2025), pixel table, EDA | ✅ done |
| 6 ML models: tuning, CV, ablation, SHAP (05) | ✅ done |
| U-Net: tuning, CV, final model (07) | ✅ done |
| Cut-offs and predictions of all 7 models on all 3 test areas (06, 07) | ✅ done |
| Scoring of all 7 models, figures (08) | ✅ done 30 Nov, 5 PM; numbers checked (section 5) |
| Lake change 2019 to 2025 (09) | ⬜ not started, **suggested: drop** (section 9) |
| **Paper (IEEE, PDF)** | ⬜ **0 %** |
| **Slides** | ⬜ **0 %** |
| Submission | ⬜ |

## 2. Rules from now on (please do not break)

1. **The test scores have been seen. Nothing that affects them may change:** no retraining, no new cut-offs, no new label exclusions, no other fold or feature choice. An extra analysis is fine only if the paper calls it *exploratory, done after the test scores were seen*.
2. **Use the second run only:** `predictions/<model>_v2` for the six ML models, and `predictions/unet`. The folders `predictions/{xgb,lgbm,logreg,otsu}` are the first run (cut-off search stopped at 0.995) and are **not used**.
3. **Two label versions are always reported:** `agreed` (without 8 wrong outlines, main tables) and `original` (HKH-PK-2020 as published). Never show only one.
4. **Every F1 goes next to recall, lakes found and false alarms per km²** (team plan 3.8: the headline uses detection rate and false alarms, with F1 alongside, because F1 depends on how common lakes are).
5. Copy numbers from `results/*.csv`, not from memory.
6. Data, predictions and models stay on Drive, never in git. The repo is public: no passwords or class messages in it.
7. Do not delete anything that belongs to Arsalan's two Google accounts on Drive: they own the tiles and the final predictions inside your folder.

## 3. What changed since Ibad's last commit (`b118d1f`)

- **Cut-off search bug (Arsalan's code, `src/metrics.py`).** `ThresholdSearch` could not choose a cut-off above 0.995. The ML models are trained on a 50/50 table, so on real tiles they need very high cut-offs; XGBoost and LightGBM were stuck at the limit. The search keeps all 200 old cut-offs and adds 80 finer ones from 0.995 to 0.9999995. Cut-offs are still chosen only on out-of-fold predictions of the 600 training tiles.
- **Arsalan ran notebook 06 a second time** (four Colab tabs), with output under `_v2` names, so it never mixes with the first run. Notebook 06 and `src/predict_ml.py` were changed for this (`_v2` folders, a menu, `scored_only`: ML models predict only inside the scored zone, the rest is 255). The trained models are the same files.
- **LightGBM was added as second opponent of the U-Net** in the McNemar test, after the cut-offs and **before** any test score was seen (commit `694fd74`, 4:36 PM; scores written 5:04 PM). Reason: on the training tiles it reached F1 0.779, XGBoost only 0.576. XGBoost stays the main opponent because it was declared first. Report both.
- README rewritten. The layout of two figures of notebook 08 was fixed after the run (a 0 on a log axis, overlapping labels); **no number changed**. Use the figures in this repo: on Drive, `fig_model_comparison.png` still has overlapping text.

Effect of the new search (best F1 on the 600 training tiles: 33,207,373 pixels, 42,229 of them lake):

| Model | First cut-off, F1 | **Final cut-off, F1** |
|---|---|---|
| U-Net | 0.77, 0.880 | **0.77, 0.880** (old search, see limitations) |
| Logistic reg. | 0.99, 0.817 | **0.99, 0.817** |
| SVM | not run | **0.94, 0.800** |
| LightGBM | 0.995, 0.497 | **0.99982, 0.779** |
| Random Forest | not run | **0.955, 0.752** |
| XGBoost | 0.995, 0.556 | **0.99646, 0.576** |
| Otsu | 0.11, 0.004 | **0.9999995, 0.037** (at the limit of the search) |

These F1 values are on training land and the cut-off is chosen on the same tiles: never present them as test results.

## 4. Results (notebook 08, labels `agreed`)

Scored land: inside 2 km of a GLIMS glacier, border strip of 5,120 m removed. "Fair" = river and other non-glacial water pixels left out. "Lake found" = at least 50 % of its pixels predicted. Intervals: bootstrap over 20.48 km blocks, 1,000 resamples.

**Shigar (Exam A, same range)**: 1,615 lakes, 5,234 km² scored

| Model | F1 [95 %] | Precision | Recall | IoU | F1 fair | Lakes found [95 %] | False alarms m²/km² |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net | 0.604 [0.491, 0.647] | 0.707 | 0.528 | 0.433 | 0.612 | 0.270 [0.168, 0.350] | 157.6 |
| SVM | 0.572 [0.432, 0.628] | 0.717 | 0.476 | 0.400 | 0.581 | 0.240 [0.113, 0.341] | 135.7 |
| LightGBM | 0.478 [0.356, 0.535] | 0.676 | 0.370 | 0.314 | 0.482 | 0.225 [0.089, 0.334] | 127.8 |
| Random Forest | 0.487 [0.377, 0.544] | 0.520 | 0.458 | 0.322 | 0.497 | 0.337 [0.193, 0.454] | 305.5 |
| XGBoost | 0.394 [0.274, 0.454] | 0.329 | 0.493 | 0.246 | 0.401 | 0.404 [0.239, 0.524] | 727.8 |
| Logistic reg. | 0.366 [0.192, 0.468] | 0.384 | 0.349 | 0.224 | 0.370 | 0.097 [0.033, 0.144] | 403.6 |
| Otsu | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 2.9 |

**Chitral (Exam B, Hindu Kush)**: 444 lakes, 6,536 km² scored

| Model | F1 [95 %] | Precision | Recall | IoU | F1 fair | Lakes found [95 %] | False alarms m²/km² |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net | 0.746 [0.581, 0.831] | 0.699 | 0.799 | 0.595 | 0.773 | 0.410 [0.327, 0.489] | 140.1 |
| SVM | 0.659 [0.466, 0.768] | 0.602 | 0.727 | 0.491 | 0.709 | 0.309 [0.237, 0.382] | 195.6 |
| LightGBM | 0.618 [0.425, 0.751] | 0.749 | 0.526 | 0.448 | 0.629 | 0.212 [0.150, 0.271] | 71.8 |
| Random Forest | 0.482 [0.261, 0.616] | 0.414 | 0.577 | 0.318 | 0.511 | 0.257 [0.138, 0.376] | 332.9 |
| XGBoost | 0.447 [0.252, 0.569] | 0.345 | 0.638 | 0.288 | 0.461 | 0.401 [0.292, 0.487] | 494.6 |
| Logistic reg. | 0.653 [0.441, 0.763] | 0.629 | 0.679 | 0.485 | 0.677 | 0.196 [0.141, 0.289] | 163.6 |
| Otsu | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.2 |

**West Gilgit (middle test)**: 379 lakes, 3,698 km² scored

| Model | F1 [95 %] | Precision | Recall | IoU | F1 fair | Lakes found [95 %] | False alarms m²/km² |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net | 0.881 [0.850, 0.908] | 0.924 | 0.842 | 0.787 | 0.886 | 0.612 [0.485, 0.728] | 197.7 |
| SVM | 0.840 [0.803, 0.870] | 0.939 | 0.761 | 0.725 | 0.846 | 0.557 [0.450, 0.674] | 141.5 |
| LightGBM | 0.802 [0.736, 0.845] | 0.965 | 0.687 | 0.670 | 0.805 | 0.375 [0.305, 0.453] | 70.0 |
| Random Forest | 0.825 [0.763, 0.867] | 0.932 | 0.739 | 0.702 | 0.828 | 0.467 [0.374, 0.568] | 152.9 |
| XGBoost | 0.801 [0.728, 0.844] | 0.867 | 0.744 | 0.668 | 0.805 | 0.533 [0.461, 0.616] | 324.6 |
| Logistic reg. | 0.821 [0.780, 0.857] | 0.933 | 0.732 | 0.696 | 0.824 | 0.491 [0.357, 0.602] | 149.8 |
| Otsu | 0.008 [0.000, 0.028] | 1.000 | 0.004 | 0.004 | 0.008 | 0.000 [0.000, 0.000] | 0.0 |

### Transfer gap (Shigar minus Chitral)

For F1, recall and lakes found: positive = better in Shigar (same range), negative = better in Chitral (new range). For false alarms: positive = more false alarms in Shigar. The last three columns use the agreed labels.

| Model | F1 gap, agreed [95 %] | F1 gap, original [95 %] | Recall gap | Lakes-found gap | False-alarm gap m²/km² |
|---|---:|---:|---:|---:|---:|
| U-Net | -0.142 [-0.280, +0.011] | -0.079 [-0.249, +0.068] | -0.272 | -0.140 | +17.5 |
| SVM | -0.087 [-0.269, +0.117] | -0.034 [-0.226, +0.145] | -0.252 | -0.068 | -59.9 |
| LightGBM | -0.140 [-0.325, +0.060] | -0.075 [-0.295, +0.132] | -0.157 | +0.013 | +56.0 |
| Random Forest | +0.005 [-0.157, +0.232] | +0.040 [-0.140, +0.241] | -0.119 | +0.081 | -27.4 |
| XGBoost | -0.053 [-0.227, +0.133] | -0.024 [-0.189, +0.142] | -0.144 | +0.003 | +233.2 |
| Logistic reg. | -0.287 [-0.491, -0.073] | -0.228 [-0.467, -0.023] | -0.330 | -0.099 | +240.0 |
| Otsu | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 | +0.000 | +2.7 |

### Lakes found by size (%, Shigar / Chitral / west Gilgit, labels `agreed`)

Tiny: under 5,400 m². Small: 5,400 to 20,000. Medium: 20,000 to 100,000. Large: from 100,000 m².

| Model | tiny (n = 1500 / 371 / 147) | small (n = 100 / 48 / 118) | medium (n = 13 / 22 / 90) | large (n = 2 / 3 / 24) | all but tiny (n = 115 / 73 / 232) |
|---|---:|---:|---:|---:|---:|
| U-Net | 23 / 33 / 27 | 73 / 79 / 74 | 77 / 86 / 92 | 100 / 100 / 92 | 74 / 82 / 83 |
| SVM | 21 / 24 / 28 | 61 / 54 / 60 | 77 / 86 / 86 | 100 / 100 / 92 | 63 / 66 / 73 |
| LightGBM | 21 / 18 / 18 | 40 / 29 / 25 | 54 / 45 / 70 | 50 / 67 / 92 | 42 / 36 / 50 |
| Random Forest | 31 / 23 / 24 | 63 / 33 / 40 | 69 / 55 / 80 | 100 / 67 / 92 | 64 / 41 / 61 |
| XGBoost | 39 / 38 / 33 | 63 / 48 / 45 | 54 / 55 / 88 | 100 / 100 / 92 | 63 / 52 / 66 |
| Logistic reg. | 7 / 12 / 16 | 41 / 46 / 53 | 54 / 73 / 87 | 100 / 100 / 88 | 43 / 56 / 70 |
| Otsu | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

### U-Net against the two tree models (McNemar, lakes found or not)

| Area and opponent | Only U-Net found | Only opponent found | p |
|---|---:|---:|---:|
| Shigar (Exam A, same range), XGBoost | 85 | 301 | 2e-29 |
| Chitral (Exam B, Hindu Kush), XGBoost | 71 | 67 | 0.8 |
| West Gilgit (middle test), XGBoost | 54 | 24 | 0.0009 |
| Shigar (Exam A, same range), LightGBM | 193 | 120 | 4.4e-05 |
| Chitral (Exam B, Hindu Kush), LightGBM | 120 | 32 | 3.5e-13 |
| West Gilgit (middle test), LightGBM | 104 | 14 | 3.6e-18 |

The counts are the same for both label versions. The test ignores false alarms, so always print those next to it: compared with the U-Net, XGBoost has 4.6 times (Shigar), 3.5 times (Chitral) and 1.6 times (west Gilgit) the false-alarm area; LightGBM has less (0.8, 0.5 and 0.4 times). Lakes close together are not independent, so these p-values are too small; say so. Even a strict Bonferroni limit for six tests (0.0083) keeps the five small p-values.

### False alarms by type

Without Otsu: shadow at most 0.13 %, ice and snow at most 0.12 %, rivers 0.5 to 3.0 % of the pixels of that kind are called lake. Otsu is about 0 because it predicts almost nothing. Full table: `results/false_alarms.csv`.

### The same main tables with the published labels (`original`)

**Shigar (Exam A, same range)**: 1,620 lakes, 5,234 km² scored

| Model | F1 [95 %] | Precision | Recall | IoU | F1 fair | Lakes found [95 %] | False alarms m²/km² |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net | 0.596 [0.490, 0.635] | 0.707 | 0.515 | 0.424 | 0.603 | 0.269 [0.167, 0.348] | 157.6 |
| SVM | 0.563 [0.428, 0.617] | 0.717 | 0.464 | 0.392 | 0.573 | 0.240 [0.113, 0.340] | 135.7 |
| LightGBM | 0.471 [0.354, 0.525] | 0.676 | 0.361 | 0.308 | 0.475 | 0.224 [0.089, 0.333] | 127.8 |
| Random Forest | 0.481 [0.374, 0.540] | 0.520 | 0.447 | 0.316 | 0.491 | 0.336 [0.193, 0.453] | 305.5 |
| XGBoost | 0.391 [0.273, 0.447] | 0.329 | 0.481 | 0.243 | 0.397 | 0.402 [0.239, 0.523] | 727.8 |
| Logistic reg. | 0.361 [0.191, 0.458] | 0.384 | 0.341 | 0.220 | 0.365 | 0.096 [0.033, 0.144] | 403.5 |
| Otsu | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 2.9 |

**Chitral (Exam B, Hindu Kush)**: 445 lakes, 6,537 km² scored

| Model | F1 [95 %] | Precision | Recall | IoU | F1 fair | Lakes found [95 %] | False alarms m²/km² |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net | 0.675 [0.523, 0.802] | 0.699 | 0.652 | 0.509 | 0.696 | 0.409 [0.327, 0.488] | 140.1 |
| SVM | 0.598 [0.422, 0.729] | 0.602 | 0.593 | 0.426 | 0.638 | 0.308 [0.236, 0.382] | 195.6 |
| LightGBM | 0.546 [0.338, 0.735] | 0.749 | 0.429 | 0.375 | 0.554 | 0.211 [0.149, 0.271] | 71.8 |
| Random Forest | 0.441 [0.241, 0.593] | 0.414 | 0.471 | 0.282 | 0.464 | 0.256 [0.138, 0.376] | 332.8 |
| XGBoost | 0.414 [0.235, 0.542] | 0.345 | 0.520 | 0.261 | 0.426 | 0.400 [0.292, 0.487] | 494.6 |
| Logistic reg. | 0.589 [0.402, 0.730] | 0.629 | 0.554 | 0.417 | 0.608 | 0.196 [0.141, 0.288] | 163.6 |
| Otsu | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.2 |

**West Gilgit (middle test)**: 378 lakes, 3,698 km² scored

| Model | F1 [95 %] | Precision | Recall | IoU | F1 fair | Lakes found [95 %] | False alarms m²/km² |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net | 0.881 [0.849, 0.908] | 0.924 | 0.842 | 0.787 | 0.886 | 0.614 [0.487, 0.728] | 197.7 |
| SVM | 0.840 [0.803, 0.870] | 0.939 | 0.760 | 0.724 | 0.845 | 0.558 [0.454, 0.674] | 141.5 |
| LightGBM | 0.802 [0.735, 0.845] | 0.965 | 0.686 | 0.670 | 0.805 | 0.376 [0.307, 0.454] | 70.0 |
| Random Forest | 0.824 [0.762, 0.866] | 0.932 | 0.739 | 0.701 | 0.828 | 0.468 [0.375, 0.569] | 152.9 |
| XGBoost | 0.801 [0.727, 0.844] | 0.867 | 0.744 | 0.668 | 0.805 | 0.534 [0.462, 0.617] | 324.6 |
| Logistic reg. | 0.820 [0.779, 0.857] | 0.933 | 0.732 | 0.695 | 0.824 | 0.492 [0.360, 0.602] | 149.8 |
| Otsu | 0.008 [0.000, 0.028] | 1.000 | 0.004 | 0.004 | 0.008 | 0.000 [0.000, 0.000] | 0.0 |

## 5. Checks that were made

- 42 rows = 7 models x 3 areas x 2 label versions; no empty prediction inside the scored land.
- F1, IoU and lakes found were recomputed from their parts and agree.
- The number of true lake pixels implied by each model's scores is identical within an area: 37,800 (Shigar), 26,641 (Chitral), 105,135 (west Gilgit); original labels 38,735 / 32,682 / 105,200. So all models were scored on the same land.
- Lake share of the scored land: 0.072 % / 0.041 % / 0.284 % (agreed).
- The excluded outlines: in no area does a model get more than 2 pixels right inside them, and no false alarm changes. This fits the decision that they are not water, but do **not** use it as the reason. The rule was about level water on near-flat ground and was agreed before the scores.
- In Chitral the two excluded outlines hold 6,041 of 32,682 lake pixels (18 %), nearly all of it polygon 564, so Chitral's recall and F1 depend a lot on the label version.
- West Gilgit has 379 lakes with the agreed labels and 378 with the original ones: removing part of a joined group of lake pixels changes the groups.

## 6. What the results mean (for Abstract, Discussion, Conclusion)

**Answer to the research question.** We found **no consistent drop** from the unseen Karakoram valley (Shigar) to the Hindu Kush (Chitral).
- Lakes found: higher in Chitral for U-Net, SVM and logistic regression; about equal for XGBoost and LightGBM; lower for Random Forest (0.34 to 0.26).
- F1 (agreed): higher in Chitral for every model except Random Forest (equal within 0.005) and Otsu (0 in both). With the original labels Random Forest is 0.04 better in Shigar.
- For the U-Net the F1 gap is -0.142 [-0.280, +0.011]; the interval contains 0. Only logistic regression has an interval that excludes 0, and it is *better* in Chitral.

**What seems to matter more: the size and kind of lake.**
- 93 % of Shigar's scored lakes are tiny (1,500 of 1,615), 84 % in Chitral (371 of 444), 39 % in west Gilgit (147 of 379). The U-Net's scores rise in the same order.
- The U-Net finds 74 / 82 / 83 % of the lakes of at least 5,400 m², but only 23 / 33 / 27 % of the tiny ones. Published work on High Mountain Asia reports about 25 % detection below 5,400 m² (10.1038/s41598-026-35446-0, from our research log; read it before citing).
- EDA: Chitral's lakes are clear water (MNDWI 0.62, Shigar 0.11). Shigar's are murky, probably ponds on debris-covered glaciers (likely, not verified).
- West Gilgit, also outside the Karakoram, has the best scores of all. That fits "kind of lake" better than "mountain range". It lies next to the training area, so closeness is mixed in.

**Models.**
- The U-Net has the highest F1 in all three areas with both label versions. SVM has the second highest F1 in all three. Their intervals overlap and no test between them was declared, so **no "significantly better than SVM"**.
- The pixel-table CV ranked the five tuned ML models almost equal (0.886 to 0.902), but on tiles they are far apart (Chitral F1 0.447 to 0.659). Good discussion point: a balanced table hides precision on real land, where lakes are under 0.3 % of the pixels. XGBoost was the best tree model in that CV and is the weakest tree model on the tiles.
- XGBoost finds the most tiny lakes (39 / 38 / 33 %) but pays with the most false alarms. LightGBM is the opposite: few false alarms, few lakes.
- **Honest weak spot:** the tree models find fewer of the non-tiny lakes in Chitral than in Shigar (Random Forest 64 to 41 %, XGBoost 63 to 52 %, LightGBM 42 to 36 %; 73 and 115 lakes). U-Net (74 to 82 %), SVM (63 to 66 %) and logistic regression (43 to 56 %) do not show this. Exploratory: not tested, small numbers.
- Otsu: one MNDWI threshold cannot separate lakes from snow on whole tiles (snow has an even higher MNDWI). Its cut-off ends at the limit of the search and it predicts almost nothing. Report it as a failed baseline. Do not tune it again.

**Wrong labels.** Checking the answer key changed a result: in Chitral the U-Net's F1 is 0.675 with the published labels and 0.746 with the agreed ones. The U-Net is first either way.

### Allowed and not allowed

| Say | Do not say |
|---|---|
| "We found no consistent drop from Shigar to Chitral" | "The models transfer to the Hindu Kush", "proved" |
| "trained on the Karakoram and its western margin (Ishkoman)" | "trained on the whole Karakoram" |
| "Chitral, our Hindu Kush test area" | "the Hindu Kush" in general (one basin per condition) |
| "highest F1 in all three areas" | "significantly better than all models" |
| "scored within 2 km of a mapped glacier" | "detects all glacial lakes in northern Pakistan" |
| "test areas were not used for training, tuning or cut-offs" | "test areas were never looked at" (recall on the test pixels of the pixel table was seen on 29 Nov in notebook 05) |
| "8 outlines without water, agreed before any tile score was seen" | "we removed lakes the models missed" |
| "XGBoost finds more lakes in Shigar, with 4.6 times the false alarms" | "the U-Net beats XGBoost everywhere" |

⚠️ The journal and `results/ml_results_summary.txt` say that the models find 93 to 94 % of Chitral's lake pixels. That is recall on the **balanced pixel table**, not on tiles with the final cut-offs. On tiles, recall in Chitral is 0.53 to 0.80 (agreed labels, without Otsu). Do not use 94 % as a result of the final system, and replace the "Say it in the presentation" line of that journal entry.

### Limitations to write

- One basin per condition: range, distance, lake type and lake size cannot be fully separated.
- F1 depends on lake density; therefore the other measures.
- Labels: one inventory drawn from PlanetScope (Sept 2020), compared with a 10 m Aug to Oct median. Tiny lakes are only a few pixels and edges are uncertain. Only outlines of at least 5,400 m² were checked for wrong labels; 7 wrong ones in the training land (about 0.8 % of the training lake pixels) were kept because all models were trained on them.
- The U-Net cut-off (0.77) was chosen with the old search (up to 0.995) and not rerun with the new one. The new search contains all the old cut-offs; one above 0.995 is unlikely to win, but that is not proven.
- The ML models see single pixels from a balanced table; the U-Net sees whole tiles and the neighbourhood. The comparison is "pixel approach against image approach", not only "model against model".
- The SVM is an approximation (Nystroem, 500 components, SGD), not an exact RBF SVC.
- U-Net CV used 3 groups of the 5 folds (free Colab) and one seed.
- s2cloudless does not mask cloud shadow; the season median mostly hides it.

## 7. Paper: what to write and where the facts are

Format: PDF with IEEE citations. The template, page limit and presentation length were never confirmed. Plagiarism is checked: write in our own words. The course asks for **analysis and reasoning, not only accuracy**.

| Course requirement | Where our evidence is |
|---|---|
| Problem and objectives | README, `IMPLEMENTATION_PLAN.md` section 0 |
| Real dataset + link | HKH-PK-2020, 10.5281/zenodo.15476013 (CC BY 4.0); Earth Engine collections in the README |
| Missing values, scaling, feature engineering | notebook 04, `src/preprocess.py`, `src/features.py`, journal 29 Nov |
| EDA | notebook 04, `results/eda_*.csv`, Drive `figures/04_*.png` |
| At least 4 ML models + tuning | notebook 05, `results/ml_results_summary.txt`, `results/ml_best_params.json` (Optuna) |
| Metrics and comparison | section 4, notebook 08, `results/comparison.csv` |
| Bonus (+3): GEE + ML, climate, water, remote sensing, novelty | transfer test across ranges, label audit, scores that do not depend on lake density, U-Net against tuned ML |

Suggested outline (who = suggestion):

1. **Abstract** (last): question, data, 7 models, design, the answer of section 6, and the U-Net's numbers (lakes found 0.270 / 0.410 / 0.612, F1 0.604 / 0.746 / 0.881).
2. **Introduction** (Yousuf or Ibad): GLOF risk, lakes mapped by hand, the gap (studies in Pakistan train and test inside one basin, with random splits: `docs/RESEARCH_LOG.md`, "Glacial lakes"), our question, contributions.
3. **Related work** (Yousuf or Ibad): `docs/RESEARCH_LOG.md` and the list below.
4. **Study area and data** (Ibad): areas, basins, border gap, 2 km zone, 14 features, season, labels, the 8 wrong outlines. Figure: `docs/journal/img/basins_overview.jpg`. Tables: README.
5. **Preprocessing and EDA** (Ibad).
6. **Methods** (Ibad: ML. U-Net and evaluation facts from Arsalan's track:)
   - U-Net with a ResNet-18 encoder (ImageNet weights), 14 input channels, 1 output map, tiles of 256 x 256 pixels. Inputs standardised with training statistics, cut at ±10, empty = 0. BCE + Dice loss only on scored pixels. AdamW, batch 16, cosine learning rate (40-epoch curve), 1,024 tiles per epoch, half of them with lakes, flips and 90° rotations, patience 5.
   - Tuning: learning rates 1e-4 / 3e-4 / 1e-3, validated on folds 1 + 3: F1 0.877 / **0.898** / 0.897, so 3e-4.
   - CV (folds 1 | 0 + 3 | 2 + 4): F1 0.919 / 0.808 / 0.722, mean 0.816 ± 0.099; best epochs 10 / 10 / 17; the final model ran 12 epochs on all training tiles. Each CV score is at its own best cut-off and epoch, so a little optimistic.
   - Cut-offs: out-of-fold, 120 fixed tiles per fold (600), the same for all 7 models, best F1.
   - Evaluation: section 4 of this file, team plan 3.8, `src/evaluate.py`, `src/metrics.py`.
7. **Results:** main table, transfer gap, lakes by size, McNemar, false alarms by type. From notebook 05: CV, ablation and SHAP (**pixel table only; they rank models and feature groups**).
8. **Discussion and limitations:** section 6.
9. **Conclusion and future work:** lake change 2019 to 2025 (the tiles exist), more basins, sharper images for tiny lakes.
10. **Data and code availability:** Zenodo DOI and GitHub link.

### Figures

| File | Use |
|---|---|
| `figures/fig_model_comparison.png` | main figure: F1, lakes found, false alarms |
| `figures/fig_lakes_by_size.png` | lakes found by size |
| `figures/fig_false_alarms.png` | false alarms by type |
| `figures/fig_examples.png` | example tiles, picked by a fixed rule (most and median lake pixels); white = correct, orange = false alarm, blue = missed |
| `docs/journal/img/*.jpg` | study areas, Gilgit split, false colour |
| Drive `glacial-lake-data/figures/04_*.png`, `05_*.png` | EDA, CV F1, SHAP groups. `05_transfer_recall.png` is recall on the **pixel table**: do not use it as the final result |

### References (each DOI was looked up on 30 Nov and exists)

| Topic | Reference |
|---|---|
| Labels | A. Basit and M. A. Siddique, HKH-PK-2020, Zenodo, 2025, 10.5281/zenodo.15476013 |
| Glacial lakes, China-Pakistan corridor, 1990 to 2020 | Lesi et al., Earth Syst. Sci. Data 14, 5489-5512, 2022, 10.5194/essd-14-5489-2022 |
| ML for supraglacial lakes | Mustafa et al., J. Environ. Manage. 370, 122490, 2024, 10.1016/j.jenvman.2024.122490 |
| Automated inventory, High Mountain Asia | Kumar et al., Sci. Rep. 16, 2026, 10.1038/s41598-026-35446-0 |
| SAR lakes, Upper Indus Basin | Khan et al., Glacies 2, 13, 2025, 10.3390/glacies2040013 |
| Google Earth Engine | Gorelick et al., Remote Sens. Environ. 202, 18-27, 2017, 10.1016/j.rse.2017.06.031 |
| NDWI | McFeeters, Int. J. Remote Sens. 17, 1425-1432, 1996, 10.1080/01431169608948714 |
| MNDWI | Xu, Int. J. Remote Sens. 27, 3025-3033, 2006, 10.1080/01431160600589179 |
| JRC surface water | Pekel et al., Nature 540, 418-422, 2016, 10.1038/nature20584 |
| HydroSHEDS | Lehner et al., Eos 89, 93-94, 2008, 10.1029/2008EO100001 |
| Otsu | Otsu, IEEE Trans. Syst. Man Cybern. 9, 62-66, 1979, 10.1109/TSMC.1979.4310076 |
| Random Forest | Breiman, Machine Learning 45, 5-32, 2001, 10.1023/A:1010933404324 |
| XGBoost | Chen and Guestrin, KDD 2016, 785-794, 10.1145/2939672.2939785 |
| Optuna | Akiba et al., KDD 2019, 2623-2631, 10.1145/3292500.3330701 |
| U-Net | Ronneberger et al., MICCAI 2015, 234-241, 10.1007/978-3-319-24574-4_28 |
| ResNet | He et al., CVPR 2016, 770-778, 10.1109/CVPR.2016.90 |
| McNemar | McNemar, Psychometrika 12, 153-157, 1947, 10.1007/BF02295996 |

Still to look up: LightGBM, SHAP, Nystroem, Dice loss, GLIMS, Copernicus DEM, Sentinel-1/2, scikit-learn, `segmentation_models_pytorch`. **Only the existence of these papers was checked. Read a paper before citing a claim from it.**

## 8. Slides (suggestion)

1. Title and team
2. Why: GLOFs, lakes mapped by hand
3. Question and gap
4. Map: training, Exam A, Exam B, middle test
5. Data and the 14 features
6. EDA: lakes differ between areas
7. 6 ML models + U-Net (diagram in the README)
8. What keeps the test honest: blocks, border gap, cut-offs from training land, same pixels, label audit
9. Results: `fig_model_comparison.png` and the answer
10. Lakes by size, examples
11. Limitations, conclusion, future work

Be ready for: why not accuracy (over 99.7 % of the scored pixels are not lake); why two label versions; why LightGBM was added; why Otsu is 0; why Chitral is not harder; why XGBoost looks good in CV and weak on tiles.

## 9. Notebook 09 (lake change): suggestion to drop it

It is not needed for the research question and not started. There are no labels for 2019 or 2025 to check it with, so real growth could not be separated from model error. If dropped, it becomes "future work" in the paper, with one sentence why, because our topic proposal mentioned it.

If there is time after the paper: the plan says to use the model with the best Chitral F1, which is the **U-Net**. Tiles: `tiles/2019` and `tiles/2025` (5,391 each, 14 bands, no labels, same squares as 2020). Start from `load_model` and `predict_area(..., year=2019)` in `src/unet.py` with the fixed cut-off 0.77, **into a new output folder** (never `predictions/unet`), on a Colab GPU. Mask to the 2 km zone with the 2020 tiles (`label` is empty outside it). **None of this has been tested.** Keep change numbers to lakes of at least 5,400 m² and call them exploratory.

## 10. Where everything is

| What | Where |
|---|---|
| Code, notebooks, results, figures, docs | this repo, branch `main` |
| Tiles | Drive `glacial-lake-data/tiles/{2020,2019,2025}/<area>/`, one `index.csv` per year |
| Pixel table | Drive `csv/pixels_2020.csv` |
| Models | Drive `models/*.pkl`, `models/cv/`, `models/unet_best.pt`, `models/unet/` |
| Final predictions | Drive `predictions/unet`, `predictions/<model>_v2` |
| Scores | Drive `results/`; the same files here in `results/` |
| Final cut-offs | `results/thresholds_ml_v2.csv`, `results/thresholds_unet.csv` |
| U-Net tuning and CV | `results/unet_tuning.csv`, `results/unet_cv.csv` |
| Wrong labels and reasons | `src/label_exclusions.json`, `results/label_check_poly564.txt` |
| Literature | `docs/RESEARCH_LOG.md` |
| Details of the U-Net and the scoring | `docs/DL_TRACK_PLAN.md`, phases 5 to 8 |

Notebook 08 can be rerun at any time (no GPU): it only reads predictions and writes the same files again. Tests: `python -m pytest tests -q` (82 tests; packages in the README).

## 11. Submission checklist

- [ ] Deadline and way of submitting confirmed in Classroom
- [ ] Paper PDF: IEEE references, both label versions, limitations, dataset link, GitHub link
- [ ] Slides
- [ ] Code: GitHub link, or a zip of the repo if files are required
- [ ] Dataset link: https://doi.org/10.5281/zenodo.15476013
- [ ] Every number in the paper compared once more with `results/*.csv`
- [ ] README status line and notebook 09 row updated
- [ ] Names and roll numbers of all three members
- [ ] Someone other than the writer proofreads; the group leader submits
