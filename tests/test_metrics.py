"""Tests for src/metrics.py on small hand-made examples (no GEE, no files).

Run from the repo root:  python -m pytest tests -q
"""

import math

import numpy as np
import pytest

from src import metrics as M

NODATA = M.NODATA


def two_lake_example():
    """10 x 10 scene with two lakes.

    Lake A: 2 x 2 = 4 px (rows 1-2, cols 1-2)   -> model finds only 1 px of it
    Lake B: 3 x 3 = 9 px (rows 5-7, cols 5-7)   -> model finds all of it
    Two false-alarm pixels: (0, 9) is shadow, (9, 0) is river.
    """
    label = np.zeros((10, 10), dtype=np.uint8)
    label[1:3, 1:3] = 1
    label[5:8, 5:8] = 1
    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[1, 1] = 1
    pred[5:8, 5:8] = 1
    pred[0, 9] = 1
    pred[9, 0] = 1
    stype = np.zeros((10, 10), dtype=np.uint8)
    stype[label == 1] = 1
    stype[0, 9] = 2          # shadow
    stype[9, 0] = 4          # river (non-glacial water)
    stype[9, 1] = 4          # another river pixel, correctly called not-lake
    return label, pred, stype


# ---------------------------------------------------------------------------
# Pixel scores
# ---------------------------------------------------------------------------
def test_confusion_and_scores_strict():
    label, pred, _ = two_lake_example()
    c = M.confusion_counts(pred, label)
    assert c == {"tp": 10, "fp": 2, "fn": 3, "tn": 85}
    s = M.pixel_scores(c)
    assert s["precision"] == pytest.approx(10 / 12)
    assert s["recall"] == pytest.approx(10 / 13)
    assert s["f1"] == pytest.approx(20 / 25)       # 2TP / (2TP + FP + FN)
    assert s["iou"] == pytest.approx(10 / 15)


def test_fair_score_drops_river_pixels():
    label, pred, stype = two_lake_example()
    mask = M.valid_mask(pred, label, stype, exclude_types=(M.RIVER,))
    c = M.confusion_counts(pred, label, mask)
    # the river false alarm at (9, 0) is no longer counted; (9, 1) leaves the TNs
    assert c == {"tp": 10, "fp": 1, "fn": 3, "tn": 84}


def test_nodata_pixels_are_ignored():
    label, pred, _ = two_lake_example()
    pred = pred.copy()
    pred[0, :] = NODATA                 # first row has no prediction (incl. FP at (0, 9))
    c = M.confusion_counts(pred, label)
    assert c["fp"] == 1 and c["tp"] == 10 and c["tp"] + c["fp"] + c["fn"] + c["tn"] == 90


def test_nan_label_is_ignored():
    label, pred, _ = two_lake_example()
    label = label.astype(np.float32)
    label[9, :] = np.nan                # e.g. outside the study area
    c = M.confusion_counts(pred, label)
    assert c["fp"] == 1                 # river FP at (9, 0) dropped


def test_undefined_scores_are_nan_not_zero():
    s = M.pixel_scores({"tp": 0, "fp": 0, "fn": 5, "tn": 10})
    assert math.isnan(s["precision"])
    assert s["recall"] == 0.0


def test_transfer_gap():
    assert M.transfer_gap(0.80, 0.55) == pytest.approx(0.25)


def test_false_alarms_per_km2():
    label, pred, _ = two_lake_example()
    s = M.pixel_scores(M.confusion_counts(pred, label), pixel_area_m2=100)
    assert s["scored_km2"] == pytest.approx(100 * 100 / 1e6)          # 100 px of 100 m²
    assert s["fa_m2_per_km2"] == pytest.approx(2 * 100 / 0.01)        # 200 m² FP / 0.01 km²


def test_false_alarm_density_does_not_depend_on_lake_count():
    """Same model behaviour on land with 10x fewer lakes: F1 falls, fa/km² does not."""
    rich = {"tp": 90, "fp": 10, "fn": 10, "tn": 9890}       # many lakes
    poor = {"tp": 9, "fp": 10, "fn": 1, "tn": 9980}         # same false alarms, few lakes
    s_rich, s_poor = M.pixel_scores(rich), M.pixel_scores(poor)
    assert s_poor["f1"] < s_rich["f1"]
    assert s_poor["fa_m2_per_km2"] == pytest.approx(s_rich["fa_m2_per_km2"])
    assert s_poor["recall"] == pytest.approx(s_rich["recall"])


# ---------------------------------------------------------------------------
# Lake level
# ---------------------------------------------------------------------------
def test_lake_table_finds_big_lake_not_small_one():
    label, pred, _ = two_lake_example()
    lakes = M.lake_table(label, pred, pixel_area_m2=100)
    assert len(lakes) == 2
    a, b = lakes.sort_values("n_px").itertuples()
    assert (a.n_px, a.area_m2, a.frac_found, a.found) == (4, 400, 0.25, False)
    assert (b.n_px, b.area_m2, b.frac_found, b.found) == (9, 900, 1.0, True)


def test_size_bins_and_detection_rate():
    label, pred, _ = two_lake_example()
    bins = [0, 500, 1000, 5000, float("inf")]          # A = 400 m² tiny, B = 900 m² small
    lakes = M.lake_table(label, pred, pixel_area_m2=100, bins=bins)
    assert sorted(lakes["size_bin"]) == ["small", "tiny"]
    det = M.detection_by_size(lakes).set_index("size_bin")
    assert det.loc["tiny", "detection_rate"] == 0.0
    assert det.loc["small", "detection_rate"] == 1.0
    assert det.loc["all", "n_lakes"] == 2 and det.loc["all", "n_found"] == 1
    assert math.isnan(det.loc["large", "detection_rate"])   # no large lakes


def test_default_size_bins_match_config():
    names = M.size_bin([100, 5399, 5400, 19999, 20000, 100000, 3e6])
    assert list(names) == ["tiny", "tiny", "small", "small", "medium", "large", "large"]


def test_nodata_inside_lake_counts_as_not_found():
    label = np.zeros((4, 4), np.uint8)
    label[1:3, 1:3] = 1
    pred = np.zeros((4, 4), np.uint8)
    pred[1, 1] = 1
    pred[1, 2] = NODATA
    pred[2, 1:3] = NODATA
    lakes = M.lake_table(label, pred)
    assert lakes.loc[0, "frac_found"] == 0.25 and not lakes.loc[0, "found"]


def test_diagonal_pixels_are_one_lake():
    label = np.zeros((5, 5), np.uint8)
    label[1, 1] = label[2, 2] = label[3, 3] = 1         # touching only at corners
    assert len(M.lake_table(label, label)) == 1


# ---------------------------------------------------------------------------
# Mosaic: a lake cut by a tile edge must be counted once
# ---------------------------------------------------------------------------
def test_mosaic_places_tiles_and_joins_edge_lake():
    ts = 4
    west = np.zeros((ts, ts), np.uint8)
    east = np.zeros((ts, ts), np.uint8)
    west[1:3, 3] = 1        # lake touches the east edge of the west tile ...
    east[1:3, 0] = 1        # ... and continues in the east tile
    north = np.full((ts, ts), 7, np.uint8)
    tiles = {(10, 5): west, (11, 5): east, (10, 6): north}
    mos, origin = M.mosaic(tiles, tile_size=ts, fill=0)
    assert origin == (10, 6)
    assert mos.shape == (2 * ts, 2 * ts)
    assert (mos[:ts, :ts] == 7).all()        # row 6 is further north -> on top
    assert (mos[:ts, ts:] == 0).all()        # missing cell (11, 6) filled
    lakes = M.lake_table(mos == 1, mos == 1)
    assert len(lakes) == 1 and lakes.loc[0, "n_px"] == 4


def test_mosaic_rejects_wrong_tile_shape():
    with pytest.raises(ValueError):
        M.mosaic({(0, 0): np.zeros((3, 4))}, tile_size=4)


# ---------------------------------------------------------------------------
# False alarms
# ---------------------------------------------------------------------------
def test_false_alarm_rates_by_type():
    _, pred, stype = two_lake_example()
    rates = M.false_alarm_rates(M.false_alarm_counts(pred, stype))
    assert rates["shadow"] == 1.0              # 1 of 1 shadow pixel called lake
    assert rates["river"] == 0.5               # 1 of 2 river pixels
    assert math.isnan(rates["ice_snow"])       # none in this scene


# ---------------------------------------------------------------------------
# Threshold search
# ---------------------------------------------------------------------------
def test_threshold_search_finds_separating_cutoff():
    rng = np.random.default_rng(0)
    label = (rng.random(10_000) < 0.05).astype(np.uint8)      # ~5 % lake
    prob = np.where(label == 1, rng.uniform(0.6, 1.0, label.size),
                    rng.uniform(0.0, 0.4, label.size))
    ts = M.ThresholdSearch()
    for part in np.array_split(np.arange(label.size), 7):      # fed tile by tile
        ts.update(prob[part], label[part])
    thr, f1 = ts.best()
    assert 0.4 <= thr <= 0.6
    assert f1 == pytest.approx(1.0)


def test_threshold_search_matches_direct_f1():
    prob = np.array([0.1, 0.35, 0.5, 0.8, 0.9, 0.2])
    label = np.array([0, 1, 1, 1, 0, 0])
    ts = M.ThresholdSearch(n_bins=100)
    ts.update(prob, label)
    thresholds, f1 = ts.curve()
    i = int(np.searchsorted(thresholds, 0.35))
    pred = (prob >= thresholds[i]).astype(np.uint8)
    direct = M.pixel_scores(M.confusion_counts(pred, label, np.ones(6, bool)))["f1"]
    assert f1[i] == pytest.approx(direct)


def test_threshold_search_finds_cutoffs_above_0995_and_keeps_all_old_ones():
    rng = np.random.default_rng(0)
    sig = lambda z: 1 / (1 + np.exp(-z))
    prob = np.r_[sig(rng.normal(-6, 3.6, 400_000)), sig(rng.normal(9, 2.5, 500))].astype(np.float32)
    label = np.r_[np.zeros(400_000), np.ones(500)]
    ts = M.ThresholdSearch()
    ts.update(prob, label)
    thr, f1 = ts.best()
    order = np.argsort(-prob, kind="stable")
    tp = np.cumsum(label[order])
    true_best = (2 * tp / (np.arange(1, len(prob) + 1) + 500)).max()
    assert thr > 0.995 and thr < ts.highest and true_best - 0.01 < f1 <= true_best + 1e-12
    direct = M.pixel_scores(M.confusion_counts((prob >= thr).astype(np.uint8), label, np.ones(len(prob), bool)))["f1"]
    assert f1 == pytest.approx(direct)                          # 32-bit probabilities agree with the search
    old = np.linspace(0, 1, 201)[:-1]
    assert np.isin(old, ts.edges).all() and (np.setdiff1d(ts.edges, old) > 0.995).all()
    # a model whose best cut-off is in the ordinary range gets exactly the old answer
    a = M.ThresholdSearch(); b = M.ThresholdSearch(n_top=0)
    p2 = np.clip(0.77 + (label - 0.5) * 0.3 + rng.normal(0, 0.05, len(label)), 0, 1)
    a.update(p2, label); b.update(p2, label)
    assert a.best() == b.best()


def test_threshold_search_drops_nan_even_with_own_mask():
    # A NaN probability must never be counted, also when the caller passes a mask
    # (before the 29 Nov fix it landed in the top bin as a confident "lake").
    prob = np.array([0.9, np.nan, 0.1, 0.8])
    label = np.array([1, 0, 0, 1])
    with_mask = M.ThresholdSearch(n_bins=10)
    with_mask.update(prob, label, mask=np.ones(4, bool))
    clean = M.ThresholdSearch(n_bins=10)
    clean.update(prob[[0, 2, 3]], label[[0, 2, 3]])
    assert with_mask.pos.sum() + with_mask.neg.sum() == 3
    assert (with_mask.pos == clean.pos).all() and (with_mask.neg == clean.neg).all()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def test_mcnemar_counts_and_p_value():
    a = np.array([1, 1, 1, 1, 1, 1, 0, 0], bool)
    b = np.array([1, 0, 0, 0, 0, 0, 1, 0], bool)
    r = M.mcnemar_lakes(a, b)
    assert (r["only_a"], r["only_b"]) == (5, 1)
    assert r["p_value"] == pytest.approx(0.21875)              # exact binomial, n=6, k=1


def test_mcnemar_identical_models():
    a = np.array([1, 0, 1], bool)
    assert M.mcnemar_lakes(a, a)["p_value"] == 1.0


def test_lake_gets_block_of_its_centre_and_detection_bootstrap():
    label, pred, _ = two_lake_example()
    block = np.zeros((10, 10), np.int64)
    block[:, 5:] = 7                                   # lake B (cols 5-7) is in block 7
    lakes = M.lake_table(label, pred, block=block).sort_values("n_px")
    assert list(lakes["block"]) == [0, 7]
    r = M.bootstrap_detection(lakes, n_boot=200, seed=3)
    assert r["detection_rate"] == pytest.approx(0.5)
    assert 0.0 <= r["low"] <= 0.5 <= r["high"] <= 1.0


def test_bootstrap_interval_contains_point_estimate():
    blocks = [{"tp": 50, "fp": 10, "fn": 5}, {"tp": 30, "fp": 20, "fn": 10},
              {"tp": 5, "fp": 1, "fn": 30}, {"tp": 40, "fp": 5, "fn": 5}]
    r = M.bootstrap_f1(blocks, n_boot=500, seed=1)
    assert r["low"] <= r["f1"] <= r["high"]
    assert r == M.bootstrap_f1(blocks, n_boot=500, seed=1)     # reproducible


# ---------------------------------------------------------------------------
# End to end on in-memory tiles (what notebook 08 does per model and area)
# ---------------------------------------------------------------------------
def test_score_tiles_end_to_end():
    label, pred, stype = two_lake_example()
    ts = 10
    tiles = {
        (0, 0): {"label": label.astype(np.float32), "sample_type": stype, "pred": pred,
                 "block_id": np.zeros((ts, ts)), "block": 0, "tile_id": "x_0_0"},
        (1, 0): {"label": np.zeros((ts, ts), np.float32), "sample_type": np.zeros((ts, ts), np.uint8),
                 "pred": np.zeros((ts, ts), np.uint8), "block_id": np.zeros((ts, ts)),
                 "block": 1, "tile_id": "x_1_0"},
    }
    import src.config as cfg
    old = cfg.TILE_SIZE
    cfg.TILE_SIZE = ts
    try:
        r = M.score_tiles(tiles)
    finally:
        cfg.TILE_SIZE = old
    assert r["strict"]["f1"] == pytest.approx(0.8)
    assert r["fair"]["fp"] == 1
    assert r["fair"]["f1"] == pytest.approx(20 / 24)
    assert len(r["lakes"]) == 2
    assert r["false_alarm_rates"]["shadow"] == 1.0
    assert set(r["block_counts"]) == {0, 1}


# ---------------------------------------------------------------------------
# Wrong labels (src/label_exclusions.json)
# ---------------------------------------------------------------------------
def test_load_area_ignores_pixels_inside_an_excluded_outline(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    import pandas as pd
    from src import tiles as T

    col, row, area = 100, 1500, "chitral"
    tid = T.make_tile_id(area, col, row)
    arr = np.zeros((17, 256, 256), dtype=np.float32)
    arr[14, 10:20, 30:40] = 1                         # a "lake" that is really a wrong label
    arr[14, 100:110, 100:110] = 1                     # a real lake
    arr[16] = T.tile_block_id(col, row)
    T.write_geotiff(T.tile_path(str(tmp_path / "tiles"), 2020, area, tid), arr, col, row)
    pred_path = tmp_path / "pred" / "m" / area / f"{tid}.tif"
    pred_path.parent.mkdir(parents=True)
    pred = np.zeros((1, 256, 256), dtype=np.uint8)
    with rasterio.open(pred_path, "w", driver="GTiff", width=256, height=256, count=1, dtype="uint8") as dst:
        dst.write(pred)
    x0, _, _, y1 = T.cell_bounds(col, row)
    ring = [[x0 + 300, y1 - 100], [x0 + 400, y1 - 100], [x0 + 400, y1 - 200], [x0 + 300, y1 - 200], [x0 + 300, y1 - 100]]
    index = pd.DataFrame([{"tile_id": tid, "area": area, "col": col, "row": row, "block_id": 0}])
    kw = dict(tiles_dir=str(tmp_path / "tiles"), pred_dir=str(tmp_path / "pred"))
    plain = M.load_area(index, area, "m", exclusions=[], **kw)[(col, row)]
    fixed = M.load_area(index, area, "m", exclusions=[{"name": "t", "ring": ring}], **kw)[(col, row)]
    assert np.nansum(plain["label"] == 1) == 200 and np.nansum(fixed["label"] == 1) == 100
    assert np.isnan(fixed["label"][10:20, 30:40]).all() and np.isnan(fixed["sample_type"][10:20, 30:40]).all()


def test_pixel_table_drops_only_pixels_inside_the_outline_of_that_area():
    import pandas as pd
    from src.preprocess import drop_excluded_labels

    ring = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    df = pd.DataFrame({"area": ["chitral", "chitral", "shigar"], "x": [5.0, 50.0, 5.0], "y": [5.0, 5.0, 5.0]})
    out = drop_excluded_labels(df, [{"name": "t", "area": "chitral", "ring": ring}], verbose=False)
    assert out[["area", "x"]].values.tolist() == [["chitral", 50.0], ["shigar", 5.0]]
    assert len(drop_excluded_labels(df, [], verbose=False)) == 3
