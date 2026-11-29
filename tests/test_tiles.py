"""Laptop tests for src/tiles.py (no Earth Engine calls).

Run from the repo root:  python -m pytest tests -q
"""

import math
import os

import numpy as np
import pandas as pd
import pytest

from src import config
from src import tiles as T

N_FEAT = len(config.ALL_FEATURES)


# ---------------------------------------------------------------------------
# Grid maths
# ---------------------------------------------------------------------------
def test_constants_match_config():
    assert T.TILE_M == 2560
    assert T.TILES_PER_BLOCK == 8
    assert len(T.BANDS_17) == 17
    assert T.BANDS_17[N_FEAT:] == ["label", "sample_type", "block_id"]


def test_col_row_and_bounds():
    assert T.col_row(0, 0) == (0, 0)
    assert T.col_row(2559.9, 2560) == (0, 1)
    assert T.col_row(-1, 5) == (-1, 0)                  # floor, not truncation
    col, row = T.col_row(373_000.0, 4_030_000.0)        # a point in Hunza
    x_min, y_min, x_max, y_max = T.cell_bounds(col, row)
    assert x_min <= 373_000 < x_max and y_min <= 4_030_000 < y_max
    assert (x_max - x_min, y_max - y_min) == (2560, 2560)


def test_cell_transform_is_top_left_and_10m():
    assert T.cell_transform(10, 20) == [10.0, 0.0, 25600.0, 0.0, -10.0, 21 * 2560.0]


def test_tile_id_round_trip_with_underscore_area():
    tid = T.make_tile_id("gilgit_east", 32, 1415)
    assert tid == "gilgit_east_32_1415"
    assert T.parse_tile_id(tid) == ("gilgit_east", 32, 1415)
    assert T.parse_tile_id("shigar_-3_7") == ("shigar", -3, 7)


def test_tile_block_matches_features_block_formula():
    """features.block_image: floor(x / 20480) * 10000 + floor(y / 20480), per pixel.
    Every pixel of a tile must give the tile's block id."""
    for col, row in [(0, 0), (7, 7), (8, 8), (59, 1574), (60, 1575), (145, 1590)]:
        x_min, y_min, x_max, y_max = T.cell_bounds(col, row)
        expected = T.tile_block_id(col, row)
        for x in (x_min + 5, x_max - 5):
            for y in (y_min + 5, y_max - 5):
                bx = math.floor(x / config.BLOCK_SIZE_M)
                by = math.floor(y / config.BLOCK_SIZE_M)
                assert bx * 10000 + by == expected


def test_tile_path():
    p = T.tile_path("/d", 2020, "chitral", "chitral_1_2")
    assert p.replace("\\", "/") == "/d/2020/chitral/chitral_1_2.tif"


# ---------------------------------------------------------------------------
# Cleaning, stats, checks
# ---------------------------------------------------------------------------
def raw_tile(col=59, row=1574, lake=True):
    arr = np.random.default_rng(0).random((17, 256, 256)).astype(np.float32)
    arr[N_FEAT] = 0                       # label
    arr[N_FEAT + 1] = 0                   # sample_type
    if lake:
        arr[N_FEAT, 100:110, 100:110] = 1
        arr[N_FEAT + 1, 100:110, 100:110] = 1
    arr[N_FEAT + 2] = T.tile_block_id(col, row)
    return arr


def test_clean_tile_sentinel_becomes_nan():
    arr = raw_tile()
    arr[0, :5, :] = T.SENTINEL            # cloud gap in B2
    arr[:, :, :3] = T.SENTINEL            # outside the area: all bands empty
    out = T.clean_tile(arr)
    assert np.isnan(out[0, :5, :]).all()
    assert np.isnan(out[:, :, :3]).all()
    assert np.isfinite(out[1, 10:, 10:]).all()


def test_clean_tile_blanks_labels_outside_zone_only():
    arr = raw_tile()
    zone = np.zeros((256, 256))
    zone[:, 128:] = 1                     # right half in the glacier zone
    out = T.clean_tile(arr, zone=zone)
    assert np.isnan(out[N_FEAT, :, :128]).all() and np.isnan(out[N_FEAT + 1, :, :128]).all()
    assert np.isfinite(out[N_FEAT, :, 128:]).all()
    assert np.isfinite(out[:N_FEAT]).all()        # features kept everywhere (U-Net context)
    assert np.isfinite(out[N_FEAT + 2]).all()     # block_id kept


def test_tile_stats():
    out = T.clean_tile(raw_tile(), zone=np.ones((256, 256)))
    assert T.tile_stats(out) == (256 * 256, 100)
    out = T.clean_tile(raw_tile(lake=False), zone=np.zeros((256, 256)))
    assert T.tile_stats(out) == (0, 0)            # nothing scored outside the zone


def test_check_tile_accepts_good_and_rejects_bad():
    arr = T.clean_tile(raw_tile())
    T.check_tile(arr, 59, 1574)
    with pytest.raises(ValueError, match="shape"):
        T.check_tile(arr[:16], 59, 1574)
    with pytest.raises(ValueError, match="block_id"):
        T.check_tile(arr, 70, 1574)               # different block


def test_check_tile_rejects_shifted_transform():
    from rasterio.transform import Affine
    arr = T.clean_tile(raw_tile())
    good = Affine(*T.cell_transform(59, 1574))
    T.check_tile(arr, 59, 1574, transform=good)
    shifted = Affine(10, 0, good.c + 10, 0, -10, good.f)
    with pytest.raises(ValueError, match="off the grid"):
        T.check_tile(arr, 59, 1574, transform=shifted)


def test_geotiff_round_trip(tmp_path):
    arr = T.clean_tile(raw_tile(), zone=np.ones((256, 256)))
    arr[0, 0, 0] = np.nan
    path = str(tmp_path / "2020" / "hunza" / "hunza_59_1574.tif")
    T.write_geotiff(path, arr, 59, 1574)
    assert not os.path.exists(path + ".part")
    back, transform = T.read_tile(path)
    T.check_tile(back, 59, 1574, transform=transform)
    np.testing.assert_array_equal(np.isnan(back), np.isnan(arr))
    np.testing.assert_allclose(back[np.isfinite(back)], arr[np.isfinite(arr)])
    import rasterio
    with rasterio.open(path) as src:
        assert src.crs.to_epsg() == 32643
        assert src.descriptions[N_FEAT] == "label" and src.descriptions[0] == "B2"


def test_change_year_tile_has_14_bands(tmp_path):
    arr = np.random.default_rng(1).random((N_FEAT, 256, 256)).astype(np.float32)
    out = T.clean_tile(arr, with_labels=False)
    T.check_tile(out, 3, 4, with_labels=False)
    path = str(tmp_path / "x.tif")
    T.write_geotiff(path, out, 3, 4, with_labels=False)
    back, _ = T.read_tile(path)
    assert back.shape == (N_FEAT, 256, 256)
    assert T.tile_stats(out, with_labels=False) == (256 * 256, 0)


def test_zone_for_tile_is_a_2_km_circle_on_10_m_pixels():
    # glacier map: 100 m pixels, top-left corner at (0, 25,600); one glacier pixel
    # covering x 12,800-12,900 and y 12,700-12,800
    origin = (0.0, 25600.0)
    g = np.zeros((256, 256), np.uint8)
    g[128, 128] = 1
    z = T.zone_for_tile(g, origin, 5, 4)           # tile x 12,800-15,360, y 10,240-12,800
    # along the glacier's own row (y centre 12,755): its last 10 m pixel is centred at
    # x = 12,895, so the zone ends with the pixel centred at 12,895 + 2,000 = 14,895
    line = z[4]
    last = int((14895 - 5 - 12800) / 10)
    assert line[last] == 1 and line[last + 1] == 0 and line[:last + 1].all()
    # a circle, not a square: 1,900 m east AND 1,900 m south is outside
    assert z[(190 + 9), (190 + 9)] == 0 and z[100, 100] == 1


def test_zone_for_tile_sees_glaciers_in_neighbouring_tiles_and_survives_map_edges():
    origin = (0.0, 25600.0)
    g = np.zeros((256, 256), np.uint8)
    assert T.zone_for_tile(g, origin, 5, 4).max() == 0          # no glacier anywhere
    g[:, 100] = 1                                               # x 10,000-10,100
    z = T.zone_for_tile(g, origin, 4, 4)                        # tile starts at x = 10,240
    assert z[:, 0].all() and z[:, -1].max() == 0                # 2,560 m wide, zone ~1,850 m
    assert T.zone_for_tile(g, origin, 40, 40).max() == 0        # far outside the map


# ---------------------------------------------------------------------------
# Index and threshold sample
# ---------------------------------------------------------------------------
def fake_rows(area, n, col0=0):
    rows = []
    for i in range(n):
        col, row = col0 + i, 1500 + (i * 3) % 40
        rows.append({"tile_id": T.make_tile_id(area, col, row), "area": area, "col": col,
                     "row": row, "block_id": T.tile_block_id(col, row),
                     "n_valid": 100, "n_lake": i % 3})
    return rows


def test_write_index_folds_and_merge(tmp_path):
    path = str(tmp_path / "index.csv")
    idx = T.write_index(fake_rows("hunza", 50) + fake_rows("shigar", 10, 500), path)
    assert list(idx.columns) == T.INDEX_COLUMNS
    assert (idx.loc[idx.area == "shigar", "fold"] == -1).all()
    hunza = idx[idx.area == "hunza"]
    assert hunza["fold"].between(0, config.N_FOLDS - 1).all()
    # same block -> same fold
    assert (hunza.groupby("block_id")["fold"].nunique() == 1).all()
    # exporting chitral later keeps hunza and shigar; re-exporting shigar replaces it
    T.write_index(fake_rows("chitral", 5, 900), path)
    idx2 = T.write_index(fake_rows("shigar", 4, 500), path)
    assert set(idx2.area) == {"hunza", "shigar", "chitral"}
    assert (idx2.area == "shigar").sum() == 4 and (idx2.area == "hunza").sum() == 50


def test_threshold_sample_is_fixed_and_training_only():
    rows = fake_rows("hunza", 400) + fake_rows("gilgit_east", 200, 1000) + fake_rows("chitral", 50, 3000)
    idx = T.assign_folds_for(pd.DataFrame(rows))
    s1 = T.sample_threshold_tiles(idx, per_fold=30)
    s2 = T.sample_threshold_tiles(idx.sample(frac=1, random_state=7), per_fold=30)
    assert s1.equals(s2)                                   # same sample whatever the row order
    assert set(s1.area) <= set(config.TRAIN_AREAS)
    counts = s1.groupby("fold").size()
    sizes = idx[idx.fold >= 0].groupby("fold").size()
    assert (counts == np.minimum(30, sizes.loc[counts.index])).all()


def test_cells_with_folds_lets_the_sample_be_drawn_before_downloading():
    cells = pd.DataFrame([{"tile_id": T.make_tile_id(a, c, r), "area": a, "col": c, "row": r}
                          for a, c0 in (("hunza", 180), ("chitral", 60)) for c in range(c0, c0 + 12)
                          for r in range(1560, 1572)])
    out = T.cells_with_folds(cells)
    assert (out.loc[out.area == "chitral", "fold"] == -1).all()
    assert out.loc[out.area == "hunza", "fold"].between(0, config.N_FOLDS - 1).all()
    assert (out["block_id"] == [T.tile_block_id(c, r) for c, r in zip(out.col, out.row)]).all()
    assert set(T.sample_threshold_tiles(out, per_fold=5).area) == {"hunza"}


# ---------------------------------------------------------------------------
# Tiles vs pixel table
# ---------------------------------------------------------------------------
def tile_and_table(tmp_path, dx=0):
    """A tile, and a 'pixel table' read from it (optionally dx pixels off)."""
    col, row = 59, 1574
    arr = T.clean_tile(raw_tile(col, row))
    path = str(tmp_path / f"hunza_{col}_{row}.tif")
    T.write_geotiff(path, arr, col, row)
    x_min, _, _, y_max = T.cell_bounds(col, row)
    rng = np.random.default_rng(3)
    i, j = rng.integers(5, 250, 60), rng.integers(5, 250, 60)
    df = pd.DataFrame(arr[:, i, j].T, columns=T.BANDS_17)
    df["area"], df["x"], df["y"] = "hunza", x_min + 10 * (j + dx) + 5.0, y_max - 10 * i - 5.0
    return path, df


def test_compare_with_pixel_table_accepts_a_perfect_match(tmp_path):
    path, df = tile_and_table(tmp_path)
    table, n, best = T.compare_with_pixel_table([path], df)
    assert n == 60 and best == (0, 0)
    assert (table["share_equal"] == 1).all() and (table["only_one_empty"] == 0).all()


def test_compare_with_pixel_table_notices_a_one_pixel_shift(tmp_path):
    path, df = tile_and_table(tmp_path, dx=1)
    table, _, best = T.compare_with_pixel_table([path], df)
    assert best == (-1, 0)
    assert table.set_index("band").loc["elevation", "share_equal"] < 0.1


def test_compare_with_pixel_table_notices_a_different_recipe(tmp_path):
    path, df = tile_and_table(tmp_path)
    df["VV"] += 0.5                                  # e.g. other radar images were used
    table, _, best = T.compare_with_pixel_table([path], df)
    t = table.set_index("band")
    assert best == (0, 0) and t.loc["VV", "share_equal"] == 0 and t.loc["B2", "share_equal"] == 1


def test_compare_with_pixel_table_without_points(tmp_path):
    path, df = tile_and_table(tmp_path)
    df["area"] = "chitral"
    assert T.compare_with_pixel_table([path], df)[1] == 0


def test_zone_chunks_cover_the_map_exactly_once():
    for w, h in [(1920, 1664), (256, 256), (300, 10)]:
        seen = np.zeros((h, w), int)
        for i, j, rows, cols in T.zone_chunks(w, h):
            assert rows <= 256 and cols <= 256
            seen[i:i + rows, j:j + cols] += 1
        assert (seen == 1).all()
