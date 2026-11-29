"""Cut study areas into 256 x 256 GeoTIFF tiles (IMPLEMENTATION_PLAN.md 3.7, 6.1).

Owner: Arsalan (DL track).

How it works
------------
1. candidate_cells(area): a 2,560 m grid over the area (Earth Engine
   coveringGrid in EPSG:32643). A cell is kept only if its CENTRE is inside
   features.scoring_region(area) (test areas keep the border gap) and it
   touches features.glacier_zone(area). No lake labels are used.
2. download_tile(...): fetches one cell as an exact 256 x 256 GeoTIFF with
   the 17 contract bands (14 features, label, sample_type, block_id), using a
   fixed crs_transform so every tile lands exactly on the grid. Missing data
   becomes NaN. The file is checked (size, bands, position, block id) and
   written compressed.
3. export_area(...): many tiles in parallel (8 threads), with retries, and it
   SKIPS tiles that already exist, so a Colab disconnect just resumes.
4. write_index(...) -> tiles/<year>/index.csv;
   sample_threshold_tiles(...) -> results/threshold_tiles.csv.

Change years (2019, 2025): the same functions with with_labels=False give
14-band tiles in tiles/<year>/.

Grid maths (pure Python, tested on the laptop):
    col = floor(x / 2560), row = floor(y / 2560)      (metres, EPSG:32643)
    tile_id = f"{area}_{col}_{row}"
    block_id = floor(x / 20480) * 10000 + floor(y / 20480)   (as features.block_image)
"""

from __future__ import annotations

import math
import os
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from src import config

TILE_PX = config.TILE_SIZE                       # 256
TILE_M = TILE_PX * config.SCALE_M                # 2,560 m
TILES_PER_BLOCK = config.BLOCK_SIZE_M // TILE_M  # 8
LABEL_BANDS = ["label", "sample_type", "block_id"]
BANDS_17 = list(config.ALL_FEATURES) + LABEL_BANDS
SENTINEL = -9999.0          # Earth Engine cannot send NaN; we turn this into NaN after download

# Score (and train the U-Net loss) only inside the glacier zone, like Ibad's
# pixel table (which uses updateMask(glacier_zone)). Outside the zone,
# label and sample_type are set to NaN = "not scored"; the 14 features are
# kept so the U-Net still sees the surroundings. To be confirmed with Ibad.
SCORE_ONLY_IN_ZONE = True

INDEX_COLUMNS = ["tile_id", "area", "col", "row", "block_id", "fold", "n_valid", "n_lake"]


# ---------------------------------------------------------------------------
# Grid maths (no Earth Engine needed)
# ---------------------------------------------------------------------------
def col_row(x, y):
    """Grid cell (col, row) that contains the point (x, y) in metres."""
    return math.floor(x / TILE_M), math.floor(y / TILE_M)


def make_tile_id(area, col, row):
    return f"{area}_{int(col)}_{int(row)}"


def parse_tile_id(tile_id):
    """'gilgit_east_32_1415' -> ('gilgit_east', 32, 1415). Area names may contain '_'."""
    area, col, row = tile_id.rsplit("_", 2)
    return area, int(col), int(row)


def cell_bounds(col, row):
    """(x_min, y_min, x_max, y_max) of a cell in metres."""
    x_min, y_min = col * TILE_M, row * TILE_M
    return x_min, y_min, x_min + TILE_M, y_min + TILE_M


def cell_transform(col, row):
    """GDAL/Earth Engine affine transform of a cell: 10 m pixels, top-left corner."""
    x_min, _, _, y_max = cell_bounds(col, row)
    return [float(config.SCALE_M), 0.0, float(x_min), 0.0, -float(config.SCALE_M), float(y_max)]


def tile_block_id(col, row):
    """Block of a tile; identical to features.block_image() for every pixel in it
    (tiles never straddle blocks because 20,480 m = 8 x 2,560 m)."""
    return (math.floor(col / TILES_PER_BLOCK) * 10000) + math.floor(row / TILES_PER_BLOCK)


def tile_path(tiles_dir, year, area, tile_id):
    return os.path.join(tiles_dir, str(year), area, f"{tile_id}.tif")


# ---------------------------------------------------------------------------
# Index and threshold sample (no Earth Engine needed)
# ---------------------------------------------------------------------------
def assign_folds_for(df):
    """fold 0..N_FOLDS-1 for training-area tiles (by block), -1 for test areas."""
    from src.features import assign_folds   # pure numpy; imported late on purpose

    df = df.copy()
    df["fold"] = -1
    train = df["area"].isin(config.TRAIN_AREAS)
    if train.any():
        df.loc[train, "fold"] = assign_folds(df.loc[train, "block_id"].to_numpy())
    return df


def cells_with_folds(cells):
    """Adds block_id and fold to candidate cells (before any tile is downloaded).

    Lets sample_threshold_tiles() draw its sample from ALL candidate cells, so the
    sample never depends on which tiles happened to download first.
    """
    cells = cells.copy()
    cells["block_id"] = [tile_block_id(c, r) for c, r in zip(cells["col"], cells["row"])]
    return assign_folds_for(cells)


def write_index(rows, index_path):
    """Write/refresh tiles/<year>/index.csv.

    Rows of the areas in `rows` replace the old rows of those areas; other
    areas already in the file are kept (so areas can be exported one by one).
    """
    import pandas as pd

    new = assign_folds_for(pd.DataFrame(rows, columns=[c for c in INDEX_COLUMNS if c != "fold"]))
    if os.path.exists(index_path):
        old = pd.read_csv(index_path)
        old = old[~old["area"].isin(new["area"].unique())]
        new = pd.concat([old, new], ignore_index=True)
    new = new[INDEX_COLUMNS].sort_values(["area", "col", "row"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)
    new.to_csv(index_path, index=False)
    return new


def sample_threshold_tiles(index, per_fold=120, seed=None):
    """Fixed random sample of training tiles per fold for choosing cut-offs (plan 3.8).

    Same sample for all 7 models. Uses only training areas (fold >= 0).
    """
    import pandas as pd

    seed = config.SEED if seed is None else seed
    train = index[index["fold"] >= 0]
    parts = []
    for _, group in train.groupby("fold"):
        n = min(per_fold, len(group))
        parts.append(group.sort_values("tile_id").sample(n=n, random_state=seed))
    if not parts:
        return train.iloc[0:0][["tile_id", "area", "fold"]]
    return (pd.concat(parts).sort_values(["fold", "tile_id"])[["tile_id", "area", "fold"]]
            .reset_index(drop=True))


# ---------------------------------------------------------------------------
# Cleaning a downloaded tile (no Earth Engine needed)
# ---------------------------------------------------------------------------
def clean_tile(arr, with_labels=True, zone=None):
    """Turn the raw download into the contract array.

    arr:  (bands, 256, 256) float array straight from Earth Engine
          (17 bands with labels, 14 without), SENTINEL where data is missing.
    zone: optional (256, 256) array, 1 inside the glacier zone. With
          SCORE_ONLY_IN_ZONE, label and sample_type become NaN outside it.
    Returns float32 array with NaN for missing data.
    """
    arr = np.asarray(arr, dtype=np.float32).copy()
    arr[arr <= SENTINEL + 1] = np.nan
    if with_labels and zone is not None and SCORE_ONLY_IN_ZONE:
        outside = ~(np.asarray(zone) == 1)
        n_feat = len(config.ALL_FEATURES)
        arr[n_feat, outside] = np.nan        # label
        arr[n_feat + 1, outside] = np.nan    # sample_type
    return arr


def tile_stats(arr, with_labels=True):
    """n_valid = pixels that are scored (label present); n_lake = lake pixels."""
    if not with_labels:
        feats = arr[: len(config.ALL_FEATURES)]
        return int(np.isfinite(feats).all(axis=0).sum()), 0
    label = arr[len(config.ALL_FEATURES)]
    return int(np.isfinite(label).sum()), int(np.nansum(label == 1))


def check_tile(arr, col, row, with_labels=True, transform=None):
    """Raise ValueError if a tile breaks the contract."""
    n_bands = len(BANDS_17) if with_labels else len(config.ALL_FEATURES)
    if arr.shape != (n_bands, TILE_PX, TILE_PX):
        raise ValueError(f"shape {arr.shape}, expected {(n_bands, TILE_PX, TILE_PX)}")
    if transform is not None:
        expected = cell_transform(col, row)
        got = [transform.a, transform.b, transform.c, transform.d, transform.e, transform.f]
        if not np.allclose(got, expected, atol=1e-6):
            raise ValueError(f"tile is off the grid: transform {got}, expected {expected}")
    if with_labels:
        block = arr[len(config.ALL_FEATURES) + 2]
        vals = np.unique(block[np.isfinite(block)])
        expected_block = tile_block_id(col, row)
        if len(vals) and not (len(vals) == 1 and int(vals[0]) == expected_block):
            raise ValueError(f"block_id band {vals[:5]} != expected {expected_block}")


def write_geotiff(path, arr, col, row, with_labels=True):
    """Write a float32, DEFLATE-compressed GeoTIFF on the cell's grid (atomically)."""
    from rasterio.io import MemoryFile
    from rasterio.transform import Affine

    t = cell_transform(col, row)
    profile = {
        "driver": "GTiff", "dtype": "float32", "count": arr.shape[0],
        "width": TILE_PX, "height": TILE_PX, "crs": config.CRS,
        "transform": Affine(t[0], t[1], t[2], t[3], t[4], t[5]),
        "nodata": float("nan"), "compress": "deflate", "predictor": 3,
        "tiled": True, "blockxsize": TILE_PX, "blockysize": TILE_PX,
    }
    names = BANDS_17 if with_labels else list(config.ALL_FEATURES)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # Built in memory, then written in one go: GDAL's random seeks are slow and
    # fragile on the Google Drive folder that Colab mounts.
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(arr.astype(np.float32))
            for i, name in enumerate(names, start=1):
                dst.set_band_description(i, name)
        data = mem.read()
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def read_tile(path):
    """(array, transform) of a saved tile."""
    import rasterio

    with rasterio.open(path) as src:
        return src.read().astype(np.float32), src.transform


# ---------------------------------------------------------------------------
# Do the tiles match Ibad's pixel table?
# ---------------------------------------------------------------------------
def tile_values_at(arr, col, row, xs, ys, shift=(0, 0)):
    """(bands, n) values of a tile at points (x, y) in metres. Points that fall
    outside the tile (after the shift, in pixels) give NaN."""
    x_min, _, _, y_max = cell_bounds(col, row)
    s = config.SCALE_M
    j = np.floor((np.asarray(xs, float) - x_min) / s).astype(int) + shift[0]
    i = np.floor((y_max - np.asarray(ys, float)) / s).astype(int) + shift[1]
    ok = (i >= 0) & (i < TILE_PX) & (j >= 0) & (j < TILE_PX)
    out = np.full((arr.shape[0], len(j)), np.nan)
    out[:, ok] = arr[:, i[ok], j[ok]]
    return out


def compare_with_pixel_table(paths, pixels, tol=1e-3):
    """Compares saved tiles with pixels_2020.csv at the same places.

    Both were computed in Earth Engine from features.py, so every value should be
    the same. Returns (per-band table, n_points, best_shift). best_shift is the
    pixel offset at which elevation agrees best: it must be (0, 0); anything else
    means the two grids are not aligned.
    """
    import pandas as pd

    bands = [b for b in BANDS_17 if b in pixels.columns]
    idx = [BANDS_17.index(b) for b in bands]
    shifts = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    got = {sh: [] for sh in shifts}
    want = []
    for path in paths:
        arr, _ = read_tile(path)
        area, col, row = parse_tile_id(os.path.splitext(os.path.basename(path))[0])
        x0, y0, x1, y1 = cell_bounds(col, row)
        p = pixels[(pixels["area"] == area) & (pixels["x"] >= x0) & (pixels["x"] < x1)
                   & (pixels["y"] > y0) & (pixels["y"] <= y1)]
        if p.empty:
            continue
        want.append(p[bands].to_numpy(float).T)
        for sh in shifts:
            got[sh].append(tile_values_at(arr, col, row, p["x"], p["y"], sh)[idx])
    if not want:
        return pd.DataFrame(), 0, None
    want = np.concatenate(want, axis=1)
    got = {sh: np.concatenate(v, axis=1) for sh, v in got.items()}
    e = bands.index("elevation")
    score = {sh: np.nanmedian(np.abs(v[e] - want[e])) for sh, v in got.items()}
    best = min(shifts, key=lambda sh: (score[sh], sh != (0, 0)))

    rows = []
    for k, name in enumerate(bands):
        a, b = got[(0, 0)][k], want[k]
        both = np.isfinite(a) & np.isfinite(b)
        d = np.abs(a[both] - b[both])
        limit = tol * np.maximum(1.0, np.abs(b[both]))
        rows.append({"band": name, "n_both": int(both.sum()),
                     "only_one_empty": int((np.isfinite(a) != np.isfinite(b)).sum()),
                     "share_equal": float((d <= limit).mean()) if both.any() else float("nan"),
                     "median_diff": float(np.median(d)) if both.any() else float("nan"),
                     "max_diff": float(d.max()) if both.any() else float("nan")})
    return pd.DataFrame(rows), want.shape[1], best


# ---------------------------------------------------------------------------
# Glacier zone, computed locally from a glacier map (downloaded ONCE per area)
# ---------------------------------------------------------------------------
ZONE_SCALE_M = 100          # features.glacier_zone() draws the glaciers on 100 m pixels
ZONE_ALIGN_M = 12800        # zone-map corners on this grid: a multiple of both 2,560 and 100 m


def zone_for_tile(glacier, origin, col, row):
    """Glacier zone (0/1) for every 10 m pixel of a tile, from the 100 m glacier map.

    glacier: 2-D uint8 array, 1 = glacier; origin: (x0, y1) = top-left corner in metres.
    A pixel is in the zone if a glacier pixel lies within ZONE_BUFFER_M (2 km) of it,
    measured on 10 m pixels. That is what features.glacier_zone() gives when Earth
    Engine evaluates it at 10 m, i.e. what notebook 02 sampled on: checked 30 Nov, all
    32,384 pixels of pixels_2020.csv fall inside this zone. (Measuring the circle on
    100 m pixels, as before, left 247 of them outside.)
    Land outside the map counts as "no glacier".
    """
    from scipy import ndimage

    x0, y1 = origin
    s = config.SCALE_M
    r = config.ZONE_BUFFER_M // s                          # 200 pixels
    x_min, _, _, y_max = cell_bounds(col, row)
    n = TILE_PX + 2 * r                                    # tile plus 2 km on every side
    xs = x_min - r * s + s / 2 + s * np.arange(n)          # pixel-centre x
    ys = y_max + r * s - s / 2 - s * np.arange(n)          # pixel-centre y (top row first)
    gj = np.floor((xs - x0) / ZONE_SCALE_M).astype(int)
    gi = np.floor((y1 - ys) / ZONE_SCALE_M).astype(int)
    ok_j = (gj >= 0) & (gj < glacier.shape[1])
    ok_i = (gi >= 0) & (gi < glacier.shape[0])
    near = np.zeros((n, n), dtype=bool)
    near[np.ix_(ok_i, ok_j)] = glacier[np.ix_(gi[ok_i], gj[ok_j])] == 1
    if not near.any():
        return np.zeros((TILE_PX, TILE_PX), dtype=np.uint8)
    dist = ndimage.distance_transform_edt(~near)
    return (dist[r:-r, r:-r] <= r).astype(np.uint8)


# ---------------------------------------------------------------------------
# Earth Engine parts
# ---------------------------------------------------------------------------
# Speed / quota (29-30 Nov): asking Earth Engine for glacier_zone() at 10 m inside
# every tile request (a circle of 200 pixels around every pixel) made one tile hang
# for >14 min. So prepare_area() fetches, ONCE per area, the two outlines as plain
# coordinates and the glaciers as a small 100 m map; the 2 km zone is then worked
# out locally (zone_for_tile). Tiles need only the 17 data bands (~3 s each).

def zone_chunks(w, h, size=256):
    """(i0, j0, rows, cols) pieces that cover an h x w map exactly once."""
    return [(i, j, min(size, h - i), min(size, w - j))
            for i in range(0, h, size) for j in range(0, w, size)]


def _download_map(image, x0, y1, w, h, threads=8, retries=4, timeout=180):
    """A 0/1 map on 100 m pixels, fetched in 256 x 256 pieces, several at once.

    One big request took 475 s for Hunza (close to the time limit); Earth Engine
    works on small pieces in parallel. A piece that keeps failing raises an error:
    a half-empty map must never be saved, it would silently blank labels.
    """
    from rasterio.io import MemoryFile

    def fetch(chunk):
        i, j, rows, cols = chunk
        last = None
        for attempt in range(retries):
            try:
                url = image.getDownloadURL({
                    "crs": config.CRS, "format": "GEO_TIFF", "dimensions": f"{cols}x{rows}",
                    "crs_transform": [ZONE_SCALE_M, 0, float(x0 + j * ZONE_SCALE_M),
                                      0, -ZONE_SCALE_M, float(y1 - i * ZONE_SCALE_M)]})
                with urllib.request.urlopen(url, timeout=timeout) as resp:
                    data = resp.read()
                with MemoryFile(data) as mem, mem.open() as src:
                    piece = src.read(1)
                if piece.shape != (rows, cols):
                    raise ValueError(f"map piece {piece.shape}, expected {(rows, cols)}")
                return chunk, (piece == 1).astype(np.uint8)
            except Exception as err:
                last = err
                time.sleep(2 ** attempt + random.random())
        raise RuntimeError(f"map piece {chunk} failed: {last}")

    out = np.zeros((h, w), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for (i, j, rows, cols), piece in pool.map(fetch, zone_chunks(w, h)):
            out[i:i + rows, j:j + cols] = piece
    return out


def prepare_area(area, cache_dir=None, verbose=True):
    """Outlines + glacier map for an area, computed once (cached on disk).

    Returns dict: scoring (ee.Geometry), full (ee.Geometry), glacier (uint8 array,
    100 m pixels), origin (x0, y1) = the map's top-left corner.
    """
    import json

    import ee
    from src import features as F

    cache_dir = cache_dir or os.path.join(config.TILES_DIR, "areas")
    geo_path = os.path.join(cache_dir, f"{area}_outlines.json")
    map_path = os.path.join(cache_dir, f"{area}_glacier_{ZONE_SCALE_M}m.npz")

    if os.path.exists(geo_path):
        with open(geo_path) as fh:
            geo = json.load(fh)
    else:
        geo = {"scoring": F.scoring_region(area).getInfo(), "full": F.get_region(area).getInfo()}
        os.makedirs(cache_dir, exist_ok=True)
        with open(geo_path, "w") as fh:
            json.dump(geo, fh)
    scoring, full = ee.Geometry(geo["scoring"]), ee.Geometry(geo["full"])

    if os.path.exists(map_path):
        z = np.load(map_path)
        glacier, origin = z["glacier"], (float(z["x0"]), float(z["y1"]))
    else:
        t0 = time.time()
        ring = full.bounds(maxError=100, proj=ee.Projection(config.CRS)).coordinates().get(0).getInfo()
        xs, ys = [p[0] for p in ring], [p[1] for p in ring]
        # Corners on multiples of ZONE_ALIGN_M (12,800 m = lcm of 2,560 and 100), so the
        # map's 100 m pixels sit exactly on the 100 m grid glacier_zone() is drawn on
        # (and that the pixel table used). The margin is always more than 2 km.
        a = ZONE_ALIGN_M
        x0 = math.floor(min(xs) / a) * a - a
        y1 = math.ceil(max(ys) / a) * a + a
        x1 = math.ceil(max(xs) / a) * a + a
        y0 = math.floor(min(ys) / a) * a - a
        w, h = int((x1 - x0) / ZONE_SCALE_M), int((y1 - y0) / ZONE_SCALE_M)
        # the same glaciers, drawn on the same 100 m grid, as features.glacier_zone()
        outlines = ee.FeatureCollection(config.GLACIERS).filterBounds(full)
        painted = ee.Image(0).paint(outlines, 1).reproject(config.CRS, None, ZONE_SCALE_M).toByte()
        glacier = _download_map(painted, x0, y1, w, h)
        origin = (float(x0), float(y1))
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(map_path, glacier=glacier, x0=x0, y1=y1)
        if verbose:
            print(f"[tiles] {area}: glacier map {w} x {h} at {ZONE_SCALE_M} m "
                  f"({time.time() - t0:.0f} s, saved to {map_path})")
    return {"area": area, "scoring": scoring, "full": full, "glacier": glacier, "origin": origin}


def tile_image(ctx, year, with_labels=True):
    """The Earth Engine image to cut tiles from: the 17 (or 14) contract bands.

    Uses the precomputed outline, so each tile request stays small.
    Identical to feature_stack(area_name): feature_stack(name) uses exactly
    scoring_region(name), which is what ctx["scoring"] holds.
    """
    from src import features as F

    stack = F.feature_stack(ctx["scoring"], *F.season_dates(year), with_labels=with_labels)
    bands = BANDS_17 if with_labels else list(config.ALL_FEATURES)
    return stack.select(bands).toFloat().unmask(SENTINEL, sameFootprint=False)


def candidate_cells(area, ctx=None, tile_scale=4):
    """Grid cells kept for an area, as a DataFrame (col, row, x_min, y_min).

    Kept = centre inside scoring_region(area) AND touches glacier_zone(area).
    """
    import ee
    import pandas as pd
    from src import features as F

    ctx = ctx or prepare_area(area)
    crs = ee.Projection(config.CRS)
    region = ctx["scoring"]
    cells = region.coveringGrid(crs.atScale(TILE_M))

    def centre(f):
        c = f.geometry().centroid(maxError=1, proj=crs)
        xy = c.coordinates()
        return f.set({"cx": xy.get(0), "cy": xy.get(1),
                      "inside": region.contains(c, maxError=1)})

    inside = cells.map(centre).filter(ee.Filter.eq("inside", True))
    zone = F.glacier_zone(ctx["full"])
    touched = zone.reduceRegions(collection=inside, reducer=ee.Reducer.max(),
                                 scale=ZONE_SCALE_M, crs=config.CRS, tileScale=tile_scale)
    kept = touched.filter(ee.Filter.eq("max", 1))
    cols = kept.reduceColumns(ee.Reducer.toList(2), ["cx", "cy"]).get("list").getInfo()

    rows = []
    for cx, cy in cols:
        col, row = col_row(cx, cy)
        # the centre must sit exactly in the middle of its cell, or the grid is shifted
        if abs(cx - (col + 0.5) * TILE_M) > 1 or abs(cy - (row + 0.5) * TILE_M) > 1:
            raise ValueError(f"Grid not aligned to {TILE_M} m: centre ({cx}, {cy}).")
        x_min, y_min, _, _ = cell_bounds(col, row)
        rows.append({"area": area, "col": col, "row": row, "x_min": x_min, "y_min": y_min,
                     "tile_id": make_tile_id(area, col, row)})
    return pd.DataFrame(rows).sort_values(["col", "row"]).reset_index(drop=True)


def _download_bytes(image, col, row, timeout=180):
    url = image.getDownloadURL({
        "crs": config.CRS,
        "crs_transform": cell_transform(col, row),
        "dimensions": f"{TILE_PX}x{TILE_PX}",
        "format": "GEO_TIFF",
    })
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read()


def download_tile(image, ctx, col, row, path, with_labels=True):
    """Download, clean, check and save one tile. Returns (n_valid, n_lake)."""
    from rasterio.io import MemoryFile

    n_bands = len(BANDS_17) if with_labels else len(config.ALL_FEATURES)
    data = _download_bytes(image, col, row)
    with MemoryFile(data) as mem, mem.open() as src:
        raw = src.read()
        transform = src.transform
    if raw.shape[0] != n_bands:
        raise ValueError(f"{ctx['area']} {col},{row}: got {raw.shape[0]} bands, expected {n_bands}")
    zone = zone_for_tile(ctx["glacier"], ctx["origin"], col, row)
    arr = clean_tile(raw, with_labels=with_labels, zone=zone)
    check_tile(arr, col, row, with_labels=with_labels, transform=transform)
    write_geotiff(path, arr, col, row, with_labels=with_labels)
    return tile_stats(arr, with_labels)


def export_area(area, year=None, tiles_dir=None, with_labels=True, limit=None,
                seed=None, threads=8, retries=3, cells=None, ctx=None, verbose=True):
    """Download all (or `limit` random) kept tiles of an area. Resumable.

    Returns (rows for index.csv, list of failed tile ids).
    """
    year = config.TRAIN_YEAR if year is None else year
    tiles_dir = tiles_dir or config.TILES_DIR
    seed = config.SEED if seed is None else seed

    ctx = ctx or prepare_area(area, cache_dir=os.path.join(tiles_dir, "areas"), verbose=verbose)
    if cells is None:
        cells = candidate_cells(area, ctx=ctx)
    if verbose:
        print(f"[tiles] {area} {year}: {len(cells)} cells kept")
    if limit is not None and limit < len(cells):
        cells = cells.sample(n=limit, random_state=seed).sort_values(["col", "row"])

    image = tile_image(ctx, year, with_labels=with_labels)
    rows, failed = [], []

    def one(c):
        path = tile_path(tiles_dir, year, area, c.tile_id)
        if os.path.exists(path):                      # resume: keep good tiles
            try:
                arr, transform = read_tile(path)
                check_tile(arr, c.col, c.row, with_labels=with_labels, transform=transform)
                return c, tile_stats(arr, with_labels), "kept"
            except Exception:
                os.remove(path)                       # broken file: fetch again
        last = None
        for attempt in range(retries):
            try:
                return c, download_tile(image, ctx, c.col, c.row, path, with_labels), "new"
            except Exception as err:                  # network / EE hiccup: wait and retry
                last = err
                time.sleep(2 ** attempt + random.random())
        raise RuntimeError(f"{c.tile_id}: {last}")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(one, c) for c in cells.itertuples()]
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                c, (n_valid, n_lake), _ = fut.result()
                rows.append({"tile_id": c.tile_id, "area": area, "col": c.col, "row": c.row,
                             "block_id": tile_block_id(c.col, c.row),
                             "n_valid": n_valid, "n_lake": n_lake})
            except Exception as err:
                failed.append(str(err).split(":")[0])
                if verbose:
                    print(f"[tiles] FAILED {err}")
            if verbose and (i % 25 == 0 or i == len(futures)):
                rate = (time.time() - t0) / i
                print(f"[tiles] {area}: {i}/{len(futures)} done, {rate:.1f} s/tile, "
                      f"{len(failed)} failed")
    return rows, failed
