"""Feeds tiles to the U-Net (IMPLEMENTATION_PLAN.md 6.2).

Owner: Arsalan (DL track).

1. build_cache() reads every training tile ONCE and stores the numbers in two big
   files on Colab's fast local disk. Decompressing 2,445 GeoTIFFs in every training
   round would take most of the time.
2. norm_stats() gets each clue's mean and spread from the TRAINING tiles of a run
   only, so nothing leaks from its validation folds.
3. TileDataset gives the U-Net one tile at a time:
       x     (C, 256, 256)  the clues, normalised; empty pixels are 0
       y     (1, 256, 256)  1 = lake, 0 = not lake
       mask  (1, 256, 256)  1 = counts in the loss, 0 = ignored (outside the area or
                            the glacier zone, or a label the team excluded)

Wrong labels: src/label_exclusions.json lists outlines whose pixels are ignored
(team decision 30 Nov 2026: HKH-PK-2020 polygon 564 in Chitral, a snowy slope).
The same file is used by preprocess.load_pixels and metrics.load_area.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src import config

N_FEAT = len(config.ALL_FEATURES)                    # 14
LABEL_BAND = N_FEAT                                  # position of 'label' in a 17-band tile
PX = config.TILE_SIZE                                # 256
IGNORE = 255                                         # label value for "do not use this pixel"
CLIP = 10.0                                          # normalised clues are cut to +/- 10 spreads

# Fixed units (NOT learned from data), so that the numbers fit into 16-bit storage.
UNIT = np.array([{"elevation": 1000.0, "slope": 10.0, "hillshade": 100.0, "VV": 10.0, "VH": 10.0}.get(f, 1.0)
                 for f in config.ALL_FEATURES], dtype=np.float32)
EXCLUSIONS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_exclusions.json")


# ---------------------------------------------------------------------------
# Wrong labels (src/label_exclusions.json, agreed 30 Nov 2026)
# ---------------------------------------------------------------------------
def load_exclusions(path=None):
    """Outlines to ignore: [{"name": ..., "ring": [[x, y], ...]}, ...] in EPSG:32643."""
    path = path or EXCLUSIONS_FILE
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def exclusion_mask(exclusions, col, row):
    """(256, 256) bool: pixels of a tile that lie inside an excluded outline."""
    from src.tiles import cell_bounds, cell_transform

    out = np.zeros((PX, PX), dtype=bool)
    x0, y0, x1, y1 = cell_bounds(col, row)
    hits = []
    for e in exclusions:
        xy = np.asarray(e["ring"], dtype=float)
        if xy[:, 0].max() > x0 and xy[:, 0].min() < x1 and xy[:, 1].max() > y0 and xy[:, 1].min() < y1:
            hits.append({"type": "Polygon", "coordinates": [xy.tolist()]})
    if hits:
        from rasterio.features import rasterize
        from rasterio.transform import Affine

        out = rasterize(hits, out_shape=(PX, PX), transform=Affine(*cell_transform(col, row)), fill=0,
                        default_value=1, dtype="uint8").astype(bool)
    return out


# ---------------------------------------------------------------------------
# Tile -> arrays
# ---------------------------------------------------------------------------
def tile_to_arrays(arr, exclusions=(), col=None, row=None):
    """A tile as read from disk -> (clues in fixed units, labels 0 / 1 / IGNORE)."""
    x = arr[:N_FEAT] / UNIT[:, None, None]
    if arr.shape[0] <= N_FEAT:
        return x, None
    label = arr[LABEL_BAND]
    y = np.where(np.isfinite(label), (label == 1).astype(np.uint8), IGNORE).astype(np.uint8)
    if exclusions:
        y[exclusion_mask(exclusions, col, row)] = IGNORE
    return x, y


def normalise(x, stats):
    """Clues in fixed units -> model input: mean 0, spread 1, cut at +/- CLIP, empty = 0."""
    mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
    x = np.clip((x.astype(np.float32) - mean) / std, -CLIP, CLIP)
    return np.nan_to_num(x, nan=0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# The cache: every tile read once, kept on the fast local disk
# ---------------------------------------------------------------------------
class Cache:
    """Opens what build_cache() wrote. `rows` is the index table, in storage order."""

    def __init__(self, folder):
        import pandas as pd

        self.folder = folder
        self.rows = pd.read_csv(os.path.join(folder, "rows.csv"))
        self._x = self._y = None

    def __getstate__(self):                          # each DataLoader worker opens the files itself
        return {**self.__dict__, "_x": None, "_y": None}

    @property
    def x(self):
        if self._x is None:
            self._x = np.load(os.path.join(self.folder, "x.npy"), mmap_mode="r")
        return self._x

    @property
    def y(self):
        if self._y is None:
            self._y = np.load(os.path.join(self.folder, "y.npy"), mmap_mode="r")
        return self._y

    def positions(self, folds):
        """Storage positions of all tiles in the given folds."""
        return np.flatnonzero(self.rows["fold"].isin(list(folds)).to_numpy())


def build_cache(index, folder, tiles_dir=None, year=None, exclusions=None, threads=16, verbose=True):
    """Read every tile in `index` and store it in `folder`. Reused if it is already complete.

    Any tile that cannot be read is an error: training must not quietly lose data.
    """
    from src.tiles import read_tile, tile_path

    tiles_dir = tiles_dir or config.TILES_DIR
    year = config.TRAIN_YEAR if year is None else year
    exclusions = load_exclusions() if exclusions is None else exclusions
    index = index.reset_index(drop=True)
    stamp = {"tiles": index["tile_id"].tolist(), "folds": index["fold"].astype(int).tolist(),
             "exclusions": exclusions, "year": year}
    done = os.path.join(folder, "done.json")
    if os.path.exists(done):
        with open(done, encoding="utf-8") as fh:
            if json.load(fh) == json.loads(json.dumps(stamp)):
                if verbose:
                    print(f"[cache] {len(index)} tiles already in {folder}")
                return Cache(folder)
        os.remove(done)

    os.makedirs(folder, exist_ok=True)
    x = np.lib.format.open_memmap(os.path.join(folder, "x.npy"), mode="w+", dtype=np.float16,
                                  shape=(len(index), N_FEAT, PX, PX))
    y = np.lib.format.open_memmap(os.path.join(folder, "y.npy"), mode="w+", dtype=np.uint8,
                                  shape=(len(index), PX, PX))

    def one(k):
        r = index.iloc[k]
        arr, _ = read_tile(tile_path(tiles_dir, year, r["area"], r["tile_id"]))
        x[k], y[k] = tile_to_arrays(arr, exclusions, int(r["col"]), int(r["row"]))
        return k

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for n, _ in enumerate(pool.map(one, range(len(index))), start=1):
            if verbose and (n % 250 == 0 or n == len(index)):
                print(f"[cache] {n}/{len(index)} tiles read")
    x.flush()
    y.flush()
    del x, y
    index.to_csv(os.path.join(folder, "rows.csv"), index=False)
    with open(done, "w", encoding="utf-8") as fh:
        json.dump(stamp, fh)
    return Cache(folder)


def norm_stats(cache, positions, channels=None):
    """Mean and spread of every clue over the non-empty pixels of the given tiles."""
    channels = list(range(N_FEAT)) if channels is None else list(channels)
    n, s, ss = (np.zeros(len(channels)) for _ in range(3))
    for k in positions:
        a = np.asarray(cache.x[k])[channels].astype(np.float64)
        ok = np.isfinite(a)
        a = np.where(ok, a, 0.0)
        n += ok.sum(axis=(1, 2))
        s += a.sum(axis=(1, 2))
        ss += (a * a).sum(axis=(1, 2))
    if (n == 0).any():
        raise ValueError("A clue is empty in every tile.")
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-12))
    return {"channels": channels, "mean": mean.tolist(), "std": std.tolist(), "n_tiles": len(positions)}


# ---------------------------------------------------------------------------
# What the U-Net sees
# ---------------------------------------------------------------------------
class TileDataset:
    """One item = one tile. train=True adds the same random flip/rotation to x, y and mask."""

    def __init__(self, cache, positions, stats, train=False):
        self.cache, self.positions, self.stats, self.train = cache, np.asarray(positions), stats, train

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        import torch

        k = int(self.positions[i])
        x = torch.from_numpy(normalise(np.asarray(self.cache.x[k])[self.stats["channels"]], self.stats))
        label = torch.from_numpy(np.array(self.cache.y[k]))[None]
        if self.train:
            # torch's random numbers differ per loader worker and per epoch (a numpy
            # generator kept on the dataset would repeat itself in every worker).
            turn, flip = int(torch.randint(4, (1,))), bool(torch.randint(2, (1,)))
            x, label = torch.rot90(x, turn, (1, 2)), torch.rot90(label, turn, (1, 2))
            if flip:
                x, label = torch.flip(x, (2,)), torch.flip(label, (2,))
        mask = (label != IGNORE).float()
        return {"x": x.contiguous(), "y": (label == 1).float().contiguous(), "mask": mask.contiguous()}


def lake_sampler(cache, positions, num_samples, lake_share=0.5, seed=None):
    """Draws tiles with lakes about half the time (only about 1 training tile in 9 has one)."""
    import torch
    from torch.utils.data import WeightedRandomSampler

    lake = cache.rows["n_lake"].to_numpy()[positions] > 0
    n1, n0 = int(lake.sum()), int((~lake).sum())
    w = np.ones(len(lake)) if n1 == 0 or n0 == 0 else np.where(lake, lake_share / n1, (1 - lake_share) / n0)
    gen = torch.Generator().manual_seed(config.SEED if seed is None else seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples, replacement=True, generator=gen)
