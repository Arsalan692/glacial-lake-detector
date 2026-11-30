"""Shared scoring for every model (IMPLEMENTATION_PLAN.md sections 3.8 and 6.4).

Owner: Arsalan (DL track). Every model, classic ML or U-Net, is scored here in
exactly the same way, so the comparison is fair.

What it measures
----------------
1. Pixel scores: precision, recall, F1, IoU, summed over all tiles of an area.
   Reported twice (agreed 28 Nov):
     strict = every valid pixel,
     fair   = pixels tagged sample_type 4 (river / non-glacial water) left out.
2. Lake-level detection: each true lake (connected group of label pixels) is
   "found" if >= 50 % of its pixels are predicted lake. Tiles are first put
   back together into one mosaic per area, so a lake cut by a tile edge is
   still counted as ONE lake. Detection rate per size bin.
3. False alarms by type: share of shadow / ice_snow / river pixels called lake.
4. Transfer gap, McNemar test (lake level), bootstrap confidence intervals.
5. ThresholdSearch: picks the probability cut-off with the best F1 from pooled
   out-of-fold predictions (used by both tracks, section 3.8).

Conventions (from the tile and prediction contracts, sections 3.7 / 3.8)
------------------------------------------------------------------------
pred   uint8: 1 = lake, 0 = not lake, 255 = no data
label  uint8/float: 1 = lake, 0 = not lake (NaN = no data)
sample_type: 0 other, 1 lake, 2 shadow, 3 ice_snow, 4 river

The core functions work on numpy arrays only (easy to test). The file
helpers at the bottom (load_area, score_model_area) read GeoTIFFs with
rasterio, which is imported only when they are used.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, stats

from src import config

NODATA = 255
RIVER = 4
SIZE_BIN_NAMES = ["tiny", "small", "medium", "large"]
PIXEL_AREA_M2 = config.SCALE_M * config.SCALE_M        # 100 m² at 10 m
FALSE_ALARM_TYPES = {2: "shadow", 3: "ice_snow", 4: "river"}


# ---------------------------------------------------------------------------
# Masks and pixel scores
# ---------------------------------------------------------------------------
def valid_mask(pred, label, sample_type=None, exclude_types=()):
    """Pixels that count: prediction and label both present, and (optionally)
    not of an excluded sample_type (e.g. RIVER for the 'fair' score)."""
    pred = np.asarray(pred)
    label = np.asarray(label)
    mask = (pred != NODATA) & np.isfinite(label.astype(float))
    if sample_type is not None and len(exclude_types) > 0:
        mask &= ~np.isin(np.asarray(sample_type), list(exclude_types))
    return mask


def confusion_counts(pred, label, mask=None):
    """True/false positives/negatives as plain ints."""
    pred = np.asarray(pred)
    label = np.asarray(label)
    if mask is None:
        mask = valid_mask(pred, label)
    p = (pred == 1) & mask
    t = (label == 1) & mask
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t & mask))
    tn = int(np.count_nonzero(mask)) - tp - fp - fn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def add_counts(*counts):
    """Sum several confusion-count dicts."""
    total = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for c in counts:
        for k in total:
            total[k] += int(c[k])
    return total


def _div(a, b):
    return float(a) / float(b) if b else float("nan")


def pixel_scores(counts, pixel_area_m2=PIXEL_AREA_M2):
    """Precision, recall, F1, IoU and false alarms per km² from confusion counts.

    F1  = 2TP / (2TP + FP + FN)
    IoU = TP / (TP + FP + FN)
    scored_km2    = all valid pixels (tp + fp + fn + tn), in km²
    fa_m2_per_km2 = false-alarm area: m² wrongly called lake per km² of scored land
                    (e.g. 50 means 50 m² of fake lake in every km²)

    precision / F1 / IoU depend on how many lakes an area has; recall and
    fa_m2_per_km2 do not (plan section 3.8), so the transfer headline uses them.
    A score is NaN when it is undefined (e.g. no lake predicted at all gives
    NaN precision), never silently 0 or 1.
    """
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts.get("tn", 0)
    scored_km2 = (tp + fp + fn + tn) * pixel_area_m2 / 1e6
    return {
        "precision": _div(tp, tp + fp),
        "recall": _div(tp, tp + fn),
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "iou": _div(tp, tp + fp + fn),
        "scored_km2": scored_km2,
        "fa_m2_per_km2": _div(fp * pixel_area_m2, scored_km2),
    }


def transfer_gap(score_same, score_new):
    """Score on Shigar (same range) minus score on Chitral (new range).

    Works for any score (F1, recall, detection rate, false alarms). For scores
    where higher is better, a smaller gap = the model transfers better.
    """
    return float(score_same) - float(score_new)


# ---------------------------------------------------------------------------
# Threshold search on pooled out-of-fold probabilities (section 3.8)
# ---------------------------------------------------------------------------
class ThresholdSearch:
    """Find the probability cut-off with the best F1 without keeping all pixels.

    Feed it tile after tile with update(); it keeps only two histograms
    (lake / not-lake probabilities), so millions of pixels use little memory.

        ts = ThresholdSearch()
        for prob, label, mask in tiles_of_held_out_folds:
            ts.update(prob, label, mask)
        thr, f1 = ts.best()
    """

    def __init__(self, n_bins=200, n_top=80):
        # Even steps, plus n_top ever finer steps above the last one (0.995 ... 0.9999995).
        # Models trained on a 50/50 table are so sure of themselves that on real land, where
        # lakes are rare, the best cut-off can lie above 0.995 (fix 30 Nov: XGBoost and LightGBM
        # were stuck at 0.995). Only new candidates were added; no old one was moved.
        # The new ones are exact in 32 bits, like the probabilities they are compared with.
        even = np.linspace(0.0, 1.0, n_bins + 1)
        top = 1.0 - (1.0 / n_bins) * 10.0 ** (-np.arange(1, n_top + 1) / 20.0)
        top = np.unique(top.astype(np.float32)).astype(float)
        self.edges = np.concatenate([even[:-1], top[(top > even[-2]) & (top < 1.0)], [1.0]])
        self.n_bins = len(self.edges) - 1
        self.pos = np.zeros(self.n_bins, dtype=np.int64)
        self.neg = np.zeros(self.n_bins, dtype=np.int64)

    @property
    def highest(self):
        """The highest cut-off that can be chosen; a best cut-off equal to it may be stuck there."""
        return float(self.edges[-2])

    def update(self, prob, label, mask=None):
        prob = np.asarray(prob, dtype=float)
        label = np.asarray(label)
        # Empty pixels (NaN probability or label) are ALWAYS dropped, also when the
        # caller passes its own mask; otherwise a NaN probability would land in the
        # top bin and count as a confident "lake" (fix 29 Nov, review #2).
        valid = np.isfinite(prob) & np.isfinite(label.astype(float))
        mask = valid if mask is None else (np.asarray(mask, dtype=bool) & valid)
        p = np.clip(prob[mask], 0.0, 1.0)
        t = label[mask] == 1
        # bin i holds edges[i] <= p < edges[i+1], so "p >= threshold edges[i]"
        # is exactly "bins i and above" (no floating-point disagreement at edges)
        idx = np.clip(np.searchsorted(self.edges, p, side="right") - 1, 0, self.n_bins - 1)
        self.pos += np.bincount(idx[t], minlength=self.n_bins)
        self.neg += np.bincount(idx[~t], minlength=self.n_bins)

    def curve(self):
        """F1 for every candidate threshold (pixel is lake if prob >= threshold)."""
        tp = np.cumsum(self.pos[::-1])[::-1]      # positives with prob >= edge
        fp = np.cumsum(self.neg[::-1])[::-1]
        fn = self.pos.sum() - tp
        denom = 2 * tp + fp + fn
        f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), np.nan)
        return self.edges[:-1], f1

    def best(self):
        thresholds, f1 = self.curve()
        if np.all(np.isnan(f1)):
            return float("nan"), float("nan")
        i = int(np.nanargmax(f1))
        return float(thresholds[i]), float(f1[i])


# ---------------------------------------------------------------------------
# Mosaics: put tiles back on their grid (so edge lakes stay whole)
# ---------------------------------------------------------------------------
def mosaic(tiles, tile_size=None, fill=NODATA, dtype=None):
    """Place tiles on one array using their (col, row) grid position.

    tiles: dict {(col, row): 2-D array of shape (tile_size, tile_size)}
    col grows to the east, row grows to the NORTH (row = floor(y / 2560)),
    while array rows grow downwards, so the highest row goes on top.
    Missing cells are filled with `fill`.
    Returns (array, (min_col, max_row)) so a pixel can be mapped back.
    """
    if not tiles:
        raise ValueError("No tiles given.")
    tile_size = tile_size or config.TILE_SIZE
    cols = [c for c, _ in tiles]
    rows = [r for _, r in tiles]
    min_col, max_col, min_row, max_row = min(cols), max(cols), min(rows), max(rows)
    first = next(iter(tiles.values()))
    dtype = dtype or first.dtype
    out = np.full(((max_row - min_row + 1) * tile_size,
                   (max_col - min_col + 1) * tile_size), fill, dtype=dtype)
    for (c, r), arr in tiles.items():
        if arr.shape != (tile_size, tile_size):
            raise ValueError(f"Tile {(c, r)} has shape {arr.shape}, expected {(tile_size, tile_size)}.")
        y0 = (max_row - r) * tile_size
        x0 = (c - min_col) * tile_size
        out[y0:y0 + tile_size, x0:x0 + tile_size] = arr
    return out, (min_col, max_row)


# ---------------------------------------------------------------------------
# Lake-level detection
# ---------------------------------------------------------------------------
_EIGHT = np.ones((3, 3), dtype=bool)


def size_bin(area_m2, bins=None, names=None):
    """Name of the size bin for each lake area (config.LAKE_SIZE_BINS_M2)."""
    bins = bins or config.LAKE_SIZE_BINS_M2
    names = names or SIZE_BIN_NAMES
    idx = np.digitize(np.asarray(area_m2, dtype=float), bins[1:-1], right=False)
    return np.asarray(names, dtype=object)[idx]


def lake_table(label, pred, min_frac=0.5, pixel_area_m2=PIXEL_AREA_M2, bins=None,
               block=None):
    """One row per true lake: id, pixels, area, share found, found?, size bin.

    label, pred: same-shape 2-D arrays (usually area mosaics).
    block: optional same-shape array of block ids; each lake then gets the
           block of its centre pixel (for the block bootstrap of detection rate).
    A lake pixel with pred == NODATA counts as NOT found (we cannot claim it).
    Lakes are 8-connected groups of label == 1.
    """
    import pandas as pd

    label = np.asarray(label)
    pred = np.asarray(pred)
    lakes, n = ndimage.label(label == 1, structure=_EIGHT)
    if n == 0:
        return pd.DataFrame(columns=["lake_id", "n_px", "area_m2", "frac_found",
                                     "found", "size_bin", "block"])
    ids = np.arange(1, n + 1)
    n_px = ndimage.sum(np.ones_like(lakes), lakes, ids).astype(int)
    n_hit = ndimage.sum((pred == 1).astype(np.int64), lakes, ids).astype(int)
    frac = n_hit / n_px
    area = n_px * pixel_area_m2
    table = pd.DataFrame({
        "lake_id": ids,
        "n_px": n_px,
        "area_m2": area,
        "frac_found": frac,
        "found": frac >= min_frac,
        "size_bin": size_bin(area, bins),
    })
    if block is not None:
        centres = ndimage.center_of_mass(np.ones_like(lakes), lakes, ids)
        block = np.asarray(block)
        table["block"] = [block[int(round(r)), int(round(c))] for r, c in centres]
    return table


def detection_by_size(lakes, names=None):
    """Detection rate per size bin (and overall) from lake_table()."""
    import pandas as pd

    names = names or SIZE_BIN_NAMES
    rows = []
    for name in list(names) + ["all"]:
        sub = lakes if name == "all" else lakes[lakes["size_bin"] == name]
        n = len(sub)
        found = int(sub["found"].sum()) if n else 0
        rows.append({"size_bin": name, "n_lakes": n, "n_found": found,
                     "detection_rate": _div(found, n)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# False alarms by type
# ---------------------------------------------------------------------------
def false_alarm_counts(pred, sample_type, mask=None):
    """For shadow / ice_snow / river pixels: how many exist, how many were called lake."""
    pred = np.asarray(pred)
    sample_type = np.asarray(sample_type)
    if mask is None:
        mask = pred != NODATA
    out = {}
    for code, name in FALSE_ALARM_TYPES.items():
        sel = mask & (sample_type == code)
        out[name] = {"n_px": int(np.count_nonzero(sel)),
                     "n_called_lake": int(np.count_nonzero(sel & (pred == 1)))}
    return out


def false_alarm_rates(counts):
    """Share of each tricky type wrongly called lake, from false_alarm_counts()."""
    return {k: _div(v["n_called_lake"], v["n_px"]) for k, v in counts.items()}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def mcnemar_lakes(found_a, found_b):
    """McNemar test on lake-level found / not found for two models (same lakes).

    Only lakes where the models disagree matter:
      b = found by A only, c = found by B only.
    Uses the exact binomial test (safe for small counts).
    Returns b, c and the two-sided p-value. Pixel-level McNemar is NOT used:
    with millions of correlated pixels every difference looks significant.
    """
    a = np.asarray(found_a, dtype=bool)
    b_ = np.asarray(found_b, dtype=bool)
    if a.shape != b_.shape:
        raise ValueError("Both models must be scored on the same lakes.")
    b = int(np.count_nonzero(a & ~b_))
    c = int(np.count_nonzero(~a & b_))
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return {"only_a": b, "only_b": c, "p_value": p}


def bootstrap_f1(group_counts, n_boot=1000, seed=None, ci=0.95):
    """Confidence interval for F1 by resampling whole groups (blocks or tiles).

    group_counts: list of confusion-count dicts, one per block (or tile).
    Resampling whole blocks respects spatial correlation better than pixels.
    Returns point estimate and (low, high).
    """
    seed = config.SEED if seed is None else seed
    arr = np.array([[g["tp"], g["fp"], g["fn"]] for g in group_counts], dtype=float)
    if len(arr) == 0:
        return {"f1": float("nan"), "low": float("nan"), "high": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    sums = arr[idx].sum(axis=1)                       # (n_boot, 3)
    tp, fp, fn = sums[:, 0], sums[:, 1], sums[:, 2]
    denom = 2 * tp + fp + fn
    f1s = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), np.nan)
    total = arr.sum(axis=0)
    point = _div(2 * total[0], 2 * total[0] + total[1] + total[2])
    alpha = (1 - ci) / 2
    low, high = np.nanquantile(f1s, [alpha, 1 - alpha])
    return {"f1": point, "low": float(low), "high": float(high)}


def bootstrap_detection(lakes, n_boot=1000, seed=None, ci=0.95):
    """Confidence interval for the lake detection rate, resampling whole blocks.

    lakes: lake_table() output with a 'block' column.
    """
    seed = config.SEED if seed is None else seed
    if len(lakes) == 0:
        return {"detection_rate": float("nan"), "low": float("nan"), "high": float("nan")}
    per_block = lakes.groupby("block")["found"].agg(["sum", "count"]).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_block), size=(n_boot, len(per_block)))
    sums = per_block[idx].sum(axis=1)                 # (n_boot, 2): found, lakes
    rates = sums[:, 0] / sums[:, 1]
    alpha = (1 - ci) / 2
    low, high = np.quantile(rates, [alpha, 1 - alpha])
    point = per_block[:, 0].sum() / per_block[:, 1].sum()
    return {"detection_rate": float(point), "low": float(low), "high": float(high)}


# ---------------------------------------------------------------------------
# File helpers (GeoTIFF tiles and predictions on Drive)
# ---------------------------------------------------------------------------
# Tile band order (section 3.7): 14 features, then label, sample_type, block_id.
BAND_LABEL = len(config.ALL_FEATURES) + 1          # 1-based rasterio index (15)
BAND_SAMPLE_TYPE = BAND_LABEL + 1                  # 16
BAND_BLOCK_ID = BAND_LABEL + 2                     # 17


def load_area(index, area, model, tiles_dir=None, pred_dir=None, year=2020, exclusions=None):
    """Read label, sample_type, block_id and prediction for every tile of an area.

    index: DataFrame of tiles/<year>/index.csv.
    exclusions: wrong-label outlines; None = src/label_exclusions.json, [] = none.
    Pixels inside them get label NaN, so no score (strict or fair) counts them.
    Returns dict {(col, row): {"label", "sample_type", "block_id", "pred"}}.
    Tiles without a prediction file are reported, not silently skipped.
    """
    import os
    import rasterio

    from src.dataset import exclusion_mask, load_exclusions

    tiles_dir = tiles_dir or config.TILES_DIR
    pred_dir = pred_dir or config.PRED_DIR
    exclusions = load_exclusions() if exclusions is None else exclusions
    rows = index[index["area"] == area]
    out, missing = {}, []
    for r in rows.itertuples():
        tile_path = os.path.join(tiles_dir, str(year), area, f"{r.tile_id}.tif")
        pred_path = os.path.join(pred_dir, model, area, f"{r.tile_id}.tif")
        if not os.path.exists(pred_path):
            missing.append(r.tile_id)
            continue
        with rasterio.open(tile_path) as src:
            label = src.read(BAND_LABEL)
            stype = src.read(BAND_SAMPLE_TYPE)
            block = src.read(BAND_BLOCK_ID)
        if exclusions:                       # wrong labels: not scored at all (NaN)
            bad = exclusion_mask(exclusions, int(r.col), int(r.row))
            label, stype = label.astype(np.float32), stype.astype(np.float32)
            label[bad], stype[bad] = np.nan, np.nan
        with rasterio.open(pred_path) as src:
            pred = src.read(1)
        out[(int(r.col), int(r.row))] = {
            "label": label, "sample_type": stype, "block_id": block, "pred": pred,
            "tile_id": r.tile_id, "block": int(r.block_id),
        }
    if missing:
        print(f"[metrics] {model}/{area}: {len(missing)} tiles have no prediction "
              f"(e.g. {missing[:3]}) — they are left out.")
    return out


def score_tiles(tiles, min_frac=0.5):
    """All scores for one model in one area, from load_area() output.

    Returns a dict with strict + fair pixel scores, per-block counts (for the
    bootstrap), the lake table, detection by size and false-alarm rates.
    """
    strict_counts, fair_counts = [], []
    per_block = {}
    fa_total = {name: {"n_px": 0, "n_called_lake": 0} for name in FALSE_ALARM_TYPES.values()}
    for t in tiles.values():
        m_strict = valid_mask(t["pred"], t["label"])
        m_fair = valid_mask(t["pred"], t["label"], t["sample_type"], exclude_types=(RIVER,))
        cs = confusion_counts(t["pred"], t["label"], m_strict)
        cf = confusion_counts(t["pred"], t["label"], m_fair)
        strict_counts.append(cs)
        fair_counts.append(cf)
        per_block[t["block"]] = add_counts(per_block.get(t["block"], {"tp": 0, "fp": 0, "fn": 0, "tn": 0}), cs)
        for name, v in false_alarm_counts(t["pred"], t["sample_type"], m_strict).items():
            fa_total[name]["n_px"] += v["n_px"]
            fa_total[name]["n_called_lake"] += v["n_called_lake"]

    label_mos, _ = mosaic({k: np.where(np.isfinite(v["label"].astype(float)), v["label"], 0).astype(np.uint8)
                           for k, v in tiles.items()}, fill=0)
    pred_mos, _ = mosaic({k: v["pred"] for k, v in tiles.items()}, fill=NODATA)
    block_mos, _ = mosaic({k: np.full(v["pred"].shape, v["block"], dtype=np.int64)
                           for k, v in tiles.items()}, fill=-1)
    lakes = lake_table(label_mos, pred_mos, min_frac=min_frac, block=block_mos)

    strict = add_counts(*strict_counts)
    fair = add_counts(*fair_counts)
    return {
        "strict": {**strict, **pixel_scores(strict)},
        "fair": {**fair, **pixel_scores(fair)},
        "block_counts": per_block,
        "f1_ci": bootstrap_f1(list(per_block.values())),
        "lakes": lakes,
        "detection_by_size": detection_by_size(lakes),
        "detection_ci": bootstrap_detection(lakes),
        "false_alarm_rates": false_alarm_rates(fa_total),
    }
