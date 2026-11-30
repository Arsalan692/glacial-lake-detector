"""Scores every model on the test tiles (notebook 08, IMPLEMENTATION_PLAN.md 3.8 and 6.4).

Owner: Arsalan (DL track). Uses the measures of src/metrics.py; what is new here is that
whole areas fit into memory (a full mosaic of Chitral would need about 500 million pixels).

Fairness rules
- Every model is scored on exactly the same pixels: the scored land of each test tile.
  A pixel a model left empty (255) counts as "not lake".
- A model without a prediction for EVERY tile of an area is not scored there.
- Wrong labels: every score is computed for three label versions, so that nobody can say
  we picked the one that looks nicest:
      original   HKH-PK-2020 as published
      agreed     without src/label_exclusions.json (team decision)
      proposed   also without src/label_exclusions_proposed.json (terrain and image scan of
                 all labels in all test areas, 30 Nov)
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src import config, metrics as M
from src.dataset import EXCLUSIONS_FILE, exclusion_mask, load_exclusions
from src.tiles import tile_block_id, tile_path

PX = config.TILE_SIZE
IGNORE = 255
PROPOSED_FILE = EXCLUSIONS_FILE.replace(".json", "_proposed.json")
VERSIONS = ("original", "agreed", "proposed")


def exclusions_of(version):
    agreed = load_exclusions()
    return {"original": [], "agreed": agreed, "proposed": agreed + load_exclusions(PROPOSED_FILE)}[version]


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
class Truth:
    """The answer key of one area: label (0 / 1 / 255 = not scored) and pixel kind per tile."""

    def __init__(self, area, rows, label, stype):
        self.area, self.rows, self.label, self.stype = area, rows.reset_index(drop=True), label, stype

    def with_exclusions(self, exclusions):
        label = self.label.copy()
        for k, r in enumerate(self.rows.itertuples()):
            if exclusions:
                label[k][exclusion_mask(exclusions, int(r.col), int(r.row))] = IGNORE
        return Truth(self.area, self.rows, label, self.stype)


def load_truth(index, area, tiles_dir=None, year=None, threads=16):
    import rasterio

    tiles_dir = tiles_dir or config.TILES_DIR
    year = config.TRAIN_YEAR if year is None else year
    rows = index[index["area"] == area].reset_index(drop=True)
    label = np.empty((len(rows), PX, PX), dtype=np.uint8)
    stype = np.empty_like(label)

    def one(k):
        with rasterio.open(tile_path(tiles_dir, year, area, rows["tile_id"][k])) as src:
            a = src.read([M.BAND_LABEL, M.BAND_SAMPLE_TYPE])
        ok = np.isfinite(a)
        label[k] = np.where(ok[0], a[0] == 1, IGNORE)
        stype[k] = np.where(ok[1], np.nan_to_num(a[1]), IGNORE)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, range(len(rows))))
    if not (np.array([(x == 1).sum() for x in label]) == rows["n_lake"].to_numpy()).all():
        raise ValueError(f"{area}: lake pixels differ from index.csv")
    return Truth(area, rows, label, stype)


def has_all_predictions(model, truth, pred_dir=None):
    folder = os.path.join(pred_dir or config.PRED_DIR, model, truth.area)
    have = set(os.listdir(folder)) if os.path.isdir(folder) else set()
    missing = [t for t in truth.rows["tile_id"] if f"{t}.tif" not in have]
    return not missing, missing


def load_predictions(model, truth, pred_dir=None, threads=16):
    import rasterio
    from src.tiles import cell_transform

    folder = os.path.join(pred_dir or config.PRED_DIR, model, truth.area)
    out = np.empty(truth.label.shape, dtype=np.uint8)

    def one(k):
        r = truth.rows.iloc[k]
        with rasterio.open(os.path.join(folder, f"{r['tile_id']}.tif")) as src:
            a = src.read(1)
            on_grid = np.allclose(list(src.transform)[:6], cell_transform(int(r["col"]), int(r["row"])))
        if a.shape != (PX, PX) or not on_grid or not np.isin(a, (0, 1, 255)).all():
            raise ValueError(f"{model}/{r['tile_id']}: wrong size, place or values")
        out[k] = a

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, range(len(out))))
    return out


# ---------------------------------------------------------------------------
# Lakes (across tile borders, without building the mosaic)
# ---------------------------------------------------------------------------
class Lakes:
    """Connected groups of lake pixels (8 neighbours), also across tile borders."""

    def __init__(self, truth):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        self.tile, i, j = np.nonzero(truth.label == 1)
        self.flat = i * PX + j
        col, row = (truth.rows[c].to_numpy()[self.tile].astype(np.int64) for c in ("col", "row"))
        y = -row * PX + i                                          # grows southwards
        x = col * PX + j
        n = len(x)
        if n:
            y0, x0 = y - y.min(), x - x.min()
            width = int(x0.max()) + 3                              # padded: no wrap-around at the edge
            code = y0 * width + x0
            order = np.argsort(code)
            sc = code[order]
            a, b = [], []
            for step in (1, width - 1, width, width + 1):
                pos = np.searchsorted(sc, sc + step)
                ok = (pos < n) & (sc[np.minimum(pos, n - 1)] == sc + step)
                a.append(order[ok])
                b.append(order[pos[ok]])
            a, b = np.concatenate(a), np.concatenate(b)
            count, self.id = connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), shape=(n, n)), directed=False)
        else:
            count, self.id = 0, np.zeros(0, int)
        px = np.bincount(self.id, minlength=count)
        cx = np.bincount(self.id, x, count) / np.maximum(px, 1)
        cy = np.bincount(self.id, -y, count) / np.maximum(px, 1)   # back to: grows northwards
        self.table = pd.DataFrame({
            "lake_id": np.arange(count), "n_px": px, "area_m2": px * M.PIXEL_AREA_M2,
            "size_bin": M.size_bin(px * M.PIXEL_AREA_M2),
            # block of the lake's centre (cy is counted from the top of tile row 0, northwards)
            "block": [tile_block_id(int((a + 0.5) // PX), int((b + PX - 0.5) // PX)) for a, b in zip(cx, cy)]})

    def found(self, pred, min_frac=0.5):
        hit = np.bincount(self.id, pred.reshape(len(pred), -1)[self.tile, self.flat] == 1, len(self.table))
        t = self.table.copy()
        t["frac_found"] = hit / t["n_px"]
        t["found"] = t["frac_found"] >= min_frac
        return t


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score(truth, lakes, pred):
    """All scores of one model in one area for one label version."""
    p, scored, t = pred == 1, truth.label != IGNORE, truth.label == 1
    river = truth.stype == M.RIVER

    def counts(mask):
        c = lambda z: np.count_nonzero(z.reshape(len(z), -1), axis=1)
        return np.stack([c(p & t & mask), c(p & ~t & mask), c(~p & t & mask), c(~p & ~t & mask)], axis=1)

    strict, fair = counts(scored), counts(scored & ~river)
    as_dict = lambda v: dict(zip(("tp", "fp", "fn", "tn"), map(int, v)))
    s, f = M.pixel_scores(as_dict(strict.sum(0))), M.pixel_scores(as_dict(fair.sum(0)))
    blocks = [as_dict(strict[g].sum(0)) for g in truth.rows.groupby("block_id").indices.values()]
    ci, table = M.bootstrap_f1(blocks), lakes.found(pred)
    dci = M.bootstrap_detection(table)
    det = M.detection_by_size(table).set_index("size_bin")
    row = {"precision": s["precision"], "recall": s["recall"], "f1": s["f1"], "f1_low": ci["low"], "f1_high": ci["high"],
           "iou": s["iou"], "f1_fair": f["f1"], "precision_fair": f["precision"], "fa_m2_per_km2": s["fa_m2_per_km2"],
           "fa_m2_per_km2_fair": f["fa_m2_per_km2"], "scored_km2": s["scored_km2"], "n_lakes": len(table),
           "lakes_found": dci["detection_rate"], "lakes_found_low": dci["low"], "lakes_found_high": dci["high"],
           "empty_px_in_scored_land": int(np.count_nonzero((pred == M.NODATA) & scored))}
    for b in M.SIZE_BIN_NAMES:
        row[f"found_{b}"], row[f"n_{b}"] = det.loc[b, "detection_rate"], int(det.loc[b, "n_lakes"])
    for code, name in M.FALSE_ALARM_TYPES.items():
        m = scored & ~t & (truth.stype == code)
        row[f"fa_{name}"] = M._div(np.count_nonzero(p & m), np.count_nonzero(m))
    return row, table, blocks


def gap_ci(blocks_a, blocks_b, n_boot=1000, seed=None):
    """F1(a) - F1(b) with a 95 % interval, resampling whole blocks in each area."""
    rng = np.random.default_rng(config.SEED if seed is None else seed)

    def f1s(blocks):
        a = np.array([[b["tp"], b["fp"], b["fn"]] for b in blocks], float)
        z = a[rng.integers(0, len(a), (n_boot, len(a)))].sum(1)
        with np.errstate(invalid="ignore"):
            boot = 2 * z[:, 0] / (2 * z[:, 0] + z[:, 1] + z[:, 2])
        tot = a.sum(0)
        return M._div(2 * tot[0], 2 * tot[0] + tot[1] + tot[2]), boot

    (fa, ba), (fb, bb) = f1s(blocks_a), f1s(blocks_b)
    low, high = np.nanquantile(ba - bb, [0.025, 0.975])
    return {"gap": fa - fb, "low": float(low), "high": float(high)}
