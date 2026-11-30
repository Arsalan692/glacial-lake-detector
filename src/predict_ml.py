"""The six ML models on whole tiles (notebook 06).

Owner: Ibad (ML track). Mirrors the U-Net side (src/unet.py) so all 7 models are
treated the same way:

1. choose_threshold(): each model's cut-off is the one with the best F1 on
   OUT-OF-FOLD predictions of the fixed cut-off sample (results/threshold_tiles.csv,
   120 training tiles per fold). The tiles of fold k are predicted by the fold model
   that never saw fold k (models/cv/<name>_fold<k>.pkl, saved by notebook 05).
   Nothing is ever tuned on a test area.
2. predict_area(): the final model predicts every tile of a test area and writes
   predictions/<model>/<area>/<tile_id>.tif (uint8: 1 lake, 0 not lake, 255 where all
   clues are empty), with Arsalan's writer, so the files match the U-Net's exactly.
   Resumable: a run_info.json stamp (model file + cut-off) decides whether finished
   tiles can be kept.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from src import config
from src.metrics import ThresholdSearch

N_FEAT = len(config.ALL_FEATURES)
PX = config.TILE_SIZE


def tile_pixels(arr, only=None):
    """(DataFrame of the 14 clues for the chosen pixels, flat index of those pixels).

    only: optional (256, 256) bool; by default every pixel with at least one clue.
    """
    feats = arr[:N_FEAT].reshape(N_FEAT, -1)
    keep = np.isfinite(feats).any(axis=0)
    if only is not None:
        keep &= np.asarray(only, dtype=bool).ravel()
    idx = np.flatnonzero(keep)
    return pd.DataFrame(feats[:, idx].T, columns=config.ALL_FEATURES), idx


def predict_tiles_proba(model, arrs, only=None):
    """Lake probability (n, 256, 256) for a list of tiles; NaN where not predicted.

    The tiles are stacked into one table first: one big predict call is much
    faster than many small ones for tree models."""
    only = only or [None] * len(arrs)
    parts = [tile_pixels(a, o) for a, o in zip(arrs, only)]
    out = np.full((len(arrs), PX * PX), np.nan, dtype=np.float32)
    sizes = [len(idx) for _, idx in parts]
    if sum(sizes) == 0:
        return out.reshape(len(arrs), PX, PX)
    prob = model.predict_proba(pd.concat([df for df, _ in parts], ignore_index=True))[:, 1]
    start = 0
    for k, (_, idx) in enumerate(parts):
        out[k, idx] = prob[start:start + len(idx)]
        start += len(idx)
    return out.reshape(len(arrs), PX, PX)


def _read_many(paths, threads=8):
    from concurrent.futures import ThreadPoolExecutor
    from src.tiles import read_tile

    with ThreadPoolExecutor(max_workers=threads) as pool:
        return [a for a, _ in pool.map(read_tile, paths)]


def _batches(items, n):
    return [items[k:k + n] for k in range(0, len(items), n)]


def choose_threshold(fold_models, threshold_tiles, index, tiles_dir=None, year=None, exclusions=None,
                     batch=8, threads=8):
    """Cut-off with the best F1 on out-of-fold predictions of the fixed cut-off sample.

    fold_models: {fold: fitted pipeline trained WITHOUT that fold}.
    Only scored pixels (label present, not in an excluded outline) are predicted.
    """
    from src.dataset import exclusion_mask, load_exclusions
    from src.tiles import tile_path

    tiles_dir = tiles_dir or config.TILES_DIR
    year = config.TRAIN_YEAR if year is None else year
    exclusions = load_exclusions() if exclusions is None else exclusions
    rows = threshold_tiles.merge(index[["tile_id", "col", "row"]], on="tile_id", how="left")
    if rows[["col", "row"]].isna().any().any():
        raise ValueError("some cut-off tiles are not in index.csv")
    if set(rows["fold"].unique()) - set(fold_models):
        raise ValueError(f"no fold model for folds {set(rows['fold'].unique()) - set(fold_models)}")
    ts = ThresholdSearch()
    for fold, group in rows.groupby("fold"):
        model = fold_models[int(fold)]
        for part in _batches(list(group.itertuples()), batch):
            arrs = _read_many([tile_path(tiles_dir, year, r.area, r.tile_id) for r in part], threads)
            labels, masks = [], []
            for r, a in zip(part, arrs):
                label = a[N_FEAT]
                m = np.isfinite(label)
                if exclusions:
                    m &= ~exclusion_mask(exclusions, int(r.col), int(r.row))
                labels.append(label)
                masks.append(m)
            prob = predict_tiles_proba(model, arrs, masks)
            ts.update(prob, np.stack(labels), np.stack(masks))
    thr, f1 = ts.best()
    return {"threshold": thr, "f1": f1, "n_lake_px": int(ts.pos.sum()), "n_px": int(ts.pos.sum() + ts.neg.sum()),
            "at_limit": bool(thr >= ts.highest)}


def predict_area(model, model_path, threshold, index, area, out_dir, tiles_dir=None, year=None,
                 batch=8, threads=8, verbose=True, scored_only=False):
    """Write the predictions of one area (resumable; never mixes two models or cut-offs).

    scored_only: predict only pixels that have a label (inside the 2 km glacier zone); all others
    become 255. Notebook 08 never looks at them, so no score changes, and it saves about 20 % time."""
    from src import unet as U                      # torch is only imported inside its functions
    from src.tiles import tile_path

    tiles_dir = tiles_dir or config.TILES_DIR
    year = config.TRAIN_YEAR if year is None else year
    folder = os.path.join(out_dir, area)
    os.makedirs(folder, exist_ok=True)
    with open(model_path, "rb") as fh:
        stamp = {"model": hashlib.sha256(fh.read()).hexdigest(), "threshold": float(threshold), "year": int(year)}
    if scored_only:
        stamp["scored_only"] = True
    info = os.path.join(folder, "run_info.json")
    same = False
    if os.path.exists(info):
        with open(info, encoding="utf-8") as fh:
            same = json.load(fh) == stamp
    if not same:
        for f in os.listdir(folder):
            if f.endswith(".tif"):
                os.remove(os.path.join(folder, f))
        with open(info, "w", encoding="utf-8") as fh:
            json.dump(stamp, fh)
    rows = [r for r in index[index["area"] == area].itertuples()
            if not os.path.exists(os.path.join(folder, f"{r.tile_id}.tif"))]
    t0 = time.time()
    for n, part in enumerate(_batches(rows, batch), start=1):
        arrs = _read_many([tile_path(tiles_dir, year, area, r.tile_id) for r in part], threads)
        only = [np.isfinite(a[N_FEAT]) for a in arrs] if scored_only else None
        probs = predict_tiles_proba(model, arrs, only)
        for k, (r, p, a) in enumerate(zip(part, probs, arrs)):
            p = np.where(np.isfinite(p), p, 0.0)
            out = U.mask_from_proba(p, a, threshold)
            if scored_only:
                out[~only[k]] = 255
            U.write_prediction(os.path.join(folder, f"{r.tile_id}.tif"), out, r.col, r.row)
        done = min(n * batch, len(rows))
        if verbose and (n % 25 == 0 or done == len(rows)):
            rate = done / max(time.time() - t0, 1e-9)
            print(f"[ml] {area}: {done}/{len(rows)} tiles, {rate * 60:.0f} tiles/min", flush=True)
    return len(rows)
