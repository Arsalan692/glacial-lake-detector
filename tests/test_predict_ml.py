"""Laptop tests for src/predict_ml.py (made-up tiles and a tiny model; no Earth Engine)."""

import os

import numpy as np
import pandas as pd
import pytest

rasterio = pytest.importorskip("rasterio")

from src import config  # noqa: E402
from src import models as M  # noqa: E402
from src import predict_ml as PM  # noqa: E402
from src import tiles as T  # noqa: E402

F = config.ALL_FEATURES


def fake_tile(seed):
    rng = np.random.default_rng(seed)
    arr = rng.normal(0.2, 0.05, (17, 256, 256)).astype(np.float32)
    arr[14] = 0
    arr[14, 10:30, 10:30] = 1
    arr[F.index("MNDWI"), 10:30, 10:30] += 0.5
    arr[:14, :, 250:] = np.nan                      # no clues at all -> 255
    arr[14:16, :, 250:] = np.nan
    arr[F.index("B2"), 100, 100] = np.nan           # one clue missing -> still predicted
    return arr


@pytest.fixture()
def setup(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(0.2, 0.05, (400, len(F))), columns=F)
    y = rng.integers(0, 2, 400)
    X.loc[y == 1, "MNDWI"] += 0.5
    model = M.build("logreg").fit(X, y)
    rows = []
    for j in range(2):
        col, row = 100 + 8 * j, 1500
        tid = T.make_tile_id("shigar", col, row)
        T.write_geotiff(T.tile_path(str(tmp_path / "tiles"), 2020, "shigar", tid), fake_tile(j), col, row)
        rows.append({"tile_id": tid, "area": "shigar", "col": col, "row": row, "block_id": 0, "fold": -1})
    return model, pd.DataFrame(rows), tmp_path


def test_probabilities_cover_every_pixel_with_a_clue():
    arr = fake_tile(0)
    df, idx = PM.tile_pixels(arr)
    assert len(df) == 256 * 250 and list(df.columns) == F
    model = M.build("logreg").fit(df.fillna(0), (df.MNDWI > 0.45).astype(int))
    p = PM.predict_tiles_proba(model, [arr])[0]
    assert np.isnan(p[:, 250:]).all() and np.isfinite(p[:, :250]).all()
    only = np.zeros((256, 256), bool); only[:5, :5] = True
    assert np.isfinite(PM.predict_tiles_proba(model, [arr], [only])[0]).sum() == 25


def test_predictions_have_the_unet_format_and_resume(setup):
    model, index, tmp = setup
    path = tmp / "m.pkl"
    import joblib
    joblib.dump(model, path)
    out = str(tmp / "pred" / "logreg")
    assert PM.predict_area(model, str(path), 0.5, index, "shigar", out, tiles_dir=str(tmp / "tiles"), verbose=False) == 2
    with rasterio.open(os.path.join(out, "shigar", f"{index.tile_id[0]}.tif")) as src:
        a = src.read(1)
        assert src.dtypes[0] == "uint8" and src.nodata == 255
    assert (a[:, 250:] == 255).all() and set(np.unique(a[:, :250])) <= {0, 1}
    assert a[10:30, 10:30].mean() > 0.9 and a[100, 100] != 255
    # same model and cut-off: nothing to do; new cut-off: everything again
    assert PM.predict_area(model, str(path), 0.5, index, "shigar", out, tiles_dir=str(tmp / "tiles"), verbose=False) == 0
    assert PM.predict_area(model, str(path), 0.6, index, "shigar", out, tiles_dir=str(tmp / "tiles"), verbose=False) == 2


def test_scored_only_gives_the_same_answer_on_every_scored_pixel(setup):
    import joblib
    model, index, tmp = setup
    path = tmp / "m.pkl"
    joblib.dump(model, path)
    for r in index.itertuples():                                   # give the tiles a zone: rows 200+ are outside
        arr = fake_tile(int(r.col) % 7)
        arr[14:16, 200:] = np.nan
        T.write_geotiff(T.tile_path(str(tmp / "tiles"), 2020, "shigar", r.tile_id), arr, r.col, r.row)
    got = {}
    for flag in (False, True):
        out = str(tmp / f"pred{flag}")
        PM.predict_area(model, str(path), 0.5, index, "shigar", out, tiles_dir=str(tmp / "tiles"), verbose=False, scored_only=flag)
        with rasterio.open(os.path.join(out, "shigar", f"{index.tile_id[0]}.tif")) as src:
            got[flag] = src.read(1)
    assert (got[True][:200] == got[False][:200]).all()
    assert (got[True][200:] == 255).all() and (got[False][200:, :250] != 255).all()


def test_threshold_uses_only_the_fold_model_that_never_saw_the_fold(setup):
    model, index, tmp = setup
    train = index.assign(area="hunza", fold=[0, 1])
    for r in train.itertuples():
        T.write_geotiff(T.tile_path(str(tmp / "tiles"), 2020, "hunza", r.tile_id), fake_tile(5), r.col, r.row)
    th = train[["tile_id", "area", "fold"]]
    with pytest.raises(ValueError):
        PM.choose_threshold({0: model}, th, train, tiles_dir=str(tmp / "tiles"), exclusions=[])
    r = PM.choose_threshold({0: model, 1: model}, th, train, tiles_dir=str(tmp / "tiles"), exclusions=[])
    assert r["n_px"] == 2 * 256 * 250 and r["n_lake_px"] == 2 * 400 and r["f1"] > 0.9
