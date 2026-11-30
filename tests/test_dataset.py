"""Laptop tests for src/dataset.py and src/unet.py (made-up tiles, no Earth Engine, no GPU)."""

import os

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from src import config  # noqa: E402
from src import dataset as D  # noqa: E402
from src import tiles as T  # noqa: E402
from src import unet as U  # noqa: E402

N = D.N_FEAT


def make_tile(root, area, col, row, seed, lake=True):
    rng = np.random.default_rng(seed)
    arr = rng.normal(0.3, 0.1, (17, 256, 256)).astype(np.float32)
    arr[config.ALL_FEATURES.index("elevation")] = rng.normal(4000, 300, (256, 256))
    arr[N] = 0
    if lake:
        arr[N, 10:20, 30:40] = 1
        arr[config.ALL_FEATURES.index("NDWI"), 10:20, 30:40] = 0.9
    arr[N + 1], arr[N + 2] = 0, T.tile_block_id(col, row)
    arr[:N + 2, :, 250:] = np.nan                    # outside the area: everything empty
    arr[N:N + 2, 250:, :] = np.nan                   # outside the zone: only the label is empty
    arr[0, 0, 0] = np.nan                            # a cloudy pixel
    T.write_geotiff(T.tile_path(root, 2020, area, T.make_tile_id(area, col, row)), arr, col, row)
    return arr


@pytest.fixture()
def data(tmp_path):
    root, rows, arrs = str(tmp_path / "tiles"), [], []
    for k in range(10):
        col, row = 180 + 8 * k, 1560
        arrs.append(make_tile(root, "hunza", col, row, k, lake=k % 2 == 0))
        rows.append({"tile_id": T.make_tile_id("hunza", col, row), "area": "hunza", "col": col, "row": row,
                     "block_id": T.tile_block_id(col, row), "fold": k % 5, "n_valid": 1, "n_lake": 100 * (k % 2 == 0)})
    index = pd.DataFrame(rows)
    cache = D.build_cache(index, str(tmp_path / "cache"), tiles_dir=root, exclusions=[], verbose=False)
    return root, index, cache, arrs


# ---------------------------------------------------------------------------
# Cache and normalisation
# ---------------------------------------------------------------------------
def test_cache_keeps_the_numbers_and_the_three_label_values(data):
    _, _, cache, arrs = data
    back = np.asarray(cache.x[0]) * D.UNIT[:, None, None]
    ok = np.isfinite(arrs[0][:N])
    assert (np.isfinite(back) == ok).all()
    np.testing.assert_allclose(back[ok], arrs[0][:N][ok], rtol=2e-3, atol=1e-3)
    y = np.asarray(cache.y[0])
    assert (y == 1).sum() == 100 and (y[:, 250:] == D.IGNORE).all() and (y[250:] == D.IGNORE).all()
    assert y[100, 100] == 0


def test_cache_is_reused_only_if_nothing_changed(data, tmp_path):
    root, index, _, _ = data
    folder = str(tmp_path / "cache")
    t = os.path.getmtime(os.path.join(folder, "x.npy"))
    D.build_cache(index, folder, tiles_dir=root, exclusions=[], verbose=False)
    assert os.path.getmtime(os.path.join(folder, "x.npy")) == t
    changed = index.assign(fold=(index.fold + 1) % 5)
    c = D.build_cache(changed, folder, tiles_dir=root, exclusions=[], verbose=False)
    assert (c.rows.fold == changed.fold).all()


def test_cache_refuses_to_lose_a_tile(data, tmp_path):
    root, index, _, _ = data
    os.remove(T.tile_path(root, 2020, "hunza", index.tile_id[3]))
    with pytest.raises(Exception):
        D.build_cache(index, str(tmp_path / "other"), tiles_dir=root, exclusions=[], verbose=False)
    assert not os.path.exists(tmp_path / "other" / "done.json")


def test_stats_come_only_from_the_given_tiles(data):
    _, _, cache, arrs = data
    s = D.norm_stats(cache, [0, 1])
    both = np.stack([a[:N] for a in arrs[:2]]) / D.UNIT[None, :, None, None]
    np.testing.assert_allclose(s["mean"], np.nanmean(both, axis=(0, 2, 3)), rtol=1e-2)
    np.testing.assert_allclose(s["std"], np.nanstd(both, axis=(0, 2, 3)), rtol=1e-2)
    assert s["mean"] != D.norm_stats(cache, [2, 3])["mean"]


def test_normalise_empty_is_zero_and_extremes_are_cut(data):
    _, _, cache, _ = data
    s = D.norm_stats(cache, range(10))
    x = np.array(cache.x[0])
    x[3, 5, 5] = 1e4
    z = D.normalise(x, s)
    assert np.isfinite(z).all() and z[0, 0, 0] == 0 and (z[:, :, 250:] == 0).all() and z[3, 5, 5] == D.CLIP


# ---------------------------------------------------------------------------
# What the U-Net sees
# ---------------------------------------------------------------------------
def test_batch_shapes_and_mask(data):
    _, _, cache, _ = data
    ds = D.TileDataset(cache, range(10), D.norm_stats(cache, range(10)))
    b = next(iter(torch.utils.data.DataLoader(ds, batch_size=2)))
    assert b["x"].shape == (2, 14, 256, 256) and b["y"].shape == b["mask"].shape == (2, 1, 256, 256)
    assert b["mask"][0].sum() == 250 * 250 and b["y"][0].sum() == 100


def test_augmentation_moves_x_y_and_mask_together_and_varies(data):
    _, _, cache, _ = data
    stats = D.norm_stats(cache, range(10))
    ds = D.TileDataset(cache, [0], stats, train=True)
    ndwi, seen = config.ALL_FEATURES.index("NDWI"), set()
    for _ in range(40):
        it = ds[0]
        lake = it["y"][0] == 1
        assert lake.sum() == 100 and it["mask"][0][lake].all()
        assert it["x"][ndwi][lake].min() > 3         # the lake's high water index moved with it
        seen.add(tuple(torch.nonzero(lake)[0].tolist()))
    assert len(seen) == 8                            # all 8 flips/rotations occur


def test_lake_sampler_draws_half_lake_tiles(data):
    _, _, cache, _ = data
    pos = [0, 1, 3, 5, 7, 9]                         # one lake tile, five without
    drawn = np.array(list(D.lake_sampler(cache, pos, 4000, seed=1)))
    assert 0.46 < (drawn == 0).mean() < 0.54


def test_exclusions_file_holds_the_agreed_test_area_polygons():
    ex = D.load_exclusions()
    assert [e["label_index"] for e in ex] == [564, 4232, 4246, 4247, 4248, 5538, 701, 7075]
    assert {e["area"] for e in ex} == {"chitral", "shigar", "gilgit_west"}   # test areas only
    ring = np.asarray(ex[0]["ring"])
    assert (ring[0] == ring[-1]).all() and len(ring) == 11 and all(e["ring"][0] == e["ring"][-1] for e in ex)


def test_exclusions_ignore_exactly_the_outline(data, tmp_path):
    root, index, cache, _ = data
    x0, _, _, y1 = T.cell_bounds(180, 1560)
    ring = [[x0 + 300, y1 - 100], [x0 + 400, y1 - 100], [x0 + 400, y1 - 200], [x0 + 300, y1 - 200], [x0 + 300, y1 - 100]]
    c = D.build_cache(index, str(tmp_path / "excl"), tiles_dir=root, exclusions=[{"name": "t", "ring": ring}], verbose=False)
    before, after = np.asarray(cache.y[0]), np.asarray(c.y[0])
    assert (before == 1).sum() == 100 and (after == 1).sum() == 0
    assert (after[10:20, 30:40] == D.IGNORE).all() and (before != after).sum() == 100
    assert (np.asarray(c.y[1]) == np.asarray(cache.y[1])).all()


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def test_loss_ignores_masked_pixels():
    y, mask = torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 8, 8)
    y[..., :4, :2], mask[..., :4, :] = 1, 1
    good = torch.where(y == 1, 12.0, -12.0)
    a = U.masked_loss(good, y, mask)
    bad_outside = good.clone()
    bad_outside[..., 4:, :] = 12.0                   # wrong, but where nothing counts
    assert torch.isclose(U.masked_loss(bad_outside, y, mask), a) and a < 0.01
    assert U.masked_loss(-good, y, mask) > 5


def test_loss_without_any_counted_pixel_is_zero_not_nan():
    out = torch.randn(1, 1, 8, 8, requires_grad=True)
    loss = U.masked_loss(out, torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 8, 8))
    loss.backward()
    assert loss.item() == 0 and torch.isfinite(out.grad).all()


# ---------------------------------------------------------------------------
# Training, resuming, thresholds, predicting
# ---------------------------------------------------------------------------
def small_run(**kw):
    return U.Run(**{"name": "t", "lr": 1e-3, "val_folds": (1, 3), "batch_size": 2, "max_epochs": 2,
                    "samples_per_epoch": 4, "patience": 5, **kw})


def test_cv_groups_hold_every_fold_once():
    assert sorted(f for g in U.CV_GROUPS for f in g) == list(U.ALL_FOLDS)
    assert len(U.TUNE_VAL_FOLDS) == 2
    assert not set(small_run().train_folds) & {1, 3}


def test_interrupted_run_continues_exactly_where_it_stopped(data, tmp_path):
    _, _, cache, _ = data
    kw = dict(cache=cache, device="cpu", weights=None, workers=0, verbose=False)
    full = U.train_run(small_run(), ckpt_dir=str(tmp_path / "a"), **kw)
    first = small_run(max_epochs=1)
    U.train_run(first, ckpt_dir=str(tmp_path / "b"), **kw)
    p = str(tmp_path / "b" / "t_last.pt")
    ck = torch.load(p, weights_only=True)
    ck["run"] = small_run().key()                    # same run, stopped after epoch 1
    torch.save(ck, p)
    resumed = U.train_run(small_run(), ckpt_dir=str(tmp_path / "b"), **kw)
    assert [h["epoch"] for h in resumed["history"]] == [1, 2]
    assert resumed["history"][1]["loss"] == pytest.approx(full["history"][1]["loss"], rel=1e-4)


def test_checkpoint_of_other_settings_is_refused(data, tmp_path):
    _, _, cache, _ = data
    kw = dict(cache=cache, ckpt_dir=str(tmp_path / "c"), device="cpu", weights=None, workers=0, verbose=False)
    U.train_run(small_run(max_epochs=1), **kw)
    with pytest.raises(ValueError, match="other settings"):
        U.train_run(small_run(max_epochs=1, lr=5e-4), **kw)


def test_final_model_threshold_rules_and_predictions(data, tmp_path):
    root, index, cache, arrs = data
    kw = dict(cache=cache, ckpt_dir=str(tmp_path / "m"), device="cpu", weights=None, workers=0, verbose=False)
    cv = U.load_model(U.train_run(small_run(name="cv", max_epochs=1), **kw)["path"], "cpu")
    sample = index[index.fold.isin([1, 3])][["tile_id", "area", "fold"]]
    r = U.choose_threshold({1: cv, 3: cv}, cache, sample)
    assert 0 <= r["threshold"] <= 1 and r["n_px"] == 4 * 250 * 250 and r["n_lake_px"] == 200
    with pytest.raises(ValueError, match="trained on it"):
        U.choose_threshold({0: cv}, cache, sample)

    fin = U.train_run(small_run(name="final", val_folds=(), max_epochs=1), **kw)
    assert fin["best_epoch"] == 1
    b = U.load_model(fin["path"], "cpu")
    out = str(tmp_path / "pred")
    assert U.predict_area(b, index, "hunza", 0.5, out, tiles_dir=root, verbose=False) == 10
    import rasterio
    with rasterio.open(os.path.join(out, "hunza", index.tile_id[0] + ".tif")) as src:
        m = src.read(1)
        assert src.crs.to_epsg() == 32643 and list(src.transform)[:6] == T.cell_transform(180, 1560)
    assert m.dtype == np.uint8 and set(np.unique(m)) <= {0, 1, 255}
    assert (m[:, 250:] == 255).all() and (m[:, :250] != 255).all()     # only where ALL clues are empty
    assert U.predict_area(b, index, "hunza", 0.5, out, tiles_dir=root, verbose=False) == 0    # resumed
    assert U.predict_area(b, index, "hunza", 0.6, out, tiles_dir=root, verbose=False) == 10   # new cut-off


def test_predictions_do_not_depend_on_the_cache(data, tmp_path):
    """Training reads the 16-bit cache, predicting reads the GeoTIFFs: same probabilities."""
    _, _, cache, arrs = data
    torch.manual_seed(0)
    stats = D.norm_stats(cache, range(10))
    b = {"model": U.build_model(weights=None).eval(), "stats": stats, "device": "cpu"}
    from_tif = U.predict_proba(b, [arrs[0]])[0]
    with torch.no_grad():
        from_cache = b["model"](D.TileDataset(cache, [0], stats)[0]["x"][None]).sigmoid().numpy()[0, 0]
    assert np.abs(from_tif - from_cache).max() < 0.02


def test_learning_rate_falls_smoothly_and_a_final_run_uses_the_same_curve():
    cv, fin = U.Run("a", 1e-3, (1, 3)), U.Run("b", 1e-3, (), max_epochs=12)
    r = [cv.lr_at(e) for e in range(1, 41)]
    assert r[0] == pytest.approx(1e-3) and all(a > b for a, b in zip(r, r[1:])) and 0 < r[-1] < 3e-5
    assert [fin.lr_at(e) for e in range(1, 13)] == r[:12]


def test_the_optimiser_really_gets_the_falling_rate(data, tmp_path):
    _, _, cache, _ = data
    run = small_run(max_epochs=2, schedule_epochs=2)
    U.train_run(run, cache, str(tmp_path / "lr"), device="cpu", weights=None, workers=0, verbose=False)
    ck = torch.load(str(tmp_path / "lr" / "t_last.pt"), weights_only=True)
    assert ck["opt"]["param_groups"][0]["lr"] == pytest.approx(run.lr_at(2)) and run.lr_at(2) < run.lr
