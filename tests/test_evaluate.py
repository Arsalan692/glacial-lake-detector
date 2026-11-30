"""Laptop tests for src/evaluate.py (made-up tiles)."""

import os

import numpy as np
import pandas as pd
import pytest

from src import config, evaluate as E, metrics as M, tiles as T

PX = 256


def make_area(seed=0, cols=range(80, 83), rows=range(1563, 1566)):
    """A 3 x 3 tile area with random lakes, several of them across tile borders."""
    rng = np.random.default_rng(seed)
    h, w = len(rows) * PX, len(cols) * PX
    big = np.zeros((h, w), np.uint8)
    for _ in range(60):
        y, x, a, b = rng.integers(0, h - 30), rng.integers(0, w - 30), rng.integers(1, 30), rng.integers(1, 30)
        big[y:y + a, x:x + b] = 1
    for c in (PX, 2 * PX):                                # lakes exactly on the borders and corners
        big[100:110, c - 5:c + 5] = 1
        big[c - 1, c - 1], big[c, c] = 1, 1
    kind = np.where(big == 1, 1, rng.choice([0, 2, 3, 4], (h, w)))
    ignore = np.zeros((h, w), bool)
    ignore[:40] = True
    recs, lab, sty = [], [], []
    for c in cols:
        for r in rows:
            sl = np.s_[(max(rows) - r) * PX:(max(rows) - r + 1) * PX, (c - min(cols)) * PX:(c - min(cols) + 1) * PX]
            lab.append(np.where(ignore[sl], 255, big[sl]).astype(np.uint8))
            sty.append(np.where(ignore[sl], 255, kind[sl]).astype(np.uint8))
            recs.append({"tile_id": T.make_tile_id("chitral", c, r), "area": "chitral", "col": c, "row": r,
                         "block_id": T.tile_block_id(c, r), "n_lake": int((lab[-1] == 1).sum())})
    return E.Truth("chitral", pd.DataFrame(recs), np.stack(lab), np.stack(sty)), np.where(ignore, 0, big)


def test_lakes_equal_the_full_mosaic_even_across_tile_borders():
    for seed in range(4):
        truth, big = make_area(seed)
        ref = M.lake_table(big, big)
        got = E.Lakes(truth).table
        assert sorted(got["n_px"]) == sorted(ref["n_px"]) and sorted(got["size_bin"]) == sorted(ref["size_bin"])


def test_scores_equal_the_tested_metrics_functions():
    truth, _ = make_area(1)
    pred = np.random.default_rng(9).integers(0, 2, truth.label.shape).astype(np.uint8)
    row, table, blocks = E.score(truth, E.Lakes(truth), pred)
    tiles = {(int(r.col), int(r.row)): {"label": np.where(truth.label[k] == 255, np.nan, truth.label[k]), "pred": pred[k],
                                        "sample_type": truth.stype[k], "block": int(r.block_id)}
             for k, r in enumerate(truth.rows.itertuples())}
    ref = M.score_tiles(tiles)
    for k in ("precision", "recall", "f1", "iou", "fa_m2_per_km2"):
        assert row[k] == pytest.approx(ref["strict"][k])
    assert row["f1_fair"] == pytest.approx(ref["fair"]["f1"])
    assert row["lakes_found"] == pytest.approx(ref["lakes"]["found"].mean()) and row["n_lakes"] == len(ref["lakes"])
    assert sorted(table["frac_found"].round(9)) == sorted(ref["lakes"]["frac_found"].round(9))
    assert len(blocks) == truth.rows.block_id.nunique()


def test_lake_gets_the_block_of_its_centre():
    # tiles (87, 1567) and (88, 1567) lie in different 8 x 8 blocks; row 1568 in yet another
    recs, lab = [], []
    for c, r, (i, j) in [(87, 1567, (0, 255)), (88, 1567, (255, 0)), (88, 1568, (255, 10))]:
        a = np.zeros((PX, PX), np.uint8)
        a[i, j] = 1
        lab.append(a)
        recs.append({"tile_id": T.make_tile_id("chitral", c, r), "area": "chitral", "col": c, "row": r, "block_id": T.tile_block_id(c, r)})
    truth = E.Truth("chitral", pd.DataFrame(recs), np.stack(lab), np.zeros((3, PX, PX), np.uint8))
    assert sorted(E.Lakes(truth).table["block"]) == sorted(truth.rows["block_id"])


def test_an_empty_prediction_counts_as_not_lake_for_every_model():
    truth, _ = make_area(2)
    perfect = np.where(truth.label == 1, 1, 0).astype(np.uint8)
    lakes = E.Lakes(truth)
    assert E.score(truth, lakes, perfect)[0]["f1"] == 1
    gap = perfect.copy()
    gap[:, :, 100:] = 255
    r = E.score(truth, lakes, gap)[0]
    assert r["precision"] == 1 and r["recall"] < 1 and r["empty_px_in_scored_land"] > 0
    assert r["scored_km2"] == E.score(truth, lakes, perfect)[0]["scored_km2"]


def test_exclusions_remove_the_lake_from_every_score():
    truth, _ = make_area(3)
    x0, _, _, y1 = T.cell_bounds(80, 1565)
    ring = [[x0, y1], [x0 + 2560, y1], [x0 + 2560, y1 - 2560], [x0, y1 - 2560], [x0, y1]]
    cut = truth.with_exclusions([{"name": "t", "ring": ring}])
    k = truth.rows.index[(truth.rows.col == 80) & (truth.rows.row == 1565)][0]
    assert (cut.label[k] == 255).all() and (np.delete(cut.label, k, 0) == np.delete(truth.label, k, 0)).all()
    assert (truth.label[k] != 255).any()                       # the original is untouched
    assert len(E.Lakes(cut).table) < len(E.Lakes(truth).table)


def test_label_versions_touch_test_areas_only():
    o, a = (E.exclusions_of(v) for v in E.VERSIONS)
    assert o == [] and {e["label_index"] for e in a} == {564, 4232, 4246, 4247, 4248, 5538, 701, 7075}
    assert {e["area"] for e in a} <= set(config.TEST_AREAS)


def test_ml_predictions_come_from_the_second_run():
    assert config.pred_folder("unet") == "unet" and config.pred_folder("xgb") == "xgb_v2"


def test_files_round_trip_and_incomplete_models_are_noticed(tmp_path):
    from src.unet import write_prediction
    truth, _ = make_area(5)
    for k, r in enumerate(truth.rows.itertuples()):
        arr = np.zeros((17, PX, PX), np.float32)
        arr[14] = np.where(truth.label[k] == 255, np.nan, truth.label[k])
        arr[15] = np.where(truth.stype[k] == 255, np.nan, truth.stype[k])
        T.write_geotiff(T.tile_path(str(tmp_path / "t"), 2020, "chitral", r.tile_id), arr, r.col, r.row)
        write_prediction(str(tmp_path / "p" / "m_v2" / "chitral" / f"{r.tile_id}.tif"), (truth.label[k] == 1).astype(np.uint8), r.col, r.row)
    back = E.load_truth(truth.rows, "chitral", str(tmp_path / "t"))
    assert (back.label == truth.label).all() and (back.stype == truth.stype).all()
    assert E.has_all_predictions("m", back, str(tmp_path / "p"))[0]
    assert E.score(back, E.Lakes(back), E.load_predictions("m", back, str(tmp_path / "p")))[0]["f1"] == 1
    os.remove(tmp_path / "p" / "m_v2" / "chitral" / f"{truth.rows.tile_id[0]}.tif")
    ok, missing = E.has_all_predictions("m", back, str(tmp_path / "p"))
    assert not ok and missing == [truth.rows.tile_id[0]]
    write_prediction(str(tmp_path / "p" / "m_v2" / "chitral" / f"{truth.rows.tile_id[0]}.tif"), np.zeros((PX, PX), np.uint8), 81, 1563)
    with pytest.raises(ValueError, match="wrong size, place"):
        E.load_predictions("m", back, str(tmp_path / "p"))


def test_gap_interval_contains_the_gap():
    a = [{"tp": 80, "fp": 10, "fn": 10}, {"tp": 50, "fp": 5, "fn": 20}, {"tp": 10, "fp": 9, "fn": 2}]
    b = [{"tp": 40, "fp": 20, "fn": 30}, {"tp": 9, "fp": 5, "fn": 20}]
    r = E.gap_ci(a, b)
    assert r["low"] <= r["gap"] <= r["high"] and r["gap"] > 0
