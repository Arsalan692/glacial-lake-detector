"""The U-Net: model, loss, training and prediction (IMPLEMENTATION_PLAN.md 6.3).

Owner: Arsalan (DL track).

- Model: U-Net with a ResNet-18 encoder pretrained on ImageNet, 14 clues in, 1 map out.
- Loss: BCE + Dice, only on pixels that count (mask = 1).
- One epoch = a fixed number of tiles, half of them with lakes, so "epoch 12" means the
  same in every run, also when the number of training tiles differs.
- Validation uses ALL tiles of the validation folds, in their real mix. Its score is the
  best F1 over all cut-offs: training on half lake tiles shifts the probabilities, so a
  fixed 0.5 would judge the model on its calibration rather than on what it can see.
- The learning rate falls along a cosine ("smaller steps"), decided on 30 Nov before any
  real score was seen: in the overfit test a constant rate was unsteady, this was not.
- A checkpoint is saved after every epoch, so a Colab disconnect costs one epoch at most.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import time

import numpy as np

from src import config, dataset as D
from src.metrics import NODATA, ThresholdSearch

# The 5 block folds in 3 groups for cross-validation (plan 6.3). Grouped so that each
# group holds about a third of the training lake PIXELS (33 / 36 / 31 %).
CV_GROUPS = ((1,), (0, 3), (2, 4))
TUNE_VAL_FOLDS = (1, 3)                              # two folds together, never a single one
ALL_FOLDS = tuple(range(config.N_FOLDS))


@dataclasses.dataclass
class Run:
    """One training run. val_folds=() means a final run: exactly max_epochs epochs."""
    name: str
    lr: float
    val_folds: tuple = ()
    batch_size: int = 16
    max_epochs: int = 40
    schedule_epochs: int = 40                        # length of the learning-rate curve, the same in
    patience: int = 5                                # every run (a final run simply stops on it earlier)
    samples_per_epoch: int = 1024
    channels: tuple = tuple(range(D.N_FEAT))
    seed: int = config.SEED

    @property
    def train_folds(self):
        return tuple(f for f in ALL_FOLDS if f not in self.val_folds)

    def lr_at(self, epoch):
        """Learning rate of an epoch (1, 2, ...): from lr down to 1 % of it."""
        t = min(epoch - 1, self.schedule_epochs) / self.schedule_epochs
        return self.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t)))

    def key(self):
        return json.loads(json.dumps(dataclasses.asdict(self)))


def build_model(n_channels=D.N_FEAT, weights="imagenet"):
    import segmentation_models_pytorch as smp

    return smp.Unet("resnet18", encoder_weights=weights, in_channels=n_channels, classes=1)


def masked_loss(logits, y, mask, eps=1.0):
    """BCE + Dice over the pixels that count. A batch without any such pixel gives 0."""
    import torch.nn.functional as fn

    logits = logits.float()
    n = mask.sum()
    if n == 0:
        return logits.sum() * 0.0
    bce = (fn.binary_cross_entropy_with_logits(logits, y, reduction="none") * mask).sum() / n
    p = logits.sigmoid() * mask
    t = y * mask
    dice = 1 - (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)
    return bce + dice


def _set_seed(seed):
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(device=None):
    import torch

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def validate(model, loader, device):
    """Best F1 over all cut-offs, on every pixel of the validation tiles that counts."""
    import torch

    ts = ThresholdSearch()
    model.eval()
    with torch.no_grad():
        for b in loader:
            with torch.autocast(device, enabled=device == "cuda"):
                p = model(b["x"].to(device)).float().sigmoid()
            y, m = b["y"].to(device) == 1, b["mask"].to(device) == 1
            k = (p * ts.n_bins).long().clamp(0, ts.n_bins - 1)
            ts.pos += torch.bincount(k[y & m], minlength=ts.n_bins).cpu().numpy()
            ts.neg += torch.bincount(k[~y & m], minlength=ts.n_bins).cpu().numpy()
    thr, f1 = ts.best()
    return {"f1": f1, "iou": f1 / (2 - f1), "threshold": thr}


def train_run(run, cache, ckpt_dir, device=None, weights="imagenet", workers=2, verbose=True):
    """Train one model (or continue it). Returns {"best_epoch", "f1", "iou", "threshold", "history", "path"}."""
    import torch
    from torch.utils.data import DataLoader

    device = _device(device)
    os.makedirs(ckpt_dir, exist_ok=True)
    last, best = (os.path.join(ckpt_dir, f"{run.name}_{k}.pt") for k in ("last", "best"))
    final = len(run.val_folds) == 0

    tr, va = cache.positions(run.train_folds), cache.positions(run.val_folds)
    if set(tr) & set(va):
        raise ValueError("A tile is in both training and validation.")
    stats = D.norm_stats(cache, tr, run.channels)                # training folds only

    _set_seed(run.seed)
    model = build_model(len(run.channels), weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    state = {"epoch": 0, "best_epoch": 0, "f1": -1.0, "iou": -1.0, "threshold": float("nan"), "history": []}

    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=True)
        if ck["run"] != run.key():
            raise ValueError(f"{last} belongs to a run with other settings. Use another name.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        if verbose:
            print(f"[unet] {run.name}: continuing after epoch {state['epoch']}")

    val_loader = None
    if not final:
        val_loader = DataLoader(D.TileDataset(cache, va, stats), batch_size=32, num_workers=workers)

    def save(path):
        obj = {"run": run.key(), "stats": stats, "state": state, "model": model.state_dict()}
        if path == last:
            obj.update(opt=opt.state_dict(), scaler=scaler.state_dict())
        torch.save(obj, path + ".part")
        os.replace(path + ".part", path)                         # never a half-written checkpoint

    while state["epoch"] < run.max_epochs:
        if not final and state["epoch"] - state["best_epoch"] >= run.patience:
            break
        ep, t0 = state["epoch"] + 1, time.time()
        _set_seed(run.seed * 1000 + ep)                          # same tiles whether resumed or not
        loader = DataLoader(D.TileDataset(cache, tr, stats, train=True), batch_size=run.batch_size,
                            sampler=D.lake_sampler(cache, tr, run.samples_per_epoch, seed=run.seed * 1000 + ep),
                            num_workers=workers, drop_last=True, pin_memory=device == "cuda")
        for g in opt.param_groups:
            g["lr"] = run.lr_at(ep)
        model.train()
        total = 0.0
        for b in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                out = model(b["x"].to(device))
            loss = masked_loss(out, b["y"].to(device), b["mask"].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"{run.name}: loss is {loss.item()} in epoch {ep}. Stop and look at the data.")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        row = {"epoch": ep, "lr": run.lr_at(ep), "loss": total / max(len(loader), 1)}
        state["epoch"] = ep
        if final:
            state["best_epoch"] = ep
        else:
            row.update(validate(model, val_loader, device))
            if row["f1"] > state["f1"]:
                state.update(best_epoch=ep, f1=row["f1"], iou=row["iou"], threshold=row["threshold"])
        row["seconds"] = round(time.time() - t0, 1)
        state["history"].append(row)
        if state["best_epoch"] == ep:
            save(best)
        save(last)
        if verbose:
            score = "" if final else f"  val F1 {row['f1']:.3f}  IoU {row['iou']:.3f}"
            star = "  <- best" if state["best_epoch"] == ep and not final else ""
            print(f"[unet] {run.name} epoch {ep:2d}  loss {row['loss']:.3f}{score}  {row['seconds']:.0f}s{star}", flush=True)
    return {**{k: state[k] for k in ("best_epoch", "f1", "iou", "threshold", "history")}, "path": best}


# ---------------------------------------------------------------------------
# Using a trained model
# ---------------------------------------------------------------------------
def load_model(path, device=None):
    import torch

    device = _device(device)
    ck = torch.load(path, map_location=device, weights_only=True)
    model = build_model(len(ck["stats"]["channels"]), weights=None).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return {"model": model, "stats": ck["stats"], "run": ck["run"], "path": path, "device": device}


def predict_proba(bundle, arrs):
    """Lake probability (n, 256, 256) for a list of tiles as read from disk."""
    import torch

    xs = [D.normalise(D.tile_to_arrays(a)[0][bundle["stats"]["channels"]], bundle["stats"]) for a in arrs]
    with torch.no_grad(), torch.autocast(bundle["device"], enabled=bundle["device"] == "cuda"):
        out = bundle["model"](torch.from_numpy(np.stack(xs)).to(bundle["device"]))
    return out.float().sigmoid().cpu().numpy()[:, 0]


def _batches(items, n):
    return [items[k:k + n] for k in range(0, len(items), n)]


def choose_threshold(models, cache, threshold_tiles, batch=16):
    """The cut-off with the best F1 on OUT-OF-FOLD predictions of the fixed cut-off sample.

    models: {fold: bundle}, where bundle was trained WITHOUT that fold.
    """
    for fold, b in models.items():
        if fold not in b["run"]["val_folds"]:
            raise ValueError(f"The model given for fold {fold} was trained on it.")
    missing = set(threshold_tiles["tile_id"]) - set(cache.rows["tile_id"])
    if missing:
        raise ValueError(f"{len(missing)} cut-off tiles are not in the cache.")
    import torch

    pos = {t: k for k, t in enumerate(cache.rows["tile_id"])}
    ts = ThresholdSearch()
    for fold, group in threshold_tiles.groupby("fold"):
        b = models[int(fold)]
        for part in _batches(sorted(pos[t] for t in group["tile_id"]), batch):
            x = np.stack([D.normalise(np.asarray(cache.x[k])[b["stats"]["channels"]], b["stats"]) for k in part])
            with torch.no_grad(), torch.autocast(b["device"], enabled=b["device"] == "cuda"):
                p = b["model"](torch.from_numpy(x).to(b["device"])).float().sigmoid().cpu().numpy()[:, 0]
            y = np.stack([np.asarray(cache.y[k]) for k in part])
            ts.update(p, y, y != D.IGNORE)
    thr, f1 = ts.best()
    return {"threshold": thr, "f1": f1, "n_lake_px": int(ts.pos.sum()), "n_px": int(ts.pos.sum() + ts.neg.sum())}


def mask_from_proba(prob, arr, threshold):
    """uint8 prediction: 1 lake, 0 not lake, 255 where ALL clues are empty (plan 3.8)."""
    out = (prob >= threshold).astype(np.uint8)
    out[~np.isfinite(arr[:D.N_FEAT]).any(axis=0)] = NODATA
    return out


def write_prediction(path, mask, col, row):
    from rasterio.io import MemoryFile
    from rasterio.transform import Affine
    from src.tiles import cell_transform

    with MemoryFile() as mem:
        with mem.open(driver="GTiff", dtype="uint8", count=1, width=D.PX, height=D.PX, crs=config.CRS,
                      transform=Affine(*cell_transform(col, row)), nodata=NODATA, compress="deflate") as dst:
            dst.write(mask, 1)
        data = mem.read()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as fh:
        fh.write(data)
    os.replace(path + ".part", path)


def predict_area(bundle, index, area, threshold, out_dir, tiles_dir=None, year=None, batch=16, threads=16, verbose=True):
    """Write the predictions of one area. Resumable, but never mixes two models:
    if the model file or the cut-off changed, every tile is predicted again."""
    from concurrent.futures import ThreadPoolExecutor
    from src.tiles import read_tile, tile_path

    tiles_dir = tiles_dir or config.TILES_DIR
    year = config.TRAIN_YEAR if year is None else year
    folder = os.path.join(out_dir, area)
    os.makedirs(folder, exist_ok=True)
    with open(bundle["path"], "rb") as fh:
        stamp = {"model": hashlib.sha256(fh.read()).hexdigest(), "threshold": float(threshold), "year": int(year)}
    info = os.path.join(folder, "run_info.json")
    same = False
    if os.path.exists(info):
        with open(info, encoding="utf-8") as fh:
            same = json.load(fh) == stamp
    if not same:
        for f in os.listdir(folder):                             # predictions of an older model
            if f.endswith(".tif"):
                os.remove(os.path.join(folder, f))
        with open(info, "w", encoding="utf-8") as fh:
            json.dump(stamp, fh)

    rows = [r for r in index[index["area"] == area].itertuples()
            if not os.path.exists(os.path.join(folder, f"{r.tile_id}.tif"))]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for n, part in enumerate(_batches(rows, batch), start=1):
            arrs = list(pool.map(lambda r: read_tile(tile_path(tiles_dir, year, area, r.tile_id))[0], part))
            probs = predict_proba(bundle, arrs)
            list(pool.map(lambda z: write_prediction(os.path.join(folder, f"{z[0].tile_id}.tif"),
                                                     mask_from_proba(z[1], z[2], threshold), z[0].col, z[0].row),
                          zip(part, probs, arrs)))
            if verbose and (n % 10 == 0 or n * batch >= len(rows)):
                print(f"[unet] {area}: {min(n * batch, len(rows))}/{len(rows)} tiles predicted", flush=True)
    return len(rows)
