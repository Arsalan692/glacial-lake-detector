"""Builds src/block_folds.csv: balanced cross-validation folds for the training blocks.

How it works (29 Nov 2026, version 3):
- Input: results/training_block_lakes.json, made in Colab from the HKH-PK-2020 labels:
    "lake_blocks": {block_id: [all lakes, total lake area m2, lakes inside the 2 km
                   glacier zone]}  (each lake counted once, by its centre point,
                   inside the training areas)
    "all_blocks":  every 20,480 m block that touches the training areas
- Blocks with lakes are handed out largest first by the number of lakes INSIDE THE
  GLACIER ZONE (the only lakes the models are trained and scored on), then by all
  lakes and lake area, each to the fold with the fewest in-zone lakes so far. Blocks
  without lakes then go to the fold with the fewest blocks. Every training block is
  listed, so no training tile ever needs the hash fallback in features.assign_folds().

History (why three versions):
1. lake PIXELS: one block with big lakes made up 83 % of a fold.
2. ALL lakes: fair on paper (523/399/398/399/399), but only lakes inside the 2 km zone
   count, and several east Gilgit blocks have most lakes outside it -> one fold had
   only 256 in-zone lakes (-34 %).
3. IN-ZONE lakes (this version).

Lakes are strongly clustered: one block (around Batura/Passu) alone has 523 in-zone
lakes, more than the average fold (387), so that fold is that block; 10 km blocks do not
fix it (the densest 10 km block still has 359 lakes). Therefore: never tune on a single
fold, and report scores per fold.

The table is FROZEN once model tuning starts. This script refuses to overwrite it
unless --force is given.

Usage (from the repo root):
    python -m src.make_block_folds            # prints the check, writes only if no table yet
    python -m src.make_block_folds --force    # rebuilds the table
"""
import json
import os
import sys

from src import config

INPUT = os.path.join(os.path.dirname(config.FOLD_TABLE), "..", "results", "training_block_lakes.json")
IN_ZONE, ALL, AREA = 2, 0, 1          # positions in each lake_blocks entry


def balance(lake_blocks: dict, all_blocks: list, n_folds: int = config.N_FOLDS) -> dict:
    inz, lakes, area, nblocks, fold_of = [0] * n_folds, [0] * n_folds, [0.0] * n_folds, [0] * n_folds, {}
    order = sorted(lake_blocks,
                   key=lambda b: (lake_blocks[b][IN_ZONE], lake_blocks[b][ALL], lake_blocks[b][AREA]),
                   reverse=True)
    for b in order:
        k = min(range(n_folds), key=lambda i: (inz[i], lakes[i], nblocks[i]))
        fold_of[b] = k
        inz[k] += lake_blocks[b][IN_ZONE]
        lakes[k] += lake_blocks[b][ALL]
        area[k] += lake_blocks[b][AREA]
        nblocks[k] += 1
    for b in sorted(set(all_blocks) - set(fold_of)):
        k = min(range(n_folds), key=lambda i: (nblocks[i], i))
        fold_of[b] = k
        nblocks[k] += 1
    return fold_of


def report(fold_of: dict, lake_blocks: dict, n_folds: int = config.N_FOLDS) -> list:
    rows = []
    print("fold | in-zone lakes | all lakes | blocks | biggest block share (in-zone)")
    for k in range(n_folds):
        blocks = [b for b, f in fold_of.items() if f == k]
        inz = [lake_blocks.get(b, [0, 0, 0])[IN_ZONE] for b in blocks]
        alls = sum(lake_blocks.get(b, [0, 0, 0])[ALL] for b in blocks)
        total = sum(inz)
        share = max(inz) / total if total else 0
        rows.append((k, total, alls, len(blocks), share))
        print(f"{k:4d} | {total:13d} | {alls:9d} | {len(blocks):6d} | {share:6.0%}")
    mean = sum(r[1] for r in rows) / n_folds
    print("deviation of in-zone lakes from the mean:",
          ", ".join(f"fold {r[0]} {(r[1] - mean) / mean:+.0%}" for r in rows))
    return rows


def main() -> None:
    data = json.load(open(INPUT, encoding="utf-8"))
    lake_blocks = {int(b): v for b, v in data["lake_blocks"].items()}
    all_blocks = sorted({int(b) for b in data["all_blocks"]} | set(lake_blocks))
    fold_of = balance(lake_blocks, all_blocks)
    report(fold_of, lake_blocks)
    if os.path.exists(config.FOLD_TABLE) and "--force" not in sys.argv:
        print("Table exists and is frozen; not overwritten (use --force to rebuild).")
        return
    with open(config.FOLD_TABLE, "w", newline="\n") as f:
        f.write("# Balanced cross-validation folds for ALL training blocks (20,480 m). FROZEN.\n")
        f.write("# Balanced on the number of labelled lakes INSIDE the 2 km glacier zone.\n")
        f.write("# Built by src/make_block_folds.py from results/training_block_lakes.json.\n")
        f.write("block_id,fold\n")
        for b in sorted(fold_of):
            f.write(f"{b},{fold_of[b]}\n")
    print("wrote", config.FOLD_TABLE, "with", len(fold_of), "blocks")


if __name__ == "__main__":
    main()
