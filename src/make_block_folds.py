"""Builds src/block_folds.csv: balanced cross-validation folds for the training blocks.

How it works (29 Nov 2026):
- Input: results/training_block_lakes.json, made in Colab from the HKH-PK-2020 labels:
    "lake_blocks": {block_id: [number of lakes, total lake area m2]}  (each lake counted
                   once, by its centre point, inside the training areas)
    "all_blocks":  every 20,480 m block that touches the training areas
- Blocks with lakes are handed out largest first (by number of lakes, then lake area),
  each to the fold with the fewest lakes so far. Blocks without lakes then go to the
  fold with the fewest blocks. Every training block is listed, so no training tile
  ever needs the hash fallback in features.assign_folds().
- Why lake COUNT (not lake pixels): one big lake has many pixels, so pixel balancing let
  a single block with big lakes make up 83 % of a fold. Counting lakes treats a small
  and a big lake equally.

Lakes are strongly clustered: 4 blocks hold 62 % of the training lakes (523, 322, 270 and
207 lakes). So some folds are still mostly one block; this is a property of the data
(10 km blocks did not fix it: the densest 10 km block still has 359 lakes). Therefore:
never tune on a single fold; report scores per fold.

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


def balance(lake_blocks: dict, all_blocks: list, n_folds: int = config.N_FOLDS) -> dict:
    lakes, area, nblocks, fold_of = [0] * n_folds, [0.0] * n_folds, [0] * n_folds, {}
    order = sorted(lake_blocks, key=lambda b: (lake_blocks[b][0], lake_blocks[b][1]), reverse=True)
    for b in order:
        k = min(range(n_folds), key=lambda i: (lakes[i], area[i], nblocks[i]))
        fold_of[b] = k
        lakes[k] += lake_blocks[b][0]
        area[k] += lake_blocks[b][1]
        nblocks[k] += 1
    for b in sorted(set(all_blocks) - set(fold_of)):
        k = min(range(n_folds), key=lambda i: (nblocks[i], i))
        fold_of[b] = k
        nblocks[k] += 1
    return fold_of


def report(fold_of: dict, lake_blocks: dict, n_folds: int = config.N_FOLDS) -> None:
    print("fold | lakes | lake area km2 | blocks | biggest block share")
    for k in range(n_folds):
        blocks = [b for b, f in fold_of.items() if f == k]
        counts = [lake_blocks.get(b, [0, 0])[0] for b in blocks]
        total = sum(counts)
        area = sum(lake_blocks.get(b, [0, 0])[1] for b in blocks) / 1e6
        share = max(counts) / total if total else 0
        print(f"{k:4d} | {total:5d} | {area:13.1f} | {len(blocks):6d} | {share:6.0%}")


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
        f.write("# Balanced cross-validation folds for ALL training blocks (20,480 m).\n")
        f.write("# Balanced on the NUMBER of labelled lakes. Built by src/make_block_folds.py. FROZEN.\n")
        f.write("block_id,fold\n")
        for b in sorted(fold_of):
            f.write(f"{b},{fold_of[b]}\n")
    print("wrote", config.FOLD_TABLE, "with", len(fold_of), "blocks")


if __name__ == "__main__":
    main()
