"""Stage 2, step 2: deterministic, stratified train/test split of the gold feature table.

The split is materialised (``train`` / ``test`` tables) so every later step, and every
re-run, uses exactly the same rows. The test set is touched once, at final evaluation.
"""

from __future__ import annotations

from pathlib import Path

from sklearn.model_selection import train_test_split

from .data import TARGET
from .data_engineering.store import read_table, table_path, write_json, write_table


def run_split(cfg: dict) -> dict:
    gold_dir = Path(cfg["paths"]["gold"])
    gold = read_table(table_path(gold_dir, "features", cfg))
    train, test = train_test_split(
        gold, test_size=cfg["training"]["test_size"], stratify=gold[TARGET], random_state=cfg["seed"]
    )
    write_table(train.reset_index(drop=True), table_path(gold_dir, "train", cfg))
    write_table(test.reset_index(drop=True), table_path(gold_dir, "test", cfg))
    info = {
        "n_train": int(len(train)), "n_test": int(len(test)),
        "train_default_rate": float(train[TARGET].mean()), "test_default_rate": float(test[TARGET].mean()),
        "seed": cfg["seed"], "test_size": cfg["training"]["test_size"],
    }
    write_json(info, gold_dir / "split_info.json")
    print(f"[split] train = {len(train):,} | test = {len(test):,}")
    return info
