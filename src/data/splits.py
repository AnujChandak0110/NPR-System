from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def make_splits(
    csv_path: Path,
    output_dir: Path,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> None:
    if abs((train_size + val_size + test_size) - 1.0) > 1e-6:
        raise ValueError("train + val + test must sum to 1.0")

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    if "images" not in df.columns or "labels" not in df.columns:
        raise ValueError("CSV must contain 'images' and 'labels' columns")

    # Plate length works as a light-weight stratification proxy.
    df["strata"] = df["labels"].astype(str).str.len().clip(upper=10)

    train_df, rem_df = train_test_split(
        df,
        test_size=(1.0 - train_size),
        random_state=seed,
        stratify=df["strata"],
    )

    rel_val = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        rem_df,
        test_size=(1.0 - rel_val),
        random_state=seed,
        stratify=rem_df["strata"],
    )

    for split_name, split_df in {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }.items():
        split_df = split_df.drop(columns=["strata"])
        split_df.to_csv(output_dir / f"{split_name}.csv", index=False)


def load_manifest(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)
