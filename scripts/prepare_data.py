from pathlib import Path

from src.data.splits import make_splits


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    make_splits(
        csv_path=root / "lpr.csv",
        output_dir=root / "artifacts" / "manifests",
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        seed=42,
    )
    print("Saved manifests to artifacts/manifests")
