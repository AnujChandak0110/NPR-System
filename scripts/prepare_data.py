from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.data.splits import make_splits


if __name__ == "__main__":
    root = ROOT
    make_splits(
        csv_path=root / "lpr.csv",
        output_dir=root / "artifacts" / "manifests",
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        seed=42,
    )
    print("Saved manifests to artifacts/manifests")
