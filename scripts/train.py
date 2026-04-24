from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torch.utils.data import DataLoader

from src.data.dataset import NumberPlateDataset, ctc_collate_fn
from src.models.cnn_transformer import CNNTransformerNPR
from src.training.trainer import train_model
from src.utils.text import VOCAB


if __name__ == "__main__":
    root = ROOT

    train_ds = NumberPlateDataset(
        manifest_path=root / "artifacts" / "manifests" / "train.csv",
        images_dir=root / "cropped_lps" / "cropped_lps",
        height=96,
        width=256,
        train=True,
    )

    val_ds = NumberPlateDataset(
        manifest_path=root / "artifacts" / "manifests" / "val.csv",
        images_dir=root / "cropped_lps" / "cropped_lps",
        height=96,
        width=256,
        train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=16,
        shuffle=True,
        num_workers=2,
        collate_fn=ctc_collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        collate_fn=ctc_collate_fn,
    )

    model = CNNTransformerNPR(vocab_size=len(VOCAB), max_seq_len=12)
    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=12,
        lr=3e-4,
        weight_decay=1e-4,
        out_dir=root / "artifacts" / "checkpoints",
    )
    print("Training complete. Best checkpoint: artifacts/checkpoints/best_model.pt")
