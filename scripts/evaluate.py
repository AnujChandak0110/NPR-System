from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.data.dataset import NumberPlateDataset, ctc_collate_fn
from src.models.cnn_transformer import CNNTransformerNPR
from src.training.losses import greedy_decode
from src.training.metrics import character_accuracy, full_plate_accuracy
from src.utils.text import VOCAB


if __name__ == "__main__":
    root = ROOT

    test_ds = NumberPlateDataset(
        manifest_path=root / "artifacts" / "manifests" / "test.csv",
        images_dir=root / "cropped_lps" / "cropped_lps",
        height=96,
        width=256,
        train=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        collate_fn=ctc_collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNTransformerNPR(vocab_size=len(VOCAB), max_seq_len=12).to(device)
    state = torch.load(root / "artifacts" / "checkpoints" / "best_model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()

    all_preds, all_gts = [], []
    with torch.no_grad():
        for images, _, _, texts in test_loader:
            images = images.to(device)
            logits = model(images)
            all_preds.extend(greedy_decode(logits))
            all_gts.extend(texts)

    print(f"Character Accuracy: {character_accuracy(all_preds, all_gts):.4f}")
    print(f"Full Plate Accuracy: {full_plate_accuracy(all_preds, all_gts):.4f}")
