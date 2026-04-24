from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.losses import CTCLossWrapper, greedy_decode
from src.training.metrics import character_accuracy, full_plate_accuracy


def _run_epoch(model, loader, criterion, optimizer, device, train: bool) -> Dict[str, float]:
    model.train(train)
    losses = []
    all_preds = []
    all_gts = []

    for images, targets, target_lens, texts in tqdm(loader, leave=False):
        images = images.to(device)
        targets = targets.to(device)
        target_lens = target_lens.to(device)

        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, targets, target_lens)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        losses.append(float(loss.item()))
        all_preds.extend(greedy_decode(logits))
        all_gts.extend(texts)

    return {
        "loss": sum(losses) / max(len(losses), 1),
        "char_acc": character_accuracy(all_preds, all_gts),
        "plate_acc": full_plate_accuracy(all_preds, all_gts),
    }


def train_model(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = CTCLossWrapper(blank=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        train_stats = _run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_stats = _run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        record = {
            "epoch": epoch,
            "train": train_stats,
            "val": val_stats,
        }
        history.append(record)

        score = val_stats["plate_acc"]
        if score > best_val:
            best_val = score
            torch.save(model.state_dict(), out_dir / "best_model.pt")

    with (out_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
