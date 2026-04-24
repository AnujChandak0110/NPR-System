from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from src.utils.text import decode_ctc


class CTCLossWrapper(nn.Module):
    def __init__(self, blank: int = 0) -> None:
        super().__init__()
        self.loss_fn = nn.CTCLoss(blank=blank, zero_infinity=True)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, target_lens: torch.Tensor) -> torch.Tensor:
        # logits: [B, T, V] -> CTC expects [T, B, V]
        log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)
        input_lens = torch.full(
            size=(log_probs.size(1),),
            fill_value=log_probs.size(0),
            dtype=torch.long,
            device=log_probs.device,
        )
        return self.loss_fn(log_probs, targets, input_lens, target_lens)


def greedy_decode(logits: torch.Tensor) -> List[str]:
    pred_ids = torch.argmax(logits, dim=-1).detach().cpu().numpy()
    return [decode_ctc(seq) for seq in pred_ids]
