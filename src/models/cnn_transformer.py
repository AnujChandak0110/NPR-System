from __future__ import annotations

import math

import torch
import torch.nn as nn
import torchvision.models as tvm


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CNNTransformerNPR(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 12,
    ) -> None:
        super().__init__()

        backbone = tvm.resnet18(weights=None)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.project = nn.Conv2d(512, d_model, kernel_size=1)

        self.pos_enc = PositionalEncoding(d_model, max_len=2000)
        self.query_embed = nn.Embedding(max_seq_len, d_model)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.classifier = nn.Linear(d_model, vocab_size)
        self.max_seq_len = max_seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        feats = self.project(feats)

        b, c, h, w = feats.shape
        memory = feats.permute(0, 2, 3, 1).reshape(b, h * w, c)
        memory = self.pos_enc(memory)

        tgt_positions = torch.arange(self.max_seq_len, device=x.device)
        tgt = self.query_embed(tgt_positions).unsqueeze(0).repeat(b, 1, 1)

        out = self.transformer(src=memory, tgt=tgt)
        logits = self.classifier(out)
        return logits
