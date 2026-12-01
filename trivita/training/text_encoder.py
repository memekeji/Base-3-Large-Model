import math
from typing import List

import torch
import torch.nn as nn


class TextEncoderWithTokenizer(nn.Module):
    def __init__(
        self,
        max_length: int = 77,
        dim: int = 320,
        vocab_size: int = 4096,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        if vocab_size < 258:
            raise ValueError("vocab_size 不能小于 258")
        self.max_length = max_length
        self.dim = dim
        self.vocab_size = vocab_size
        self.pad_id = 0
        self.unk_id = 1
        self.byte_offset = 2
        self.token_embedding = nn.Embedding(vocab_size, dim, padding_idx=self.pad_id)
        self.position_embedding = nn.Parameter(torch.randn(max_length, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(dim)

    def tokenize(self, texts: List[str]) -> torch.Tensor:
        ids = torch.full((len(texts), self.max_length), self.pad_id, dtype=torch.long)
        for row, text in enumerate(texts):
            raw = str(text).encode("utf-8", errors="replace")[: self.max_length]
            if raw:
                vals = [min(int(b) + self.byte_offset, self.vocab_size - 1) for b in raw]
                ids[row, : len(vals)] = torch.tensor(vals, dtype=torch.long)
        return ids

    def encode(self, texts: List[str], device=None) -> torch.Tensor:
        if device is None:
            device = next(self.parameters()).device
        token_ids = self.tokenize(texts).to(device)
        return self.forward(token_ids)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.dim() != 2:
            raise ValueError("token_ids 必须是 [B, L]")
        token_ids = token_ids[:, : self.max_length]
        if token_ids.shape[1] < self.max_length:
            pad = torch.full(
                (token_ids.shape[0], self.max_length - token_ids.shape[1]),
                self.pad_id,
                dtype=token_ids.dtype,
                device=token_ids.device,
            )
            token_ids = torch.cat([token_ids, pad], dim=1)
        x = self.token_embedding(token_ids) * math.sqrt(self.dim)
        x = x + self.position_embedding[None].to(dtype=x.dtype, device=x.device)
        padding_mask = token_ids.eq(self.pad_id)
        if padding_mask.all(dim=1).any():
            padding_mask = padding_mask.clone()
            padding_mask[padding_mask.all(dim=1), 0] = False
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        x = self.final_norm(x)
        return x.masked_fill(token_ids.eq(self.pad_id).unsqueeze(-1), 0.0)
