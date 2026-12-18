"""Per-frame landmark features -> temporal convolutions (stride 2) -> BiGRU -> per-frame word posteriors (CTC)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class ConvBlock(nn.Module):
    def __init__(self, d: int, k: int = 5, drop: float = 0.1):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=k // 2)
        self.norm = nn.BatchNorm1d(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):                      # (B, D, T)
        return x + self.drop(nn.functional.gelu(self.norm(self.conv(x))))


class SentenceCTC(nn.Module):
    def __init__(self, in_dim: int, n_words: int, d: int = 192, hidden: int = 192, layers: int = 2,
                 drop: float = 0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1))
        self.conv1 = ConvBlock(d)
        self.pool = nn.MaxPool1d(2, ceil_mode=True)
        self.conv2 = ConvBlock(d)
        self.gru = nn.GRU(d, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=drop if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * hidden, n_words + 1))   # +1: CTC blank = 0

    @staticmethod
    def out_lengths(lengths: torch.Tensor) -> torch.Tensor:
        return (lengths + 1) // 2

    def forward(self, x, lengths):
        """x: (B, T, F) padded; lengths: (B,) on CPU. Returns logits (B, T', V) and output lengths (B,)."""
        h = self.inp(x).transpose(1, 2)
        h = self.conv2(self.pool(self.conv1(h))).transpose(1, 2)
        out_len = self.out_lengths(lengths)
        packed = pack_padded_sequence(h, out_len.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = pad_packed_sequence(h, batch_first=True)
        return self.head(h), out_len
