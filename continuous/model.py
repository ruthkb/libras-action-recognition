"""Per-frame landmark features -> temporal convolutions (stride 2) -> context layer -> per-frame word posteriors (CTC).

The context layer decides how much of the utterance each output step can see:

* ``bigru`` (default): a bidirectional GRU, the whole utterance in both directions;
* ``gru``: a unidirectional GRU, only what came before;
* ``conv``: four more residual convolutions (dilations 1, 2, 1, 2), a window of about 60 input frames, so each word
  has to be recognised from its own stretch of video rather than from the shape of the whole sentence.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

CONTEXTS = ("bigru", "gru", "conv")


class ConvBlock(nn.Module):
    def __init__(self, d: int, k: int = 5, drop: float = 0.1, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=dilation * (k // 2), dilation=dilation)
        self.norm = nn.BatchNorm1d(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):                      # (B, D, T)
        return x + self.drop(nn.functional.gelu(self.norm(self.conv(x))))


class SentenceCTC(nn.Module):
    def __init__(self, in_dim: int, n_words: int, d: int = 192, hidden: int = 192, layers: int = 2,
                 drop: float = 0.3, context: str = "bigru"):
        super().__init__()
        if context not in CONTEXTS:
            raise ValueError(f"context must be one of {CONTEXTS}")
        self.context = context
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.1))
        self.conv1 = ConvBlock(d)
        self.pool = nn.MaxPool1d(2, ceil_mode=True)
        self.conv2 = ConvBlock(d)
        if context == "conv":
            self.ctx = nn.Sequential(*[ConvBlock(d, drop=drop / 2, dilation=r) for r in (1, 2, 1, 2)])
            out = d
        else:
            bi = context == "bigru"
            self.gru = nn.GRU(d, hidden, num_layers=layers, batch_first=True, bidirectional=bi,
                              dropout=drop if layers > 1 else 0.0)
            out = hidden * (2 if bi else 1)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(out, n_words + 1))   # +1: CTC blank = 0

    @staticmethod
    def out_lengths(lengths: torch.Tensor) -> torch.Tensor:
        return (lengths + 1) // 2

    def forward(self, x, lengths):
        """x: (B, T, F) padded; lengths: (B,) on CPU. Returns logits (B, T', V) and output lengths (B,)."""
        h = self.inp(x).transpose(1, 2)
        h = self.conv2(self.pool(self.conv1(h)))
        out_len = self.out_lengths(lengths)
        if self.context == "conv":
            h = self.ctx(h).transpose(1, 2)
        else:
            packed = pack_padded_sequence(h.transpose(1, 2), out_len.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = self.gru(packed)
            h, _ = pad_packed_sequence(h, batch_first=True)
        return self.head(h), out_len
