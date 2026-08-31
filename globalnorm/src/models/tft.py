"""Time-frequency Transformer backbone (Ding et al., MSSP 2022).

Ding et al. tokenize a 2D TFR along time, prepend a class token, add learnable
position encodings, then stack Transformer encoder blocks. The class-token
output is the sample representation.

The original paper uses synchrosqueezed wavelet transform (SWT). This module
uses torch.stft magnitude as the TFR so we stay inside existing dependencies.
The tokenizer / encoder match the paper; the TFR is the documented substitute.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TFTExtractor(nn.Module):
    """STFT → time-axis tokens → Transformer encoder → 128-d feature."""

    def __init__(
        self,
        n_fft: int = 64,
        hop: int = 16,
        d_model: int = 64,
        nhead: int = 4,
        nlayers: int = 3,
        dim_ff: int = 128,
        out_dim: int = 128,
        dropout: float = 0.1,
        max_tokens: int = 256,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        n_freq = n_fft // 2 + 1
        self.patch = nn.Linear(n_freq, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_tokens, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.proj = nn.Linear(d_model, out_dim)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wave = x.squeeze(1)
        spec = torch.stft(
            wave,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.window.to(dtype=wave.dtype, device=wave.device),
            center=True,
            return_complex=True,
        )
        mag = spec.abs().transpose(1, 2)
        tok = self.patch(mag)
        seq = torch.cat([self.cls.expand(tok.size(0), -1, -1), tok], dim=1)
        if seq.size(1) > self.pos.size(1):
            raise RuntimeError(f"TFT sequence {seq.size(1)} exceeds max_tokens={self.pos.size(1)}")
        z = self.encoder(seq + self.pos[:, : seq.size(1)])
        return self.proj(z[:, 0])
