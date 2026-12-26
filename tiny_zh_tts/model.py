"""
TinyZhTTS v6 (< 1 MB) — Pure Vocos + Latent Prosody Conditioning (Zero Synthetic Sine/Noise Comb).

Why V6 fixes the heavy robotic/kazoo buzz of V3/V4/V5:
  - V3/V4/V5 all injected a rigid hand-coded synthetic sine comb (sin(k*cumsum(f0)) + white noise),
    which a <1 MB decoder (~200-300K params) cannot wash out, leaking +51% roughness and 2.4x >6kHz hiss.
  - V6 returns to pure Vocos (ConvNeXt GELU -> direct complex iSTFT), keeping ONLY proven wins:
      1. 0-ms exact Kokoro duration alignment (hop_length=300 @ 24 kHz).
      2. Dedicated 2-layer PitchPredictor + delta-F0 loss, fed purely as smooth latent conditioning.
      3. Supports both classic n_fft=1024/hop=300 (hop_upsample=1) and short-window n_fft=512/hop=150
         (hop_upsample=2, half the OLA smearing, half the linear-head params) for A/B racing.
      4. Trained with balanced 5-scale Complex MS-STFTD + 5-period MPD GAN (solving V2's S2 collapse).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyZhTTSConfig:
    arch: str = "vocos_v6"
    vocab_size: int = 178
    enc_dim: int = 80
    enc_layers: int = 4
    enc_kernel: int = 7
    enc_exp: int = 2
    frame_dim: int = 104
    frame_layers: int = 4
    frame_kernel: int = 7
    frame_exp: int = 2
    pitch_dim: int = 56
    pitch_layers: int = 2
    dec_dim: int = 136
    dec_layers: int = 4
    dec_kernel: int = 7
    dec_exp: int = 2
    sr: int = 24000
    hop_length: int = 300       # 12.5 ms @ 24 kHz = exactly 0.5 Kokoro pred_dur unit
    hop_upsample: int = 1       # 1 -> istft(1024, 300); 2 -> linear x2 -> istft(512, 150)
    istft_n_fft: int = 1024
    istft_hop: int = 300
    istft_win: int = 1024
    dropout: float = 0.05


class ConvNeXt1dBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        expansion: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        hidden = dim * expansion
        self.pwconv1 = nn.Linear(dim, hidden)
        self.pwconv2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 0.2))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = F.gelu(self.pwconv1(x))
        x = self.drop(x)
        x = self.pwconv2(x) * self.gamma
        return residual + x.transpose(1, 2)


class DurationPredictor(nn.Module):
    def __init__(self, dim: int, hidden: int = 80, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, hidden, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(hidden, eps=1e-5)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(hidden, eps=1e-5)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x).transpose(1, 2)
        h = self.drop(F.gelu(self.norm1(h))).transpose(1, 2)
        h = self.conv2(h).transpose(1, 2)
        h = self.drop(F.gelu(self.norm2(h)))
        return self.proj(h).squeeze(-1)


class PitchPredictor(nn.Module):
    """Dedicated 2-layer prosody / F0 + UV branch (pure latent conditioning, no synthetic sine wave)."""

    def __init__(self, in_dim: int, hidden: int = 56, layers: int = 2, dropout: float = 0.05):
        super().__init__()
        self.in_proj = nn.Conv1d(in_dim, hidden, kernel_size=1)
        self.blocks = nn.Sequential(
            *[ConvNeXt1dBlock(hidden, kernel_size=7, expansion=2, dropout=dropout) for _ in range(layers)]
        )
        self.out_proj = nn.Conv1d(hidden, 2, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(self.in_proj(x))
        out = self.out_proj(h)
        return out[:, 0, :], out[:, 1, :]


def length_regulate(
    h: torch.Tensor,
    durations: torch.Tensor,
    max_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, T_ph = h.shape
    device = h.device
    d_int = torch.clamp(torch.round(durations).long(), min=0)
    lengths = d_int.sum(dim=1)
    T_fr = int(lengths.max().item()) if max_len is None else int(max_len)
    T_fr = max(T_fr, 1)

    expanded = h.new_zeros((B, C, T_fr))
    pos_feat = h.new_zeros((B, 2, T_fr))
    for b in range(B):
        cur = 0
        for t in range(T_ph):
            d = int(d_int[b, t].item())
            if d <= 0 or cur >= T_fr:
                continue
            take = min(d, T_fr - cur)
            expanded[b, :, cur : cur + take] = h[b, :, t : t + 1]
            if d == 1:
                pos_feat[b, 0, cur] = 0.5
            else:
                pos_feat[b, 0, cur : cur + take] = torch.linspace(0.0, 1.0, d, device=device)[:take]
            pos_feat[b, 1, cur : cur + take] = math.log1p(d) / 4.0
            cur += take
    return expanded, pos_feat, lengths


class TinyZhTTS(nn.Module):
    def __init__(self, cfg: TinyZhTTSConfig):
        super().__init__()
        self.cfg = cfg

        self.ph_emb = nn.Embedding(cfg.vocab_size, cfg.enc_dim)
        self.encoder = nn.Sequential(
            *[
                ConvNeXt1dBlock(cfg.enc_dim, cfg.enc_kernel, cfg.enc_exp, cfg.dropout)
                for _ in range(cfg.enc_layers)
            ]
        )
        self.dur_pred = DurationPredictor(cfg.enc_dim, hidden=cfg.enc_dim)

        self.frame_in = nn.Conv1d(cfg.enc_dim + 2, cfg.frame_dim, kernel_size=1)
        self.frame_trunk = nn.Sequential(
            *[
                ConvNeXt1dBlock(cfg.frame_dim, cfg.frame_kernel, cfg.frame_exp, cfg.dropout)
                for _ in range(cfg.frame_layers)
            ]
        )
        self.pitch_pred = PitchPredictor(
            cfg.frame_dim, hidden=cfg.pitch_dim, layers=cfg.pitch_layers, dropout=cfg.dropout
        )

        # Pure Vocos Decoder (ConvNeXt GELU -> LayerNorm -> Linear -> Complex iSTFT)
        self.dec_in = nn.Conv1d(cfg.frame_dim + 2, cfg.dec_dim, kernel_size=1)
        self.dec_blocks = nn.Sequential(
            *[
                ConvNeXt1dBlock(cfg.dec_dim, cfg.dec_kernel, cfg.dec_exp, cfg.dropout)
                for _ in range(cfg.dec_layers)
            ]
        )
        self.dec_norm = nn.LayerNorm(cfg.dec_dim, eps=1e-5)
        n_bins = cfg.istft_n_fft // 2 + 1
        self.istft_head = nn.Linear(cfg.dec_dim, n_bins * 2)

        self.register_buffer("istft_window", torch.hann_window(cfg.istft_win), persistent=False)

    def encode_text(self, ph_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.ph_emb(ph_ids).transpose(1, 2)
        h = self.encoder(x)
        log_dur = self.dur_pred(h)
        return h, log_dur

    def predict_istft(
        self,
        expanded: torch.Tensor,
        pos_feat: torch.Tensor,
        gt_log_f0: Optional[torch.Tensor] = None,
        gt_uv: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.frame_trunk(self.frame_in(torch.cat([expanded, pos_feat], dim=1)))
        pred_log_f0, pred_uv_logits = self.pitch_pred(h)
        pred_uv = torch.sigmoid(pred_uv_logits)

        use_f0 = gt_log_f0 if gt_log_f0 is not None else pred_log_f0
        use_uv = gt_uv if gt_uv is not None else pred_uv

        f0_feat = torch.stack([torch.clamp(use_f0.detach(), 0.0, 6.5) / 6.0, use_uv.detach()], dim=1)
        d = self.dec_in(torch.cat([h, f0_feat], dim=1))  # [B, dec_dim, T_fr]

        if self.cfg.hop_upsample > 1:
            d = F.interpolate(d, scale_factor=self.cfg.hop_upsample, mode="linear", align_corners=False)

        d = self.dec_blocks(d)
        raw = self.istft_head(self.dec_norm(d.transpose(1, 2))).transpose(1, 2)  # [B, 2*n_bins, T_stft]
        # Pad 1 frame at right so istft(center=True, hop=istft_hop) yields exact T_fr * hop_length samples
        raw = F.pad(raw, (0, 1), mode="replicate")

        n_bins = self.cfg.istft_n_fft // 2 + 1
        mag = torch.exp(torch.clamp(raw[:, :n_bins, :], min=-10.0, max=4.0))
        phase = raw[:, n_bins:, :]
        return mag, phase, pred_log_f0, pred_uv_logits, pred_uv

    def decode_frames(
        self,
        expanded: torch.Tensor,
        pos_feat: torch.Tensor,
        gt_log_f0: Optional[torch.Tensor] = None,
        gt_uv: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        mag, phase, pred_log_f0, pred_uv_logits, pred_uv = self.predict_istft(
            expanded, pos_feat, gt_log_f0=gt_log_f0, gt_uv=gt_uv
        )
        spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
        wav = torch.istft(
            spec,
            n_fft=self.cfg.istft_n_fft,
            hop_length=self.cfg.istft_hop,
            win_length=self.cfg.istft_win,
            window=self.istft_window,
            center=True,
        )
        return {
            "wav": wav,
            "pred_log_f0": pred_log_f0,
            "pred_uv_logits": pred_uv_logits,
            "pred_uv": pred_uv,
        }

    def forward(
        self,
        ph_ids: torch.Tensor,
        durations: Optional[torch.Tensor] = None,
        gt_log_f0: Optional[torch.Tensor] = None,
        gt_uv: Optional[torch.Tensor] = None,
        max_len: Optional[int] = None,
        speed: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        h, pred_log_dur = self.encode_text(ph_ids)
        if durations is None:
            pred_dur = torch.clamp(torch.expm1(pred_log_dur) / max(speed, 0.25), min=1.0, max=80.0)
            used_dur = pred_dur
        else:
            used_dur = durations

        expanded, pos_feat, lengths = length_regulate(h, used_dur, max_len=max_len)
        dec_out = self.decode_frames(expanded, pos_feat, gt_log_f0=gt_log_f0, gt_uv=gt_uv)
        dec_out["pred_log_dur"] = pred_log_dur
        dec_out["frame_lengths"] = lengths
        return dec_out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
